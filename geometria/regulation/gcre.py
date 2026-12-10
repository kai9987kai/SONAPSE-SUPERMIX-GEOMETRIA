"""GCRE-style residual next-observation prediction on the PICO GridWorld (Milestone 5b).

Inspired by the CellGemma / regulatory-residual framing in the directive: predict the *change* of a state under an
intervention as  current state + average intervention effect + learned residual, and decode sparse changes in two
stages (which units change, ranked; then their new values) instead of regressing the next state directly.
Here the "state" is the 50-bit egocentric map (+ pickup bit) and the "intervention" is the action. This is an
analogy, not a biological model; nothing here makes claims about cells.

Models (all predict the 51 next bits from x = [o_t (55), onehot(a_t)], optionally + memory context):
  persistence      y = map(o_t), got = 0
  mean_shift       y = 1[ map(o_t) + E_train[y - map(o_t) | a] > 0.5 ]  (per-action average effect)
  direct           MLP(x) -> logits(y)
  residual         logits = MLP(x) + prior_logit(map(o_t) + mean_shift(a))    (current + mean shift + residual)
  gcre             two-stage: MLP -> change logits c_i (does bit i differ from o_t?) and a change-count head;
                   decode: flip the top-k ranked bits (k = rounded count head), new value = 1 - current
  gcre_thr         same network, decode by thresholding change logits at 0 (ablation of the ranked count decode)
  *_mem            same, with a 7x7 crop of a MapperExpert's allocentric memory around the agent as extra input
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from geometria.baselines.ascent_vendor.env import GridWorld
from geometria.baselines.ascent_vendor.experts import MapperExpert

NB = 51  # 50 map bits + pickup bit
MEM = 7


def _mem_crop(ex: MapperExpert, a: int):
    """Memory context around the agent's current cell (before the move; the action is a separate input)."""
    y, x = ex.pos
    r = MEM // 2
    m = ex.map[y - r:y + r + 1, x - r:x + r + 1].astype(np.float32)
    res = ex.res[y - r:y + r + 1, x - r:x + r + 1].astype(np.float32)
    return np.concatenate([(m == 1).ravel(), (m == -1).ravel(), res.ravel()]).astype(np.float32)


def collect(seed_list, eps=0.3, rng_seed=0):
    """Transitions under a MapperExpert with eps-random actions. Returns dict of arrays."""
    rng = np.random.default_rng(rng_seed)
    X, A, Y, M = [], [], [], []
    for s in seed_list:
        env = GridWorld(int(s))
        ex = MapperExpert(seed=int(s))
        o = env.obs()
        while not env.done:
            ex.observe(o)
            a = ex.act() if rng.random() > eps else int(rng.integers(4))
            M.append(_mem_crop(ex, a))
            ex.commit(a)
            env.step(a)
            o2 = env.obs()
            X.append(o); A.append(a); Y.append(np.concatenate([o2[:50], o2[-1:]]))
            o = o2
    return {"x": np.stack(X).astype(np.float32), "a": np.array(A), "y": np.stack(Y).astype(np.float32),
            "mem": np.stack(M)}


def cur_bits(x):
    return np.concatenate([x[:, :50], np.zeros((len(x), 1), np.float32)], 1)


def mean_shift_table(d):
    cur = cur_bits(d["x"])
    return np.stack([(d["y"][d["a"] == a] - cur[d["a"] == a]).mean(0) for a in range(4)])


def features(d, use_mem):
    f = [d["x"], np.eye(4, dtype=np.float32)[d["a"]]]
    if use_mem:
        f.append(d["mem"])
    return torch.tensor(np.concatenate(f, 1))


class Net(nn.Module):
    def __init__(self, din, hidden=128, two_stage=False):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.out = nn.Linear(hidden, NB)
        self.count = nn.Linear(hidden, 1) if two_stage else None

    def forward(self, f):
        h = self.body(f)
        # the count head reads detached features so its (large-scale) regression loss cannot swamp the ranking head
        return self.out(h), (self.count(h.detach()).squeeze(-1) if self.count is not None else None)


def _logit(p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def train_and_predict(kind, tr, te, seed=0, epochs=30, use_mem=False, hidden=128):
    """Returns predicted bits on te (np.float32 [n, 51])."""
    cur_tr, cur_te = cur_bits(tr["x"]), cur_bits(te["x"])
    ms = mean_shift_table(tr)
    if kind == "persistence":
        return cur_te
    if kind == "mean_shift":
        return ((cur_te + ms[te["a"]]) > 0.5).astype(np.float32)
    torch.manual_seed(seed)
    ftr, fte = features(tr, use_mem), features(te, use_mem)
    ytr = torch.tensor(tr["y"])
    two = kind in ("gcre", "gcre_thr")
    net = Net(ftr.shape[1], hidden, two_stage=two)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    prior_tr = torch.tensor(_logit(cur_tr + ms[tr["a"]])) if kind == "residual" else None
    prior_te = torch.tensor(_logit(cur_te + ms[te["a"]])) if kind == "residual" else None
    chg_tr = (ytr != torch.tensor(cur_tr)).float()
    g = torch.Generator().manual_seed(seed)
    n = len(ftr)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            lg, cnt = net(ftr[idx])
            if kind == "direct":
                loss = F.binary_cross_entropy_with_logits(lg, ytr[idx])
            elif kind == "residual":
                loss = F.binary_cross_entropy_with_logits(lg + prior_tr[idx], ytr[idx])
            else:  # gcre: change classifier + count regression
                loss = F.binary_cross_entropy_with_logits(lg, chg_tr[idx]) + 0.05 * F.mse_loss(cnt, chg_tr[idx].sum(1))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        lg, cnt = net(fte)
        if kind == "direct":
            return (lg > 0).float().numpy()
        if kind == "residual":
            return ((lg + prior_te) > 0).float().numpy()
        if kind == "gcre_thr":
            return np.abs(cur_te - (lg > 0).float().numpy()).astype(np.float32)
        k = cnt.round().clamp(0, NB).long()
        order = lg.argsort(1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(NB).expand_as(order))
        flip = (rank < k[:, None]).float().numpy()
        return np.abs(cur_te - flip).astype(np.float32)


def metrics(pred, te):
    y, cur = te["y"], cur_bits(te["x"])
    chg = y != cur
    pchg = pred != cur
    tp = float((chg & pchg & (pred == y)).sum())
    prec = tp / max(1.0, float(pchg.sum()))
    rec = tp / max(1.0, float(chg.sum()))
    return {"bit_acc": float((pred == y).mean()),
            "frame_exact": float((pred == y).all(1).mean()),
            "change_precision": prec, "change_recall": rec,
            "change_f1": 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec),
            "mean_true_changes": float(chg.sum(1).mean())}
