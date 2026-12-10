"""Behaviour cloning + DAgger against the non-privileged MapperExpert (PyTorch, CPU).

Round 0 executes expert actions (beta = 1); later rounds execute the student's action with probability 1 - beta,
labelling every visited state with the expert's action. Training episodes are drawn from the `train` split only.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from ..baselines import rollout
from ..baselines.ascent_vendor.env import GridWorld
from ..baselines.ascent_vendor.experts import MapperExpert


def collect(seeds, student=None, beta=1.0, rng=None):
    rng = rng or np.random.default_rng(0)
    envs = [GridWorld(int(s)) for s in seeds]
    B, Tm = len(envs), max(e.max_steps for e in envs)
    X = np.zeros((B, Tm, 55), np.float32)
    A = np.zeros((B, Tm), np.int64)
    M = np.zeros((B, Tm), bool)
    ex = [MapperExpert(seed=int(s)) for s in seeds]
    if student is not None:
        student.reset(B)
    for t in range(Tm):
        alive = [i for i, e in enumerate(envs) if not e.done]
        if not alive:
            break
        obs = np.stack([e.obs() for e in envs])
        sa = student.step(obs) if student is not None else None
        for i in alive:
            ex[i].observe(obs[i])
            lab = ex[i].act()
            X[i, t], A[i, t], M[i, t] = obs[i], lab, True
            a = lab if (student is None or rng.random() < beta) else int(sa[i])
            ex[i].commit(a)
            envs[i].step(a)
    return {"X": X, "A": A, "M": M}


def teacher_logits(T, X):
    """Teacher-forced logits of a NumPy GRU teacher (PICO tensor dict) on observation sequences X (B, T, 55)."""
    from ..baselines.ascent_vendor.policy import GRUAgent
    ag = GRUAgent(T)
    ag.reset(X.shape[0])
    L = np.zeros(X.shape[:2] + (4,), np.float32)
    for t in range(X.shape[1]):
        ag.step(X[:, t])
        L[:, t] = ag.logits
    return L


def _cat(ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def train_epochs(model, data, epochs, lr, batch, rng, opt=None, w_kd=0.0, kd_T=2.0):
    opt = opt or torch.optim.Adam(model.parameters(), lr=lr)
    N = len(data["X"])
    losses = []
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(N)
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            m = torch.as_tensor(data["M"][idx])
            tl = int(m.any(0).nonzero().max()) + 1
            x = torch.as_tensor(data["X"][idx, :tl])
            a = torch.as_tensor(data["A"][idx, :tl])
            mf = m[:, :tl].float()
            out = model(x)
            ce = F.cross_entropy(out.reshape(-1, 4), a.reshape(-1), reduction="none").reshape(mf.shape)
            loss = (ce * mf).sum() / mf.sum().clamp_min(1)
            if w_kd > 0 and "L" in data:
                tl_ = torch.as_tensor(data["L"][idx, :tl])
                kl = F.kl_div(F.log_softmax(out / kd_T, -1), F.softmax(tl_ / kd_T, -1), reduction="none").sum(-1)
                loss = loss + w_kd * kd_T ** 2 * (kl * mf).sum() / mf.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
    model.eval()
    return opt, float(np.mean(losses[-20:])) if losses else float("nan")


def dagger(model, seed, rounds=4, episodes_per_round=768, epochs=8, lr=3e-3, batch=64, beta0=1.0, beta_decay=0.5,
           max_episodes=4000, log=None, teacher_T=None, w_kd=0.0, kd_T=2.0, seed_offset=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lo, hi = rollout.SPLITS["train"]
    # disjoint seed blocks per (training seed, round) so arms with the same training seed see identical expert data
    data, hist, opt = [], [], None
    t0 = time.time()
    for r in range(rounds):
        base = lo + seed_offset + (seed * rounds + r) * episodes_per_round
        assert base + episodes_per_round <= hi
        seeds = np.arange(base, base + episodes_per_round)
        beta = beta0 * beta_decay ** r if r > 0 else 1.0
        d = collect(seeds, None if r == 0 else model, beta, rng)
        if teacher_T is not None:
            d["L"] = teacher_logits(teacher_T, d["X"])
        data.append(d)
        D = _cat(data)
        if len(D["X"]) > max_episodes:
            D = {k: v[-max_episodes:] for k, v in D.items()}
        opt, loss = train_epochs(model, D, epochs, lr, batch, rng, opt, w_kd, kd_T)
        hist.append({"round": r, "beta": beta, "episodes": int(len(D["X"])), "loss": loss, "t": round(time.time() - t0, 1)})
        if log:
            log(hist[-1])
    return hist
