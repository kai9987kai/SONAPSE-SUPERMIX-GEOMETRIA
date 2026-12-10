"""Quantisation-aware training of compressed recurrent policies (Milestone 3).

WeightSpec kinds:
  dense           fp32 weights
  int{2,3,4,8}    per-row symmetric fake quantisation with FP16 scales, straight-through gradients
  bf<r>[+<r2>]    binary low-rank factors  diag(h) sign(U) diag(l) sign(V)^T diag(g)  (+ optional residual path),
                  straight-through sign, latent U, V kept in FP32 during training ("shadow weights": training-only
                  memory, NOT part of the deployed file; reported separately).

FactorGRU is the PICO GRU (gate order r, z, n) whose w_ih and w_hh use any WeightSpec; head is INT8, biases FP16.
`export()` writes a real GMTR file; deployment evaluation always reloads that file (geometria.policy.gru_numpy).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..compression import quant
from ..compression.binary_factor import BinaryFactorisation, BinaryPath, balanced_svd, dual_svid, joint_itq
from ..formats import gmtr


def ste_sign(x):
    s = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return x + (s - x).detach()


def fake_quant_rows(w, bits):
    qm = (1 << (bits - 1)) - 1
    s = (w.detach().abs().amax(1, keepdim=True) / qm).clamp_min(1e-12).half().float()
    q = torch.clamp(torch.round(w / s), -qm, qm) * s
    return w + (q - w).detach()


def fp16_ste(w):
    return w + (w.half().float() - w).detach()


def parse_spec(spec: str):
    if spec == "dense":
        return {"kind": "dense"}
    if spec.startswith("int"):
        return {"kind": "int", "bits": int(spec[3:])}
    if spec.startswith("bf"):
        r = [int(x) for x in spec[2:].split("+")]
        return {"kind": "bf", "ranks": r}
    raise ValueError(spec)


class BinaryFactorPath(nn.Module):
    def __init__(self, dout, din, r):
        super().__init__()
        self.U = nn.Parameter(torch.randn(dout, r) / r ** 0.25)
        self.V = nn.Parameter(torch.randn(din, r) / r ** 0.25)
        self.h = nn.Parameter(torch.ones(dout) / (r * din) ** 0.25)
        self.g = nn.Parameter(torch.ones(din) / (r * din) ** 0.25)
        self.l = nn.Parameter(torch.ones(r))

    @torch.no_grad()
    def init_from(self, p: BinaryPath, Up=None, Vp=None):
        """Latent U, V initialised to |values| that reproduce the stored signs (Dual-SVID magnitudes)."""
        U = torch.as_tensor(Up if Up is not None else p.U, dtype=torch.float32)
        V = torch.as_tensor(Vp if Vp is not None else p.V, dtype=torch.float32)
        self.U.copy_(U)
        self.V.copy_(V)
        self.h.copy_(torch.as_tensor(p.h, dtype=torch.float32))
        self.g.copy_(torch.as_tensor(p.g, dtype=torch.float32))
        self.l.copy_(torch.as_tensor(p.l, dtype=torch.float32))

    def weight(self):
        Us, Vs = ste_sign(self.U), ste_sign(self.V)
        h, l, g = fp16_ste(self.h), fp16_ste(self.l), fp16_ste(self.g)
        return (h[:, None] * Us * l) @ (Vs * g[:, None]).T

    def to_path(self) -> BinaryPath:
        f = lambda t: t.detach().half().float().numpy()  # noqa: E731
        sg = lambda t: np.where(t.detach().numpy() >= 0, 1, -1).astype(np.int8)  # noqa: E731
        return BinaryPath(h=f(self.h), U=sg(self.U), l=f(self.l), V=sg(self.V), g=f(self.g))


class QWeight(nn.Module):
    def __init__(self, dout, din, spec: str):
        super().__init__()
        self.spec, self.cfg = spec, parse_spec(spec)
        if self.cfg["kind"] == "bf":
            self.paths = nn.ModuleList([BinaryFactorPath(dout, din, min(r, dout, din)) for r in self.cfg["ranks"]])
        else:
            self.w = nn.Parameter(torch.randn(dout, din) / din ** 0.5)

    def forward(self):
        k = self.cfg["kind"]
        if k == "bf":
            return sum(p.weight() for p in self.paths)
        if k == "int":
            return fake_quant_rows(self.w, self.cfg["bits"])
        return self.w

    @torch.no_grad()
    def init_from_dense(self, W: np.ndarray, rotation="itq", seed=0):
        W = np.asarray(W, np.float64)
        if self.cfg["kind"] != "bf":
            self.w.copy_(torch.as_tensor(W, dtype=torch.float32))
            return
        R = W.copy()
        for p in self.paths:
            r = p.U.shape[1]
            Up, Vp, _ = balanced_svd(R, r)
            if rotation == "itq":
                Rot, _ = joint_itq(Up, Vp, 50, seed)
                Up, Vp = Up @ Rot, Vp @ Rot
            bp = dual_svid(Up, Vp)
            # latent magnitudes: |U'| scaled so sign() matches and the STE sees a meaningful margin
            p.init_from(bp, Up, Vp)
            R = R - bp.dense()

    def export(self, name):
        k = self.cfg["kind"]
        if k == "bf":
            return (name, "binfactor", BinaryFactorisation(paths=[p.to_path() for p in self.paths]))
        W = self.w.detach().numpy().astype(np.float32)
        if k == "int":
            return (name, f"int{self.cfg['bits']}_row", quant.quant_int_rows(W, self.cfg["bits"]))
        return (name, "f16", W)


class FactorGRU(nn.Module):
    def __init__(self, hidden, spec_ih="int4", spec_hh="int4", in_dim=55):
        super().__init__()
        H = self.H = hidden
        self.specs = (spec_ih, spec_hh)
        self.w_ih = QWeight(3 * H, in_dim, spec_ih)
        self.w_hh = QWeight(3 * H, H, spec_hh)
        self.b_ih = nn.Parameter(torch.zeros(3 * H))
        self.b_hh = nn.Parameter(torch.zeros(3 * H))
        self.head_w = nn.Parameter(torch.randn(4, H) / H ** 0.5)
        self.head_b = nn.Parameter(torch.zeros(4))

    @torch.no_grad()
    def init_from_tensors(self, T: dict, rotation="itq", seed=0):
        self.w_ih.init_from_dense(T["w_ih"], rotation, seed)
        self.w_hh.init_from_dense(T["w_hh"], rotation, seed)
        self.b_ih.copy_(torch.as_tensor(np.ravel(T["b_ih"])))
        self.b_hh.copy_(torch.as_tensor(np.ravel(T["b_hh"])))
        self.head_w.copy_(torch.as_tensor(T["head_w"]))
        self.head_b.copy_(torch.as_tensor(np.ravel(T["head_b"])))

    def _weights(self):
        return (self.w_ih(), self.w_hh(), fp16_ste(self.b_ih), fp16_ste(self.b_hh), fake_quant_rows(self.head_w, 8),
                fp16_ste(self.head_b))

    def _cell(self, gi, h, Whh, bhh):
        H = self.H
        gh = h @ Whh.T + bhh
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        return (1 - z) * n + z * h

    def forward(self, X):
        Wih, Whh, bih, bhh, hw, hb = self._weights()
        GI = X @ Wih.T + bih
        h = X.new_zeros(X.shape[0], self.H)
        outs = []
        for t in range(X.shape[1]):
            h = self._cell(GI[:, t], h, Whh, bhh)
            outs.append(h)
        return torch.stack(outs, 1) @ hw.T + hb

    def reset(self, batch=1):
        self._h = torch.zeros(batch, self.H)
        with torch.no_grad():
            self._w = self._weights()

    @torch.no_grad()
    def step(self, obs):
        Wih, Whh, bih, bhh, hw, hb = self._w
        x = torch.as_tensor(np.asarray(obs, np.float32))
        self._h = self._cell(x @ Wih.T + bih, self._h, Whh, bhh)
        return (self._h @ hw.T + hb).argmax(-1).numpy()

    def export(self, meta=None) -> bytes:
        ts = [self.w_ih.export("w_ih"), self.w_hh.export("w_hh"),
              ("head_w", "int8_row", quant.quant_int_rows(self.head_w.detach().numpy(), 8))]
        for b in ("b_ih", "b_hh", "head_b"):
            ts.append((b, "f16", getattr(self, b).detach().numpy()))
        return gmtr.write(ts, model={"kind": "gru", "hidden": self.H, "specs": list(self.specs)}, meta=meta or {})

    def shadow_param_bytes(self):
        """FP32 training-state bytes (latent weights), which are NOT deployed."""
        return 4 * sum(p.numel() for p in self.parameters())
