"""Strictly causal multiscale Grassmann mixing (PyTorch).

Status: implemented; causality, prefix invariance and streaming/batch parity are tested. Task value not yet evaluated.

Relation to prior work: follows the layer structure of Zhang (arXiv 2512.19428) as implemented in the independent
reproduction Infatoshi/grassmann-flows (src/models/grassmann_v4.py @ 67efbc1, MIT): reduce -> Plücker over
backward offsets -> L2 normalise -> shared projection -> average over valid offsets -> gate on [h; g] -> blend.
Differences (all opt-in or documented):
  * mode="symmetric" is an ABLATION CONTROL: same parameters as "factorised" but the features are
    (a·u)(b·v) + (b·u)(a·v), i.e. symmetric, so it tests whether antisymmetry itself matters;
  * mode="factorised" replaces the N = r(r-1)/2 coordinates with K learned decomposable read-outs (see exterior.py);
  * adaptive_offsets=True learns a softmax weighting over offsets instead of a plain average;
  * a streaming `step()` API with a ring buffer, for recurrent agents;
  * LayerNorm/dropout are left to the caller.
Causality: every offset delta >= 1 reads z[t - delta]; positions t < delta are masked out (not zero-padded into the
average). Offsets <= 0 are rejected at construction time.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .exterior import n_plucker, plucker_indices


class CausalGrassmannMixer(nn.Module):
    def __init__(self, d_model: int, r: int = 8, offsets: Sequence[int] = (1, 2, 4), mode: str = "full",
                 k_features: int | None = None, adaptive_offsets: bool = False, normalise: bool = True,
                 gate: bool = True, eps: float = 1e-6):
        super().__init__()
        offsets = tuple(int(o) for o in offsets)
        if not offsets or min(offsets) < 1:
            raise ValueError("offsets must be positive integers (strictly causal)")
        if mode not in ("full", "factorised", "symmetric"):
            raise ValueError(mode)
        self.d_model, self.r, self.offsets, self.mode = d_model, r, offsets, mode
        self.normalise, self.use_gate, self.eps = normalise, gate, eps
        self.max_offset = max(offsets)
        self.red = nn.Linear(d_model, r)
        if mode == "full":
            self.n_feat = n_plucker(r)
            i, j = plucker_indices(r)
            self.register_buffer("idx_i", torch.as_tensor(i, dtype=torch.long), persistent=False)
            self.register_buffer("idx_j", torch.as_tensor(j, dtype=torch.long), persistent=False)
        else:
            self.n_feat = int(k_features or max(2, r))
            self.A = nn.Parameter(torch.randn(self.n_feat, r) / r ** 0.5)
            self.B = nn.Parameter(torch.randn(self.n_feat, r) / r ** 0.5)
        self.proj = nn.Linear(self.n_feat, d_model)
        self.offset_logits = nn.Parameter(torch.zeros(len(offsets))) if adaptive_offsets else None
        self.gate = nn.Linear(2 * d_model, d_model) if gate else None

    # -------------------------------------------------------------------------------------------------- features
    def pair_features(self, z_now, z_past):
        if self.mode == "full":
            f = z_now[..., self.idx_i] * z_past[..., self.idx_j] - z_now[..., self.idx_j] * z_past[..., self.idx_i]
        elif self.mode == "factorised":
            f = (z_now @ self.A.T) * (z_past @ self.B.T) - (z_now @ self.B.T) * (z_past @ self.A.T)
        else:
            f = (z_now @ self.A.T) * (z_past @ self.B.T) + (z_now @ self.B.T) * (z_past @ self.A.T)
        if self.normalise:
            n = f.norm(dim=-1, keepdim=True)
            f = torch.where(n < self.eps, torch.zeros_like(f), f / n.clamp_min(self.eps))
        return f

    def _offset_weights(self, valid):  # valid: (T, n_off) bool
        logits = self.offset_logits if self.offset_logits is not None else torch.zeros(valid.shape[-1], device=valid.device)
        logits = logits.expand_as(valid).masked_fill(~valid, float("-inf"))
        w = torch.softmax(logits, dim=-1)
        return torch.nan_to_num(w, nan=0.0)  # rows with no valid offset (t = 0) get all-zero weights

    def _combine(self, h, g):
        if self.gate is None:
            return h + g
        a = torch.sigmoid(self.gate(torch.cat([h, g], dim=-1)))
        return a * h + (1 - a) * g

    # -------------------------------------------------------------------------------------------------- batch
    def forward(self, h):
        """h: (B, T, D) -> (B, T, D). Output at t depends only on h[:, :t+1]."""
        Bsz, T, _ = h.shape
        z = self.red(h)
        t_idx = torch.arange(T, device=h.device)
        valid = torch.stack([t_idx >= d for d in self.offsets], dim=-1)  # (T, n_off)
        w = self._offset_weights(valid)  # (T, n_off)
        g = h.new_zeros(Bsz, T, self.d_model)
        for k, d in enumerate(self.offsets):
            if d >= T:
                continue
            feat = self.pair_features(z[:, d:], z[:, :-d])  # rows t = d..T-1 pair with t-d
            gd = self.proj(feat)
            g[:, d:] = g[:, d:] + w[d:, k, None] * gd
        return self._combine(h, g)

    # -------------------------------------------------------------------------------------------------- streaming
    def init_cache(self, batch: int, device=None):
        return {"z": torch.zeros(batch, self.max_offset, self.r, device=device), "t": 0}

    def step(self, h_t, cache):
        """One streaming step. h_t: (B, D). cache['z'][:, k] holds z at time t-1-k."""
        z_t = self.red(h_t)
        t = cache["t"]
        valid = torch.tensor([[t >= d for d in self.offsets]], device=h_t.device)
        w = self._offset_weights(valid)[0]
        g = h_t.new_zeros(h_t.shape[0], self.d_model)
        for k, d in enumerate(self.offsets):
            if t >= d:
                g = g + w[k] * self.proj(self.pair_features(z_t, cache["z"][:, d - 1]))
        new_z = torch.cat([z_t[:, None], cache["z"][:, :-1]], dim=1)
        return self._combine(h_t, g), {"z": new_z, "t": t + 1}

    def extra_repr(self):
        return f"d={self.d_model}, r={self.r}, offsets={self.offsets}, mode={self.mode}, features={self.n_feat}"


def mixer_param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def mixer_flops_per_token(d_model: int, r: int, n_offsets: int, mode: str, k_features: int | None = None,
                          gate: bool = True) -> dict:
    """Multiply-accumulate estimate per token (excluding nonlinearities). Accounts for rank, offsets and width."""
    red = d_model * r
    if mode == "full":
        nf = n_plucker(r)
        feat = 2 * nf
    else:
        nf = int(k_features or max(2, r))
        feat = 4 * nf * r + 2 * nf
    proj = nf * d_model
    gate_c = 2 * d_model * d_model if gate else 0
    return {"reduce": red, "features": n_offsets * feat, "project": n_offsets * proj, "gate": gate_c,
            "total": red + n_offsets * (feat + proj) + gate_c, "n_features": nf}
