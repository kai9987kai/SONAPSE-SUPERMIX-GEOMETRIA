"""Recurrent GridWorld policies for Milestone 2 (PyTorch).

GeoGRUPolicy: GRU over observations; optionally a CausalGrassmannMixer applied to the sequence of hidden states
before the action head (a causal read-out over hidden-state history; the recurrence itself is unchanged).
Without a mixer this is exactly the PICO GRU (same gate order as the .pico runtime).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..geometry.mixer import CausalGrassmannMixer

IN_DIM, N_ACT = 55, 4


class GeoGRUPolicy(nn.Module):
    def __init__(self, hidden: int, mixer: dict | None = None):
        super().__init__()
        self.H = hidden
        self.cell = nn.GRUCell(IN_DIM, hidden)
        self.mixer = CausalGrassmannMixer(hidden, **mixer) if mixer else None
        self.head = nn.Linear(hidden, N_ACT)
        self.mixer_cfg = mixer

    def forward(self, X):
        """X: (B, T, 55) -> logits (B, T, 4). Teacher-forced over a whole episode."""
        B, T, _ = X.shape
        h = X.new_zeros(B, self.H)
        hs = []
        for t in range(T):
            h = self.cell(X[:, t], h)
            hs.append(h)
        Hs = torch.stack(hs, 1)
        if self.mixer is not None:
            Hs = self.mixer(Hs)
        return self.head(Hs)

    # streaming API compatible with geometria.baselines.rollout
    def reset(self, batch=1):
        self._h = torch.zeros(batch, self.H)
        self._cache = self.mixer.init_cache(batch) if self.mixer is not None else None

    @torch.no_grad()
    def step(self, obs):
        x = torch.as_tensor(np.asarray(obs, np.float32))
        self._h = self.cell(x, self._h)
        out = self._h
        if self.mixer is not None:
            out, self._cache = self.mixer.step(out, self._cache)
        return self.head(out).argmax(-1).numpy()


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def matched_hidden(target_params: int, mixer: dict, lo=4, hi=512) -> int:
    """Largest-agreement hidden size for a GRU+mixer model to match `target_params`."""
    best = None
    for H in range(lo, hi + 1):
        p = n_params(GeoGRUPolicy(H, mixer))
        if best is None or abs(p - target_params) < abs(best[1] - target_params):
            best = (H, p)
    return best[0]


@torch.no_grad()
def int8_fake_quant_(model: nn.Module):
    """Round every 2-D weight to per-row symmetric INT8 with FP16 scales and every other tensor to FP16, in place,
    so evaluation sees the values that an INT8 export would store."""
    for p in model.parameters():
        if p.ndim == 2:
            s = (p.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12).half().float()
            p.copy_(torch.clamp(torch.round(p / s), -127, 127) * s)
        else:
            p.copy_(p.half().float())
    return model


def int8_export_bytes(model: nn.Module) -> dict:
    """Exact GMTR file size of an INT8-row / FP16 export of this model."""
    from ..compression import quant
    from ..formats import gmtr
    ts = []
    for name, p in model.named_parameters():
        a = p.detach().numpy().astype(np.float32)
        if a.ndim == 2:
            ts.append((name, "int8_row", quant.quant_int_rows(a, 8)))
        else:
            ts.append((name, "f16", a))
    data = gmtr.write(ts, model={"hidden": model.H, "mixer": model.mixer_cfg})
    return {"file_bytes": len(data), "data": data}
