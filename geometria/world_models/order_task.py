"""Temporal-order memory task and recurrent cells for the "Grassmann inside the recurrence" test.

Task (new for GEOMETRIA; modelled on SONAPSE-PICO2 P2-014 v2, where a plain GRU hit a 100% ceiling on cue recall):
two marked cues A then B (A != B, K symbols) appear at random times inside a window of length `delay`; distractor
cues appear in the same one-hot channel without the marker (p = 0.3 per step), plus 8 noise bits. At the final step
a decide bit is set; the target is the ORDERED pair (A, B): K(K-1) classes (12 for K=4, chance 8.3%).
Order is an antisymmetric relation, which is where an exterior-product feature could plausibly help.

Cells (all take x_t, h_{t-1}):
  gru            torch GRUCell
  lstm           torch LSTMCell (state = [h, c])
  grass_gru      GRUCell whose input is [x_t, W_o · φ(P_x x_t, P_h h_{t-1})], φ = factorised wedge (antisymmetric)
  sym_gru        same with the symmetric product (ablation control: same parameters)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

K, NOISE = 4, 8
D = K + 1 + NOISE + 1
N_CLASSES = K * (K - 1)


def pair_class(a, b):
    """Ordered pair (a, b), a != b  ->  class in [0, K(K-1))."""
    return a * (K - 1) + (b - (b > a).long())


def batch(n, delay, g):
    T = delay + 2
    x = torch.zeros(n, T, D)
    a = torch.randint(0, K, (n,), generator=g)
    b = (a + torch.randint(1, K, (n,), generator=g)) % K
    flash = torch.rand(n, T, generator=g) < 0.3
    fc = torch.randint(0, K, (n, T), generator=g)
    x[:, :, :K] = F.one_hot(fc, K).float() * flash[..., None]
    t1 = torch.randint(0, max(1, delay // 2), (n,), generator=g)
    t2 = t1 + 1 + (torch.rand(n, generator=g) * (delay - t1 - 1).clamp(min=1)).long()
    t2 = torch.minimum(t2, torch.full_like(t2, T - 2))
    ar = torch.arange(n)
    x[ar, t1, :K] = F.one_hot(a, K).float(); x[ar, t1, K] = 1
    x[ar, t2, :K] = F.one_hot(b, K).float(); x[ar, t2, K] = 1
    x[:, -1, :K] = 0; x[:, -1, K] = 0
    x[:, :, K + 1:K + 1 + NOISE] = (torch.rand(n, T, NOISE, generator=g) < 0.5).float()
    x[:, -1, -1] = 1
    return x, pair_class(a, b)


class WedgeGRUCell(nn.Module):
    def __init__(self, H, r=4, k=6, antisym=True):
        super().__init__()
        self.Px, self.Ph = nn.Linear(D, r, bias=False), nn.Linear(H, r, bias=False)
        self.A = nn.Parameter(torch.randn(k, r) / r ** 0.5)
        self.B = nn.Parameter(torch.randn(k, r) / r ** 0.5)
        self.Wo = nn.Linear(k, k)
        self.antisym = antisym
        self.cell = nn.GRUCell(D + k, H)

    def forward(self, x, h):
        u, v = self.Px(x), self.Ph(h)
        f = (u @ self.A.T) * (v @ self.B.T)
        f = f - (u @ self.B.T) * (v @ self.A.T) if self.antisym else f + (u @ self.B.T) * (v @ self.A.T)
        return self.cell(torch.cat([x, torch.tanh(self.Wo(f))], -1), h)


class SeqModel(nn.Module):
    def __init__(self, kind, H, **kw):
        super().__init__()
        self.kind, self.H = kind, H
        if kind == "gru":
            self.cell = nn.GRUCell(D, H)
        elif kind == "lstm":
            self.cell = nn.LSTMCell(D, H)
        elif kind in ("grass_gru", "sym_gru"):
            self.cell = WedgeGRUCell(H, antisym=kind == "grass_gru", **kw)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(H, N_CLASSES)

    def forward(self, x):
        h = x.new_zeros(x.shape[0], self.H)
        c = x.new_zeros(x.shape[0], self.H)
        for t in range(x.shape[1]):
            if self.kind == "lstm":
                h, c = self.cell(x[:, t], (h, c))
            else:
                h = self.cell(x[:, t], h)
        return self.head(h)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def matched_H(kind, target, **kw):
    best = None
    for H in range(4, 128):
        p = n_params(SeqModel(kind, H, **kw))
        if best is None or abs(p - target) < abs(best[1] - target):
            best = (H, p)
    return best[0]
