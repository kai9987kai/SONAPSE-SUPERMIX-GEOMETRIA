"""NumPy GRU agent whose weight matrices may be dense arrays OR binary factorisations.

Same math and gate order as SONAPSE-PICO / ASCENT `GRUAgent` (PyTorch order r, z, n). When a matrix is a
BinaryFactorisation, the product is computed as h ⊙ (U (l ⊙ (V^T (g ⊙ x)))) per path: no dense matrix is built.
"""
from __future__ import annotations

import numpy as np

from ..compression.binary_factor import BinaryFactorisation


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _mm(x, W):
    """x @ W^T for dense W (dout, din) or a BinaryFactorisation of W."""
    if isinstance(W, BinaryFactorisation):
        return W.matvec(x).astype(np.float32)
    return x @ W.T


class FactorGRUAgent:
    def __init__(self, T: dict, name="gru-factor"):
        self.T = T
        self.H = (T["w_hh"].paths[0].V.shape[0] if isinstance(T["w_hh"], BinaryFactorisation) else T["w_hh"].shape[1])
        self.name = name

    def reset(self, batch=1):
        self.h = np.zeros((batch, self.H), np.float32)

    def step(self, obs):
        x = np.asarray(obs, np.float32)
        if x.ndim == 1:
            x = x[None]
        T, H = self.T, self.H
        gi = _mm(x, T["w_ih"]) + T["b_ih"].reshape(-1)
        gh = _mm(self.h, T["w_hh"]) + T["b_hh"].reshape(-1)
        r = _sig(gi[:, :H] + gh[:, :H])
        z = _sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        self.h = ((1 - z) * n + z * self.h).astype(np.float32)
        self.logits = _mm(self.h, T["head_w"]) + T["head_b"].reshape(-1)
        return self.logits.argmax(-1)
