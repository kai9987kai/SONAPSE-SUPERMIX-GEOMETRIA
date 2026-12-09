"""Spectral diagnostics for compression planning. Implemented and tested.

`hypercube_alignment` and `energy_retention` are definitions chosen for this project (documented below). They are
not claimed to equal the "spectral energy gain" defined in LittleBit-2.
"""
from __future__ import annotations

import numpy as np


def singular_values(W):
    return np.linalg.svd(np.asarray(W, np.float64), compute_uv=False)


def stable_rank(W) -> float:
    s = singular_values(W)
    return float((s ** 2).sum() / max(s[0] ** 2, 1e-300))


def energy_at_rank(W, k: int) -> float:
    """Fraction of ||W||_F^2 captured by the best rank-k approximation (Eckart–Young)."""
    s2 = singular_values(W) ** 2
    return float(s2[:k].sum() / max(s2.sum(), 1e-300))


def energy_retention(W, W_hat) -> float:
    """1 - ||W - W_hat||_F^2 / ||W||_F^2 (can be negative for a bad approximation)."""
    W = np.asarray(W, np.float64)
    return float(1.0 - np.sum((W - W_hat) ** 2) / max(np.sum(W ** 2), 1e-300))


def rel_error(W, W_hat) -> float:
    W = np.asarray(W, np.float64)
    return float(np.linalg.norm(W - W_hat) / max(np.linalg.norm(W), 1e-300))


def hypercube_alignment(X) -> float:
    """Mean over entries-per-column of ||x||_1 / (sqrt(n) ||x||_2) ∈ (0, 1]; equals 1 iff all entries of each column
    have equal magnitude (the column points at a hypercube vertex), i.e. sign() loses only a scale."""
    X = np.asarray(X, np.float64)
    n = X.shape[0]
    num = np.abs(X).sum(0)
    den = np.sqrt(n) * np.linalg.norm(X, axis=0)
    return float(np.mean(num / np.maximum(den, 1e-300)))


def describe(W) -> dict:
    s = singular_values(W)
    out = {"shape": list(np.shape(W)), "params": int(np.size(W)), "stable_rank": stable_rank(W),
           "sigma_max": float(s[0]), "sigma_min": float(s[-1])}
    for k in (1, 2, 4, 8, 16, 32, 64):
        if k <= s.size:
            out[f"energy@{k}"] = energy_at_rank(W, k)
    return out
