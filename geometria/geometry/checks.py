"""Runtime self-checks behind `geometria geometry check` (the pytest suite covers more cases)."""
from __future__ import annotations

import numpy as np

from . import exterior as E


def run_all(seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    u, v = rng.standard_normal((2, 64, 16))
    out["antisymmetry"] = float(np.abs(E.wedge_np(u, v) + E.wedge_np(v, u)).max())
    out["self_wedge_zero"] = float(np.abs(E.wedge_np(u, u)).max())
    A, B = rng.standard_normal((2, 12, 16))
    lhs = E.factorised_wedge_np(u, v, A, B)
    rhs = E.wedge_np(u, v) @ E.wedge_np(A, B).T
    out["factorised_identity"] = float(np.abs(lhs - rhs).max())
    out["plucker_relations"] = float(np.abs(E.plucker_relations_np(E.wedge_np(u[:4, :6], v[:4, :6]), 6)).max())
    try:
        import torch
        from .mixer import CausalGrassmannMixer
        torch.manual_seed(seed)
        m = CausalGrassmannMixer(16, r=6, offsets=(1, 2, 4), mode="factorised", adaptive_offsets=True)
        x = torch.randn(2, 20, 16)
        with torch.no_grad():
            y_full = m(x)
            y_pre = m(x[:, :11])
        out["prefix_invariance"] = float((y_full[:, :11] - y_pre).abs().max())
    except ImportError:
        out["prefix_invariance"] = None
    return {k: {"max_abs": v, "ok": v is None or v < 1e-5} for k, v in out.items()}
