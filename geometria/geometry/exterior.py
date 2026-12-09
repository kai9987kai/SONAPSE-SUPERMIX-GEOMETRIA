"""Exterior-algebra primitives for GEOMETRIA (NumPy reference + PyTorch versions).

Status: implemented and unit/property tested. No claim is made here that any of these operators improves a model;
that is what the experiments are for.

Definitions (r = reduced dimension, N = r(r-1)/2):
  Plücker coordinates of the 2-blade u ∧ v:  p_ij = u_i v_j - u_j v_i,  i < j   (N numbers)
  Antisymmetry: u ∧ v = -(v ∧ u);  u ∧ u = 0.
  Factorised antisymmetric feature (never materialises the N coordinates):
      g_k(u, v) = (a_k·u)(b_k·v) - (b_k·u)(a_k·v)
  Identity used in the tests: g_k(u, v) = <a_k ∧ b_k, u ∧ v>  (Euclidean inner product of Plücker vectors).
  So the factorised operator is a rank-limited linear read-out of the full Plücker vector restricted to decomposable
  read-out directions. Cost O(K r) per pair instead of O(r^2) for the full coordinates.
"""
from __future__ import annotations

import numpy as np

try:  # torch is optional for the NumPy reference path
    import torch
except Exception:  # noqa: BLE001
    torch = None


def n_plucker(r: int) -> int:
    """Number of Plücker coordinates of a 2-blade in R^r."""
    if r < 2:
        raise ValueError("projection dimension must be >= 2")
    return r * (r - 1) // 2


def plucker_indices(r: int):
    i, j = np.triu_indices(r, k=1)
    return i, j


# ----------------------------------------------------------------------------------------------- NumPy reference
def wedge_np(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Plücker coordinates of u ∧ v over the last axis. Shapes (..., r) -> (..., r(r-1)/2)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if u.shape != v.shape:
        raise ValueError(f"shape mismatch {u.shape} vs {v.shape}")
    i, j = plucker_indices(u.shape[-1])
    return u[..., i] * v[..., j] - u[..., j] * v[..., i]


def wedge_matrix_np(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Antisymmetric r x r matrix  u v^T - v u^T."""
    return np.einsum("...i,...j->...ij", u, v) - np.einsum("...i,...j->...ij", v, u)


def normalise_plucker_np(p: np.ndarray, eps: float = 1e-8):
    """L2-normalise Plücker vectors. Returns (p_hat, degenerate_mask). A degenerate blade (parallel or zero inputs,
    ||p|| < eps) maps to the zero vector rather than to an arbitrary direction."""
    n = np.linalg.norm(p, axis=-1, keepdims=True)
    deg = n[..., 0] < eps
    out = np.where(n < eps, 0.0, p / np.maximum(n, eps))
    return out, deg


def plucker_relations_np(p: np.ndarray, r: int) -> np.ndarray:
    """Residuals of the quadratic Plücker relations p_ij p_kl - p_ik p_jl + p_il p_jk for all i<j<k<l.
    They vanish (up to rounding) iff p is decomposable, i.e. really is some u ∧ v."""
    idx = {}
    for n, (a, b) in enumerate(zip(*plucker_indices(r))):
        idx[(int(a), int(b))] = n
    res = []
    for i in range(r):
        for j in range(i + 1, r):
            for k in range(j + 1, r):
                for l in range(k + 1, r):
                    res.append(p[..., idx[(i, j)]] * p[..., idx[(k, l)]] - p[..., idx[(i, k)]] * p[..., idx[(j, l)]]
                               + p[..., idx[(i, l)]] * p[..., idx[(j, k)]])
    return np.stack(res, axis=-1) if res else np.zeros(p.shape[:-1] + (0,))


def factorised_wedge_np(u: np.ndarray, v: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """g_k(u,v) = (a_k·u)(b_k·v) - (b_k·u)(a_k·v). A, B: (K, r). Returns (..., K)."""
    au, bv, bu, av = u @ A.T, v @ B.T, u @ B.T, v @ A.T
    return au * bv - bu * av


def orthonormal_basis_np(M: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis (columns) of span(M's columns); rank-deficient columns are dropped."""
    q, s, _ = np.linalg.svd(np.asarray(M, np.float64), full_matrices=False)
    k = int((s > tol * max(1.0, s[0] if s.size else 0.0)).sum())
    return q[:, :k]


def principal_angles_np(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Principal angles (radians, ascending) between span(A) and span(B); A: (n, p), B: (n, q)."""
    qa, qb = orthonormal_basis_np(A), orthonormal_basis_np(B)
    if qa.shape[1] == 0 or qb.shape[1] == 0:
        raise ValueError("degenerate subspace (rank 0)")
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.arccos(np.clip(s, -1.0, 1.0))


def grassmann_distance_np(A: np.ndarray, B: np.ndarray, kind: str = "geodesic") -> float:
    """Distance between subspaces of equal dimension. geodesic = ||theta||_2, chordal = ||sin theta||_2."""
    th = principal_angles_np(A, B)
    if kind == "geodesic":
        return float(np.linalg.norm(th))
    if kind == "chordal":
        return float(np.linalg.norm(np.sin(th)))
    raise ValueError(kind)


def oriented_similarity_np(u1, v1, u2, v2, eps=1e-12) -> float:
    """Cosine between the oriented 2-blades u1∧v1 and u2∧v2 (sign flips when orientation flips)."""
    p, q = wedge_np(u1, v1), wedge_np(u2, v2)
    d = np.linalg.norm(p) * np.linalg.norm(q)
    return float(p @ q / d) if d > eps else 0.0


# ----------------------------------------------------------------------------------------------- PyTorch versions
def _need_torch():
    if torch is None:
        raise ImportError("PyTorch is required for this function (pip install torch)")


def wedge(u, v):
    """Torch Plücker coordinates over the last axis (allocates (..., N))."""
    _need_torch()
    r = u.shape[-1]
    i, j = (torch.as_tensor(x, device=u.device) for x in plucker_indices(r))
    return u[..., i] * v[..., j] - u[..., j] * v[..., i]


def normalise_plucker(p, eps: float = 1e-8):
    _need_torch()
    n = p.norm(dim=-1, keepdim=True)
    return torch.where(n < eps, torch.zeros_like(p), p / n.clamp_min(eps))


def factorised_wedge(u, v, A, B):
    """Torch version of g_k(u,v); A, B: (K, r). No (..., N) intermediate is allocated."""
    _need_torch()
    return (u @ A.T) * (v @ B.T) - (u @ B.T) * (v @ A.T)
