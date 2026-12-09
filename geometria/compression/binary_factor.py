"""Binary low-rank weight factorisation (LittleBit-inspired) and latent rotation (LittleBit-2-inspired).

INDEPENDENTLY WRITTEN from the published equations; no code was copied from SamsungLabs/LittleBit (CC BY-NC 4.0).
See docs/LICENSING_AUDIT.md.

Form (Lee et al., arXiv 2506.13771, Eq. 4):
    W_hat = diag(h) · U_sign · diag(l) · V_sign^T · diag(g),   U_sign ∈ {±1}^{dout×r}, V_sign ∈ {±1}^{din×r}
Forward without dense reconstruction (their Eq. 5):  y = h ⊙ (U_sign (l ⊙ (V_sign^T (g ⊙ x))))
Dual-SVID initialisation (their Eqs. 6-8): signs of the balanced truncated-SVD factors U' = U_r S^½, V' = V_r S^½;
    |U'| ≈ h l_u^T and |V'| ≈ g l_v^T by rank-1 SVD; l = l_u ⊙ l_v.
    The rank-1 normalisation is not specified in the paper; here each rank-1 term σ a b^T is split as
    (√σ|a|)(√σ|b|)^T.  [our choice]
Residual compensation (their Eqs. 9-10): a second path initialised by Dual-SVID on W - W_hat_pri.
Optional closed-form refinement (our addition, not in the paper): alternating least squares on l, h, g with signs
fixed. Each sub-problem is linear.

Latent rotation (Lee & Kim, arXiv 2603.00042): U V^T = (U R)(V R)^T for any orthogonal R, so R can be chosen to make
the factors easier to binarise. Here: a joint ITQ (Gong & Lazebnik 2011 style) on the row-stacked, per-factor
RMS-normalised matrix X = [U'/c_u; V'/c_v]: alternate B = sign(X R) and R = P Q^T where X^T B = P Σ Q^T.
This is our reading of "Joint-ITQ"; the paper's exact procedure may differ and has not been reproduced.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .quant import pack_signs, SCALE_DTYPE


def _sgn(x):
    return np.where(x >= 0, 1, -1).astype(np.int8)


def balanced_svd(W: np.ndarray, rank: int):
    U, S, Vt = np.linalg.svd(np.asarray(W, np.float64), full_matrices=False)
    r = int(min(rank, S.size))
    rs = np.sqrt(S[:r])
    return U[:, :r] * rs, Vt[:r].T * rs, S


def _rank1_pos(M):
    """Nonnegative rank-1 factors a b^T ≈ M for an elementwise-nonnegative M (Perron vector, split √σ)."""
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    a, b = np.abs(u[:, 0]) * np.sqrt(s[0]), np.abs(vt[0]) * np.sqrt(s[0])
    return a, b


@dataclass
class BinaryPath:
    h: np.ndarray  # (dout,)
    U: np.ndarray  # (dout, r) int8 ±1
    l: np.ndarray  # (r,)
    V: np.ndarray  # (din, r) int8 ±1
    g: np.ndarray  # (din,)

    @property
    def rank(self):
        return self.U.shape[1]

    def dense(self):
        return (self.h[:, None] * self.U.astype(np.float64)) @ (self.l[:, None] * (self.V.astype(np.float64) * self.g[:, None]).T)

    def matvec(self, x):
        """x: (..., din) -> (..., dout) using only sign matrices and scale vectors (no dout×din matrix)."""
        t = (x * self.g) @ self.V.astype(np.float32)
        t = t * self.l
        return (t @ self.U.T.astype(np.float32)) * self.h

    def cast_scales(self, dtype=SCALE_DTYPE):
        """Round scales to their storage dtype so evaluation sees exactly what is exported."""
        return BinaryPath(self.h.astype(dtype).astype(np.float32), self.U, self.l.astype(dtype).astype(np.float32),
                          self.V, self.g.astype(dtype).astype(np.float32))

    def storage_bits(self, scale_bits=16):
        dout, r = self.U.shape
        din = self.V.shape[0]
        return {"sign_bits": r * (dout + din), "scale_bits": scale_bits * (dout + din + r)}

    def to_bytes(self):
        """Exact payload bytes: packed U signs, packed V signs, fp16 h, l, g."""
        return (pack_signs(self.U) + pack_signs(self.V) + self.h.astype("<f2").tobytes()
                + self.l.astype("<f2").tobytes() + self.g.astype("<f2").tobytes())


def dual_svid(Up: np.ndarray, Vp: np.ndarray) -> BinaryPath:
    """Dual-SVID from (already balanced, optionally rotated) real factors U' (dout×r), V' (din×r)."""
    h, lu = _rank1_pos(np.abs(Up))
    g, lv = _rank1_pos(np.abs(Vp))
    return BinaryPath(h=h, U=_sgn(Up), l=lu * lv, V=_sgn(Vp), g=g)


def refine_scales(W: np.ndarray, p: BinaryPath, iters: int = 5) -> BinaryPath:
    """Alternating least squares for l, h, g with the signs held fixed (our addition)."""
    W = np.asarray(W, np.float64)
    U, V = p.U.astype(np.float64), p.V.astype(np.float64)
    h, l, g = p.h.copy(), p.l.copy(), p.g.copy()
    for _ in range(iters):
        # l: W ≈ Σ_k l_k (h⊙U_k)(g⊙V_k)^T  -> Gram system
        A = h[:, None] * U
        Bm = g[:, None] * V
        G = (A.T @ A) * (Bm.T @ Bm)
        rhs = np.einsum("ik,ij,jk->k", A, W, Bm)
        l = np.linalg.lstsq(G + 1e-9 * np.eye(G.shape[0]), rhs, rcond=None)[0]
        # h: row i: W_i ≈ h_i * (U_i diag(l) (g⊙V)^T) = h_i * m_i
        M = (U * l) @ (g[:, None] * V).T
        h = (W * M).sum(1) / np.maximum((M * M).sum(1), 1e-12)
        # g: col j: W_:j ≈ g_j * ((h⊙U) diag(l) V_j^T)
        N = (h[:, None] * U * l) @ V.T
        g = (W * N).sum(0) / np.maximum((N * N).sum(0), 1e-12)
    return BinaryPath(h=h, U=p.U, l=l, V=p.V, g=g)


def random_rotation(r: int, seed: int = 0):
    q, rr = np.linalg.qr(np.random.default_rng(seed).standard_normal((r, r)))
    return q * np.sign(np.diag(rr))


def joint_itq(Up: np.ndarray, Vp: np.ndarray, iters: int = 50, seed: int = 0):
    """Orthogonal R aligning both factors jointly with the binary hypercube. Returns (R, history of ITQ loss)."""
    cu = np.sqrt(np.mean(Up ** 2)) or 1.0
    cv = np.sqrt(np.mean(Vp ** 2)) or 1.0
    X = np.vstack([Up / cu, Vp / cv])
    r = X.shape[1]
    R = random_rotation(r, seed) if seed is not None else np.eye(r)
    hist = []
    for _ in range(iters):
        Z = X @ R
        Bm = np.where(Z >= 0, 1.0, -1.0)
        hist.append(float(np.sum((Bm - Z) ** 2)))
        P, _, Qt = np.linalg.svd(X.T @ Bm)
        R = P @ Qt
    Z = X @ R
    hist.append(float(np.sum((np.where(Z >= 0, 1.0, -1.0) - Z) ** 2)))
    return R, hist


@dataclass
class BinaryFactorisation:
    paths: list = field(default_factory=list)
    rotation: str = "none"
    info: dict = field(default_factory=dict)

    def dense(self):
        return sum(p.dense() for p in self.paths)

    def matvec(self, x):
        return sum(p.matvec(x) for p in self.paths)

    def storage_bits(self, scale_bits=16):
        sb = sum(p.storage_bits(scale_bits)["sign_bits"] for p in self.paths)
        cb = sum(p.storage_bits(scale_bits)["scale_bits"] for p in self.paths)
        return {"sign_bits": sb, "scale_bits": cb, "total_bits": sb + cb}

    def effective_bpw(self, n_weights: int, scale_bits=16):
        return self.storage_bits(scale_bits)["total_bits"] / n_weights


def binary_factorise(W: np.ndarray, rank: int, rotation: str = "none", itq_iters: int = 50, refine_iters: int = 0,
                     residual_rank: int = 0, seed: int = 0, cast_fp16: bool = True) -> BinaryFactorisation:
    """Factorise W into one binary path (+ optional residual path). rotation in {none, random, itq}."""
    W = np.asarray(W, np.float64)

    def one(Wt, r):
        Up, Vp, _ = balanced_svd(Wt, r)
        R = None
        if rotation == "random":
            R = random_rotation(Up.shape[1], seed)
        elif rotation == "itq":
            R, _ = joint_itq(Up, Vp, itq_iters, seed)
        elif rotation != "none":
            raise ValueError(rotation)
        if R is not None:
            Up, Vp = Up @ R, Vp @ R
        p = dual_svid(Up, Vp)
        if refine_iters:
            p = refine_scales(Wt, p, refine_iters)
        return p.cast_scales() if cast_fp16 else p

    paths = [one(W, rank)]
    if residual_rank > 0:
        paths.append(one(W - paths[0].dense(), residual_rank))
    return BinaryFactorisation(paths=paths, rotation=rotation,
                               info={"rank": rank, "residual_rank": residual_rank, "refine_iters": refine_iters})


def square_bpw_estimate(d: int, r: int, scale_bits: int = 16) -> float:
    """Directive's simplified single-path estimate for a d×d matrix: [2dr + 16(2d + r)] / d²."""
    return (2 * d * r + scale_bits * (2 * d + r)) / d ** 2
