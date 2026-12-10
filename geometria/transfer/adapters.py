"""GULI (GEOMETRIA Universal Latent Interface): adapters between heterogeneous representations.

All adapters map source vectors S (n, ds) to receiver vectors R (n, dr) and are fitted on paired observations only
(the same observation stream passed through both systems). Inputs are standardised with training statistics.
Implemented and unit tested; evaluated in experiments/m4_latent_transfer.py.

  ridge       linear least squares with L2 penalty (closed form)
  procrustes  centred orthogonal Procrustes after PCA of both sides to k = min(ds, dr) dims, norm-ratio scale
  cca         regularised CCA to k components, then a linear map from canonical scores to the receiver
  mlp         one hidden layer (PyTorch), early-stopped on a held-out tenth of the fitting pairs
  binary      ridge solution compressed to binary low-rank factors (Dual-SVID + ITQ), i.e. a ~1-bit adapter
  random      random linear map with the ridge map's Frobenius norm (control)
  zero        always predicts the receiver's training mean (control)
  shuffled    ridge fitted on pairs whose correspondence was randomly permuted (control)
"""
from __future__ import annotations

import numpy as np

from ..compression.binary_factor import binary_factorise


class Adapter:
    kind = "base"

    def fit(self, S, R, rng=None):
        S, R = np.asarray(S, np.float64), np.asarray(R, np.float64)
        self.ms, self.ss = S.mean(0), S.std(0) + 1e-6
        self.mr = R.mean(0)
        self._fit((S - self.ms) / self.ss, R - self.mr, rng or np.random.default_rng(0))
        return self

    def __call__(self, S):
        Z = (np.asarray(S, np.float64) - self.ms) / self.ss
        return (self._map(Z) + self.mr).astype(np.float32)

    def n_bytes(self) -> int:
        return 0


def _ridge(X, Y, lam):
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * len(X) * np.eye(d), X.T @ Y)


class Ridge(Adapter):
    kind = "ridge"

    def __init__(self, lam=1e-3):
        self.lam = lam

    def _fit(self, X, Y, rng):
        self.W = _ridge(X, Y, self.lam)

    def _map(self, Z):
        return Z @ self.W

    def n_bytes(self):
        return 2 * self.W.size + 2 * (len(self.ms) * 2 + len(self.mr))  # FP16 map + FP16 normalisation


class Procrustes(Adapter):
    kind = "procrustes"

    def _fit(self, X, Y, rng):
        k = min(X.shape[1], Y.shape[1])
        _, _, Vx = np.linalg.svd(X, full_matrices=False)
        _, _, Vy = np.linalg.svd(Y, full_matrices=False)
        self.Px, self.Py = Vx[:k].T, Vy[:k].T
        A, B = X @ self.Px, Y @ self.Py
        U, _, Vt = np.linalg.svd(A.T @ B)
        self.Q = U @ Vt
        self.scale = np.linalg.norm(B) / max(np.linalg.norm(A), 1e-12)

    def _map(self, Z):
        return self.scale * (Z @ self.Px @ self.Q) @ self.Py.T


class CCA(Adapter):
    kind = "cca"

    def __init__(self, k=None, reg=1e-3):
        self.k, self.reg = k, reg

    def _fit(self, X, Y, rng):
        n = len(X)
        k = self.k or min(X.shape[1], Y.shape[1])
        Cxx = X.T @ X / n + self.reg * np.eye(X.shape[1])
        Cyy = Y.T @ Y / n + self.reg * np.eye(Y.shape[1])
        Cxy = X.T @ Y / n
        ix = np.linalg.inv(np.linalg.cholesky(Cxx)).T
        iy = np.linalg.inv(np.linalg.cholesky(Cyy)).T
        U, s, _ = np.linalg.svd(ix.T @ Cxy @ iy)
        self.Wx = ix @ U[:, :k]
        self.corr = s[:k]
        self.W = _ridge(X @ self.Wx, Y, 1e-6)

    def _map(self, Z):
        return (Z @ self.Wx) @ self.W


class MLP(Adapter):
    kind = "mlp"

    def __init__(self, hidden=128, epochs=60, lr=3e-3, wd=1e-4):
        self.hidden, self.epochs, self.lr, self.wd = hidden, epochs, lr, wd

    def _fit(self, X, Y, rng):
        import torch
        torch.manual_seed(int(rng.integers(1 << 30)))
        n = len(X)
        idx = rng.permutation(n)
        va, tr = idx[: n // 10], idx[n // 10:]
        Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.hidden), torch.nn.GELU(),
                                       torch.nn.Linear(self.hidden, Y.shape[1]))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, state = 1e30, None
        for _ in range(self.epochs):
            for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 512)):
                loss = ((self.net(Xt[b]) - Yt[b]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                v = float(((self.net(Xt[va]) - Yt[va]) ** 2).mean())
            if v < best:
                best, state = v, {k: t.clone() for k, t in self.net.state_dict().items()}
        self.net.load_state_dict(state)

    def _map(self, Z):
        import torch
        with torch.no_grad():
            return self.net(torch.tensor(Z, dtype=torch.float32)).numpy().astype(np.float64)

    def n_bytes(self):
        return 2 * sum(p.numel() for p in self.net.parameters())


class Binary(Adapter):
    kind = "binary"

    def __init__(self, rank=8, lam=1e-3, residual_rank=0):
        self.rank, self.lam, self.rr = rank, lam, residual_rank

    def _fit(self, X, Y, rng):
        W = _ridge(X, Y, self.lam)  # (ds, dr); factorise W^T (dr, ds) like a weight matrix
        r = min(self.rank, *W.shape)
        self.f = binary_factorise(W.T, r, rotation="itq", refine_iters=5, residual_rank=min(self.rr, *W.shape))

    def _map(self, Z):
        return self.f.matvec(Z.astype(np.float32)).astype(np.float64)

    def n_bytes(self):
        return self.f.storage_bits()["total_bits"] // 8 + 2 * (len(self.ms) * 2 + len(self.mr))


class Random(Adapter):
    kind = "random"

    def _fit(self, X, Y, rng):
        W = _ridge(X, Y, 1e-3)
        Rm = rng.standard_normal(W.shape)
        self.W = Rm * np.linalg.norm(W) / np.linalg.norm(Rm)

    def _map(self, Z):
        return Z @ self.W


class Zero(Adapter):
    kind = "zero"

    def _fit(self, X, Y, rng):
        self.dr = Y.shape[1]

    def _map(self, Z):
        return np.zeros((len(Z), self.dr))


class Shuffled(Ridge):
    kind = "shuffled"

    def _fit(self, X, Y, rng):
        self.W = _ridge(X, Y[rng.permutation(len(Y))], self.lam)


ADAPTERS = {"ridge": Ridge, "procrustes": Procrustes, "cca": CCA, "mlp": MLP, "binary": Binary,
            "random": Random, "zero": Zero, "shuffled": Shuffled}


def r2(pred, true):
    true = np.asarray(true, np.float64)
    return float(1 - ((pred - true) ** 2).sum() / max(((true - true.mean(0)) ** 2).sum(), 1e-12))
