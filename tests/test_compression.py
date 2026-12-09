import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from geometria.compression import quant, spectral
from geometria.compression.binary_factor import (balanced_svd, binary_factorise, dual_svid, joint_itq,
                                                 random_rotation, refine_scales, square_bpw_estimate)


@settings(max_examples=40, deadline=None)
@given(st.sampled_from([2, 3, 4, 8]), st.integers(1, 40), st.integers(0, 9999))
def test_int_pack_roundtrip(bits, n, seed):
    q = quant.qmax(bits)
    rng = np.random.default_rng(seed)
    c = rng.integers(-q - (bits < 8), q + 1, n).astype(np.int8)  # includes -2^(b-1) for packing range
    buf = quant.pack_int(c, bits)
    assert len(buf) == quant.packed_nbytes(n, bits)
    np.testing.assert_array_equal(quant.unpack_int(buf, n, bits), c)


@settings(max_examples=30, deadline=None)
@given(st.integers(1, 9), st.integers(1, 17), st.integers(0, 9999))
def test_sign_pack_roundtrip(a, b, seed):
    S = np.where(np.random.default_rng(seed).random((a, b)) > 0.5, 1, -1).astype(np.int8)
    buf = quant.pack_signs(S)
    assert len(buf) == (a * b + 7) // 8
    np.testing.assert_array_equal(quant.unpack_signs(buf, (a, b)), S)


def test_pack_rejects_bad_input():
    with pytest.raises(ValueError):
        quant.pack_signs(np.array([1, 0, -1]))
    with pytest.raises(ValueError):
        quant.unpack_signs(b"\x00", (3, 3))
    with pytest.raises(ValueError):
        quant.unpack_int(b"\x00", 5, 4)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_int_quant_scale_reconstruction(bits):
    W = np.random.default_rng(0).standard_normal((16, 33)).astype(np.float32)
    c, s = quant.quant_int_rows(W, bits)
    R = quant.dequant_rows(c, s)
    # error bounded by half a step (plus fp16 scale rounding)
    step = s.astype(np.float32)[:, None]
    assert np.all(np.abs(R - W) <= 0.5 * step * 1.01 + 1e-3 * np.abs(W))
    # row max is represented exactly up to fp16 rounding of the scale
    np.testing.assert_allclose(np.abs(R).max(1), np.abs(W).max(1), rtol=2e-3)


def test_ternary_and_binary_are_l2_optimal_scales():
    W = np.random.default_rng(1).standard_normal((8, 50)).astype(np.float32)
    c, s = quant.quant_binary_rows(W)
    for i in range(8):  # optimal scale for fixed signs is mean |w|
        grid = np.linspace(0.5, 1.5, 41) * float(s[i])
        errs = [np.sum((W[i] - a * c[i]) ** 2) for a in grid]
        assert abs(grid[int(np.argmin(errs))] - float(s[i])) <= (grid[1] - grid[0])
    c, s = quant.quant_ternary_rows(W)
    assert set(np.unique(c)) <= {-1, 0, 1}


def test_rotation_invariance_of_product():
    rng = np.random.default_rng(2)
    U, V = rng.standard_normal((40, 8)), rng.standard_normal((30, 8))
    R = random_rotation(8, 5)
    np.testing.assert_allclose(R @ R.T, np.eye(8), atol=1e-12)
    np.testing.assert_allclose((U @ R) @ (V @ R).T, U @ V.T, atol=1e-10)
    R2, hist = joint_itq(U, V, iters=30)
    np.testing.assert_allclose(R2 @ R2.T, np.eye(8), atol=1e-10)
    np.testing.assert_allclose((U @ R2) @ (V @ R2).T, U @ V.T, atol=1e-9)
    assert hist[-1] <= hist[0] + 1e-9  # ITQ objective is non-increasing overall
    assert all(b <= a + 1e-6 for a, b in zip(hist, hist[1:]))


def test_itq_improves_hypercube_alignment():
    rng = np.random.default_rng(3)
    W = rng.standard_normal((64, 48)) @ np.diag(np.linspace(3, 0.1, 48)) @ rng.standard_normal((48, 48))
    Up, Vp, _ = balanced_svd(W, 16)
    R, _ = joint_itq(Up, Vp, 50)
    before = spectral.hypercube_alignment(np.vstack([Up, Vp]))
    after = spectral.hypercube_alignment(np.vstack([Up @ R, Vp @ R]))
    assert after > before


def test_dual_svid_structure_and_matvec_without_dense():
    rng = np.random.default_rng(4)
    W = rng.standard_normal((32, 24))
    f = binary_factorise(W, 8)
    p = f.paths[0]
    assert set(np.unique(p.U)) <= {-1, 1} and set(np.unique(p.V)) <= {-1, 1}
    assert p.U.shape == (32, 8) and p.V.shape == (24, 8) and p.h.shape == (32,) and p.g.shape == (24,)
    assert np.all(p.h >= 0) and np.all(p.g >= 0)
    x = rng.standard_normal((5, 24)).astype(np.float32)
    np.testing.assert_allclose(f.matvec(x), x @ f.dense().T, rtol=1e-4, atol=1e-4)


def test_residual_path_and_refinement_reduce_error():
    rng = np.random.default_rng(5)
    W = rng.standard_normal((48, 48)) @ np.diag(np.exp(-np.arange(48) / 8)) @ rng.standard_normal((48, 48))
    e1 = spectral.rel_error(W, binary_factorise(W, 12).dense())
    e2 = spectral.rel_error(W, binary_factorise(W, 12, residual_rank=12).dense())
    p0 = dual_svid(*balanced_svd(W, 12)[:2])
    e3 = spectral.rel_error(W, refine_scales(W, p0, 5).dense())
    e0 = spectral.rel_error(W, p0.dense())
    assert e2 < e1
    assert e3 <= e0 + 1e-9


def test_byte_accounting_matches_formula_and_export():
    d, r = 256, 32
    W = np.random.default_rng(6).standard_normal((d, d))
    f = binary_factorise(W, r)
    bits = f.storage_bits()
    assert bits["total_bits"] == 2 * d * r + 16 * (2 * d + r)
    assert abs(f.effective_bpw(d * d) - square_bpw_estimate(d, r)) < 1e-12
    assert len(f.paths[0].to_bytes()) * 8 == bits["total_bits"]


def test_spectral_metrics():
    W = np.diag([3.0, 1.0, 0.0])
    assert abs(spectral.stable_rank(W) - 10 / 9) < 1e-12
    assert abs(spectral.energy_at_rank(W, 1) - 0.9) < 1e-12
    assert abs(spectral.hypercube_alignment(np.ones((4, 2))) - 1) < 1e-12


def test_mcnemar_counts():
    from geometria.evaluation.stats import mcnemar_counts
    assert mcnemar_counts(0, 0) == 1.0
    assert abs(mcnemar_counts(0, 5) - 2 / 32) < 1e-12
    assert mcnemar_counts(3, 3) == 1.0
