import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays

from geometria.geometry import exterior as E
from geometria.geometry.mixer import CausalGrassmannMixer, mixer_flops_per_token

finite = st.floats(-10, 10, allow_nan=False, allow_infinity=False)


@settings(max_examples=60, deadline=None)
@given(st.integers(2, 12).flatmap(lambda r: st.tuples(arrays(np.float64, r, elements=finite), arrays(np.float64, r, elements=finite))))
def test_antisymmetry_and_self_wedge(uv):
    u, v = uv
    np.testing.assert_allclose(E.wedge_np(u, v), -E.wedge_np(v, u), atol=1e-9)
    assert np.abs(E.wedge_np(u, u)).max() == 0


@pytest.mark.parametrize("r", [2, 4, 8, 16, 32, 64])
def test_plucker_count_and_matrix_form(r):
    rng = np.random.default_rng(r)
    u, v = rng.standard_normal((2, r))
    p = E.wedge_np(u, v)
    assert p.shape == (r * (r - 1) // 2,) == (E.n_plucker(r),)
    M = E.wedge_matrix_np(u, v)
    i, j = E.plucker_indices(r)
    np.testing.assert_allclose(M[i, j], p, atol=1e-12)
    np.testing.assert_allclose(M, -M.T, atol=1e-12)


def test_plucker_relations_hold_for_blades_only():
    rng = np.random.default_rng(1)
    u, v = rng.standard_normal((2, 6))
    assert np.abs(E.plucker_relations_np(E.wedge_np(u, v), 6)).max() < 1e-10
    q = E.wedge_np(u, v) + E.wedge_np(*rng.standard_normal((2, 6)))  # sum of two blades: generically not a blade
    assert np.abs(E.plucker_relations_np(q, 6)).max() > 1e-3


def test_bilinearity_and_basis_invariance_up_to_det():
    rng = np.random.default_rng(2)
    u, v, w = rng.standard_normal((3, 5))
    a, b = 1.7, -0.3
    np.testing.assert_allclose(E.wedge_np(a * u + b * w, v), a * E.wedge_np(u, v) + b * E.wedge_np(w, v), atol=1e-12)
    # replacing (u, v) by another basis of the same plane scales p by the determinant of the change of basis
    M = np.array([[2.0, 1.0], [0.5, 3.0]])
    u2, v2 = M[0, 0] * u + M[0, 1] * v, M[1, 0] * u + M[1, 1] * v
    np.testing.assert_allclose(E.wedge_np(u2, v2), np.linalg.det(M) * E.wedge_np(u, v), atol=1e-10)


def test_normalisation_and_degenerate():
    p, deg = E.normalise_plucker_np(E.wedge_np(np.array([1.0, 2, 3]), np.array([2.0, 4, 6])))
    assert deg and np.all(p == 0)
    p, deg = E.normalise_plucker_np(E.wedge_np(np.array([1.0, 0, 0]), np.array([0.0, 3, 0])))
    assert not deg and abs(np.linalg.norm(p) - 1) < 1e-12


@settings(max_examples=40, deadline=None)
@given(st.integers(2, 10), st.integers(1, 8), st.integers(0, 10_000))
def test_factorised_equals_plucker_inner_product(r, K, seed):
    rng = np.random.default_rng(seed)
    u, v = rng.standard_normal((2, 7, r))
    A, B = rng.standard_normal((2, K, r))
    lhs = E.factorised_wedge_np(u, v, A, B)
    rhs = E.wedge_np(u, v) @ E.wedge_np(A, B).T
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)
    tl = E.factorised_wedge(torch.tensor(u), torch.tensor(v), torch.tensor(A), torch.tensor(B)).numpy()
    np.testing.assert_allclose(tl, lhs, atol=1e-9)


def test_principal_angles_and_distance():
    e = np.eye(4)
    assert E.grassmann_distance_np(e[:, :2], e[:, :2]) < 1e-7
    th = E.principal_angles_np(e[:, :2], e[:, [0, 2]])
    np.testing.assert_allclose(sorted(th), [0, np.pi / 2], atol=1e-9)
    rng = np.random.default_rng(3)
    A = rng.standard_normal((6, 2))
    G = rng.standard_normal((2, 2))
    assert E.grassmann_distance_np(A, A @ G) < 1e-6  # depends only on the span
    with pytest.raises(ValueError):
        E.principal_angles_np(np.zeros((4, 2)), A[:4])


def test_oriented_similarity_sign():
    u, v = np.array([1.0, 0, 0]), np.array([0.0, 1, 0])
    assert abs(E.oriented_similarity_np(u, v, u, v) - 1) < 1e-12
    assert abs(E.oriented_similarity_np(u, v, v, u) + 1) < 1e-12


@pytest.mark.parametrize("mode", ["full", "factorised"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_mixer_strict_causality_prefix_and_gradient(mode, adaptive):
    torch.manual_seed(0)
    m = CausalGrassmannMixer(12, r=6, offsets=(1, 3, 5), mode=mode, k_features=7, adaptive_offsets=adaptive)
    x = torch.randn(3, 17, 12, requires_grad=True)
    y = m(x)
    for t in (0, 4, 10):  # prefix invariance
        torch.testing.assert_close(m(x[:, :t + 1])[:, t], y[:, t], atol=1e-6, rtol=0)
    t = 6  # gradient check: no dependence on future inputs
    g, = torch.autograd.grad(y[:, t].sum(), x)
    assert g[:, t + 1:].abs().max() == 0
    assert g[:, :t + 1].abs().max() > 0
    # perturbing a future token leaves the past untouched
    x2 = x.detach().clone()
    x2[:, 12:] += 100.0
    torch.testing.assert_close(m(x2)[:, :12], y[:, :12].detach(), atol=1e-6, rtol=0)


@pytest.mark.parametrize("mode", ["full", "factorised"])
def test_mixer_streaming_matches_batch(mode):
    torch.manual_seed(1)
    m = CausalGrassmannMixer(10, r=5, offsets=(1, 2, 4), mode=mode, adaptive_offsets=True)
    with torch.no_grad():
        m.offset_logits.normal_()
        x = torch.randn(2, 13, 10)
        y = m(x)
        c = m.init_cache(2)
        outs = []
        for t in range(13):
            o, c = m.step(x[:, t], c)
            outs.append(o)
    torch.testing.assert_close(torch.stack(outs, 1), y, atol=1e-5, rtol=1e-5)


def test_mixer_rejects_non_causal_offsets():
    with pytest.raises(ValueError):
        CausalGrassmannMixer(8, 4, offsets=(0, 1))
    with pytest.raises(ValueError):
        CausalGrassmannMixer(8, 4, offsets=(-1,))


def test_mixer_finite_difference_gradient():
    torch.manual_seed(2)
    m = CausalGrassmannMixer(6, r=4, offsets=(1, 2), mode="factorised", k_features=5).double()
    x = torch.randn(1, 6, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: m(z).sum(-1), (x,), eps=1e-6, atol=1e-5)


def test_flops_scale_with_rank_and_offsets():
    a = mixer_flops_per_token(64, 8, 2, "full")["total"]
    b = mixer_flops_per_token(64, 16, 2, "full")["total"]
    c = mixer_flops_per_token(64, 8, 4, "full")["total"]
    assert b > a and c > a
    assert mixer_flops_per_token(64, 32, 4, "factorised", 32)["n_features"] == 32


def test_symmetric_control_is_symmetric_and_factorised_is_antisymmetric():
    torch.manual_seed(3)
    for mode, sign in (("factorised", -1.0), ("symmetric", 1.0)):
        m = CausalGrassmannMixer(8, r=4, offsets=(1,), mode=mode, k_features=5, normalise=False)
        u, v = torch.randn(3, 4), torch.randn(3, 4)
        torch.testing.assert_close(m.pair_features(u, v), sign * m.pair_features(v, u))
