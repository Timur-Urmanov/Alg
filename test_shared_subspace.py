import numpy as np
import pytest

from shared_subspace import (T, error_bounds, first_order_shift, fit_shared_subspace,
                             local_analysis, sin_theta)


def orth(rng, n, r):
    return np.linalg.qr(rng.standard_normal((n, r)))[0]


def family(rng, n=12, k=5, r=3, noise=0.0):
    U, V = orth(rng, n, r), orth(rng, n, r)
    C = rng.standard_normal((k, r, r))
    return np.eye(n) + U @ C @ V.T + noise * rng.standard_normal((k, n, n)), U, V


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def test_exact_recovery(rng):
    A, U, V = family(rng)
    f = fit_shared_subspace(A, 3)
    assert f.rel_error < 1e-12
    assert sin_theta(U, f.U) < 1e-7 and sin_theta(V, f.V) < 1e-7
    np.testing.assert_allclose(f.reconstruct(), A, atol=1e-10)


def test_k1_is_truncated_svd(rng):
    A = np.eye(9) + rng.standard_normal((1, 9, 9))
    s = np.linalg.svd(A[0] - np.eye(9), compute_uv=False)
    f = fit_shared_subspace(A, 4)
    np.testing.assert_allclose(f.sq_error, np.sum(s[4:] ** 2))


def test_monotone_stationary_canonical(rng):
    A, *_ = family(rng, noise=0.3)
    B = A - np.eye(12)
    f = fit_shared_subspace(A, 3, tol=0, max_iter=3000)
    assert np.all(np.diff(f.history) > -1e-10 * f.history[-1])
    BV, BU = B @ f.V, T(B) @ f.U
    MU, MV = np.sum(BV @ T(BV), 0), np.sum(BU @ T(BU), 0)
    L, G = np.sum(f.C @ T(f.C), 0), np.sum(T(f.C) @ f.C, 0)
    np.testing.assert_allclose(MU @ f.U, f.U @ L, atol=1e-6)
    np.testing.assert_allclose(MV @ f.V, f.V @ G, atol=1e-6)
    for M in (L, G):
        np.testing.assert_allclose(M, np.diag(np.diag(M)), atol=1e-8)
    np.testing.assert_allclose(f.sq_error, np.sum(B**2) - f.history[-1])


def test_error_bounds(rng):
    A = rng.standard_normal((4, 10, 10))
    lo, up = error_bounds(A - np.eye(10))
    for r in range(1, 11):
        e = fit_shared_subspace(A, r).sq_error
        assert lo[r] - 1e-9 <= e <= up[r] + 1e-9


def setup_local(rng):
    A, *_ = family(rng, noise=0.25)
    B = A - np.eye(12)
    f = fit_shared_subspace(A, 3, tol=0, max_iter=5000)
    return A, B, f, local_analysis(B, f.U, f.V)


def test_second_variation_matches_finite_difference(rng):
    _, B, f, loc = setup_local(rng)
    val = lambda U, V: np.sum((np.linalg.qr(U)[0].T @ B @ np.linalg.qr(V)[0]) ** 2)
    X, Y = rng.standard_normal((2, 9, 3))
    t = 1e-4
    g = lambda s: val(f.U + s * loc.Up @ X, f.V + s * loc.Vp @ Y)
    z = np.r_[X.ravel(), Y.ravel()]
    np.testing.assert_allclose((2 * g(0) - g(t) - g(-t)) / (2 * t**2), z @ loc.H @ z, rtol=1e-4)
    assert loc.margin > 0


def test_als_rate_prediction(rng):
    A, B, f, loc = setup_local(rng)
    errs = [sin_theta(f.V, fit_shared_subspace(A, 3, tol=-1, max_iter=m).V) for m in (6, 7)]
    # опорная точка f известна с точностью ~1e-8 (f квадратична у максимума), берём выше
    assert errs[1] > 3e-7
    np.testing.assert_allclose(errs[1] / errs[0], loc.rate, rtol=0.05)


def test_first_order_perturbation(rng):
    A, B, f, loc = setup_local(rng)
    dB = 1e-5 * rng.standard_normal(B.shape)
    g = fit_shared_subspace(A + dB, 3, init=(f.U, f.V), tol=0, max_iter=5000)
    X, Y = first_order_shift(B, dB, f.U, f.V, loc)
    np.testing.assert_allclose(sin_theta(f.U, g.U), np.linalg.norm(X), rtol=1e-2)
    np.testing.assert_allclose(sin_theta(f.V, g.V), np.linalg.norm(Y), rtol=1e-2)


def test_spurious_local_maximum():
    # B1 = 2 e1e1^T, B2 = e2e2^T: (e2,e2) — строгий локальный, но не глобальный максимум
    B = np.array([[[2.0, 0], [0, 0]], [[0, 0], [0, 1.0]]])
    e2 = np.array([[0.0], [1.0]])
    assert local_analysis(B, e2, e2).margin > 0
    stuck = fit_shared_subspace(B + np.eye(2), 1, init=(e2, e2))
    good = fit_shared_subspace(B + np.eye(2), 1)
    np.testing.assert_allclose([stuck.sq_error, good.sq_error], [4, 1])


def test_products_and_inverse_stay_in_family(rng):
    U, V = orth(rng, 10, 2), orth(rng, 10, 2)
    C1, C2 = 0.3 * rng.standard_normal((2, 2, 2))
    W, I = V.T @ U, np.eye(10)
    M = lambda C: I + U @ C @ V.T
    np.testing.assert_allclose(M(C1) @ M(C2), M(C1 + C2 + C1 @ W @ C2))
    np.testing.assert_allclose(np.linalg.inv(M(C1)), M(-C1 @ np.linalg.inv(np.eye(2) + W @ C1)))


@pytest.mark.parametrize("kind", ["full", "shared", "indep"])
def test_nn_gradients(rng, kind):
    from nn import init_params, loss_grad
    p = init_params(kind, 7, 3, 2, 5, 4, rng, scale=0.3)
    for a in p:
        p[a] = p[a] + 0.2 * rng.standard_normal(p[a].shape)
    X, y = rng.standard_normal((6, 5)), rng.integers(0, 4, 6)
    _, g = loss_grad(p, X, y)
    for a in p:
        d = rng.standard_normal(p[a].shape)
        hi, lo = ({**p, a: p[a] + s * 1e-6 * d} for s in (1, -1))
        num = (loss_grad(hi, X, y)[0] - loss_grad(lo, X, y)[0]) / 2e-6
        np.testing.assert_allclose(np.sum(g[a] * d), num, atol=1e-7, rtol=1e-5)
