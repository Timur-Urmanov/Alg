"""Общее среднее + общие базисы: подгонка, градиенты и симметрия нулевого старта."""
import numpy as np
import pytest

import nn
from shared_subspace import fit_mean_shared, fit_shared_subspace


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def orth(rng, n, r):
    return np.linalg.qr(rng.standard_normal((n, r)))[0]


def sq(x):
    return float(np.sum(x**2))


def test_exact_recovery_full_and_low_rank_mean(rng):
    U, V, C = orth(rng, 12, 2), orth(rng, 12, 2), rng.standard_normal((5, 2, 2))
    M = 3 * orth(rng, 12, 3) @ orth(rng, 12, 3).T
    B = M + U @ C @ V.T
    for s in (None, 3):
        assert sq(B - fit_mean_shared(B, 2, s, max_iter=5000, tol=1e-16)[1]) < 1e-8 * sq(B)


def test_free_mean_is_centering(rng):
    """При свободном M: энергия = среднее + остаток, и ошибка — ошибка общих базисов остатка."""
    B = rng.standard_normal((5, 10, 10)) + rng.standard_normal((10, 10))
    D = B - B.mean(0)
    np.testing.assert_allclose(sq(B), 5 * sq(B.mean(0)) + sq(D))
    e = sq(B - fit_mean_shared(B, 3)[1])
    np.testing.assert_allclose(e, fit_shared_subspace(D, 3, subtract_identity=False).sq_error)
    assert e <= fit_shared_subspace(B, 3, subtract_identity=False).sq_error


def test_low_rank_mean_monotone_and_nested(rng):
    B = rng.standard_normal((5, 10, 10)) + rng.standard_normal((10, 10))
    e = [sq(B - fit_mean_shared(B, 2, 3, max_iter=m)[1]) for m in (1, 3, 10, 50)]
    assert all(b <= a + 1e-9 for a, b in zip(e, e[1:]))
    A = fit_mean_shared(B, 2, 3)[1]                          # лежит в классе общих базисов ранга r+s
    assert fit_shared_subspace(A, 5, subtract_identity=False).rel_error < 1e-10


@pytest.mark.parametrize("kind,s", [("one", None), ("one", 2), ("mix", None), ("mix", 2)])
def test_gradients(rng, kind, s):
    p = nn.init_params(kind, 6, 3, 2, 5, 4, rng, s=s)
    for a in p:
        p[a] = p[a] + 0.3 * rng.standard_normal(p[a].shape)
    X, y = rng.standard_normal((7, 5)), rng.integers(0, 4, 7)
    _, g = nn.loss_grad(p, X, y)
    assert set(g) == set(p)
    for a in p:
        d = rng.standard_normal(p[a].shape)
        f = lambda t: nn.loss_grad({**p, a: p[a] + t * d}, X, y)[0]
        np.testing.assert_allclose((f(1e-6) - f(-1e-6)) / 2e-6, np.sum(g[a] * d), rtol=1e-5, atol=1e-8)


def test_zero_init_gives_identical_first_step(rng):
    p = nn.init_params("full", 8, 5, 0, 6, 3, rng)
    X, y = rng.standard_normal((20, 6)), rng.integers(0, 3, 20)
    g = nn.loss_grad(p, X, y)[1]["B"]
    assert np.linalg.norm(g[0]) > 0
    np.testing.assert_allclose(g, np.broadcast_to(g[0], g.shape), atol=1e-15)
