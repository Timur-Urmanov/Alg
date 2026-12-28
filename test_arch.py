"""Сравнение архитектур: градиенты, одинаковые данные, равные бюджеты."""
import numpy as np
import pytest

import arch_experiments as ae
import context_model as cm


@pytest.mark.parametrize("arch", ae.ARCHS)
@pytest.mark.parametrize("form,r", [("full", None), ("one", 3), ("one", None), ("shared", 3)])
def test_gradients(arch, form, r):
    rng = np.random.default_rng(0)
    q, psi = 4, cm.sinusoid(ae.T, ae.D)
    p = {a: v.astype(float) + 0.05 * rng.standard_normal(v.shape)
         for a, v in ae.build(arch, form, r, q, rng).items()}
    X = rng.integers(0, q, (3, ae.T))
    _, g = ae.LOSS[arch](p, X, psi, ae.L)
    assert set(g) == set(p)
    for a in set(p) - {"code"}:
        d = rng.standard_normal(p[a].shape)
        f = lambda t: ae.LOSS[arch]({**p, a: p[a] + t * d}, X, psi, ae.L)[0]
        np.testing.assert_allclose((f(1e-6) - f(-1e-6)) / 2e-6, np.sum(g[a] * d), rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("arch", ae.ARCHS)
def test_loss_matches_predictor_and_ignores_first_target(arch):
    rng = np.random.default_rng(1)
    q, psi = 4, cm.sinusoid(ae.T, ae.D)
    p = ae.build(arch, "full", None, q, rng)
    X = rng.integers(0, q, (5, ae.T))
    np.testing.assert_allclose(ae.LOSS[arch](p, X, psi, ae.L)[0],
                               ae.val_nll(ae.predictor(arch, p, q, psi), X), rtol=1e-5)


def test_budgets_match():
    rng = np.random.default_rng(2)
    for arch in ae.ARCHS:
        for rs, ra, rr in ae.LEVELS.values():
            n = [ae.block_params(ae.build(arch, f, r, 8, rng))
                 for f, r in (("one", rr if arch == "relu" else ra), ("shared", rs))]
            assert abs(n[0] / n[1] - 1) < 0.05
