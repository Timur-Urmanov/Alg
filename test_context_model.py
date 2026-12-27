import itertools

import numpy as np
import pytest

from context_model import (forward, init, layer_jacobian, log_softmax, loss_grad, matrices,
                           network_jacobians, sinusoid)
from composition import circ
from sources import EXTRA, KINDS, Source, hmm, kl, markov, mtd, symmetric_bound


@pytest.fixture
def rng():
    return np.random.default_rng(5)


def f64(*a, **k):
    return init(*a, dtype=float, **k)


@pytest.mark.parametrize("kw", [dict(), dict(rank=2), dict(layers=3), dict(layers=3, tied=True),
                                dict(layers=2, rank=2, value_rank=2, tied=True),
                                dict(layers=3, rank=2, value_rank=3, shared=True),
                                dict(layers=3, rank=2, value_rank=2, shared=True, own=1)])
def test_gradients(rng, kw):
    L = kw.get("layers", 0)
    p = f64(5, 6, rng, **kw)
    X, psi = rng.integers(0, 5, (3, 7)), sinusoid(7, 6)
    if "own" in kw:                                          # иначе часть градиентов нулевая
        p["N"], p["B"] = rng.standard_normal(p["N"].shape), rng.standard_normal(p["B"].shape)
    _, g = loss_grad(p, X, psi, L)
    assert g.keys() == p.keys()
    for a in p:
        D = rng.standard_normal(p[a].shape)
        hi, lo = (loss_grad({**p, a: p[a] + s * 1e-6 * D}, X, psi, L)[0] for s in (1, -1))
        np.testing.assert_allclose(np.sum(g[a] * D), (hi - lo) / 2e-6, atol=1e-8, rtol=1e-5)


def test_direct_formula(rng):
    """Матричный код совпадает с определением через циклы."""
    q, d, T = 4, 6, 5
    p, x = f64(q, d, rng), rng.integers(0, 4, 5)
    phi, M, Wv = p["phi"], p["M"][0], p["Wv"][0]
    z = forward(p, x[None])[0][0]
    for i in range(T):
        s = np.array([phi[x[i]] @ M @ phi[x[j]] / np.sqrt(d) for j in range(i + 1)])
        a = np.exp(s) / np.exp(s).sum()
        h = sum(a[j] * Wv @ phi[x[j]] for j in range(i + 1))
        np.testing.assert_allclose(z[i], p["W"] @ h)


def test_jacobian(rng):
    p, L, T, d = f64(5, 4, rng, layers=3), 3, 6, 4
    x, psi = rng.integers(0, 5, T), sinusoid(T, 4)
    A = network_jacobians(p, x, psi, L)
    P = A[2] @ A[1] @ A[0]
    D = rng.standard_normal((T, d))
    top = lambda e: forward(p, x[None], psi + e * D, L)[1]["Hs"][-1][0]
    np.testing.assert_allclose(P @ D.ravel(), ((top(1e-5) - top(-1e-5)) / 2e-5).ravel(), atol=1e-8)


@pytest.mark.parametrize("mode", [dict(tied=True), dict(shared=True)])
def test_jacobian_shared_subspaces(rng, mode):
    """Образ B_l лежит в I (x) R, коядро — в сумме строк W_V, M, M^T; редукция точна."""
    T, d, rv, r, L = 5, 12, 2, 1, 3
    p = f64(4, d, rng, layers=L, rank=r, value_rank=rv, **mode)
    assert len({m.tobytes() for m in matrices(p)[1]}) == (3 if "shared" in mode else 1)
    A = network_jacobians(p, rng.integers(0, 4, T), sinusoid(T, d), L)
    Uo = np.linalg.qr(p["R"][0])[0]
    Vo = np.linalg.qr(np.hstack([p["Lt"][0].T, p["U"][0], p["V"][0]]))[0]
    assert Vo.shape[1] == rv + 2 * r
    U, V = np.kron(np.eye(T), Uo), np.kron(np.eye(T), Vo)
    D, G = np.zeros((U.shape[1], V.shape[1])), V.T @ U
    for B in A - np.eye(T * d):
        C = U.T @ B @ V
        np.testing.assert_allclose(U @ C @ V.T, B, atol=1e-12)
        D = circ(C, D, G)
    np.testing.assert_allclose(np.eye(T * d) + U @ D @ V.T, A[2] @ A[1] @ A[0], atol=1e-11)


def test_permutation_and_scale_symmetry(rng):
    p = f64(4, 6, rng)
    last = lambda x: forward(p, np.array([x]))[0][0, -1]
    ref = last([0, 1, 2, 1, 3])
    for s in itertools.permutations([0, 1, 2, 1]):
        np.testing.assert_allclose(last([*s, 3]), ref)
    np.testing.assert_allclose(last([0, 1, 0, 1]), last([0, 1]))      # важны только доли
    psi = sinusoid(5, 6)
    a, b = (forward(p, np.array([x]), psi)[0][0, -1] for x in ([0, 1, 2, 1, 3], [1, 0, 2, 1, 3]))
    assert np.abs(a - b).max() > 1e-6        # W инициализирована малой


def test_logits_in_convex_hull(rng):
    """Логиты — выпуклая комбинация u_a по символам префикса, с позициями и без."""
    p = f64(4, 6, rng)
    u = p["phi"] @ p["Wv"][0].T @ p["W"].T
    x = np.array([[0, 2, 2, 0, 2]])
    for psi in (None, sinusoid(5, 6)):
        t = (forward(p, x, psi)[0][0, -1] - u[2]) / (u[0] - u[2])
        np.testing.assert_allclose(t, t[0])
        assert 0 < t[0] < 1


@pytest.mark.parametrize("q", [3, 8, 16])
def test_rank2_construction_represents_order1(rng, q):
    """phi на окружности, M ранга 2: KL к произвольной цепи порядка 1 стремится к нулю."""
    P, T = rng.dirichlet(np.ones(q), q), 12
    t = 2 * np.pi * np.arange(q) / q
    phi = np.hstack([np.stack([np.cos(t), np.sin(t)], 1), np.eye(q)])
    d, X = q + 2, rng.integers(0, q, (50, T))
    M, Wv = np.zeros((d, d)), np.zeros((d, d))
    Wv[2:, 2:] = np.eye(q)
    W, last = np.hstack([np.zeros((q, 2)), np.log(P).T]), np.inf
    osc = np.ptp(np.log(P)[:, None] - np.log(P)[None], -1).max()
    for delta in (5, 10, 20):
        beta = delta / (1 - np.cos(2 * np.pi / q))
        M[0, 0] = M[1, 1] = beta * np.sqrt(d)
        lp = log_softmax(forward(dict(phi=phi, M=M[None], Wv=Wv[None], W=W), X)[0])
        k = kl(P[X], np.exp(lp)).max()
        assert k <= (T - 1) * np.exp(-delta) * osc * (1 + 1e-9) + 1e-12 and k < last
        last = k
    assert last < 1e-6


def test_sinusoid_kernel_is_shift_invariant():
    K = sinusoid(20, 8) @ sinusoid(20, 8).T
    for l in range(20):
        np.testing.assert_allclose(np.diag(K, -l), K[l, 0])
    assert np.all(K[0, 1:] < K[0, 0])


@pytest.mark.parametrize("kind", KINDS + EXTRA)
def test_source_conditionals(rng, kind):
    """Частоты следующего символа согласуются с заявленными условными вероятностями."""
    X, F = Source(kind, 4, rng).sample(40000, 5, rng)
    np.testing.assert_allclose(F.sum(-1), 1)
    for i in range(1, 4):
        np.testing.assert_allclose(np.eye(4)[X[:, i + 1]].mean(0), F[:, i].mean(0), atol=0.012)
        r = (np.eye(4)[X[:, i + 1]] - F[:, i])
        assert np.abs((r * F[:, i]).mean(0)).max() < 0.012


def test_classical_models(rng):
    q = 4
    for kind, fit in (("m1", lambda X: markov(X, q, 1, .1)), ("sum2", lambda X: markov(X, q, 2, .1)),
                      ("lag2", lambda X: mtd(X, q)), ("m1", lambda X: hmm(X, q, 4, rng, 60))):
        X, F = Source(kind, q, rng).sample(3000, 12, rng)
        G = fit(X)[0](X)
        np.testing.assert_allclose(G.sum(-1), 1)
        assert kl(F, G)[:, 1:].mean() < 0.02, kind


def test_symmetric_bound(rng):
    """Граница положительна, и ни случайная симметричная модель, ни лучшая её не нарушают."""
    s = Source("lag2", 4, rng)
    b, Z, w, F = symmetric_bound(s)
    np.testing.assert_allclose(w.sum(), 1)
    G = np.exp(log_softmax(forward(f64(4, 6, rng), Z)[0][:, -1]))
    assert 0 < b < np.sum(w * kl(F, G))


def test_own_part_starts_at_shared_model(rng):
    p = f64(5, 6, rng, layers=3, rank=2, value_rank=2, shared=True, own=1)
    X = rng.integers(0, 5, (2, 6))
    base = {k: v for k, v in p.items() if k not in "PNAB"}
    np.testing.assert_array_equal(forward(p, X, None, 3)[0], forward(base, X, None, 3)[0])
