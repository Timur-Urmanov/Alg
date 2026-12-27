import numpy as np
import pytest
from fractions import Fraction

from composition import (LowRank, adaptive_product, bases, circ, circ_inv, error_direct, family,
                         fro2, lift, predicted_rms, reduce_product, reduced_norm, spec_norm,
                         window_bound)


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def prod(Ms):
    P = np.eye(len(Ms[0]))
    for M in Ms:
        P = M @ P
    return P


@pytest.mark.parametrize("commuting", [True, False])
@pytest.mark.parametrize("normal", [True, False])
def test_reduction_equals_product(rng, commuting, normal):
    U, V, Cs, G = family(rng, 20, 4, 30, commuting, normal)
    P = prod([lift(U, C, V) for C in Cs])
    D = reduce_product(Cs, G)
    np.testing.assert_allclose(lift(U, D, V), P, atol=1e-11 * spec_norm(P))
    # I + G D_m = S_m ... S_1
    np.testing.assert_allclose(np.eye(4) + G @ D, prod([np.eye(4) + G @ C for C in Cs]),
                               atol=1e-11 * spec_norm(P))
    A = [lift(U, C, V) for C in Cs[:2]]
    assert (np.linalg.norm(A[0] @ A[1] - A[1] @ A[0]) < 1e-12) == commuting
    assert (np.linalg.norm(A[0] @ A[0].T - A[0].T @ A[0]) < 1e-12) == normal


def test_identity_in_exact_rational_arithmetic():
    """Рекуррентность — точное тождество для любых U, V, даже не ортонормированных."""
    q = np.random.default_rng(0)
    F = lambda *s: np.vectorize(lambda a: Fraction(int(a), 7))(q.integers(-5, 6, s)).astype(object)
    U, V, Cs = F(6, 2), F(6, 2), [F(2, 2) for _ in range(5)]
    I, G = np.array([[Fraction(int(i == j)) for j in range(6)] for i in range(6)], object), V.T.dot(U)
    P, D = I, Cs[0] * 0
    for C in Cs:
        P = (I + U.dot(C).dot(V.T)).dot(P)
        D = D + C.dot(G.dot(D)) + C
    assert np.all(P == I + U.dot(D).dot(V.T))


def test_monoid_axioms_and_inverse(rng):
    G, A, B, C = rng.standard_normal((4, 3, 3))
    np.testing.assert_allclose(circ(circ(A, B, G), C, G), circ(A, circ(B, C, G), G))
    np.testing.assert_allclose(circ(A, circ_inv(A, G), G), 0, atol=1e-10)
    np.testing.assert_allclose(circ(circ_inv(A, G), A, G), 0, atol=1e-10)


def test_radical_of_homotope(rng):
    # N = {C : G C G = 0} — идеал с N^3 = 0, размерность r^2 - rank(G)^2
    G = np.diag([1.0, 1, 0, 0])
    N = lambda: rng.standard_normal((4, 4)) * np.block([[np.zeros((2, 2)), np.ones((2, 2))],
                                                         [np.ones((2, 2)), np.ones((2, 2))]])
    a, b, c, X = N(), N(), N(), rng.standard_normal((4, 4))
    for Y in (a @ G @ X, X @ G @ a):
        np.testing.assert_allclose(G @ Y @ G, 0, atol=1e-14)
    np.testing.assert_allclose(a @ G @ b @ G @ c, 0, atol=1e-14)
    assert np.linalg.norm(a @ G @ b) > 1e-3        # индекс нильпотентности ровно 3
    L = np.kron(G, G.T)
    assert 16 - np.linalg.matrix_rank(L) == 16 - 2**2


def test_commuting_reduced_does_not_imply_commuting_full():
    G = np.diag([1.0, 0])
    C1, C2 = np.array([[1.0, 0], [0, 0]]), np.array([[0, 0], [1.0, 0]])
    np.testing.assert_array_equal(G @ C1 @ G @ C2, G @ C2 @ G @ C1)
    assert np.any(C1 @ G @ C2 != C2 @ G @ C1)


def test_spectrum_and_det(rng):
    U, V, Cs, G = family(rng, 12, 3, 1, True, False)
    A, S = lift(U, Cs[0], V), np.eye(3) + G @ Cs[0]
    z = 1.7
    np.testing.assert_allclose(np.linalg.det(z * np.eye(12) - A),
                               (z - 1) ** 9 * np.linalg.det(z * np.eye(3) - S))
    np.testing.assert_allclose(np.linalg.det(A), np.linalg.det(S))


def test_stable_reduced_unstable_full():
    # G = 0: S = I ограничен, A = I + U V^T растёт линейно
    U, V = np.eye(4)[:, :1], np.eye(4)[:, 1:2]
    D = reduce_product([np.eye(1)] * 50, V.T @ U)
    np.testing.assert_allclose(D, 50)
    assert reduced_norm(U, D, V) > 50


def test_contraction_limit_is_oblique_projector(rng):
    U, V = bases(rng, 10, 3, [1, 0.5, 0.1])
    G = V.T @ U
    lim = np.eye(10) - U @ np.linalg.inv(G) @ V.T
    for _ in range(2):   # предел не зависит от C_i
        Cs = [np.linalg.solve(G, 0.5 * np.linalg.qr(rng.standard_normal((3, 3)))[0] - np.eye(3))
              for _ in range(80)]
        P = lift(U, reduce_product(Cs, G), V)
        np.testing.assert_allclose(P, lim, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(lim, 2), 10)


def test_spectral_radius_counterexample():
    a, lam = 0.76, 0.5
    S1 = np.array([[lam, a], [0, lam]])
    rho = lambda X: max(abs(np.linalg.eigvals(X)))
    assert rho(S1) == lam and rho(S1 @ S1.T) > 1
    S1[0, 1] = 1 - lam**2 - 0.01
    assert rho(S1 @ S1.T) < 1


def test_norms(rng):
    for normal in (True, False):
        U, V, Cs, G = family(rng, 15, 4, 1, True, normal)
        M = lift(U, Cs[0], V)
        np.testing.assert_allclose(reduced_norm(U, Cs[0], V), np.linalg.norm(M, 2))
        np.testing.assert_allclose(fro2(Cs[0], G, 15), np.sum(M**2))
    X = rng.standard_normal((100, 100)) * 1e200
    np.testing.assert_allclose(spec_norm(X), np.linalg.norm(X / 1e200, 2) * 1e200)


@pytest.mark.parametrize("eps", [1e-9, 1e-3, 1e-1])
def test_error_recursion_and_window_bound(rng, eps):
    U, V, Cs, G = family(rng, 10, 3, 25, True, False)
    Ms = [lift(U, C, V) for C in Cs]
    Es = [eps * E / np.linalg.norm(E, 2) for E in rng.standard_normal((25, 10, 10))]
    X, Q = error_direct(Ms, Es)
    P = prod([M + E for M, E in zip(Ms, Es)])
    np.testing.assert_allclose(X, P - Q, atol=1e-12 * spec_norm(P))
    K = max(np.linalg.norm(prod(Ms[i:j]), 2) for i in range(25) for j in range(i + 1, 26))
    assert np.linalg.norm(X, 2) <= window_bound(K, 1.0, eps, 25) * (1 + 1e-9)


def test_window_bound_is_attained():
    # E = eps w w^T вне span[U,V]: ошибка ровно (1+eps)^m - 1 при любых C_i
    w = np.eye(4)[:, 3:]
    M = np.diag([0.5, 1, 1, 1.0])
    X, _ = error_direct([M] * 20, [0.01 * w @ w.T] * 20)
    np.testing.assert_allclose(np.linalg.norm(X, 2), window_bound(1, 1, 0.01, 20))


def test_predicted_rms(rng):
    U, V, Cs, G = family(rng, 12, 3, 15, False, False, kappa=1.5)
    Ms, s = [lift(U, C, V) for C in Cs], 1e-5
    sq = [np.sum(error_direct(Ms, s * rng.standard_normal((15, 12, 12)))[0] ** 2)
          for _ in range(400)]
    np.testing.assert_allclose(np.sqrt(np.mean(sq)), predicted_rms(Cs, G, 12, s), rtol=0.05)


def test_lowrank_exact_and_truncation_bound(rng):
    U, V, Cs, G = family(rng, 16, 3, 20, False, True)
    f = [(U, C, V) for C in Cs]
    P = prod([lift(U, C, V) for C in Cs])
    st = LowRank(16)
    for u, c, v in f:
        st.step(u, c, v)
    np.testing.assert_allclose(st.dense(), P, atol=1e-11)
    assert max(st.ranks) <= 3
    st = LowRank(16)
    for u, c, v in f:
        st.step(u, c, v, max_rank=2)
    # ||A_i|| <= 1 => ошибка не больше суммы отброшенных сингулярных чисел
    assert np.linalg.norm(st.dense() - P, 2) <= st.tau_sum * (1 + 1e-9)


def test_adaptive_rank_returns_to_zero(rng):
    U, V, Cs, G = family(rng, 16, 3, 10, False, True)
    fwd = [(U, C, V) for C in Cs]
    back = [(U, circ_inv(C, G), V) for C in Cs[::-1]]
    st, est = adaptive_product(fwd + back, 16, 1e-8)
    assert max(st.ranks) == 3 and st.ranks[-1] == 0 and est < 1e-7


def test_spec_norm_clustered_spectrum(rng):
    """Регрессия: почти единичная матрица — кластер из n - r одинаковых сингулярных чисел."""
    for r in (2, 8):
        U = np.linalg.qr(rng.standard_normal((128, r)))[0]
        P = np.eye(128) - 2 * U @ U.T
        np.testing.assert_allclose(spec_norm(P), 1)
        np.testing.assert_allclose(spec_norm(3 * np.eye(128)), 3)


def test_capped_feedback_keeps_tolerance(rng):
    U, V, Cs, G = family(rng, 32, 4, 100, False, True)
    f = [(U, C, V) for C in Cs]
    P = prod([lift(U, C, V) for C in Cs])
    st, _ = adaptive_product(f, 32, 1e-3, cap=True)
    assert np.linalg.norm(st.dense() - P, 2) < 1e-3
