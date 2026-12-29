"""Тесты к SEQUENCE_ALGEBRA.md: градиенты, якобианы, причинность, тождества, эквивариантность."""
import numpy as np
import pytest

import context_model as cm
import seq_algebra as sa
from composition import circ

FORMS = ("full", "one", "shared", "random")


def f64(p):
    return {k: v.astype(float) for k, v in p.items()}


@pytest.fixture
def rng():
    return np.random.default_rng(5)


def perturbed(rng, q, d, **kw):
    p = f64(sa.init(q, d, rng, **kw))
    return {a: v + 0.1 * rng.standard_normal(v.shape) for a, v in p.items()}


def check_grad(rng, p, f):
    _, g = f(p)
    assert set(g) == set(p)
    for a in p:
        u = rng.standard_normal(p[a].shape)
        L = lambda t: f({**p, a: p[a] + t * u})[0]
        np.testing.assert_allclose((L(1e-6) - L(-1e-6)) / 2e-6, np.sum(g[a] * u), rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("pos", ["fade", "rel", "abs"])
def test_gradients(rng, form, pos):
    p = perturbed(rng, 4, 6, layers=3, form=form, rank=2, pos=pos)
    X = rng.integers(0, 4, (3, 7))
    check_grad(rng, p, lambda P: sa.loss_grad(P, X, layers=3, pos=pos))


def test_prefix_gradients(rng):
    p = perturbed(rng, 4, 6, layers=2)
    X = rng.integers(0, 4, (2, 6))
    check_grad(rng, p, lambda P: sa.prefix_loss_grad(P, X, layers=2))


def test_prefix_mode_is_rerun_on_each_prefix(rng):
    p = perturbed(rng, 4, 6, layers=2)
    X = rng.integers(0, 4, (2, 6))
    Z = sa.prefix_forward(p, X, layers=2)[0]
    for m in range(6):
        Xm = X[:, :m + 1]
        z = sa.forward(p, Xm, layers=2, mask=np.ones((m + 1, m + 1), bool))[0]
        np.testing.assert_allclose(Z[:, m], z[:, m], atol=1e-12)


def test_matches_previous_implementation(rng):
    """Режим abs без позиционной совместимости совпадает с context_model (MARKOV.md)."""
    p = f64(sa.init(5, 8, rng, layers=3, pos="abs"))
    X = rng.integers(0, 5, (2, 9))
    old = {"phi": p["phi"], "W": p["Q"], "M": p["M"], "Wv": p["Wv"]}
    np.testing.assert_allclose(sa.forward(p, X, layers=3, pos="abs")[0],
                               cm.forward(old, X, cm.sinusoid(9, 8), 3)[0], atol=1e-12)


@pytest.mark.parametrize("pos", ["fade", "rel", "abs"])
def test_jacobian_matches_finite_differences(rng, pos, monkeypatch):
    T, d, L = 6, 6, 2
    p = perturbed(rng, 4, d, layers=L, pos=pos)
    x = rng.integers(0, 4, T)
    A, _ = sa.network_jacobians(p, x, layers=L, pos=pos)
    P = np.linalg.multi_dot(A[::-1])
    H0 = sa.embed(p, x[None], pos)[0]

    def out(H):                                               # вход X^0 подаётся напрямую
        monkeypatch.setattr(sa, "embed", lambda *_: H[None])
        return sa.forward(p, x[None], layers=L, pos=pos)[1]["Hs"][-1][0].ravel()
    E = 1e-6 * np.eye(T * d)
    num = np.stack([(out(H0 + e.reshape(T, d)) - out(H0 - e.reshape(T, d))) / 2e-6 for e in E], 1)
    np.testing.assert_allclose(P, num, atol=1e-7)


def test_causality_and_prefix_consistency(rng):
    """Выход на префиксе не зависит от продолжения; якобиан блочно-нижнетреугольный."""
    p = perturbed(rng, 4, 6, layers=3)
    X = rng.integers(0, 4, (2, 10))
    z = sa.forward(p, X, layers=3)[0]
    np.testing.assert_allclose(sa.forward(p, X[:, :6], layers=3)[0], z[:, :6], atol=1e-12)
    A, _ = sa.network_jacobians(p, X[0], layers=3)
    P = np.linalg.multi_dot(A[::-1]).reshape(10, 6, 10, 6)
    assert np.abs(P[np.triu_indices(10, 1)[0], :, np.triu_indices(10, 1)[1]]).max() == 0


def test_layer_identities(rng):
    """Блок (i, j) = перенос a_ij W + ключевая поправка ранга 1 (+ запросная при j = i).
    Ключевые поправки в сумме по j дают 0, переносы дают W."""
    T, d = 7, 6
    H, M, W = rng.standard_normal((T, d)), rng.standard_normal((d, d)), rng.standard_normal((d, d))
    J, a = sa.layer_jacobian(H, M, W)
    c, v = 1 / np.sqrt(d), H @ W.T
    for i in range(T):
        dv = v - a[i] @ v
        blocks = J[i].transpose(1, 0, 2).copy()                # (j, a, b)
        blocks[i] -= c * np.einsum("j,ja,jb->ab", a[i], dv, H @ M.T)   # запросная часть
        np.testing.assert_allclose(blocks.sum(0), W, atol=1e-12)
        for j in range(i + 1):
            key = blocks[j] - a[i, j] * W
            assert np.linalg.matrix_rank(key, tol=1e-10) <= 1
        assert np.allclose(blocks[i + 1:], 0)


def test_state_bound(rng):
    """||sum_j a_ij W x_j|| <= max_j ||W x_j|| при любой длине."""
    H, M, W = rng.standard_normal((50, 6)), 3 * rng.standard_normal((6, 6)), rng.standard_normal((6, 6))
    J, a = sa.layer_jacobian(H, M, W)
    h = a @ (H @ W.T)
    assert np.all(np.linalg.norm(h, axis=1) <= np.linalg.norm(H @ W.T, axis=1).max() + 1e-12)


def test_relative_scores_are_toeplitz(rng):
    """Позиционная часть совместимости зависит только от i - j."""
    F = sa.lag_features(9)
    S = np.tensordot(rng.standard_normal(len(F)), F, 1)
    for t in range(1, 9):
        assert np.allclose(np.diag(S, -t), np.diag(S, -t)[0])


def test_order_invariance_at_depth_one_broken_at_depth_two(rng):
    """Без позиций слой 1 не различает abb и bab на последней позиции, композиция различает."""
    p = perturbed(rng, 3, 6, layers=2, pos="none")
    X = np.array([[0, 1, 1], [1, 0, 1]])
    z1 = sa.forward(p, X, layers=1, pos="none")[0][:, -1]
    z2 = sa.forward(p, X, layers=2, pos="none")[0][:, -1]
    np.testing.assert_allclose(z1[0], z1[1], atol=1e-12)
    assert np.abs(z2[0] - z2[1]).max() > 1e-3


def cyclic(q, d, rng, layers):
    """Параметры, эквивариантные к сдвигу алфавита a -> a + t (mod q)."""
    m = d // 2
    ks = np.arange(1, m + 1) % q
    ang = 2 * np.pi * np.outer(np.arange(q), ks) / q             # (q, m)
    phi = np.zeros((q, d))
    phi[:, 0::2], phi[:, 1::2] = np.cos(ang), np.sin(ang)

    def commuting():
        X = np.zeros((d, d))
        for b in range(m):
            x, y = rng.standard_normal(2)
            X[2 * b:2 * b + 2, 2 * b:2 * b + 2] = [[x, -y], [y, x]]
        return X
    D = commuting()
    p = {"phi": phi, "Q": phi @ D, "M": np.stack([commuting() for _ in range(layers)]),
         "Wv": np.stack([0.5 * commuting() for _ in range(layers)]), "pos": rng.standard_normal((layers, 2 * sa.K_FREQ)),
         "g": np.full((layers, 1), 0.4)}
    return p


def test_cyclic_equivariance(rng):
    q, d, L = 5, 8, 3
    p = cyclic(q, d, rng, L)
    X = rng.integers(0, q, (3, 9))
    P = sa.predict(p, X, layers=L)
    for t in range(1, q):
        Pt = sa.predict(p, (X + t) % q, layers=L)
        np.testing.assert_allclose(Pt, np.roll(P, t, -1), atol=1e-10)


def test_shared_bases_give_exact_reduction(rng):
    """Общие базисы (обученные или случайные): композиция якобианов точно сводится к r-мерной."""
    T, d, L = 6, 8, 3
    p = perturbed(rng, 4, d, layers=L, form="shared", rank=2)
    x = rng.integers(0, 4, T)
    A, _ = sa.network_jacobians(p, x, layers=L)
    orth = lambda Y: np.linalg.qr(Y)[0]
    Uo, Vo = orth(p["R"][0]), orth(np.hstack([p["Lt"][0].T, p["U"][0], p["V"][0]]))
    U, V = np.kron(np.eye(T), Uo), np.kron(np.eye(T), Vo)
    G, D, I = V.T @ U, np.zeros((U.shape[1], V.shape[1])), np.eye(T * d)
    for B in A - I:
        np.testing.assert_allclose(U @ (U.T @ B @ V) @ V.T, B, atol=1e-12)
        D = circ(U.T @ B @ V, D, G)
    np.testing.assert_allclose(I + U @ D @ V.T, np.linalg.multi_dot(A[::-1]), atol=1e-11)


def test_composed_lag_support(rng):
    """Если слои видят только лаги из S_l (и 0), композиция видит только суммы лагов."""
    T, d, L = 9, 5, 3
    p = perturbed(rng, 4, d, layers=L)
    lag = np.subtract.outer(np.arange(T), np.arange(T))
    orig = sa.causal_mask
    try:
        sa.causal_mask = lambda T_: (lag == 0) | (lag == 2)
        A, _ = sa.network_jacobians(p, rng.integers(0, 4, T), layers=L)
    finally:
        sa.causal_mask = orig
    P = np.linalg.multi_dot(A[::-1]).reshape(T, d, T, d)
    E = np.linalg.norm(P, axis=(1, 3))
    allowed = np.isin(lag, [0, 2, 4, 6])
    assert E[~allowed].max() == 0 and E[allowed & (lag >= 0)].min() > 0


def test_prototype_configuration(rng):
    """Размеры первого прототипа: q = 8, T = 16, d = 32, глубина 4, все четыре формы."""
    X = rng.integers(0, 8, (4, 16))
    for form in FORMS:
        p = sa.init(8, 32, rng, layers=4, form=form, rank=8)
        P = sa.predict(p, X, layers=4)
        assert P.shape == (4, 16, 8) and np.allclose(P.sum(-1), 1)
        A, att = sa.network_jacobians(p, X[0], layers=4)
        assert A.shape == (4, 512, 512) and np.allclose(np.triu(att[0], 1), 0)


def test_fade_tail_bound_and_dilution(rng):
    """|S - спад| <= B: без спада a_ij <= e^{2B}/i; со спадом a_ij <= e^{2B - gamma (i-j)}."""
    T, d = 60, 6
    H, M = rng.standard_normal((T, d)), 0.3 * rng.standard_normal((d, d))
    S = H @ M @ H.T / np.sqrt(d)
    B, lag = np.abs(S).max(), sa.abs_lag(T)
    a = sa.layer_jacobian(H, M, np.eye(d))[1]
    assert np.all(a.max(1) <= np.exp(2 * B) / np.arange(1, T + 1) + 1e-12)
    a = sa.layer_jacobian(H, M, np.eye(d), -0.5 * lag)[1]
    assert np.all(a <= np.tril(np.exp(2 * B - 0.5 * lag)) + 1e-12)


def test_block_norm_bound(rng):
    """max_i sum_j ||J_ij|| <= ||W|| (1 + 4 ||M|| R^2 / sqrt(d)) при любой длине."""
    d = 6
    M, W = rng.standard_normal((d, d)), rng.standard_normal((d, d))
    for T in (5, 40):
        H = rng.standard_normal((T, d))
        J = sa.layer_jacobian(H, M, W)[0]
        lhs = np.linalg.norm(J.transpose(0, 2, 1, 3), 2, axis=(2, 3)).sum(1).max()
        R = np.linalg.norm(H, axis=1).max()
        assert lhs <= np.linalg.norm(W, 2) * (1 + 4 * np.linalg.norm(M, 2) * R**2 / np.sqrt(d))


def test_spectrum_is_diagonal_blocks(rng):
    """det(zI - P) = prod_i det(zI - P_ii): связь между позициями в спектр не входит."""
    T, d, L = 5, 4, 3
    p = perturbed(rng, 4, d, layers=L)
    A, _ = sa.network_jacobians(p, rng.integers(0, 4, T), layers=L)
    P = np.linalg.multi_dot(A[::-1])
    D = [np.linalg.multi_dot([a.reshape(T, d, T, d)[i, :, i] for a in A[::-1]]) for i in range(T)]
    for z in (0.3 + 0.7j, -1.1 + 0.2j, 2.0):
        np.testing.assert_allclose(np.linalg.det(z * np.eye(T * d) - P),
                                   np.prod([np.linalg.det(z * np.eye(d) - x) for x in D]), rtol=1e-8)


@pytest.mark.parametrize("r", [2, 3])
def test_random_bases_reach_any_shared_network(rng, r):
    """3r <= d, без фиксированного вектора в состоянии: та же функция на случайных базисах."""
    d, L = 9, 3
    p = perturbed(rng, 4, d, layers=L, form="shared", rank=r)
    U, V, R = (rng.standard_normal((d, r)) for _ in range(3))
    Lt = rng.standard_normal((r, d))
    q, cond = sa.transport_to_bases(p, U, V, R, Lt, rng)
    M, W = sa.matrices(q)
    np.testing.assert_allclose(M, U @ q["C"] @ V.T, atol=1e-9)    # ядра действительно в новых базисах
    np.testing.assert_allclose(W, R @ q["K"] @ Lt, atol=1e-9)
    X = rng.integers(0, 4, (3, 8))
    np.testing.assert_allclose(sa.predict(q, X, layers=L), sa.predict(p, X, layers=L), atol=1e-9)
    assert np.isfinite(cond)


def test_fixed_state_vector_breaks_coordinate_change(rng):
    """С синусоидой в состоянии та же замена координат меняет функцию."""
    d, L, r = 8, 2, 2
    p = perturbed(rng, 4, d, layers=L, form="shared", rank=r, pos="rel")
    U, V, R = (rng.standard_normal((d, r)) for _ in range(3))
    q, _ = sa.transport_to_bases(p, U, V, R, rng.standard_normal((r, d)), rng)
    X = rng.integers(0, 4, (3, 8))
    a = {k: v for k, v in p.items() if k != "pos"}
    b = {k: v for k, v in q.items() if k != "pos"}
    assert np.abs(sa.predict(a, X, layers=L, pos="abs") - sa.predict(b, X, layers=L, pos="abs")).max() > 1e-3


def test_causal_but_length_dependent_does_not_commute():
    X = np.arange(10.0).reshape(5, 2)
    F = lambda X: X / len(X)
    assert not np.allclose(F(X)[:3], F(X[:3]))


def test_key_corrections_cancel_only_for_exponential(rng):
    H, M, W = rng.standard_normal((5, 4)), *rng.standard_normal((2, 4, 4))
    s, v = H[-1] @ M @ H.T, H @ W.T
    for f, df, zero in ((np.exp, np.exp, True),
                        (lambda s: np.log1p(np.exp(s)), lambda s: 1 / (1 + np.exp(-s)), False)):
        h = f(s) @ v / f(s).sum()
        assert (np.linalg.norm(df(s) @ (v - h)) < 1e-10) == zero


def test_diagonal_block_depends_on_prefix(rng):
    d, T = 4, 5
    H, M, W = rng.standard_normal((T, d)), *rng.standard_normal((2, d, d))
    block = lambda H: sa.layer_jacobian(H, M, W)[0].reshape(T, d, T, d)[-1, :, -1]
    H2 = H.copy()
    H2[0] += 1
    assert abs(np.trace(block(H)) - np.trace(block(H2))) > 1e-3


@pytest.mark.parametrize("d,r", [(9, 3), (32, 4), (32, 8)])
def test_explicit_coordinate_change(rng, d, r):
    """Построение из предложения 6; U, V, L, R и U', V', L', R'."""
    A, B = [[rng.standard_normal((d, r)) for _ in range(4)] for _ in range(2)]
    ker = lambda R: np.linalg.svd(R.T)[2][r:].T[:, :d - 3 * r]
    S = np.hstack(A[:3] + [ker(A[3])])
    S2 = np.hstack([B[k] @ np.linalg.solve(B[3].T @ B[k], A[3].T @ A[k]) for k in range(3)] + [ker(B[3])])
    H = S2 @ np.linalg.inv(S)
    assert np.linalg.matrix_rank(H) == d
    np.testing.assert_allclose(B[3].T @ H, A[3].T, atol=1e-6)
    for k in range(3):
        Y = H @ A[k]
        assert np.linalg.norm(Y - B[k] @ np.linalg.lstsq(B[k], Y, rcond=None)[0]) < 1e-6 * np.linalg.norm(Y)


def test_one_residual_layer_constraint(rng):
    """Предложение 7: l(b,c) - l(c,c) = lam (u_b - u_c), lam в [0, 1]."""
    p = perturbed(rng, 4, 8, layers=1)
    c0 = lambda z: z - z.mean(-1, keepdims=True)
    l = lambda *x: c0(np.log(sa.predict(p, np.array([x]), layers=1)[0, -1]))
    u = c0(p["phi"] @ p["Wv"][0].T @ p["Q"].T)
    for b in range(4):
        for c in range(4):
            if b != c:
                w, y = u[b] - u[c], l(b, c) - l(c, c)
                lam = y @ w / (w @ w)
                assert 0 <= lam <= 1
                np.testing.assert_allclose(y, lam * w, atol=1e-10)


def test_lag_energy_zero_level():
    """Равные веса: доля лага 1 равна 0.325, а не нулю."""
    i = np.arange(2, 17)
    assert abs((1 / i**2).sum() / ((i - 1) / i**2).sum() - 0.325) < 1e-3
