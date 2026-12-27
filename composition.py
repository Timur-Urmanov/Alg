"""Композиции P_m = A_m ... A_1 операторов A_i = I + U C_i V^T + E_i.

Обозначения совпадают с COMPOSITION.md:  G = V^T U,  S_i = I + G C_i,
Q_m = I + U D_m V^T — точное произведение структурных частей.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --- алгебра ------------------------------------------------------------------------

def circ(C, D, G):
    """C o D: (I + U C V^T)(I + U D V^T) = I + U (C o D) V^T."""
    return C + D + C @ G @ D


def circ_inv(C, G):
    """Обратный элемент; существует <=> det(I + G C) != 0."""
    return -C @ np.linalg.inv(np.eye(len(G), dtype=C.dtype) + G @ C)


def reduce_product(Cs, G, checkpoints=None):
    """Рекуррентность D_m = C_m + (I + C_m G) D_{m-1}, D_0 = 0; O(m r^3), память O(r^2).

    Возвращает D_m либо словарь {m: D_m} для заданных checkpoints."""
    D = np.zeros_like(G)
    out, want = {}, set(checkpoints or ())
    for m, C in enumerate(Cs, 1):
        D = D + C @ (G @ D) + C
        if m in want:
            out[m] = D
    return out if checkpoints else D


def lift(U, D, V):
    return np.eye(len(U)) + U @ D @ V.T


def spec_norm(X) -> float:
    """||X||_2 через старшее собственное число X^T X с защитой от переполнения."""
    s = float(np.max(np.abs(X)))
    if s == 0 or not np.isfinite(s):
        return s
    Y = X / s
    n = len(Y)
    if n <= 64:
        return s * float(np.linalg.norm(Y, 2))
    # полный спектр: режим «только старшее» в LAPACK падает на кластерах (P близко к I)
    return s * float(np.sqrt(np.linalg.eigvalsh(Y.T @ Y)[-1]))


def reduced_norm(U, D, V) -> float:
    """||I + U D V^T||_2 за O(n r^2 + r^3): вне span[U,V] оператор тождествен."""
    n = len(U)
    Q, _ = np.linalg.qr(np.hstack([U, V]))
    p = Q.shape[1]
    small = np.eye(p) + (Q.T @ U) @ D @ (V.T @ Q)
    s = float(np.linalg.norm(small, 2))
    return max(1.0, s) if p < n else s


def fro2(D, G, n) -> float:
    """||I + U D V^T||_F^2 для ортонормированных U, V."""
    return float(n + 2 * np.trace(D @ G) + np.sum(D**2))


# --- распространение ошибки -----------------------------------------------------------

def error_direct(Ms, Es):
    """X_m = P_m - Q_m по рекуррентности X_m = A_m X_{m-1} + E_m Q_{m-1}.

    Не страдает от вычитания близких P_m и Q_m. Плотный вариант для малых n."""
    n = Ms[0].shape[0]
    X, Q = np.zeros((n, n)), np.eye(n)
    for M, E in zip(Ms, Es):
        X = (M + E) @ X + E @ Q
        Q = M @ Q
    return X, Q


def window_bound(K, omega, eps, m):
    """Если ||M_j...M_i|| <= K omega^(длина) для всех окон и ||E_i|| <= eps, то
    ||P_m - Q_m|| <= K[(omega + K eps)^m - omega^m]."""
    return K * ((omega + K * eps) ** m - omega**m)


def predicted_rms(Cs, G, n, s):
    """Первый порядок для независимых E_i с элементами N(0, s^2):
    sqrt(E||X_m||_F^2) ~ s sqrt( sum_j ||M_{m:j+1}||_F^2 ||Q_{j-1}||_F^2 )."""
    m, r = len(Cs), len(G)
    pre, D = [], np.zeros((r, r))
    for C in Cs:
        pre.append(fro2(D, G, n))
        D = circ(C, D, G)
    suf, D = [0.0] * m, np.zeros((r, r))
    for j in range(m - 1, -1, -1):
        suf[j] = fro2(D, G, n)
        D = circ(D, Cs[j], G)
    return s * float(np.sqrt(np.sum(np.sqrt(pre) ** 2 * np.array(suf))))


# --- генераторы семейств --------------------------------------------------------------

def orth(rng, n, r):
    return np.linalg.qr(rng.standard_normal((n, r)))[0]


def bases(rng, n, r, cosines=None):
    """Ортонормированные U, V с заданными косинусами главных углов (None: U = V)."""
    if cosines is None:
        U = orth(rng, n, r)
        return U, U.copy()
    Q = orth(rng, n, 2 * r)
    U, W, c = Q[:, :r], Q[:, r:], np.asarray(cosines, float)
    V = U * c + W * np.sqrt(1 - c**2)
    return U @ orth(rng, r, r), V @ orth(rng, r, r)


def cond_matrix(rng, r, kappa):
    """W с числом обусловленности kappa: сингулярные числа геометрически от 1 до 1/kappa."""
    return orth(rng, r, r) @ np.diag(np.geomspace(1, 1 / kappa, r)) @ orth(rng, r, r)


def spectrum(rng, r, decay=0.01):
    """Собственные числа |lam| = exp(-u), u ~ U(0, decay), случайный знак."""
    return rng.choice([-1.0, 1.0], r) * np.exp(-rng.uniform(0, decay, r))


def family(rng, n, r, m, commuting, normal, kappa=3.0, cos_min=0.3, decay=0.01):
    """(U, V, Cs, G). У каждого S_i спектральный радиус <= 1.

    normal: U = V, S_i симметричны, значит A_i нормальны.
    иначе: cos главных углов от cos_min до 1, S_i = W L W^{-1}, cond(W) = kappa.
    commuting: общий собственный базис W для всех i, иначе у каждого i свой."""
    cos = None if normal else np.geomspace(1, cos_min, r)
    U, V = bases(rng, n, r, cos)
    G = V.T @ U
    draw = (lambda: orth(rng, r, r)) if normal else (lambda: cond_matrix(rng, r, kappa))
    W = draw()
    Ss = []
    for _ in range(m):
        if not commuting:
            W = draw()
        Ss.append((W * spectrum(rng, r, decay)) @ (W.T if normal else np.linalg.inv(W)))
    Cs = np.linalg.solve(G, np.array(Ss) - np.eye(r))
    return U, V, Cs, G


# --- адаптивная редукция ----------------------------------------------------------------

@dataclass
class LowRank:
    """P ~ I + X Y^T с перестраиваемым базисом и изменяемым рангом."""
    n: int
    X: np.ndarray = None
    Y: np.ndarray = None
    tau_sum: float = 0.0
    ranks: list = field(default_factory=list)

    def __post_init__(self):
        if self.X is None:
            self.X, self.Y = np.zeros((self.n, 0)), np.zeros((self.n, 0))

    def step(self, U, C, V, tau=0.0, max_rank=None):
        """Умножить слева на I + U C V^T и обрезать: хвост сингулярных чисел <= tau.
        Возвращает спектральную норму отброшенной части."""
        X = np.hstack([self.X, U])
        Y = np.hstack([self.Y, (V + self.Y @ (self.X.T @ V)) @ C.T])
        Qx, Rx = np.linalg.qr(X)
        Qy, Ry = np.linalg.qr(Y)
        P, s, Zt = np.linalg.svd(Rx @ Ry.T)
        floor = 1e-15 * max(1.0, s[0])
        p = int(np.sum(s > max(tau, floor)))
        if max_rank is not None:
            p = min(p, max_rank)
        cut = float(s[p]) if p < len(s) else 0.0
        self.X, self.Y = Qx @ (P[:, :p] * s[:p]), Qy @ Zt[:p].T
        self.ranks.append(p)
        self.tau_sum += cut
        return cut

    def apply(self, Z):
        return Z + self.X @ (self.Y.T @ Z)

    def dense(self):
        return np.eye(self.n) + self.X @ self.Y.T

    def norm(self):
        s = np.linalg.norm(self.X, 2) if self.X.shape[1] else 0.0
        return max(1.0, s)


def adaptive_product(factors, n, tol, *, feedback=True, cap=False, probes=8, seed=0):
    """Ранг выбирается по спектру P - I и по оценке накопленной ошибки.

    Порог шага: tau_j = g * tol * ||P_j|| / m. При feedback множитель g управляется
    оценкой ошибки обрезаний на случайных пробных векторах: бюджет к шагу j равен
    tol * j/m; при перерасходе g уменьшается вдвое, при запасе больше 4x растёт вдвое.
    cap (добавлен после просмотра результатов): порог шага не больше половины остатка
    бюджета. Без него g растёт неограниченно и одна грубая обрезка необратимо портит P."""
    m = len(factors)
    state, g = LowRank(n), 1.0
    Z = np.random.default_rng(seed).standard_normal((n, probes))
    T = Z.copy()
    est = 0.0
    for j, (U, C, V) in enumerate(factors, 1):
        scale = state.norm()
        tau = g * tol * scale / m
        if cap:
            tau = min(tau, max(0.0, tol * j / m - est) * scale / 2)
        state.step(U, C, V, tau=tau)
        if feedback:
            T = T + U @ (C @ (V.T @ T))
            # относительная ошибка в норме Фробениуса на пробах — оценка ||err||_F / ||P||_2
            est = np.linalg.norm(T - state.apply(Z)) / np.sqrt(probes) / state.norm()
            budget = tol * j / m
            g = g / 2 if est > budget else min(2 * g, 2.0**20) if est < budget / 4 else g
    return state, est
