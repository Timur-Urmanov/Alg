"""Общие подпространства семейства операторов: A_i = I + U C_i V^T + E_i.

Задача  min sum_i ||A_i - I - U C_i V^T||_F^2,  U^T U = V^T V = I_r,
решается чередующейся максимизацией f(U,V) = sum_i ||U^T B_i V||_F^2, B_i = A_i - I
(HOOI / GLRAM для разложения Таккера-2). Обозначения совпадают с README.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Fit:
    U: np.ndarray            # (n, r)
    V: np.ndarray            # (n, r)
    C: np.ndarray            # (k, r, r)
    sq_error: float          # sum_i ||E_i||_F^2
    rel_error: float         # sqrt(sq_error / sum_i ||B_i||_F^2)
    history: list = field(default_factory=list)   # f(U,V) после каждой итерации
    converged: bool = False

    def reconstruct(self) -> np.ndarray:
        """Матрицы I + U C_i V^T, форма (k, n, n)."""
        return np.eye(len(self.U)) + self.U @ self.C @ self.V.T


def top_left(W: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """r старших собственных векторов sum_i W_i W_i^T и весь его спектр (по убыванию).

    W: (k, n, m). При k*m < n выгоднее тонкое SVD, иначе — матрица Грама n x n.
    """
    k, n, m = W.shape
    X = W.transpose(1, 0, 2).reshape(n, k * m)
    if k * m < n and r <= k * m:
        Q, s, _ = np.linalg.svd(X, full_matrices=False)
        return Q[:, :r], np.r_[s**2, np.zeros(n - len(s))]
    w, Q = np.linalg.eigh(X @ X.T)
    return Q[:, ::-1][:, :r], np.clip(w[::-1], 0, None)


def T(B: np.ndarray) -> np.ndarray:
    return B.transpose(0, 2, 1)


def spectral_init(B, r):
    """Старт HOSVD: старшие подпространства sum B B^T и sum B^T B."""
    return top_left(B, r)[0], top_left(T(B), r)[0]


def error_bounds(B) -> tuple[np.ndarray, np.ndarray]:
    """Границы для оптимума E*(r)^2, r = 0..n:  max(tU,tV) <= E*^2 <= tU + tV."""
    tail = lambda w: np.clip(w.sum() - np.r_[0, np.cumsum(w)], 0, None)
    tu, tv = tail(top_left(B, 1)[1]), tail(top_left(T(B), 1)[1])
    return np.maximum(tu, tv), tu + tv


def canonicalize(U, V, C):
    """Фиксирует калибровку: sum C C^T и sum C^T C диагональны и убывают."""
    P, _ = top_left(C, C.shape[1])
    Q, _ = top_left(T(C), C.shape[1])
    return U @ P, V @ Q, P.T @ C @ Q


def fit_shared_subspace(A, r, *, subtract_identity=True, init=None, max_iter=500,
                        tol=1e-12, restarts=0, seed=0) -> Fit:
    """Чередующаяся максимизация. init=(U0,V0) или None (HOSVD); restarts — число
    дополнительных случайных стартов, возвращается лучший результат."""
    A = np.asarray(A, float)
    k, n, _ = A.shape
    if not 1 <= r <= n:
        raise ValueError("нужно 1 <= r <= n")
    B = A - np.eye(n) if subtract_identity else A
    total = float(np.sum(B**2))
    rng = np.random.default_rng(seed)
    starts = [init if init is not None else spectral_init(B, r)]
    starts += [tuple(np.linalg.qr(rng.standard_normal((n, r)))[0] for _ in "UV")
               for _ in range(restarts)]

    best = None
    for U, V in starts:
        hist, ok = [float(np.sum((U.T @ B @ V) ** 2))], False
        for _ in range(max_iter):
            U, _ = top_left(B @ V, r)
            V, _ = top_left(T(B) @ U, r)
            hist.append(float(np.sum((U.T @ B @ V) ** 2)))
            if hist[-1] - hist[-2] <= tol * max(total, 1e-300):
                ok = True
                break
        if best is None or hist[-1] > best[2][-1]:
            best = (U, V, hist, ok)
    U, V, hist, ok = best
    U, V, C = canonicalize(U, V, U.T @ B @ V)
    sq = float(np.sum((B - U @ C @ V.T) ** 2))
    return Fit(U, V, C, sq, float(np.sqrt(sq / total)) if total else 0.0, hist, ok)


def independent_svd(B, r) -> np.ndarray:
    """Базовый вариант без общих базисов: усечённое SVD каждой B_i отдельно."""
    P, s, Qt = np.linalg.svd(B, full_matrices=False)
    return (P[..., :r] * s[..., None, :r]) @ Qt[..., :r, :]


def sin_theta(U, W) -> float:
    """||sin Theta(U,W)||_F для ортонормированных базисов."""
    return float(np.linalg.norm(W - U @ (U.T @ W)))


# --- локальный анализ в стационарной точке ------------------------------------------

@dataclass
class Local:
    H: np.ndarray      # матрица второй вариации размера 2r(n-r)
    margin: float      # lambda_min(H); > 0 <=> строгий локальный максимум f
    rate: float        # асимптотический множитель ошибки подпространства за цикл ALS
    Up: np.ndarray     # базис дополнения к U
    Vp: np.ndarray


def _complement(U):
    return np.linalg.qr(U, mode="complete")[0][:, U.shape[1]:]


def local_analysis(B, U, V) -> Local:
    """Плотная H для малых n: f(X,Y) = f* - <Z, H Z> + O(|Z|^3), Z = (vec X, vec Y),
    U -> U + Up X, V -> V + Vp Y (vec — построчно)."""
    n, r = U.shape
    m = n - r
    Up, Vp = _complement(U), _complement(V)
    C, D, F, G = U.T @ B @ V, Up.T @ B @ V, U.T @ B @ Vp, Up.T @ B @ Vp
    I_m, I_r = np.eye(m), np.eye(r)
    Su = np.kron(I_m, np.einsum("iab,icb->ac", C, C)) - np.kron(np.einsum("iab,icb->ac", D, D), I_r)
    Sv = np.kron(I_m, np.einsum("iba,ibc->ac", C, C)) - np.kron(np.einsum("iba,ibc->ac", F, F), I_r)
    # K: Y -> sum_i (D_i Y^T F_i^T + G_i Y C_i^T)
    K = np.einsum("iaq,ibp->abpq", D, F) + np.einsum("iap,ibq->abpq", G, C)
    K = K.reshape(m * r, m * r)
    H = np.block([[Su, -K], [-K.T, Sv]])
    rate = float(np.max(np.abs(np.linalg.eigvals(
        np.linalg.solve(Su, K) @ np.linalg.solve(Sv, K.T)))))
    return Local(H, float(np.linalg.eigvalsh(H)[0]), rate, Up, Vp)


def first_order_shift(B, dB, U, V, loc: Local):
    """Линейный отклик подпространств (X, Y) = H^{-1} g на возмущение dB."""
    n, r = U.shape
    Up, Vp = loc.Up, loc.Vp
    C, D, F = U.T @ B @ V, Up.T @ B @ V, U.T @ B @ Vp
    dC, dD, dF = U.T @ dB @ V, Up.T @ dB @ V, U.T @ dB @ Vp
    gx = np.sum(dD @ T(C) + D @ T(dC), 0)
    gy = np.sum(T(dF) @ C + T(F) @ dC, 0)
    z = np.linalg.solve(loc.H, np.r_[gx.ravel(), gy.ravel()])
    return z[: (n - r) * r].reshape(n - r, r), z[(n - r) * r:].reshape(n - r, r)


def truncate(M, r):
    """Лучшее приближение ранга r (r=None — без ограничения)."""
    if r is None:
        return M
    U, s, Vt = np.linalg.svd(M)
    return (U[:, :r] * s[:r]) @ Vt[:r]


def fit_mean_shared(B, r, s=None, max_iter=200, tol=1e-9):
    """B_i ~ M + U C_i V^T, rank M <= s. Возвращает (M, семейство приближений).

    s=None: точно M = среднее, U, V — общие базисы центрированного семейства.
    Иначе чередование двух точных шагов; ошибка не возрастает, глобальный оптимум не гарантирован."""
    B = np.asarray(B, float)
    M = truncate(B.mean(0), s)
    if r == 0:
        return M, np.broadcast_to(M, B.shape)

    def fit(X):
        f = fit_shared_subspace(X, r, subtract_identity=False)
        return f.U @ f.C @ f.V.T

    S, last, total = fit(B - M), np.inf, np.sum(B**2)
    for _ in range(0 if s is None else max_iter):
        err = np.sum((B - M - S) ** 2)
        if last - err <= tol * total:
            break
        last = err
        M = truncate((B - S).mean(0), s)
        S = fit(B - M)
    return M, M + S
