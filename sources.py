"""Синтетические источники с известными условными вероятностями и классические модели."""
from __future__ import annotations

import numpy as np

KINDS = ("iid", "m1", "lag2", "sum2", "pdfa")
EXTRA = ("gen2",)                     # добавлен позже, в исходную сетку не входит


def rows(rng, n, q, conc=0.2, mix=0.02):
    """n распределений Дирихле, смешанных с равномерным (полный носитель)."""
    return (1 - mix) * rng.dirichlet(np.full(q, conc), n) + mix / q


class Source:
    """iid: порядок 0. m1: P(y|x_i). lag2: P(y|x_{i-1}). sum2: P(y|(x_{i-1}+x_i) mod q).
    gen2: P(y|x_{i-1}, x_i) — своя случайная строка для каждой пары.
    pdfa: вероятностный детерминированный автомат, 4 состояния, переход по символу."""

    def __init__(self, kind, q, rng, states=4):
        self.kind, self.q = kind, q
        if kind == "pdfa":
            self.E = rows(rng, states, q)
            self.delta = rng.integers(0, states, (states, q))
        else:
            self.P = rows(rng, {"iid": 1, "gen2": q * q}.get(kind, q), q)

    def sample(self, N, T, rng):
        """X (N, T) и истинные условные вероятности F[n, i] = p(x_{i+1} | x_1..x_i).
        У источников порядка 2 первые два символа равномерны; F[:, 0] там не используется."""
        q, X = self.q, np.zeros((N, T), int)
        F = np.zeros((N, T, q))
        X[:, 0] = rng.integers(0, q, N)
        st = self.delta[0, X[:, 0]] if self.kind == "pdfa" else None
        for i in range(T):
            if self.kind == "iid":
                F[:, i] = self.P[0]
            elif self.kind == "m1":
                F[:, i] = self.P[X[:, i]]
            elif self.kind == "pdfa":
                F[:, i] = self.E[st]
            elif i == 0:
                F[:, i] = 1 / q
            else:
                F[:, i] = self.order2(X[:, i - 1], X[:, i])
            if i + 1 < T:
                u = rng.random((N, 1))
                X[:, i + 1] = np.minimum((np.cumsum(F[:, i], 1) < u).sum(1), q - 1)
                if st is not None:
                    st = self.delta[st, X[:, i + 1]]
        return X, F

    def order2(self, b, c):
        if self.kind == "gen2":
            return self.P[b * self.q + c]
        return self.P[b] if self.kind == "lag2" else self.P[(b + c) % self.q]


def kl(F, G):
    return np.sum(F * (np.log(F) - np.log(np.maximum(G, 1e-300))), -1)


# --- классические модели: каждая возвращает функцию X -> G (N, T, q) ------------------------

def markov(X, q, k, delta):
    """Цепь порядка k, аддитивное сглаживание delta; для коротких префиксов — порядок ниже."""
    tabs = []
    for o in range(k + 1):
        c = np.full((q**o, q), float(delta))
        ctx = context(X, q, o)
        np.add.at(c, (ctx[:, max(o - 1, 0):-1].ravel(), X[:, max(o - 1, 0) + 1:].ravel()), 1)
        tabs.append(c / c.sum(1, keepdims=True))

    def predict(Z):
        G = tabs[k][context(Z, q, k)]
        for i in range(min(k - 1, Z.shape[1])):
            G[:, i] = tabs[i + 1][context(Z, q, i + 1)[:, i]]
        return G
    return predict, q**k * (q - 1)


def context(X, q, o):
    ctx = np.zeros_like(X)
    for j in range(o):
        S = np.zeros_like(X)
        S[:, j:] = X[:, :X.shape[1] - j]
        ctx = ctx + S * q**j
    return ctx


def mtd(X, q, delta=0.1, iters=40):
    """Смесь переходов (Raftery): p = lam Q0(y|x_i) + (1-lam) Q1(y|x_{i-1}), EM.
    Число параметров 2q(q-1)+1 — как эффективное число параметров исследуемого оператора."""
    a, b, y = X[:, 1:-1].ravel(), X[:, :-2].ravel(), X[:, 2:].ravel()
    lam, Q = 0.5, []
    for c in (a, b):
        t = np.full((q, q), 1.0)
        np.add.at(t, (c, y), 1)
        Q.append(t / t.sum(1, keepdims=True))
    for _ in range(iters):
        w = lam * Q[0][a, y]
        w = w / (w + (1 - lam) * Q[1][b, y])
        lam = float(np.clip(w.mean(), 1e-6, 1 - 1e-6))
        for g, (c, u) in enumerate(((a, w), (b, 1 - w))):
            t = np.full((q, q), delta)
            np.add.at(t, (c, y), u)
            Q[g] = t / t.sum(1, keepdims=True)

    def predict(Z):
        G = lam * Q[0][Z]
        G[:, 1:] += (1 - lam) * Q[1][Z[:, :-1]]
        G[:, 0] = Q[0][Z[:, 0]]
        return G
    return predict, 2 * q * (q - 1) + 1


def hmm(X, q, S, rng, iters=30, delta=0.01):
    """Скрытая марковская модель, Баум — Велш по всем последовательностям сразу."""
    pi = rng.dirichlet(np.ones(S))
    A, E = rng.dirichlet(np.ones(S), S), rng.dirichlet(np.ones(q), S)
    N, T = X.shape
    onehot = np.eye(q)[X]

    def filt(Z):
        f, c = np.zeros((*Z.shape, S)), np.zeros(Z.shape)
        for t in range(Z.shape[1]):
            a = (pi if t == 0 else f[:, t - 1] @ A) * E[:, Z[:, t]].T
            c[:, t] = a.sum(1)
            f[:, t] = a / c[:, t, None]
        return f, c
    for _ in range(iters):
        f, c = filt(X)
        b, xi = np.ones((N, S)), np.zeros((S, S))
        gam = np.zeros((N, T, S))
        gam[:, -1] = f[:, -1]
        for t in range(T - 2, -1, -1):
            e = E[:, X[:, t + 1]].T * b / c[:, t + 1, None]
            xi += f[:, t].T @ e
            b = e @ A.T
            gam[:, t] = f[:, t] * b
        A = A * xi + delta
        A /= A.sum(1, keepdims=True)
        E = np.tensordot(gam, onehot, ([0, 1], [0, 1])) + delta
        E /= E.sum(1, keepdims=True)
        pi = gam[:, 0].mean(0) + 1e-9
        pi /= pi.sum()
    return (lambda Z: filt(Z)[0] @ A @ E), S * (S - 1) + S * (q - 1) + S - 1


def nll(predict, X):
    G = predict(X)
    n, t = np.arange(len(X))[:, None], np.arange(X.shape[1] - 1)[None]
    return float(-np.log(np.maximum(G[n, t, X[:, 1:]], 1e-300))[:, 1:].mean())


def symmetric_bound(src, uniform_first2=True):
    """Точная нижняя граница среднего KL при i = 3 для ЛЮБОГО предсказателя, зависящего
    только от последнего символа и мультимножества префикса. Источники порядка 2."""
    q = src.q
    a, b, c = np.meshgrid(*[np.arange(q)] * 3, indexing="ij")
    pr = src.order2(a.ravel(), b.ravel())[np.arange(q**3), c.ravel()].reshape(q, q, q) / q**2
    F = src.order2(b.ravel(), c.ravel()).reshape(q, q, q, q)
    w = pr + pr.transpose(1, 0, 2)
    G = (pr[..., None] * F + (pr[..., None] * F).transpose(1, 0, 2, 3)) / w[..., None]
    prefixes = np.stack([a, b, c], -1).reshape(-1, 3)
    return float(np.sum(pr * kl(F, G))), prefixes, pr.ravel(), F.reshape(-1, q)
