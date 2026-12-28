"""Последовательностная алгебраическая система (спецификация: SEQUENCE_ALGEBRA.md, раздел 1).

Состояние X in R^{T x d}. Один оператор (слой l):
    S_ij = x_i^T M_l x_j / sqrt(d) + pi_l(i - j),       j in N(i)  (причинно: j <= i)
    a_ij = exp(S_ij) / sum_{k in N(i)} exp(S_ik)
    F_l(X)_i = x_i + sum_j a_ij W_l x_j
pi_l(t) = sum_k alpha_lk cos(w_k t) + beta_lk sin(w_k t) - g_l^2 |t| — позиционная совместимость.
Режимы pos: "fade" — вся pi (основной), "rel" — без линейного спада, "abs" — pi = 0, а к состоянию
добавлена синусоида psi(i), как в MARKOV.md, "none" — без позиций.
Система: X^0 = Phi[x] (+ psi(i) в режиме "abs"),  X^L = F_L o ... o F_1 (X^0),  p_i = softmax(Q x^L_i).

Формы весов слоёв: full — свои M_l, W_l; one — одни на все слои; shared — M_l = U C_l V^T,
W_l = R K_l L^T с общими U, V, R, L; random — как shared, базисы случайные и не обучаются.
"""
from __future__ import annotations

import numpy as np

K_FREQ = 8
OMEGA = np.pi * 64.0 ** (-np.arange(K_FREQ) / (K_FREQ - 1))   # от pi до pi/64
BASES = ("U", "V", "R", "Lt")


def sinusoid(T, d, base=100.0):
    assert d % 2 == 0, "синусоидам нужна чётная размерность"
    j, k = np.arange(T)[:, None], np.arange(d // 2)[None]
    a = j / base ** (2 * k / d)
    out = np.zeros((T, d))
    out[:, 0::2], out[:, 1::2] = np.sin(a), np.cos(a)
    return out


def lag_features(T):
    """(2K, T, T): cos(w_k (i-j)), sin(w_k (i-j))."""
    t = np.arange(T)[:, None] - np.arange(T)[None]
    return np.concatenate([np.cos(OMEGA[:, None, None] * t), np.sin(OMEGA[:, None, None] * t)])


def causal_mask(T):
    return np.tri(T, dtype=bool)


# --- параметры ----------------------------------------------------------------------

def init(q, d, rng, *, layers, form="full", rank=8, pos="fade", dtype=np.float32):
    n = lambda *s: rng.standard_normal(s)
    k = 1 if form == "one" else layers
    p = {"phi": n(q, d), "Q": n(q, d) * (0.1 / np.sqrt(d))}
    if form in ("full", "one"):
        p["M"], p["Wv"] = n(k, d, d) / np.sqrt(d), 0.1 * n(k, d, d) / np.sqrt(d)
    else:
        r = rank
        p.update(U=n(1, d, r) / np.sqrt(d), V=n(1, d, r) / np.sqrt(d), R=n(1, d, r) / np.sqrt(d),
                 Lt=n(1, r, d) / np.sqrt(d), C=np.broadcast_to(np.eye(r) * np.sqrt(d / r), (k, r, r)).copy(),
                 K=0.1 * n(k, r, r) * np.sqrt(d) / r)
    if pos in ("rel", "fade"):
        p["pos"] = np.zeros((k, 2 * K_FREQ))
    if pos == "fade":
        p["g"] = np.full((k, 1), 0.3)
    return {a: v.astype(dtype) for a, v in p.items()}


def frozen(form):
    return BASES if form == "random" else ()


def matrices(p):
    if "M" in p:
        return p["M"], p["Wv"]
    return p["U"] @ p["C"] @ p["V"].transpose(0, 2, 1), p["R"] @ p["K"] @ p["Lt"]


def block_params(p, form):
    keys = {"full": ("M", "Wv"), "one": ("M", "Wv"), "shared": BASES + ("C", "K"), "random": ("C", "K")}[form]
    return int(sum(p[a].size for a in keys))


# --- прямой и обратный проход ------------------------------------------------------------

def pos_scores(p, i, T, F=None):
    """Позиционная часть совместимости слоя i, (T, T)."""
    S = np.zeros((T, T))
    if "pos" in p:
        S = np.tensordot(p["pos"][i], lag_features(T) if F is None else F, 1)
    if "g" in p:
        S = S - p["g"][i, 0] ** 2 * abs_lag(T)
    return S


def abs_lag(T):
    return np.abs(np.arange(T)[:, None] - np.arange(T)[None])


def embed(p, X, pos):
    H = p["phi"][X]
    if pos == "abs":
        H = H + sinusoid(X.shape[1], H.shape[-1]).astype(H.dtype)
    return H


def forward(p, X, *, layers, pos="fade", mask=None):
    """Логиты (B, T, q) и состояния. mask: (T, T) или (B, T, T), по умолчанию причинная."""
    B, T = X.shape
    mask = causal_mask(T) if mask is None else mask
    M, Wv = matrices(p)
    F = lag_features(T) if "pos" in p else None
    H = embed(p, X, pos)
    d = H.shape[-1]
    Hs, cache = [H], []
    for l in range(layers):
        i = l % len(M)
        S = (H @ M[i]) @ H.transpose(0, 2, 1) / np.sqrt(d)
        if F is not None:
            S = S + pos_scores(p, i, T, F).astype(S.dtype)
        S = np.where(mask, S, -np.inf)
        a = np.exp(S - S.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        v = H @ Wv[i].T
        h = a @ v
        cache.append((a, v, h))
        H = H + h
        Hs.append(H)
    return H @ p["Q"].T, dict(Hs=Hs, cache=cache, M=M, Wv=Wv, F=F)


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def backward(p, X, r, s, layers):
    """Градиенты по параметрам при dL/dлогиты = r."""
    Hs, M, Wv, F = s["Hs"], s["M"], s["Wv"], s["F"]
    d = Hs[0].shape[-1]
    c = 1 / np.sqrt(d)
    g = {"Q": np.tensordot(r, Hs[-1], ([0, 1], [0, 1]))}
    gH = r @ p["Q"]
    gM, gW = np.zeros_like(M), np.zeros_like(Wv)
    gpos, gg = np.zeros((len(M), 0 if F is None else len(F))), np.zeros((len(M), 1))
    for l in range(layers - 1, -1, -1):
        i, H = l % len(M), Hs[l]
        a, v, h = s["cache"][l]
        G = a * (gH @ v.transpose(0, 2, 1) - np.sum(gH * h, -1, keepdims=True))   # dL/dS
        gv = a.transpose(0, 2, 1) @ gH
        gW[i] += np.tensordot(gv, H, ([0, 1], [0, 1]))
        gM[i] += c * np.tensordot(H, G @ H, ([0, 1], [0, 1]))
        if F is not None:
            Gs = G.sum(0)
            gpos[i] += np.tensordot(F, Gs, ([1, 2], [0, 1]))
            if "g" in p:
                gg[i] -= 2 * p["g"][i] * np.sum(Gs * abs_lag(len(Gs)))
        gH = gH + gv @ Wv[i] + c * (G @ H @ M[i].T + G.transpose(0, 2, 1) @ H @ M[i])
    g["phi"] = np.zeros_like(p["phi"])
    np.add.at(g["phi"], X.ravel(), gH.reshape(-1, d))
    if F is not None:
        g["pos"] = gpos
    if "g" in p:
        g["g"] = gg
    if "M" in p:
        g["M"], g["Wv"] = gM, gW
    else:
        t = lambda A: A.transpose(0, 2, 1)
        g["U"] = np.sum(gM @ p["V"] @ t(p["C"]), 0, keepdims=True)
        g["V"] = np.sum(t(gM) @ p["U"] @ p["C"], 0, keepdims=True)
        g["C"] = t(p["U"]) @ gM @ p["V"]
        g["R"] = np.sum(gW @ t(p["K"] @ p["Lt"]), 0, keepdims=True)
        g["K"] = t(p["R"]) @ gW @ t(p["Lt"])
        g["Lt"] = np.sum(t(p["R"] @ p["K"]) @ gW, 0, keepdims=True)
    return g


def loss_grad(p, X, *, layers, pos="fade"):
    """Средняя -log p(x_{i+1} | x_<=i) по i = 1..T-1 и градиент."""
    z, s = forward(p, X, layers=layers, pos=pos)
    lp = log_softmax(z)
    B, T = X.shape
    bi, ti = np.arange(B)[:, None], np.arange(T - 1)[None]
    n = B * (T - 1)
    r = np.exp(lp)
    loss = -lp[bi, ti, X[:, 1:]].sum() / n
    r[bi, ti, X[:, 1:]] -= 1
    r[:, -1] = 0
    return float(loss), backward(p, X, r / n, s, layers)


# --- режим «пересчёт по префиксам»: внутри префикса без причинного ограничения -----------------

def prefix_masks(T):
    """(T, T, T): маска m-го префикса — все пары k, j <= m; строки k > m видят только себя."""
    k, j = np.arange(T)[:, None], np.arange(T)[None]
    return np.stack([((k <= m) & (j <= m)) | ((k > m) & (k == j)) for m in range(T)])


def prefix_forward(p, X, *, layers, pos="fade"):
    """Логиты (B, T, q): p_m вычисляется прогоном по префиксу x_1..x_m без причинной маски."""
    B, T = X.shape
    Xr = np.repeat(X, T, 0)
    mk = np.tile(prefix_masks(T), (B, 1, 1))
    z, s = forward(p, Xr, layers=layers, pos=pos, mask=mk)
    m = np.tile(np.arange(T), B)
    return z[np.arange(B * T), m].reshape(B, T, -1), (z, s, m)


def prefix_loss_grad(p, X, *, layers, pos="fade"):
    B, T = X.shape
    Z, (z, s, m) = prefix_forward(p, X, layers=layers, pos=pos)
    lp = log_softmax(Z)
    bi, ti = np.arange(B)[:, None], np.arange(T - 1)[None]
    n = B * (T - 1)
    loss = -lp[bi, ti, X[:, 1:]].sum() / n
    rr = np.exp(lp)
    rr[bi, ti, X[:, 1:]] -= 1
    rr[:, -1] = 0
    r = np.zeros_like(z)
    r[np.arange(B * T), m] = (rr / n).reshape(B * T, -1)
    return float(loss), backward(p, np.repeat(X, T, 0), r, s, layers)


def train(p, X, rng, *, layers, pos="fade", steps=600, batch=32, lr=2e-2, freeze=(), prefix=False):
    """Adam с косинусным шагом (как в прошлых опытах)."""
    f = prefix_loss_grad if prefix else loss_grad
    m = {a: np.zeros_like(v) for a, v in p.items()}
    s = {a: np.zeros_like(v) for a, v in p.items()}
    for t in range(1, steps + 1):
        _, g = f(p, X[rng.integers(0, len(X), batch)], layers=layers, pos=pos)
        eta = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
        for a in p:
            if a in freeze:
                continue
            m[a] = 0.9 * m[a] + 0.1 * g[a]
            s[a] = 0.99 * s[a] + 0.01 * g[a] ** 2
            p[a] = p[a] - (eta * (m[a] / (1 - 0.9**t)) / (np.sqrt(s[a] / (1 - 0.99**t)) + 1e-8)).astype(p[a].dtype)
    return p


def predict(p, X, *, layers, pos="fade", prefix=False):
    z = (prefix_forward(p, X, layers=layers, pos=pos)[0] if prefix
         else forward(p, X, layers=layers, pos=pos)[0])
    return np.exp(log_softmax(z.astype(float)))


# --- якобианы ----------------------------------------------------------------------------

def layer_jacobian(H, M, Wv, Spos=None):
    """J[i, a, j, b] = d(sum_j a_ij W x_j)_i[a] / d x_j[b] для одной последовательности H (T, d).
    Три части: перенос a_ij W, поправка через ключ, поправка через запрос (только j = i)."""
    T, d = H.shape
    c = 1 / np.sqrt(d)
    S = c * H @ M @ H.T + (0 if Spos is None else Spos)
    S = np.where(causal_mask(T), S, -np.inf)
    a = np.exp(S - S.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    v = H @ Wv.T
    h = a @ v
    dv = v[None] - h[:, None]                                  # (i, j, :) = v_j - h_i
    J = np.einsum("ij,ab->iajb", a, Wv)
    J += c * np.einsum("ij,ija,ib->iajb", a, dv, H @ M)         # ключ: rank 1 по (a, b)
    J[np.arange(T), :, np.arange(T)] += c * np.einsum("ij,ija,jb->iab", a, dv, H @ M.T)   # запрос
    return J, a


def network_jacobians(p, x, *, layers, pos="fade"):
    """Операторы A_l = I + B_l (Td x Td) вдоль траектории одной последовательности x."""
    _, s = forward({k: v.astype(float) for k, v in p.items()}, x[None], layers=layers, pos=pos)
    T, d = s["Hs"][0].shape[1:]
    out, att = [], []
    for l in range(layers):
        i = l % len(s["M"])
        Sp = pos_scores(p, i, T)
        J, a = layer_jacobian(s["Hs"][l][0], s["M"][i], s["Wv"][i], Sp)
        out.append(np.eye(T * d) + J.reshape(T * d, T * d))
        att.append(a)
    return np.array(out), np.array(att)


# --- замена координат состояния -------------------------------------------------------------------

def _orth(A):
    return np.linalg.qr(A)[0]


def _complement(A):
    Qf = np.linalg.qr(A, mode="complete")[0]
    return Qf[:, A.shape[1]:]


def transport_to_bases(p, U, V, R, Lt, rng=None, steps=400):
    """Сеть с общими базисами p переводится на заданные базисы U, V, R, Lt заменой x -> G x.
    H = G^{-T} ищется из линейных условий H span U* = span U, H span V* = span V,
    H span L* = span L, H (span R*)^perp = (span R)^perp (равносильно G span R* = span R).
    Решений много (пространство размерности (d - 2r)^2 в общем положении); берётся случайное и затем
    уменьшается log cond(H) спуском по коэффициентам (steps = 0 — оставить случайное).
    Возвращает (новые параметры, число обусловленности G). Позиционный режим abs не допускается:
    фиксированная синусоида в состоянии не переносится."""
    assert "pos" in p, "в режиме abs замена координат меняет функцию"
    rng = np.random.default_rng(0) if rng is None else rng
    d = p["phi"].shape[1]
    src_ = [p["U"][0], p["V"][0], p["Lt"][0].T]
    dst = [U, V, Lt.T]
    blocks = []
    for S, Dd in zip(src_, dst):                              # (I - P_D) H S = 0
        A = np.eye(d) - _orth(Dd) @ _orth(Dd).T
        blocks.append(np.kron(_orth(S).T, A))
    blocks.append(np.kron(_complement(_orth(p["R"][0])).T, _orth(R).T))   # R^T H R*^perp = 0
    C = np.vstack(blocks)
    _, s, Vt = np.linalg.svd(C)
    null = Vt[np.sum(s > 1e-9 * s[0]):]
    shape = lambda c: (c @ null).reshape(d, d, order="F")
    c = rng.standard_normal(len(null))
    for _ in range(steps):
        u, s, vt = np.linalg.svd(shape(c))
        gH = np.outer(u[:, 0], vt[0]) / s[0] - np.outer(u[:, -1], vt[-1]) / s[-1]
        g = null @ gH.reshape(-1, order="F")
        c = c - 0.05 * np.linalg.norm(c) * g / (np.linalg.norm(g) + 1e-300)
    H = shape(c)
    G = np.linalg.inv(H).T
    Gi = np.linalg.inv(G)
    pinv = np.linalg.pinv
    M, W = matrices(p)
    Mn, Wn = H @ M @ H.T, G @ W @ Gi
    q = {**p, "phi": p["phi"] @ G.T, "Q": p["Q"] @ Gi, "U": U[None], "V": V[None], "R": R[None], "Lt": Lt[None],
         "C": pinv(U) @ Mn @ pinv(V).T, "K": pinv(R) @ Wn @ pinv(Lt)}
    return q, float(np.linalg.cond(G))
