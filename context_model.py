"""Оператор контекстного преобразования, его производные и якобианы (NumPy).

Однослойная модель (обозначения отчёта MARKOV.md):
  z_j = phi(x_j) + psi(j),  alpha_ij = softmax_{j<=i}( z_i^T M z_j / sqrt(d) ),
  h_i = sum_j alpha_ij W_V phi(x_j),  p(.|x_1..x_i) = softmax(W h_i).
psi = 0 — исходная постановка. Позиция входит только в веса, не в значения.
Многослойная остаточная: H <- H + Attn_l(H), H^0 = phi + psi, logits = W H^L.
"""
from __future__ import annotations

import numpy as np


def sinusoid(T, d, base=100.0):
    j, k = np.arange(T)[:, None], np.arange(d // 2)[None]
    a = j / base ** (2 * k / d)
    out = np.zeros((T, d))
    out[:, 0::2], out[:, 1::2] = np.sin(a), np.cos(a)
    return out


# --- слой ---------------------------------------------------------------------------

def attn(Hs, Hv, M, Wv):
    """Hs — вектора для весов, Hv — для значений; форма (B, T, d)."""
    T, d = Hs.shape[1:]
    S = (Hs @ M) @ Hs.transpose(0, 2, 1) / np.sqrt(d)
    S = np.where(np.tri(T, dtype=bool), S, -np.inf)
    a = np.exp(S - S.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    v = Hv @ Wv.T
    return a @ v, (a, v)


def attn_backward(gh, Hs, Hv, M, Wv, cache, h):
    """По dL/dh возвращает dL/dHs, dL/dHv, dL/dM, dL/dW_V (формулы раздела 2 отчёта)."""
    a, v = cache
    c = 1 / np.sqrt(Hs.shape[-1])
    gv = a.transpose(0, 2, 1) @ gh
    dS = a * (gh @ v.transpose(0, 2, 1) - np.sum(gh * h, -1, keepdims=True)) * c
    K = dS @ Hs                                             # sum_j gamma_ij z_j
    gM = np.tensordot(Hs, K, ([0, 1], [0, 1]))
    gHs = K @ M.T + dS.transpose(0, 2, 1) @ (Hs @ M)
    return gHs, gv @ Wv, gM, np.tensordot(gv, Hv, ([0, 1], [0, 1]))


# --- модель -------------------------------------------------------------------------

def init(q, d, rng, *, rank=None, layers=0, tied=False, value_rank=None,
         shared=False, own=0, dtype=np.float32):
    """layers=0 — однослойная модель без остаточной связи, иначе остаточная из layers слоёв.
    rank — ранг M = U C V^T (None: полная M); value_rank — ранг W_V = R L^T.
    shared — слои разные, базисы общие: M_l = U C_l V^T, W_V,l = R K_l L^T (нужны оба ранга).
    own — ранг собственной добавки слоя: M_l += P_l N_l, W_V,l += A_l B_l; старт с N = B = 0."""
    k = 1 if (tied or not layers) else layers
    n = lambda *s: rng.standard_normal(s)
    p = {"phi": n(q, d), "W": n(q, d) * (0.1 / np.sqrt(d))}
    if shared:
        rv = value_rank
        p.update(U=n(1, d, rank) / np.sqrt(d), V=n(1, d, rank) / np.sqrt(d),
                 C=np.broadcast_to(np.eye(rank) * np.sqrt(d / rank), (k, rank, rank)).copy(),
                 R=n(1, d, rv) / np.sqrt(d), Lt=n(1, rv, d) / np.sqrt(d),
                 K=0.1 * n(k, rv, rv) * np.sqrt(d) / rv)
        if own:
            p.update(P=n(k, d, own) / np.sqrt(d), N=np.zeros((k, own, d)),
                     A=n(k, d, own) / np.sqrt(d), B=np.zeros((k, own, d)))
        return {a: v.astype(dtype) for a, v in p.items()}
    if rank is None:
        p["M"] = n(k, d, d) / np.sqrt(d)
    else:
        p["U"], p["V"] = n(k, d, rank) / np.sqrt(d), n(k, d, rank) / np.sqrt(d)
        p["C"] = np.broadcast_to(np.eye(rank) * np.sqrt(d / rank), (k, rank, rank)).copy()
    if value_rank is None:
        p["Wv"] = n(k, d, d) / np.sqrt(d) * (0.1 if layers else 1.0)
    else:
        p["R"], p["Lt"] = n(k, d, value_rank) / np.sqrt(d), 0.1 * n(k, value_rank, d) / np.sqrt(d)
    return {a: v.astype(dtype) for a, v in p.items()}


def matrices(p):
    M = p["M"] if "M" in p else p["U"] @ p["C"] @ p["V"].transpose(0, 2, 1)
    if "Wv" in p:
        return M, p["Wv"]
    Wv = p["R"] @ (p["K"] @ p["Lt"] if "K" in p else p["Lt"])
    return (M + p["P"] @ p["N"], Wv + p["A"] @ p["B"]) if "P" in p else (M, Wv)


def forward(p, X, psi=None, layers=0):
    """Логиты (B, T, q) и промежуточные состояния. psi: (T, d) или (B, T, d)."""
    M, Wv = matrices(p)
    E = p["phi"][X]
    H = E if psi is None else E + psi.astype(E.dtype)
    if not layers:
        h, c = attn(H, E, M[0], Wv[0])
        return h @ p["W"].T, dict(M=M, Wv=Wv, Hs=[H], E=E, hs=[h], caches=[c])
    Hs, hs, cs = [H], [], []
    for l in range(layers):
        i = l % len(M)
        h, c = attn(Hs[-1], Hs[-1], M[i], Wv[i])
        Hs.append(Hs[-1] + h)
        hs.append(h)
        cs.append(c)
    return Hs[-1] @ p["W"].T, dict(M=M, Wv=Wv, Hs=Hs, E=E, hs=hs, caches=cs)


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def loss_grad(p, X, psi=None, layers=0):
    """L = -sum_{b,i<T} log p(x_{i+1}|x_1..x_i), делённое на число слагаемых, и градиент."""
    z, s = forward(p, X, psi, layers)
    B, T = X.shape
    lp = log_softmax(z)
    y, n = X[:, 1:], B * (T - 1)
    bi, ti = np.arange(B)[:, None], np.arange(T - 1)[None]
    loss = -lp[bi, ti, y].sum() / n
    r = np.exp(lp)
    r[bi, ti, y] -= 1
    r[:, -1] = 0
    r /= n
    return float(loss), backward(p, X, r, s, layers)


def backward(p, X, r, s, layers=0):
    """Градиент по параметрам, если dL/dлогиты = r, а s — состояния из forward."""
    M, Wv = s["M"], s["Wv"]
    out = s["hs"][0] if not layers else s["Hs"][-1]
    g = {"W": np.tensordot(r, out, ([0, 1], [0, 1]))}
    gh = r @ p["W"]
    gM, gWv = np.zeros_like(M), np.zeros_like(Wv)
    if not layers:
        a, b, gM[0], gWv[0] = attn_backward(gh, s["Hs"][0], s["E"], M[0], Wv[0], s["caches"][0],
                                            s["hs"][0])
        gE = a + b
    else:
        for l in range(layers - 1, -1, -1):
            i = l % len(M)
            H = s["Hs"][l]
            a, b, m, w = attn_backward(gh, H, H, M[i], Wv[i], s["caches"][l], s["hs"][l])
            gM[i] += m
            gWv[i] += w
            gh = gh + a + b
        gE = gh
    g["phi"] = np.zeros_like(p["phi"])
    np.add.at(g["phi"], X.ravel(), gE.reshape(-1, gE.shape[-1]))
    t = lambda A: A.transpose(0, 2, 1)
    if "M" in p:
        g["M"] = gM
    else:
        fold = lambda G, a: G if len(G) == len(p[a]) else G.sum(0, keepdims=True)  # общий базис
        g["U"], g["C"] = fold(gM @ p["V"] @ t(p["C"]), "U"), t(p["U"]) @ gM @ p["V"]
        g["V"] = fold(t(gM) @ p["U"] @ p["C"], "V")
    if "Wv" in p:
        g["Wv"] = gWv
    elif "K" in p:
        g["R"] = np.sum(gWv @ t(p["K"] @ p["Lt"]), 0, keepdims=True)
        g["K"] = t(p["R"]) @ gWv @ t(p["Lt"])
        g["Lt"] = np.sum(t(p["R"] @ p["K"]) @ gWv, 0, keepdims=True)
    else:
        g["R"], g["Lt"] = gWv @ t(p["Lt"]), t(p["R"]) @ gWv
    if "P" in p:
        g["P"], g["N"] = gM @ t(p["N"]), t(p["P"]) @ gM
        g["A"], g["B"] = gWv @ t(p["B"]), t(p["A"]) @ gWv
    return g


def train(p, X, rng, *, psi=None, layers=0, steps=600, batch=32, lr=1e-2, shuffle_pos=False,
          freeze=(), decay=None, loss=None):
    """Adam с косинусным шагом. shuffle_pos — отрицательный контроль: позиции
    переставляются случайно для каждой последовательности и шага.
    decay — развязанное затухание {имя параметра: коэффициент}.
    loss — другая функция вида loss_grad (для сравнения архитектур одним оптимизатором)."""
    m = {a: np.zeros_like(v) for a, v in p.items()}
    s = {a: np.zeros_like(v) for a, v in p.items()}
    T = X.shape[1]
    for t in range(1, steps + 1):
        xb = X[rng.integers(0, len(X), batch)]
        ps = psi
        if shuffle_pos:
            ps = psi[np.argsort(rng.random((batch, T)), 1)]
        _, g = (loss or loss_grad)(p, xb, ps, layers)
        eta = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
        for a in p:
            if a in freeze:
                continue
            if decay and a in decay:
                p[a] = p[a] * (1 - eta * decay[a])
            m[a] = 0.9 * m[a] + 0.1 * g[a]
            s[a] = 0.99 * s[a] + 0.01 * g[a] ** 2
            p[a] = p[a] - (eta * (m[a] / (1 - 0.9**t)) /
                           (np.sqrt(s[a] / (1 - 0.99**t)) + 1e-8)).astype(p[a].dtype)
    return p


def n_params(p):
    return int(sum(v.size for v in p.values()))


# --- якобианы -----------------------------------------------------------------------

def layer_jacobian(H, M, Wv):
    """d(H + Attn(H))/dH для одной последовательности H (T, d) без остаточной единицы:
    блоки J[i, a, j, b] = d h_i[a] / d H_j[b]."""
    T, d = H.shape
    h, (a, v) = attn(H[None], H[None], M, Wv)
    a, v, h, c = a[0], v[0], h[0], 1 / np.sqrt(d)
    dv = v[None] - h[:, None]                               # (i, j, a): v_j - h_i
    J = np.einsum("ij,ab->iajb", a, Wv)
    J += c * np.einsum("ij,ija,ib->iajb", a, dv, H @ M)     # через ключ z_j
    Q = c * np.einsum("ij,ija,jb->iab", a, dv, H @ M.T)     # через запрос z_i
    J[np.arange(T), :, np.arange(T)] += Q
    return J


def network_jacobians(p, x, psi, layers):
    """Операторы A_l = I + B_l размера Td x Td вдоль траектории последовательности x."""
    _, s = forward(p, x[None], psi, layers)
    T, d = s["Hs"][0].shape[1:]
    out = []
    for l in range(layers):
        i = l % len(s["M"])
        J = layer_jacobian(s["Hs"][l][0].astype(float), s["M"][i].astype(float),
                           s["Wv"][i].astype(float))
        out.append(np.eye(T * d) + J.reshape(T * d, T * d))
    return np.array(out)
