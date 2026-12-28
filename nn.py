"""Остаточная сеть h <- relu(A_i h + b_i), A_i = I + B_i, с ручным обратным проходом (NumPy).

Параметризации B_i:  full: B_i;  shared: U C_i V^T;  indep: P_i Q_i^T;
one: одна матрица M на все слои;  mix: M + U C_i V^T.  M полная (s=None) или P0 Q0^T ранга s.
"""
import numpy as np


def init_params(kind, n, k, r, d_in, d_out, rng, scale=0.0, s=None):
    p = {"Win": rng.standard_normal((n, d_in)) / np.sqrt(d_in), "bin": np.zeros(n),
         "Wout": rng.standard_normal((d_out, n)) / np.sqrt(n), "bout": np.zeros(d_out),
         "b": np.zeros((k, n))}
    if kind == "full":
        p["B"] = scale * rng.standard_normal((k, n, n)) / np.sqrt(n)
    if kind in ("one", "mix"):
        if s is None:
            p["M"] = np.zeros((n, n))
        else:
            p["P0"], p["Q0"] = np.zeros((n, s)), np.linalg.qr(rng.standard_normal((n, s)))[0]
    if kind in ("shared", "mix"):
        p["U"] = np.linalg.qr(rng.standard_normal((n, r)))[0]
        p["V"] = np.linalg.qr(rng.standard_normal((n, r)))[0]
        p["C"] = np.zeros((k, r, r))
    elif kind == "indep":
        p["P"] = np.zeros((k, n, r))
        p["Q"] = np.linalg.qr(rng.standard_normal((k, n, r)))[0]
    return p


def blocks(p):
    if "B" in p:
        return p["B"]
    M = p["M"] if "M" in p else p["P0"] @ p["Q0"].T if "P0" in p else None
    if "U" in p:
        S = p["U"] @ p["C"] @ p["V"].T
        return S if M is None else S + M
    if M is not None:
        return np.broadcast_to(M, (len(p["b"]), *M.shape))
    return p["P"] @ p["Q"].transpose(0, 2, 1)


def forward(p, X, B=None):
    B = blocks(p) if B is None else B
    hs = [np.maximum(X @ p["Win"].T + p["bin"], 0)]
    for Bi, bi in zip(B, p["b"]):
        hs.append(np.maximum(hs[-1] + hs[-1] @ Bi.T + bi, 0))
    return hs, hs[-1] @ p["Wout"].T + p["bout"], B


def loss_grad(p, X, y):
    hs, z, B = forward(p, X)
    m = len(X)
    q = np.exp(z - z.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    loss = -np.mean(np.log(q[np.arange(m), y] + 1e-300))
    q[np.arange(m), y] -= 1
    q /= m
    g = {"Wout": q.T @ hs[-1], "bout": q.sum(0), "b": np.zeros_like(p["b"])}
    gB = np.zeros_like(B)
    d = q @ p["Wout"]
    for i in range(len(B) - 1, -1, -1):
        d = d * (hs[i + 1] > 0)
        gB[i], g["b"][i] = d.T @ hs[i], d.sum(0)
        d = d + d @ B[i]
    d = d * (hs[0] > 0)
    g["Win"], g["bin"] = d.T @ X, d.sum(0)
    gBt = gB.transpose(0, 2, 1)
    if "M" in p:
        g["M"] = gB.sum(0)
    elif "P0" in p:
        g["P0"], g["Q0"] = gB.sum(0) @ p["Q0"], gBt.sum(0) @ p["P0"]
    if "B" in p:
        g["B"] = gB
    elif "U" in p:
        U, V, C = p["U"], p["V"], p["C"]
        g["C"] = U.T @ gB @ V
        g["U"] = np.sum(gB @ V @ C.transpose(0, 2, 1), 0)
        g["V"] = np.sum(gBt @ U @ C, 0)
    elif "P" in p:
        g["P"], g["Q"] = gB @ p["Q"], gBt @ p["P"]
    return loss, g


def accuracy(p, X, y, B=None):
    return float(np.mean(forward(p, X, B)[1].argmax(1) == y))


def train(p, X, y, rng, epochs=60, batch=64, lr=2e-3, wd=0.0, freeze=()):
    """Adam с косинусным шагом и развязанным затуханием весов блоков."""
    m = {a: np.zeros_like(v) for a, v in p.items()}
    s = {a: np.zeros_like(v) for a, v in p.items()}
    steps, t = epochs * (len(X) // batch), 0
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for j in range(len(X) // batch):
            idx = perm[j * batch:(j + 1) * batch]
            _, g = loss_grad(p, X[idx], y[idx])
            t += 1
            eta = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
            for a in p:
                if a in freeze:
                    continue
                m[a] = 0.9 * m[a] + 0.1 * g[a]
                s[a] = 0.999 * s[a] + 0.001 * g[a] ** 2
                p[a] -= eta * (m[a] / (1 - 0.9**t)) / (np.sqrt(s[a] / (1 - 0.999**t)) + 1e-8)
                if a in ("B", "C", "P", "Q"):
                    p[a] -= eta * wd * p[a]
    return p
