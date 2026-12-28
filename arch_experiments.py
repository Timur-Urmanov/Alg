"""Архитектура или задача: одна матрица против общих базисов на одних и тех же данных.
Протокол: PROTOCOL_ARCH.md, отчёт: ARCHITECTURE.md.
Запуск: OPENBLAS_NUM_THREADS=1 python arch_experiments.py [relu pair seq verdict]"""
import json
import sys
import time

import numpy as np

import context_model as cm
import nn
import sources as src
from comp_experiments import pmap
from experiments import BLUE, INK, MUTED, ORANGE, plt, save
from markov_experiments import SPLIT, score, unigram

D, L, T, STEPS, SEEDS = 32, 4, 16, 600, 8
LRS = (5e-3, 2e-2)
CODE = 2                                  # чисел на символ в коде пары
ARCHS = ("seq", "pair", "relu")
TASKS = (("sum2", 8), ("gen2", 8))
# бюджет -> (ранг общих базисов, ранг одной матрицы для внимания, для relu); None — полная
LEVELS = {"малый": (4, 5, 5), "средний": (8, 11, 12), "большой": (10, None, None)}


def sample(kind, q, seed):
    rng = np.random.default_rng([82, (src.KINDS + src.EXTRA).index(kind), q, seed])
    s = src.Source(kind, q, rng)
    return rng, [s.sample(N, T, rng) for N in SPLIT]


# --- вход «пара подана»: фиксированный код (g(x_i), g'(x_{i-1})) и обучаемая проекция ---------
# Код малой размерности, иначе relu-сеть решает задачи и без блоков.

def pair_index(X, q):
    """x_{i-1} * q + x_i; на первой позиции предыдущий символ считается нулевым."""
    return np.pad(X[:, :-1], ((0, 0), (1, 0))) * q + X


def make_code(q, rng, e=None):
    """(q*q, 2e): равноотстоящие значения в случайном порядке, своём у каждой координаты."""
    e = e or CODE
    g = [np.stack([rng.permutation(q) for _ in range(e)], 1) for _ in range(2)]
    g = [(x - (q - 1) / 2) / np.sqrt((q * q - 1) / 12) for x in g]
    i = np.arange(q * q)
    return np.concatenate([g[0][i % q], g[1][i // q]], 1).astype(np.float32)


def pair_params(p):
    """Векторы токенов phi = код @ F + f0 для всех q*q пар."""
    return {**{k: v for k, v in p.items() if k not in ("F", "f0", "code")},
            "phi": p["code"] @ p["F"] + p["f0"]}


def pair_loss(p, X, psi, layers):
    P, I = pair_params(p), pair_index(X, p["W"].shape[0])
    z, s = cm.forward(P, I, psi, layers)
    loss, r = residual(z, X)
    g = cm.backward(P, I, r, s, layers)
    G = g.pop("phi")
    return loss, {**g, "F": p["code"].T @ G, "f0": G.sum(0), "code": np.zeros_like(p["code"])}


def residual(z, X):
    """Потеря и dL/dz по позициям 1..T-2: первая исключена, там пара не определена."""
    lp = cm.log_softmax(z)
    B, n = len(X), len(X) * (X.shape[1] - 2)
    bi, ti = np.arange(B)[:, None], np.arange(1, X.shape[1] - 1)[None]
    r = np.exp(lp)
    loss = -lp[bi, ti, X[:, 2:]].sum() / n
    r[bi, ti, X[:, 2:]] -= 1
    r[:, [0, -1]] = 0
    return float(loss), r / n


def seq_loss(p, X, psi, layers):
    z, s = cm.forward(p, X, psi, layers)
    loss, r = residual(z, X)
    return loss, cm.backward(p, X, r, s, layers)


def relu_loss(p, X, psi, layers):
    code, q = p["code"], p["Wout"].shape[0]
    net = {k: v for k, v in p.items() if k != "code"}
    loss, g = nn.loss_grad(net, code[pair_index(X, q)[:, 1:-1].ravel()], X[:, 2:].ravel())
    return loss, {**g, "code": np.zeros_like(code)}


LOSS = {"seq": seq_loss, "pair": pair_loss, "relu": relu_loss}


def build(arch, form, r, q, rng):
    """form: none | full | one | shared; r — ранг, None — полная матрица."""
    code = None if arch == "seq" else make_code(q, rng)
    if arch == "relu":
        k = 0 if form == "none" else L
        p = nn.init_params("full" if form == "none" else form, D, k, r or 0, code.shape[1], q, rng,
                           s=r if form == "one" else None)
        return {**{a: v.astype(np.float32) for a, v in p.items()}, "code": code}
    kw = {"none": dict(tied=True), "full": {}, "one": dict(tied=True, rank=r, value_rank=r),
          "shared": dict(shared=True, rank=r, value_rank=r)}[form]
    p = cm.init(q, D, rng, layers=L, **kw)
    if arch == "pair":
        del p["phi"]
        p["F"] = (rng.standard_normal((code.shape[1], D)) / np.sqrt(code.shape[1])).astype(np.float32)
        p["f0"], p["code"] = rng.standard_normal(D).astype(np.float32), code
    if form == "none":
        p["Wv"][:] = 0                                       # слои тождественны и заморожены
    return p


def block_params(p):
    skip = ("phi", "W", "F", "f0", "code", "Win", "bin", "Wout", "bout", "b")
    return int(sum(v.size for a, v in p.items() if a not in skip))


def predictor(arch, p, q, psi):
    def f(X):
        if arch == "relu":
            net = {k: v for k, v in p.items() if k != "code"}
            z = nn.forward(net, p["code"][pair_index(X, q).ravel()])[1].reshape(*X.shape, q)
        elif arch == "pair":
            z = cm.forward(pair_params(p), pair_index(X, q), psi, L)[0]
        else:
            z = cm.forward(p, X, psi, L)[0]
        return np.exp(cm.log_softmax(z.astype(float)))
    return f


def val_nll(f, X):
    F = f(X)
    return float(-np.log(np.take_along_axis(F[:, 1:-1], X[:, 2:, None], 2)).mean())


def forms(arch):
    out = [("none", None), ("full", None)]
    for rs, ra, rr in LEVELS.values():
        out += [("one", rr if arch == "relu" else ra), ("shared", rs)]
    return out


def task(a):
    arch, kind, q, form, r, seed = a
    _, ((X, _), (Xv, _), (Xt, Ft)) = sample(kind, q, seed)
    psi, base = cm.sinusoid(T, D), score(unigram(X, q), Xt, Ft)
    fr = ("code",) + (("M", "Wv") if form == "none" else ())
    best = None
    for lr in LRS:                                           # шаг — по проверочной выборке
        rng = np.random.default_rng([83, seed])
        p = build(arch, form, r, q, rng)
        n = 0 if form == "none" else block_params(p)
        p = cm.train(p, X, rng, psi=psi, layers=L, steps=STEPS, lr=lr, freeze=fr, loss=LOSS[arch])
        f = predictor(arch, p, q, psi)
        v = val_nll(f, Xv)
        if best is None or v < best["val"]:
            best = dict(arch=arch, kind=kind, q=q, form=form, r=r, seed=seed, params=n, lr=lr, val=v,
                        R=score(f, Xt, Ft) / base)
    return best


def run(arch):
    rows = pmap(task, [(arch, k, q, f, r, s) for f, r in forms(arch) for k, q in TASKS for s in range(SEEDS)])
    with open(f"results/a1_{arch}.json", "w") as fh:
        json.dump(rows, fh, indent=1)


def seq():
    run("seq")


def pair():
    run("pair")


def relu():
    run("relu")


TITLE = {"seq": "внимание, последовательность", "pair": "внимание, пара подана", "relu": "relu-сеть, пара подана"}


def verdict():
    rows = [x for a in ARCHS for x in json.load(open(f"results/a1_{a}.json"))]

    def R(arch, kind, form, r):
        return np.array([x["R"] for x in sorted(rows, key=lambda x: x["seed"])
                         if (x["arch"], x["kind"], x["form"], x["r"]) == (arch, kind, form, r)])

    def stat(v):
        return dict(median=float(np.median(v)), range=[float(v.min()), float(v.max())])
    out, rho = {}, {}
    for a in ARCHS:
        for k, _ in TASKS:
            o = {"none": stat(R(a, k, "none", None)), "full": stat(R(a, k, "full", None))}
            o["headroom"] = float(np.median(R(a, k, "none", None) / R(a, k, "full", None)))
            for lev, (rs, ra, rr) in LEVELS.items():
                r1 = rr if a == "relu" else ra
                one, sh = R(a, k, "one", r1), R(a, k, "shared", rs)
                q = rho[a, k, lev] = one / sh
                o[lev] = dict(one=stat(one), shared=stat(sh), rho=stat(q), one_wins=int(np.sum(q < 1)),
                              params=[next(x["params"] for x in rows if (x["arch"], x["form"], x["r"]) == (a, f, r))
                                      for f, r in (("one", r1), ("shared", rs))])
            out[f"{a}/{k}"] = o
    for k, _ in TASKS:
        out[f"A2/{k}"] = {lev: stat(rho["pair", k, lev] / rho["seq", k, lev]) for lev in LEVELS}
        out[f"A3/{k}"] = {lev: stat(rho["relu", k, lev] / rho["pair", k, lev]) for lev in LEVELS}
    out["lr"] = {a: {str(lr): sum(x["lr"] == lr for x in rows if x["arch"] == a) for lr in LRS} for a in ARCHS}

    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4), width_ratios=(1, 1, 1, 1.15))
    for i, a in enumerate(ARCHS):
        for j, (k, _) in enumerate(TASKS):
            o = out[f"{a}/{k}"]
            for f, c, lab in (("one", ORANGE, "одна матрица"), ("shared", BLUE, "общие базисы")):
                x = [o[v]["params"][f == "shared"] for v in LEVELS]
                y = np.array([[o[v][f]["median"], *o[v][f]["range"]] for v in LEVELS])
                ax[i].errorbar(x, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt=("-o", "--s")[j], color=c,
                               ms=5, elinewidth=1, label=f"{lab}, {k}")
        ax[i].set(yscale="log", xlabel="параметров блоков", title=TITLE[a])
    ax[0].set_ylabel("R (медиана и размах, 8 зёрен)")
    ax[0].legend(fontsize=8)
    for i, a in enumerate(ARCHS):
        for j, (k, _) in enumerate(TASKS):
            y, x0 = rho[a, k, "средний"], i + (j - 0.5) * 0.36
            ax[3].plot([x0] * len(y), y, "os"[j], ms=5, color=INK, alpha=0.45, mew=0)
            ax[3].plot([x0 - 0.13, x0 + 0.13], [np.median(y)] * 2, color=INK, lw=2.5)
            ax[3].annotate(k, (x0, y.max()), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=MUTED)
    ax[3].axhline(1, color=MUTED, lw=1)
    ax[3].set_xticks(range(3), [TITLE[a].replace(", ", ",\n") for a in ARCHS], fontsize=8.5)
    ax[3].grid(axis="x", visible=False)
    ax[3].set(yscale="log", title="Одна матрица / общие базисы (R)")
    for a, tk in zip(ax, ((0.2, 0.3, 0.5, 0.7), (0.3, 0.4, 0.5, 0.7), (0.03, 0.05, 0.07, 0.1), (0.7, 1, 1.5, 2, 2.5))):
        a.set_yticks(tk, tk)
        a.minorticks_off()
    save("a2_verdict", fig, out)


if __name__ == "__main__":
    for key in sys.argv[1:] or ("relu", "pair", "seq", "verdict"):
        t0 = time.time()
        globals()[key]()
        print(f"[{key}] {time.time() - t0:.0f} с", flush=True)
