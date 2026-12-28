"""Контроль «все слои — одна матрица» и разложение B_i = M + U C_i V^T. Протокол: PROTOCOL_MEAN.md.
Запуск: OPENBLAS_NUM_THREADS=1 python mean_experiments.py [compress scratch verdict]"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import nn
from experiments import AQUA, BLUE, INK, MUTED, ORANGE, digits, orth, plt, save
from shared_subspace import fit_mean_shared, fit_shared_subspace, independent_svd, truncate

VIOLET = "#6b4ce0"
N, K, SEEDS = 64, 8, 8
BUDGETS = (1536, 4096, 8192)
TASKS = ("clusters", "digits")
TITLE = {"clusters": "400 кластеров", "digits": "цифры 8×8"}
STYLE = {"one": (ORANGE, "s", "одна матрица на все слои"), "shared": (BLUE, "o", "общие U, V"),
         "mix": (VIOLET, "D", "среднее + общие U, V"), "indep": (AQUA, "^", "свой ранг в каждом слое")}


def clusters(seed, m=400, d=10, sd=0.3, n=12000, nv=5000):
    """m гауссовых кластеров в R^d с произвольно назначенными 10 метками."""
    q = np.random.default_rng(700 + seed)
    C, i = q.standard_normal((m, d)), q.integers(0, m, n + nv)
    X, y = C[i] + sd * q.standard_normal((n + nv, d)), np.arange(m)[i] % 10
    return X[:n], y[:n], X[n:], y[n:]


def load(task, s):
    return (digits(s), 60) if task == "digits" else (clusters(s), 20)


def cost(r, s):
    """Параметры M + U C_i V^T; s=None — полная M."""
    return (N * N if s is None else 2 * N * s) + 2 * N * r + K * r * r


def splits(budget):
    """Все смеси с r, s >= 1: при каждом r — наибольший s в пределах бюджета."""
    out = []
    for r in range(1, 26):
        left = budget - cost(r, 0)
        if left >= 2 * N:
            out.append((r, None if left >= N * N else left // (2 * N)))
    return out


def ranks(budget):
    one = None if budget >= N * N else budget // (2 * N)
    shared = max(r for r in range(1, N) if cost(r, 0) <= budget)
    return one, shared, budget // (2 * N * K)


def rotate(q, B):
    return np.stack([orth(q, N, N) @ b @ orth(q, N, N) for b in B])


def similarity(B):
    n = np.linalg.norm(B, axis=(1, 2))
    cos = [np.sum(B[i] * B[i + 1]) / (n[i] * n[i + 1]) for i in range(len(B) - 1)]
    return dict(cos=float(np.mean(cos)), share=float(len(B) * np.sum(B.mean(0)**2) / np.sum(B**2)))


def compress_task(a):
    task, scale, seed = a
    (Xt, yt, Xv, yv), ep = load(task, seed)
    q = np.random.default_rng(100 + seed)
    p = nn.init_params("full", N, K, 0, Xt.shape[1], 10, q, scale)
    B0 = p["B"].copy()
    p = nn.train(p, Xt, yt, q, epochs=ep)
    B = p["B"]
    D, tot = B - B.mean(0), np.sum(B**2)
    acc = lambda X: 100 * nn.accuracy(p, Xv, yv, X)
    fit = lambda X, r: fit_shared_subspace(X, r, subtract_identity=False)
    rel = lambda X: float(np.sqrt(np.sum((B - X)**2) / tot))
    Z, ZD = rotate(q, B), rotate(q, D)
    ZD = ZD - ZD.mean(0)                                     # остаток тоже имеет нулевую сумму
    o = dict(task=task, scale=scale, seed=seed, full=acc(B), sim=similarity(B),
             sim_learned=similarity(B - B0), mean_full=acc(np.broadcast_to(B.mean(0), B.shape)),
             err={n: [fit(X, r).rel_error for r in (4, 8, 16)]
                  for n, X in (("B", B), ("B_null", Z), ("resid", D), ("resid_null", ZD))}, fits={})
    for b in BUDGETS:
        s1, r, ri = ranks(b)
        f = fit(B, r)
        c = {"one": np.broadcast_to(truncate(B.mean(0), s1), B.shape), "shared": f.U @ f.C @ f.V.T}
        if ri:
            c["indep"] = independent_svd(B, ri)
        mix = lambda sp, it: fit_mean_shared(B, *sp, max_iter=it, tol=1e-6)[1]
        top = sorted(splits(b), key=lambda sp: rel(mix(sp, 2)))[:3]     # грубый отбор
        cand = {sp: mix(sp, 50) for sp in top}
        best = min(cand, key=lambda k: rel(cand[k]))         # выбор по норме, а не по точности
        c["mix"] = cand[best]
        o["fits"][b] = {k: [rel(X), acc(X)] for k, X in c.items()} | {"split": best}
    return o


SCRATCH = [("none", 0, 0), ("full", 0, 0),
           ("one", 0, 12), ("shared", 8, 0), ("mix", 4, 7),
           ("one", 0, None), ("shared", 16, 0), ("mix", 8, 20), ("indep", 4, 0),
           ("shared", 25, 0), ("mix", 16, None), ("indep", 8, 0)]


def scratch_task(a):
    (kind, r, s), seed = a
    (Xt, yt, Xv, yv), ep = load("clusters", seed)
    q = np.random.default_rng(200 + seed)
    k = 0 if kind == "none" else K
    p = nn.init_params("full" if kind == "none" else kind, N, k, r, Xt.shape[1], 10, q, s=s)
    n = sum(p[x].size for x in p if x not in ("Win", "bin", "Wout", "bout", "b"))
    p = nn.train(p, Xt, yt, q, epochs=ep)
    return dict(kind=kind, r=r, s=s, seed=seed, params=int(n), acc=100 * nn.accuracy(p, Xv, yv),
                train=100 * nn.accuracy(p, Xt, yt))


def dump(name, rows):
    with open(f"results/{name}.json", "w") as fh:
        json.dump(rows, fh, indent=1)


def read(name):
    with open(f"results/{name}.json") as fh:
        return json.load(fh)


def compress():
    todo = [(t, z, s) for t in TASKS for z in (0.0, 0.5) for s in range(SEEDS)]
    with Pool(4) as p:
        dump("m1_compress", p.map(compress_task, todo, chunksize=1))


def scratch():
    with Pool(4) as p:
        dump("m2_scratch", p.map(scratch_task, [(c, s) for c in SCRATCH[::-1] for s in range(SEEDS)], chunksize=1))


def pair(a, b):
    d = np.array(a) - np.array(b)
    return dict(diff=float(np.median(d)), range=[float(d.min()), float(d.max())], wins=int(np.sum(d > 0)))


def verdict():
    C, S = read("m1_compress"), read("m2_scratch")
    ms = lambda v: [float(np.mean(v)), float(np.std(v, ddof=1))]
    out = {}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
    for j, t in enumerate(TASKS):
        for z in (0.0, 0.5):
            R = [x for x in C if x["task"] == t and x["scale"] == z]
            e = {n: ms([x["err"][n][1] for x in R]) for n in R[0]["err"]}
            o = dict(full=ms([x["full"] for x in R]), mean_full=ms([x["mean_full"] for x in R]),
                     **{f"{w}_{m}": ms([x[w][m] for x in R]) for w in ("sim", "sim_learned") for m in ("cos", "share")},
                     err_r8=e, gap_resid_r8=pair([x["err"]["resid_null"][1] for x in R], [x["err"]["resid"][1] for x in R]))
            for b in map(str, BUDGETS):
                g = lambda k: [x["fits"][b][k][1] for x in R]
                ks = [k for k in STYLE if k in R[0]["fits"][b]]
                o[b] = {k: ms(g(k)) + ms([x["fits"][b][k][0] for x in R]) for k in ks}
                o[b]["split"] = [x["fits"][b]["split"] for x in R]
                o[b]["one-shared"] = pair(g("one"), g("shared"))
                o[b]["mix-best"] = pair(g("mix"), np.maximum(g("one"), g("shared")))
            out[f"{t}/{z}"] = o
            if z == 0:
                for k, (c, mk, lab) in STYLE.items():
                    bs = [b for b in BUDGETS if k in o[str(b)]]
                    v = np.array([o[str(b)][k][:2] for b in bs])
                    ax[j].errorbar(bs, v[:, 0], v[:, 1], fmt="-" + mk, ms=6, color=c, elinewidth=1, label=lab)
                ax[j].axhline(o["full"][0], color=MUTED, lw=1, label="без сжатия")
                ax[j].set_title(f"Сжатие готовой сети: {TITLE[t]}")
    G = lambda k, r, s: [x["acc"] for x in sorted(S, key=lambda x: x["seed"]) if (x["kind"], x["r"], x["s"]) == (k, r, s)]
    o = {f"{k} r={r} s={s}": ms(G(k, r, s)) + [next(x["params"] for x in S if (x["kind"], x["r"], x["s"]) == (k, r, s))]
         for k, r, s in SCRATCH}
    trio = {1536: (("one", 0, 12), ("shared", 8, 0), ("mix", 4, 7)),
            4096: (("one", 0, None), ("shared", 16, 0), ("mix", 8, 20)),
            8192: (("one", 0, None), ("shared", 25, 0), ("mix", 16, None))}
    for b, (a1, a2, a3) in trio.items():
        o[f"{b} one-shared"] = pair(G(*a1), G(*a2))
        o[f"{b} mix-best"] = pair(G(*a3), np.maximum(G(*a1), G(*a2)))
    out["scratch"] = o
    for k, (c, mk, lab) in STYLE.items():
        v = np.array([[x[2], x[0], x[1]] for n, x in o.items() if n.startswith(k + " ")])
        ax[2].errorbar(v[:, 0], v[:, 1], v[:, 2], fmt="-" + mk, ms=6, color=c, elinewidth=1, label=lab)
    ax[2].axhline(o["full r=0 s=0"][0], color=MUTED, lw=1, label="полные Bᵢ")
    ax[2].axhline(o["none r=0 s=0"][0], color=INK, lw=1, ls=":", label="без блоков")
    ax[2].set_title(f"Обучение с нуля: {TITLE['clusters']}")
    for a in ax:
        a.set(xscale="log", xlabel=f"параметров блоков (полных: {K * N * N})")
        a.set_xticks(BUDGETS, BUDGETS)
        a.minorticks_off()
    ax[1].legend(fontsize=8.5, loc="lower right")
    ref = [(h, l) for h, l in zip(*ax[2].get_legend_handles_labels()) if l in ("полные Bᵢ", "без блоков")]
    ax[2].legend(*zip(*ref), fontsize=8.5, loc="center right")
    ax[0].set_ylabel("точность на тесте, %")
    save("m3_verdict", fig, out)


if __name__ == "__main__":
    for key in sys.argv[1:] or ("compress", "scratch", "verdict"):
        t0 = time.time()
        globals()[key]()
        print(f"[{key}] {time.time() - t0:.0f} с", flush=True)
