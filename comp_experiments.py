"""Эксперименты к COMPOSITION.md по протоколу PROTOCOL.md.

export OPENBLAS_NUM_THREADS=1; python comp_experiments.py growth stability controls adaptive
python comp_experiments.py timing     # отдельно, без параллельной нагрузки
python comp_experiments.py grid       # самый долгий, 4 процесса
python comp_experiments.py verdict    # сводка по критериям протокола
"""
import itertools
import json
import os
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from composition import (LowRank, adaptive_product, bases, circ, circ_inv, cond_matrix, family,
                         lift, orth, predicted_rms, reduce_product, reduced_norm, spec_norm,
                         spectrum, window_bound)
from experiments import AQUA, BLUE, INK, MUTED, ORANGE, RAMP, plt, save
from shared_subspace import fit_shared_subspace

NS, RS, MS, EPS = (64, 128, 256, 512), (4, 8, 16, 32), (10, 100, 1000), (0.0, 1e-6, 1e-4, 1e-2)
SEEDS = {64: 5, 128: 3, 256: 2, 512: 1}
KINDS = {"комм., норм.": (True, True), "некомм., норм.": (False, True),
         "комм., ненорм.": (True, False), "некомм., ненорм.": (False, False)}
KCOL = dict(zip(KINDS, (BLUE, AQUA, ORANGE, "#6a4ce2")))
WORKERS = min(4, os.cpu_count() or 1)


def pmap(f, tasks):
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(f, tasks))


# --- G1: сетка точности ---------------------------------------------------------------

def grid_task(a):
    n, r, seed = a
    rng = np.random.default_rng([11, n, r, seed])
    fams = {k: family(rng, n, r, max(MS), *v) for k, v in KINDS.items()}
    I, rows = np.eye(n), []
    P = {(k, e): I.copy() for k in KINDS for e in EPS}
    Pf = {k: I.copy() for k in KINDS}                      # структурный метод S, eps = 0
    red = {(k, e): np.zeros((r, r)) for k in KINDS for e in EPS}   # R: C_i из проекции
    refs = {}
    for k, (U, V, Cs, G) in fams.items():
        Gl = V.astype(np.longdouble).T @ U.astype(np.longdouble)
        refs[k] = reduce_product(Cs.astype(np.longdouble), Gl, MS)
    with np.errstate(all="ignore"):
        for i in range(max(MS)):
            N = rng.standard_normal((n, n)) / (2 * np.sqrt(n))
            for k, (U, V, Cs, G) in fams.items():
                C, UNV = Cs[i], U.T @ N @ V
                M = I + (U @ C) @ V.T
                for e in EPS:
                    P[k, e] = (M + e * N if e else M) @ P[k, e]
                    red[k, e] = circ(C + e * UNV, red[k, e], G)
                Pf[k] = Pf[k] + U @ (C @ (V.T @ Pf[k]))
            if i + 1 not in MS:
                continue
            m = i + 1
            for k, (U, V, Cs, G) in fams.items():
                Q = lift(U, refs[k][m].astype(float), V)
                nq = spec_norm(Q)
                for e in EPS:
                    T = Q if e == 0 else P[k, e]
                    nt = spec_norm(T)
                    row = dict(n=n, r=r, seed=seed, kind=k, m=m, eps=e, norm=nt,
                               trivial=spec_norm(T - I) / nt)
                    if e == 0:
                        dD = (red[k, e] - refs[k][m]).astype(float)
                        row.update(err_F=spec_norm(P[k, e] - Q) / nt,
                                   err_S=spec_norm(Pf[k] - Q) / nt, err_R=spec_norm(dD) / nt)
                    else:
                        X = P[k, e] - Q
                        row.update(err_R=spec_norm(T - lift(U, red[k, e], V)) / nt,
                                   err_oracle=spec_norm(X) / nt)
                        sc = np.max(np.abs(X))
                        row["fro"] = float(sc * np.linalg.norm(X / sc))
                        row["fro_pred"] = predicted_rms(Cs[:m], G, n, e / (2 * np.sqrt(n)))
                        row["normQ"] = nq
                    rows.append({a: float(b) if isinstance(b, np.floating) else b
                                 for a, b in row.items()})
    return rows


def grid():
    tasks = [(n, r, s) for n in NS[::-1] for r in RS for s in range(SEEDS[n])]
    rows = [x for t in pmap(grid_task, tasks) for x in t]
    with open("results/c1_grid.json", "w") as fh:
        json.dump(rows, fh)
    plot_grid()


def med(rows, key, **sel):
    v = [x[key] for x in rows if all(x[a] == b for a, b in sel.items())]
    return np.median(v), np.min(v), np.max(v)


def plot_grid():
    rows = json.load(open("results/c1_grid.json"))
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9), sharey=True)
    for a, k in zip(ax, KINDS):
        for meth, c, lab in (("err_F", ORANGE, "F: плотный"), ("err_S", AQUA, "S: структурный"),
                             ("err_R", BLUE, "R: редуцированный")):
            y = np.array([med(rows, meth, kind=k, m=m, eps=0.0) for m in MS])
            a.loglog(MS, y[:, 0], "-o", ms=5, color=c, label=lab)
            a.fill_between(MS, y[:, 1], y[:, 2], color=c, alpha=0.13, lw=0)
        a.set(title=k, xlabel="длина m")
    ax[0].set_ylabel("относительная ошибка, ε = 0")
    ax[0].legend(fontsize=8.5)
    save("c1_roundoff", fig, {"note": "сводка по c1_grid.json: медиана и размах"})
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9), sharey=True)
    for a, k in zip(ax, KINDS):
        for e, c in zip(EPS[1:], RAMP):
            y = np.array([med(rows, "err_R", kind=k, m=m, eps=e) for m in MS])
            a.loglog(MS, y[:, 0], "-o", ms=5, color=c, label=f"ε = {e:g}")
            a.fill_between(MS, y[:, 1], y[:, 2], color=c, alpha=0.15, lw=0)
        t = [med(rows, "trivial", kind=k, m=m, eps=1e-2)[0] for m in MS]
        a.loglog(MS, t, color=MUTED, lw=1, label="приближение P ≈ I")
        a.set(title=k, xlabel="длина m")
    ax[0].set_ylabel("относительная ошибка R")
    ax[0].legend(fontsize=8.5)
    save("c1_noise", fig, {"note": "сводка по c1_grid.json: медиана и размах"})


# --- G2: время и память ---------------------------------------------------------------

def measure(f, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    tracemalloc.start()
    f()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return float(np.median(ts)), peak


def timing():
    rng, out = np.random.default_rng(0), []
    for n in NS:
        As = [np.eye(n) + 0.01 * rng.standard_normal((n, n)) / np.sqrt(n) for _ in range(8)]

        def dense(m):
            P = np.eye(n)
            for i in range(m):
                P = As[i % 8] @ P
            return P
        F = {m: measure(lambda: dense(m), 1 if m == 1000 else 3) for m in
             (MS if n <= 128 else MS[:2])}
        if n > 128:
            F[1000] = (F[100][0] * 10, F[100][1])     # шаги одинаковы; см. линейность при n<=128
        for r in RS:
            U, V, Cs, G = family(rng, n, r, 1000, False, False)
            x0 = rng.standard_normal(n)

            def struct(m):
                P = np.eye(n)
                for i in range(m):
                    P = P + U @ (Cs[i] @ (V.T @ P))
                return P

            def proj(m):
                D = np.zeros((r, r))
                for i in range(m):
                    C = U.T @ (As[i % 8] @ V) - G.T
                    D = circ(C, D, G)
                return D

            def vec_struct(m):
                x = x0
                for i in range(m):
                    x = x + U @ (Cs[i] @ (V.T @ x))
                return x

            def vec_red(m):
                z = V.T @ x0
                w = np.zeros(r)
                for i in range(m):
                    y = Cs[i] @ z
                    w = w + y
                    z = z + G @ y
                return x0 + U @ w
            for m in MS:
                q = min(m, 100)
                row = dict(n=n, r=r, m=m, F=F[m][0], F_mem=F[m][1])
                for name, f, mm in (("S", struct, q), ("Rproj", proj, q), ("vecS", vec_struct, m),
                                    ("vecR", vec_red, m),
                                    ("R", lambda k: reduce_product(Cs[:k], G), m),
                                    ("R_lift", lambda k: lift(U, reduce_product(Cs[:k], G), V), m)):
                    t, mem = measure(lambda: f(mm))
                    row[name], row[name + "_mem"] = t * m / mm, mem
                # входные данные: плотные A_i или факторы
                row["input_dense"], row["input_fact"] = 8 * m * n * n, 8 * (2 * n * r + m * r * r)
                out.append(row)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ser = (("F", ORANGE, "F: плотный"), ("S", AQUA, "S: структурный"),
           ("Rproj", "#f2a600", "R + проекция Aᵢ"), ("R", BLUE, "R: готовые Cᵢ"))
    for key, c, lab in ser:
        ax[0].loglog(NS, [x[key] for x in out if x["r"] == 8 and x["m"] == 1000], "-o", ms=5,
                     color=c, label=lab)
    ax[0].set(xlabel="n (r = 8)", ylabel="секунды", title="Матрица P целиком, m = 1000")
    ax[0].legend(fontsize=8.5)
    for r, c in zip(RS, RAMP):
        ax[1].loglog(NS, [min(x["F"], x["S"]) / x["R"] for x in out
                          if x["r"] == r and x["m"] == 1000], "-o", ms=5, color=c, label=f"r = {r}")
        ax[2].loglog(NS, [x["vecS"] / x["vecR"] for x in out if x["r"] == r and x["m"] == 1000],
                     "-o", ms=5, color=c, label=f"r = {r}")
    for a, t in ((ax[1], "R против лучшего из F и S"), (ax[2], "Действие на один вектор")):
        a.axhline(1, color=MUTED, lw=1)
        a.set(xlabel="n", ylabel="ускорение, раз", title=t)
        a.legend(fontsize=8.5)
    for a in ax:
        a.set_xticks(NS, NS)
        a.minorticks_off()
    ax[2].set_yticks([1, 2, 3, 5], [1, 2, 3, 5])
    save("c2_timing", fig, out)


# --- G3: режимы роста ошибки ----------------------------------------------------------

def growth_task(a):
    kind, seed = a
    n, r, m, eps = 64, 4, 3000, 1e-3
    rng = np.random.default_rng([31, seed])
    U, _ = bases(rng, n, r)
    unit = lambda X: X / np.linalg.norm(X, 2)
    N0 = unit(rng.standard_normal((n, n)))
    F0, H0 = unit(rng.standard_normal((r, r))), unit(rng.standard_normal((r, n)))
    w = np.linalg.qr(np.hstack([U, rng.standard_normal((n, 1))]))[0][:, -1:]
    ck = sorted({int(x) for x in np.geomspace(1, m, 40)})
    X, Q, xs = np.zeros((n, n)), np.eye(n), []
    for i in range(1, m + 1):
        S = (lambda O: (O * rng.uniform(0.7, 0.95, r)) @ O.T)(orth(rng, r, r))
        M = np.eye(n) + U @ (S - np.eye(r)) @ U.T
        E = {"inside": lambda: U @ F0 @ U.T, "range": lambda: U @ H0,
             "indep": lambda: unit(rng.standard_normal((n, n))), "frozen": lambda: N0,
             "adversarial": lambda: w @ w.T, "summable": lambda: N0 / i**2}[kind]() * eps
        X = (M + E) @ X + E @ Q
        Q = M @ Q
        if i in ck:
            xs.append(spec_norm(X))
    return kind, seed, ck, xs


def growth():
    names = {"adversarial": ("наихудшая вне span U", "#6a4ce2"), "frozen": ("постоянная гауссова", ORANGE),
             "indep": ("независимые гауссовы", BLUE), "range": ("образ в span U", AQUA),
             "summable": ("ε/j², суммируемая", "#f2a600"), "inside": ("внутри модели", "#ee7fac")}
    res = pmap(growth_task, itertools.product(names, range(3)))
    ck, eps = np.array(res[0][2]), 1e-3
    out = {"m": ck.tolist(), "eps": eps, "curves": {}, "slopes": {}, "bound_violations": 0}
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for k, (lab, c) in names.items():
        ys = np.array([x[3] for x in res if x[0] == k])
        y = np.median(ys, 0)
        lim = 1e-3 * np.pi**2 / 6
        bound = np.expm1(lim) if k == "summable" else window_bound(1, 1, eps, ck)
        out["bound_violations"] += int(np.sum(ys > bound * (1 + 1e-6)))
        sel = (ck >= 10) & (ck <= 300)
        out["slopes"][k] = float(np.polyfit(np.log(ck[sel]), np.log(y[sel]), 1)[0])
        out["curves"][k] = y.tolist()
        ax[0].loglog(ck, y, "-", color=c, label=lab)
    ax[0].loglog(ck, window_bound(1, 1, eps, ck), ":", color=INK, lw=1.5, label="оценка (1+ε)ᵐ − 1")
    ax[0].set(xlabel="длина m", ylabel="Δₘ", ylim=(1e-7, 1e2),
              title="Рост зависит от вида возмущения (‖Eᵢ‖ = 10⁻³)")
    ax[0].legend(fontsize=8.5)
    # G = 0: M = [[1,1],[0,1]], E = eps e2 e1^T
    ms = np.unique(np.geomspace(1, 1000, 40).astype(int))
    out["nilpotent"] = {"m": ms.tolist()}
    for eps, c in zip((1e-8, 1e-6, 1e-4), RAMP):
        M, E = np.array([[1.0, 1], [0, 1]]), np.array([[0, 0], [eps, 0]])
        X, Q, ys = np.zeros((2, 2)), np.eye(2), []
        for i in range(1, 1001):
            X, Q = (M + E) @ X + E @ Q, M @ Q
            if i in ms:
                ys.append(np.linalg.norm(X, 2))
        out["nilpotent"][str(eps)] = ys
        ax[1].loglog(ms, ys, color=c, label=f"ε = {eps:g}")
        ax[1].loglog(ms[ms >= 10], eps * ms[ms >= 10] ** 3.0 / 6, ":", color=INK, lw=1.2,
                     label="ε m³/6" if eps == 1e-4 else None)
    ax[1].set(xlabel="длина m", ylabel="Δₘ", ylim=(1e-9, 1e6),
              title="G = 0: сначала ε m³/6, затем exp(m√ε)")
    ax[1].legend(fontsize=8.5)
    save("c3_growth", fig, out)


# --- G4: спектр и устойчивость композиции -----------------------------------------------

def stability():
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    out = {}
    a = np.linspace(0, 1.5, 61)
    rho = [np.linalg.norm([[0.5, x], [0, 0.5]], 2) ** 2 for x in a]
    ax[0].plot(a, rho, color=BLUE, label="ρ(S₂S₁)")
    ax[0].plot(a, 0 * a + 0.5, color=ORANGE, label="ρ(S₁) = ρ(S₂)")
    ax[0].axvline(0.75, color=MUTED, lw=1)
    ax[0].axhline(1, color=MUTED, lw=1)
    ax[0].text(0.78, 0.2, "теория: a = 1 − λ²", ha="left", fontsize=8.5, color=MUTED)
    ax[0].set(xlabel="недиагональный элемент a", ylabel="спектральный радиус",
              title="Контрпример: каждый устойчив, пара — нет")
    ax[0].legend(fontsize=8.5, loc="upper left")
    ks = [1, 1.25, 1.5, 2, 3, 5, 10]
    m, r = 2000, 8
    out["lyapunov"] = {"kappa": ks}
    for comm, c, lab in ((True, ORANGE, "коммутирующие"), (False, BLUE, "некоммутирующие")):
        ys = []
        for kap in ks:
            v = []
            for s in range(5):
                rng = np.random.default_rng([41, s])
                W, R, lg = cond_matrix(rng, r, kap), np.eye(r), 0.0
                for _ in range(m):
                    if not comm:
                        W = cond_matrix(rng, r, kap)
                    R = (W * spectrum(rng, r)) @ np.linalg.solve(W, R)
                    q = np.linalg.norm(R, 2)
                    R, lg = R / q, lg + np.log(q)
                v.append(lg / m)
            ys.append(np.median(v))
        out["lyapunov"][lab] = [float(y) for y in ys]
        ax[1].plot(ks, ys, "-o", ms=5, color=c, label=lab)
    ax[1].axhline(0, color=MUTED, lw=1)
    ax[1].set(xlabel="cond(W): ненормальность Sᵢ", ylabel="(1/m) log ‖Sₘ⋯S₁‖",
              title="Показатель роста, у всех ρ(Sᵢ) ≤ 1")
    ax[1].legend(fontsize=8.5)
    out["transient"] = {}
    for sm, c in zip((1.0, 0.3, 0.1, 0.01), RAMP):
        rng = np.random.default_rng(42)
        U, V = bases(rng, 64, 4, np.geomspace(1, sm, 4) if sm < 1 else np.ones(4))
        G = V.T @ U
        D, ys = np.zeros((4, 4)), []
        for _ in range(60):
            O = orth(rng, 4, 4)
            S = (O * rng.uniform(0.7, 0.9, 4)) @ O.T
            D = circ(np.linalg.solve(G, S - np.eye(4)), D, G)
            ys.append(reduced_norm(U, D, V))
        out["transient"][str(sm)] = ys
        ax[2].semilogy(range(1, 61), ys, color=c, label=f"σ_min(G) = {sm:g}")
        ax[2].axhline(1 / sm, color=MUTED, lw=0.8, ls=":")
    ax[2].set(xlabel="длина m", ylabel="‖Qₘ‖₂", title="‖Sᵢ‖ < 1, но предел равен 1/σ_min(G)")
    ax[2].legend(fontsize=8.5, loc="center right", bbox_to_anchor=(1, 0.74))
    save("c4_stability", fig, out)


# --- G5: контроли -----------------------------------------------------------------------

def rel(T, Phat):
    return spec_norm(T - Phat) / spec_norm(T)


def controls_task(seed):
    n, r, m, eps = 64, 8, 100, 1e-4
    rng, I, o = np.random.default_rng([51, seed]), np.eye(64), {}
    prod = lambda A: np.linalg.multi_dot([*A[::-1]]) if len(A) < 3 else _prod(A)
    for k, v in KINDS.items():
        U, V, Cs, G = family(rng, n, r, m, *v)
        A = I + U @ Cs @ V.T + eps * rng.standard_normal((m, n, n)) / (2 * np.sqrt(n))
        P = prod(A)
        red = lambda U_, V_: lift(U_, reduce_product(U_.T @ (A - I) @ V_, V_.T @ U_), V_)
        f = fit_shared_subspace(A, r, max_iter=50)
        D = reduce_product(Cs, G)
        Dp = reduce_product(Cs[rng.permutation(m)], G)
        nq = reduced_norm(U, D, V)
        o[k] = dict(trivial=rel(P, I), true_bases=rel(P, red(U, V)), als_bases=rel(P, red(f.U, f.V)),
                    random_bases=rel(P, red(orth(rng, n, r), orth(rng, n, r))),
                    shuffle=float(np.linalg.norm(D - Dp, 2) / nq))
    N = rng.standard_normal((m, n, n))
    A = I + 0.1 * N / np.linalg.norm(N, 2, axis=(1, 2))[:, None, None]
    P = prod(A)
    o["unstructured"] = {"trivial": rel(P, I)}
    for q in (8, 32, 64):
        f = fit_shared_subspace(A, q, max_iter=20)
        o["unstructured"][f"als_r{q}"] = rel(P, lift(f.U, reduce_product(f.C, f.V.T @ f.U), f.V))
    # устойчивость двух формул для D при вырождении G
    o["formula"] = {}
    for sm in np.logspace(0, -10, 6):
        U, V = bases(rng, n, 4, np.geomspace(1, sm, 4) if sm < 1 else np.ones(4))
        Cs = -0.1 * np.array([(lambda O: (O * rng.uniform(0, 1, 4)) @ O.T)(orth(rng, 4, 4))
                              for _ in range(m)])
        L = np.longdouble
        ref = reduce_product(Cs.astype(L), V.astype(L).T @ U.astype(L)).astype(float)
        G, R = V.T @ U, np.eye(4)
        for C in Cs:
            R = R + G @ (C @ R)
        q = np.linalg.norm(ref, 2)
        o["formula"][f"{sm:.0e}"] = [float(np.linalg.norm(reduce_product(Cs, G) - ref, 2) / q),
                                     float(np.linalg.norm(np.linalg.solve(G, R - np.eye(4)) - ref, 2) / q)]
    return o


def _prod(A):
    P = np.eye(A.shape[1])
    for M in A:
        P = M @ P
    return P


def controls():
    res = pmap(controls_task, range(5))
    med_ = lambda f: float(np.median([f(x) for x in res]))
    out = {k: {q: med_(lambda x: x[k][q]) for q in res[0][k]} for k in (*KINDS, "unstructured")}
    out["formula"] = {s: [med_(lambda x: x["formula"][s][j]) for j in (0, 1)]
                      for s in res[0]["formula"]}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(4)
    for j, (key, c, lab) in enumerate((("true_bases", BLUE, "верные базисы"),
                                       ("als_bases", AQUA, "базисы из ALS"),
                                       ("random_bases", ORANGE, "случайные базисы"),
                                       ("trivial", "#9c9c9c", "P ≈ I"))):
        ax[0].plot(x + (j - 1.5) * 0.12, [out[k][key] for k in KINDS], "o", ms=8, color=c, label=lab)
    ax[0].set_xticks(x, list(KINDS))
    ax[0].grid(axis="x", visible=False)
    ax[0].set(yscale="log", ylabel="относительная ошибка", ylim=(1e-5, 1e3),
              title="Контроль базисов (n=64, r=8, m=100, ε=10⁻⁴)")
    ax[0].legend(fontsize=8.5, ncol=2, loc="upper left")
    s = [float(k) for k in out["formula"]]
    v = np.array(list(out["formula"].values()))
    ax[1].loglog(s, v[:, 0], "-o", ms=5, color=BLUE, label="рекуррентность для D")
    ax[1].loglog(s, v[:, 1], "-o", ms=5, color=ORANGE, label="D = G⁻¹(R − I)")
    ax[1].invert_xaxis()
    ax[1].set(xlabel="σ_min(G)", ylabel="относительная ошибка D", title="Две формулы при вырождении G")
    ax[1].legend(fontsize=8.5)
    save("c5_controls", fig, out)


# --- G6: адаптивный ранг ----------------------------------------------------------------

SCEN = {"stationary": "общий базис, ранг 8", "return": "ранг 4 → 20 → 4",
        "drift": "дрейф базиса", "unstructured": "контроль: базиса нет"}
TOLS, FIXED = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6), (2, 4, 6, 8, 12, 16, 20, 24, 32, 48,
                                                            64, 80, 96, 112)   # с 64: добавлены после просмотра


def scenario(name, rng, n=128, m=210):
    def sym(r, lo=0.0, hi=0.01, sign=True):
        O = orth(rng, r, r)
        lam = np.exp(-rng.uniform(lo, hi, r)) * (rng.choice([-1, 1], r) if sign else 1)
        return (O * lam) @ O.T - np.eye(r)
    if name == "stationary":
        U = orth(rng, n, 8)
        return [(U, sym(8), U) for _ in range(m)]
    if name == "return":
        Ua, Ub, t = orth(rng, n, 4), orth(rng, n, 16), m // 3
        mid = [(Ub, sym(16), Ub) for _ in range(t)]
        return [(Ua, sym(4), Ua) for _ in range(t)] + mid + \
               [(Ub, circ_inv(C, np.eye(16)), Ub) for _, C, _ in mid[::-1]]
    out, U = [], orth(rng, n, 4)
    for _ in range(m):
        U = orth(rng, n, 4) if name == "unstructured" else \
            np.linalg.qr(U + 0.03 * rng.standard_normal((n, 4)) / np.sqrt(4))[0]
        out.append((U, sym(4, 0, 0.1, sign=False), U))
    return out


def adaptive_task(a):
    name, seed = a
    n = 128
    f = scenario(name, np.random.default_rng([61, seed]))
    P = np.eye(n)
    for U, C, V in f:
        P = P + U @ (C @ (V.T @ P))
    rows = []
    for meth, params in (("feedback", TOLS), ("open", TOLS), ("capped", TOLS),
                         ("fixed", FIXED)):
        for p in params:
            t = time.perf_counter()
            if meth == "fixed":
                st, est = LowRank(n), None
                for u in f:
                    st.step(*u, max_rank=p)
            else:
                st, est = adaptive_product(f, n, p, feedback=meth != "open",
                                           cap=meth == "capped", seed=seed)
            rows.append(dict(scen=name, seed=seed, meth=meth, par=p, time=time.perf_counter() - t,
                             err=float(rel(P, st.dense())), est=est, mean=float(np.mean(st.ranks)),
                             max=max(st.ranks), last=st.ranks[-1],
                             ranks=st.ranks if seed == 0 else None))
    return rows


def adaptive():
    rows = [x for t in pmap(adaptive_task, list(itertools.product(SCEN, range(5)))) for x in t]
    fig, ax = plt.subplots(2, 4, figsize=(14.5, 7))
    for (a, b), (s, title) in zip(ax.T, SCEN.items()):
        for meth, c, lab in (("fixed", ORANGE, "фиксированный ранг"), ("open", AQUA, "порог без обр. связи"),
                             ("feedback", BLUE, "порог с обр. связью"),
                             ("capped", "#6a4ce2", "то же с ограничителем*")):
            ps = FIXED if meth == "fixed" else TOLS
            pts = np.array([[np.median([x[q] for x in rows if x["scen"] == s and x["meth"] == meth
                                        and x["par"] == p]) for q in ("mean", "err")] for p in ps])
            a.semilogy(pts[:, 0], np.maximum(pts[:, 1], 1e-16), "-o", ms=5, color=c, label=lab)
        a.set(title=title, xlabel="средний ранг", ylim=(1e-16, 3))
        for tol, c in zip((1e-1, 1e-3, 1e-5), RAMP):
            y = next(x["ranks"] for x in rows if x["scen"] == s and x["meth"] == "capped"
                     and x["par"] == tol and x["seed"] == 0)
            b.plot(range(1, len(y) + 1), y, color=c, label=f"tol = {tol:g}")
        b.set(xlabel="шаг", ylim=(0, None))
    ax[0, 0].set_ylabel("итоговая отн. ошибка")
    ax[1, 0].set_ylabel("ранг (с ограничителем)")
    ax[0, 0].legend(fontsize=8.5, loc="lower left")
    ax[1, 0].legend(fontsize=8.5, loc="lower right")
    save("c6_adaptive", fig, rows)


# --- после просмотра: почему H3 не выполнен для некоммутирующих ненормальных ---------------

def spread_task(kind):
    """Семейство фиксировано, 400 реализаций шума: среднее по теореме 8 против разброса."""
    n, r, m, s, N = 24, 4, 100, 1e-7, 400
    rng = np.random.default_rng(71)
    U, V, Cs, G = family(rng, n, r, m, *KINDS[kind])
    X, Q = np.zeros((N, n, n)), np.eye(n)
    for C in Cs:
        E, M = s * rng.standard_normal((N, n, n)), lift(U, C, V)
        X = M @ X + E @ X + E @ Q
        Q = M @ Q
    q = np.sqrt(np.sum(X**2, (1, 2))) / predicted_rms(Cs, G, n, s)
    return kind, {"rms": float(np.sqrt(np.mean(q**2))),
                  "p05_p50_p95": np.quantile(q, [0.05, 0.5, 0.95]).tolist()}


def spread():
    out = dict(pmap(spread_task, KINDS))
    with open("results/c8_spread.json", "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


# --- сводка по протоколу ------------------------------------------------------------------

def verdict():
    g = json.load(open("results/c1_grid.json"))
    z = [x for x in g if x["eps"] == 0]
    out = {"rows": len(g), "nonfinite": sum(not np.isfinite(x["err_R"]) for x in g)}
    out["H1_share"] = float(np.mean([x["err_R"] <= max(10 * x["err_F"], 1e-12) for x in z]))
    out["H1_R_better_than_F"] = float(np.mean([x["err_R"] < x["err_F"] for x in z]))
    out["H1_worst"] = {q: max(x[q] for x in z) for q in ("err_F", "err_S", "err_R")}
    out["H2"] = {}
    for k, e, m in itertools.product(KINDS, EPS[1:], MS):
        er, tr = med(g, "err_R", kind=k, eps=e, m=m)[0], med(g, "trivial", kind=k, eps=e, m=m)[0]
        out["H2"][f"{k} | eps={e:g} | m={m}"] = [er, tr, bool(er <= 1e-2 and er <= tr / 10)]
    q = {k: [x["fro"] / x["fro_pred"] for x in g if x["eps"] > 0 and x["kind"] == k
             and x["fro_pred"] / x["normQ"] < 0.1] for k in KINDS}
    allq = np.concatenate(list(q.values()))
    out["H3"] = {"share": float(np.mean((allq >= 0.8) & (allq <= 1.25))), "cases": len(allq),
                 "by_kind": {k: [float(np.mean((np.array(v) >= 0.8) & (np.array(v) <= 1.25))),
                                 float(np.min(v)), float(np.max(v)), len(v)] for k, v in q.items()}}
    out["proj_vs_oracle"] = {k: float(np.median([x["err_R"] / x["err_oracle"] for x in g
                                                 if x["eps"] > 0 and x["kind"] == k])) for k in KINDS}
    t = json.load(open("results/c2_timing.json"))
    sp = {q: [min(x["F"], x["S"]) / x[q] for x in t] for q in ("R", "R_lift", "Rproj")}
    sp["vecR"] = [x["vecS"] / x["vecR"] for x in t]
    mem = {"state": [min(x["F_mem"], x["S_mem"]) / x["R_mem"] for x in t],
           "total_vs_dense": [(x["F_mem"] + x["input_dense"]) / (x["R_mem"] + x["input_fact"]) for x in t],
           "total_vs_S": [(x["S_mem"] + x["input_fact"]) / (x["R_mem"] + x["input_fact"]) for x in t]}
    out["H4_H5"] = {k: dict(min=min(v), median=float(np.median(v)), max=max(v),
                            share_ge2=float(np.mean(np.array(v) >= 2)))
                    for k, v in {**sp, **{"mem_" + a: b for a, b in mem.items()}}.items()}
    c = json.load(open("results/c3_growth.json"))
    out["H6"] = {"slopes": c["slopes"], "violations": c["bound_violations"]}
    a = json.load(open("results/c6_adaptive.json"))
    out["H7"], out["H8"] = {}, {}
    for s in SCEN:
        fx = np.array([[np.median([x[k] for x in a if x["scen"] == s and x["meth"] == "fixed"
                                   and x["par"] == p]) for k in ("mean", "err")] for p in FIXED])
        out["H7"][s] = {}
        for meth in ("feedback", "open", "capped"):
            v = {}
            for tol in TOLS:
                mr, er = (float(np.median([x[k] for x in a if x["scen"] == s and x["meth"] == meth
                                           and x["par"] == tol])) for k in ("mean", "err"))
                if mr > fx[:, 0].max() + 0.5:        # вне диапазона рангов: сравнивать не с чем
                    v[f"{tol:g}"] = [mr, er, None]
                    continue
                fe = float(np.exp(np.interp(mr, fx[:, 0], np.log(np.maximum(fx[:, 1], 1e-16)))))
                v[f"{tol:g}"] = [mr, er, fe / er]
            gains = [x[2] for x in v.values() if x[2] is not None]
            out["H7"][s][meth] = {"tol: rank, err, gain": v,
                                  "median_gain": float(np.median(gains)) if gains else None}
        h = {}
        for meth in ("feedback", "open", "capped"):
            v = [x for x in a if x["scen"] == s and x["meth"] == meth]
            h[meth] = [float(np.mean([x["err"] <= x["par"] for x in v])),
                       float(np.mean([x["mean"] for x in v]))]
        out["H8"][s] = h
    with open("results/c7_verdict.json", "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    for key in sys.argv[1:]:
        t0 = time.time()
        globals()[key]()
        print(f"[{key}] {time.time() - t0:.0f} с", flush=True)
