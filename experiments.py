"""Эксперименты к README.md. Запуск: OPENBLAS_NUM_THREADS=1 python experiments.py [e1 e2 ...]
Рисунки — в figures/, числа — в results/*.json."""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nn
from shared_subspace import (error_bounds, first_order_shift, fit_shared_subspace,
                             independent_svd, local_analysis, sin_theta)

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]     # одна шкала для упорядоченных уровней
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e7e7e7",
    "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 160})


def orth(rng, n, r):
    return np.linalg.qr(rng.standard_normal((n, r)))[0]


def planted(rng, n, k, r):
    U, V = orth(rng, n, r), orth(rng, n, r)
    return U @ rng.standard_normal((k, r, r)) @ V.T, U, V


def save(name, fig, data):
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)
    with open(f"results/{name}.json", "w") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    print(name, json.dumps(data, ensure_ascii=False)[:3000], flush=True)


def e1_error_vs_rank():
    rng = np.random.default_rng(0)
    n, k, r0 = 64, 16, 8
    I = np.eye(n)
    S, *_ = planted(rng, n, k, r0)
    N = rng.standard_normal(S.shape)
    ranks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    out = {"n": n, "k": k, "r0": r0, "ranks": ranks, "planted": {}}
    for s, c in zip([0.0, 0.01, 0.03, 0.1], RAMP):
        B = S + s * N
        e = [fit_shared_subspace(I + B, r).rel_error for r in ranks]
        floor = s * np.sqrt((k * n**2 - k * r0**2 - 2 * r0 * (n - r0)) / np.sum(B**2))
        out["planted"][str(s)] = {"error": e, "noise_floor_theory": floor}
        ax[0].plot(ranks, e, "-o", ms=4, color=c, label=f"σ = {s:g}")
        if s:
            ax[0].plot([r0], [floor], "x", color=INK, ms=8, mew=1.5, zorder=5,
                       label="теория при r = r*" if s == 0.1 else None)
    A = I + S + 0.03 * N
    e = [fit_shared_subspace(A, r, subtract_identity=False).rel_error * np.linalg.norm(A)
         / np.linalg.norm(A - I) for r in ranks]
    out["no_identity_sigma0.03"] = e
    ax[0].plot(ranks, e, "-s", ms=4, color=ORANGE, label="σ = 0.03, без вычитания I")
    ax[0].set(xlabel="ранг r", ylabel="‖E‖ / ‖A − I‖", ylim=(0, 1.6),
              title=f"Точная структура ранга r* = {r0} + шум")
    ax[0].legend(fontsize=8.5)

    d = np.arange(1, n + 1.0) ** -1.0       # степенное затухание в общих базисах
    P, Q = orth(rng, n, n), orth(rng, n, n)
    D = P @ (rng.standard_normal((k, n, n)) * np.sqrt(np.outer(d, d))) @ Q.T
    for B, c, name in ((D, BLUE, "степенной спектр"), (N, ORANGE, "без структуры (гауссов шум)")):
        lo, up = error_bounds(B)
        t = np.sum(B**2)
        e = [fit_shared_subspace(I + B, r).rel_error for r in ranks]
        out[name] = {"error": e, "lower": np.sqrt(lo / t)[ranks].tolist(),
                     "upper": np.sqrt(up / t)[ranks].tolist()}
        ax[1].fill_between(ranks, np.sqrt(lo / t)[ranks], np.minimum(1, np.sqrt(up / t)[ranks]),
                           color=c, alpha=0.15, lw=0, label="границы из двух спектров")
        ax[1].plot(ranks, e, "-o", ms=4, color=c, label=name)
    ax[1].set(xlabel="ранг r", ylabel="‖E‖ / ‖A − I‖", ylim=(0, 1.05),
              title="Плавный спектр и отсутствие структуры")
    ax[1].legend(fontsize=8.5)
    save("e1_error_vs_rank", fig, out)


def e2_convergence():
    rng = np.random.default_rng(1)
    n, k, r = 32, 8, 4
    S, *_ = planted(rng, n, k, r)
    N = rng.standard_normal(S.shape)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    out = {"n": n, "k": k, "r": r, "rate": {}}
    for s, c in zip([0.05, 0.15, 0.25], RAMP[:3]):
        B = S + s * N
        A = B + np.eye(n)
        ref = fit_shared_subspace(A, r, tol=0, max_iter=5000)
        loc = local_analysis(B, ref.U, ref.V)
        err = np.array([sin_theta(ref.V, fit_shared_subspace(A, r, tol=-1, max_iter=m).V)
                        for m in range(1, 31)])
        ok = np.flatnonzero(err > 3e-7)
        meas = (err[ok[-1]] / err[ok[-1] - 1]) if len(ok) > 1 else None
        out["rate"][str(s)] = {"predicted": loc.rate, "measured": meas, "margin": loc.margin,
                               "err_after_1": err[0]}
        m = np.arange(1, 31)[ok]
        ax[0].semilogy(m, err[ok], "-o", ms=4, color=c, label=f"σ = {s:g}")
        ax[0].semilogy(m, err[ok[-1]] * loc.rate ** (m - m[-1]), ":", color=INK, lw=1.2,
                       label="наклон из теории" if s == 0.25 else None)
    ax[0].set(xlabel="цикл ALS", ylabel="‖sin Θ(V, V*)‖", title="Линейная сходимость, старт HOSVD")
    ax[0].legend(fontsize=8.5)

    # локальные максимумы: 100 тензоров, 30 случайных стартов на каждый
    out["starts"] = {}
    labels, frac = [], []
    for name, sig in (("σ = 0.1", 0.1), ("σ = 0.3", 0.3), ("σ = 1", 1.0), ("чистый шум", None)):
        miss_h = miss_r = 0
        gap_h = []
        for t in range(100):
            q = np.random.default_rng(1000 + t)
            S, *_ = planted(q, 20, 5, 2)
            B = q.standard_normal(S.shape) if sig is None else S + sig * q.standard_normal(S.shape)
            A = B + np.eye(20)
            h = fit_shared_subspace(A, 2, max_iter=3000).sq_error
            e = [fit_shared_subspace(A, 2, init=(orth(q, 20, 2), orth(q, 20, 2)),
                                     max_iter=3000).sq_error for _ in range(30)]
            best = min(h, *e)
            miss_r += np.mean(np.array(e) > best * (1 + 1e-6))
            miss_h += h > best * (1 + 1e-6)
            gap_h.append(np.sqrt(h / best) - 1)
        out["starts"][name] = {"hosvd_miss": miss_h / 100, "random_miss": miss_r / 100,
                               "hosvd_max_rel_excess": max(gap_h)}
        labels.append(name)
        frac.append((miss_h, miss_r))
    x = np.arange(len(labels))
    for j, (c, lab) in enumerate(((BLUE, "старт HOSVD"), (ORANGE, "случайный старт"))):
        b = ax[1].bar(x + (j - 0.5) * 0.36, [f[j] for f in frac], 0.33, color=c, label=lab)
        ax[1].bar_label(b, fmt="%.0f", fontsize=8.5, color=MUTED, padding=2)
    ax[1].set_xticks(x, labels)
    ax[1].grid(axis="x", visible=False)
    ax[1].set(ylabel="% запусков хуже лучшего найденного", ylim=(0, 105),
              title="Застревание в локальных максимумах (n=20, k=5, r=2)")
    ax[1].legend(fontsize=8.5, loc="upper left")
    save("e2_convergence", fig, out)


def e3_perturbation():
    rng = np.random.default_rng(2)
    n, k, r = 32, 8, 4
    S, U, V = planted(rng, n, k, r)
    C = U.T @ S @ V
    lam_r = np.linalg.eigvalsh(np.einsum("iab,icb->ac", C, C))[0]
    loc = local_analysis(S, U, V)
    N = rng.standard_normal(S.shape)
    N /= np.linalg.norm(N)
    deltas = np.logspace(-4, 1.5, 23)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    got, lin = [], []
    for d in deltas:
        f = fit_shared_subspace(S + d * N + np.eye(n), r, max_iter=3000)
        got.append(sin_theta(U, f.U))
        lin.append(np.linalg.norm(first_order_shift(S, d * N, U, V, loc)[0]))
    bound = np.minimum(2 * deltas / np.sqrt(lam_r), np.sqrt(r))
    ax[0].loglog(deltas, bound, color=ORANGE, label="гарантия min(2δ/√λ_r, √r)")
    ax[0].loglog(deltas, lin, color=INK, lw=1.2, ls=":", label="линейный отклик H⁻¹g")
    ax[0].loglog(deltas, got, "o", ms=5, color=BLUE, label="измерено")
    ax[0].set(xlabel="δ = норма возмущения семейства", ylabel="‖sin Θ(U, Û)‖",
              title="Поворот подпространства при возмущении")
    ax[0].legend(fontsize=8.5)

    ks = [1, 2, 4, 8, 16, 32, 64, 128]
    sig, meas, th = 0.02, [], []
    for kk in ks:
        a, b = [], []
        for t in range(30):
            q = np.random.default_rng(5000 + t)
            S, U, V = planted(q, n, kk, r)
            C = U.T @ S @ V
            L = np.einsum("iab,icb->ac", C, C)
            f = fit_shared_subspace(S + sig * q.standard_normal(S.shape) + np.eye(n), r)
            a.append(sin_theta(U, f.U))
            b.append(sig * np.sqrt((n - r) * np.trace(np.linalg.inv(L))))
        meas.append(float(np.median(a)))
        th.append(float(np.median(b)))
    ax[1].loglog(ks, th, color=INK, lw=1.2, ls=":", label="теория σ√((n−r) tr Λ⁻¹)")
    ax[1].loglog(ks, meas, "o", ms=6, color=BLUE, label="измерено (медиана, 30 семейств)")
    ax[1].set_xticks(ks, ks)
    ax[1].minorticks_off()
    ax[1].set(xlabel="число матриц k", ylabel="‖sin Θ(U, Û)‖",
              title="Большее семейство определяет базис точнее")
    ax[1].legend(fontsize=8.5)
    save("e3_perturbation", fig, {"deltas": deltas.tolist(), "measured": got, "linear": lin,
                                  "bound": bound.tolist(), "ks": ks, "k_measured": meas,
                                  "k_theory": th})


def e4_timing():
    out = {}
    rng = np.random.default_rng(3)

    def sweep(n, k, r):
        B = rng.standard_normal((k, n, n))
        init = orth(rng, n, r), orth(rng, n, r)
        ts = []
        for _ in range(3):
            t = []
            for m in (1, 4):
                t0 = time.perf_counter()
                fit_shared_subspace(B, r, init=init, max_iter=m, tol=-1)
                t.append(time.perf_counter() - t0)
            ts.append((t[1] - t[0]) / 3)
        return float(np.median(ts))

    out["n (k=16, r=16)"] = {n: sweep(n, 16, 16) for n in (128, 256, 512, 1024)}
    out["k (n=256, r=16)"] = {k: sweep(256, k, 16) for k in (16, 32, 64, 128)}
    out["r (n=256, k=32)"] = {r: sweep(256, 32, r) for r in (8, 16, 32, 64)}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for a, (name, d) in zip(ax, out.items()):
        x, y = np.array(list(d)), np.array(list(d.values()))
        p = 2 if name[0] == "n" else 1
        a.loglog(x, y, "-o", color=BLUE, ms=6, label="один цикл ALS")
        a.loglog(x, y[-1] * (x / x[-1]) ** p, ":", color=INK, lw=1.2,
                 label=f"наклон {p} (модель k n² r)")
        a.set_xticks(x, x)
        a.minorticks_off()
        a.set(xlabel=name)
        a.legend(fontsize=8.5)
    ax[0].set_ylabel("секунды")
    save("e4_timing", fig, out)


def digits(seed):
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    p = np.random.default_rng(seed).permutation(len(X))
    X, y = X[p] / 16, y[p]
    return X[:1200], y[:1200], X[1200:], y[1200:]


def n_params(kind, n, k, r):
    return {"shared": 2 * n * r + k * r * r, "indep": 2 * n * k * r}[kind]


def e5_network(seeds=5, n=64, k=8):
    rs, ri = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48], [1, 2, 4, 8, 16]
    I = np.eye(n)
    regimes = {"нулевая инициализация": 0.0, "гауссова инициализация": 0.5}
    res = {}
    for name, scale in regimes.items():
        R = {a: [] for a in ("full", "err_shared", "err_null", "err_indep", "acc_shared",
                             "acc_indep")}
        for s in range(seeds):
            Xt, yt, Xv, yv = digits(s)
            q = np.random.default_rng(100 + s)
            net = nn.train(nn.init_params("full", n, k, 0, 64, 10, q, scale), Xt, yt, q)
            B = net["B"]
            nb = np.linalg.norm(B)
            # контроль: те же сингулярные числа каждой B_i, но подпространства случайны
            Z = np.stack([orth(q, n, n) @ b @ orth(q, n, n) for b in B])
            fits = [fit_shared_subspace(I + B, r) for r in rs]
            R["full"].append(nn.accuracy(net, Xv, yv))
            R["err_shared"].append([f.rel_error for f in fits])
            R["err_null"].append([fit_shared_subspace(I + Z, r).rel_error for r in rs])
            R["acc_shared"].append([nn.accuracy(net, Xv, yv, f.reconstruct() - I) for f in fits])
            ind = [independent_svd(B, r) for r in ri]
            R["err_indep"].append([float(np.linalg.norm(B - b) / nb) for b in ind])
            R["acc_indep"].append([nn.accuracy(net, Xv, yv, b) for b in ind])
        res[name] = {a: {"mean": np.mean(v, 0).tolist(), "std": np.std(v, 0, ddof=1).tolist()}
                     for a, v in R.items()}
    ps, pi = [n_params("shared", n, k, r) for r in rs], [n_params("indep", n, k, r) for r in ri]
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.6), sharex="col", sharey="col")
    for ax, (name, R) in zip(axs, res.items()):
        for key, c, lab in (("err_shared", BLUE, "обученная сеть"),
                            ("err_null", ORANGE, "контроль: случайные подпространства")):
            m, sd = (np.array(R[key][a]) for a in ("mean", "std"))
            ax[0].plot(rs, m, "-o", ms=4, color=c, label=lab)
            ax[0].fill_between(rs, m - sd, m + sd, color=c, alpha=0.15, lw=0)
        ax[0].set(ylabel="‖E‖ / ‖A − I‖", ylim=(0, 1.03), title=f"Ошибка: {name}")
        for key, x, c, lab in (("acc_shared", ps, BLUE, "общие U, V"),
                               ("acc_indep", pi, AQUA, "отдельное SVD слоёв")):
            m, sd = (100 * np.array(R[key][a]) for a in ("mean", "std"))
            ax[1].errorbar(x, m, sd, fmt="-o", ms=4, color=c, elinewidth=1, label=lab)
        ax[1].axhline(100 * R["full"]["mean"], color=MUTED, lw=1, label="без сжатия")
        ax[1].set(ylabel="точность на тесте, %", xscale="log", title=f"Точность: {name}")
    axs[1, 0].set_xlabel("ранг r")
    axs[1, 1].set_xlabel(f"число параметров блоков (полных: {k * n * n})")
    axs[0, 0].legend(fontsize=8.5, loc="lower left")
    axs[0, 1].legend(fontsize=8.5, loc="lower right")
    save("e5_network", fig, {"n": n, "k": k, "seeds": seeds, "ranks_shared": rs,
                             "ranks_indep": ri, "params_shared": ps, "params_indep": pi, **res})


def e6_scratch(seeds=5, n=64, k=8):
    """Обучение с нуля. Вход и выход заморожены случайными: учатся только блоки и сдвиги,
    иначе задачу решает и сеть без блоков."""
    frz = ("Win", "bin", "Wout", "bout")
    grid = {"shared": [1, 2, 4, 8, 16, 32], "indep": [1, 2, 4, 8]}

    def run(kind, r, s, freeze):
        Xt, yt, Xv, yv = digits(s)
        q = np.random.default_rng(200 + s)
        kk = 0 if kind == "none" else k
        p = nn.init_params("full" if kind == "none" else kind, n, kk, r, 64, 10, q)
        return nn.accuracy(nn.train(p, Xt, yt, q, freeze=freeze), Xv, yv)

    def stat(kind, r, freeze):
        v = [100 * run(kind, r, s, freeze) for s in range(seeds)]
        return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}

    out = {"trainable_io_no_blocks": stat("none", 0, ()), "trainable_io_full": stat("full", 0, ()),
           "frozen_full": stat("full", 0, frz)}
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    for kind, c, lab in (("shared", BLUE, "общие U, V"), ("indep", AQUA, "отдельные PᵢQᵢᵀ")):
        st = [stat(kind, r, frz) for r in grid[kind]]
        x = [n_params(kind, n, k, r) for r in grid[kind]]
        out[kind] = {"ranks": grid[kind], "params": x, "stats": st}
        ax.errorbar(x, [a["mean"] for a in st], [a["std"] for a in st], fmt="-o", ms=5, color=c,
                    elinewidth=1, label=lab)
    ax.axhline(out["frozen_full"]["mean"], color=MUTED, lw=1, label="полные Bᵢ")
    ax.set(xscale="log", xlabel=f"число параметров блоков (полных: {k * n * n})",
           ylabel="точность на тесте, %", title="Обучение блоков с нуля, вход и выход заморожены")
    ax.legend(fontsize=8.5, loc="lower right")
    save("e6_scratch", fig, out)


if __name__ == "__main__":
    todo = {f.__name__[:2]: f for f in (e1_error_vs_rank, e2_convergence, e3_perturbation,
                                        e4_timing, e5_network, e6_scratch)}
    for key in sys.argv[1:] or todo:
        t0 = time.time()
        todo[key]()
        print(f"[{key}] {time.time() - t0:.0f} с", flush=True)
