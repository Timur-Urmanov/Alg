"""Эксперименты к MARKOV.md по протоколу PROTOCOL_MARKOV.md.

export OPENBLAS_NUM_THREADS=1
python markov_experiments.py rank order family jacobian longer   # около трёх минут
python markov_experiments.py shared                       # около трёх минут, PROTOCOL_SHARED.md
python markov_experiments.py own                          # около полутора минут, PROTOCOL_OWN.md
python markov_experiments.py grid                         # несколько минут, 4 процесса
python markov_experiments.py verdict
"""
import itertools
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import context_model as cm
import sources as src
from comp_experiments import pmap
from composition import circ, orth, spec_norm, window_bound
from experiments import AQUA, BLUE, INK, MUTED, ORANGE, RAMP, plt, save
from shared_subspace import fit_shared_subspace, independent_svd

VIOLET, YELLOW = "#6a4ce2", "#f2a600"
STEPS, LR = 600, 2e-2
SPLIT = (1024, 256, 256)


def data(kind, q, T, seed):
    rng = np.random.default_rng([81, (src.KINDS + src.EXTRA).index(kind), q, T, seed])
    s = src.Source(kind, q, rng)
    return s, rng, [s.sample(N, T, rng) for N in SPLIT]


def predictor(p, psi=None, layers=0):
    return lambda Z: np.exp(cm.log_softmax(cm.forward(p, Z, psi, layers)[0].astype(float)))


def score(pred, X, F):
    return float(src.kl(F, pred(X))[:, 1:].mean())


def unigram(X, q):
    return src.markov(X, q, 0, 0.1)[0]


# --- сетка ------------------------------------------------------------------------------

def grid_task(a):
    kind, q, d, T, seed = a
    _, rng, ((X, _), (Xv, _), (Xt, Ft)) = data(kind, q, T, seed)
    psi, rows = cm.sinusoid(T, d), []

    def add(name, pred, params):
        rows.append(dict(kind=kind, q=q, d=d, T=T, seed=seed, model=name, params=params,
                         val=src.nll(pred, Xv), kl=score(pred, Xt, Ft)))
    for name, ps in (("att", None), ("att+pos", psi)):
        p = cm.train(cm.init(q, d, rng), X, rng, psi=ps, steps=STEPS, lr=LR)
        add(name, predictor(p, ps), cm.n_params(p))
    for k in (0, 1, 2):
        fits = [src.markov(X, q, k, dl) for dl in (0.01, 0.1, 1.0)]
        best = min(fits, key=lambda f: src.nll(f[0], Xv))
        add(f"markov{k}", *best)
    add("mtd", *src.mtd(X, q))
    for S in sorted({4, q}):
        add(f"hmm{'q' if S == q else S}", *src.hmm(X, q, S, rng))
    return rows


def grid():
    base = list(itertools.product((32, 16, 8), (64, 32, 16), (64, 32, 16)))
    tasks = [(k, *c, 0) for c in base for k in src.KINDS]
    tasks += [(k, 16, 32, 32, s) for s in range(1, 5) for k in src.KINDS]
    rows = [x for t in pmap(grid_task, tasks) for x in t]
    with open("results/d1_grid.json", "w") as fh:
        json.dump(rows, fh)
    plot_grid()


def cells(rows):
    out = {}
    for x in rows:
        out.setdefault((x["kind"], x["q"], x["d"], x["T"], x["seed"]), {})[x["model"]] = x
    return out


def best_pair(c):
    """(лучший вариант оператора, лучшая классическая) по проверочной выборке."""
    att = min((c["att"], c["att+pos"]), key=lambda x: x["val"])
    cl = min((x for n, x in c.items() if n[:3] != "att" and x["params"] <= att["params"]),
             key=lambda x: x["val"])
    return att, cl


NAMES = {"iid": "iid", "m1": "m1: порядок 1", "lag2": "lag2: xᵢ₋₁", "sum2": "sum2: xᵢ₋₁+xᵢ",
         "pdfa": "автомат", "gen2": "gen2: случайная порядка 2"}
MODELS = (("att", ORANGE, "оператор"), ("att+pos", BLUE, "оператор + позиции"),
          ("markov1", "#9c9c9c", "Марков 1"), ("markov2", INK, "Марков 2"), ("mtd", AQUA, "MTD"),
          ("hmmq", VIOLET, "HMM, q состояний"))


def plot_grid():
    c = cells(json.load(open("results/d1_grid.json")))
    fig, ax = plt.subplots(1, 4, figsize=(14, 4.4), sharey=True)
    for a, k in zip(ax, src.KINDS[1:]):
        for j, (m, col, lab) in enumerate(MODELS):
            v = [x[m]["kl"] / x["markov0"]["kl"] for key, x in c.items() if key[0] == k]
            a.plot(j + np.linspace(-0.25, 0.25, len(v)), sorted(v), ".", ms=5, color=col, alpha=0.7)
            a.plot([j - 0.33, j + 0.33], [np.median(v)] * 2, color=col, lw=2.5, label=lab)
        a.axhline(1, color=MUTED, lw=1)
        a.set(yscale="log", title=NAMES[k], xticks=[])
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("R = KL / KL униграммы")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=9)
    fig.subplots_adjust(bottom=0.12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("figures/d1_grid.png")
    plt.close(fig)


# --- ранг M -------------------------------------------------------------------------------

RANKS = (1, 2, 4, 8, 16, 32)


def rank_task(a):
    kind, seed = a
    q, d, T = 16, 32, 32
    _, rng, ((X, _), _, (Xt, Ft)) = data(kind, q, T, 100 + seed)
    psi = None if kind == "m1" else cm.sinusoid(T, d)
    base, out = score(unigram(X, q), Xt, Ft), []
    for r in (*RANKS, None):
        p = cm.train(cm.init(q, d, rng, rank=r), X, rng, psi=psi, steps=STEPS, lr=LR)
        out.append(dict(kind=kind, seed=seed, rank=r or "full", how="trained",
                        kl=score(predictor(p, psi), Xt, Ft), base=base))
    for r in RANKS:                                         # усечение обученной полной M
        t = {**p, "M": independent_svd(p["M"], r)}
        out.append(dict(kind=kind, seed=seed, rank=r, how="truncated",
                        kl=score(predictor(t, psi), Xt, Ft), base=base))
    return out


def circle(q, beta):
    """Конструкция ранга 2 из теоремы 3: веса сосредоточены на текущем символе."""
    t = 2 * np.pi * np.arange(q) / q
    S = beta * np.cos(t[:, None] - t[None])
    return S


def rank():
    rows = [x for t in pmap(rank_task, itertools.product(("m1", "lag2", "pdfa"), range(4))) for x in t]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    for a, k in zip(ax, ("m1", "lag2", "pdfa")):
        for how, c, lab in (("trained", BLUE, "M = UCVᵀ, обучена"), ("truncated", ORANGE, "усечение полной M")):
            y = np.array([[x["kl"] / x["base"] for x in rows if x["kind"] == k and x["rank"] == r
                           and x["how"] == how] for r in RANKS])
            a.loglog(RANKS, np.median(y, 1), "-o", ms=5, color=c, label=lab)
            a.fill_between(RANKS, y.min(1), y.max(1), color=c, alpha=0.15, lw=0)
        f = np.median([x["kl"] / x["base"] for x in rows if x["kind"] == k and x["rank"] == "full"])
        a.axhline(f, color=MUTED, lw=1, label="полная M")
        a.set_xticks(RANKS, RANKS)
        a.set(xlabel="ранг M", title=NAMES[k] + ("" if k == "m1" else ", с позициями"))
    ax[0].set_ylabel("R = KL / KL униграммы")
    ax[0].legend(fontsize=8.5)
    out = {"rows": rows, "circle": {}}
    betas = np.geomspace(1, 3000, 40)
    rng = np.random.default_rng(0)
    for q, c in zip((8, 16, 32), RAMP):
        P = src.rows(rng, q, q)
        X = src.Source.__new__(src.Source)
        X.kind, X.q, X.P = "m1", q, P
        Z, F = X.sample(200, 32, rng)
        n = np.cumsum(np.eye(q)[Z], 1)                      # счётчики символов в префиксе
        ks = []
        for b in betas:
            w = n * np.exp(circle(q, b)[Z] - b)
            w /= w.sum(-1, keepdims=True)
            ks.append(src.kl(F, np.exp(cm.log_softmax(w @ np.log(P))))[:, 1:].mean())
        out["circle"][q] = ks
        ax[3].loglog(betas, np.maximum(ks, 1e-14), color=c, label=f"q = {q}")
    ax[3].set(xlabel="масштаб β", ylabel="KL", ylim=(1e-12, 10), title="Конструкция ранга 2 (теорема 3)")
    ax[3].legend(fontsize=8.5)
    out["betas"] = betas.tolist()
    save("d2_rank", fig, out)


# --- порядок элементов ----------------------------------------------------------------------

VARIANTS = {"none": "без позиций", "sin": "синусоида", "random": "случайные ψ", "shuffled": "K2: ψ перемешаны",
            "time": "K3: время перемешано"}


def order_task(a):
    kind, var, seed = a
    q, d, T = 8, 32, 32
    s, rng, ((X, _), _, (Xt, Ft)) = data(kind, q, T, 200 + seed)
    base = score(unigram(X, q), Xt, Ft)
    psi = None if var == "none" else cm.sinusoid(T, d)
    if var == "random":
        psi = rng.standard_normal((T, d)) / np.sqrt(2)
    if var == "time":
        X = np.take_along_axis(X, np.argsort(rng.random(X.shape), 1), 1)
    p = cm.train(cm.init(q, d, rng), X, rng, psi=psi, steps=STEPS, lr=LR, shuffle_pos=var == "shuffled")
    pred = predictor(p, psi)
    bound, Z, w, F = src.symmetric_bound(s)
    return dict(kind=kind, var=var, seed=seed, R=score(pred, Xt, Ft) / base, bound3=bound,
                kl3=float(np.sum(w * src.kl(F, pred(Z)[:, -1]))) if var == "none" else
                float(np.sum(w * src.kl(F, predictor(p, psi[:3])(Z)[:, -1]))))


def order():
    rows = pmap(order_task, itertools.product(("lag2", "sum2"), VARIANTS, range(4)))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(VARIANTS))
    for j, (k, c) in enumerate((("lag2", BLUE), ("sum2", ORANGE))):
        for i, v in enumerate(VARIANTS):
            y = [r["R"] for r in rows if r["kind"] == k and r["var"] == v]
            ax[0].plot([i + (j - 0.5) * 0.25] * len(y), y, "o", ms=6, color=c, alpha=0.8,
                       label=NAMES[k] if i == 0 else None)
    ax[0].axhline(1, color=MUTED, lw=1)
    ax[0].set_xticks(x, [v.replace(": ", ":\n") for v in VARIANTS.values()], fontsize=8.5)
    ax[0].grid(axis="x", visible=False)
    ax[0].set(ylabel="R = KL / KL униграммы", yscale="log", title="Роль позиционного отображения")
    ax[0].legend(fontsize=8.5)
    for v, c, lab in (("none", ORANGE, "без позиций"), ("sin", BLUE, "синусоида")):
        for k, mk in (("lag2", "o"), ("sum2", "s")):
            y = [(r["bound3"], r["kl3"]) for r in rows if r["kind"] == k and r["var"] == v]
            ax[1].plot(*zip(*y), mk, ms=7, color=c, label=f"{lab}, {k}")
    lim = [0, 1.15 * max(max(r["kl3"], r["bound3"]) for r in rows if r["var"] in ("none", "sin"))]
    ax[1].plot(lim, lim, color=INK, lw=1, ls=":")
    ax[1].set(xlabel="точная граница для симметричных моделей", ylabel="KL модели при i = 3",
              xlim=lim, ylim=lim, title="Ниже пунктира симметричная модель быть не может")
    ax[1].legend(fontsize=8.5)
    save("d3_order", fig, rows)


# --- семейство {M_i} с общими phi ------------------------------------------------------------

FR = (1, 2, 4, 8, 16, 24)


def member_task(a):
    kind, seed, t = a
    q, d, T = 16, 32, 32
    rs = np.random.default_rng([91, seed])
    phi = rs.standard_normal((q, d)).astype(np.float32)      # общие для всех 8 задач
    _, rng, ((X, _), _, (Xt, Ft)) = data(kind, q, T, 300 + 10 * seed + t)
    psi = None if kind == "m1" else cm.sinusoid(T, d)
    p = cm.init(q, d, rng)
    p["phi"], p["M"] = phi, 0 * p["M"]
    p = cm.train(p, X, rng, psi=psi, steps=STEPS, lr=LR, freeze=("phi",))
    return p, score(predictor(p, psi), Xt, Ft), score(unigram(X, q), Xt, Ft), (Xt, Ft, psi)


def family():
    groups = list(itertools.product(("m1", "lag2"), range(3)))
    res = pmap(member_task, [(k, s, t) for k, s in groups for t in range(8)])
    rows = []
    for g, (k, s) in enumerate(groups):
        mem = res[8 * g: 8 * g + 8]
        Ms = np.array([m[0]["M"][0] for m in mem], float)
        rng = np.random.default_rng([92, s])
        Z = np.array([orth(rng, 32, 32) @ M @ orth(rng, 32, 32) for M in Ms])
        # после просмотра: строгий контроль — повороты отдельно внутри span(phi) и дополнения
        Q = np.linalg.qr(mem[0][0]["phi"].T.astype(float), mode="complete")[0]
        def inner():
            O = np.zeros((32, 32))
            O[:16, :16], O[16:, 16:] = orth(rng, 16, 16), orth(rng, 16, 16)
            return Q @ O @ Q.T
        Y = np.array([inner() @ M @ inner() for M in Ms])
        share = float(np.linalg.norm(Q[:, :16].T @ Ms @ Q[:, :16])**2 / np.linalg.norm(Ms)**2)
        ev = lambda Hs: float(np.median([score(predictor({**m[0], "M": H[None]}, m[3][2]), *m[3][:2]) / m[2]
                                         for m, H in zip(mem, Hs)]))
        for r in FR:
            f = fit_shared_subspace(Ms, r, subtract_identity=False)
            z = fit_shared_subspace(Z, r, subtract_identity=False)
            sv = independent_svd(Ms, r)
            rows.append(dict(kind=k, seed=s, r=r, err=f.rel_error, null=z.rel_error,
                             null_span=fit_shared_subspace(Y, r, subtract_identity=False).rel_error,
                             span_share=share,
                             svd=float(np.linalg.norm(Ms - sv) / np.linalg.norm(Ms)),
                             R_shared=ev(f.U @ f.C @ f.V.T), R_svd=ev(sv), R_full=ev(Ms), R_zero=ev(0 * Ms),
                             p_shared=2 * 32 * r + 8 * r * r, p_svd=2 * 32 * r * 8))
    plot_family(rows)


def plot_family(rows):
    fig, ax = plt.subplots(1, 4, figsize=(15, 4))
    med = lambda k, key: np.median([[x[key] for x in rows if x["kind"] == k and x["r"] == r] for r in FR], 1)
    for j, k in enumerate(("m1", "lag2")):
        for key, c, lab in (("err", BLUE, "общие U, V"), ("null", ORANGE, "контроль: повороты"),
                            ("null_span", YELLOW, "повороты внутри span φ*"),
                            ("svd", AQUA, "отдельное SVD")):
            ax[2 * j].plot(FR, med(k, key), "-o", ms=5, color=c, label=lab)
        ax[2 * j].set(ylim=(0, 1.03), xlabel="ранг r", ylabel="отн. ошибка {Mᵢ}", title=f"{NAMES[k]}: матрицы")
        for key, pk, c, lab in (("R_shared", "p_shared", BLUE, "общие U, V"), ("R_svd", "p_svd", AQUA, "отдельное SVD")):
            ax[2 * j + 1].loglog(med(k, pk), med(k, key), "-o", ms=5, color=c, label=lab)
        ax[2 * j + 1].axhline(med(k, "R_full")[0], color=MUTED, lw=1, label="полные Mᵢ")
        ax[2 * j + 1].axhline(med(k, "R_zero")[0], color=INK, lw=1, ls=":", label="M = 0")
        ax[2 * j + 1].set(xlabel="параметров на 8 матриц M", ylabel="R", title=f"{NAMES[k]}: вероятности")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[1].set_ylim(5e-4, 1.5)
    ax[1].legend(fontsize=8.5, loc="lower left")
    save("d4_family", fig, rows)


# --- якобианы остаточной сети -----------------------------------------------------------------

JR = (1, 2, 4, 8, 12, 16, 24)
NETS = {"untied": dict(), "tied": dict(tied=True), "tied_lr": dict(tied=True, rank=4, value_rank=4),
        "untrained": dict()}
NET_NAMES = {"untied": "разные слои", "tied": "общие слои", "tied_lr": "общие, ранг 4",
             "untrained": "K5: без обучения"}


def jac_task(a):
    net, seed = a
    q, d, T, L = 8, 32, 16, 4
    _, rng, ((X, _), _, (Xt, Ft)) = data("sum2", q, T, 400 + seed)
    psi = cm.sinusoid(T, d)
    p = cm.init(q, d, rng, layers=L, **NETS[net])
    if net != "untrained":
        p = cm.train(p, X, rng, psi=psi, layers=L, steps=STEPS, lr=LR)
    p = {k: v.astype(float) for k, v in p.items()}           # иначе ранг M и W_V точен лишь до 1e-7
    o = dict(net=net, seed=seed, R=score(predictor(p, psi, L), Xt, Ft) / score(unigram(X, q), Xt, Ft))
    n = T * d
    I, tri = np.eye(n), np.tril_indices(T)
    As = [cm.network_jacobians(p, x, psi, L) for x in Xt[:16]]           # 8 для подбора, 8 новых
    blk = lambda A: (A - I).reshape(T, d, T, d).transpose(0, 2, 1, 3)[tri]
    fam = np.concatenate([blk(A) for As_ in As[:8] for A in As_])
    fam = fam[rng.permutation(len(fam))[:1500]]
    # семейство 1: блоки «выход последней позиции по её входу», I + B
    last = np.array([(A - I)[-d:, -d:] for As_ in As for A in As_])
    rot = lambda F: np.array([orth(rng, d, d) @ B @ orth(rng, d, d) for B in F])
    err = lambda F, r: fit_shared_subspace(F, r, subtract_identity=False, max_iter=100).rel_error
    o["last"] = [err(last, r) for r in JR]
    o["last_null"] = [err(rot(last), r) for r in JR]
    o["last_svd"] = [float(np.linalg.norm(last - independent_svd(last, r)) / np.linalg.norm(last)) for r in JR]
    # семейство 2: полные операторы Td x Td, базисы I (x) U, I (x) V, проверка на новых контекстах
    P = [np.linalg.multi_dot(A[::-1]) for A in As[8:]]
    nP = [spec_norm(x) for x in P]
    o["trivial"] = float(np.median([spec_norm(x - I) / m for x, m in zip(P, nP)]))
    o["comp"], o["violations"], o["bound"], o["coh"] = [], 0, [], []
    bases = [(r, *(lambda f: (f.U, f.V))(fit_shared_subspace(fam, r, subtract_identity=False, max_iter=100)))
             for r in JR]
    if net == "tied_lr":                                     # базисы из весов, без подбора (теорема 7)
        bases.append(("exact", np.linalg.qr(p["R"][0].astype(float))[0],
                      np.linalg.qr(np.hstack([p["Lt"][0].T, p["U"][0], p["V"][0]]).astype(float))[0]))
    for r, Uo, Vo in bases:
        U, V = np.kron(np.eye(T), Uo), np.kron(np.eye(T), Vo)
        G, es, bd, co = V.T @ U, [], [], []
        for c, (A, Pm, m) in enumerate(zip(As[8:], P, nP)):
            Cs = [U.T @ (B - I) @ V for B in A]
            D = np.zeros((U.shape[1], V.shape[1]))
            for C in Cs:
                D = circ(C, D, G)
            X_ = spec_norm(Pm - I - U @ D @ V.T)
            es.append(X_ / m)
            if c >= 3:                                       # оценка дорогая: 3 контекста из 8
                continue
            Ms = [I + U @ C @ V.T for C in Cs]
            Es = [B - M for B, M in zip(A, Ms)]
            K = max(spec_norm(np.linalg.multi_dot(Ms[i:j][::-1]) if j - i > 1 else Ms[i])
                    for i in range(L) for j in range(i + 1, L + 1))
            b = K * (np.prod([1 + K * spec_norm(E) for E in Es]) - 1)
            o["violations"] += int(X_ > b * (1 + 1e-9) + 1e-9)
            bd.append(b / max(X_, 1e-300))
            co.append(np.linalg.norm(sum(Es)) / max(np.sqrt(sum(np.sum(E**2) for E in Es)), 1e-300))
        if r == "exact":
            o["exact"] = float(max(es))
        else:
            o["comp"].append(float(np.median(es)))
            o["bound"].append(float(np.median(bd)))
            o["coh"].append(float(np.median(co)))
    # спектр, ненормальность, некоммутативность, геометрия G
    f8 = bases[JR.index(8)]
    o["sigma_min_G"] = float(np.linalg.svd(f8[2].T @ f8[1], compute_uv=False)[-1])
    st = dict(rho=[], norm=[], henrici=[], comm=[], comm_null=[], rhoP=[], normP=nP)
    for A, Pm in zip(As[8:], P):
        # блочно-нижнетреугольная: спектр — объединение спектров диагональных блоков
        rb = lambda M: max(np.abs(np.linalg.eigvals(M[i*d:i*d+d, i*d:i*d+d])).max() for i in range(T))
        st["rho"] += [rb(B) for B in A]
        st["norm"] += [spec_norm(B) for B in A]
        st["rhoP"].append(rb(Pm))
        N = A - I
        st["henrici"] += [np.linalg.norm(B @ B.T - B.T @ B) / np.linalg.norm(B)**2 for B in N]
        com = lambda F, H: np.linalg.norm(F @ H - H @ F) / (np.linalg.norm(F) * np.linalg.norm(H))
        st["comm"] += [com(N[i], N[i + 1]) for i in range(L - 1)]
        t = np.kron(np.eye(T), orth(rng, d, d))
        st["comm_null"] += [com(N[i], t @ N[i + 1] @ t.T) for i in range(L - 1)]
    o["stats"] = {k: [float(np.median(v)), float(np.max(v))] for k, v in st.items()}
    return o


def jacobian():
    res = pmap(jac_task, itertools.product(NETS, range(3)))
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.4), sharex=True)
    for j, net in enumerate(NETS):
        v = [x for x in res if x["net"] == net]
        for key, c, lab in (("last", BLUE, "общие U, V"), ("last_null", ORANGE, "контроль: повороты"),
                            ("last_svd", AQUA, "отдельное SVD")):
            y = np.array([x[key] for x in v])
            ax[0, j].plot(JR, np.median(y, 0), "-o", ms=5, color=c, label=lab)
            ax[0, j].fill_between(JR, y.min(0), y.max(0), color=c, alpha=0.15, lw=0)
        ax[0, j].set(ylim=(0, 1.03), title=f"{NET_NAMES[net]}: R = {np.median([x['R'] for x in v]):.2f}")
        y = np.array([x["comp"] for x in v])
        ax[1, j].semilogy(JR, np.median(y, 0), "-o", ms=5, color=BLUE, label="композиция 4 слоёв")
        ax[1, j].fill_between(JR, y.min(0), y.max(0), color=BLUE, alpha=0.15, lw=0)
        ax[1, j].axhline(np.median([x["trivial"] for x in v]), color=MUTED, lw=1, label="P ≈ I")
        ax[1, j].axhline(1e-2, color=INK, lw=1, ls=":", label="порог 10⁻²")
        ax[1, j].set(xlabel="ранг r на позицию (из 32)", ylim=(1e-8, 3))
    ax[0, 0].set_ylabel("ошибка семейства якобианов")
    ax[1, 0].set_ylabel("отн. ошибка композиции")
    ax[0, 0].legend(fontsize=8.5)
    ax[1, 0].legend(fontsize=8.5, loc="lower left")
    save("d5_jacobian", fig, res)


# --- после просмотра: не в недообучении ли дело ---------------------------------------------

def longer_task(a):
    kind, T, steps, seed = a
    q, d = 16, 32
    _, rng, ((X, _), _, (Xt, Ft)) = data(kind, q, T, 500 + seed)
    psi = None if kind == "m1" else cm.sinusoid(T, d)
    p = cm.train(cm.init(q, d, rng), X, rng, psi=psi, steps=steps, lr=LR)
    base = score(unigram(X, q), Xt, Ft)
    return dict(kind=kind, T=T, steps=steps, seed=seed, R=score(predictor(p, psi), Xt, Ft) / base,
                mtd=score(src.mtd(X, q)[0], Xt, Ft) / base,
                markov1=score(src.markov(X, q, 1, 0.1)[0], Xt, Ft) / base)


def longer():
    tasks = [(k, T, s, z) for s in (2400, 600) for k, T in (("m1", 64), ("lag2", 32), ("pdfa", 32))
             for z in range(3)]
    rows = pmap(longer_task, tasks)
    with open("results/d7_longer.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    for k, s in itertools.product(("m1", "lag2", "pdfa"), (600, 2400)):
        v = [x for x in rows if x["kind"] == k and x["steps"] == s]
        print(k, s, {m: [round(x[m], 4) for x in v] for m in ("R", "mtd", "markov1")})


# --- разные слои с общими базисами (PROTOCOL_SHARED.md) ---------------------------------------

BASES = ("U", "V", "R", "Lt")
LR4 = dict(rank=4, value_rank=4)
SV = {"untied": {}, "tied": dict(tied=True), "tied_lr": dict(tied=True, **LR4),
      **{f"separate{r}": dict(rank=r, value_rank=r) for r in (1, 2, 4, 8)},
      **{f"shared{r}": dict(rank=r, value_rank=r, shared=True) for r in (2, 4, 8)},
      "frozen4": dict(shared=True, **LR4), "time4": dict(shared=True, **LR4),
      "untied_long": {}, "shared4_long": dict(shared=True, **LR4)}


def shared_task(a):
    kind, var, seed = a
    q, d, T, L = 8, 32, 16, 4
    _, rng, ((X, _), _, (Xt, Ft)) = data(kind, q, T, 600 + seed)
    base, psi = score(unigram(X, q), Xt, Ft), cm.sinusoid(T, d)
    if var == "time4":
        X = np.take_along_axis(X, np.argsort(rng.random(X.shape), 1), 1)
    p = cm.init(q, d, rng, layers=L, **SV[var])
    p = cm.train(p, X, rng, psi=psi, layers=L, steps=STEPS * (3 if "long" in var else 1), lr=LR,
                 freeze=BASES if var == "frozen4" else ())
    p = {k: v.astype(float) for k, v in p.items()}
    ev = lambda P: score(predictor(P, psi, L), Xt, Ft) / base
    o = dict(kind=kind, var=var, seed=seed, R=ev(p),
             params=int(sum(p[k].size for k in p if k not in ("phi", "W"))))
    if var == "separate4":                                   # SK1
        M, Wv = cm.matrices(p)
        fm, fw = (fit_shared_subspace(A, 4, subtract_identity=False, restarts=3) for A in (M, Wv))
        o["R_posthoc"] = ev(dict(phi=p["phi"], W=p["W"], M=fm.U @ fm.C @ fm.V.T, Wv=fw.U @ fw.C @ fw.V.T))
        o["err_posthoc"] = [fm.rel_error, fw.rel_error]
    if var in ("shared2", "shared4", "shared8", "separate4"):
        # базисы из весов: образ — span R, коядро — span [L, U, V] по всем слоям
        cat = lambda *n: np.hstack([B for k in n for B in p[k]])
        Uo = svd_basis(cat("R"))
        Vo = svd_basis(np.hstack([cat("U", "V"), np.vstack(list(p["Lt"])).T]))
        U, V, n = np.kron(np.eye(T), Uo), np.kron(np.eye(T), Vo), T * d
        o["dims"], o["exact"], o["normP"] = [Uo.shape[1], Vo.shape[1]], 0.0, []
        for x in Xt[:4]:
            A = cm.network_jacobians(p, x, psi, L)
            P, D, G = np.linalg.multi_dot(A[::-1]), np.zeros((U.shape[1], V.shape[1])), V.T @ U
            for B in A - np.eye(n):
                D = circ(U.T @ B @ V, D, G)
            o["exact"] = max(o["exact"], spec_norm(P - np.eye(n) - U @ D @ V.T) / spec_norm(P))
            o["normP"].append(spec_norm(P))
    return o


def svd_basis(A):
    Q, s, _ = np.linalg.svd(A, full_matrices=False)
    return Q[:, s > 1e-10 * s[0]]


def shared():
    tasks = [(k, v, s) for v in sorted(SV, key=lambda v: "long" not in v) for k in ("sum2", "pdfa")
             for s in range(6)]
    plot_shared(pmap(shared_task, tasks))


def plot_shared(rows):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.7))
    for a, k in zip(ax, ("sum2", "pdfa")):
        g = lambda v, key="R": np.array([x[key] for x in rows if x["kind"] == k and x["var"] == v])
        for pre, rs, c, lab in (("shared", (2, 4, 8), BLUE, "разные ядра, общие базисы"),
                                ("separate", (1, 2, 4, 8), AQUA, "у каждого слоя свои базисы")):
            ys = [g(f"{pre}{r}") for r in rs]
            xs = [g(f"{pre}{r}", "params")[0] for r in rs]
            med = np.array([np.median(y) for y in ys])
            a.errorbar(xs, med, [med - [y.min() for y in ys], [y.max() for y in ys] - med], fmt="-o",
                       ms=6, color=c, elinewidth=1, label=lab)
            for r, x, y in zip(rs, xs, med):
                a.annotate(f"r={r}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8, color=MUTED)
        for v, c, mk, lab in (("tied_lr", ORANGE, "D", "одинаковые слои, ранг 4"), ("tied", ORANGE, "s", "одинаковые слои, полные"),
                              ("untied", INK, "s", "разные слои, полные")):
            y = g(v)
            m = np.median(y)
            a.errorbar(g(v, "params")[0], m, [[m - y.min()], [y.max() - m]], fmt=mk, ms=7, color=c,
                       elinewidth=1, label=lab)
        a.set(xscale="log", yscale="log", xlabel="параметров на M и W_V", title=NAMES[k], ylim=(0.1, 1.0))
        a.set_xticks([300, 600, 1200, 2400, 4800, 9600], [300, 600, 1200, 2400, 4800, 9600])
        a.set_yticks([0.1, 0.2, 0.3, 0.5, 1], [0.1, 0.2, 0.3, 0.5, 1])
        a.minorticks_off()
    ax[0].set_ylabel("R (медиана и размах, 6 зёрен)")
    ax[0].legend(fontsize=8, loc="lower left")
    save("d8_shared", fig, rows)
    out = {}
    for k in ("sum2", "pdfa"):
        g = lambda v, key="R": np.array([x[key] for x in rows if x["kind"] == k and x["var"] == v])
        pair = lambda a, b: dict(ratio=float(np.median(a / b)), range=[float((a / b).min()), float((a / b).max())],
                                 better=int(np.sum(a < b)))
        out[k] = {"R": {v: [float(f(g(v))) for f in (np.median, np.min, np.max)] + [int(g(v, "params")[0])] for v in SV},
                  "S1": pair(g("shared4"), g("untied")), "S1_r8": pair(g("shared8"), g("untied")),
                  "S1_long": pair(g("shared4_long"), g("untied_long")),
                  "S2": pair(g("shared4"), g("tied_lr")), "S3": pair(g("shared4"), g("separate1")),
                  "S3_r8_vs_sep2": pair(g("shared8"), g("separate2")),
                  "sep4_vs_untied": pair(g("separate4"), g("untied")),
                  "S4": {v: [float(g(v, "exact").max()), g(v, "dims")[0].tolist()] for v in ("shared2", "shared4", "shared8", "separate4")},
                  "SK1": [float(np.median(g("separate4"))), float(np.median(g("separate4", "R_posthoc"))),
                          np.median(g("separate4", "err_posthoc"), 0).tolist()],
                  "SK2_frozen": pair(g("frozen4"), g("shared4"))}
    with open("results/d9_shared_verdict.json", "w") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out.items():
        for a, b in v.items():
            print(k, a, json.dumps(b))


# --- общие базисы + собственная добавка (PROTOCOL_OWN.md) --------------------------------------

S4 = dict(shared=True, **LR4)
OV = {"untied": {}, "separate2": dict(rank=2, value_rank=2), "separate4": LR4,
      "shared4": S4, "shared8": dict(shared=True, rank=8, value_rank=8),
      "own1": dict(own=1, **S4), "own2": dict(own=2, **S4), "own1_time": dict(own=1, **S4),
      **{f"own1_wd{w}": dict(own=1, **S4) for w in (1, 3, 10, 30)}}
SCALES = (1.0, 0.3, 0.1, 0.03, 0.01)


def layer_bases(p, own):
    """Базисы образа и коядра всех якобианов слоёв (теорема 7); own — с добавками слоёв."""
    cat = lambda *n: [B for k in n for B in p[k]]
    rows_ = lambda n: [B.T for B in p[n]]
    out, inp = cat("R"), cat("U", "V") + rows_("Lt")
    if own and "P" in p:
        out, inp = out + cat("A"), inp + cat("P") + rows_("N") + rows_("B")
    return svd_basis(np.hstack(out)), svd_basis(np.hstack(inp))


def reduction(p, xs, psi, L, own, bound=0):
    """Относительные ошибки композиции после проекции на базисы; bound — на скольких
    последовательностях проверить верхнюю оценку из COMPOSITION.md."""
    Uo, Vo = layer_bases(p, own)
    T, d = psi.shape
    U, V, I = np.kron(np.eye(T), Uo), np.kron(np.eye(T), Vo), np.eye(T * d)
    G, errs, triv, viol, eps = V.T @ U, [], [], 0, []
    for c, x in enumerate(xs):
        A = cm.network_jacobians(p, x, psi, L)
        P, D = np.linalg.multi_dot(A[::-1]), np.zeros((U.shape[1], V.shape[1]))
        Cs = [U.T @ (B - I) @ V for B in A]
        for C in Cs:
            D = circ(C, D, G)
        X_, m = spec_norm(P - I - U @ D @ V.T), spec_norm(P)
        errs.append(X_ / m)
        triv.append(spec_norm(P - I) / m)
        if c < bound:
            Ms = [I + U @ C @ V.T for C in Cs]
            e = [spec_norm(B - M) for B, M in zip(A, Ms)]
            K = max(spec_norm(np.linalg.multi_dot(Ms[i:j][::-1]) if j - i > 1 else Ms[i])
                    for i in range(L) for j in range(i + 1, L + 1))
            viol += int(X_ > K * (np.prod(1 + K * np.array(e)) - 1) * (1 + 1e-9) + 1e-9)
            eps.append(float(np.mean([a / spec_norm(B - I) for a, B in zip(e, A)])))
    return dict(dims=[Uo.shape[1], Vo.shape[1]], err=float(np.median(errs)), max=float(max(errs)),
                trivial=float(np.median(triv)), violations=viol, eps=eps)


def own_task(a):
    kind, var, seed = a
    q, d, T, L = 8, 32, 16, 4
    _, rng, ((X, _), _, (Xt, Ft)) = data(kind, q, T, 800 + seed)
    base, psi = score(unigram(X, q), Xt, Ft), cm.sinusoid(T, d)
    if var == "own1_time":
        X = np.take_along_axis(X, np.argsort(rng.random(X.shape), 1), 1)
    w = float(var.split("wd")[1]) if "wd" in var else 0
    p = cm.train(cm.init(q, d, rng, layers=L, **OV[var]), X, rng, psi=psi, layers=L, steps=STEPS,
                 lr=LR, decay=dict.fromkeys("PNAB", w) if w else None)
    p = {k: v.astype(float) for k, v in p.items()}
    ev = lambda P: score(predictor(P, psi, L), Xt, Ft) / base
    o = dict(kind=kind, var=var, seed=seed, R=ev(p),
             params=int(sum(p[k].size for k in p if k not in ("phi", "W"))))
    if var in ("shared4", "shared8", "separate2") or "own" in var and "time" not in var:
        o["full"] = reduction(p, Xt[:2], psi, L, True)
    if "P" in p and "time" not in var:
        o["proj"] = reduction(p, Xt[:4], psi, L, False, bound=1)
        cut = {k: v for k, v in p.items() if k not in "PNAB"}
        o["R_cut"] = ev(cut)
        nm = [np.linalg.norm(x) for x in (p["P"] @ p["N"], p["A"] @ p["B"], *cm.matrices(cut))]
        o["size"] = [float(nm[0] / nm[2]), float(nm[1] / nm[3])]
        if var == "own1" and seed < 3:
            o["scaled"] = [reduction({**p, "N": t * p["N"], "B": t * p["B"]}, Xt[:2], psi, L, False)["err"]
                           for t in SCALES]
    return o


def own():
    plot_own(pmap(own_task, [(k, v, s) for v in OV for k in ("sum2", "gen2") for s in range(6)]))


def plot_own(rows):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.7))
    get = lambda k, v, f: np.array([f(x) for x in rows if x["kind"] == k and x["var"] == v])
    R = lambda k, v: get(k, v, lambda x: x["R"])
    wd = ["own1", *[f"own1_wd{w}" for w in (1, 3, 10, 30)]]
    show = (("shared4", BLUE, "общие\nr=4\n4 × 12"), ("shared8", BLUE, "общие\nr=8\n8 × 24"),
            ("own1", VIOLET, "общие\n4 + 1\n8 × 24"), ("separate2", AQUA, "свои\nr=2\n8 × 24"),
            ("own2", VIOLET, "общие\n4 + 2\n12 × 32"), ("separate4", AQUA, "свои\nr=4\n16 × 32"), ("untied", INK, "полные"))
    for j, (k, mk) in enumerate((("sum2", "o"), ("gen2", "s"))):
        for i, (v, c, _) in enumerate(show):
            y, x0 = R(k, v), i + (j - 0.5) * 0.36
            ax[0].plot([x0] * len(y), y, mk, ms=4, color=c, alpha=0.45, mew=0)
            ax[0].plot([x0 - 0.14, x0 + 0.14], [np.median(y)] * 2, color=c, lw=2.5)
        ax[0].plot([], [], mk, color=MUTED, ms=5, label=NAMES[k])
        e = [np.median(get(k, v, lambda x: x["proj"]["err"])) for v in wd]
        ax[1].semilogx(e, [np.median(R(k, v)) for v in wd], "-" + mk, ms=6, color=(BLUE, ORANGE)[j], label=NAMES[k])
        ax[1].axhline(np.median(R(k, "shared4")), color=(BLUE, ORANGE)[j], lw=1, ls=":")
        s = np.array([x["scaled"] for x in rows if x["kind"] == k and "scaled" in x])
        ax[2].loglog(SCALES, np.median(s, 0), "-" + mk, ms=6, color=(BLUE, ORANGE)[j], label=NAMES[k])
    ax[0].set_xticks(range(len(show)), [x[2] for x in show], fontsize=8)
    ax[0].grid(axis="x", visible=False)
    ax[0].set(yscale="log", ylabel="R", title="Качество и размер точной редукции")
    ax[0].set_yticks([0.2, 0.3, 0.5, 0.7, 1], [0.2, 0.3, 0.5, 0.7, 1])
    ax[0].minorticks_off()
    ax[1].axvline(1e-2, color=INK, lw=1, ls=":")
    ax[1].set(xlabel="ошибка композиции при редукции 4 × 12", ylabel="R (медиана)",
              title="Штраф на добавку: точность против качества")
    ax[2].plot(SCALES, np.array(SCALES) * 0.5, ":", color=INK, lw=1.2, label="наклон 1")
    ax[2].set(xlabel="множитель добавки t (после обучения)", ylabel="ошибка композиции",
              title="Ошибка редукции пропорциональна добавке")
    for a in ax:
        a.legend(fontsize=8.5)
    save("d10_own", fig, rows)
    out = {}
    for k in ("sum2", "gen2"):
        def pair(a, b):
            q = R(k, a) / R(k, b)
            return dict(ratio=float(np.median(q)), range=[float(q.min()), float(q.max())], better=int(np.sum(q < 1)))
        s = np.array([x["scaled"] for x in rows if x["kind"] == k and "scaled" in x])
        md = lambda v, f: np.median(get(k, v, f), 0).tolist()
        out[k] = {"R": {v: [float(f(R(k, v))) for f in (np.median, np.min, np.max)] + md(v, lambda x: [x["params"]]) for v in OV},
                  "D1": pair("own1", "shared4"), "D2": pair("own1", "untied"), "D2_own2": pair("own2", "untied"),
                  "D3_vs_shared8": pair("own1", "shared8"), "D3_vs_separate2": pair("own1", "separate2"),
                  "D4": {v: dict(err=md(v, lambda x: x["proj"]["err"]), trivial=md(v, lambda x: x["proj"]["trivial"]),
                                 R_vs_shared4=pair(v, "shared4"), R_cut=md(v, lambda x: x["R_cut"]), size=md(v, lambda x: x["size"]),
                                 eps=md(v, lambda x: x["proj"]["eps"])) for v in (*wd, "own2")},
                  "D5_slope": [float(np.polyfit(np.log(SCALES[2:]), np.log(y[2:]), 1)[0]) for y in s], "scaled": s.tolist(),
                  "violations": int(sum(x["proj"]["violations"] for x in rows if x["kind"] == k and "proj" in x)),
                  "exact": {v: [max(x["full"]["max"] for x in rows if x["kind"] == k and x["var"] == v),
                                next(x["full"]["dims"] for x in rows if x["var"] == v and "full" in x)]
                            for v in ("shared4", "shared8", "separate2", "own1", "own2")}}
    with open("results/d11_own_verdict.json", "w") as fh:
        json.dump(out, fh, indent=1)


# --- сводка ---------------------------------------------------------------------------------

def verdict():
    load = lambda n: json.load(open(f"results/{n}.json"))
    c = cells(load("d1_grid"))
    of = lambda k: [x for key, x in c.items() if key[0] == k]
    R = lambda k, m: np.array([x[m]["kl"] / x["markov0"]["kl"] for x in of(k)])
    out = {"median_R": {k: {m: float(np.median(R(k, m))) for m in ("att", "att+pos", "markov1", "markov2",
                                                                    "mtd", "hmm4" , "hmmq")} for k in src.KINDS}}
    out["G1"] = [float(np.mean(R("m1", "att") <= 0.05)), float(R("m1", "att").max())]
    out["G2"] = [float(np.mean(R("lag2", "att") >= 0.5)),
                 float(np.mean(R("lag2", "att+pos") <= 0.5 * R("lag2", "att")))]
    out["G3"] = [float(np.mean(R("sum2", "att+pos") >= 0.5)), float(R("sum2", "att+pos").min())]
    out["G4"] = {}
    for k in src.KINDS:
        pr = [best_pair(x) for x in of(k)]
        q = np.array([a["kl"] / b["kl"] for a, b in pr])
        names = [b["model"] for _, b in pr]
        out["G4"][k] = dict(win=float(np.mean(q <= 0.8)), lose=float(np.mean(q >= 1.25)),
                            median_ratio=float(np.median(q)), range=[float(q.min()), float(q.max())],
                            rival={n: names.count(n) for n in set(names)})
    out["ref_cell"] = {k: {m: [float(np.median(v)), float(min(v)), float(max(v))] for m in ("att", "att+pos", "markov1", "markov2", "mtd", "hmmq")
                           for v in [[x[m]["kl"] / x["markov0"]["kl"] for key, x in c.items()
                                      if key[:4] == (k, 16, 32, 32)]]} for k in src.KINDS[1:]}
    r = load("d2_rank")["rows"]
    out["G5"] = {k: {how: {str(x): float(np.median([y["kl"] / y["base"] for y in r if y["kind"] == k and y["how"] == how
                                                    and y["rank"] == x])) for x in (*RANKS, "full")
                           if how == "trained" or x != "full"} for how in ("trained", "truncated")}
                 for k in ("m1", "lag2", "pdfa")}
    o = load("d3_order")
    out["order_R"] = {k: {v: [float(f([x["R"] for x in o if x["kind"] == k and x["var"] == v])) for f in (np.median, min, max)]
                          for v in VARIANTS} for k in ("lag2", "sum2")}
    s = [x for x in o if x["var"] == "none"]
    out["G6"] = dict(violations=sum(x["kl3"] < x["bound3"] - 1e-9 for x in s), cases=len(s),
                     ratio=[float(f([x["kl3"] / x["bound3"] for x in s])) for f in (min, np.median, max)],
                     pos_below_bound=[sum(x["kl3"] < x["bound3"] for x in o if x["var"] == "sin" and x["kind"] == k) for k in ("lag2", "sum2")])
    f = load("d4_family")
    out["G7"] = {k: {str(rr): {key: float(np.median([x[key] for x in f if x["kind"] == k and x["r"] == rr]))
                               for key in ("err", "null", "null_span", "span_share", "svd", "R_shared", "R_svd", "R_full", "R_zero")} for rr in FR} for k in ("m1", "lag2")}
    j = load("d5_jacobian")
    out["G8"] = {}
    for net in NETS:
        v = [x for x in j if x["net"] == net]
        m = lambda key: np.median([x[key] for x in v], 0).tolist()
        out["G8"][net] = {key: m(key) for key in ("R", "last", "last_null", "last_svd", "comp", "trivial", "bound", "coh", "sigma_min_G")}
        out["G8"][net].update(violations=sum(x["violations"] for x in v),
                              stats={a: np.median([x["stats"][a] for x in v], 0).tolist() for a in v[0]["stats"]})
        if net == "tied_lr":
            out["G8"][net]["exact"] = max(x["exact"] for x in v)
    with open("results/d6_verdict.json", "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    for k, v in out.items():
        print(k)
        for a, b in (v.items() if isinstance(v, dict) else [("", v)]):
            print("  ", a, json.dumps(b, ensure_ascii=False))


if __name__ == "__main__":
    for key in sys.argv[1:]:
        t0 = time.time()
        globals()[key]()
        print(f"[{key}] {time.time() - t0:.0f} с", flush=True)
