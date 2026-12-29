"""Эксперименты к SEQUENCE_ALGEBRA.md по протоколу PROTOCOL_SEQUENCE.md.
Запуск: OPENBLAS_NUM_THREADS=1 python seq_experiments.py [single forms length causal verdict]"""
import json
import sys
import time

import numpy as np

import seq_algebra as sa
import sources as src
from comp_experiments import pmap
from composition import circ, spec_norm
from experiments import AQUA, BLUE, INK, MUTED, ORANGE, plt, save
from markov_experiments import unigram

Q, D, T, L, SEEDS = 8, 32, 16, 4, 8
LRS = (5e-3, 2e-2, 4e-2)
LONG = (32, 64)
SPLIT = (1024, 256, 256)
FORMS = ("full", "one", "shared", "random")
TASKS = ("sum2", "gen2")
VIOLET = "#6a4ce2"


def data(kind, seed):
    rng = np.random.default_rng([84, (src.KINDS + src.EXTRA).index(kind), seed])
    s = src.Source(kind, Q, rng)
    out = [s.sample(n, T, rng) for n in SPLIT]
    return rng, out, {t: s.sample(256, t, rng) for t in LONG}


def kl_ratio(P, X, F, base, start=1):
    """R по позициям start..: KL модели / KL униграммы."""
    k = lambda G: src.kl(F, G)[:, start:].mean()
    return float(k(P) / k(base(X)))


def nll(P, X):
    return float(-np.log(np.take_along_axis(P[:, :-1], X[:, 1:, None], 2)).mean())


def fit(X, Xv, seed, *, layers, form="full", pos="fade", lrs=LRS, prefix=False, rank=8):
    """Шаг обучения выбирается по проверочной выборке."""
    best = None
    for lr in lrs:
        rng = np.random.default_rng([85, seed])
        p = sa.train(sa.init(Q, D, rng, layers=layers, form=form, pos=pos, rank=rank), X, rng, layers=layers, pos=pos,
                     lr=lr, freeze=sa.frozen(form), prefix=prefix)
        v = nll(sa.predict(p, Xv, layers=layers, pos=pos, prefix=prefix), Xv)
        if best is None or v < best[1]:
            best = (p, v, lr)
    return best


# --- якобианы обученной сети ----------------------------------------------------------------

def lag_energy(p, x, pos):
    """Доля лага 1 в энергии взаимодействия: Q (P - I) по блокам с лагом >= 1.
    Остаточная единица исключена: она стоит только на лаге 0 и к взаимодействию не относится."""
    A, _ = sa.network_jacobians(p, x, layers=L, pos=pos)
    P = (np.linalg.multi_dot(A[::-1]) - np.eye(T * D)).reshape(T, D, T, D)
    E = np.linalg.norm(np.einsum("ka,iajb->ikjb", p["Q"].astype(float), P), axis=(1, 3)) ** 2
    lag = np.subtract.outer(np.arange(T), np.arange(T))
    return float(E[lag == 1].sum() / E[lag >= 1].sum())


def reduction_error(p, x, pos):
    """Ошибка точной редукции композиции по общим базисам (теорема 7 + рекуррентность)."""
    A, _ = sa.network_jacobians(p, x, layers=L, pos=pos)
    orth = lambda Y: np.linalg.qr(Y.astype(float))[0]
    Uo, Vo = orth(p["R"][0]), orth(np.hstack([p["Lt"][0].T, p["U"][0], p["V"][0]]))
    U, V, I = np.kron(np.eye(T), Uo), np.kron(np.eye(T), Vo), np.eye(T * D)
    G, Dm = V.T @ U, np.zeros((U.shape[1], V.shape[1]))
    for B in A - I:
        Dm = circ(U.T @ B @ V, Dm, G)
    P = np.linalg.multi_dot(A[::-1])
    return float(spec_norm(P - I - U @ Dm @ V.T) / spec_norm(P)), [Uo.shape[1], Vo.shape[1]]


# --- E1: один оператор ------------------------------------------------------------------------

def single_task(a):
    kind, layers, seed = a
    _, ((X, _), (Xv, _), (Xt, Ft)), _ = data(kind, seed)
    p, _, lr = fit(X, Xv, seed, layers=layers)
    return dict(kind=kind, layers=layers, seed=seed, lr=lr,
                R=kl_ratio(sa.predict(p, Xt, layers=layers), Xt, Ft, unigram(X, Q)))


def single():
    dump("q1_single", pmap(single_task, [(k, 1, s) for k in ("lag2", "sum2") for s in range(SEEDS)]))


# --- E2 + E3: формы весов и якобианы ----------------------------------------------------------------

def forms_task(a):
    kind, form, pos, seed = a
    rng, ((X, _), (Xv, _), (Xt, Ft)), long = data(kind, seed)
    if form == "shuffled":                                   # контроль: порядок внутри обучающих разрушен
        X = np.take_along_axis(X, np.argsort(rng.random(X.shape), 1), 1)
    f = "full" if form == "shuffled" else form
    p, _, lr = fit(X, Xv, seed, layers=L, form=f, pos=pos)
    base = unigram(X, Q)
    o = dict(kind=kind, form=form, pos=pos, seed=seed, lr=lr, params=sa.block_params(p, f),
             R=kl_ratio(sa.predict(p, Xt, layers=L, pos=pos), Xt, Ft, base))
    o["far"] = {t: kl_ratio(sa.predict(p, Xl, layers=L, pos=pos), Xl, Fl, base, start=T)
                for t, (Xl, Fl) in long.items()}
    if form in ("shared", "random") and pos == "fade":
        e = [reduction_error(p, x, pos) for x in Xt[:2]]
        o["reduction"] = [max(x[0] for x in e), e[0][1]]
    if form in FORMS and pos == "fade":
        o["lag01"] = float(np.median([lag_energy(p, x, pos) for x in Xt[:2]]))
        if form == "full":                                   # контроль K3: необученная сеть
            q = sa.init(Q, D, np.random.default_rng([85, seed]), layers=L)
            o["lag01_untrained"] = float(np.median([lag_energy(q, x, pos) for x in Xt[:2]]))
    if "g" in p:
        o["gamma"] = (p["g"].ravel().astype(float) ** 2).tolist()
    return o


def forms():
    dump("q2_forms", pmap(forms_task, [(k, f, "fade", s) for f in FORMS for k in TASKS for s in range(SEEDS)]))


def length():
    todo = [(k, "full", pos, s) for pos in ("rel", "abs") for k in TASKS for s in range(SEEDS)]
    todo += [("sum2", "shuffled", "fade", s) for s in range(SEEDS)]
    dump("q3_length", pmap(forms_task, todo))


# --- E5: цена причинного ограничения ------------------------------------------------------------------

def causal_task(a):
    kind, prefix, seed = a
    _, ((X, _), (Xv, _), (Xt, Ft)), _ = data(kind, seed)
    t0 = time.process_time()
    p, _, _ = fit(X, Xv, seed, layers=L, lrs=(2e-2,), prefix=prefix)
    return dict(kind=kind, prefix=prefix, seed=seed, time=time.process_time() - t0,
                R=kl_ratio(sa.predict(p, Xt, layers=L, prefix=prefix), Xt, Ft, unigram(X, Q)))


def causal():
    dump("q4_causal", pmap(causal_task, [(k, pr, s) for pr in (True, False) for k in TASKS for s in range(4)]))


# --- E6: почему случайные базисы не хуже обученных ---------------------------------------------------

RANK_JOBS = [(k, f, pos, r, s) for r in (4, 8) for pos in ("fade", "abs") for f in ("shared", "random")
             for k in TASKS for s in range(SEEDS) if not (r == 8 and pos == "fade")]


def rank_task(a):
    kind, form, pos, rank, seed = a
    _, ((X, _), (Xv, _), (Xt, Ft)), _ = data(kind, seed)
    p, _, lr = fit(X, Xv, seed, layers=L, form=form, pos=pos, rank=rank)
    return dict(kind=kind, form=form, pos=pos, rank=rank, seed=seed, lr=lr,
                R=kl_ratio(sa.predict(p, Xt, layers=L, pos=pos), Xt, Ft, unigram(X, Q)))


def rank(part=None):
    todo = RANK_JOBS if part is None else RANK_JOBS[int(part)::3]
    dump("q6_rank" + ("" if part is None else f"_{part}"), pmap(rank_task, todo))


def transport_task(a):
    """Обученная сеть с общими базисами переносится на случайные базисы формы random того же зерна."""
    kind, seed, rank = (*a, 8)[:3]
    _, ((X, _), (Xv, _), (Xt, _)), _ = data(kind, seed)
    p, _, _ = fit(X, Xv, seed, layers=L, form="shared", rank=rank)
    r = sa.init(Q, D, np.random.default_rng([85, seed]), layers=L, form="random", rank=rank)
    p64 = {k: v.astype(float) for k, v in p.items()}
    q, cond = sa.transport_to_bases(p64, *(r[k][0].astype(float) for k in ("U", "V", "R", "Lt")))
    diff = float(np.abs(sa.predict(q, Xt, layers=L) - sa.predict(p64, Xt, layers=L)).max())
    return dict(kind=kind, seed=seed, rank=rank, diff=diff, cond=cond)


def transport():
    dump("q6_transport", pmap(transport_task, [(k, s, r) for r in (4, 8) for k in TASKS for s in range(4)]))


def rank_verdict():
    """Сводка E6: части q6_rank_{0,1,2} (если есть) объединяются с E2 (ранг 8, спад)."""
    import os
    parts = [f"q6_rank_{i}" for i in range(3) if os.path.exists(f"results/q6_rank_{i}.json")]
    if parts:
        rows = sum((read(x) for x in parts), [])
        rows += [dict(x, rank=8) for x in read("q2_forms") if x["form"] in ("shared", "random") and x["pos"] == "fade"]
        dump("q6_rank", [{k: x[k] for k in ("kind", "form", "pos", "rank", "seed", "lr", "R")} for x in rows])
        for x in parts:
            os.remove(f"results/{x}.json")
    rows, out = read("q6_rank"), {}
    for k in TASKS:
        for r in (4, 8):
            g = lambda f, pos: pick(rows, kind=k, form=f, pos=pos, rank=r)
            out[f"{k}/r{r}"] = dict(
                shared_fade=float(np.median(g("shared", "fade"))), random_fade=float(np.median(g("random", "fade"))),
                shared_abs=float(np.median(g("shared", "abs"))), random_abs=float(np.median(g("random", "abs"))),
                S1=ratio(g("random", "fade"), g("shared", "fade")), S2=ratio(g("random", "abs"), g("shared", "abs")),
                S3=ratio(g("random", "abs") / g("shared", "abs"), g("random", "fade") / g("shared", "fade")))
    T = read("q6_transport")
    c, df = np.array([x["cond"] for x in T]), np.array([x["diff"] for x in T])
    out["T1"] = dict(max_diff=float(df.max()), passed=int(np.sum(df <= 1e-8)), n=len(T), cond=stat(c),
                     corr_log=float(np.corrcoef(np.log(c), np.log(df))[0, 1]))
    with open("results/q6_verdict.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def rank_all():
    for i in range(3):
        rank(i)


# --- E7: старт случайных базисов из перенесённой сети -------------------------------------------------

WARM_SEEDS = range(8, 32)


def resume(p, X, Xv, seed, freeze, steps=600):
    """Продолжение обучения с точки p; шаг выбирается по проверочной выборке."""
    best = None
    for lr in LRS:
        q = sa.train({k: v.astype(np.float32) for k, v in p.items()}, X, np.random.default_rng([86, seed]),
                     layers=L, lr=lr, freeze=freeze, steps=steps)
        v = nll(sa.predict(q, Xv, layers=L), Xv)
        if best is None or v < best[1]:
            best = (q, v, lr)
    return best[0], best[2]


def warm_task(seed, kind="sum2", rank=4, steps=600):
    _, ((X, _), (Xv, _), (Xt, Ft)), _ = data(kind, seed)
    S, _, _ = fit(X, Xv, seed, layers=L, form="shared", rank=rank)
    Rn, _, _ = fit(X, Xv, seed, layers=L, form="random", rank=rank)
    p64 = {k: v.astype(float) for k, v in S.items()}
    W, cond = sa.transport_to_bases(p64, *(Rn[k][0].astype(float) for k in sa.BASES))
    scale = np.linalg.norm(p64["phi"]) / np.linalg.norm(W["phi"])     # G -> scale * G: норма Phi как до переноса
    W = {**W, "phi": W["phi"] * scale, "Q": W["Q"] / scale, "C": W["C"] / scale**2}
    start = {"S": S, "SF": S, "W": W, "R": Rn, "RU": Rn}
    out = {"S": S, "R": Rn, "W": {k: v.astype(np.float32) for k, v in W.items()}}
    lr = {}
    for k, p in start.items():
        out[k + "+"], lr[k + "+"] = resume(p, X, Xv, seed, () if k in ("S", "RU") else sa.BASES, steps)
    base, P = unigram(X, Q), {k: sa.predict(p, Xt, layers=L) for k, p in out.items()}
    return dict(seed=seed, cond=cond, lr=lr, R={k: kl_ratio(v, Xt, Ft, base) for k, v in P.items()},
                train={k: nll(sa.predict(p, X, layers=L), X) for k, p in out.items()},
                moved={k: float(src.kl(P["S"], P[k])[:, 1:].mean()) for k in ("S+", "SF+", "W", "W+")})


def warm():
    dump("q7_warm", pmap(warm_task, list(WARM_SEEDS)))


def sinus():
    """E8: режим abs на тех же новых зёрнах."""
    dump("q8_sinus", pmap(rank_task, [("sum2", f, "abs", 4, s) for f in ("shared", "random") for s in WARM_SEEDS]))


def sinus_verdict():
    A, F = read("q8_sinus"), read("q7_warm")
    ab = [pick(A, form=f) for f in ("random", "shared")]
    fd = [np.array([x["R"][k] for x in F]) for k in ("R", "S")]
    old = [x for x in read("q6_rank") if x["kind"] == "sum2" and x["rank"] == 4 and x["pos"] == "fade"]
    pool = np.concatenate([fd[0] / fd[1], pick(old, form="random") / pick(old, form="shared")])
    boot = np.median(np.random.default_rng(0).choice(pool, (10000, len(pool))), axis=1)
    out = dict(R_abs=dict(random=stat(ab[0]), shared=stat(ab[1])), A1=ratio(*ab),
               A2=ratio(ab[0] / ab[1], fd[0] / fd[1]),
               fade_pooled_32=stat(pool) | dict(ci95=np.quantile(boot, [.025, .975]).tolist(), above1=int(np.sum(pool > 1))))
    with open("results/q8_verdict.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def warm_plot():
    rows, A = read("q7_warm"), read("q8_sinus")
    g = lambda k: np.array([x["R"][k] for x in rows])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    jit = np.linspace(-0.13, 0.13, len(rows))
    sets = [("синусоида\nв состоянии", pick(A, form="random") / pick(A, form="shared"), ORANGE),
            ("лаг + спад", g("R") / g("S"), BLUE)]
    for i, (_, y, c) in enumerate(sets):
        ax[0].plot(i + jit, y, "o", ms=5, color=c, alpha=0.6, mew=0)
        ax[0].plot([i - 0.22, i + 0.22], [np.median(y)] * 2, color=INK, lw=2.5)
        ax[0].annotate(f"{np.median(y):.2f}", (i + 0.25, np.median(y)), va="center", color=INK)
    ax[0].axhline(1, color=MUTED, lw=1, ls="--")
    ax[0].set_xticks(range(2), [s[0] for s in sets])
    ax[0].set(xlim=(-0.5, 1.6), yscale="log", ylabel="R случайных / R обученных базисов",
              title="Разрыв с обычного старта, 24 новых зерна")
    ax[0].set_yticks([0.7, 1, 1.5, 2, 3], ["0.7", "1", "1.5", "2", "3"])
    names = [("S", "обученные\n600 шагов"), ("R", "случайные\n600 шагов"), ("S+", "обученные\n+600"),
             ("SF+", "обученные\nзаморозка\n+600"), ("W+", "перенос\nна случайные\n+600"),
             ("R+", "случайные\n+600"), ("RU+", "случайные\nразморозка\n+600")]
    for i, (k, _) in enumerate(names):
        c = BLUE if k in ("S", "S+", "SF+") else ORANGE if k == "W+" else AQUA
        ax[1].plot(i + jit, g(k), "o", ms=4, color=c, alpha=0.6, mew=0)
        ax[1].plot([i - 0.25, i + 0.25], [np.median(g(k))] * 2, color=INK, lw=2.5)
    ax[1].set_xticks(range(len(names)), [n for _, n in names], fontsize=8)
    ax[1].set(ylim=(0, None), ylabel="R (меньше — лучше)", title="Продолжение обучения, лаг + спад")
    for a in ax:
        a.grid(axis="x", visible=False)
        a.minorticks_off()
    save("q7_warm", fig, read("q7_warm"))


REP_JOBS = [(k, f, "fade", 8, s) for k in TASKS for f in ("full", "shared", "random") for s in WARM_SEEDS]


def replicate(part):
    dump(f"q9_rep_{part}", pmap(rank_task, REP_JOBS[int(part)::4]))


def replicate_verdict():
    import os
    parts = [f"q9_rep_{i}" for i in range(4)]
    if all(os.path.exists(f"results/{x}.json") for x in parts):
        dump("q9_rep", sum((read(x) for x in parts), []))
        for x in parts:
            os.remove(f"results/{x}.json")
    rows, out = read("q9_rep"), {}
    for k in TASKS:
        g = lambda f: pick(rows, kind=k, form=f)
        out[k] = {f: stat(g(f)) for f in ("full", "shared", "random")}
        out[k]["F2r_random_over_shared"] = ratio(g("random"), g("shared"))
        out[k]["F3r_shared_over_full"] = ratio(g("shared"), g("full"))
        out[k]["random_over_full"] = ratio(g("random"), g("full"))
    out["lr"] = {str(lr): sum(x["lr"] == lr for x in rows) for lr in LRS}
    with open("results/q9_verdict.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def warm_verdict():
    rows = read("q7_warm")
    g = lambda k: np.array([x["R"][k] for x in rows])
    t = lambda k: np.array([x["train"][k] for x in rows])
    out = {"R": {k: stat(g(k)) for k in rows[0]["R"]}, "train_nll": {k: stat(t(k)) for k in rows[0]["train"]},
           "moved": {k: stat([x["moved"][k] for x in rows]) for k in rows[0]["moved"]},
           "cond": stat([x["cond"] for x in rows])}
    for name, a, b in (("G0", "R", "S"), ("W1", "W+", "S"), ("W2", "W+", "R+"), ("W3", "W+", "S+"),
                       ("F", "SF+", "S+"), ("C", "W+", "SF+"), ("U", "RU+", "R+"), ("extra_R", "R+", "R"),
                       ("RU_over_S", "RU+", "S+"), ("extra_S", "S+", "S")):
        out[name] = ratio(g(a), g(b)) | {"pair": f"{a} / {b}"}
    with open("results/q7_verdict.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


# --- сводка ------------------------------------------------------------------------------------------

def dump(name, rows):
    with open(f"results/{name}.json", "w") as fh:
        json.dump(rows, fh, indent=1)


def read(name):
    with open(f"results/{name}.json") as fh:
        return json.load(fh)


def pick(rows, key="R", **sel):
    r = sorted((x for x in rows if all(x[k] == v for k, v in sel.items())), key=lambda x: x["seed"])
    return np.array([x[key] if not callable(key) else key(x) for x in r])


def ratio(a, b):
    q = a / b
    return dict(median=float(np.median(q)), range=[float(q.min()), float(q.max())], below1=int(np.sum(q < 1)), n=len(q))


def stat(v):
    return dict(median=float(np.median(v)), range=[float(np.min(v)), float(np.max(v))])


def verdict():
    S, F, Lg, C = read("q1_single"), read("q2_forms"), read("q3_length"), read("q4_causal")
    A = F + Lg
    out = {"E1": {k: stat(pick(S, kind=k)) for k in ("lag2", "sum2")}}
    out["E1"]["H1a_lag2_le_0.1"] = int(np.sum(pick(S, kind="lag2") <= 0.1))
    out["E1"]["H1b_sum2_depth1_over_depth4"] = ratio(pick(S, kind="sum2"), pick(F, kind="sum2", form="full"))
    for k in TASKS:
        g = lambda f, pos="fade", key="R": pick(A, key, kind=k, form=f, pos=pos)
        far = lambda f, pos, t: g(f, pos, lambda x: x["far"][str(t)])
        o = {f: stat(g(f)) | {"params": int(g(f, key="params")[0])} for f in FORMS}
        o["F1_one_over_shared"] = ratio(g("one"), g("shared"))
        o["F2_random_over_shared"] = ratio(g("random"), g("shared"))
        o["F3_shared_over_full"] = ratio(g("shared"), g("full"))
        o["P_abs_over_fade"] = ratio(g("full", "abs"), g("full"))
        o["J1_reduction"] = {f: [float(g(f, key=lambda x: x["reduction"][0]).max()),
                                 next(x["reduction"][1] for x in F if x["form"] == f)] for f in ("shared", "random")}
        o["J2_lag01"] = {f: stat(g(f, key="lag01")) for f in FORMS}
        o["K3_lag01_untrained"] = stat(g("full", key="lag01_untrained"))
        o["L"] = {f"{f}/{pos}": {str(t): stat(far(f, pos, t)) for t in LONG}
                  for f, pos in [(f, "fade") for f in FORMS] + [("full", "rel"), ("full", "abs")]}
        o["L1_fade_64_over_16"] = ratio(far("full", "fade", 64), g("full"))
        o["L2_abs_64_over_16"] = ratio(far("full", "abs", 64), g("full", "abs"))
        o["L3_rel_over_fade_64"] = ratio(far("full", "rel", 64), far("full", "fade", 64))
        o["gamma_full"] = stat(np.concatenate(g("full", key=lambda x: x["gamma"])))
        c = lambda pr, key="R": pick(C, key, kind=k, prefix=pr)
        o["C1_causal_over_prefix"] = ratio(c(False), c(True))
        o["C1_time_prefix_over_causal"] = ratio(c(True, "time"), c(False, "time"))
        out[k] = o
    out["K1_shuffled_sum2"] = stat(pick(Lg, kind="sum2", form="shuffled"))
    out["lr"] = {str(lr): sum(x["lr"] == lr for x in A + S) for lr in LRS}
    plot(out, A)
    with open("results/q5_verdict.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def plot(out, A):
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
    col = {"full": INK, "one": ORANGE, "shared": BLUE, "random": AQUA}
    lab = {"full": "свои полные матрицы", "one": "одна матрица", "shared": "общие базисы, свои ядра",
           "random": "случайные базисы (контроль)"}
    for j, k in enumerate(TASKS):
        for i, f in enumerate(FORMS):
            y, x0 = pick(A, kind=k, form=f, pos="fade"), i + (j - 0.5) * 0.36
            ax[0].plot([x0] * len(y), y, "os"[j], ms=4, color=col[f], alpha=0.5, mew=0)
            ax[0].plot([x0 - 0.14, x0 + 0.14], [np.median(y)] * 2, color=col[f], lw=2.5)
        ax[0].plot([], [], "os"[j], color=MUTED, label=k)
    ax[0].set_xticks(range(4), [lab[f].replace(", ", ",\n").replace(" (", "\n(") for f in FORMS], fontsize=8)
    ax[0].grid(axis="x", visible=False)
    ax[0].set(yscale="log", ylabel="R (8 зёрен, медиана — черта)", title="Формы весов слоёв, глубина 4")
    ax[0].legend(fontsize=8.5)
    for f, pos, c, ls, name in (("full", "fade", INK, "-", "лаг + спад"), ("full", "rel", VIOLET, "-", "лаг без спада"),
                                ("full", "abs", ORANGE, "-", "синусоида в состоянии"), ("shared", "fade", BLUE, "--", "общие базисы, лаг + спад")):
        for j, k in enumerate(TASKS):
            o = out[k]
            y = [o[f]["median"] if pos == "fade" else stat(pick(A, kind=k, form=f, pos=pos))["median"]]
            y += [o["L"][f"{f}/{pos}"][str(t)]["median"] for t in LONG]
            ax[1].plot((T,) + LONG, y, ls + "os"[j], color=c, ms=5, label=name if j == 0 else None)
    ax[1].set(xscale="log", yscale="log", xlabel="длина при проверке (обучение: 16)",
              ylabel="R: при 16 — все позиции, дальше — после 16-й", title="Перенос на большую длину (кружки sum2, квадраты gen2)")
    ax[1].set_xticks((T,) + LONG, (T,) + LONG)
    ax[1].minorticks_off()
    ax[1].legend(fontsize=8)
    for j, k in enumerate(TASKS):
        for i, f in enumerate(FORMS):
            y = pick(A, "lag01", kind=k, form=f, pos="fade")
            ax[2].plot([i + (j - 0.5) * 0.36] * len(y), y, "os"[j], ms=4, color=col[f], alpha=0.6, mew=0)
        y = pick(A, "lag01_untrained", kind=k, form="full", pos="fade")
        ax[2].plot([4 + (j - 0.5) * 0.36] * len(y), y, "os"[j], ms=4, color=MUTED, alpha=0.6, mew=0)
    ax[2].set_xticks(range(5), ["свои\nполные", "одна", "общие\nбазисы", "случайные\nбазисы", "без\nобучения"], fontsize=8)
    ax[2].grid(axis="x", visible=False)
    ax[2].set(ylim=(0, 1.02), ylabel="доля лага 1 среди лагов ≥ 1", title="Куда смотрит якобиан выхода по входу")
    save("q5_verdict", fig, {})


if __name__ == "__main__":
    for key in sys.argv[1:] or ("single", "forms", "length", "causal", "verdict"):
        t0 = time.time()
        globals()[key]()
        print(f"[{key}] {time.time() - t0:.0f} с", flush=True)
