"""Experiment 002: learning-assay validation (protocol: docs/EXPERIMENT_002_PROTOCOL.md).

Question: does the UNCHANGED 20-neuron network of 001B carry enough Task-A cue information in its
decision (go) window to support an independent, trained linear readout?

Nothing here modifies the network, the neuron equations or the plasticity rule. Networks are built
exactly as in 001B (`network_config(memory)`, weights from rng_for(seed, 0)) and are only run forward.
The readout is a multinomial logistic regression (NumPy, Newton's method), trained per network seed.

Run:  python -m neurogenesis.exp002 [--out results/experiment_002] [--seeds orig|dev]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .experiment_runner import RESULTS, manifest, rng_for, save_json, to_jsonable
from .exp001b import GROUPS, Group, network_config, run_one
from .network import Network
from .tasks import CUE_STEPS, DELAYS, GO_STEPS, N_CUES, TASK_A, phase_trials, trial_inputs

# ---- frozen design (see protocol) ------------------------------------------------------------
SEEDS_ORIG = tuple(range(1, 21))        # 001B test seeds
SEEDS_FRESH = tuple(range(201, 221))    # never run before Experiment 002
SEEDS_DEV = (101, 102, 103)             # pilot only
CONFIGS = ("dual", "none")              # dual = 001B reservoir_readout network (PRIMARY); none = A_fixed network
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
NOISE_SIGMAS = (0.1, 0.3)               # the two lowest sigma values of the 001B grid
N_SPLIT = {"train": 1000, "val": 250, "test": 250}
SPLIT_ID = {"train": 0, "val": 1, "test": 2}
N_SHUFFLE_DET, N_SHUFFLE_NOISY = 5, 2
FEATURE_SETS = ("all20", "exc12", "out4", "input_window", "input_cue")
PRIMARY_FEATURES = "all20"
# RNG stream ids (first element after seed). 001B uses 0 (topology), 1-4 (trials/noise/replay), 50 (bandit).
STREAM_TRIALS, STREAM_NOISE, STREAM_SHUFFLE = 300, 301, 400
STREAMS_001B = {0, 1, 2, 3, 4, 50}


def folds() -> list[dict]:
    """Held-out-delay folds: test = one delay, validation = the next delay (cyclic), train = other 3."""
    out = []
    for f, d_test in enumerate(DELAYS):
        d_val = DELAYS[(f + 1) % len(DELAYS)]
        out.append(dict(fold=f, test=(d_test,), val=(d_val,), train=tuple(d for d in DELAYS if d not in (d_test, d_val))))
    return out


# ---- data extraction (forward runs only) -------------------------------------------------------
def weight_hash(net: Network) -> str:
    return hashlib.sha256(net.syn.weight.tobytes() + net.v.tobytes()).hexdigest()


def run_trial(net: Network, cue: int, delay: int, sigma: float, noise_rng) -> dict:
    """Same input sequence and decision window as 001B Learner.trial (Task A, context 0)."""
    net.reset()
    seq = trial_inputs(cue, TASK_A.context, delay)
    go = []
    for k, ext in enumerate(seq):
        noise = noise_rng.normal(0.0, sigma, net.cfg.n) if sigma > 0 else 0.0
        _, r = net.step(ext, noise)
        if k >= len(seq) - GO_STEPS:
            go.append(r.copy())
    go = np.array(go)
    rates = go.mean(axis=0)
    out_sum = go[:, net.out].sum(axis=0)
    return dict(rates=rates, out_sum=out_sum, choice=int(np.argmax(out_sum)),
                input_window=seq[-GO_STEPS:].mean(axis=0), input_cue=seq[:CUE_STEPS].mean(axis=0))


def features(rec: dict, net: Network, name: str) -> np.ndarray:
    if name == "all20":
        return rec["rates"]
    if name == "exc12":
        return rec["rates"][net.exc]
    if name == "out4":
        return rec["rates"][net.out]
    return rec[name]


def dataset(recs: list[dict], net: Network) -> dict:
    d = {f: np.array([features(r, net, f) for r in recs]) for f in FEATURE_SETS}
    d["choice"] = np.array([r["choice"] for r in recs])
    d["out_sum"] = np.array([r["out_sum"] for r in recs])
    return d


# ---- readout ----------------------------------------------------------------------------------
def standardise(Xtr: np.ndarray):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)          # constant features stay constant (zero after centring)
    return lambda X: (X - mu) / sd


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(axis=1, keepdims=True)


def fit_logreg(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 50) -> np.ndarray:
    """Multinomial logistic regression, loss = mean CE + lam/2 ||W||^2 (bias unpenalised),
    damped Newton with backtracking. Returns theta of shape (K, d+1), last column = bias."""
    n, d = X.shape
    K = N_CUES
    Xb = np.c_[X, np.ones(n)]
    Y = np.eye(K)[y]
    reg = np.r_[np.full(d, lam), 1e-8]           # tiny ridge on bias for a well-posed Newton step
    th = np.zeros((K, d + 1))

    def loss(t):
        Z = Xb @ t.T
        Zm = Z.max(axis=1, keepdims=True)
        lse = (Zm[:, 0] + np.log(np.exp(Z - Zm).sum(axis=1)))
        return float((lse - (Z * Y).sum(axis=1)).mean() + 0.5 * (reg * t ** 2).sum())

    cur = loss(th)
    for _ in range(iters):
        P = softmax(Xb @ th.T)
        G = ((P - Y).T @ Xb) / n + reg * th                       # (K, d+1)
        S = P[:, :, None] * (np.eye(K)[None] - P[:, None, :])       # (n, K, K)
        H = np.einsum("nab,ni,nj->aibj", S, Xb, Xb).reshape(K * (d + 1), K * (d + 1)) / n
        H += np.diag(np.tile(reg, K))
        step = np.linalg.lstsq(H, G.ravel(), rcond=None)[0].reshape(K, d + 1)
        t, new = 1.0, None
        while t > 1e-6:
            new = loss(th - t * step)
            if new <= cur - 1e-4 * t * float((G * step).sum()):
                break
            t *= 0.5
        if new is None or new > cur:
            break
        th -= t * step
        if cur - new < 1e-12:
            cur = new
            break
        cur = new
    return th


def predict(th: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    Xb = np.c_[X, np.ones(len(X))]
    P = softmax(Xb @ th.T)
    return P.argmax(axis=1), P


def select_and_test(Xtr, ytr, Xva, yva, Xte, yte) -> dict:
    """Lambda chosen on VALIDATION only (max acc, then min CE, then larger lambda); fit on TRAIN only;
    the test split is scored once, after selection."""
    tf = standardise(Xtr)
    A, V, T = tf(Xtr), tf(Xva), tf(Xte)
    scored = []
    for lam in LAMBDAS:
        th = fit_logreg(A, ytr, lam)
        pv, Pv = predict(th, V)
        ce = float(-np.log(np.clip(Pv[np.arange(len(yva)), yva], 1e-12, 1)).mean())
        scored.append((float((pv == yva).mean()), -ce, lam, th))
    best = max(scored, key=lambda s: (s[0], s[1], s[2]))
    pt, _ = predict(best[3], T)
    ptr, _ = predict(best[3], A)
    return dict(lam=best[2], val_acc=best[0], train_acc=float((ptr == ytr).mean()),
                test_acc=float((pt == yte).mean()), pred=pt.tolist(), true=yte.tolist())


# ---- information measures ---------------------------------------------------------------------
def info_measures(X: np.ndarray, y: np.ndarray, rest: np.ndarray, out_sum: np.ndarray, choice: np.ndarray) -> dict:
    cent = np.array([X[y == c].mean(axis=0) for c in range(N_CUES)])
    grand = cent.mean(axis=0)
    between = float(np.linalg.norm(cent - grand, axis=1).mean())
    within = float(np.mean([np.linalg.norm(X[y == c] - cent[c], axis=1).mean() for c in range(N_CUES)]))
    var_b = ((cent - grand) ** 2).mean(axis=0)
    var_w = np.mean([((X[y == c] - cent[c]) ** 2).mean(axis=0) for c in range(N_CUES)], axis=0)
    fisher = var_b / np.maximum(var_w, 1e-30)
    srt = np.sort(out_sum, axis=1)
    return dict(signal_mean_abs=float(np.abs(X - rest).mean()), signal_l2=float(np.linalg.norm(X - rest, axis=1).mean()),
                rest_mean=float(rest.mean()), between=between, within=within, ratio=between / max(within, 1e-30),
                fisher_max=float(fisher.max()), fisher_median=float(np.median(fisher)),
                out_rate_mean=float(out_sum.mean() / GO_STEPS),
                out_cue_range=float(np.ptp(np.array([out_sum[y == c].mean(axis=0) for c in range(N_CUES)]), axis=0).max() / GO_STEPS),
                out_margin_mean=float((srt[:, -1] - srt[:, -2]).mean() / GO_STEPS),
                distinct_choices=int(len(set(choice.tolist()))),
                choice_hist=np.bincount(choice, minlength=N_CUES).tolist())


# ---- one network seed x one memory config -------------------------------------------------------
def job(args) -> dict:
    seed, memory = args
    t0 = time.perf_counter()
    net = Network(network_config(memory), rng_for(seed, 0))      # identical to 001B construction
    h0 = weight_hash(net)
    rest = net.rest_state.r.copy()
    res = dict(seed=seed, memory=memory, leakage={})

    # ---- Regime D: deterministic (001B evaluation conditions), held-out delays
    trials = [(c, d) for d in DELAYS for c in range(N_CUES)]
    recs = [run_trial(net, c, d, 0.0, None) for c, d in trials]
    D = dataset(recs, net)
    y = np.array([c for c, _ in trials]); dl = np.array([d for _, d in trials])
    rev = [run_trial(net, c, d, 0.0, None) for c, d in reversed(trials)][::-1]
    res["leakage"]["temporal_order_maxdiff_det"] = float(np.abs(dataset(rev, net)["all20"] - D["all20"]).max())
    res["det_features"] = dict(X=D["all20"].tolist(), y=y.tolist(), delay=dl.tolist(), out_sum=D["out_sum"].tolist())
    det = {f: [] for f in FEATURE_SETS}; det["shuffled"] = []; det["network_output"] = []
    dup = 0; delay_overlap = 0
    for fd in folds():
        tr, va, te = (np.isin(dl, fd[k]) for k in ("train", "val", "test"))
        delay_overlap += int(bool(set(fd["test"]) & (set(fd["train"]) | set(fd["val"]))))
        trv = {row.tobytes() for row in D["all20"][tr | va]}
        dup += sum(row.tobytes() in trv for row in D["all20"][te])
        for f in FEATURE_SETS:
            r = select_and_test(D[f][tr], y[tr], D[f][va], y[va], D[f][te], y[te])
            det[f].append(dict(fold=fd["fold"], test_delay=fd["test"][0], **r))
        for s in range(N_SHUFFLE_DET):
            rr = rng_for(seed, STREAM_SHUFFLE, 0, fd["fold"], s)
            r = select_and_test(D[PRIMARY_FEATURES][tr], rr.permutation(y[tr]), D[PRIMARY_FEATURES][va],
                                rr.permutation(y[va]), D[PRIMARY_FEATURES][te], y[te])
            det["shuffled"].append(dict(fold=fd["fold"], perm=s, **r))
        det["network_output"].append(dict(fold=fd["fold"], test_delay=fd["test"][0], pred=D["choice"][te].tolist(),
                                          true=y[te].tolist(), test_acc=float((D["choice"][te] == y[te]).mean())))
    res["leakage"]["det_test_rows_in_trainval"] = dup
    res["leakage"]["det_test_delay_overlap"] = delay_overlap
    res["det"] = det
    res["det_info"] = info_measures(D["all20"], y, rest, D["out_sum"], D["choice"])

    # ---- Regime N: noisy (sigma as in 001B training), held-out trials with independent noise
    noisy = {}
    for sigma in NOISE_SIGMAS:
        data = {}
        for split, n in N_SPLIT.items():
            spec = phase_trials(rng_for(seed, STREAM_TRIALS, SPLIT_ID[split], int(sigma * 1000)), n)
            recs = [run_trial(net, int(c), int(d), sigma, rng_for(seed, STREAM_NOISE, SPLIT_ID[split], int(sigma * 1000), i))
                    for i, (c, d) in enumerate(spec)]
            data[split] = (dataset(recs, net), spec[:, 0].astype(int), spec[:, 1].astype(int), spec)
        (Dtr, ytr, _, _), (Dva, yva, _, _), (Dte, yte, dte, spec_te) = data["train"], data["val"], data["test"]
        k = 20                                                    # temporal-order check on first 20 test trials
        fwd = Dte["all20"][:k]
        rv = [run_trial(net, int(c), int(d), sigma, rng_for(seed, STREAM_NOISE, SPLIT_ID["test"], int(sigma * 1000), i))
              for i, (c, d) in reversed(list(enumerate(spec_te[:k])))][::-1]
        tv = {row.tobytes() for row in np.r_[Dtr["all20"], Dva["all20"]]}
        out = dict(leak_dup=int(sum(row.tobytes() in tv for row in Dte["all20"])),
                   leak_temporal=float(np.abs(np.array([r["rates"] for r in rv]) - fwd).max()))
        for f in FEATURE_SETS:
            r = select_and_test(Dtr[f], ytr, Dva[f], yva, Dte[f], yte)
            r["acc_by_delay"] = {int(d): float((np.array(r["pred"])[dte == d] == yte[dte == d]).mean()) for d in DELAYS}
            out[f] = r
        out["shuffled"] = []
        for s in range(N_SHUFFLE_NOISY):
            rr = rng_for(seed, STREAM_SHUFFLE, 1, int(sigma * 1000), s)
            out["shuffled"].append(select_and_test(Dtr[PRIMARY_FEATURES], rr.permutation(ytr), Dva[PRIMARY_FEATURES],
                                                   rr.permutation(yva), Dte[PRIMARY_FEATURES], yte))
        out["network_output"] = dict(test_acc=float((Dte["choice"] == yte).mean()), pred=Dte["choice"].tolist(), true=yte.tolist())
        out["info"] = info_measures(Dte["all20"], yte, rest, Dte["out_sum"], Dte["choice"])
        noisy[str(sigma)] = out
    res["noisy"] = noisy
    res["leakage"]["weights_unchanged"] = weight_hash(net) == h0
    res["runtime_s"] = time.perf_counter() - t0
    return res


# ---- Test 1: reproduction of 001B --------------------------------------------------------------
def _repro_job(args):
    kind, g_or_name, seed = args
    if kind == "group":
        return run_one(seed, g_or_name)
    from .baselines import run_baseline
    return run_baseline(g_or_name, seed)


def reproduce_001b(workers: int) -> dict:
    ref = json.loads((RESULTS / "exp001b" / "runs.json").read_text())
    best = json.loads((RESULTS / "exp001b" / "tuning.json").read_text())["best"]
    groups = []
    for g in GROUPS:
        src = g.tune_from or g.name
        groups.append(replace(g, eta=best[src]["eta"], sigma=best[src]["sigma"]) if src in best else g)
    jobs = [("group", g, s) for g in groups for s in SEEDS_ORIG] + \
           [("baseline", b, s) for b in ("table_bandit", "reservoir_readout") for s in SEEDS_ORIG]
    with ProcessPoolExecutor(workers) as ex:
        new = list(ex.map(_repro_job, jobs))
    refmap = {(r["group"], r["seed"]): r["summary"] for r in ref["runs"] + ref["baselines"]}
    rows, mism = [], []
    for r in new:
        a = json.loads(json.dumps(to_jsonable(r["summary"])))
        b = refmap[(r["group"], r["seed"])]
        same = a == b
        rows.append(dict(group=r["group"], seed=r["seed"], acc_A_after_A=a["acc_A_after_A"],
                         ref_acc_A_after_A=b["acc_A_after_A"], identical_summary=same))
        if not same:
            mism.append((r["group"], r["seed"]))
    per_group = {}
    for row in rows:
        per_group.setdefault(row["group"], []).append(row["acc_A_after_A"])
    return dict(n_runs=len(rows), n_identical=len(rows) - len(mism), mismatches=mism, rows=rows,
                acc_A_after_A_mean={g: float(np.mean(v)) for g, v in per_group.items()},
                table_bandit_acc_A_after_A=[r["acc_A_after_A"] for r in rows if r["group"] == "table_bandit"])


# ---- aggregation --------------------------------------------------------------------------------
def pooled(entries) -> tuple[float, list, list]:
    pred = [p for e in entries for p in e["pred"]]
    true = [t for e in entries for t in e["true"]]
    return float(np.mean(np.array(pred) == np.array(true))), pred, true


def confusion(pred, true) -> list:
    M = np.zeros((N_CUES, N_CUES), int)
    for p, t in zip(pred, true):
        M[t, p] += 1
    return M.tolist()


def summarise(jobs: list[dict], seeds: tuple) -> dict:
    out = {}
    for memory in CONFIGS:
        J = [j for j in jobs if j["memory"] == memory and j["seed"] in seeds]
        if not J:
            continue
        s = dict(n_seeds=len(J))
        det = {}
        for key in list(FEATURE_SETS) + ["shuffled", "network_output"]:
            per_seed = [pooled(j["det"][key])[0] for j in J]
            acc, pred, true = pooled([e for j in J for e in j["det"][key]])
            M = np.array(confusion(pred, true))
            det[key] = dict(acc=acc, per_seed_mean=float(np.mean(per_seed)), per_seed_min=float(np.min(per_seed)),
                            per_seed_max=float(np.max(per_seed)), confusion=M.tolist(),
                            per_class=(M.diagonal() / np.maximum(M.sum(axis=1), 1)).tolist())
            if key not in ("shuffled", "network_output"):
                det[key]["acc_by_test_delay"] = {int(d): float(np.mean([e["test_acc"] for j in J for e in j["det"][key]
                                                                        if e["test_delay"] == d])) for d in DELAYS}
                det[key]["lambda_counts"] = {str(l): sum(e["lam"] == l for j in J for e in j["det"][key]) for l in LAMBDAS}
        det["network_output"]["acc_by_test_delay"] = {int(d): float(np.mean([e["test_acc"] for j in J for e in j["det"]["network_output"]
                                                                            if e["test_delay"] == d])) for d in DELAYS}
        s["deterministic"] = det
        s["det_info"] = {k: float(np.mean([j["det_info"][k] for j in J])) for k in J[0]["det_info"]
                         if not isinstance(J[0]["det_info"][k], list)}
        s["det_info"]["seeds_with_single_choice"] = int(sum(j["det_info"]["distinct_choices"] == 1 for j in J))
        noisy = {}
        for sg in map(str, NOISE_SIGMAS):
            n = {}
            for key in list(FEATURE_SETS) + ["network_output"]:
                ents = [j["noisy"][sg][key] for j in J]
                acc, pred, true = pooled(ents)
                M = np.array(confusion(pred, true))
                n[key] = dict(acc=acc, per_seed_min=float(min(e["test_acc"] for e in ents)), confusion=M.tolist(),
                              per_class=(M.diagonal() / np.maximum(M.sum(axis=1), 1)).tolist())
                if key in FEATURE_SETS:
                    n[key]["acc_by_delay"] = {d: float(np.mean([e["acc_by_delay"][d] for e in ents])) for d in DELAYS}
            n["shuffled"] = dict(acc=pooled([e for j in J for e in j["noisy"][sg]["shuffled"]])[0])
            n["info"] = {k: float(np.mean([j["noisy"][sg]["info"][k] for j in J])) for k in J[0]["noisy"][sg]["info"]
                         if not isinstance(J[0]["noisy"][sg]["info"][k], list)}
            noisy[sg] = n
        s["noisy"] = noisy
        out[memory] = s
    return out


def leakage(jobs: list[dict]) -> dict:
    checks = dict(
        L1_det_test_delay_not_in_train_or_val=all(j["leakage"]["det_test_delay_overlap"] == 0 for j in jobs),
        L2_det_no_test_row_in_train_or_val=all(j["leakage"]["det_test_rows_in_trainval"] == 0 for j in jobs),
        L3_noisy_no_test_row_in_train_or_val=all(j["noisy"][s]["leak_dup"] == 0 for j in jobs for s in j["noisy"]),
        L4_temporal_order_independent=all(j["leakage"]["temporal_order_maxdiff_det"] == 0.0 and
                                          all(j["noisy"][s]["leak_temporal"] == 0.0 for s in j["noisy"]) for j in jobs),
        L5_rng_streams_disjoint_from_001B=not ({STREAM_TRIALS, STREAM_NOISE, STREAM_SHUFFLE} & STREAMS_001B),
        L6_network_weights_unchanged=all(j["leakage"]["weights_unchanged"] for j in jobs),
        L7_fresh_seeds_disjoint=not (set(SEEDS_FRESH) & (set(SEEDS_ORIG) | set(SEEDS_DEV) | {11, 12, 13, 14, 15, 21, 22, 23, 24, 25})),
    )
    checks["leakage_detected"] = not all(checks.values())
    return checks


def decide(repro: dict | None, summ_orig: dict, summ_fresh: dict, leak: dict) -> dict:
    g = {}
    if repro is not None:
        g["G1_reproduction_identical"] = repro["n_identical"] == repro["n_runs"]
        g["G4_table_bandit_acc_1"] = all(a == 1.0 for a in repro["table_bandit_acc_A_after_A"])
    for tag, s in (("orig", summ_orig), ("fresh", summ_fresh)):
        d = s["dual"]["deterministic"]
        g[f"G2_readout_ge_0.90_{tag}"] = d[PRIMARY_FEATURES]["acc"] >= 0.90
        g[f"G3_shuffled_near_chance_{tag}"] = 0.15 <= d["shuffled"]["acc"] <= 0.35
    g["G5_no_leakage"] = not leak["leakage_detected"]
    g["decision"] = "PASS" if all(v for k, v in g.items() if k.startswith("G")) else (
        "FAIL" if (not g.get("G1_reproduction_identical", True) or not g["G5_no_leakage"]) else "ITERATE")
    return g


# ---- plots --------------------------------------------------------------------------------------
def plot(out: Path, summ: dict, jobs: list[dict]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    # 1. accuracy by control
    keys = [("network_output", "A. network output"), (PRIMARY_FEATURES, "B. trained readout (20 rates)"),
            ("exc12", "B'. readout (12 E)"), ("out4", "B''. readout (4 O)"), ("input_window", "D. input-only (decision window)"),
            ("input_cue", "D'. input at cue time"), ("shuffled", "E. shuffled labels")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, (tag, s) in zip(axes, (("seeds 1-20 (001B)", summ["orig"]), ("fresh seeds 201-220", summ["fresh"]))):
        x = np.arange(len(keys)); w = 0.38
        for i, mem in enumerate(CONFIGS):
            vals = [s[mem]["deterministic"][k]["acc"] for k, _ in keys]
            ax.bar(x + (i - 0.5) * w, vals, w, label=f"{mem} memory", color=("#2a6f97", "#a9a9a9")[i])
        ax.axhline(0.25, ls=":", c="k", lw=1); ax.axhline(0.9, ls="--", c="#b5651d", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys], rotation=35, ha="right", fontsize=8)
        ax.set_title(f"Held-out-delay accuracy, deterministic, {tag}", fontsize=9); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("accuracy (chance 0.25; gate 0.90)"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "accuracy_controls.png", dpi=130); plt.close(fig); files.append("accuracy_controls.png")
    # 2. confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, (k, t) in zip(axes, (("network_output", "A. network output (dual, seeds 1-20)"), (PRIMARY_FEATURES, "B. trained readout"))):
        M = np.array(summ["orig"]["dual"]["deterministic"][k]["confusion"])
        ax.imshow(M, cmap="Blues", vmin=0)
        for i in range(N_CUES):
            for j in range(N_CUES):
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true cue"); ax.set_title(t, fontsize=9)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=130); plt.close(fig); files.append("confusion.png")
    # 3. accuracy vs noise
    fig, ax = plt.subplots(figsize=(6, 4))
    for mem, c in zip(CONFIGS, ("#2a6f97", "#a9a9a9")):
        s = summ["orig"][mem]
        xs = [0.0] + list(NOISE_SIGMAS)
        ax.plot(xs, [s["deterministic"][PRIMARY_FEATURES]["acc"]] + [s["noisy"][str(g)][PRIMARY_FEATURES]["acc"] for g in NOISE_SIGMAS],
                "o-", c=c, label=f"readout, {mem}")
        ax.plot(xs, [s["deterministic"]["network_output"]["acc"]] + [s["noisy"][str(g)]["network_output"]["acc"] for g in NOISE_SIGMAS],
                "s--", c=c, label=f"network output, {mem}")
    ax.axhline(0.25, ls=":", c="k", lw=1); ax.axhline(0.9, ls="--", c="#b5651d", lw=1)
    ax.set_xlabel("noise sigma (0 = 001B evaluation conditions)"); ax.set_ylabel("held-out accuracy"); ax.legend(fontsize=7)
    ax.set_title("Readout vs network output, seeds 1-20", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "accuracy_vs_noise.png", dpi=130); plt.close(fig); files.append("accuracy_vs_noise.png")
    # 4. between vs within per seed
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for mem, c in zip(CONFIGS, ("#2a6f97", "#a9a9a9")):
        J = [j for j in jobs if j["memory"] == mem]
        ax.scatter([j["det_info"]["within"] for j in J], [j["det_info"]["between"] for j in J], c=c, label=f"{mem}, deterministic", s=14)
        ax.scatter([j["noisy"]["0.1"]["info"]["within"] for j in J], [j["noisy"]["0.1"]["info"]["between"] for j in J],
                   c=c, marker="x", label=f"{mem}, sigma 0.1", s=14)
    lim = [1e-5, 1]
    ax.plot(lim, lim, "k:", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("within-cue spread (rate units)"); ax.set_ylabel("between-cue separation"); ax.legend(fontsize=7)
    ax.set_title("Cue separation in the decision window (one point per seed)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "separation.png", dpi=130); plt.close(fig); files.append("separation.png")
    # 5. output-neuron activity, example seed
    j = next(j for j in jobs if j["memory"] == "dual" and j["seed"] == 1)
    O = np.array(j["det_features"]["out_sum"]) / GO_STEPS; y = np.array(j["det_features"]["y"])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for c in range(N_CUES):
        ax.plot(range(4), O[y == c].mean(axis=0), "o-", label=f"cue {c} (target O{c})")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"O{i}" for i in range(4)])
    ax.set_ylabel("mean go-window rate"); ax.set_title("Output-neuron activity by cue (dual, seed 1, deterministic)", fontsize=9)
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "output_activity_seed1.png", dpi=130); plt.close(fig)
    files.append("output_activity_seed1.png")
    return files


def run(out: Path, seeds: str = "orig") -> dict:
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    workers = min(4, os.cpu_count() or 1)
    if seeds == "dev":
        with ProcessPoolExecutor(workers) as ex:
            jobs = list(ex.map(job, [(s, m) for s in SEEDS_DEV for m in CONFIGS]))
        summ = summarise(jobs, SEEDS_DEV)
        res = dict(pilot=True, summary=summ, leakage=leakage(jobs))
        save_json(out / "pilot_dev_seeds.json", res)
        return res
    repro = reproduce_001b(workers)
    save_json(out / "test1_reproduction.json", repro)
    with ProcessPoolExecutor(workers) as ex:
        jobs = list(ex.map(job, [(s, m) for s in SEEDS_ORIG + SEEDS_FRESH for m in CONFIGS]))
    summ = dict(orig=summarise(jobs, SEEDS_ORIG), fresh=summarise(jobs, SEEDS_FRESH))
    leak = leakage(jobs)
    dec = decide(repro, summ["orig"], summ["fresh"], leak)
    save_json(out / "raw_per_seed.json", jobs)
    files = plot(out, summ, jobs)
    save_json(out / "summary.json", dict(decision=dec, leakage=leak, summary=summ, plots=files,
                                          reproduction=dict(n_runs=repro["n_runs"], n_identical=repro["n_identical"],
                                                            mismatches=repro["mismatches"],
                                                            acc_A_after_A_mean=repro["acc_A_after_A_mean"])))
    m = manifest("experiment_002", dict(configs=CONFIGS, lambdas=LAMBDAS, noise_sigmas=NOISE_SIGMAS, n_split=N_SPLIT,
                                        folds=folds(), feature_sets=FEATURE_SETS, primary_features=PRIMARY_FEATURES,
                                        n_shuffle=(N_SHUFFLE_DET, N_SHUFFLE_NOISY),
                                        streams=dict(trials=STREAM_TRIALS, noise=STREAM_NOISE, shuffle=STREAM_SHUFFLE),
                                        seeds_fresh=SEEDS_FRESH, workers=workers), list(SEEDS_ORIG), t0)
    save_json(out / "manifest.json", m)
    return dec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "experiment_002")
    ap.add_argument("--seeds", choices=["orig", "dev"], default="orig")
    a = ap.parse_args(argv)
    res = run(a.out, a.seeds)
    print(json.dumps(to_jsonable(res.get("decision", res) if isinstance(res, dict) else res), indent=1)[:4000])


if __name__ == "__main__":
    main()
