"""Experiment 003: controlled network scaling (protocol: docs/EXPERIMENT_003_SCALING_PROTOCOL.md).

Sizes 20 (control) / 36 / 68 / 132 neurons, built with the UNCHANGED Network class, neuron equations
and plasticity code. Only NetworkConfig population sizes and, under the constant-density policy,
synapses_per_branch differ. The 20-neuron/density configuration is bit-identical to the 001B/002
network (checked: test S0).

Tests: A stability, B information (Experiment 002 procedure), C decision mechanisms, D learning
(only if the noisy-readout gate passes; otherwise not run).

Run:  python -m neurogenesis.exp003_scaling --stage dev|confirm [--out results/experiment_003]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .experiment_runner import RESULTS, manifest, rng_for, save_json, to_jsonable
from .exp001b import NEURON_BASE, MEMORY, network_config
from .exp002 import info_measures, softmax, standardise
from .network import Network, NetworkConfig
from .tasks import CUE_STEPS, DELAYS, GO_STEPS, N_CUES, TASK_A, phase_trials, trial_inputs

# ---- frozen design --------------------------------------------------------------------------------
SIZES = {20: (12, 4, 4), 36: (24, 8, 4), 68: (48, 16, 4), 132: (96, 32, 4)}
CONTROL_SIZE = 20
BASE_DENSITY = 8 / 18            # 20-net: 8 synapses over 6 ext + 12 E available sources
POLICIES = ("density", "fanin")  # density = PRIMARY (constant connection density); fanin = constant in-degree 8
SEEDS_DEV = (101, 102, 103, 104, 105)
SEEDS_CONFIRM = tuple(range(401, 421))
SEEDS_REPRO = tuple(range(1, 21))
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
NOISE_SIGMAS = (0.1, 0.3)
TRAIN_SIGMA = 0.1                # sigma selected for every tuned 001B learning arm
N_SPLIT = {"train": 1000, "val": 250, "test": 250}
SPLIT_ID = {"train": 0, "val": 1, "test": 2}
N_SHUFFLE_DET, N_SHUFFLE_NOISY = 5, 2
GATE = 0.90
STREAM_TRIALS, STREAM_NOISE, STREAM_SHUFFLE, STREAM_SUB, STREAM_STAB = 500, 501, 502, 503, 504


def synapses_per_branch(size: int, policy: str) -> int:
    n_exc = SIZES[size][0]
    if policy == "fanin":
        return 4
    return int(round(BASE_DENSITY * (6 + n_exc) / 2))   # 2 branches; 20 -> 4, 36 -> 7, 68 -> 12, 132 -> 23


def make_config(size: int, policy: str, memory: str = "dual", **neuron_overrides) -> NetworkConfig:
    n_exc, n_inh, n_out = SIZES[size]
    bf, bs = MEMORY[memory]
    kw = dict(beta_f=bf, beta_s=bs, synapses_per_branch=synapses_per_branch(size, policy))
    kw.update(neuron_overrides)                      # extremes (Test A S6) override memory betas
    neuron = NEURON_BASE.with_(**kw)
    return NetworkConfig(n_exc=n_exc, n_inh=n_inh, n_out=n_out, neuron=neuron)


def make_net(size, policy, seed, memory="dual", **kw) -> Network:
    return Network(make_config(size, policy, memory, **kw), rng_for(seed, 0))   # same seed method as 001B


def net_hash(net: Network) -> str:
    return hashlib.sha256(net.syn.source.tobytes() + net.syn.weight.tobytes() + net.v.tobytes()).hexdigest()


def connectivity(net: Network) -> dict:
    cfg = net.cfg
    src = net.syn.source.reshape(cfg.n, -1)
    pool = np.array([cfg.n_ext + cfg.n_exc - (1 if j < cfg.n_exc else 0) for j in range(cfg.n)])
    k = src.shape[1]
    ext_in = (src < cfg.n_ext).sum()
    return dict(n_neurons=cfg.n, synapses=int(net.syn.n_synapses), fan_in=int(k),
                density_mean=float(np.mean(k / pool)), inh_connections=int(net.v.sum()),
                inh_in_degree=float(net.v.sum(axis=1).mean()), ext_synapses=int(ext_in),
                neurons_receiving_each_cue=[int((src == c).any(axis=1).sum()) for c in range(4)],
                exc_out_degree=float(np.mean([(src == cfg.n_ext + e).sum() for e in range(cfg.n_exc)])))


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---- Test A: stability ---------------------------------------------------------------------------
EXTREMES = [dict(T=T, beta_f=bf, beta_s=bs, g_I=g, tau_s=ts)
            for T, (bf, bs), g, ts in [(0.1, (0.0, 0.0), 0.0, 24.0), (0.1, (0.198, 0.198), 4.0, 200.0),
                                       (0.5, (0.99, 0.99), 4.0, 200.0), (0.5, (0.99, 0.99), 0.0, 24.0),
                                       (0.25, (0.495, 0.495), 4.0, 200.0), (0.25, (0.0, 0.0), 4.0, 24.0),
                                       (0.5, (0.0, 1.98), 0.0, 200.0), (0.5, (1.98, 0.0), 1.0, 24.0)]]


def sim(net, ext, sigma=0.0, rng=None, inh_scale=1.0):
    net.reset(); n = net.cfg.n
    R = np.empty((len(ext), n)); ok = True
    for k, e in enumerate(ext):
        noise = rng.normal(0, sigma, n) if sigma > 0 else 0.0
        net.step(e, noise, inh_scale=inh_scale)
        s = net.state
        R[k] = s.r
        if not (np.all(np.isfinite(s.r)) and np.all(np.isfinite(s.Mf)) and np.all(np.isfinite(s.Ms)) and np.all(np.isfinite(s.I))):
            ok = False
        if min(s.r.min(), s.Mf.min(), s.Ms.min(), s.I.min()) < 0 or max(s.r.max(), s.Mf.max(), s.Ms.max(), s.I.max()) > 1:
            ok = False
    return R, ok


def stability_job(args) -> dict:
    size, policy, memory, seed = args
    t0 = time.perf_counter(); c0 = time.process_time()
    net = make_net(size, policy, seed, memory)
    rest = net.rest_state.r.copy(); n = net.cfg.n
    out = dict(size=size, policy=policy, memory=memory, seed=seed, connectivity=connectivity(net))
    rng = rng_for(seed, STREAM_STAB)
    # S1 zero input: rest is a fixed point
    R, ok1 = sim(net, np.zeros((1000, 6)))
    out["S1_zero_drift"] = float(np.abs(R - rest).max())
    out["S1_zero_last_change"] = float(np.abs(R[-1] - R[-2]).max())
    # S2 constant input converges
    const = np.zeros((500, 6)); const[:, [0, 5]] = 1.0
    R, ok2 = sim(net, const)
    out["S2_const_last_change"] = float(np.abs(R[-1] - R[-2]).max())
    out["S2_const_mean_rate"] = float(R[-1].mean())
    # S3 repeated pulses: 10 x (2 on, 20 off), cue 0
    pulses = np.zeros((220, 6))
    for p in range(10):
        pulses[p * 22: p * 22 + 2, 0] = 1.0
    R, ok3 = sim(net, pulses)
    peaks = [float(np.abs(R[p * 22: p * 22 + 22] - rest).max()) for p in range(10)]
    out["S3_peak_first_last"] = (peaks[0], peaks[-1])
    # S4 removal and recovery: 200 steps random binary input then 800 silent
    on = (rng.random((200, 6)) < 0.5).astype(float)
    R, ok4 = sim(net, np.r_[on, np.zeros((800, 6))])
    dev = np.abs(R[200:] - rest).max(axis=1)
    late = np.flatnonzero(dev >= 0.01)
    out["S4_recovery_steps"] = float(late[-1] + 1) if len(late) else 0.0
    if len(late) and late[-1] == len(dev) - 1:
        out["S4_recovery_steps"] = float("inf")
    # S5 inhibitory response: random input with inhibition on vs silenced
    Ron, ok5a = sim(net, on); Roff, ok5b = sim(net, on, inh_scale=0.0)
    out["S5_rate_inh_on"] = float(Ron.mean()); out["S5_rate_inh_off"] = float(Roff.mean())
    # S7 long run: 20000 steps, random binary input (p 0.5, new each step), sigma 0.3
    t1 = time.perf_counter()
    long_in = (rng.random((20000, 6)) < 0.5).astype(float)
    R, ok7 = sim(net, long_in, 0.3, rng_for(seed, STREAM_STAB, 1))
    dt = time.perf_counter() - t1
    out["S7_steps_per_s"] = 20000 / dt
    out["S7_rates"] = dict(mean=float(R.mean()), sd=float(R.std()), p01=float(np.quantile(R, 0.01)),
                           p50=float(np.quantile(R, 0.5)), p99=float(np.quantile(R, 0.99)),
                           frac_high=float((R > 0.99).mean()), frac_low=float((R < 0.01).mean()),
                           pop_mean_sd=float(R.mean(axis=1).std()))
    out["S7_hist"] = np.histogram(R, bins=20, range=(0, 1))[0].tolist()
    # S6 extreme valid parameters (3 seeds only: 101,102,103 dev / first 3 of confirm, see protocol)
    ext_ok = []
    if seed in (SEEDS_DEV[:3] + SEEDS_CONFIRM[:3]):
        for i, ov in enumerate(EXTREMES):
            netx = make_net(size, policy, seed, "none", **ov)
            Rx, okx = sim(netx, (rng_for(seed, STREAM_STAB, 2, i).random((500, 6)) < 0.5).astype(float), 0.6,
                          rng_for(seed, STREAM_STAB, 3, i))
            ext_ok.append(bool(okx))
    out["S6_extremes_ok"] = ext_ok
    out["bounded_finite"] = bool(ok1 and ok2 and ok3 and ok4 and ok5a and ok5b and ok7)
    out["wall_s"] = time.perf_counter() - t0; out["cpu_s"] = time.process_time() - c0
    out["peak_rss_mb_worker"] = peak_rss_mb()
    return out


def stability_pass(r: dict) -> dict:
    return dict(S1=r["S1_zero_drift"] < 1e-3 and r["S1_zero_last_change"] < 1e-9, S2=r["S2_const_last_change"] < 1e-6,
                S3=all(np.isfinite(r["S3_peak_first_last"])), S4=r["S4_recovery_steps"] < 800,
                S5=r["S5_rate_inh_on"] < r["S5_rate_inh_off"], S6=all(r["S6_extremes_ok"]),
                S7_S8=r["bounded_finite"])


# ---- readout (same objective/selection as exp002; faster Hessian assembly) --------------------------
def fit_logreg(X, y, lam, iters=50):
    n, d = X.shape; K = N_CUES
    Xb = np.c_[X, np.ones(n)]; Y = np.eye(K)[y]
    reg = np.r_[np.full(d, lam), 1e-8]; th = np.zeros((K, d + 1))

    def loss(t):
        Z = Xb @ t.T; Zm = Z.max(axis=1, keepdims=True)
        return float((Zm[:, 0] + np.log(np.exp(Z - Zm).sum(axis=1)) - (Z * Y).sum(axis=1)).mean()
                     + 0.5 * (reg * t ** 2).sum())

    cur = loss(th); D1 = d + 1
    for _ in range(iters):
        P = softmax(Xb @ th.T)
        G = ((P - Y).T @ Xb) / n + reg * th
        H = np.empty((K * D1, K * D1))
        for a in range(K):
            for b in range(a, K):
                w = P[:, a] * ((a == b) - P[:, b])
                blk = (Xb * w[:, None]).T @ Xb / n
                H[a * D1:(a + 1) * D1, b * D1:(b + 1) * D1] = blk
                H[b * D1:(b + 1) * D1, a * D1:(a + 1) * D1] = blk
        H += np.diag(np.tile(reg, K))
        step = np.linalg.lstsq(H, G.ravel(), rcond=None)[0].reshape(K, D1)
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
            cur = new; break
        cur = new
    return th


def select_and_test(Xtr, ytr, Xva, yva, Xte, yte) -> dict:
    tf = standardise(Xtr); A, V, T = tf(Xtr), tf(Xva), tf(Xte)
    scored = []
    for lam in LAMBDAS:
        th = fit_logreg(A, ytr, lam)
        Pv = softmax(np.c_[V, np.ones(len(V))] @ th.T)
        ce = float(-np.log(np.clip(Pv[np.arange(len(yva)), yva], 1e-12, 1)).mean())
        scored.append((float((Pv.argmax(1) == yva).mean()), -ce, lam, th))
    best = max(scored, key=lambda s: (s[0], s[1], s[2]))
    pt = softmax(np.c_[T, np.ones(len(T))] @ best[3].T).argmax(1)
    return dict(lam=best[2], val_acc=best[0], test_acc=float((pt == yte).mean()), pred=pt.tolist(), true=yte.tolist())


def fit_permutation(choice_tr, y_tr) -> tuple:
    """Best output->cue relabelling on TRAINING trials (24 permutations; first max wins)."""
    best = max(itertools.permutations(range(N_CUES)), key=lambda p: (np.mean(np.array(p)[choice_tr] == y_tr), [-x for x in p]))
    return best


# ---- Tests B and C: information and decision mechanisms -------------------------------------------
def run_trial(net, cue, delay, sigma, noise_rng, rest_out):
    net.reset(); seq = trial_inputs(cue, TASK_A.context, delay); go = []
    for k, ext in enumerate(seq):
        noise = noise_rng.normal(0.0, sigma, net.cfg.n) if sigma > 0 else 0.0
        _, r = net.step(ext, noise)
        if k >= len(seq) - GO_STEPS:
            go.append(r.copy())
    go = np.array(go); rates = go.mean(axis=0); out_sum = go[:, net.out].sum(axis=0)
    return dict(rates=rates, out_sum=out_sum, choice_raw=int(np.argmax(out_sum)),
                choice_cfr=int(np.argmax(out_sum / GO_STEPS - rest_out)),     # change-from-rest rule
                input_window=seq[-GO_STEPS:].mean(axis=0))


def feature_sets(net, sub) -> dict:
    return {"all": slice(None), "exc": net.exc, "out4": net.out, "sub20": sub}


def build(recs, net, sub):
    R = np.array([r["rates"] for r in recs])
    d = {k: R[:, ix] for k, ix in feature_sets(net, sub).items()}
    d["input_window"] = np.array([r["input_window"] for r in recs])
    d["raw"] = np.array([r["choice_raw"] for r in recs]); d["cfr"] = np.array([r["choice_cfr"] for r in recs])
    d["out_sum"] = np.array([r["out_sum"] for r in recs])
    return d


FEATS = ("all", "exc", "out4", "sub20", "input_window")


def info_job(args) -> dict:
    size, policy, seed = args
    t0 = time.perf_counter(); c0 = time.process_time()
    net = make_net(size, policy, seed, "dual"); h0 = net_hash(net)
    rest = net.rest_state.r.copy(); rest_out = rest[net.out]
    sub = np.sort(rng_for(seed, STREAM_SUB).choice(net.cfg.n, size=min(20, net.cfg.n), replace=False))
    res = dict(size=size, policy=policy, seed=seed, leakage={})
    # ---- deterministic regime, held-out delays (exp002 folds)
    trials = [(c, d) for d in DELAYS for c in range(N_CUES)]
    recs = [run_trial(net, c, d, 0.0, None, rest_out) for c, d in trials]
    D = build(recs, net, sub)
    y = np.array([c for c, _ in trials]); dl = np.array([d for _, d in trials])
    rev = [run_trial(net, c, d, 0.0, None, rest_out) for c, d in reversed(trials)][::-1]
    res["leakage"]["temporal_det"] = float(np.abs(np.array([r["rates"] for r in rev]) - D["all"]).max())
    det = {k: [] for k in FEATS + ("shuffled", "raw", "cfr", "raw_mapped", "cfr_mapped")}
    overlap = dup = 0
    for f, d_test in enumerate(DELAYS):
        d_val = DELAYS[(f + 1) % len(DELAYS)]
        te, va = dl == d_test, dl == d_val; tr = ~(te | va)
        overlap += int(d_test in set(dl[tr]) | set(dl[va]))
        tv = {row.tobytes() for row in D["all"][tr | va]}
        dup += sum(row.tobytes() in tv for row in D["all"][te])
        for k in FEATS:
            det[k].append(dict(fold=f, **select_and_test(D[k][tr], y[tr], D[k][va], y[va], D[k][te], y[te])))
        for s in range(N_SHUFFLE_DET):
            rr = rng_for(seed, STREAM_SHUFFLE, 0, f, s)
            det["shuffled"].append(select_and_test(D["all"][tr], rr.permutation(y[tr]), D["all"][va], rr.permutation(y[va]),
                                                   D["all"][te], y[te]))
        for rule in ("raw", "cfr"):
            det[rule].append(dict(pred=D[rule][te].tolist(), true=y[te].tolist()))
            perm = np.array(fit_permutation(D[rule][tr | va], y[tr | va]))
            det[rule + "_mapped"].append(dict(pred=perm[D[rule][te]].tolist(), true=y[te].tolist()))
    res["leakage"].update(det_delay_overlap=overlap, det_dup=dup)
    res["det"] = det
    res["det_info"] = info_measures(D["all"], y, rest, D["out_sum"], D["raw"])
    res["det_info"]["distinct_cfr"] = int(len(set(D["cfr"].tolist())))
    # ---- noisy regimes
    noisy = {}
    for sigma in NOISE_SIGMAS:
        data = {}
        for split, n in N_SPLIT.items():
            spec = phase_trials(rng_for(seed, STREAM_TRIALS, SPLIT_ID[split], int(sigma * 1000)), n)
            recs = [run_trial(net, int(c), int(d), sigma,
                              rng_for(seed, STREAM_NOISE, SPLIT_ID[split], int(sigma * 1000), i), rest_out)
                    for i, (c, d) in enumerate(spec)]
            data[split] = (build(recs, net, sub), spec[:, 0].astype(int), spec)
        (Dtr, ytr, _), (Dva, yva, _), (Dte, yte, spec_te) = data["train"], data["val"], data["test"]
        rv = [run_trial(net, int(c), int(d), sigma, rng_for(seed, STREAM_NOISE, 2, int(sigma * 1000), i), rest_out)
              for i, (c, d) in reversed(list(enumerate(spec_te[:20])))][::-1]
        tv = {row.tobytes() for row in np.r_[Dtr["all"], Dva["all"]]}
        o = dict(leak_dup=int(sum(row.tobytes() in tv for row in Dte["all"])),
                 leak_temporal=float(np.abs(np.array([r["rates"] for r in rv]) - Dte["all"][:20]).max()))
        for k in FEATS:
            o[k] = select_and_test(Dtr[k], ytr, Dva[k], yva, Dte[k], yte)
            o[k].pop("pred"); o[k].pop("true")
        o["shuffled"] = [select_and_test(Dtr["all"], rng_for(seed, STREAM_SHUFFLE, 1, int(sigma * 1000), s).permutation(ytr),
                                         Dva["all"], rng_for(seed, STREAM_SHUFFLE, 2, int(sigma * 1000), s).permutation(yva),
                                         Dte["all"], yte)["test_acc"] for s in range(N_SHUFFLE_NOISY)]
        for rule in ("raw", "cfr"):
            o[rule] = float((Dte[rule] == yte).mean())
            perm = np.array(fit_permutation(Dtr[rule], ytr))
            o[rule + "_mapped"] = float((perm[Dte[rule]] == yte).mean())
        o["info"] = info_measures(Dte["all"], yte, rest, Dte["out_sum"], Dte["raw"])
        noisy[str(sigma)] = o
    res["noisy"] = noisy
    res["leakage"]["weights_unchanged"] = net_hash(net) == h0
    res["wall_s"] = time.perf_counter() - t0; res["cpu_s"] = time.process_time() - c0
    res["peak_rss_mb_worker"] = peak_rss_mb()
    return res


def acc_of(entries) -> float:
    p = np.array([x for e in entries for x in e["pred"]]); t = np.array([x for e in entries for x in e["true"]])
    return float((p == t).mean())


def per_seed_table(jobs) -> list[dict]:
    rows = []
    for j in jobs:
        d, n1, n3 = j["det"], j["noisy"]["0.1"], j["noisy"]["0.3"]
        rows.append(dict(size=j["size"], policy=j["policy"], seed=j["seed"],
                         det_readout_all=acc_of(d["all"]), det_readout_sub20=acc_of(d["sub20"]),
                         det_readout_out4=acc_of(d["out4"]), det_input_only=acc_of(d["input_window"]),
                         det_shuffled=acc_of(d["shuffled"]), det_raw=acc_of(d["raw"]), det_cfr=acc_of(d["cfr"]),
                         det_raw_mapped=acc_of(d["raw_mapped"]), det_cfr_mapped=acc_of(d["cfr_mapped"]),
                         n01_readout_all=n1["all"]["test_acc"], n01_readout_sub20=n1["sub20"]["test_acc"],
                         n01_readout_out4=n1["out4"]["test_acc"], n01_shuffled=float(np.mean(n1["shuffled"])),
                         n01_raw=n1["raw"], n01_cfr=n1["cfr"], n01_raw_mapped=n1["raw_mapped"], n01_cfr_mapped=n1["cfr_mapped"],
                         n03_readout_all=n3["all"]["test_acc"], n03_readout_sub20=n3["sub20"]["test_acc"],
                         n03_shuffled=float(np.mean(n3["shuffled"])), n03_raw=n3["raw"], n03_cfr=n3["cfr"],
                         det_between=j["det_info"]["between"], det_within=j["det_info"]["within"],
                         det_ratio=j["det_info"]["ratio"], det_fisher_median=j["det_info"]["fisher_median"],
                         det_fisher_max=j["det_info"]["fisher_max"], det_signal=j["det_info"]["signal_mean_abs"],
                         det_distinct_raw=j["det_info"]["distinct_choices"], det_distinct_cfr=j["det_info"]["distinct_cfr"],
                         n01_within=n1["info"]["within"], n01_fisher_median=n1["info"]["fisher_median"],
                         n01_fisher_max=n1["info"]["fisher_max"],
                         snr_01=j["det_info"]["between"] / n1["info"]["within"],
                         snr_03=j["det_info"]["between"] / j["noisy"]["0.3"]["info"]["within"],
                         wall_s=j["wall_s"], cpu_s=j["cpu_s"]))
    return rows


def boot_ci(a, b=None, n=10000, rng=None, level=0.95):
    rng = rng or np.random.default_rng(0)
    a = np.asarray(a, float)
    if b is None:
        m = rng.choice(a, (n, len(a))).mean(1)
        return float(a.mean()), [float(x) for x in np.quantile(m, [(1 - level) / 2, 1 - (1 - level) / 2])]
    b = np.asarray(b, float)
    m = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return float(a.mean() - b.mean()), [float(x) for x in np.quantile(m, [(1 - level) / 2, 1 - (1 - level) / 2])]


def summarise(rows) -> dict:
    out = {}
    for pol in POLICIES:
        for size in SIZES:
            R = [r for r in rows if r["policy"] == pol and r["size"] == size]
            if not R:
                continue
            out[f"{pol}_{size}"] = {k: dict(zip(("mean", "ci95"), boot_ci([r[k] for r in R], rng=rng_for(0, 900))))
                                    for k in R[0] if k not in ("size", "policy", "seed")}
            out[f"{pol}_{size}"]["n_seeds"] = len(R)
    return out


def contrasts(rows, metric="n01_readout_all", threshold=0.05, policy="density") -> dict:
    """Unpaired (different networks per size) bootstrap CI of mean difference vs the 20-neuron control,
    Holm step-down over the three larger sizes, CI level 1 - alpha/(m-i); pass needs CI>0 and diff>=threshold."""
    ctrl = [r[metric] for r in rows if r["policy"] == policy and r["size"] == CONTROL_SIZE]
    res = {}
    for size in (36, 68, 132):
        x = [r[metric] for r in rows if r["policy"] == policy and r["size"] == size]
        d = np.mean(x) - np.mean(ctrl)
        bt = rng_for(0, 901, size).choice(x, (10000, len(x))).mean(1) - rng_for(0, 902, size).choice(ctrl, (10000, len(ctrl))).mean(1)
        p = float(np.mean(bt <= 0))
        sd = np.sqrt((np.var(x, ddof=1) + np.var(ctrl, ddof=1)) / 2)
        res[size] = dict(diff=float(d), p_boot=p, bt=bt, cohens_d=float(d / sd) if sd > 0 else float("inf") if d else 0.0)
    order = sorted(res, key=lambda s: res[s]["p_boot"]); m = len(order); alive = True
    for i, s in enumerate(order):
        lvl = 1 - 0.05 / (m - i)
        lo, hi = np.quantile(res[s]["bt"], [(1 - lvl) / 2, 1 - (1 - lvl) / 2])
        rej = alive and lo > 0
        alive = alive and rej
        res[s].update(ci=[float(lo), float(hi)], ci_level=lvl, holm_rank=i + 1, holm_reject=bool(rej),
                      passed=bool(rej and res[s]["diff"] >= threshold))
        res[s].pop("bt")
    return {str(k): v for k, v in res.items()}


def leakage(jobs) -> dict:
    c = dict(L1_heldout_delay_disjoint=all(j["leakage"]["det_delay_overlap"] == 0 for j in jobs),
             L2_no_duplicate_rows=all(j["leakage"]["det_dup"] == 0 and all(j["noisy"][s]["leak_dup"] == 0 for s in j["noisy"]) for j in jobs),
             L3_temporal_independence=all(j["leakage"]["temporal_det"] == 0 and all(j["noisy"][s]["leak_temporal"] == 0 for s in j["noisy"]) for j in jobs),
             L4_weights_unchanged=all(j["leakage"]["weights_unchanged"] for j in jobs),
             L5_streams_disjoint=not ({STREAM_TRIALS, STREAM_NOISE, STREAM_SHUFFLE, STREAM_SUB, STREAM_STAB} & {0, 1, 2, 3, 4, 50, 300, 301, 400}),
             L6_confirm_seeds_unused=not (set(SEEDS_CONFIRM) & (set(SEEDS_DEV) | set(SEEDS_REPRO) | set(range(201, 221)) | {101, 102, 103})))
    c["leakage_detected"] = not all(c.values())
    return c


# ---- S0: the control is the original network ---------------------------------------------------------
def control_identity() -> dict:
    same = []
    for s in SEEDS_REPRO:
        a = make_net(20, "density", s, "dual"); b = Network(network_config("dual"), rng_for(s, 0))
        c = make_net(20, "fanin", s, "dual")
        same.append(net_hash(a) == net_hash(b) == net_hash(c) and np.array_equal(a.rest_state.r, b.rest_state.r))
    return dict(seeds=list(SEEDS_REPRO), identical=all(same), n_identical=int(sum(same)))


# ---- plots ---------------------------------------------------------------------------------------------
def plot(out: Path, summ: dict, stab_summ: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    sizes = list(SIZES)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    panels = [("Noise-free (held-out delay)", [("det_readout_all", "readout, all"), ("det_readout_sub20", "readout, 20-neuron subset"),
                                                ("det_raw", "A. output argmax"), ("det_cfr", "B. change-from-rest"),
                                                ("det_shuffled", "shuffled")]),
              ("sigma 0.1 (training noise)", [("n01_readout_all", "readout, all"), ("n01_readout_sub20", "readout, 20-neuron subset"),
                                               ("n01_raw", "A. output argmax"), ("n01_cfr", "B. change-from-rest"), ("n01_shuffled", "shuffled")]),
              ("sigma 0.3", [("n03_readout_all", "readout, all"), ("n03_readout_sub20", "readout, 20-neuron subset"),
                             ("n03_raw", "A. output argmax"), ("n03_cfr", "B. change-from-rest"), ("n03_shuffled", "shuffled")])]
    colors = ["#1f4e79", "#6a9fd4", "#b5651d", "#e0a96d", "#999999"]
    for ax, (title, keys) in zip(axes, panels):
        for (k, lab), c in zip(keys, colors):
            for pol, ls in (("density", "-"), ("fanin", ":")):
                m = [summ[f"{pol}_{s}"][k]["mean"] for s in sizes]
                lo = [summ[f"{pol}_{s}"][k]["ci95"][0] for s in sizes]; hi = [summ[f"{pol}_{s}"][k]["ci95"][1] for s in sizes]
                ax.plot(sizes, m, ls, marker="o", c=c, label=f"{lab} ({pol})" if ax is axes[0] else None)
                if pol == "density":
                    ax.fill_between(sizes, lo, hi, color=c, alpha=0.15)
        ax.axhline(0.25, c="k", lw=0.8, ls=":"); ax.axhline(GATE, c="r", lw=0.8, ls="--")
        ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(sizes); ax.set_title(title, fontsize=9)
        ax.set_xlabel("neurons")
    axes[0].set_ylabel("held-out accuracy (95% CI, density policy)"); axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(out / "accuracy_vs_size.png", dpi=130); plt.close(fig); files.append("accuracy_vs_size.png")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (k, lab) in zip(axes, (("det_ratio", "noise-free between/within"), ("snr_01", "SNR: cue separation / noise spread, sigma 0.1"),
                                   ("det_fisher_median", "median per-neuron Fisher ratio (noise-free)"))):
        for pol, ls in (("density", "-o"), ("fanin", ":s")):
            ax.plot(sizes, [summ[f"{pol}_{s}"][k]["mean"] for s in sizes], ls, label=pol)
        ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(sizes); ax.set_title(lab, fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "information_vs_size.png", dpi=130); plt.close(fig); files.append("information_vs_size.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for pol, ls in (("density", "-o"), ("fanin", ":s")):
        axes[0].plot(sizes, [stab_summ[f"{pol}_{s}"]["steps_per_s"] for s in sizes], ls, label=pol)
        axes[1].plot(sizes, [stab_summ[f"{pol}_{s}"]["synapses"] for s in sizes], ls, label=pol)
    for ax, t in zip(axes, ("simulation steps per second (1 core)", "synapse count")):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(sizes); ax.set_title(t, fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "cost_vs_size.png", dpi=130); plt.close(fig); files.append("cost_vs_size.png")
    return files


def stab_summary(stab) -> dict:
    out = {}
    for pol in POLICIES:
        for size in SIZES:
            R = [r for r in stab if r["policy"] == pol and r["size"] == size]
            passes = [stability_pass(r) for r in R]
            out[f"{pol}_{size}"] = dict(
                n_runs=len(R), all_pass={k: all(p[k] for p in passes) for k in passes[0]},
                fails=[(r["memory"], r["seed"], k) for r, p in zip(R, passes) for k, v in p.items() if not v],
                synapses=R[0]["connectivity"]["synapses"], fan_in=R[0]["connectivity"]["fan_in"],
                density=float(np.mean([r["connectivity"]["density_mean"] for r in R])),
                inh_in_degree=float(np.mean([r["connectivity"]["inh_in_degree"] for r in R])),
                neurons_receiving_each_cue=float(np.mean([np.mean(r["connectivity"]["neurons_receiving_each_cue"]) for r in R])),
                steps_per_s=float(np.median([r["S7_steps_per_s"] for r in R])),
                recovery_steps_median=float(np.median([r["S4_recovery_steps"] for r in R])),
                recovery_steps_max=float(np.max([r["S4_recovery_steps"] for r in R])),
                zero_drift_max=float(np.max([r["S1_zero_drift"] for r in R])),
                rate_mean=float(np.mean([r["S7_rates"]["mean"] for r in R])),
                frac_high=float(np.mean([r["S7_rates"]["frac_high"] for r in R])),
                frac_low=float(np.mean([r["S7_rates"]["frac_low"] for r in R])),
                inh_effect=float(np.mean([r["S5_rate_inh_off"] - r["S5_rate_inh_on"] for r in R])),
                peak_rss_mb_worker=float(np.max([r["peak_rss_mb_worker"] for r in R])),
                cpu_s_mean=float(np.mean([r["cpu_s"] for r in R])))
    return out


def decide(summ, cons, gate_dev, stab_summ) -> dict:
    """Pre-registered decision (protocol section 'Decision rules'). M3 is descriptive only."""
    stable = {k: all(v["all_pass"].values()) for k, v in stab_summ.items()}
    gate_confirm = {s: summ[f"density_{s}"]["n01_readout_all"]["mean"] >= GATE for s in SIZES}
    nr, rs = cons["noise_robustness"], cons["representation_sub20"]
    m1 = {s: rs[str(s)]["passed"] for s in (36, 68, 132)}
    m2 = {s: nr[str(s)]["passed"] for s in (36, 68, 132)}
    m3 = {s: cons["decision_raw"][str(s)]["passed"] or cons["decision_cfr"][str(s)]["passed"] for s in (36, 68, 132)}
    worse = {s: nr[str(s)]["ci"][1] < 0 for s in (36, 68, 132)}
    unstable = [k for k, v in stable.items() if not v and not k.endswith("_20")]
    if any(gate_dev.values()) and any(gate_confirm[s] for s in SIZES if s != CONTROL_SIZE):
        decision = "ITERATE"     # gate reached: Test D (learning) required before BUILD LARGER is possible
    elif any(m1.values()) or any(m2.values()):
        decision = "ITERATE"     # scale measurably improves noisy representation, but the gate is not reached
    elif any(worse.values()) or unstable:
        decision = "REJECT SCALING"
    else:
        decision = "KEEP 20"
    return dict(stable=stable, gate_dev=gate_dev, gate_confirm=gate_confirm, M1_representation_matched=m1,
                M2_noise_robustness=m2, M3_decision_descriptive=m3, significantly_worse_M2=worse,
                unstable_larger=unstable, learning_tested=False, decision=decision)


def run(out: Path, stage: str) -> dict:
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    workers = min(4, os.cpu_count() or 1)
    seeds = SEEDS_DEV if stage == "dev" else SEEDS_CONFIRM
    ident = control_identity()
    stab_jobs = [(s, p, m, sd) for s in SIZES for p in POLICIES for m in ("dual", "none") for sd in seeds]
    info_jobs = sorted([(s, p, sd) for s in SIZES for p in POLICIES for sd in seeds], key=lambda j: -j[0])  # big first
    with ProcessPoolExecutor(workers) as ex:
        stab = list(ex.map(stability_job, stab_jobs))
        info = list(ex.map(info_job, info_jobs))
    rows = per_seed_table(info)
    summ = summarise(rows); ss = stab_summary(stab); leak = leakage(info)
    gate = {s: summ[f"density_{s}"]["n01_readout_all"]["mean"] >= GATE for s in SIZES}
    tag = stage
    save_json(out / f"{tag}_stability_raw.json", stab)
    save_json(out / f"{tag}_info_raw.json", info)
    save_json(out / f"{tag}_per_seed.json", rows)
    res = dict(stage=stage, seeds=seeds, control_identity=ident, leakage=leak, stability=ss, summary=summ,
               gate_noisy_readout_ge_0_90=gate)
    if stage == "confirm":
        dev = json.loads((out / "dev_summary.json").read_text())
        gate_dev = {int(k): v for k, v in dev["gate_noisy_readout_ge_0_90"].items()}
        cons = dict(noise_robustness=contrasts(rows, "n01_readout_all"),
                    representation_sub20=contrasts(rows, "n01_readout_sub20"),
                    decision_raw=contrasts(rows, "det_raw"), decision_cfr=contrasts(rows, "det_cfr"),
                    noise_robustness_fanin=contrasts(rows, "n01_readout_all", policy="fanin"))
        res["contrasts"] = cons
        res["decision"] = decide(summ, cons, gate_dev, ss)
        res["plots"] = plot(out, summ, ss)
    save_json(out / f"{tag}_summary.json", res)
    with open(out / f"{tag}_per_seed.csv", "w") as f:
        keys = list(rows[0]); f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    m = manifest(f"experiment_003_{stage}", dict(sizes=SIZES, policies=POLICIES,
                                                 synapses_per_branch={f"{p}_{s}": synapses_per_branch(s, p) for p in POLICIES for s in SIZES},
                                                 lambdas=LAMBDAS, noise_sigmas=NOISE_SIGMAS, n_split=N_SPLIT, gate=GATE,
                                                 extremes=EXTREMES, workers=workers), list(seeds), t0)
    m["cpu_seconds_children"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime
    m["peak_rss_mb_workers_max"] = max([r["peak_rss_mb_worker"] for r in stab + info])
    save_json(out / f"{tag}_manifest.json", m)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "confirm"], required=True)
    ap.add_argument("--out", type=Path, default=RESULTS / "experiment_003")
    a = ap.parse_args(argv)
    r = run(a.out, a.stage)
    print(json.dumps(to_jsonable({k: r[k] for k in ("control_identity", "leakage", "gate_noisy_readout_ge_0_90", "decision") if k in r}), indent=1))


if __name__ == "__main__":
    main()
