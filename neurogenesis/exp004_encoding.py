"""Experiment 004: input-encoding and signal-integrity audit (protocol: docs/EXPERIMENT_004_PROTOCOL.md).

Traces each cue from the external input vector to the go-window output of the UNCHANGED 20-neuron
network (001B/002 construction). Nothing in the model is modified: no new noise sources, no lesions,
no new encoding. The only stochastic term in the dynamics is the existing xi in U (neuron.integrate);
"window" conditions apply that same term on a subset of steps (a timing restriction, not a new source).

Run: python -m neurogenesis.exp004_encoding --stage dev|confirm [--out results/experiment_004]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .experiment_runner import RESULTS, manifest, rng_for, save_json, to_jsonable
from .exp001b import network_config
from .exp002 import select_and_test
from .network import Network
from .neuron import activation, dendrites, integrate
from .tasks import CUE_STEPS, GO_STEPS, N_CUES, TASK_A, trial_inputs

# ---- frozen design -----------------------------------------------------------------------------
SEEDS_DEV = (101, 102, 103, 104, 105)
SEEDS_CONFIRM = tuple(range(501, 521))
MEMORIES = ("dual", "none")            # dual = primary (002/003); none = existing beta = 0 configuration
DELAYS_AUDIT = (2, 6)
SIGMA_TRAIN = 0.1                      # sigma selected by every tuned 001B learning arm
CONDITIONS = {                         # name: (sigma, window)   each differs from A_none in ONE variable
    "A_no_noise": (0.0, "all"),
    "B_train_noise_0.1": (0.1, "all"),
    "B_noise_0.3": (0.3, "all"),
    "W_cue_only_0.1": (0.1, "cue"),
    "W_delay_only_0.1": (0.1, "delay"),
    "W_go_only_0.1": (0.1, "go"),
}
PER_CUE = {"train": 200, "val": 50, "test": 100}
SPLIT_ID = {"train": 0, "val": 1, "test": 2}
SHRINK = 0.1
STREAM_TRIALS, STREAM_NOISE = 600, 601     # disjoint from 001 (0-4, 50), 002 (300, 301, 400), 003 (500-504)
GATE_ACC, DROP_PP = 0.90, 0.10


def step_window(k: int, delay: int) -> str:
    return "cue" if k < CUE_STEPS else ("delay" if k < CUE_STEPS + delay else "go")


def stage_index(delay: int) -> dict:
    """Pre-registered stage -> step map (synchronous update: recurrent effects arrive one step later)."""
    return {"S1_integration_k0": 0, "S2_end_of_cue_k1": 1, "S3_first_delay_step": CUE_STEPS,
            "S4_last_delay_step": CUE_STEPS + delay - 1}


# ---- one trial with full instrumentation (mirrors Network.step exactly) ---------------------------
def run_trial(net: Network, cue: int, delay: int, sigma: float, window: str, rng) -> dict:
    p = net.cfg.neuron
    net.reset()
    seq = trial_inputs(cue, TASK_A.context, delay)
    n_ext = net.cfg.n_ext
    K = len(seq); n = net.cfg.n
    R = np.empty((K, n)); U0 = None; H0 = None; X0 = None
    comp = np.empty((K, 5, n))     # D_mean, H_ext_mean, H_rec_mean, memory term, inhibition term
    for k, ext in enumerate(seq):
        on = sigma > 0 and (window == "all" or step_window(k, delay) == window)
        noise = rng.normal(0.0, sigma, n) if on else 0.0
        s = net.state
        r_prev = s.r.copy()
        source = np.concatenate([np.asarray(ext, float), r_prev])
        x = net.syn.transmit(source)
        is_ext = net.syn.source < n_ext
        scale = 1.0 / math.sqrt(p.synapses_per_branch)
        H_ext = (net.syn.weight * x * is_ext).sum(-1) * scale
        H_rec = (net.syn.weight * x * ~is_ext).sum(-1) * scale
        D = dendrites(net.syn.weight, x, p)
        U = integrate(D, s.Mf, s.Ms, s.I, p, noise)
        comp[k] = (D.mean(-1), H_ext.mean(-1), H_rec.mean(-1), p.beta_f * s.Mf + p.beta_s * s.Ms, -p.g_I * s.I)
        if k == 0:
            U0, H0, X0 = U.copy(), (H_ext + H_rec).copy(), x[is_ext].copy()
        x_, r = net.step(ext, noise)              # the real model step (same inputs, same noise)
        assert np.array_equal(r, activation(U, p))
        R[k] = r
    return dict(R=R, U0=U0, H0=H0, X0=X0, comp=comp, go=R[-GO_STEPS:].mean(0),
                out_choice=int(np.argmax(R[-GO_STEPS:][:, net.out].sum(0))))


# ---- measures ----------------------------------------------------------------------------------
def pairwise(mu: np.ndarray) -> np.ndarray:
    return np.array([np.linalg.norm(mu[a] - mu[b]) for a in range(N_CUES) for b in range(a + 1, N_CUES)])


def dprime(Xtr, ytr, Xte, yte) -> np.ndarray:
    """Pairwise linear d' with pooled within-cue covariance from TRAIN (fixed shrinkage), means from TEST."""
    d = Xtr.shape[1]
    S = np.mean([np.cov(Xtr[ytr == c].T) for c in range(N_CUES)], axis=0).reshape(d, d)
    S = (1 - SHRINK) * S + SHRINK * (np.trace(S) / d) * np.eye(d)
    Si = np.linalg.pinv(S)
    mu = np.array([Xte[yte == c].mean(0) for c in range(N_CUES)])
    return np.array([math.sqrt(max(float((mu[a] - mu[b]) @ Si @ (mu[a] - mu[b])), 0.0))
                     for a in range(N_CUES) for b in range(a + 1, N_CUES)])


def encoding_facts(net: Network) -> dict:
    cfg = net.cfg
    src = net.syn.source.reshape(cfg.n, -1); w = net.syn.weight.reshape(cfg.n, -1)
    per_cue = []
    for c in range(N_CUES):
        mask = src == c
        recv = np.flatnonzero(mask.any(1))
        per_cue.append(dict(n_receivers=int(len(recv)), receivers=recv.tolist(),
                            weights=w[mask].tolist(), pop=[("E" if j in net.exc else "I" if j in net.inh else "O") for j in recv],
                            out_receivers=int(sum(j in net.out for j in recv))))
    r0 = net.rest_state.r
    return dict(per_cue=per_cue, rest_rate=r0.tolist(), gain_at_rest=(r0 * (1 - r0) / cfg.neuron.T).tolist(),
                b_s=cfg.neuron.b_s, n_ext_synapses=int((src < cfg.n_ext).sum()))


def job(args) -> dict:
    seed, memory = args
    t0 = time.perf_counter()
    net = Network(network_config(memory), rng_for(seed, 0))
    rest = net.rest_state.r.copy()
    res = dict(seed=seed, memory=memory, encoding=encoding_facts(net), conditions={})
    # deterministic structure (condition A): one trial per (cue, delay) for delays 2..6 (output argmax check)
    det = {(c, d): run_trial(net, c, d, 0.0, "all", None) for c in range(N_CUES) for d in (2, 3, 4, 5, 6)}
    res["A_argmax_acc_all_delays"] = float(np.mean([det[(c, d)]["out_choice"] == c for c, d in det]))
    res["A_distinct_choices"] = int(len({det[k]["out_choice"] for k in det}))
    for delay in DELAYS_AUDIT:
        tr = [det[(c, delay)] for c in range(N_CUES)]
        K = tr[0]["R"].shape[0]
        mu_t = np.array([t["R"] for t in tr])                      # (cue, K, n)
        comp = np.array([t["comp"] for t in tr])                   # (cue, K, 5, n)
        cue_spec = comp - comp.mean(0, keepdims=True)
        res.setdefault("A_det", {})[str(delay)] = dict(
            x0_pairwise=pairwise(np.array([t["X0"] for t in tr])).tolist(),
            H0_pairwise=pairwise(np.array([t["H0"] for t in tr])).tolist(),
            U0_pairwise=pairwise(np.array([t["U0"] for t in tr])).tolist(),
            r_pairwise_by_step=[pairwise(mu_t[:, k]).tolist() for k in range(K)],
            go_pairwise=pairwise(np.array([t["go"] for t in tr])).tolist(),
            signal_by_step=[float(np.linalg.norm(mu_t[:, k] - rest, axis=1).mean()) for k in range(K)],
            cue_specific_terms_by_step=[{nm: float(np.linalg.norm(cue_spec[:, k, i], axis=1).mean())
                                         for i, nm in enumerate(("D_mean", "H_ext", "H_rec", "memory", "inhibition"))}
                                        for k in range(K)],
            n_neurons_cue_dependent_D_k0=int((np.ptp(np.array([t["comp"][0, 0] for t in tr]), axis=0) > 1e-12).sum()),
            n_neurons_cue_dependent_r_by_step=[int((np.ptp(mu_t[:, k], axis=0) > 1e-12).sum()) for k in range(K)])
    # noisy conditions
    for cname, (sigma, window) in CONDITIONS.items():
        if sigma == 0:
            continue
        cres = {}
        for delay in DELAYS_AUDIT:
            data = {}
            for split, n in PER_CUE.items():
                recs, ys = [], []
                for c in range(N_CUES):
                    for i in range(n):
                        rr = rng_for(seed, STREAM_NOISE, int(sigma * 1000), ("all", "cue", "delay", "go").index(window),
                                     delay, SPLIT_ID[split], c, i)
                        recs.append(run_trial(net, c, delay, sigma, window, rr)); ys.append(c)
                data[split] = (recs, np.array(ys))
            (Rtr, ytr), (Rva, yva), (Rte, yte) = data["train"], data["val"], data["test"]
            # input bit-identity check (noise enters after the dendrites)
            same_x = all(np.array_equal(r["X0"], data["train"][0][ytr.tolist().index(r_y)]["X0"])
                         for r, r_y in zip(Rte[:: max(1, len(Rte) // 40)], yte[:: max(1, len(yte) // 40)]))
            K = Rtr[0]["R"].shape[0]
            steps = []
            for k in range(K):
                f = lambda recs: np.array([r["R"][k] for r in recs])
                Xtr, Xva, Xte = f(Rtr), f(Rva), f(Rte)
                sel = select_and_test(Xtr, ytr, Xva, yva, Xte, yte)
                dp = dprime(Xtr, ytr, Xte, yte)
                mu = np.array([Xte[yte == c].mean(0) for c in range(N_CUES)])
                sd = np.mean([Xte[yte == c].std(0).mean() for c in range(N_CUES)])
                steps.append(dict(k=k, window=step_window(k, delay), acc=sel["test_acc"], dprime_mean=float(dp.mean()),
                                  dprime_min=float(dp.min()), pairwise_mean=float(pairwise(mu).mean()),
                                  signal=float(np.linalg.norm(mu - rest, axis=1).mean()), trial_sd=float(sd)))
            g = lambda recs: np.array([r["go"] for r in recs])
            go_sel = select_and_test(g(Rtr), ytr, g(Rva), yva, g(Rte), yte)
            go_dp = dprime(g(Rtr), ytr, g(Rte), yte)
            u0 = lambda recs: np.array([r["U0"] for r in recs])
            U0dp = dprime(u0(Rtr), ytr, u0(Rte), yte) if window in ("all", "cue") else None   # needs noise at k=0
            U0_true = np.array(res["A_det"][str(delay)]["U0_pairwise"]) / sigma if window in ("all", "cue") else None
            cres[str(delay)] = dict(
                steps=steps, go=dict(acc=go_sel["test_acc"], dprime_mean=float(go_dp.mean()), dprime_min=float(go_dp.min()),
                                     argmax_acc=float(np.mean([r["out_choice"] == y for r, y in zip(Rte, yte)]))),
                U0_dprime_empirical=None if U0dp is None else U0dp.tolist(), U0_dprime_analytic=None if U0_true is None else U0_true.tolist(),
                input_bit_identical_within_cue=bool(same_x),
                stages={s: steps[k]["acc"] for s, k in stage_index(delay).items()} | {"S5_go_window": go_sel["test_acc"]})
        res["conditions"][cname] = cres
    res["wall_s"] = time.perf_counter() - t0
    return res


# ---- aggregation and pre-registered classification -------------------------------------------------
def ci(v, rng_seed=0):
    v = np.asarray(v, float)
    bt = rng_for(rng_seed, 700).choice(v, (10000, len(v))).mean(1)
    return dict(mean=float(v.mean()), ci95=[float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))],
                min=float(v.min()), max=float(v.max()))


STAGES = ("S1_integration_k0", "S2_end_of_cue_k1", "S3_first_delay_step", "S4_last_delay_step", "S5_go_window")


def summarise(jobs: list[dict]) -> dict:
    out = {}
    for mem in MEMORIES:
        J = [j for j in jobs if j["memory"] == mem]
        s = dict(n_seeds=len(J))
        s["encoding"] = dict(
            receivers_per_cue=ci([np.mean([pc["n_receivers"] for pc in j["encoding"]["per_cue"]]) for j in J]),
            min_receivers_any_cue=int(min(pc["n_receivers"] for j in J for pc in j["encoding"]["per_cue"])),
            seeds_with_a_cue_reaching_le1_neuron=int(sum(min(pc["n_receivers"] for pc in j["encoding"]["per_cue"]) <= 1 for j in J)),
            out_receivers_per_cue=ci([np.mean([pc["out_receivers"] for pc in j["encoding"]["per_cue"]]) for j in J]),
            rest_rate=ci([np.mean(j["encoding"]["rest_rate"]) for j in J]),
            rest_rate_range=[float(min(min(j["encoding"]["rest_rate"]) for j in J)), float(max(max(j["encoding"]["rest_rate"]) for j in J))],
            gain_at_rest=ci([np.mean(j["encoding"]["gain_at_rest"]) for j in J]))
        s["A"] = {}
        for d in map(str, DELAYS_AUDIT):
            A = [j["A_det"][d] for j in J]
            K = len(A[0]["signal_by_step"])
            s["A"][d] = dict(
                x0_min_pairwise=float(min(min(a["x0_pairwise"]) for a in A)),
                U0_min_pairwise=ci([min(a["U0_pairwise"]) for a in A]), U0_mean_pairwise=ci([np.mean(a["U0_pairwise"]) for a in A]),
                r_mean_pairwise_by_step=[ci([np.mean(a["r_pairwise_by_step"][k]) for a in A])["mean"] for k in range(K)],
                r_min_pairwise_by_step=[float(min(min(a["r_pairwise_by_step"][k]) for a in A)) for k in range(K)],
                go_min_pairwise=float(min(min(a["go_pairwise"]) for a in A)), go_mean_pairwise=ci([np.mean(a["go_pairwise"]) for a in A]),
                cue_specific_terms_by_step=[{nm: float(np.mean([a["cue_specific_terms_by_step"][k][nm] for a in A]))
                                             for nm in A[0]["cue_specific_terms_by_step"][0]} for k in range(K)],
                n_cue_dependent_D_k0=ci([a["n_neurons_cue_dependent_D_k0"] for a in A]),
                n_cue_dependent_r_by_step=[float(np.mean([a["n_neurons_cue_dependent_r_by_step"][k] for a in A])) for k in range(K)])
        s["A_argmax"] = ci([j["A_distinct_choices"] for j in J]) | {"acc": ci([j["A_argmax_acc_all_delays"] for j in J])}
        s["noisy"] = {}
        for cname in CONDITIONS:
            if CONDITIONS[cname][0] == 0:
                continue
            s["noisy"][cname] = {}
            for d in map(str, DELAYS_AUDIT):
                C = [j["conditions"][cname][d] for j in J]
                K = len(C[0]["steps"])
                s["noisy"][cname][d] = dict(
                    stages={st: ci([c["stages"][st] for c in C]) for st in STAGES},
                    acc_by_step=[ci([c["steps"][k]["acc"] for c in C]) for k in range(K)],
                    dprime_by_step=[ci([c["steps"][k]["dprime_mean"] for c in C])["mean"] for k in range(K)],
                    trial_sd_by_step=[float(np.mean([c["steps"][k]["trial_sd"] for c in C])) for k in range(K)],
                    pairwise_by_step=[float(np.mean([c["steps"][k]["pairwise_mean"] for c in C])) for k in range(K)],
                    go=dict(acc=ci([c["go"]["acc"] for c in C]), dprime=ci([c["go"]["dprime_mean"] for c in C]),
                            argmax=ci([c["go"]["argmax_acc"] for c in C])),
                    U0_dprime_empirical=None if C[0]["U0_dprime_empirical"] is None else float(np.mean([np.mean(c["U0_dprime_empirical"]) for c in C])),
                    U0_dprime_analytic=None if C[0]["U0_dprime_analytic"] is None else float(np.mean([np.mean(c["U0_dprime_analytic"]) for c in C])),
                    input_bit_identical=all(c["input_bit_identical_within_cue"] for c in C),
                    drops={f"{a}->{b}": ci([c["stages"][a] - c["stages"][b] for c in C])
                           for a, b in zip(STAGES[1:-1], STAGES[2:])})
        out[mem] = s
    return out


def classify(summ: dict) -> dict:
    """Pre-registered rules (protocol section 'Mechanism classification'); primary = dual, sigma 0.1, delay 6."""
    s = summ["dual"]; B = s["noisy"]["B_train_noise_0.1"]
    rows = {}
    for d in map(str, DELAYS_AUDIT):
        b = B[d]; A = s["A"][d]; st = b["stages"]
        drop = lambda a, c: b["drops"][f"{a}->{c}"]
        sig = lambda x: x["mean"] >= DROP_PP and x["ci95"][0] > 0
        rows[d] = dict(
            E1_incorrect_input_encoding=bool(A["x0_min_pairwise"] <= 0 or s["encoding"]["min_receivers_any_cue"] == 0),
            E2_weak_initial_representation=bool(st["S2_end_of_cue_k1"]["mean"] < GATE_ACC),
            E3_dendritic_integration_loss=bool(A["U0_min_pairwise"]["min"] <= 1e-12 or A["n_cue_dependent_D_k0"]["min"] < 1),
            E4_recurrent_communication_loss=bool(sig(drop("S2_end_of_cue_k1", "S3_first_delay_step"))),
            E5_memory_degradation=bool(sig(drop("S3_first_delay_step", "S4_last_delay_step"))),
            E5b_go_transition_loss=bool(sig(drop("S4_last_delay_step", "S5_go_window"))),
            E6_noise_overwhelms=bool(A["go_min_pairwise"] > 1e-12 and st["S5_go_window"]["mean"] < GATE_ACC),
            E7_output_decoding_failure=bool(s["A_argmax"]["acc"]["mean"] <= 0.35),
            stage_acc={k: v["mean"] for k, v in st.items()})
    p = rows["6"]
    hyp = (not p["E2_weak_initial_representation"]) and p["stage_acc"]["S5_go_window"] < GATE_ACC and \
          (p["E4_recurrent_communication_loss"] or p["E5_memory_degradation"] or p["E5b_go_transition_loss"])
    W = {cn: {d: s["noisy"][cn][d]["stages"]["S5_go_window"]["mean"] for d in B}
         for cn in ("W_cue_only_0.1", "W_delay_only_0.1", "W_go_only_0.1", "B_train_noise_0.1")}
    return dict(by_delay=rows, H4_passed=bool(hyp), window_localisation_go_acc=W,
                analytic_check_k0={d: (B[d]["U0_dprime_empirical"], B[d]["U0_dprime_analytic"]) for d in B},
                analytic_check_pass=all(abs(B[d]["U0_dprime_empirical"] / B[d]["U0_dprime_analytic"] - 1) < 0.15 for d in B))


def plot(out: Path, summ: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    cols = {"B_train_noise_0.1": "#1f4e79", "B_noise_0.3": "#6a9fd4", "W_cue_only_0.1": "#b5651d",
            "W_delay_only_0.1": "#2e8b57", "W_go_only_0.1": "#8b008b"}
    for ax, d in zip(axes, map(str, DELAYS_AUDIT)):
        for mem, ls in (("dual", "-"), ("none", ":")):
            for cn, c in cols.items():
                a = summ[mem]["noisy"][cn][d]["acc_by_step"]
                ks = np.arange(len(a))
                ax.plot(ks, [x["mean"] for x in a], ls, c=c, marker="o", ms=3, label=f"{cn} ({mem})" if d == "6" else None)
                if mem == "dual":
                    ax.fill_between(ks, [x["ci95"][0] for x in a], [x["ci95"][1] for x in a], color=c, alpha=0.12)
        L = len(summ["dual"]["noisy"]["B_train_noise_0.1"][d]["acc_by_step"])
        ax.axvspan(-0.5, CUE_STEPS - 0.5, color="#ffd27f", alpha=0.25); ax.axvspan(L - GO_STEPS - 0.5, L - 0.5, color="#c8e6c9", alpha=0.4)
        ax.axhline(0.25, c="k", ls=":", lw=0.8); ax.axhline(GATE_ACC, c="r", ls="--", lw=0.8)
        ax.set_xlabel("step k (yellow: cue, green: go window)"); ax.set_title(f"Per-step cue decoding, delay {d}", fontsize=9)
    axes[0].set_ylabel("held-out decoding accuracy (95% CI, dual)"); axes[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "decoding_by_step.png", dpi=130); plt.close(fig); files.append("decoding_by_step.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, d in zip(axes, map(str, DELAYS_AUDIT)):
        T = summ["dual"]["A"][d]["cue_specific_terms_by_step"]
        for nm in T[0]:
            ax.plot([t[nm] for t in T], marker="o", ms=3, label=nm)
        ax.plot(summ["dual"]["A"][d]["r_mean_pairwise_by_step"], "k--", label="r: mean pairwise distance")
        ax.plot(summ["dual"]["noisy"]["B_train_noise_0.1"][d]["trial_sd_by_step"], "r:", label="r: trial SD at sigma 0.1")
        ax.set_yscale("log"); ax.set_xlabel("step k"); ax.set_title(f"Noise-free cue-specific signal by U term, delay {d} (dual)", fontsize=9)
        ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "signal_decomposition.png", dpi=130); plt.close(fig); files.append("signal_decomposition.png")
    return files


def run(out: Path, stage: str) -> dict:
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS_DEV if stage == "dev" else SEEDS_CONFIRM
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        jobs = list(ex.map(job, [(s, m) for s in seeds for m in MEMORIES]))
    summ = summarise(jobs); cls = classify(summ)
    files = plot(out, summ) if stage == "confirm" else []
    save_json(out / f"{stage}_raw.json", jobs)
    save_json(out / f"{stage}_summary.json", dict(summary=summ, classification=cls, plots=files))
    m = manifest(f"experiment_004_{stage}", dict(conditions=CONDITIONS, delays=DELAYS_AUDIT, per_cue=PER_CUE, memories=MEMORIES,
                                                 shrink=SHRINK, gate=GATE_ACC, drop_pp=DROP_PP,
                                                 streams=dict(trials=STREAM_TRIALS, noise=STREAM_NOISE)), list(seeds), t0)
    save_json(out / f"{stage}_manifest.json", m)
    return cls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "confirm"], required=True)
    ap.add_argument("--out", type=Path, default=RESULTS / "experiment_004")
    a = ap.parse_args(argv)
    print(json.dumps(to_jsonable(run(a.out, a.stage)), indent=1)[:5000])


if __name__ == "__main__":
    main()
