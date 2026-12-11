"""Experiment 001B: 20-neuron network, local learning (pre-registered: docs/EXPERIMENT_001_REVISED.md).

No backpropagation anywhere. Communication required for learning, per synapse:
  local  : presynaptic rate x and trace p, postsynaptic rate r and trace q, eligibility e, weight w
  global : one scalar m = R - R_bar broadcast to all plastic synapses at the reward step
           (three-factor groups only). R is computed by comparing the output to the target:
           this is a GLOBALLY COMPUTED teaching signal (decision D6).
Group B (pairwise) uses no task signal at all.
"""
from __future__ import annotations

import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .experiment_runner import manifest, rng_for, save_json
from .metrics import activity_stats, holm_contrasts, peak_rss_mb, trials_to_target
from .network import Network, NetworkConfig
from .neuron import NeuronParams
from .synapse import PlasticityParams, PlasticityState, plasticity_step
from .tasks import EVAL_TASKS, GO_STEPS, PHASES, Task, eval_trials, phase_trials, trial_inputs

MEMORY = {"none": (0.0, 0.0), "fast": (0.8, 0.0), "dual": (0.8, 0.8)}
NEURON_BASE = NeuronParams(T=0.5, tau_f=4.0, tau_s=24.0, g_I=1.0, tau_I=3.0, branches=2,
                           synapses_per_branch=4)
CHECK_EVERY = 100
REPLAY_EVERY, REPLAY_N, BUFFER_PER_PHASE = 10, 5, 64
TAU_R = 50.0
DEV_SEEDS = (101, 102, 103)
GRID_ETA = (0.05, 0.2, 0.8)
GRID_ETA_PAIRWISE = (0.005, 0.02, 0.08)
GRID_SIGMA = (0.1, 0.3, 0.6)


@dataclass(frozen=True)
class Group:
    name: str
    mode: str                 # none | pairwise | three_factor
    memory: str = "none"      # none | fast | dual
    orientation: str = "causal"
    tau_e: float = 8.0
    replay: str = "none"      # none | replay | extra
    eta: float = 0.0
    sigma: float = 0.0
    tune_from: str | None = None   # inherit tuned hyper-parameters from this group


GROUPS = (
    Group("A_fixed", "none"),
    Group("B_pairwise", "pairwise"),
    Group("C_three_factor", "three_factor"),
    Group("C_v03_orientation", "three_factor", orientation="v03"),
    Group("C_no_eligibility", "three_factor", tau_e=0.0),
    Group("D_fast_memory", "three_factor", memory="fast"),
    Group("D_dual_memory", "three_factor", memory="dual"),
    Group("E_replay", "three_factor", memory="dual", replay="replay", tune_from="D_dual_memory"),
    Group("E_ctrl_extra_training", "three_factor", memory="dual", replay="extra", tune_from="D_dual_memory"),
)
TUNED = ("B_pairwise", "C_three_factor", "C_v03_orientation", "C_no_eligibility", "D_fast_memory", "D_dual_memory")


def network_config(memory: str) -> NetworkConfig:
    bf, bs = MEMORY[memory]
    return NetworkConfig(neuron=NEURON_BASE.with_(beta_f=bf, beta_s=bs))


class Learner:
    """One network + one learning rule. Topology/initial weights depend only on the seed."""

    def __init__(self, seed: int, g: Group):
        self.seed, self.g = seed, g
        self.net = Network(network_config(g.memory), rng_for(seed, 0))
        self.w0 = self.net.syn.weight.copy()
        self.pp = PlasticityParams(mode=g.mode, orientation=g.orientation, tau_e=g.tau_e, eta=g.eta)
        self.pp.validate()
        self.R_bar = 0.25
        self.l_R = math.exp(-1 / TAU_R)
        self.x_rest = self.net.syn.transmit(self.net.rest_source_vector())
        self.rate_sum = np.zeros(self.net.cfg.n); self.rate_sq = 0.0; self.rate_n = 0
        self.rate_high = 0; self.rate_low = 0; self.nonfinite = False

    def trial(self, cue: int, task: Task, delay: int, learn: bool,
              noise_rng: np.random.Generator | None, record: bool = False) -> int:
        net, pp = self.net, self.pp
        net.reset()
        pst = PlasticityState.at_rest(self.x_rest, net.rest_state.r)
        seq = trial_inputs(cue, task.context, delay)
        out_sum = np.zeros(len(net.out)); R = 0.0
        for k, ext in enumerate(seq):
            noise = noise_rng.normal(0.0, self.g.sigma, net.cfg.n) if (learn and self.g.sigma > 0) else 0.0
            x, r = net.step(ext, noise)
            if k >= len(seq) - GO_STEPS:
                out_sum += r[net.out]
            m = 0.0
            if k == len(seq) - 1:
                choice = int(np.argmax(out_sum))
                R = float(choice == task.target(cue))
                if learn and pp.mode == "three_factor":
                    m = R - self.R_bar          # global scalar broadcast
            if learn and pp.mode != "none":
                plasticity_step(net.syn, pst, x, r, m, pp)
            if record:
                self.rate_sum += r; self.rate_sq += float((r * r).sum()); self.rate_n += 1
                self.rate_high += int((r > 0.99).sum()); self.rate_low += int((r < 0.01).sum())
                if not np.all(np.isfinite(r)):
                    self.nonfinite = True
        if learn and pp.mode == "three_factor":
            self.R_bar = self.l_R * self.R_bar + (1 - self.l_R) * R
        return int(R)

    def evaluate(self, task: Task) -> float:
        return float(np.mean([self.trial(c, task, d, False, None) for c, d in eval_trials()]))

    def weight_stats(self) -> dict:
        w = self.net.syn.weight
        return dict(dw_norm=float(np.linalg.norm(w - self.w0)), saturation=self.net.syn.saturation_fraction(),
                    w_mean=float(w.mean()), w_abs_mean=float(np.abs(w).mean()), finite=bool(np.all(np.isfinite(w))))


def run_one(seed: int, g: Group, phases=PHASES, evaluate_all: bool = True, learner=None) -> dict:
    """Train through the phases; checkpoint evaluations; return all measurements.
    `learner` lets baselines run through the identical schedule (same trials, same evaluation)."""
    t0 = time.perf_counter()
    L = learner if learner is not None else Learner(seed, g)
    buffer: list[tuple[int, int, Task]] = []
    curve = []
    total = 0
    phase_end = {}
    for pi, (task, n_trials) in enumerate(phases):
        specs = phase_trials(rng_for(seed, 1, pi), n_trials)
        for i, (cue, delay) in enumerate(specs):
            L.trial(int(cue), task, int(delay), True, rng_for(seed, 2, pi, i), record=i >= n_trials - 100)
            total += 1
            if g.replay != "none" and pi > 0 and (i + 1) % REPLAY_EVERY == 0:
                rr = rng_for(seed, 3, pi, i)
                for j in range(REPLAY_N):
                    if g.replay == "replay":
                        c, d, t = buffer[int(rr.integers(len(buffer)))]
                    else:   # matched extra training on the CURRENT task
                        c, d, t = int(rr.integers(4)), int(rr.choice((2, 3, 4, 5, 6))), task
                    L.trial(c, t, d, True, rng_for(seed, 4, pi, i, j))
            if (i + 1) % CHECK_EVERY == 0:
                tasks = EVAL_TASKS if evaluate_all else (task,)
                curve.append(dict(phase=task.name, trial=total, **{t.name: L.evaluate(t) for t in tasks},
                                  **L.weight_stats()))
        phase_end[task.name] = curve[-1]
        buffer += [(int(c), int(d), task) for c, d in specs[-BUFFER_PER_PHASE:]]
    res = dict(seed=seed, group=g.name, eta=g.eta, sigma=g.sigma, curve=curve,
               runtime_s=time.perf_counter() - t0, nonfinite=getattr(L, "nonfinite", False),
               replay_buffer_bytes=len(buffer) * 3 * 8 if g.replay == "replay" else 0)
    if isinstance(L, Learner):
        rate_mean = L.rate_sum / max(L.rate_n, 1)
        res["n_trainable"] = L.net.n_trainable if g.mode != "none" else 0
        res["rates"] = dict(mean=float(rate_mean.mean()),
                          sd=float(math.sqrt(max(L.rate_sq / max(L.rate_n * len(rate_mean), 1) - rate_mean.mean() ** 2, 0))),
                          frac_high=L.rate_high / max(L.rate_n * len(rate_mean), 1),
                          frac_low=L.rate_low / max(L.rate_n * len(rate_mean), 1),
                          per_population=dict(E=float(rate_mean[L.net.exc].mean()), I=float(rate_mean[L.net.inh].mean()),
                                              O=float(rate_mean[L.net.out].mean())))
    if evaluate_all and len(phases) == 3:
        A, B, S = phase_end["A"], phase_end["B"], phase_end["A_shift"]
        ttt = {}
        for name in ("A", "B", "A_shift"):
            pts = [c for c in curve if c["phase"] == name]
            start = pts[0]["trial"] - CHECK_EVERY
            ttt[name] = trials_to_target([c["trial"] - start for c in pts], [c[name] for c in pts])
        res["summary"] = dict(acc_A_after_A=A["A"], acc_A_after_B=B["A"], acc_B_after_B=B["B"],
                              acc_Ashift_after_Ashift=S["A_shift"], acc_B_after_Ashift=S["B"],
                              acc_A_after_Ashift=S["A"], forgetting_A=A["A"] - B["A"],
                              trials_to_target=ttt, saturation_end=S["saturation"], dw_norm_end=S["dw_norm"])
    return res


# ---------------------------------------------------------------------------------------------
def _tune_job(args):
    name, eta, sigma, seed = args
    g = replace(next(x for x in GROUPS if x.name == name), eta=eta, sigma=sigma)
    r = run_one(seed, g, phases=PHASES[:1], evaluate_all=False)
    return name, eta, sigma, seed, r["curve"][-1]["A"]


def _test_job(args):
    g, seed = args
    return run_one(seed, g)


def _baseline_job(args):
    from .baselines import run_baseline
    name, seed = args
    return run_baseline(name, seed)


def tune(workers: int) -> tuple[dict, list]:
    jobs = []
    for name in TUNED:
        etas = GRID_ETA_PAIRWISE if name == "B_pairwise" else GRID_ETA
        jobs += [(name, e, s, sd) for e in etas for s in GRID_SIGMA for sd in DEV_SEEDS]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_tune_job, jobs))
    best = {}
    for name in TUNED:
        etas = GRID_ETA_PAIRWISE if name == "B_pairwise" else GRID_ETA
        scores = []
        for e in etas:              # grid order: eta ascending, then sigma ascending; first max wins
            for s in GRID_SIGMA:
                vals = [r[4] for r in rows if r[0] == name and r[1] == e and r[2] == s]
                scores.append((float(np.mean(vals)), e, s))
        top = max(sc[0] for sc in scores)
        _, e, s = next(sc for sc in scores if sc[0] == top)
        best[name] = dict(eta=e, sigma=s, dev_score=top, grid=scores)
    return best, rows


def run(out: Path, n_seeds: int = 20, skip_tuning: bool = False) -> dict:
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    workers = min(4, os.cpu_count() or 1)
    tuned_path = out / "tuning.json"
    if skip_tuning and tuned_path.exists():
        import json
        best = json.loads(tuned_path.read_text())["best"]
    else:
        best, rows = tune(workers)
        save_json(tuned_path, dict(best=best, rows=rows, dev_seeds=DEV_SEEDS))
    groups = []
    for g in GROUPS:
        src = g.tune_from or g.name
        groups.append(replace(g, eta=best[src]["eta"], sigma=best[src]["sigma"]) if src in best else g)
    seeds = list(range(1, n_seeds + 1))
    with ProcessPoolExecutor(workers) as ex:
        runs = list(ex.map(_test_job, [(g, s) for g in groups for s in seeds]))
        base = list(ex.map(_baseline_job, [(b, s) for b in ("table_bandit", "reservoir_readout") for s in seeds]))
    save_json(out / "runs.json", dict(groups=groups, runs=runs, baselines=base))
    analysis = analyse(runs, base, seeds)
    files = plot(out, runs, base, analysis)
    analysis["plots"] = files
    save_json(out / "analysis.json", analysis)
    write_csv(out / "summary.csv", runs + base)
    m = manifest("exp001b", dict(groups=groups, neuron=NEURON_BASE, memory=MEMORY, phases=[(t, n) for t, n in PHASES],
                                 check_every=CHECK_EVERY, replay=(REPLAY_EVERY, REPLAY_N, BUFFER_PER_PHASE),
                                 tau_R=TAU_R, grids=dict(eta=GRID_ETA, eta_pairwise=GRID_ETA_PAIRWISE, sigma=GRID_SIGMA),
                                 dev_seeds=DEV_SEEDS, workers=workers), seeds, t0)
    m["worker_peak_rss_mb_note"] = "peak_rss_mb is the parent process; workers are separate processes"
    save_json(out / "manifest.json", m)
    return analysis


PRIMARY = {
    "P1_C_minus_A": ("C_three_factor", "A_fixed", "acc_A_after_A", 0.05),
    "P2_C_minus_B": ("C_three_factor", "B_pairwise", "acc_A_after_A", 0.05),
    "P3_D_minus_C": ("D_dual_memory", "C_three_factor", "acc_A_after_A", 0.05),
    "P4_D_minus_Dfast": ("D_dual_memory", "D_fast_memory", "acc_A_after_A", 0.03),
    "P5_E_minus_Ectrl": ("E_replay", "E_ctrl_extra_training", "acc_A_after_B", 0.05),
}
SECONDARY = {
    "C_minus_Cv03": ("C_three_factor", "C_v03_orientation", "acc_A_after_A"),
    "C_minus_Cnoelig": ("C_three_factor", "C_no_eligibility", "acc_A_after_A"),
    "D_minus_C_retention": ("D_dual_memory", "C_three_factor", "acc_A_after_B"),
    "D_minus_C_adaptation": ("D_dual_memory", "C_three_factor", "acc_Ashift_after_Ashift"),
    "E_minus_Ectrl_forgetting": ("E_replay", "E_ctrl_extra_training", "forgetting_A"),
}


def analyse(runs: list, base: list, seeds: list) -> dict:
    by = {}
    for r in runs + base:
        by.setdefault(r["group"], {})[r["seed"]] = r
    keys = ("acc_A_after_A", "acc_A_after_B", "acc_B_after_B", "acc_Ashift_after_Ashift",
            "acc_B_after_Ashift", "acc_A_after_Ashift", "forgetting_A", "saturation_end", "dw_norm_end")
    table = {}
    for gname, d in by.items():
        row = {}
        for k in keys:
            vals = [d[s]["summary"][k] for s in seeds if k in d[s]["summary"]]
            if vals:
                row[k] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)), min=float(np.min(vals)), max=float(np.max(vals)))
        tt = {}
        for t in ("A", "B", "A_shift"):
            vals = [d[s]["summary"]["trials_to_target"][t] for s in seeds]
            tt[t] = dict(reached=int(sum(math.isfinite(v) for v in vals)), median=float(np.median(vals)))
        row["trials_to_target"] = tt
        row["runtime_s_mean"] = float(np.mean([d[s]["runtime_s"] for s in seeds]))
        row["nonfinite_runs"] = int(sum(bool(d[s].get("nonfinite")) for s in seeds))
        if "rates" in d[seeds[0]]:
            row["rates_mean"] = float(np.mean([d[s]["rates"]["mean"] for s in seeds]))
            row["rates_frac_high"] = float(np.mean([d[s]["rates"]["frac_high"] for s in seeds]))
            row["rates_frac_low"] = float(np.mean([d[s]["rates"]["frac_low"] for s in seeds]))
        table[gname] = row

    def diff(a, b, k):
        return np.array([by[a][s]["summary"][k] - by[b][s]["summary"][k] for s in seeds])
    primary = holm_contrasts({n: diff(a, b, k) for n, (a, b, k, _) in PRIMARY.items()},
                             {n: t for n, (_, _, _, t) in PRIMARY.items()}, rng_for(0, 777))
    secondary = {}
    rng = rng_for(0, 778)
    for n, (a, b, k) in SECONDARY.items():
        d = diff(a, b, k)
        from .metrics import paired_bootstrap
        bt = paired_bootstrap(d, rng)
        secondary[n] = dict(mean=float(d.mean()), ci95=[float(x) for x in np.quantile(bt, [0.025, 0.975])])
    chance = 0.25
    decisions = dict(
        P1_local_learning_demonstrated=primary["P1_C_minus_A"]["passed"],
        P2_modulated_eligibility_beats_pairwise=primary["P2_C_minus_B"]["passed"],
        P3_neuron_memory_justified=primary["P3_D_minus_C"]["passed"],
        P4_slow_trace_justified=primary["P4_D_minus_Dfast"]["passed"],
        P5_replay_justified=primary["P5_E_minus_Ectrl"]["passed"],
        C_above_chance_on_test=table["C_three_factor"]["acc_A_after_A"]["mean"] > chance,
    )
    return dict(table=table, primary=primary, secondary=secondary, decisions=decisions, chance=chance)


def write_csv(path: Path, rows: list) -> None:
    cols = ["group", "seed", "eta", "sigma", "acc_A_after_A", "acc_A_after_B", "acc_B_after_B",
            "acc_Ashift_after_Ashift", "acc_B_after_Ashift", "acc_A_after_Ashift", "forgetting_A",
            "saturation_end", "dw_norm_end", "runtime_s"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            s = r.get("summary", {})
            w.writerow([r["group"], r["seed"], r.get("eta"), r.get("sigma"), *[s.get(c) for c in cols[4:13]], r["runtime_s"]])


def plot(out: Path, runs: list, base: list, analysis: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    names = [g.name for g in GROUPS] + ["table_bandit", "reservoir_readout"]
    by = {}
    for r in runs + base:
        by.setdefault(r["group"], []).append(r)
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    cmap = plt.get_cmap("tab20")
    for ti, t in enumerate(("A", "B", "A_shift")):
        ax = axes[ti]
        for gi, name in enumerate(names):
            rs = by[name]
            x = [c["trial"] for c in rs[0]["curve"]]
            y = np.array([[c[t] for c in r["curve"]] for r in rs])
            ax.plot(x, y.mean(0), label=name, color=cmap(gi), lw=1.4)
        for b in (1500, 3000):
            ax.axvline(b, color="k", lw=.5, ls="--")
        ax.axhline(0.25, color="gray", lw=.5, ls=":")
        ax.set_ylabel(f"eval accuracy, task {t}"); ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=7, ncol=3); axes[-1].set_xlabel("training trial (A | B | A_shift); mean over 20 seeds")
    fig.tight_layout(); fig.savefig(out / "learning_curves.png", dpi=130); plt.close(fig); files.append("learning_curves.png")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    metrics = ("acc_A_after_A", "acc_A_after_B", "acc_B_after_B", "acc_Ashift_after_Ashift")
    w = 0.2
    for mi, m in enumerate(metrics):
        means = [analysis["table"][n][m]["mean"] for n in names]
        sds = [analysis["table"][n][m]["sd"] for n in names]
        ax.bar(np.arange(len(names)) + (mi - 1.5) * w, means, w, yerr=sds, label=m, capsize=2)
    ax.axhline(0.25, color="gray", lw=.6, ls=":"); ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8); ax.set_ylim(0, 1.05); ax.legend(fontsize=7)
    ax.set_title("End-of-phase accuracy (mean ± sd, 20 seeds); dotted = chance", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "phase_accuracy.png", dpi=130); plt.close(fig); files.append("phase_accuracy.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    pr = analysis["primary"]
    labels = list(pr)
    ax.errorbar(range(len(labels)), [pr[k]["mean"] for k in labels],
                yerr=[[pr[k]["mean"] - pr[k]["ci_low"] for k in labels], [pr[k]["ci_high"] - pr[k]["mean"] for k in labels]],
                fmt="o", capsize=4)
    ax.scatter(range(len(labels)), [pr[k]["threshold"] for k in labels], marker="_", s=300, color="r", label="pre-registered threshold")
    ax.axhline(0, color="k", lw=.5); ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=20, fontsize=8)
    ax.set_ylabel("paired difference (accuracy)"); ax.set_title("Primary contrasts, Holm-adjusted bootstrap CIs", fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "primary_contrasts.png", dpi=130); plt.close(fig); files.append("primary_contrasts.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    for gi, name in enumerate([g.name for g in GROUPS]):
        rs = by[name]
        x = [c["trial"] for c in rs[0]["curve"]]
        ax.plot(x, np.mean([[c["saturation"] for c in r["curve"]] for r in rs], 0), label=name, color=cmap(gi))
    ax.set_ylabel("fraction |w| >= 0.99 w_max"); ax.set_xlabel("training trial"); ax.legend(fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(out / "weight_saturation.png", dpi=130); plt.close(fig); files.append("weight_saturation.png")
    return files
