"""Experiment 001A: single-neuron dynamics (pre-registered in docs/EXPERIMENT_001_REVISED.md).

This verifies implementation and analytic properties. It is NOT evidence of learning or
intelligence: history dependence follows by construction whenever beta != 0.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np

from .experiment_runner import manifest, rng_for, save_json
from .metrics import all_finite, fit_decay_tau, recovery_time, within
from .neuron import Neuron, NeuronParams, steady_rate

BASE = NeuronParams(T=0.5, tau_f=4.0, tau_s=24.0, tau_I=3.0, branches=2, synapses_per_branch=4)
VARIANTS = {
    "A_no_memory": dict(beta_f=0.0, beta_s=0.0, g_I=0.0),
    "B_fast_only": dict(beta_f=0.8, beta_s=0.0, g_I=0.0),
    "C_dual": dict(beta_f=0.8, beta_s=0.8, g_I=0.0),
    "D_inhibition_only": dict(beta_f=0.0, beta_s=0.0, g_I=1.0),
    "E_dual_inhibition": dict(beta_f=0.8, beta_s=0.8, g_I=1.0),
}
SEEDS = [11, 12, 13, 14, 15]
DRIVE_X = 0.8


def weights_for(seed: int, p: NeuronParams, scale: float = 1.0) -> np.ndarray:
    return rng_for(seed, 1).uniform(-scale, scale, (p.branches, p.synapses_per_branch))


def make(p: NeuronParams, seed: int) -> Neuron:
    return Neuron(p, weights_for(seed, p))


def drive_of(n: Neuron, x: float) -> float:
    """sum_b a_b D_b for constant input x on all synapses."""
    H = n.weight.sum(axis=1) * x / math.sqrt(n.p.synapses_per_branch) + n.p.branch_bias
    return float(np.tanh(H).mean())


def check(name: str, expected: str, measured, passed: bool, **extra) -> dict:
    return dict(test=name, expected=expected, measured=measured, passed=bool(passed), **extra)


def bounds_ok(rec: dict) -> bool:
    return (all_finite(*rec.values()) and within(rec["r"], 0, 1) and within(rec["Mf"], 0, 1)
            and within(rec["Ms"], 0, 1) and within(rec["I"], 0, 1))


def tests_for(vname: str, p: NeuronParams, seed: int, traces: dict) -> list[dict]:
    out = []
    r0 = steady_rate(math.tanh(p.branch_bias), p)
    has_mem = p.beta_total != 0

    # T1 zero input
    n = make(p, seed); rec = n.run(np.zeros(200))
    dev = float(np.max(np.abs(rec["r"] - r0)))
    out.append(check("T1_zero_input", "r stays at rest (|r-r_rest| < 1e-9)", dev, dev < 1e-9 and bounds_ok(rec)))

    # T2 constant input -> unique fixed point
    n = make(p, seed); rec = n.run(np.full(3000, DRIVE_X))
    r_star = steady_rate(drive_of(n, DRIVE_X), p)
    last_step = float(abs(rec["r"][-1] - rec["r"][-2])); err = float(abs(rec["r"][-1] - r_star))
    out.append(check("T2_constant_input", "converges; matches bisection fixed point within 1e-6",
                     dict(final_step_change=last_step, fixed_point_error=err, r_final=float(rec["r"][-1])),
                     last_step < 1e-8 and err < 1e-6 and bounds_ok(rec)))

    # T3 repeated pulses: 5 on / 15 off, x10, then 100 off
    seq = np.concatenate([np.tile(np.r_[np.full(5, DRIVE_X), np.zeros(15)], 10), np.zeros(100)])
    n = make(p, seed); rec = n.run(seq)
    peaks = [float(rec["r"][i * 20:i * 20 + 5].max()) for i in range(10)]
    out.append(check("T3_repeated_pulses", "bounded, finite; per-pulse peaks recorded",
                     dict(pulse_peaks=peaks, peak_change_first_to_last=peaks[-1] - peaks[0]), bounds_ok(rec)))
    if seed == SEEDS[0]:
        traces[f"{vname}/pulses"] = {k: v.tolist() for k, v in rec.items()}

    # T4 input then silence
    seq = np.r_[np.full(100, DRIVE_X), np.zeros(2000)]
    n = make(p, seed); rec = n.run(seq)
    rt = recovery_time(rec["r"], r0, 100, 0.01)
    out.append(check("T4_input_then_silence", "finite recovery < 10*tau_s steps", rt,
                     math.isfinite(rt) and rt < 10 * p.tau_s and bounds_ok(rec)))
    if seed == SEEDS[0]:
        traces[f"{vname}/silence"] = {k: v[:400].tolist() for k, v in rec.items()}

    # T5 identical probe after different histories
    def probe(hist: np.ndarray) -> float:
        n = make(p, seed); n.run(hist); return n.step(np.full(n.weight.shape, DRIVE_X))["r"]
    h1 = np.r_[np.full(50, DRIVE_X), np.zeros(10)]; h2 = np.zeros(60)
    d = abs(probe(h1) - probe(h2))
    if has_mem:
        ok, exp = d >= 0.01, "|dr| >= 0.01 (memory present)"
    else:
        ok, exp = d < 1e-12, "|dr| < 1e-12 (no memory)"
    out.append(check("T5_history_dependence", exp, d, ok))

    # T6/T7 decay constants (pre-registered for beta = 0 variants); realised tau otherwise
    seq = np.r_[np.full(50, DRIVE_X), np.zeros(400)]
    n = make(p, seed); rec = n.run(seq)
    tf = fit_decay_tau(rec["Mf"], r0, 52, 72)
    ts = fit_decay_tau(rec["Ms"], r0, 50 + 60, 50 + 150)
    if not has_mem:
        out.append(check("T6_fast_decay", "fitted tau_f within 2% of 4", tf, abs(tf - p.tau_f) / p.tau_f < 0.02))
        out.append(check("T7_slow_decay", "fitted late-tail tau_s within 5% of 24", ts, abs(ts - p.tau_s) / p.tau_s < 0.05))
    else:
        s = r0 * (1 - r0) / p.T
        out.append(check("T6T7_realised_timescales", "descriptive (feedback lengthens timescales)",
                         dict(fit_tau_Mf=tf, fit_tau_Ms_tail=ts, s_rest=s, s_beta=s * p.beta_total,
                              note="beta_s=0: tau_eff~tau_f/(1-s beta_f) near rest"), True, descriptive=True))

    # T8/T9 inhibition: steady state with constant drive, then constant u_I = 0.1 (and 0.5 sign check)
    if p.g_I > 0:
        for uI, strict in ((0.1, True), (0.5, False)):
            n = make(p, seed)
            rec0 = n.run(np.full(3000, DRIVE_X)); r_base = float(rec0["r"][-1])
            rec1 = n.run(np.full(3000, DRIVE_X), np.full(3000, uI)); r_inh = float(rec1["r"][-1])
            s = r_base * (1 - r_base) / p.T
            pred = -s * p.g_I * uI / (1 - s * p.beta_total)
            meas = r_inh - r_base
            rel = abs(meas - pred) / abs(pred) if pred else math.inf
            name = "T9_memory_x_inhibition" if has_mem else "T8_controlled_inhibition"
            if strict:
                amp_pred = 1 / (1 - s * p.beta_total); amp_meas = meas / (-s * p.g_I * uI)
                out.append(check(name, "dr<0; |dr - linear prediction| <= 15%",
                                 dict(u_I=uI, dr=meas, predicted=pred, rel_error=rel,
                                      amplification_measured=amp_meas, amplification_predicted=amp_pred),
                                 meas < 0 and rel <= 0.15 and bounds_ok(rec1)))
            else:
                out.append(check(name + "_large", "dr < 0 (sign only)", dict(u_I=uI, dr=meas), meas < 0 and bounds_ok(rec1)))
            if seed == SEEDS[0] and strict:
                traces[f"{vname}/inhibition"] = dict(r=np.r_[rec0["r"][-200:], rec1["r"][:400]].tolist(),
                                                     I=np.r_[rec0["I"][-200:], rec1["I"][:400]].tolist())
    return out


def t5b_dual_specific(seed: int) -> dict:
    """Histories with equal M_f at probe for the fast-only neuron; does the dual neuron differ?"""
    pB = BASE.with_(**VARIANTS["B_fast_only"]); pC = BASE.with_(**VARIANTS["C_dual"])
    h1 = np.r_[np.full(40, DRIVE_X), np.zeros(30)]

    def mf_after(p, hist):
        n = make(p, seed); n.run(hist); return float(n.state.Mf[0])
    target = mf_after(pB, h1)
    def h2(a): return np.r_[np.zeros(65), np.full(5, a)]
    lo, hi = 0.0, 1.0
    glo = mf_after(pB, h2(lo)) - target; ghi = mf_after(pB, h2(hi)) - target
    if glo * ghi > 0:
        return check("T5b_dual_specific_history", "constructible", "no amplitude in [0,1] matches M_f", False)
    for _ in range(100):
        mid = (lo + hi) / 2; g = mf_after(pB, h2(mid)) - target
        if g * glo <= 0: hi = mid
        else: lo, glo = mid, g
    a = (lo + hi) / 2

    def probe(p, hist):
        n = make(p, seed); n.run(hist); return n.step(np.full(n.weight.shape, DRIVE_X))["r"]
    dB = abs(probe(pB, h1) - probe(pB, h2(a))); dC = abs(probe(pC, h1) - probe(pC, h2(a)))
    return check("T5b_dual_specific_history", "fast-only |dr| < 1e-6; dual |dr| >= 1e-3",
                 dict(amplitude=a, fast_only_dr=dB, dual_dr=dC), dB < 1e-6 and dC >= 1e-3)


def t10_extremes() -> list[dict]:
    out = []
    grid = [dict(T=T, tau_f=tf, tau_s=ts) for T in (0.05, 5.0) for tf in (1.01, 50.0)
            for ts in (tf + 1, 2000.0)]
    for g in grid:
        for gI in (0.0, 1.0):
            p = BASE.with_(beta_f=2 * g["T"], beta_s=2 * g["T"], g_I=gI, **g)   # beta = 4T boundary
            rng = rng_for(99, int(g["T"] * 100), int(g["tau_f"]), int(g["tau_s"]), int(gI))
            w = rng.choice([-2.0, 2.0], (p.branches, p.synapses_per_branch))
            n = Neuron(p, w)
            xs = np.r_[np.zeros(300), np.ones(700), (rng.random(1000) < 0.5).astype(float)]
            xs = np.stack([np.full(w.shape, v) for v in xs])
            rec = n.run(xs, rng.random(len(xs)))
            out.append(check("T10_extreme_parameters", "finite; r, M_f, M_s, I in [0,1]",
                             dict(params=dict(g, g_I=gI, beta_total=p.beta_total), r_min=float(rec["r"].min()),
                                  r_max=float(rec["r"].max())), bounds_ok(rec)))
    return out


def t11_bistability(traces: dict) -> list[dict]:
    p = BASE.with_(beta_f=1.5, beta_s=1.5, g_I=0.0)
    out = []
    for seed in SEEDS:
        n = make(p, seed); r0 = steady_rate(0.0, p)
        rec = n.run(np.r_[np.full(100, DRIVE_X), np.zeros(1000)])
        latched = bool(abs(rec["r"][-1] - r0) > 0.01)
        out.append(check("T11_bistability_demo", "expected failure mode when beta > 4T (documented, not a fail)",
                         dict(seed=seed, r_rest=r0, r_final=float(rec["r"][-1]), latched=latched), True,
                         descriptive=True))
        if seed == SEEDS[0]:
            traces["bistable/silence"] = dict(r=rec["r"][:400].tolist(), Mf=rec["Mf"][:400].tolist(),
                                              Ms=rec["Ms"][:400].tolist())
    return out


def cost_per_step() -> float:
    n = make(BASE.with_(**VARIANTS["E_dual_inhibition"]), 11)
    x = np.full(n.weight.shape, DRIVE_X); t = time.perf_counter()
    for _ in range(5000): n.step(x, 0.1)
    return (time.perf_counter() - t) / 5000 * 1e6


def plot(out: Path, traces: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    fig, axes = plt.subplots(len(VARIANTS), 1, figsize=(9, 11), sharex=True)
    for ax, v in zip(axes, VARIANTS):
        t = traces[f"{v}/silence"]
        for k in ("r", "Mf", "Ms", "I"):
            ax.plot(t[k], label=k)
        ax.axvline(100, color="k", lw=.5, ls="--"); ax.set_title(f"{v}: input 0.8 for 100 steps, then silence", fontsize=9)
        ax.set_ylim(-0.02, 1.02)
    axes[0].legend(ncol=4, fontsize=8); axes[-1].set_xlabel("step")
    fig.tight_layout(); fig.savefig(out / "trajectories_input_then_silence.png", dpi=130); plt.close(fig); files.append("trajectories_input_then_silence.png")

    fig, axes = plt.subplots(len(VARIANTS), 1, figsize=(9, 11), sharex=True)
    for ax, v in zip(axes, VARIANTS):
        t = traces[f"{v}/pulses"]
        for k in ("r", "Mf", "Ms"):
            ax.plot(t[k], label=k)
        ax.set_title(f"{v}: repeated 5-step pulses", fontsize=9); ax.set_ylim(-0.02, 1.02)
    axes[0].legend(ncol=3, fontsize=8); axes[-1].set_xlabel("step")
    fig.tight_layout(); fig.savefig(out / "trajectories_pulses.png", dpi=130); plt.close(fig); files.append("trajectories_pulses.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    for v in ("D_inhibition_only", "E_dual_inhibition"):
        ax.plot(traces[f"{v}/inhibition"]["r"], label=f"{v} r")
    ax.axvline(200, color="k", lw=.5, ls="--"); ax.set_title("Constant drive; inhibitory input u_I=0.1 switched on at dashed line", fontsize=9)
    ax.set_xlabel("step (relative)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "inhibition_response.png", dpi=130); plt.close(fig); files.append("inhibition_response.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    for k, val in traces["bistable/silence"].items():
        ax.plot(val, label=k)
    ax.axvline(100, color="k", lw=.5, ls="--"); ax.set_title("T11: beta_f+beta_s=3 > 4T=2: latch after input removal (expected failure mode)", fontsize=9)
    ax.legend(fontsize=8); ax.set_xlabel("step")
    fig.tight_layout(); fig.savefig(out / "bistability_latch.png", dpi=130); plt.close(fig); files.append("bistability_latch.png")
    return files


def run(out: Path) -> dict:
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    traces: dict = {}; results = []
    for vname, kw in VARIANTS.items():
        p = BASE.with_(**kw)
        for seed in SEEDS:
            for r in tests_for(vname, p, seed, traces):
                results.append(dict(variant=vname, seed=seed, **r))
    for seed in SEEDS:
        results.append(dict(variant="B_vs_C", seed=seed, **t5b_dual_specific(seed)))
    for r in t10_extremes():
        results.append(dict(variant="extremes", seed=None, **r))
    for r in t11_bistability(traces):
        results.append(dict(variant="bistable_beta3", seed=r["measured"]["seed"], **r))
    gated = [r for r in results if not r.get("descriptive")]
    failures = [r for r in gated if not r["passed"]]
    decision = "PASS" if not failures else ("FAIL" if any("T10" in r["test"] or "bounded" in r["expected"] for r in failures) else "ITERATE")
    files = plot(out, traces)
    summary = dict(decision=decision, n_gated_checks=len(gated), n_failed=len(failures),
                   failed=[(r["variant"], r["seed"], r["test"]) for r in failures],
                   cost_us_per_neuron_step=cost_per_step(), plots=files)
    save_json(out / "results.json", dict(summary=summary, results=results))
    save_json(out / "trajectories_seed11.json", traces)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "seed", "test", "passed", "expected", "measured"])
        for r in results:
            w.writerow([r["variant"], r["seed"], r["test"], r["passed"], r["expected"], r["measured"]])
    save_json(out / "manifest.json", manifest("exp001a", dict(base=BASE, variants=VARIANTS, drive_x=DRIVE_X), SEEDS, t0))
    print(f"001A decision: {decision}; gated checks {len(gated)}, failed {len(failures)}")
    for r in failures:
        print("  FAIL", r["variant"], r["seed"], r["test"], r["measured"])
    return summary
