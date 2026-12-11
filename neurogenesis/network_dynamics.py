"""Phase 5: dynamics of the fixed-weight 20-neuron network (no learning).

Criteria fixed before running (written with this file, before any result):
  N1 all states finite and r, M_f, M_s, I in [0,1] for every config/pattern/seed (incl. noise)
  N2 after input removal every neuron returns within 0.01 of its rest rate in < 1000 steps
     (monostable configs; beta_f + beta_s = 1.6 < 4T = 2)
  N3 bitwise-identical trajectories for the same seed (reproducibility)
  N4 descriptive only: memory vs no-memory (history effect, recovery time), inhibitory
     population on vs silenced (activity level). No pass/fail claim for N4.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .experiment_runner import manifest, rng_for, save_json
from .metrics import activity_stats, all_finite, within
from .network import Network, NetworkConfig
from .neuron import NeuronParams

BASE = NeuronParams(T=0.5, tau_f=4.0, tau_s=24.0, g_I=1.0, tau_I=3.0)
CONFIGS = {
    "dual_memory_inhibition": (dict(beta_f=0.8, beta_s=0.8), 1.0),
    "no_memory_inhibition": (dict(beta_f=0.0, beta_s=0.0), 1.0),
    "dual_memory_inhibition_silenced": (dict(beta_f=0.8, beta_s=0.8), 0.0),
    "no_memory_inhibition_silenced": (dict(beta_f=0.0, beta_s=0.0), 0.0),
}
SEEDS = [21, 22, 23, 24, 25]
ON, OFF = 200, 800


def patterns(seed: int) -> dict[str, np.ndarray]:
    rng = rng_for(seed, 10)
    const = np.zeros((ON, 6)); const[:, [0, 5]] = 1.0
    rand = (rng.random((ON, 6)) < 0.5).astype(float)
    ramp = np.tile(np.linspace(0, 1, ON)[:, None], (1, 6))
    return {"constant_cue0_go": const, "random_binary": rand, "ramp_all": ramp}


def simulate(net: Network, ext_seq: np.ndarray, inh_scale: float, noise_sd: float = 0.0,
             rng: np.random.Generator | None = None) -> dict:
    net.reset()
    K = len(ext_seq); n = net.cfg.n
    rec = {k: np.empty((K, n)) for k in ("r", "Mf", "Ms", "I")}
    for k in range(K):
        noise = rng.normal(0, noise_sd, n) if noise_sd > 0 else 0.0
        net.step(ext_seq[k], noise, inh_scale=inh_scale)
        s = net.state
        rec["r"][k], rec["Mf"][k], rec["Ms"][k], rec["I"][k] = s.r, s.Mf, s.Ms, s.I
    return rec


def run(out: Path) -> dict:
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    rows, traces = [], {}
    n1 = n2 = n3 = True
    for cname, (mem, inh_scale) in CONFIGS.items():
        cfg = NetworkConfig(neuron=BASE.with_(**mem))
        for seed in SEEDS:
            net = Network(cfg, rng_for(seed, 0))
            rest = net.rest_state.r.copy()
            for pname, pat in patterns(seed).items():
                seq = np.r_[pat, np.zeros((OFF, 6))]
                rec = simulate(net, seq, inh_scale)
                ok_bounds = all_finite(*rec.values()) and all(within(v, 0, 1) for v in rec.values())
                # recovery relative to this configuration's own rest (silenced inhibition shifts rest)
                net_rest = simulate(net, np.zeros((OFF, 6)), inh_scale)["r"][-1]
                dev = np.abs(rec["r"][ON:] - net_rest).max(axis=1)
                bad = np.flatnonzero(dev >= 0.01)
                recovery = float(bad[-1] + 1) if len(bad) else 0.0
                recovered = len(bad) == 0 or bad[-1] + 1 < OFF
                n1 &= ok_bounds; n2 &= recovered and recovery < 1000
                rows.append(dict(config=cname, seed=seed, pattern=pname, bounded_finite=ok_bounds,
                                 recovery_steps=recovery if recovered else "not_recovered",
                                 during_input=activity_stats(rec["r"][:ON]),
                                 E_mean=float(rec["r"][:ON, net.exc].mean()),
                                 I_mean=float(rec["r"][:ON, net.inh].mean()),
                                 O_mean=float(rec["r"][:ON, net.out].mean()),
                                 rest_shift_vs_burn_in=float(np.abs(net_rest - rest).max())))
                if seed == SEEDS[0] and pname == "constant_cue0_go":
                    traces[cname] = rec["r"][:600].tolist()
            # history effect: two histories, identical probe; L2 distance of r at the probe
            h1 = np.r_[np.tile([1., 0, 0, 0, 0, 0], (40, 1)), np.zeros((20, 6))]
            h2 = np.zeros((60, 6)); probe = np.array([[0, 0, 0, 0, 0, 1.0]])
            ra = simulate(net, np.r_[h1, probe], inh_scale)["r"][-1]
            rb = simulate(net, np.r_[h2, probe], inh_scale)["r"][-1]
            # noisy long run (training-level noise) for stability
            noisy = simulate(net, (rng_for(seed, 11).random((5000, 6)) < 0.3).astype(float), inh_scale, 0.6, rng_for(seed, 12))
            n1 &= all_finite(*noisy.values()) and all(within(v, 0, 1) for v in noisy.values())
            # reproducibility: rebuild from the same seed, same input -> bitwise identical
            net2 = Network(cfg, rng_for(seed, 0))
            a = simulate(net2, patterns(seed)["random_binary"], inh_scale)["r"]
            b = simulate(Network(cfg, rng_for(seed, 0)), patterns(seed)["random_binary"], inh_scale)["r"]
            n3 &= bool(np.array_equal(a, b))
            rows.append(dict(config=cname, seed=seed, pattern="history_probe",
                             history_L2_distance=float(np.linalg.norm(ra - rb)),
                             noisy_long_run=activity_stats(noisy["r"])))
    # descriptive comparisons (N4)
    def mean_of(cfg, key, pat=None):
        vals = [r[key] for r in rows if r["config"] == cfg and (pat is None or r["pattern"] == pat) and key in r
                and not isinstance(r[key], str)]
        return float(np.mean(vals)) if vals else None
    comparisons = {c: dict(history_L2=mean_of(c, "history_L2_distance"), recovery_steps=mean_of(c, "recovery_steps"),
                           E_mean_during_input=mean_of(c, "E_mean"), I_mean=mean_of(c, "I_mean"),
                           O_mean=mean_of(c, "O_mean")) for c in CONFIGS}
    files = plot(out, traces)
    summary = dict(N1_bounded_finite=n1, N2_recovers=n2, N3_reproducible=n3,
                   decision="PASS" if (n1 and n2 and n3) else "FAIL", comparisons=comparisons, plots=files)
    save_json(out / "results.json", dict(summary=summary, rows=rows))
    save_json(out / "manifest.json", manifest("network_dynamics", dict(base=BASE, configs=CONFIGS, on=ON, off=OFF), SEEDS, t0))
    print("network dynamics:", summary["decision"], {k: summary[k] for k in ("N1_bounded_finite", "N2_recovers", "N3_reproducible")})
    return summary


def plot(out: Path, traces: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(traces), 1, figsize=(10, 10), sharex=True)
    for ax, (name, r) in zip(axes, traces.items()):
        im = ax.imshow(np.array(r).T, aspect="auto", vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        ax.axvline(ON, color="w", lw=.8, ls="--")
        ax.set_title(f"{name} (seed {SEEDS[0]}): rows 0-11 E, 12-15 I, 16-19 O; input off at dashed line", fontsize=8)
        ax.set_ylabel("neuron")
    axes[-1].set_xlabel("step"); fig.colorbar(im, ax=axes, shrink=0.6, label="rate r")
    fig.savefig(out / "network_activity.png", dpi=130); plt.close(fig)
    return ["network_activity.png"]
