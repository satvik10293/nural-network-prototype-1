"""Experiment 005.G4 descriptive report (analysis plan section 2). Reads results/experiment_005/g4.json only.

For each sigma and memory: median and range (min, max) over the 20 confirmatory seeds of every registered measure,
plus the registered figure (MI, reward rate and noise-to-signal ratio against sigma). G4 has no pass/fail rule;
nothing here decides anything, changes a parameter or selects a sigma (all four sigma go forward, preregistration
section 4). The noise-to-signal ratio is computed as registered: (noise SD, sum) / (cue signal of that seed and memory).

Writes results/experiment_005/g4_summary.json, g4_summary.md and g4_summary.png. Does not modify g4.json.
Run:  PYTHONPATH=. python scripts/exp005_g4_report.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiment_005"
MEASURES = [  # (key, label, source)
    ("mi_minus_shuffle", "MI minus shuffle mean (bits) [primary]", "row"),
    ("mi_plugin", "MI plug-in (bits)", "row"),
    ("mi_shuffle_mean", "MI of shuffled labels, mean (bits)", "row"),
    ("mi_miller_madow", "MI Miller-Madow (bits) [secondary]", "row"),
    ("reward_rate", "reward rate", "row"),
    ("sd_step", "noise SD per step (rate)", "row"),
    ("sd_sum", "noise SD of go-window sum", "row"),
    ("cue_signal", "cue signal, noise-free max|C| (per seed x memory)", "signal"),
    ("nsr", "noise-to-signal ratio = sd_sum / cue signal", "derived"),
    ("signal_of_noisy_mean", "cue term of the noisy mean (also reported)", "row"),
]


def summarise(vals):
    a = np.asarray(vals, float)
    return dict(n=int(a.size), median=float(np.median(a)), min=float(a.min()), max=float(a.max()))


def main() -> None:
    raw = (OUT / "g4.json").read_bytes()
    man = json.loads((OUT / "manifest_g4.json").read_text())
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == man["result_sha256"], "g4.json does not match its manifest"
    g4 = json.loads(raw)
    rows, signal = g4["rows"], g4["signal"]
    sigmas = sorted({r["sigma"] for r in rows})
    mems = ["none", "dual"]
    table = {}
    for m in mems:
        for s in sigmas:
            sel = sorted((r for r in rows if r["memory"] == m and r["sigma"] == s), key=lambda r: r["seed"])
            vals = {k: [r[k] for r in sel] for k, _, src in MEASURES if src == "row"}
            vals["cue_signal"] = [signal[f"{m}:{r['seed']}"] for r in sel]
            vals["nsr"] = [r["sd_sum"] / signal[f"{m}:{r['seed']}"] for r in sel]
            table[f"{m}:{s}"] = dict(memory=m, sigma=s, seeds=[r["seed"] for r in sel],
                                     n_trials=sorted({r["n_trials"] for r in sel}),
                                     **{k: summarise(vals[k]) for k, _, _ in MEASURES},
                                     per_seed={k: vals[k] for k, _, _ in MEASURES})
    out = dict(note="Descriptive summary of Experiment 005.G4 (analysis plan section 2). No pass/fail; no decision.",
               source="results/experiment_005/g4.json", source_sha256=sha, run_id=man["telemetry"]["run_id"],
               prereg_lock_commit=man["prereg_lock_commit"], config_sha256=man["config_sha256"],
               measures={k: lab for k, lab, _ in MEASURES}, cells=table)
    (OUT / "g4_summary.json").write_text(json.dumps(out, indent=1) + "\n")

    lines = ["# Experiment 005.G4: descriptive summary (median [min, max] over 20 confirmatory seeds)", "",
             f"Source `results/experiment_005/g4.json` (sha256 `{sha}`), run `{man['telemetry']['run_id']}`, "
             f"lock `{man['prereg_lock_commit']}`. No pass/fail rule exists for G4.", ""]
    for m in mems:
        lines += [f"## memory = {m}", "", "| measure | " + " | ".join(f"σ = {s}" for s in sigmas) + " |",
                  "|---|" + "---|" * len(sigmas)]
        for k, lab, _ in MEASURES:
            cells = [table[f"{m}:{s}"][k] for s in sigmas]
            lines.append(f"| {lab} | " + " | ".join(f"{c['median']:.4g} [{c['min']:.4g}, {c['max']:.4g}]" for c in cells) + " |")
        lines.append(f"| trials per seed | " + " | ".join(str(table[f'{m}:{s}']['n_trials'][0]) for s in sigmas) + " |")
        lines.append("")
    (OUT / "g4_summary.md").write_text("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors, markers, off = {"none": "#257de0", "dual": "#f47230"}, {"none": "o", "dual": "s"}, {"none": -0.08, "dual": 0.08}
    panels = [("mi_minus_shuffle", "MI minus shuffle (bits)"), ("reward_rate", "reward rate"),
              ("nsr", "noise-to-signal ratio (log scale)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=200)
    x = np.arange(len(sigmas))
    for ax, (k, lab) in zip(axes, panels):
        for m in mems:
            med = np.array([table[f"{m}:{s}"][k]["median"] for s in sigmas])
            lo = np.array([table[f"{m}:{s}"][k]["min"] for s in sigmas])
            hi = np.array([table[f"{m}:{s}"][k]["max"] for s in sigmas])
            xs = x + off[m]
            keep = slice(1, None) if k == "nsr" else slice(None)       # NSR is 0 at sigma = 0 (no noise): not on a log axis
            ax.errorbar(xs[keep], med[keep], yerr=[med[keep] - lo[keep], hi[keep] - med[keep]], color=colors[m],
                        marker=markers[m], markersize=6, linewidth=2, capsize=3, elinewidth=1.2,
                        label=f"memory {m}")
        if k == "reward_rate":
            ax.axhline(0.25, color="#888888", linewidth=1, linestyle="--")
            ax.text(0.5, 0.243, "chance 0.25", color="#555555", fontsize=8, ha="center", va="top")
        if k == "nsr":
            ax.set_yscale("log")
            ax.text(0, 0.5, "σ = 0:\nno noise,\nNSR = 0", transform=ax.get_xaxis_transform(), ha="center", va="center",
                    fontsize=8, color="#555555")
            for m in mems:                                                      # direct labels at line ends
                ax.annotate(f"memory {m}", (x[-1] + off[m], table[f"{m}:{sigmas[-1]}"][k]["median"]),
                            xytext=(8, 0), textcoords="offset points", fontsize=8, color="#333333", va="center")
        ax.set_xticks(x, [str(s) for s in sigmas])
        ax.set_xlim(-0.5, len(sigmas) - 0.5 + (0.9 if k == "nsr" else 0))
        ax.set_xlabel("training noise σ")
        ax.set_title(lab, fontsize=10, loc="left")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Experiment 005.G4 (descriptive): median and range over 20 confirmatory seeds", fontsize=11, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "g4_summary.png")
    print(json.dumps({f"{m}:{s}": {k: round(table[f'{m}:{s}'][k]["median"], 6) for k, _, _ in MEASURES}
                      for m in mems for s in sigmas}, indent=1))


if __name__ == "__main__":
    main()
