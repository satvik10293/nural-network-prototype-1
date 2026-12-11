"""v0.5: (1) precise definition of the output-decision failure; (2) stale rest state after learning.

(1) Untrained network, noise-free, Task A, seeds 1-20, memory none/dual, delays 2..6.
    S[o, c, d] = sum over the 3 go-window steps of r_o (o = 4 output neurons, c = cue, d = delay).
    Split S = O[o, d] + C[o, c, d] with O = mean over cues (cue-independent offset) and C the cue term.
    Decision is cue-invariant at delay d if the same o wins for every cue. Sufficient condition:
        margin(d) = O[o1,d] - O[o2,d]  >  2 * max_{o,c} |C[o,c,d]|      (o1, o2 = best two offsets)
    Also reports whether the offset winner equals the winner of the rest rates alone.
(2) After training (frozen 001B hyper-parameters of B_pairwise and C_three_factor, 1500 Task A trials),
    the trial-start state is still the burn-in state of the INITIAL weights. Measure its distance to the
    fixed point of the CURRENT weights and the plasticity drive |delta| at k = 0 with zero input.
Run: PYTHONPATH=. python scripts/v05_decision_and_reset.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v05_rest_state import fixed_point, uI_mat  # noqa: E402

from neurogenesis.exp001b import GROUPS, Learner, network_config
from neurogenesis.experiment_runner import rng_for
from neurogenesis.network import Network
from neurogenesis.synapse import pair_term
from neurogenesis.tasks import GO_STEPS, TASK_A, phase_trials, trial_inputs

OUT = Path(__file__).resolve().parents[1] / "results" / "v05_analysis"
DELAYS = (2, 3, 4, 5, 6)


def decision(seed, memory):
    net = Network(network_config(memory), rng_for(seed, 0))
    S = np.zeros((4, 4, len(DELAYS)))
    for di, d in enumerate(DELAYS):
        for c in range(4):
            net.reset()
            seq = trial_inputs(c, TASK_A.context, d)
            for k, ext in enumerate(seq):
                _, r = net.step(ext)
                if k >= len(seq) - GO_STEPS:
                    S[:, c, di] += r[net.out]
    O = S.mean(axis=1)
    C = S - O[:, None, :]
    rows = []
    for di in range(len(DELAYS)):
        srt = np.sort(O[:, di])[::-1]
        margin = float(srt[0] - srt[1])
        cue_max = float(np.max(np.abs(C[:, :, di])))
        choices = np.argmax(S[:, :, di], axis=0)
        rows.append(dict(delay=DELAYS[di], margin=margin, cue_max=cue_max, sufficient=margin > 2 * cue_max,
                         distinct_choices=int(len(set(choices.tolist()))),
                         acc=float(np.mean(choices == np.array([TASK_A.target(c) for c in range(4)])))))
    rest_out = net.rest_state.r[net.out]
    offset_winner_is_rest_winner = bool(np.argmax(O.mean(1)) == np.argmax(rest_out))
    return dict(seed=seed, memory=memory, rows=rows, rest_out_range=float(np.ptp(rest_out)) * GO_STEPS,
                offset_range=float(np.mean(np.ptp(O, axis=0))),
                go_response_range=float(np.mean(np.ptp(O - GO_STEPS * rest_out[:, None], axis=0))),
                offset_winner_is_rest_winner=offset_winner_is_rest_winner)


def stale(seed, name):
    g = next(x for x in GROUPS if x.name == name)
    g = replace(g, eta={"B_pairwise": 0.005, "C_three_factor": 0.05}[name], sigma=0.1)
    L = Learner(seed, g)
    for i, (c, d) in enumerate(phase_trials(rng_for(seed, 1, 0), 1500)):
        L.trial(int(c), TASK_A, int(d), True, rng_for(seed, 2, 0, i))
    net = L.net
    r_star, res = fixed_point(net, net.rest_state.r.copy())
    dist_r = float(np.max(np.abs(net.rest_state.r - r_star)))
    # plasticity drive at k = 0 with zero input, starting from the stale rest state
    net.reset()
    x, r = net.step(np.zeros(net.cfg.n_ext))
    d0 = pair_term(x, L.x_rest, r, net.rest_state.r, g.orientation, 1.0)
    # same quantity for the untrained network (burn-in residual only)
    net0 = Network(network_config(g.memory), rng_for(seed, 0))
    x0, r0 = net0.step(np.zeros(net0.cfg.n_ext)) if net0.reset() is None else None
    xr0 = net0.syn.transmit(net0.rest_source_vector())
    d00 = pair_term(x0, xr0, r0, net0.rest_state.r, g.orientation, 1.0)
    return dict(seed=seed, group=name, dw_norm=float(np.linalg.norm(net.syn.weight - L.w0)),
                stale_rest_minus_fp_r=dist_r, fp_residual=res,
                delta0_abs_max=float(np.max(np.abs(d0))), delta0_abs_max_untrained=float(np.max(np.abs(d00))),
                first_step_change_r=float(np.max(np.abs(r - net.rest_state.r))))


def main():
    dec = [decision(s, m) for m in ("none", "dual") for s in range(1, 21)]
    summ = {}
    for m in ("none", "dual"):
        R = [x for x in dec if x["memory"] == m]
        rows = [r for x in R for r in x["rows"]]
        summ[m] = dict(
            cells=len(rows),
            cue_invariant_cells=int(sum(r["distinct_choices"] == 1 for r in rows)),
            sufficient_condition_holds=int(sum(r["sufficient"] for r in rows)),
            median_margin=float(np.median([r["margin"] for r in rows])),
            median_cue_max=float(np.median([r["cue_max"] for r in rows])),
            median_ratio_margin_over_cue=float(np.median([r["margin"] / r["cue_max"] for r in rows])),
            mean_acc=float(np.mean([r["acc"] for r in rows])),
            offset_winner_is_rest_winner=int(sum(x["offset_winner_is_rest_winner"] for x in R)),
            mean_rest_offset_range=float(np.mean([x["rest_out_range"] for x in R])),
            mean_go_response_range=float(np.mean([x["go_response_range"] for x in R])))
    st = [stale(s, n) for n in ("B_pairwise", "C_three_factor") for s in (1, 2, 3)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decision_and_reset.json").write_text(json.dumps(dict(decision_summary=summ, decision=dec, stale=st), indent=1))
    print(json.dumps(summ, indent=1))
    for s in st:
        print(s)


if __name__ == "__main__":
    main()
