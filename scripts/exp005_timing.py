"""Experiment 005 compute-budget timing. Measures RUNTIME ONLY: no accuracy, margin or learning outcome is
computed or printed. Uses seed 9001, which is disjoint from the Experiment 005 dev and confirmatory seeds.
Run: PYTHONPATH=. python scripts/exp005_timing.py
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from neurogenesis.exp005 import CONFIG, BatchEval, Trainer, make_net
from neurogenesis.experiment_runner import RESULTS, rng_for
from neurogenesis.tasks import phase_trials

SEED = 9001


def per_eval_ms(memory: str, n_dim: int, reps: int = 30) -> float:
    net = make_net(SEED, memory)
    ev = BatchEval(net, CONFIG["g2"]["train_delays"])
    lam = 4 + int(3 * math.log(n_dim))                  # pycma default population size
    W = np.broadcast_to(net.syn.weight, (lam,) + net.syn.weight.shape).copy()
    ev.sums(W)
    t = time.process_time()
    for _ in range(reps):
        ev.sums(W)
    return (time.process_time() - t) / reps / lam * 1e3


def learning_run_s(arm: str, n_trials: int = 300) -> float:
    T = Trainer(SEED, arm, 0.2, 0.1)
    specs = phase_trials(rng_for(SEED, 22), n_trials)
    t = time.process_time()
    for i, (c, d) in enumerate(specs):
        T.trial(int(c), int(d), True, rng_for(SEED, 23, i), rng_for(SEED, 24, i))
    for _ in range(3):
        T.evaluate()                                       # result discarded
    dt = time.process_time() - t
    per_trial = dt / (n_trials + 60)
    lc = CONFIG["learning"]
    return per_trial * (lc["trials"] + (lc["trials"] // lc["eval_every"] + 1) * 20)


def main():
    out = dict(
        seed=SEED,
        g2_ms_per_evaluation={f"{m}:{n}": per_eval_ms(m, n) for m in ("none", "dual") for n in (32, 160)},
        learning_run_s={arm: learning_run_s(arm) for arm in ("fixed", "causal", "supervised")},
    )
    RESULTS.joinpath("experiment_005").mkdir(parents=True, exist_ok=True)
    (RESULTS / "experiment_005" / "timing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
