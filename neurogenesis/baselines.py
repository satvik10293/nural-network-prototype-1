"""Simple baselines for 001B, run through the identical trial schedule and evaluation as the groups.

table_bandit      : NON-neural. Q[(context, cue), response] updated from the same scalar reward
                    (alpha 0.1, epsilon 0.1 in training, greedy in evaluation). It shows how easy
                    the task is for a lookup table; it is not a competitor for locality claims.
reservoir_readout : the fixed (non-plastic) dual-memory network plus a linear readout trained with a
                    SUPERVISED label delta rule (uses the correct response, not reward). It measures
                    whether cue information is decodable from the fixed dynamics.
"""
from __future__ import annotations

import numpy as np

from .experiment_runner import rng_for
from .network import Network
from .tasks import GO_STEPS, N_CUES, Task, eval_trials, trial_inputs


class TableBandit:
    def __init__(self, seed: int, alpha: float = 0.1, epsilon: float = 0.1):
        self.Q = np.zeros((2, N_CUES, N_CUES))
        self.alpha, self.eps = alpha, epsilon
        self.rng = rng_for(seed, 50)

    def trial(self, cue, task: Task, delay, learn, noise_rng, record=False) -> int:
        q = self.Q[task.context, cue]
        if learn and self.rng.random() < self.eps:
            choice = int(self.rng.integers(N_CUES))
        else:
            choice = int(np.flatnonzero(q == q.max())[0])
        R = float(choice == task.target(cue))
        if learn:
            q[choice] += self.alpha * (R - q[choice])
        return int(R)

    def evaluate(self, task: Task) -> float:
        return float(np.mean([self.trial(c, task, d, False, None) for c, d in eval_trials()]))

    def weight_stats(self) -> dict:
        return dict(dw_norm=float(np.linalg.norm(self.Q)), saturation=0.0, w_mean=float(self.Q.mean()),
                    w_abs_mean=float(np.abs(self.Q).mean()), finite=bool(np.all(np.isfinite(self.Q))))


class ReservoirReadout:
    def __init__(self, seed: int, lr: float = 0.1):
        from .exp001b import network_config
        self.net = Network(network_config("dual"), rng_for(seed, 0))   # same topology/weights as groups
        n_feat = len(self.net.exc) + 1
        self.W = np.zeros((N_CUES, n_feat)); self.lr = lr

    def features(self, cue, task, delay) -> np.ndarray:
        net = self.net; net.reset()
        seq = trial_inputs(cue, task.context, delay); acc = np.zeros(len(net.exc))
        for k, ext in enumerate(seq):
            _, r = net.step(ext)
            if k >= len(seq) - GO_STEPS:
                acc += r[net.exc]
        return np.r_[acc / GO_STEPS, 1.0]

    def trial(self, cue, task: Task, delay, learn, noise_rng, record=False) -> int:
        h = self.features(cue, task, delay)
        z = self.W @ h; choice = int(np.argmax(z)); y = task.target(cue)
        if learn:
            p = np.exp(z - z.max()); p /= p.sum()
            self.W += self.lr * np.outer(np.eye(N_CUES)[y] - p, h)
        return int(choice == y)

    def evaluate(self, task: Task) -> float:
        return float(np.mean([self.trial(c, task, d, False, None) for c, d in eval_trials()]))

    def weight_stats(self) -> dict:
        return dict(dw_norm=float(np.linalg.norm(self.W)), saturation=0.0, w_mean=float(self.W.mean()),
                    w_abs_mean=float(np.abs(self.W).mean()), finite=bool(np.all(np.isfinite(self.W))))


def run_baseline(name: str, seed: int) -> dict:
    from .exp001b import Group, run_one
    learner = TableBandit(seed) if name == "table_bandit" else ReservoirReadout(seed)
    return run_one(seed, Group(name, "none"), learner=learner)
