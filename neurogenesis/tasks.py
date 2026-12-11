"""Delayed cue-response association tasks for Experiment 001B (synthetic, controlled).

External channels: 0-3 cue, 4 context, 5 go. Trial = cue (2 steps) -> delay D (no cue)
-> go window (3 steps). The response is the argmax over output-neuron mean rate in the window.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_EXT, CTX, GO = 6, 4, 5
CUE_STEPS, GO_STEPS = 2, 3
DELAYS = (2, 3, 4, 5, 6)
N_CUES = 4


@dataclass(frozen=True)
class Task:
    name: str
    context: int
    mapping: tuple[int, int, int, int]

    def target(self, cue: int) -> int:
        return self.mapping[cue]


TASK_A = Task("A", 0, (0, 1, 2, 3))
TASK_B = Task("B", 1, (2, 3, 0, 1))
TASK_A_SHIFT = Task("A_shift", 0, (1, 0, 2, 3))
PHASES = ((TASK_A, 1500), (TASK_B, 1500), (TASK_A_SHIFT, 1000))
EVAL_TASKS = (TASK_A, TASK_B, TASK_A_SHIFT)


def trial_inputs(cue: int, context: int, delay: int) -> np.ndarray:
    seq = np.zeros((CUE_STEPS + delay + GO_STEPS, N_EXT))
    seq[:CUE_STEPS, cue] = 1.0
    seq[:, CTX] = float(context)
    seq[-GO_STEPS:, GO] = 1.0
    return seq


def phase_trials(rng: np.random.Generator, n: int) -> np.ndarray:
    """(n, 2) int array of (cue, delay), iid uniform."""
    return np.stack([rng.integers(0, N_CUES, n), rng.choice(DELAYS, n)], axis=1)


def eval_trials() -> list[tuple[int, int]]:
    return [(c, d) for c in range(N_CUES) for d in DELAYS]
