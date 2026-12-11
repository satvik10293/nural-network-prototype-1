"""Experiment-validation tests for 001B (structure and fairness, NOT evidence of learning)."""
from dataclasses import replace

import numpy as np

from neurogenesis.exp001b import GROUPS, MEMORY, Learner, network_config, run_one
from neurogenesis.tasks import PHASES, TASK_A, TASK_A_SHIFT, TASK_B, eval_trials, trial_inputs


def test_task_definitions():
    assert TASK_A.mapping == (0, 1, 2, 3) and TASK_B.context == 1 and TASK_A_SHIFT.context == 0
    seq = trial_inputs(2, 1, 4)
    assert seq.shape == (9, 6) and seq[:2, 2].sum() == 2 and seq[:, 4].sum() == 9 and seq[-3:, 5].sum() == 3
    assert len(eval_trials()) == 20 and [n for _, n in PHASES] == [1500, 1500, 1000]


def test_groups_differ_only_in_named_mechanism():
    g = {x.name: x for x in GROUPS}
    def diff(a, b):
        return {k for k in a.__dataclass_fields__ if getattr(a, k) != getattr(b, k) and k not in ("name", "tune_from")}
    assert diff(g["C_three_factor"], g["D_dual_memory"]) == {"memory"}
    assert diff(g["D_fast_memory"], g["D_dual_memory"]) == {"memory"}
    assert diff(g["C_three_factor"], g["C_v03_orientation"]) == {"orientation"}
    assert diff(g["C_three_factor"], g["C_no_eligibility"]) == {"tau_e"}
    assert diff(g["E_replay"], g["E_ctrl_extra_training"]) == {"replay"}
    assert MEMORY["none"] == (0.0, 0.0) and g["C_three_factor"].memory == "none"


def test_same_topology_and_initial_weights_across_groups():
    ws = [Learner(4, g).net.syn for g in GROUPS]
    for s in ws[1:]:
        assert np.array_equal(s.source, ws[0].source) and np.array_equal(s.weight, ws[0].weight)


def test_fixed_group_never_changes_weights_and_eval_freezes_plasticity():
    L = Learner(1, GROUPS[0]); w0 = L.net.syn.weight.copy()
    for i in range(20):
        L.trial(i % 4, TASK_A, 3, True, np.random.default_rng(i))
    assert np.array_equal(L.net.syn.weight, w0)
    L2 = Learner(1, replace(GROUPS[2], eta=0.5, sigma=0.3)); w1 = L2.net.syn.weight.copy()
    L2.evaluate(TASK_A)
    assert np.array_equal(L2.net.syn.weight, w1)


def test_tiny_run_is_deterministic_and_finite():
    g = replace(GROUPS[6], eta=0.2, sigma=0.3)
    short = ((TASK_A, 100), (TASK_B, 100), (TASK_A_SHIFT, 100))
    a, b = run_one(9, g, phases=short), run_one(9, g, phases=short)
    assert a["curve"] == b["curve"] and not a["nonfinite"]
    assert 0 <= a["summary"]["acc_A_after_A"] <= 1
