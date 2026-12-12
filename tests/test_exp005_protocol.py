"""Experiment 005 protocol-validation tests.

These check that the CODE matches the PREREGISTRATION and that the instruments measure what they claim.
They are NOT evidence that NEUROGENESIS learns: every network outcome below is either synthetic or computed
on seed 9001 (outside the Experiment 005 dev and confirmatory sets) and is discarded."""
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import neurogenesis.exp005 as X
from neurogenesis.exp001b import GROUPS, Learner
from neurogenesis.experiment_runner import rng_for
from neurogenesis.tasks import TASK_A, trial_inputs

ROOT = Path(__file__).resolve().parents[1]
SMOKE = 9001


def _json_block(doc: str, tag: str) -> dict:
    text = (ROOT / "docs" / doc).read_text()
    m = re.search(rf"<!-- {tag}-BEGIN -->\s*```json\s*(.*?)```\s*<!-- {tag}-END -->", text, re.S)
    assert m, f"{tag} block missing in {doc}"
    return json.loads(m.group(1))


# ---- preregistration <-> code ------------------------------------------------------------------
def test_config_matches_preregistration_block():
    assert _json_block("EXPERIMENT_005_PREREGISTRATION.md", "CONFIG") == json.loads(json.dumps(X.CONFIG))


def test_compute_budget_counts_match_document():
    assert _json_block("EXPERIMENT_005_COMPUTE_BUDGET.md", "COUNTS") == X.budget_counts()


def test_model_files_unchanged_since_f6bd820():
    assert X.model_file_hashes() == X.MODEL_SHA256


def test_cma_version_pinned_and_installed():
    import cma
    req = (ROOT / "requirements.txt").read_text()
    assert f"cma=={X.CONFIG['g2']['cma_version']}" in req
    assert cma.__version__ == X.CONFIG["g2"]["cma_version"]


def test_seeds_and_streams_fresh_and_disjoint():
    prior = {s for grp in X.CONFIG["seeds_prior_used"] for s in grp}
    dev, conf = set(X.CONFIG["seeds_dev"]), set(X.CONFIG["seeds_confirm"])
    assert len(conf) == 20 and len(dev) == 5 and not (dev & conf) and not ((dev | conf) & prior)
    st = X.CONFIG["streams"]
    assert st["topology_and_w0"] == 0                      # required: identical networks to 001B construction
    new = [v for k, v in st.items() if k != "topology_and_w0"]
    assert len(set(new)) == len(new) and not (set(new) & set(X.CONFIG["streams_prior_used"]))


def test_train_and_heldout_delays_disjoint_and_complete():
    g2 = X.CONFIG["g2"]
    assert not set(g2["train_delays"]) & set(g2["heldout_delays"])
    assert sorted(g2["train_delays"] + g2["heldout_delays"]) == [2, 3, 4, 5, 6]


def test_threshold_granularity_is_as_documented():
    n_ho = len(X.CONFIG["g2"]["heldout_delays"]) * 4
    assert n_ho == 8
    assert min(k for k in range(n_ho + 1) if k / n_ho >= X.CONFIG["g2"]["pass"]["heldout_acc_min"]) == 8
    assert max(k for k in range(n_ho + 1) if k / n_ho < X.CONFIG["g2"]["fail"]["heldout_acc_below"]) == 3
    n_ev = 4 * len(X.CONFIG["learning"]["eval_delays"])
    assert min(k for k in range(n_ev + 1) if k / n_ev >= X.CONFIG["learning"]["pass"]["acc_min"]) == 18


def test_cli_refuses_without_approval(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["exp005", "g2"])
    with pytest.raises(SystemExit) as e:
        X.main()
    assert "NOT approved" in str(e.value)


# ---- instruments equal the frozen implementation --------------------------------------------------
@pytest.mark.parametrize("memory", ["none", "dual"])
def test_batch_evaluator_equals_frozen_network(memory):
    net = X.make_net(SMOKE, memory)
    g = np.random.default_rng(0)
    W = g.uniform(-2, 2, (3,) + net.syn.weight.shape)
    ev = X.BatchEval(net, [2, 3, 4, 5, 6])
    S = ev.sums(W)
    w_save = net.syn.weight.copy()
    for p in range(3):
        net.syn.weight[:] = W[p]
        col = 0
        for d in [2, 3, 4, 5, 6]:
            for c in range(4):
                net.reset()
                seq = trial_inputs(c, TASK_A.context, d)
                acc = np.zeros(4)
                for k, ext in enumerate(seq):
                    _, r = net.step(ext)
                    if k >= len(seq) - 3:
                        acc += r[net.out]
                assert np.max(np.abs(acc - S[p, col])) < 1e-12
                assert int(np.argmax(acc)) == int(np.argmax(S[p, col]))
                col += 1
    net.syn.weight[:] = w_save


@pytest.mark.parametrize("name,arm", [("C_three_factor", "causal"), ("C_v03_orientation", "v03"), ("A_fixed", "fixed")])
def test_trainer_equals_frozen_learner(name, arm):
    g = replace(next(x for x in GROUPS if x.name == name), eta=0.8, sigma=0.3)
    L = Learner(SMOKE, g)
    T = X.Trainer(SMOKE, arm, 0.8, 0.3)
    assert np.array_equal(L.net.syn.weight, T.net.syn.weight)
    for i in range(40):
        c, d = i % 4, 2 + i % 5
        a = L.trial(c, TASK_A, d, True, rng_for(SMOKE, 23, i))
        b = T.trial(c, d, True, rng_for(SMOKE, 23, i), rng_for(SMOKE, 24, i))
        assert a == b
    assert np.max(np.abs(L.net.syn.weight - T.net.syn.weight)) < 1e-12 and L.R_bar == T.R_bar


def test_shuffled_reward_uses_random_target_only():
    T = X.Trainer(SMOKE, "shuffled", 0.8, 0.3)
    Tc = X.Trainer(SMOKE, "causal", 0.8, 0.3)
    for i in range(20):
        T.trial(i % 4, 3, True, rng_for(SMOKE, 23, i), rng_for(SMOKE, 24, i))
        Tc.trial(i % 4, 3, True, rng_for(SMOKE, 23, i), rng_for(SMOKE, 24, i))
    assert not np.array_equal(T.net.syn.weight, Tc.net.syn.weight)     # different modulator -> different weights


def test_supervised_update_is_exact_output_gradient():
    """Delta rule = eta * (onehot(target) - onehot(choice)) * dS_o/dw_o, exact for memory none (derivations 6)."""
    T = X.Trainer(SMOKE, "supervised", 1e-6, 0.0)
    net = T.net
    for cue in range(4):
        for d in (2, 3, 4, 5, 6):
            w0 = net.syn.weight.copy()
            T.trial(cue, d, True)
            dw = net.syn.weight - w0
            if np.any(dw):
                break
        if np.any(dw):
            break
    assert np.any(dw), "no wrong trial found on smoke seed"
    t = TASK_A.target(cue)
    oi = net.out[t]
    net.syn.weight[:] = w0

    def S_t(w):
        net.syn.weight[:] = w
        net.reset()
        seq = trial_inputs(cue, TASK_A.context, d)
        s = 0.0
        for k, ext in enumerate(seq):
            _, r = net.step(ext)
            if k >= len(seq) - 3:
                s += r[oi]
        return s
    h = 1e-6
    for (b, i) in [(0, 0), (1, 3), (0, 2)]:
        wp, wm = w0.copy(), w0.copy()
        wp[oi, b, i] += h; wm[oi, b, i] -= h
        fd = (S_t(wp) - S_t(wm)) / (2 * h)
        assert math.isclose(dw[oi, b, i] / 1e-6, fd, rel_tol=1e-5, abs_tol=1e-9)
    net.syn.weight[:] = w0


# ---- G2 objective and selection never touch held-out trials ------------------------------------
def test_objective_ranking_independent_of_divisor_above_6():
    g = np.random.default_rng(1)
    for _ in range(50):
        S = g.random((30, 12, 4)) * 3
        y = g.integers(0, 4, 12)
        correct = (S.argmax(-1) == y).sum(-1)
        m = X.margins(S, y).mean(-1)
        ranks = [tuple(np.argsort(-(correct + m / dv), kind="stable")) for dv in (6.0001, 7, 100)]
        assert ranks[0] == ranks[1] == ranks[2]
        assert np.array_equal(np.argsort(X.objective(S, y), kind="stable"), np.array(ranks[1]))


def test_search_only_evaluates_training_delays(monkeypatch):
    seen = []
    orig = X.BatchEval.sums

    def spy(self, W):
        seen.append(tuple(self.delays))
        return orig(self, W)
    monkeypatch.setattr(X.BatchEval, "sums", spy)
    cfg = json.loads(json.dumps(X.CONFIG)); cfg["g2"]["maxfevals_per_restart"] = 60
    monkeypatch.setattr(X, "CONFIG", cfg)
    net = X.make_net(SMOKE, "none")
    w0 = net.syn.weight.copy()
    tr = X.BatchEval(net, cfg["g2"]["train_delays"])
    res = X.cma_search(net, w0, "a_output_only", tr, tr.target_vector(), SMOKE, 0, X._x0(net, w0, "a_output_only"),
                       cfg["g2"]["maxfevals_per_restart"])
    assert set(seen) == {tuple(cfg["g2"]["train_delays"])}
    assert res["evals"] <= 60 + 14
    xb = np.asarray(res["xbest"])
    assert xb.min() >= -2 and xb.max() <= 2                       # BoundTransform keeps the box


def test_selection_rule_uses_train_objective_and_earliest_tie():
    runs = [dict(fbest=-10.2), dict(fbest=-11.0), dict(fbest=-11.0)]
    assert min(range(3), key=lambda i: (runs[i]["fbest"], i)) == 1


# ---- pre-registered decision rules (synthetic inputs) ------------------------------------------
def _g2rows(accs, level="b_all", train=1.0):
    return [dict(level=level, memory="none", planted=False, heldout_acc=a, train_acc=train) for a in accs]


def test_g2_outcome_rules():
    ok, bad = dict(valid=True), dict(valid=False)
    assert X.g2_outcome(_g2rows([1.0] * 15 + [0.0] * 5), "b_all", "none", bad)["verdict"] == "PASS"
    assert X.g2_outcome(_g2rows([0.875] * 20), "b_all", "none", ok)["verdict"] == "INCONCLUSIVE"
    assert X.g2_outcome(_g2rows([0.375] * 15 + [1.0] * 5, train=0.5), "b_all", "none", ok)["verdict"] == "FAIL_NOT_EXPRESSIBLE"
    assert X.g2_outcome(_g2rows([0.375] * 15 + [1.0] * 5, train=11 / 12), "b_all", "none", ok)["verdict"] == \
        "FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS"
    assert X.g2_outcome(_g2rows([0.375] * 15 + [1.0] * 5), "b_all", "none", bad)["verdict"].startswith("INCONCLUSIVE")
    P, I = dict(verdict="PASS"), dict(verdict="INCONCLUSIVE")
    F, FG = dict(verdict="FAIL_NOT_EXPRESSIBLE"), dict(verdict="FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS")
    assert X.gate_after_g2(P, P) == "PROCEED_G3"
    assert X.gate_after_g2(I, P).startswith("STOP_REPORT")
    assert X.gate_after_g2(P, F).startswith("STOP: architecture")
    assert X.gate_after_g2(I, FG).startswith("STOP_REPORT")
    assert X.gate_after_g2(I, I).startswith("STOP_REPORT")


def test_select_cell_tie_break():
    sc = {(0.05, 0.1): 0.25, (0.8, 0.1): 0.25, (0.8, 0.0): 0.25, (0.2, 0.3): 0.2}
    assert X.select_cell(sc) == (0.8, 0.1)                              # G5: larger eta, then larger sigma
    assert X.select_cell({(0.3, 0.1): 1.0, (30.0, 0.1): 1.0, (0.1, 0.1): 0.9}, prefer_larger_eta=False) == (0.3, 0.1)


def test_control_leak_rule():
    g = np.random.default_rng(9)
    noisy_chance = np.clip(np.round((0.25 + g.normal(0, 0.2, 20)) * 20) / 20, 0, 1)
    assert not X.control_leaks(np.full(20, 0.25))["leak"]
    assert X.control_leaks(np.full(20, 0.6))["leak"]
    assert not X.control_leaks(np.full(20, 0.26))["leak"]               # significant but trivial: not leakage
    # a high-variance control centred on chance must not be flagged merely for leaving a +/-0.05 band
    assert not X.control_leaks(noisy_chance - noisy_chance.mean() + 0.25)["leak"]


def test_lock_mechanism():
    assert X.prereg_config_block() == json.loads(json.dumps(X.CONFIG))
    sha = X.prereg_lock_commit()
    problems = X.check_lock()
    if sha is None:
        assert problems == ["preregistration has no lock commit"]
    else:
        assert problems == [], problems


def test_prereg_text_lock_normalisation():
    """Only the Lock commit line may differ between the lock commit and the locked document."""
    doc = X.PREREG.read_text(encoding="utf-8")
    import re
    pending = re.sub(r"Lock commit: `[^`]*`", "Lock commit: `PENDING`", doc)
    locked = re.sub(r"Lock commit: `[^`]*`", "Lock commit: `" + "a" * 40 + "`", doc)
    assert X.normalise_prereg(pending) == X.normalise_prereg(locked)
    assert X.normalise_prereg(pending.replace("\n", "\r\n")) == X.normalise_prereg(locked)
    assert X.normalise_prereg(locked.replace("≥ 15/20", "≥ 14/20", 1)) != X.normalise_prereg(pending)


def test_g5_decision_logic_on_synthetic_data():
    seeds = X.CONFIG["seeds_confirm"]
    g = np.random.default_rng(3)

    def rows(causal, v03):
        out = []
        for s in seeds:
            for arm, mu in (("fixed", 0.25), ("shuffled", 0.25), ("causal", causal), ("v03", v03)):
                out.append(dict(seed=s, arm=arm, final_acc=float(np.clip(mu + g.normal(0, 0.03), 0, 1))))
        return out
    assert X.g5_analysis(rows(0.6, 0.15))["decision"].startswith("LEARNING DEMONSTRATED (causal")
    assert X.g5_analysis(rows(0.25, 0.25))["decision"].startswith("KILL")
    assert X.g5_analysis(rows(0.6, 0.6))["decision"].startswith("ALARM")
    assert X.g5_analysis(rows(0.15, 0.6))["decision"].startswith("LEARNING DEMONSTRATED (v03")


def test_mutual_information_estimator():
    g = np.random.default_rng(4)
    a = g.integers(0, 4, 1000)
    assert abs(X.mutual_information(a, g.integers(0, 4, 1000), 4, 4)["miller_madow"]) < 0.02
    assert math.isclose(X.mutual_information(a, a, 4, 4)["plugin"], X.entropy_bits(np.bincount(a)), rel_tol=1e-12)


def test_holm_directional_negative_contrast_does_not_block_chain():
    """Regression for the flaw in metrics.holm_contrasts (two-sided ranking + one-sided rejection)."""
    g = np.random.default_rng(7)
    diffs = {"A_neg": -0.4 + g.normal(0, 0.02, 20), "B_pos": 0.4 + g.normal(0, 0.02, 20),
             "C_null": g.normal(0, 0.02, 20)}
    alt = {"A_neg": "greater", "B_pos": "greater", "C_null": "two-sided"}
    out = X.holm_directional(diffs, alt, {"A_neg": 0.05, "B_pos": 0.05, "C_null": 0.0}, rng_for(0, 1), 0.05, 4000)
    assert out["B_pos"]["passed"] and out["B_pos"]["holm_rank"] == 1
    assert not out["A_neg"]["passed"] and out["C_null"]["direction"] == "unresolved"


def test_budget_reallocation_spends_total_evaluations(monkeypatch):
    """Early-terminating restarts must not leave budget unspent (definition of 'full budget')."""
    cfg = json.loads(json.dumps(X.CONFIG))
    cfg["g2"]["maxfevals_per_restart"], cfg["g2"]["total_evals_per_job"] = 50, 200
    monkeypatch.setattr(X, "CONFIG", cfg)
    row = X.g2_job((SMOKE, "none", "a_output_only", False))       # smoke seed; accuracies discarded
    assert row["evals_used"] >= 200 - 14 and row["n_restarts"] >= 3
    assert all(r["maxfevals"] <= 50 for r in row["runs"])
