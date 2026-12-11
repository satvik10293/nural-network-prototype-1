"""Experiment 003 scaling: structural checks (no result-dependent thresholds)."""
import numpy as np

from neurogenesis import exp002, exp003_scaling as X


def test_synapses_per_branch_policy():
    assert [X.synapses_per_branch(s, "density") for s in X.SIZES] == [4, 7, 12, 23]
    assert all(X.synapses_per_branch(s, "fanin") == 4 for s in X.SIZES)


def test_population_sizes_and_roles():
    for size, (e, i, o) in X.SIZES.items():
        net = X.make_net(size, "density", 7)
        assert net.cfg.n == size == e + i + o and len(net.out) == 4
        assert len(net.exc) == e and len(net.inh) == i


def test_control_is_original_network():
    assert X.control_identity()["identical"]


def test_fast_fit_matches_exp002_fit():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, 120)
    Xd = rng.normal(0, 1, (120, 7)) + 1.5 * np.eye(4, 7)[y]
    for lam in (1e-4, 1e-1, 10.0):
        a = X.fit_logreg(Xd, y, lam); b = exp002.fit_logreg(Xd, y, lam)
        assert np.allclose(a, b, atol=1e-6)


def test_extreme_configs_are_valid_and_monostable_bound():
    for ov in X.EXTREMES:
        cfg = X.make_config(36, "density", "none", **ov)
        cfg.validate()
        assert cfg.neuron.beta_f + cfg.neuron.beta_s <= 4 * cfg.neuron.T
