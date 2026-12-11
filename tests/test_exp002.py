"""Sanity tests for the Experiment 002 readout pipeline (no network changes involved)."""
import numpy as np

from neurogenesis import exp002
from neurogenesis.exp001b import network_config
from neurogenesis.experiment_runner import rng_for
from neurogenesis.network import Network


def test_logreg_learns_separable_and_not_shuffled():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    X = rng.normal(0, 1, (400, 5)) + 5 * np.eye(4, 5)[y]   # Bayes accuracy ~0.999
    r = exp002.select_and_test(X[:200], y[:200], X[200:300], y[200:300], X[300:], y[300:])
    assert r["test_acc"] > 0.95
    rs = exp002.select_and_test(X[:200], rng.permutation(y[:200]), X[200:300], rng.permutation(y[200:300]), X[300:], y[300:])
    assert rs["test_acc"] < 0.45


def test_logreg_handles_tiny_scale_features():
    """Standardisation must make 1e-4-scale signals on a 0.1 offset usable (the 001B failure mode)."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 300)
    X = 0.1 + 1e-4 * np.eye(4, 6)[y] + 1e-6 * rng.normal(size=(300, 6))
    r = exp002.select_and_test(X[:150], y[:150], X[150:200], y[150:200], X[200:], y[200:])
    assert r["test_acc"] > 0.95


def test_folds_hold_out_delays():
    for f in exp002.folds():
        assert not set(f["test"]) & (set(f["train"]) | set(f["val"]))
        assert not set(f["val"]) & set(f["train"])
        assert len(f["train"]) == 3


def test_forward_runs_do_not_change_network():
    net = Network(network_config("dual"), rng_for(1, 0))
    h = exp002.weight_hash(net)
    exp002.run_trial(net, 2, 4, 0.1, np.random.default_rng(0))
    assert exp002.weight_hash(net) == h
