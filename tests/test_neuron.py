"""Unit and mathematical-invariant tests for the neuron (model v0.4)."""
import math

import numpy as np
import pytest

from neurogenesis.neuron import (Neuron, NeuronParams, dendrites, sigmoid, steady_rate,
                                 update_traces)

P = NeuronParams(T=0.5, tau_f=4, tau_s=24)


def test_sigmoid_stable_at_extremes():
    z = np.array([-1e6, -745.0, -40.0, 0.0, 40.0, 1e6])
    s = sigmoid(z)
    assert np.all(np.isfinite(s)) and np.all((s >= 0) & (s <= 1))
    assert s[3] == 0.5


@pytest.mark.parametrize("bf,bs,gI,T", [(0, 0, 0, .5), (.8, 0, 0, .5), (.8, .8, 1, .5), (.1, .1, 0, 5.0)])
def test_rest_is_exact_fixed_point(bf, bs, gI, T):
    p = P.with_(beta_f=bf, beta_s=bs, g_I=gI, T=T)
    n = Neuron(p, np.ones((2, 4)))
    rec = n.run(np.zeros(100))
    assert np.max(np.abs(rec["r"] - p.r_rest_target)) < 1e-12


def test_dendrite_formula_matches_manual():
    w = np.array([[1.0, -0.5, 0.2, 0.0], [0.3, 0.3, 0.3, 0.3]])
    x = np.array([[1.0, 1.0, 0.5, 0.2], [0.0, 1.0, 1.0, 1.0]])
    D = dendrites(w, x, P)
    manual = np.tanh(np.array([(1 - .5 + .1) / 2, .9 / 2]))
    assert np.allclose(D, manual, atol=1e-15)


def test_traces_are_jacobi_and_impulse_response_is_exact():
    lf, ls = P.lambda_f, P.lambda_s
    Mf = Ms = np.zeros(1)
    r = np.zeros(40); r[0] = 1
    for k in range(40):
        Mf, Ms = update_traces(Mf, Ms, np.array([r[k]]), P)
        n = k + 1
        pred = (1 - ls) * (1 - lf) * (ls ** (n - 1) - lf ** (n - 1)) / (ls - lf) if n >= 2 else 0.0
        assert abs(Ms[0] - pred) < 1e-15
    # Jacobi: M_s[k+1] uses M_f[k] (old), not the freshly updated value
    Mf0, Ms0 = np.array([0.5]), np.array([0.1])
    _, Ms1 = update_traces(Mf0, Ms0, np.array([1.0]), P)
    assert Ms1[0] == pytest.approx(ls * 0.1 + (1 - ls) * 0.5, abs=1e-15)


def test_no_memory_neuron_is_history_independent():
    n1, n2 = Neuron(P, np.ones((2, 4))), Neuron(P, np.ones((2, 4)))
    n1.run(np.full(50, 0.9)); n2.run(np.zeros(50))
    x = np.full((2, 4), 0.7)
    assert n1.step(x)["r"] == n2.step(x)["r"]


def test_memory_neuron_is_history_dependent():
    p = P.with_(beta_f=0.8, beta_s=0.8)
    n1, n2 = Neuron(p, np.ones((2, 4))), Neuron(p, np.ones((2, 4)))
    n1.run(np.full(50, 0.9)); n2.run(np.zeros(50))
    x = np.full((2, 4), 0.7)
    assert n1.step(x)["r"] != n2.step(x)["r"]


def test_inhibition_lowers_rate():
    p = P.with_(g_I=1.0)
    a, b = Neuron(p, np.ones((2, 4))), Neuron(p, np.ones((2, 4)))
    ra = a.run(np.full(200, 0.8))["r"][-1]
    rb = b.run(np.full(200, 0.8), np.full(200, 0.5))["r"][-1]
    assert rb < ra


def test_monostability_bound_and_validation():
    assert P.with_(beta_f=1.0, beta_s=1.0).monostable_guaranteed
    assert not P.with_(beta_f=1.5, beta_s=1.5).monostable_guaranteed
    with pytest.raises(ValueError):
        P.with_(tau_f=30, tau_s=24).validate()
    with pytest.raises(ValueError):
        P.with_(T=0).validate()


def test_steady_rate_solves_fixed_point():
    p = P.with_(beta_f=0.8, beta_s=0.8)
    r = steady_rate(0.4, p)
    assert abs(sigmoid(np.array((0.4 + p.beta_total * r + p.b_s) / p.T)) - r) < 1e-12
