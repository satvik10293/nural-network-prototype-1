"""Unit tests for connectivity, transmission, bounds and the plasticity rule."""
import numpy as np
import pytest

from neurogenesis.synapse import (PlasticityParams, PlasticityState, SynapseLayer, pair_term,
                                  plasticity_step)


def layer(seed=0):
    rng = np.random.default_rng(seed)
    allowed = [np.array([s for s in range(18) if s != j + 6]) for j in range(5)]
    return SynapseLayer.random_sparse(rng, allowed, 2, 4, 1.0, 2.0), allowed


def test_sparse_sources_distinct_and_allowed():
    L, allowed = layer()
    for j in range(5):
        src = L.source[j].ravel()
        assert len(set(src)) == 8 and set(src) <= set(allowed[j])
    assert np.all(np.abs(L.weight) <= 2.0)


def test_transmit_indexes_source_vector():
    L, _ = layer()
    v = np.arange(18, dtype=float) / 17
    assert np.array_equal(L.transmit(v), v[L.source])


def test_clip_enforces_bounds():
    L, _ = layer(); L.weight[:] = 5.0; L.clip()
    assert np.all(L.weight == 2.0)


def _pulse_sum(orientation, pre_t, post_t):
    lp = lq = np.exp(-1 / 3)
    p = q = 0.0; tot = 0.0
    for k in range(20):
        x = 1.0 if k == pre_t else 0.0; r = 1.0 if k == post_t else 0.0
        tot += pair_term(np.array([[[x]]]), np.array([[[p]]]), np.array([r]), np.array([q]), orientation, 1.0)[0, 0, 0]
        p = lp * p + (1 - lp) * x; q = lq * q + (1 - lq) * r
    return tot


def test_causal_orientation_potentiates_pre_before_post():
    assert _pulse_sum("causal", 5, 7) > 0 and _pulse_sum("causal", 7, 5) < 0


def test_v03_orientation_is_anticausal_and_negated():
    assert _pulse_sum("v03", 5, 7) < 0
    assert _pulse_sum("v03", 5, 7) == pytest.approx(-_pulse_sum("causal", 5, 7))


def test_balanced_rule_has_no_drift_for_independent_rates():
    rng = np.random.default_rng(1); l = np.exp(-1 / 3); p = q = 0.0; acc = []
    for _ in range(100000):
        x, r = rng.uniform(.2, .8), rng.uniform(.3, .9)
        acc.append(pair_term(np.array([[[x]]]), np.array([[[p]]]), np.array([r]), np.array([q]), "causal", 1.0)[0, 0, 0])
        p = l * p + (1 - l) * x; q = l * q + (1 - l) * r
    assert abs(np.mean(acc[100:])) < 0.003


def test_three_factor_uses_previous_eligibility_then_updates_traces():
    L, _ = layer(); w_before = L.weight.copy()
    st = PlasticityState(np.full(L.weight.shape, .3), np.full(5, .2), np.full(L.weight.shape, .1))
    pp = PlasticityParams(mode="three_factor", eta=0.5, tau_e=8)
    x = np.full(L.weight.shape, .9); r = np.full(5, .6)
    delta = plasticity_step(L, st, x, r, m=1.0, pp=pp)
    assert np.allclose(L.weight, np.clip(w_before + 0.5 * 1.0 * 0.1, -2, 2))   # used e[k] = 0.1
    le = pp.lambda_e
    assert np.allclose(st.e, le * 0.1 + (1 - le) * delta)


def test_three_factor_no_change_without_modulator():
    L, _ = layer(); w0 = L.weight.copy()
    st = PlasticityState(np.full(L.weight.shape, .3), np.full(5, .2), np.full(L.weight.shape, .1))
    plasticity_step(L, st, np.full(L.weight.shape, .9), np.full(5, .6), 0.0, PlasticityParams(mode="three_factor"))
    assert np.array_equal(L.weight, w0)


def test_pairwise_applies_delta_directly_and_none_is_inert():
    L, _ = layer(); w0 = L.weight.copy()
    st = PlasticityState(np.full(L.weight.shape, .3), np.full(5, .2), np.zeros(L.weight.shape))
    x = np.full(L.weight.shape, .9); r = np.full(5, .6)
    d = plasticity_step(L, st, x, r, 0.0, PlasticityParams(mode="pairwise", eta=0.01))
    assert np.allclose(L.weight, np.clip(w0 + 0.01 * d, -2, 2))
    w1 = L.weight.copy()
    plasticity_step(L, st, x, r, 1.0, PlasticityParams(mode="none"))
    assert np.array_equal(L.weight, w1)
