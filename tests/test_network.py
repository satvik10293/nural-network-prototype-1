"""Network integration tests: synchronous semantics, connectivity, transmission, reproducibility."""
import math

import numpy as np

from neurogenesis.experiment_runner import rng_for
from neurogenesis.network import Network, NetworkConfig
from neurogenesis.neuron import NeuronParams, activation, dendrites, integrate

CFG = NetworkConfig(neuron=NeuronParams(beta_f=.8, beta_s=.8, g_I=1.0))


def net(seed=3, cfg=CFG):
    return Network(cfg, rng_for(seed, 0))


def test_sizes_and_sparse_connectivity():
    n = net()
    assert n.cfg.n == 20 and n.n_trainable == 160
    for j in range(20):
        src = n.syn.source[j].ravel()
        assert len(set(src)) == 8
        assert all(s < 6 or (s - 6) in n.exc for s in src)     # only external + E sources
        assert (6 + j) not in src                               # no self-connection


def test_inhibitory_projections_nonnegative_no_self_at_least_one():
    n = net()
    assert np.all(n.v >= 0)
    for jj, i in enumerate(n.inh):
        assert n.v[i, jj] == 0
    assert np.all(n.v.sum(axis=1) >= 1)
    u = n.inhibitory_input(np.random.default_rng(0).random(20))
    assert np.all((u >= 0) & (u <= 1))


def reference_step(n, ext):
    """Independent per-neuron reference: each neuron reads ONLY the pre-step snapshot."""
    p, s = n.cfg.neuron, n.state
    snap = s.r.copy(); src_vec = np.r_[ext, snap]; r_new = np.empty(20)
    for j in range(20):
        x = src_vec[n.syn.source[j]]
        D = dendrites(n.syn.weight[j][None], x[None], p)
        U = integrate(D, s.Mf[j:j + 1], s.Ms[j:j + 1], s.I[j:j + 1], p)
        r_new[j] = activation(U, p)[0]
    return r_new


def test_synchronous_update_matches_snapshot_reference():
    n = net(); rng = np.random.default_rng(5)
    for _ in range(30):
        ext = (rng.random(6) < .5).astype(float)
        ref = reference_step(n, ext)
        _, r = n.step(ext)
        assert np.allclose(r, ref, atol=1e-14, rtol=0)


def test_gauss_seidel_would_differ():
    """Sanity check that the reference test can detect partially-updated reads."""
    n = net(); ext = np.r_[1.0, 0, 0, 0, 0, 1.0]
    n.step(ext)                     # move away from rest so neighbours differ
    p, s = n.cfg.neuron, n.state
    r_seq = s.r.copy()
    for j in range(20):             # sequential in-place update (wrong semantics)
        x = np.r_[ext, r_seq][n.syn.source[j]]
        U = integrate(dendrites(n.syn.weight[j][None], x[None], p), s.Mf[j:j+1], s.Ms[j:j+1], s.I[j:j+1], p)
        r_seq[j] = activation(U, p)[0]
    assert not np.allclose(r_seq, reference_step(n, ext))


def test_signal_transmission_one_step_delay_and_weights_applied():
    n = net(); n.reset()
    j = 0; b, i = 0, 0
    src = n.syn.source[j, b, i]
    ext = np.zeros(6)
    x0, _ = n.step(ext)
    r_after = n.state.r.copy()
    x1, _ = n.step(ext)
    expected = r_after[src - 6] if src >= 6 else 0.0
    assert x1[j, b, i] == expected
    H = (n.syn.weight[j, b] * x1[j, b]).sum() / math.sqrt(4)
    D = dendrites(n.syn.weight[j:j+1], x1[j:j+1], n.cfg.neuron)
    assert np.isclose(D[0, b], math.tanh(H))


def test_reset_and_reproducibility():
    a, b = net(7), net(7)
    seq = (np.random.default_rng(1).random((100, 6)) < .4).astype(float)
    ra = np.array([a.step(e)[1] for e in seq]); rb = np.array([b.step(e)[1] for e in seq])
    assert np.array_equal(ra, rb)
    a.reset()
    assert np.array_equal(a.state.r, a.rest_state.r)
    ra2 = np.array([a.step(e)[1] for e in seq]); a.reset()
    ra3 = np.array([a.step(e)[1] for e in seq])
    assert np.array_equal(ra2, ra3)


def test_long_noisy_run_bounded_and_finite():
    n = net(); rng = np.random.default_rng(2)
    for _ in range(3000):
        n.step((rng.random(6) < .5).astype(float), rng.normal(0, 1.0, 20))
        s = n.state
        for a in (s.r, s.Mf, s.Ms, s.I):
            assert np.all(np.isfinite(a)) and np.all((a >= 0) & (a <= 1))


def test_returns_to_rest_after_input_removed():
    n = net(); n.reset(); rest = n.rest_state.r.copy()
    for _ in range(200):
        n.step(np.r_[1.0, 0, 0, 0, 0, 1.0])
    for _ in range(1000):
        n.step(np.zeros(6))
    assert np.max(np.abs(n.state.r - rest)) < 1e-3
