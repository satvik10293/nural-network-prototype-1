"""20-neuron NEUROGENESIS network with synchronous (Jacobi) updates.

Synchronous semantics: every neuron at step k reads ONLY the rate vector r[k-1] that existed
before the step began (a copied snapshot), so no neuron sees a partially updated value.

Populations (indices): excitatory E 0..n_exc-1, inhibitory I next n_inh, output O last n_out.
"Excitatory"/"inhibitory" refers only to the projection type: I neurons provide the
non-negative inhibitory input u_I of every other neuron; dendritic weights stay signed (v0.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .neuron import (NeuronParams, NeuronState, activation, dendrites, integrate,
                     update_inhibition, update_traces)
from .synapse import SynapseLayer


@dataclass(frozen=True)
class NetworkConfig:
    n_ext: int = 6
    n_exc: int = 12
    n_inh: int = 4
    n_out: int = 4
    neuron: NeuronParams = field(default_factory=lambda: NeuronParams(g_I=1.0))
    inh_connection_prob: float = 0.5
    w_init: float = 1.0
    w_max: float = 2.0
    burn_in: int = 150

    @property
    def n(self) -> int:
        return self.n_exc + self.n_inh + self.n_out

    def validate(self) -> None:
        self.neuron.validate()
        if min(self.n_ext, self.n_exc, self.n_inh, self.n_out) < 0:
            raise ValueError("population sizes must be >= 0")


class Network:
    def __init__(self, cfg: NetworkConfig, rng: np.random.Generator):
        cfg.validate()
        self.cfg, p = cfg, cfg.neuron
        n = cfg.n
        self.exc = np.arange(cfg.n_exc)
        self.inh = np.arange(cfg.n_exc, cfg.n_exc + cfg.n_inh)
        self.out = np.arange(cfg.n_exc + cfg.n_inh, n)
        # Source vector layout: [external channels | neuron rates r[k-1]].
        ext_src = np.arange(cfg.n_ext)
        exc_src = cfg.n_ext + self.exc
        allowed = [np.concatenate([ext_src, exc_src[exc_src != cfg.n_ext + j]]) for j in range(n)]
        self.syn = SynapseLayer.random_sparse(rng, allowed, p.branches, p.synapses_per_branch,
                                              cfg.w_init, cfg.w_max)
        # Fixed non-negative inhibitory projections, no self-inhibition, >= 1 input per neuron.
        v = (rng.random((n, cfg.n_inh)) < cfg.inh_connection_prob).astype(np.float64)
        for j, ij in enumerate(self.inh):
            v[ij, j] = 0.0
        for row in range(n):
            if cfg.n_inh and v[row].sum() == 0:
                choices = [j for j in range(cfg.n_inh) if self.inh[j] != row]
                v[row, rng.choice(choices)] = 1.0
        self.v = v
        self.state = NeuronState.at_rest(n, p)
        self.rest_state = self.burn_in()

    # ----- dynamics -------------------------------------------------------------------------
    def inhibitory_input(self, r_prev: np.ndarray) -> np.ndarray:
        """u_I,n = sum_m v_nm r_m[k-1] / sum_m v_nm  (in [0,1] because r in [0,1])."""
        if self.cfg.n_inh == 0:
            return np.zeros(self.cfg.n)
        denom = np.maximum(self.v.sum(axis=1), 1e-12)
        return (self.v @ r_prev[self.inh]) / denom

    def step(self, ext: np.ndarray, noise: np.ndarray | float = 0.0,
             inh_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """One synchronous step. ext: (n_ext,) in [0,1]. Returns (x[k], r[k]).
        inh_scale multiplies u_I (1 = normal, 0 = inhibitory population silenced: ablation only)."""
        p, s = self.cfg.neuron, self.state
        r_prev = s.r.copy()                                   # snapshot: r[k-1]
        source = np.concatenate([np.asarray(ext, dtype=np.float64), r_prev])
        x = self.syn.transmit(source)
        D = dendrites(self.syn.weight, x, p)
        U = integrate(D, s.Mf, s.Ms, s.I, p, noise)
        r = activation(U, p)
        u_I = inh_scale * self.inhibitory_input(r_prev)
        s.Mf, s.Ms = update_traces(s.Mf, s.Ms, r, p)
        s.I = update_inhibition(s.I, u_I, p)
        s.r = r
        return x, r

    def burn_in(self) -> NeuronState:
        """Settle at the network's resting state: zero external input, no noise, no plasticity."""
        zero = np.zeros(self.cfg.n_ext)
        for _ in range(self.cfg.burn_in):
            self.step(zero)
        return self.state.copy()

    def reset(self) -> None:
        self.state = self.rest_state.copy()

    def rest_source_vector(self) -> np.ndarray:
        return np.concatenate([np.zeros(self.cfg.n_ext), self.rest_state.r])

    @property
    def n_trainable(self) -> int:
        return self.syn.n_synapses
