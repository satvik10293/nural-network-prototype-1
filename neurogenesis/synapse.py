"""Synapses: fixed sparse connectivity, signal transmission, weight bounds, and plasticity.

Plasticity is the continuous-signal trace-based three-factor rule (model v0.4 section 6).
It is NOT canonical STDP and is NOT biologically validated. The modulator m is a
*globally computed scalar broadcast* (R - R_bar); every other quantity is synapse-local:

  per synapse : w, e, p (presynaptic trace), x (presynaptic rate)
  per neuron  : r (postsynaptic rate), q (postsynaptic trace)
  broadcast   : m (one scalar for the whole network)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ORIENTATIONS = ("causal", "v03")      # v03 = the rule exactly as written in v0.3 (anti-causal)
MODES = ("none", "pairwise", "three_factor")


@dataclass
class SynapseLayer:
    """Dendritic synapses of all neurons. source[n, b, i] indexes the network's source vector
    (external channels first, then neuron rates from the previous step)."""
    source: np.ndarray   # (n, B, N_b) int
    weight: np.ndarray   # (n, B, N_b) float64
    w_max: float

    def __post_init__(self) -> None:
        if self.source.shape != self.weight.shape:
            raise ValueError("source and weight shapes differ")
        self.clip()

    @classmethod
    def random_sparse(cls, rng: np.random.Generator, allowed: list[np.ndarray], branches: int,
                      per_branch: int, w_init: float, w_max: float) -> "SynapseLayer":
        """allowed[n] = source indices neuron n may receive from. Each neuron draws
        branches*per_branch distinct sources without replacement (fixed topology)."""
        n, k = len(allowed), branches * per_branch
        src = np.empty((n, branches, per_branch), dtype=np.int64)
        for j, pool in enumerate(allowed):
            if len(pool) < k:
                raise ValueError(f"neuron {j}: {len(pool)} allowed sources < {k} synapses")
            src[j] = rng.choice(pool, size=k, replace=False).reshape(branches, per_branch)
        w = rng.uniform(-w_init, w_init, size=src.shape)
        return cls(src, w, w_max)

    def transmit(self, source_vector: np.ndarray) -> np.ndarray:
        """Presynaptic signal at every synapse: x[n,b,i] = source_vector[source[n,b,i]]."""
        return source_vector[self.source]

    def clip(self) -> None:
        np.clip(self.weight, -self.w_max, self.w_max, out=self.weight)

    def saturation_fraction(self, tol: float = 0.99) -> float:
        return float(np.mean(np.abs(self.weight) >= tol * self.w_max))

    @property
    def n_synapses(self) -> int:
        return int(self.weight.size)


@dataclass(frozen=True)
class PlasticityParams:
    mode: str = "none"             # none | pairwise | three_factor
    orientation: str = "causal"    # causal | v03
    A: float = 1.0                 # A_plus = A_minus = A (decision D5)
    tau_p: float = 3.0
    tau_q: float = 3.0
    tau_e: float = 8.0             # 0 => lambda_e = 0 (no eligibility memory)
    eta: float = 0.2

    def validate(self) -> None:
        if self.mode not in MODES or self.orientation not in ORIENTATIONS:
            raise ValueError("bad plasticity mode/orientation")
        if self.eta < 0 or self.A < 0 or self.tau_p <= 0 or self.tau_q <= 0 or self.tau_e < 0:
            raise ValueError("bad plasticity parameter")

    @property
    def lambda_p(self) -> float:
        return math.exp(-1 / self.tau_p)

    @property
    def lambda_q(self) -> float:
        return math.exp(-1 / self.tau_q)

    @property
    def lambda_e(self) -> float:
        return 0.0 if self.tau_e == 0 else math.exp(-1 / self.tau_e)


@dataclass
class PlasticityState:
    p: np.ndarray   # presynaptic trace, per synapse (n, B, N_b)
    q: np.ndarray   # postsynaptic trace, per neuron (n,)
    e: np.ndarray   # eligibility, per synapse

    @classmethod
    def at_rest(cls, x_rest: np.ndarray, r_rest: np.ndarray) -> "PlasticityState":
        return cls(x_rest.copy(), r_rest.copy(), np.zeros_like(x_rest))


def pair_term(x: np.ndarray, p: np.ndarray, r: np.ndarray, q: np.ndarray,
              orientation: str, A: float) -> np.ndarray:
    """delta[k] from step-k presynaptic x, trace p[k] (past pre), post r[k], trace q[k] (past post).
    causal: A (p r - x q)  -> pre-before-post potentiates (v0.4 [C2])
    v03   : A (x q - p r)  -> exactly as written in v0.3 (anti-causal)"""
    r_, q_ = r[:, None, None], q[:, None, None]
    if orientation == "causal":
        return A * (p * r_ - x * q_)
    return A * (x * q_ - p * r_)


def plasticity_step(layer: SynapseLayer, st: PlasticityState, x: np.ndarray, r: np.ndarray,
                    m: float, pp: PlasticityParams) -> np.ndarray:
    """One step of learning, strictly in v0.4 order:
      delta[k] -> w[k+1] = clip(w + eta m e[k]) (three-factor) or clip(w + eta delta[k]) (pairwise)
      -> e[k+1], p[k+1], q[k+1].  Returns delta[k] for logging."""
    if pp.mode == "none":
        return np.zeros_like(x)
    delta = pair_term(x, st.p, r, st.q, pp.orientation, pp.A)
    if pp.mode == "three_factor":
        if m != 0.0:
            layer.weight += pp.eta * m * st.e     # uses e[k]: one-step credit lag (stated)
            layer.clip()
    else:  # pairwise: no modulator, no eligibility
        layer.weight += pp.eta * delta
        layer.clip()
    le, lp, lq = pp.lambda_e, pp.lambda_p, pp.lambda_q
    st.e = le * st.e + (1 - le) * delta
    st.p = lp * st.p + (1 - lp) * x
    st.q = lq * st.q + (1 - lq) * r
    return delta
