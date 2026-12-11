"""NEUROGENESIS neuron (model v0.4 = v0.3 + labelled corrections; see docs/MATHEMATICAL_MODEL_v0.4.md).

All functions are vectorised: leading array dimensions index neurons, so the same
code drives a single neuron (Experiment 001A) and the 20-neuron network (001B).
Memory traces are activity filters of the neuron's own output, not episodic memory.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

MODEL_VERSION = "0.4-proposed"


def decay(tau: float) -> float:
    """lambda = exp(-dt/tau) with dt = 1 step (exact zero-order-hold discretisation)."""
    return math.exp(-1.0 / tau)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic; never overflows. Returns values in [0, 1] (float64 rounding)."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


@dataclass(frozen=True)
class NeuronParams:
    branches: int = 2              # B; a_b = 1/B (convex, fixed)
    synapses_per_branch: int = 4   # N_b, equal for all branches
    T: float = 0.5                 # temperature (gain = 1/T)
    beta_f: float = 0.0            # fast-trace coefficient in U
    beta_s: float = 0.0            # slow-trace coefficient in U
    tau_f: float = 4.0
    tau_s: float = 24.0
    g_I: float = 0.0               # inhibition gain (>= 0)
    tau_I: float = 3.0
    branch_bias: float = 0.0       # c_{n,b}
    r_rest_target: float = 0.1     # b_s is derived so the isolated neuron rests here
    b_s_override: float | None = None

    def validate(self) -> None:
        if self.T <= 0:
            raise ValueError("T must be > 0")
        if not (0 < self.tau_f < self.tau_s):
            raise ValueError("require 0 < tau_f < tau_s")
        if self.g_I < 0 or self.tau_I <= 0:
            raise ValueError("require g_I >= 0 and tau_I > 0")
        if self.branches < 1 or self.synapses_per_branch < 1:
            raise ValueError("need >= 1 branch and >= 1 synapse per branch")
        if not 0 < self.r_rest_target < 1:
            raise ValueError("r_rest_target must be in (0, 1)")

    @property
    def lambda_f(self) -> float:
        return decay(self.tau_f)

    @property
    def lambda_s(self) -> float:
        return decay(self.tau_s)

    @property
    def lambda_I(self) -> float:
        return decay(self.tau_I)

    @property
    def beta_total(self) -> float:
        return self.beta_f + self.beta_s

    @property
    def monostable_guaranteed(self) -> bool:
        """Review section 5.4: beta_f + beta_s <= 4T guarantees a unique steady state."""
        return self.beta_total <= 4 * self.T

    @property
    def b_s(self) -> float:
        """Soma bias. Derived so that with zero synaptic drive, zero inhibition and steady
        traces (M_f = M_s = r), the rest rate equals r_rest_target exactly (decision D10)."""
        if self.b_s_override is not None:
            return self.b_s_override
        r0 = self.r_rest_target
        return self.T * logit(r0) - self.beta_total * r0 - math.tanh(self.branch_bias)

    def with_(self, **kw) -> "NeuronParams":
        return replace(self, **kw)


def dendrites(weight: np.ndarray, x: np.ndarray, p: NeuronParams) -> np.ndarray:
    """H = (1/sqrt(N_b)) sum_i w x + c ; D = tanh(H). Shapes (..., B, N_b) -> (..., B)."""
    H = (weight * x).sum(axis=-1) / math.sqrt(p.synapses_per_branch) + p.branch_bias
    return np.tanh(H)


def integrate(D: np.ndarray, Mf: np.ndarray, Ms: np.ndarray, I: np.ndarray,
              p: NeuronParams, noise: np.ndarray | float = 0.0) -> np.ndarray:
    """U = sum_b a_b D_b + beta_f M_f + beta_s M_s - g_I I + b_s + xi, with a_b = 1/B."""
    return D.mean(axis=-1) + p.beta_f * Mf + p.beta_s * Ms - p.g_I * I + p.b_s + noise


def activation(U: np.ndarray, p: NeuronParams) -> np.ndarray:
    return sigmoid(U / p.T)


def update_traces(Mf: np.ndarray, Ms: np.ndarray, r: np.ndarray, p: NeuronParams):
    """Jacobi update: M_f[k+1] from r[k]; M_s[k+1] from M_f[k] (NOT M_f[k+1])."""
    lf, ls = p.lambda_f, p.lambda_s
    return lf * Mf + (1 - lf) * r, ls * Ms + (1 - ls) * Mf


def update_inhibition(I: np.ndarray, u_I: np.ndarray, p: NeuronParams) -> np.ndarray:
    """I[k+1] = lambda_I I[k] + (1-lambda_I) u_I[k]. u_I must be in [0, 1]."""
    lI = p.lambda_I
    return lI * I + (1 - lI) * u_I


def steady_rate(drive: float, p: NeuronParams, inhibition: float = 0.0) -> float:
    """Steady-state r for constant dendritic drive sum_b a_b D_b = `drive` and constant inhibition,
    solving r = sigma((drive + beta r - g_I I + b_s)/T) by bisection. Unique if monostable."""
    def g(r: float) -> float:
        return float(sigmoid(np.array((drive + p.beta_total * r - p.g_I * inhibition + p.b_s) / p.T))) - r
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(lo) * g(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@dataclass
class NeuronState:
    r: np.ndarray
    Mf: np.ndarray
    Ms: np.ndarray
    I: np.ndarray

    @classmethod
    def at_rest(cls, n: int, p: NeuronParams) -> "NeuronState":
        r0 = steady_rate(math.tanh(p.branch_bias), p)
        f = np.full
        return cls(f(n, r0), f(n, r0), f(n, r0), np.zeros(n))

    def copy(self) -> "NeuronState":
        return NeuronState(self.r.copy(), self.Mf.copy(), self.Ms.copy(), self.I.copy())


class Neuron:
    """One neuron with fixed dendritic weights driven by external inputs (Experiment 001A)."""

    def __init__(self, params: NeuronParams, weight: np.ndarray):
        params.validate()
        if weight.shape != (params.branches, params.synapses_per_branch):
            raise ValueError("weight must have shape (B, N_b)")
        self.p = params
        self.weight = np.asarray(weight, dtype=np.float64)
        self.state = NeuronState.at_rest(1, params)

    def step(self, x: np.ndarray, u_I: float = 0.0) -> dict:
        """Advance one step. x: (B, N_b) inputs in [0,1]. Returns all step-k quantities."""
        p, s = self.p, self.state
        D = dendrites(self.weight[None], np.asarray(x, dtype=np.float64)[None], p)
        U = integrate(D, s.Mf, s.Ms, s.I, p)
        r = activation(U, p)
        out = dict(r=float(r[0]), Mf=float(s.Mf[0]), Ms=float(s.Ms[0]), I=float(s.I[0]),
                   U=float(U[0]), D=D[0].tolist())
        s.Mf, s.Ms = update_traces(s.Mf, s.Ms, r, p)
        s.I = update_inhibition(s.I, np.array([u_I]), p)
        s.r = r
        return out

    def run(self, xs: np.ndarray, u_Is: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """xs: (K, B, N_b) or (K,) scalar per step broadcast to all synapses."""
        K = len(xs)
        u_Is = np.zeros(K) if u_Is is None else u_Is
        rec = {k: np.empty(K) for k in ("r", "Mf", "Ms", "I", "U")}
        for k in range(K):
            x = xs[k] if np.ndim(xs[k]) else np.full(self.weight.shape, xs[k])
            o = self.step(x, float(u_Is[k]))
            for key in rec:
                rec[key][k] = o[key]
        return rec
