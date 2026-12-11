"""v0.5: sign of the pair term delta for both orientations, written from the specification equations.

Single synapse, A = 1, tau_p = tau_q = 3 (implemented defaults). Pre x and post r are unit pulses on a
zero background (traces start at 0). Sum of delta over steps 0..K-1 is reported for
  pre-before-post (pre at t_pre, post at t_pre + lag) and post-before-pre (reverse), lag = 1..4,
  and the review's case pre(t=5) -> post(t=7).
Also checks, via the implementation's pair_term, that the two code paths agree with these equations and
that delta = 0 exactly at a rest state where p = x and q = r (constant activity).
Run: PYTHONPATH=. python scripts/v05_plasticity_sign.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from neurogenesis.synapse import pair_term

OUT = Path(__file__).resolve().parents[1] / "results" / "v05_analysis"
K, A, TAU = 20, 1.0, 3.0
LAM = math.exp(-1 / TAU)


def run(x, r, orientation):
    """Equations of v0.5 section 'Plasticity': delta[k] uses p[k], q[k] (traces of steps < k)."""
    p = q = 0.0
    total, code_total = 0.0, 0.0
    for k in range(K):
        if orientation == "causal":
            d = A * (p * r[k] - x[k] * q)
        else:
            d = A * (x[k] * q - p * r[k])
        dc = float(pair_term(np.array([[[x[k]]]]), np.array([[[p]]]), np.array([r[k]]), np.array([q]),
                             orientation, A)[0, 0, 0])
        total += d
        code_total += dc
        p = LAM * p + (1 - LAM) * x[k]
        q = LAM * q + (1 - LAM) * r[k]
    return total, code_total


def pulses(t_pre, t_post):
    x, r = np.zeros(K), np.zeros(K)
    x[t_pre] = 1.0
    r[t_post] = 1.0
    return x, r


def identity_check(n_seq=200, K=12, seed=1):
    """MATHEMATICAL_DERIVATIONS.md section 3: sum of causal delta over a window with constant background
    = A[(xb*q~[K] - rb*p~[K])/(1-lam) + sum_{j<k} (1-lam) lam^(k-1-j) (x~[j] r~[k] - r~[j] x~[k])].
    Returns the max absolute error over random sequences."""
    g = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_seq):
        xb, rb = g.random() * 0.2, g.random() * 0.2
        xt, rt = g.random(K) * 0.3 * (g.random(K) < 0.4), g.random(K) * 0.3 * (g.random(K) < 0.4)
        x, r = xb + xt, rb + rt
        p, q, S = xb, rb, 0.0
        for k in range(K):
            S += A * (p * r[k] - x[k] * q)
            p, q = LAM * p + (1 - LAM) * x[k], LAM * q + (1 - LAM) * r[k]
        C = sum((1 - LAM) * LAM ** (k - 1 - j) * (xt[j] * rt[k] - rt[j] * xt[k]) for k in range(K) for j in range(k))
        pred = A * ((xb * (q - rb) - rb * (p - xb)) / (1 - LAM) + C)
        worst = max(worst, abs(S - pred))
    return worst


def main():
    rows = []
    for lag in (1, 2, 3, 4):
        for order, (tp, tq) in (("pre_before_post", (5, 5 + lag)), ("post_before_pre", (5 + lag, 5))):
            x, r = pulses(tp, tq)
            for o in ("causal", "v03"):
                s, sc = run(x, r, o)
                rows.append(dict(lag=lag, order=order, orientation=o, sum_delta=s, code_sum_delta=sc,
                                 analytic=(1 if (order == "pre_before_post") == (o == "causal") else -1)
                                 * A * (1 - LAM) * LAM ** (lag - 1)))
    x, r = pulses(5, 5)
    simult = {o: run(x, r, o)[0] for o in ("causal", "v03")}
    # rest-state zero: constant x = x0, r = r0 with p = x0, q = r0
    zero = {}
    for o in ("causal", "v03"):
        d = pair_term(np.full((1, 1, 1), 0.083), np.full((1, 1, 1), 0.083), np.array([0.081]),
                      np.array([0.081]), o, A)
        zero[o] = float(d[0, 0, 0])
    max_code_diff = max(abs(r_["sum_delta"] - r_["code_sum_delta"]) for r_ in rows)
    max_analytic_diff = max(abs(r_["sum_delta"] - r_["analytic"]) for r_ in rows)
    ident = identity_check()
    out = dict(identity_max_error=ident, params=dict(A=A, tau_p=TAU, tau_q=TAU, lam=LAM, K=K), rows=rows, simultaneous=simult,
               delta_at_rest=zero, max_code_vs_spec_diff=max_code_diff, max_analytic_diff=max_analytic_diff)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plasticity_sign.json").write_text(json.dumps(out, indent=1))
    for r_ in rows:
        print(f"lag {r_['lag']} {r_['order']:16s} {r_['orientation']:6s} sum_delta={r_['sum_delta']:+.4f} "
              f"analytic={r_['analytic']:+.4f}")
    print("simultaneous", simult, "delta at rest", zero)
    print("timing identity max error", ident)
    print("max |spec - code|", max_code_diff, " max |spec - analytic|", max_analytic_diff)


if __name__ == "__main__":
    main()
