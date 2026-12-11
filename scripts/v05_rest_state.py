"""v0.5 specification work: network rest state, fixed point, Jacobian and residual analysis.

Read-only analysis of the frozen v0.4-proposed implementation (no model code is changed).
For each seed and memory configuration it:
  1. builds the network exactly as Learner does (rng_for(seed, 0));
  2. solves the network fixed point r* = sigma((Dbar(r*) + beta r* - g_I u_I(r*) + b_s)/T)
     with M_f = M_s = r*, I = u_I(r*) by damped Newton;
  3. compares it with the 150-step burn-in end state (the state every trial starts from);
  4. decomposes U at the fixed point into terms, explaining why rest != r_rest_target;
  5. computes the analytic Jacobian of the full step map z=(r_prev, M_f, M_s, I) -> z' at z*,
     its spectral radius rho, and checks rho against the measured late-time decay of the residual;
  6. multi-start Newton search for additional fixed points (empirical, not a proof);
  7. a worst-case and an actual-weight Lipschitz (infinity-norm) bound on the r-subsystem.
Run: PYTHONPATH=. python scripts/v05_rest_state.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from neurogenesis.exp001b import network_config
from neurogenesis.experiment_runner import rng_for, to_jsonable
from neurogenesis.network import Network
from neurogenesis.neuron import sigmoid

OUT = Path(__file__).resolve().parents[1] / "results" / "v05_analysis"
SEEDS = tuple(range(1, 21))


def parts(net: Network):
    cfg, p = net.cfg, net.cfg.neuron
    n, ne = cfg.n, cfg.n_ext
    src, w = net.syn.source, net.syn.weight
    V = net.v / np.maximum(net.v.sum(axis=1, keepdims=True), 1e-12)   # row-normalised
    return cfg, p, n, ne, src, w, V


def drive(net, r):
    """Dbar_n(r) with zero external input: mean_b tanh(H_nb), and dDbar/dr (n x n)."""
    cfg, p, n, ne, src, w, V = parts(net)
    source = np.concatenate([np.zeros(ne), r])
    H = (w * source[src]).sum(-1) / math.sqrt(p.synapses_per_branch) + p.branch_bias
    D = np.tanh(H)
    J = np.zeros((n, n))
    coef = (1 - D ** 2)[..., None] * w / math.sqrt(p.synapses_per_branch) / p.branches
    rec = src >= ne
    for j in range(n):
        for b in range(p.branches):
            for i in range(p.synapses_per_branch):
                if rec[j, b, i]:
                    J[j, src[j, b, i] - ne] += coef[j, b, i]
    return D.mean(-1), J


def uI_mat(net):
    cfg, p, n, ne, src, w, V = parts(net)
    M = np.zeros((n, n))
    M[:, net.inh] = V
    return M


def fixed_point(net, r0, iters=100):
    cfg, p, n = net.cfg, net.cfg.neuron, net.cfg.n
    Ui = uI_mat(net)
    r = r0.copy()
    for _ in range(iters):
        Db, Jd = drive(net, r)
        U = Db + p.beta_total * r - p.g_I * (Ui @ r) + p.b_s
        s = sigmoid(U / p.T)
        G = r - s
        dG = np.eye(n) - (s * (1 - s) / p.T)[:, None] * (Jd + p.beta_total * np.eye(n) - p.g_I * Ui)
        step = np.linalg.solve(dG, G)
        t = 1.0
        while np.any(r - t * step < 0) or np.any(r - t * step > 1):
            t *= 0.5
        r = r - t * step
        if np.max(np.abs(G)) < 1e-15:
            break
    Db, _ = drive(net, r)
    U = Db + p.beta_total * r - p.g_I * (Ui @ r) + p.b_s
    return r, float(np.max(np.abs(r - sigmoid(U / p.T))))


def step_jacobian(net, r):
    """Jacobian of z' = F(z), z = (r_prev, M_f, M_s, I), at the fixed point (zero input, no noise)."""
    p, n = net.cfg.neuron, net.cfg.n
    _, Jd = drive(net, r)
    s = r * (1 - r) / p.T                     # dr/dU at fixed point (r' = r)
    lf, ls, lI = p.lambda_f, p.lambda_s, p.lambda_I
    Ui = uI_mat(net)
    Z, E = np.zeros((n, n)), np.eye(n)
    dr = [s[:, None] * Jd, s[:, None] * p.beta_f * E, s[:, None] * p.beta_s * E, -s[:, None] * p.g_I * E]
    rows = [dr,
            [(1 - lf) * dr[0], lf * E + (1 - lf) * dr[1], (1 - lf) * dr[2], (1 - lf) * dr[3]],
            [Z, (1 - ls) * E, ls * E, Z],
            [(1 - lI) * Ui, Z, Z, lI * E]]
    return np.block(rows)


def analyse(seed, memory):
    net = Network(network_config(memory), rng_for(seed, 0))
    p, n = net.cfg.neuron, net.cfg.n
    rs = net.rest_state
    r_star, res = fixed_point(net, rs.r.copy())
    Ui = uI_mat(net)
    I_star = Ui @ r_star
    z_star = np.concatenate([r_star, r_star, r_star, I_star])
    z_burn = np.concatenate([rs.r, rs.Mf, rs.Ms, rs.I])
    J = step_jacobian(net, r_star)
    ev = np.linalg.eigvals(J)
    rho = float(np.max(np.abs(ev)))
    # continue iterating from burn-in end, measure late decay ratio of distance to z*
    net.state = rs.copy()
    dists = [float(np.max(np.abs(z_burn - z_star)))]
    rdist = [float(np.max(np.abs(rs.r - r_star)))]
    zero = np.zeros(net.cfg.n_ext)
    for _ in range(400):
        net.step(zero)
        s = net.state
        dists.append(float(np.max(np.abs(np.concatenate([s.r, s.Mf, s.Ms, s.I]) - z_star))))
        rdist.append(float(np.max(np.abs(s.r - r_star))))
    d = np.array(dists)
    win = np.arange(200, 400)          # late window, after fast modes have died out
    ok = d[win] > 1e-14
    ratio = float(np.exp(np.polyfit(win[ok], np.log(d[win][ok]), 1)[0])) if ok.sum() > 10 else float("nan")
    # U decomposition at the fixed point
    Db, _ = drive(net, r_star)
    terms = dict(dendritic=Db, traces=p.beta_total * r_star, inhibition=-p.g_I * I_star,
                 b_s=np.full(n, p.b_s))
    # multistart search for other fixed points
    g = np.random.default_rng(10_000 + seed)
    sols = [r_star]
    for _ in range(40):
        r2, res2 = fixed_point(net, g.random(n))
        if res2 < 1e-10 and all(np.max(np.abs(r2 - q)) > 1e-6 for q in sols):
            sols.append(r2)
    # Lipschitz bounds (infinity norm) of r_prev -> r for the dendritic path only
    Nb, B = p.synapses_per_branch, p.branches
    worst = math.sqrt(Nb) * net.cfg.w_max / (4 * p.T)          # all synapses recurrent, |w| = w_max, tanh' = 1
    rec = net.syn.source >= net.cfg.n_ext
    actual = float(np.max((np.abs(net.syn.weight) * rec).sum((-1, -2)) / math.sqrt(Nb) / B) / (4 * p.T))
    return dict(seed=seed, memory=memory, b_s=p.b_s, r_star_mean=float(r_star.mean()),
                r_star_min=float(r_star.min()), r_star_max=float(r_star.max()),
                r_star_by_pop=dict(E=float(r_star[net.exc].mean()), I=float(r_star[net.inh].mean()),
                                   O=float(r_star[net.out].mean())),
                fp_residual=res, burnin_minus_fp_inf=dists[0], burnin_minus_fp_r_inf=rdist[0], rho=rho,
                rho_pow_150=rho ** 150, measured_late_ratio=ratio,
                leading_eigs=sorted(map(complex, ev), key=lambda e: -abs(e))[:3],
                U_terms_mean={k: float(v.mean()) for k, v in terms.items()},
                U_terms_range={k: [float(v.min()), float(v.max())] for k, v in terms.items()},
                n_fixed_points_found=len(sols), lipschitz_worst=worst, lipschitz_actual_init=actual)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [analyse(s, m) for m in ("dual", "none") for s in SEEDS]
    summ = {}
    for m in ("dual", "none"):
        R = [r for r in rows if r["memory"] == m]
        f = lambda k: [r[k] for r in R]
        summ[m] = dict(
            r_star_mean=float(np.mean(f("r_star_mean"))),
            r_star_range=[float(min(f("r_star_min"))), float(max(f("r_star_max")))],
            fp_residual_max=float(max(f("fp_residual"))),
            burnin_minus_fp_r=[float(min(f("burnin_minus_fp_r_inf"))), float(np.median(f("burnin_minus_fp_r_inf"))), float(max(f("burnin_minus_fp_r_inf")))],
            burnin_minus_fp=[float(min(f("burnin_minus_fp_inf"))), float(np.median(f("burnin_minus_fp_inf"))), float(max(f("burnin_minus_fp_inf")))],
            rho=[float(min(f("rho"))), float(np.median(f("rho"))), float(max(f("rho")))],
            rho_pow_150_median=float(np.median(f("rho_pow_150"))),
            measured_late_ratio=[float(np.nanmin(f("measured_late_ratio"))), float(np.nanmedian(f("measured_late_ratio"))), float(np.nanmax(f("measured_late_ratio")))],
            max_abs_rho_minus_ratio=float(np.nanmax(np.abs(np.array(f("rho")) - np.array(f("measured_late_ratio"))))),
            U_terms_mean={k: float(np.mean([r["U_terms_mean"][k] for r in R])) for k in R[0]["U_terms_mean"]},
            seeds_with_multiple_fixed_points=int(sum(x > 1 for x in f("n_fixed_points_found"))),
            lipschitz_worst=R[0]["lipschitz_worst"],
            lipschitz_actual_init=[float(min(f("lipschitz_actual_init"))), float(max(f("lipschitz_actual_init")))],
            b_s=R[0]["b_s"])
    out = dict(summary=summ, rows=rows,
               note="analysis of frozen v0.4-proposed implementation; seeds as 001B test seeds; rng_for(seed,0)")
    (OUT / "rest_state.json").write_text(json.dumps(to_jsonable(out), indent=1, default=str))
    print(json.dumps(to_jsonable(summ), indent=1, default=str))


if __name__ == "__main__":
    main()
