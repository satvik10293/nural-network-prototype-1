"""v0.5 alignment check: an independent re-implementation written from the v0.5 specification text,
compared with the frozen implementation (Learner.trial / Network.step) on full learning trials.

Only the random topology arrays (source indices, inhibitory projection v, initial weights) and the
RNG stream construction are taken from the implementation; every equation below is re-written from
docs/NEUROGENESIS_MATHEMATICAL_MODEL_v0.5.md. If the two disagree, the SPECIFICATION is wrong.
Run: PYTHONPATH=. python scripts/v05_reference_check.py
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurogenesis.exp001b import GROUPS, Learner
from neurogenesis.experiment_runner import rng_for
from neurogenesis.tasks import TASK_A, TASK_B, phase_trials

OUT = Path(__file__).resolve().parents[1] / "results" / "v05_analysis"


def sig(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


class Ref:
    """Spec sections 3-9, written independently."""

    def __init__(self, src, v, w, P):
        self.src, self.w, self.P = src.copy(), w.copy(), P
        self.n = src.shape[0]
        self.n_ext, self.n_exc, self.n_inh = 6, 12, 4
        self.inh = np.arange(12, 16)
        self.V = v / v.sum(axis=1, keepdims=True)
        lam = lambda t: math.exp(-1 / t)
        self.lf, self.ls, self.lI = lam(P["tau_f"]), lam(P["tau_s"]), lam(P["tau_I"])
        self.lp, self.lq = lam(P["tau_p"]), lam(P["tau_q"])
        self.le = 0.0 if P["tau_e"] == 0 else lam(P["tau_e"])
        self.lR = lam(P["tau_R"])
        r0 = 0.1   # r_rest_target
        self.b_s = P["T"] * math.log(r0 / (1 - r0)) - (P["beta_f"] + P["beta_s"]) * r0   # c = 0
        # spec 9.1: isolated-neuron rest, then burn-in of 150 zero-input steps
        self.r = np.full(self.n, r0); self.Mf = self.r.copy(); self.Ms = self.r.copy(); self.I = np.zeros(self.n)
        for _ in range(150):
            self.step(np.zeros(6), 0.0)
        self.rest = (self.r.copy(), self.Mf.copy(), self.Ms.copy(), self.I.copy())
        self.x_rest = np.concatenate([np.zeros(6), self.rest[0]])[self.src]
        self.R_bar = 0.25

    def step(self, s, xi):
        P = self.P
        r_prev = self.r
        x = np.concatenate([s, r_prev])[self.src]
        H = (self.w * x).sum(-1) / math.sqrt(x.shape[-1])
        D = np.tanh(H)
        U = D.mean(-1) + P["beta_f"] * self.Mf + P["beta_s"] * self.Ms - P["g_I"] * self.I + self.b_s + xi
        r = sig(U / P["T"])
        uI = self.V @ r_prev[self.inh]
        self.Mf, self.Ms = self.lf * self.Mf + (1 - self.lf) * r, self.ls * self.Ms + (1 - self.ls) * self.Mf
        self.I = self.lI * self.I + (1 - self.lI) * uI
        self.r = r
        return x, r

    def trial(self, cue, ctx, target, delay, learn, nrng):
        P = self.P
        self.r, self.Mf, self.Ms, self.I = (a.copy() for a in self.rest)
        p, q, e = self.x_rest.copy(), self.rest[0].copy(), np.zeros_like(self.w)
        K = 2 + delay + 3
        acc = np.zeros(4); R = 0.0
        for k in range(K):
            s = np.zeros(6); s[4] = ctx
            if k < 2: s[cue] = 1.0
            if k >= K - 3: s[5] = 1.0
            xi = nrng.normal(0.0, P["sigma"], self.n) if (learn and P["sigma"] > 0) else 0.0
            x, r = self.step(s, xi)
            if k >= K - 3:
                acc += r[16:20]
            m = 0.0
            if k == K - 1:
                R = float(int(np.argmax(acc)) == target)
                if learn and P["mode"] == "three_factor":
                    m = P.get("m_sign", 1.0) * (R - self.R_bar)
            if learn and P["mode"] != "none":
                rr, qq = r[:, None, None], q[:, None, None]
                delta = P["A"] * ((p * rr - x * qq) if P["orientation"] == "causal" else (x * qq - p * rr))
                if P["mode"] == "three_factor":
                    if m != 0.0:
                        self.w = np.clip(self.w + P["eta"] * m * e, -2.0, 2.0)
                else:
                    self.w = np.clip(self.w + P.get("m_sign", 1.0) * P["eta"] * delta, -2.0, 2.0)
                e = self.le * e + (1 - self.le) * delta
                p = self.lp * p + (1 - self.lp) * x
                q = self.lq * q + (1 - self.lq) * r
        if learn and P["mode"] == "three_factor":
            self.R_bar = self.lR * self.R_bar + (1 - self.lR) * R
        return int(R)


def compare(seed, g, n_trials=150, ref_overrides=None):
    """ref_overrides: change the reference's orientation / m_sign (used for the orientation-equivalence test)."""
    L = Learner(seed, g)
    net = L.net
    from neurogenesis.exp001b import MEMORY
    bf, bs = MEMORY[g.memory]
    P = dict(T=0.5, beta_f=bf, beta_s=bs, tau_f=4.0, tau_s=24.0, g_I=1.0, tau_I=3.0, tau_p=3.0, tau_q=3.0,
             tau_e=g.tau_e, tau_R=50.0, A=1.0, eta=g.eta, sigma=g.sigma, mode=g.mode, orientation=g.orientation)
    P.update(ref_overrides or {})
    ref = Ref(net.syn.source, net.v, L.w0, P)
    rest_diff = max(float(np.max(np.abs(a - b))) for a, b in
                    zip(ref.rest, (net.rest_state.r, net.rest_state.Mf, net.rest_state.Ms, net.rest_state.I)))
    max_w, mismatch = 0.0, 0
    for ti, task in enumerate((TASK_A, TASK_B)):
        specs = phase_trials(rng_for(seed, 1, ti), n_trials)
        for i, (c, d) in enumerate(specs):
            a = L.trial(int(c), task, int(d), True, rng_for(seed, 2, ti, i))
            b = ref.trial(int(c), task.context, task.target(int(c)), int(d), True, rng_for(seed, 2, ti, i))
            mismatch += int(a != b)
            max_w = max(max_w, float(np.max(np.abs(L.net.syn.weight - ref.w))))
    ev = [(c, d) for c in range(4) for d in (2, 3, 4, 5, 6)]
    eval_mismatch = sum(L.trial(c, TASK_A, d, False, None) != ref.trial(c, 0, TASK_A.target(c), d, False, None)
                        for c, d in ev)
    return dict(seed=seed, group=g.name, eta=g.eta, sigma=g.sigma, rest_max_diff=rest_diff,
                reward_mismatches=mismatch, eval_mismatches=int(eval_mismatch), max_weight_diff=max_w,
                R_bar_diff=abs(L.R_bar - ref.R_bar), dw_norm=float(np.linalg.norm(L.net.syn.weight - L.w0)))


def main():
    byname = {g.name: g for g in GROUPS}
    cases = []
    # frozen 001B hyper-parameters, and a high-eta stress setting so weights move substantially
    for name, eta, sigma in (("C_three_factor", 0.05, 0.1), ("C_v03_orientation", 0.05, 0.1),
                             ("C_three_factor", 0.8, 0.6), ("C_v03_orientation", 0.8, 0.6),
                             ("C_no_eligibility", 0.8, 0.1), ("D_dual_memory", 0.8, 0.3),
                             ("D_fast_memory", 0.8, 0.3), ("B_pairwise", 0.08, 0.0), ("A_fixed", 0.0, 0.0)):
        g = replace(byname[name], eta=eta, sigma=sigma)
        for seed in (1, 2, 3):
            cases.append(compare(seed, g))
    worst = dict(rest=max(c["rest_max_diff"] for c in cases), w=max(c["max_weight_diff"] for c in cases),
                 reward_mismatches=sum(c["reward_mismatches"] for c in cases),
                 eval_mismatches=sum(c["eval_mismatches"] for c in cases),
                 R_bar=max(c["R_bar_diff"] for c in cases))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reference_check.json").write_text(json.dumps(dict(worst=worst, cases=cases), indent=1))
    for c in cases:
        print(c)
    print("WORST", worst)


if __name__ == "__main__":
    main()
