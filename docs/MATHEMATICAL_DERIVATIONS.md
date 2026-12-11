# NEUROGENESIS v0.5: Mathematical Derivations

Companion to `NEUROGENESIS_MATHEMATICAL_MODEL_v0.5.md`. Equations and notation come from that file.

**Labels:**
- **[PROVED]**: a proof is given here, under the stated assumptions.
- **[NUM]**: numerical evidence, with the script named.
- **[HYP]**, **[UNRESOLVED]**: hypothesis and unresolved, as in the specification.

Every numerical claim was produced by a script in `scripts/` and saved under `results/v05_analysis/`. Stability and boundedness are covered separately in `STABILITY_ANALYSIS.md`.

---

## 1. Soma bias and the isolated-neuron rest [PROVED]

**Setup.** Isolated neuron: zero synaptic drive (x ≡ 0, so H = c), I = 0, no noise. At a steady state M_f = M_s = r. Then

  r = σ( (tanh c + β r + b_s)/T ),  β := β_f + β_s.

Solving for b_s at a chosen r₀ gives b_s = T·logit(r₀) − β r₀ − tanh c. That is `neuron.py:86–92` exactly.

**Uniqueness.** Let g(r) = σ((tanh c + β r + b_s)/T) − r. Then

  g′(r) = (β/T)·σ′(·) − 1 ≤ β/(4T) − 1,

because σ′ ≤ 1/4.

If β ≤ 4T:
- g′ ≤ 0 everywhere, with equality only where σ′ = 1/4 exactly. That is a single point, and only when β = 4T.
- So g is strictly decreasing.
- g(0) > 0 and g(1) < 0, so g has exactly one root.
- That root is r₀ = 0.1, by construction of b_s.

If β > 4T, three roots are possible (latching; v0.3 review §5).

**Scope.** This proves uniqueness for **one isolated neuron**. It does **not** extend to the network: see `STABILITY_ANALYSIS.md` §2, and the correction DOC5 in the specification.

## 2. Why the network rests at about 0.082, not 0.1 [PROVED form; NUM values]

At the network fixed point (spec §8.1), U_n = D̄_n(r*) + β r*_n − g_I I*_n + b_s, with I*_n = Σ_j Ṽ_{nj} r*_{I_j}.

Subtracting the isolated-neuron equation, where U₀ = β r₀ + b_s = T·logit(r₀):

  U_n − U₀ = D̄_n(r*) + β (r*_n − r₀) − g_I I*_n.

Linearise σ(U/T) at r₀ with gain s = r₀(1−r₀)/T = 0.18:

  Δr_n ≈ s·(D̄_n − g_I I*_n) / (1 − sβ).

**Measured means** (`results/v05_analysis/rest_state.json`, seeds 1–20):

| Quantity | none | dual |
|---|---|---|
| D̄ | +0.0007 | +0.0007 |
| −g_I I* | −0.086 | −0.083 |
| Δr predicted | −0.016 | −0.021 |
| Δr measured | −0.014 | −0.018 |

The remaining error is the curvature of σ, which the linearisation ignores.

**Conclusion [PROVED form, NUM values].** The bias derivation sets I = 0, but the I population rests at about 0.08 and inhibits every neuron. That omitted term accounts for the whole difference. Nothing in burn-in or the arithmetic is wrong.

## 3. Plasticity pair term: the general timing identity [PROVED]

**Assumptions:**
- τ_p = τ_q, so λ_p = λ_q = λ.
- A₊ = A₋ = A.
- Constant background rates x̄ and r̄.
- Traces start at background: p[0] = x̄, q[0] = r̄.

Write deviations x = x̄ + x̃, r = r̄ + r̃, p = x̄ + p̃, q = r̄ + q̃. Then for the **causal** orientation, summed over a window k = 0…K−1:

```
Σ_k δ[k] = A · [ ( x̄ q̃[K] − r̄ p̃[K] ) / (1−λ)                                    (first order: "rate" term)
               + Σ_{k} Σ_{j<k} (1−λ) λ^{k−1−j} ( x̃[j] r̃[k] − r̃[j] x̃[k] ) ]          (second order: "timing" term)
```

**Proof sketch.**
1. Expand δ = A(p r − x q). The constant terms cancel because A₊ = A₋.
2. The linear terms are x̄(r̃ − q̃) + r̄(p̃ − x̃).
3. From the trace recursion, Σ_{k<K}(r̃[k] − q̃[k]) = (q̃[K] − q̃[0])/(1−λ), and likewise for p̃.
4. The quadratic terms p̃ r̃ − x̃ q̃ become the double sum, because p̃[k] = Σ_{j<k} (1−λ) λ^{k−1−j} x̃[j].

The identity was checked numerically against direct summation on 200 random sequences with background. The maximum error is stored in `results/v05_analysis/plasticity_sign.json` (`identity_max_error`) and checked by `tests/test_v05_spec.py::test_timing_identity`. The **v03** orientation is the same expression with the opposite sign.

**Consequences [PROVED]:**
1. **The timing term is antisymmetric** under exchanging pre and post. Pre-before-post contributes +, post-before-pre contributes −, for the causal orientation. v03 reverses both.
2. **Zero lag contributes nothing.** The double sum runs over j < k only. Activity in x and r *in the same step* produces no timing term under either orientation.
3. **Unit pulses on zero background, lag L ≥ 1:** Σδ = ±A(1−λ)λ^{L−1}. At τ = 3: L = 1 gives 0.2835, L = 2 gives 0.2031 (the v0.3 review's P2 value), L = 3 gives 0.1455. Reproduced exactly by `scripts/v05_plasticity_sign.py`.
4. **There is a non-timing first-order term.** If a trial ends while the presynaptic trace is still elevated (p̃[K] > 0), the causal rule *depresses* by A r̄ p̃[K]/(1−λ), whatever the postsynaptic timing. If the postsynaptic trace is still elevated, it potentiates by A x̄ q̃[K]/(1−λ). v03 flips both.
   - External channels rest at 0, so x̄ = 0 for them and only the depression term survives. The context channel jumps from 0 to ctx at k = 0, so it counts as a deviation, not as background.
   - With resting rates r̄ ≈ 0.08, this term need not be small next to the timing term. **[HYP]:** it may bias 001B weight changes independently of cue–response timing. Untested.
5. **At an exact steady state, δ = 0.** Constant x and r give p = x and q = r, hence δ = A(x r − x r) = 0, for both orientations.
   - In the untrained network δ[0] = 0 exactly at trial start (`decision_and_reset.json`).
   - After learning the rest state is stale (spec §8.3), so δ[0] ≠ 0: about 1e-4 for pairwise and about 1e-6 for three-factor.

**What this identity covers.**
- It is exact for the plain sum Σδ, which is the *pairwise* rule's total update when no clipping occurs.
- The three-factor update uses e[K−1], an exponentially weighted (λ_e) sum of δ[0…K−2], so the weights differ. The sign structure (antisymmetry, zero-lag cancellation) carries over term by term; the exact magnitudes do not.
- It assumes τ_p = τ_q, which holds in all frozen experiments (both 3).

## 3a. Orientation equivalence [PROVED]

From the two pair terms:
- causal: δ_c = A₊ p r − A₋ x q;
- v03: δ_v = A₊ x q − A₋ p r.

So δ_v(A₊, A₋) = −(A₋ p r − A₊ x q) = −δ_c(A₋, A₊).

Start from identical states with e[0] = 0, use the same x and r, and apply the eligibility recursion (linear in δ): e_v = −e_c for amplitudes (A₋, A₊).

**Three-factor.** Δw_v = η m e_v = η (−m) e_c. The v03 system is therefore the causal system (amplitudes swapped) driven by −m. Because the trajectory is a deterministic function of the weights, the noise and the trial sequence, the two systems coincide **for all time**, not just for one step:
- both systems compute the identical weight-update expression, so clipping acts on identical arguments;
- the identical weight sequence then gives identical x, r and R, hence an identical R̄.

**Pairwise.** The same argument applies, with η → −η.

**With A₊ = A₋ (frozen):** v03 = causal trained on R̄ − R.

**Verification.** `tests/test_v05_spec.py::test_v03_equals_causal_with_negated_modulator`: weights agree to < 1e-12 over 60 noisy three-factor trials and 30 pairwise trials.

**Interpretation.** The choice of orientation is equivalent to choosing the sign of the reward modulator relative to the eligibility. The proved sign table (§3) tells us which temporal order each rule labels "potentiating". It does **not** tell us which one ascends expected reward in this network; that is an empirical question (G5).

## 4. Network timing of "pre" and "post" [PROVED by inspection of the update order]

| Path | Delay from cause to effect on U |
|---|---|
| external channel s[k] → U[k] | 0 steps (same step) |
| neuron m: r_m[k] → x[k+1] → U_n[k+1] | 1 step |
| own trace: r_n[k] → M_f[k+1] → U_n[k+1]; M_s[k+2] | 1 / 2 steps |
| I neuron: r_I[k] → u_I[k+1] → I[k+2] → U[k+2] | 2 steps |

**Combined with §3, consequence 2:**
- For an **external** synapse, the direct effect of s[k] on r_n[k] is simultaneous. A one-step external pulse that drives a same-step postsynaptic response produces **no timing term** under either orientation.
- For a **recurrent** synapse, r_m[k] drives r_n[k+1], but the synapse sees x[k+1] = r_m[k] together with r_n[k+1]. That is again zero lag in the synapse's own variables, so **no timing term**.
- Under the causal orientation, a timing term arises only from activity that persists or recurs across steps: the 2-step cue, the traces, and sustained activity.

**[HYP]:** this structurally weakens the causal rule's ability to credit the fastest causal path. Untested; see falsification protocol F6.

## 5. Bounds on learning quantities [PROVED]

Given p, q, x, r ∈ [0,1]:
- p r − x q ∈ [−1, 1], so |δ| ≤ A.
- e is a convex combination of past δ starting at 0, so |e| ≤ A.
- R, R̄ ∈ [0,1], so |m| ≤ 1. (R̄ is a convex combination of values in {0,1} and 0.25.)

Per trial:
- Three-factor: one update, so |Δw| ≤ η A per synapse, plus clipping.
- Pairwise: K updates, so |Δw| ≤ K η A.

|w| ≤ w_max always, by clipping.

**Scope.** These bounds say nothing about whether learning converges or moves in a useful direction.

## 6. Precise definition of the output-decision failure [PROVED condition; NUM measurement]

**Definition.** For a fixed network, delay d and context, define:
- S_o(c) = Σ_{k ∈ go window} r_o[k], noise-free;
- O_o = (1/4) Σ_c S_o(c), the cue-independent offset;
- C_o(c) = S_o(c) − O_o, the cue term.

The decision is **cue-invariant** at d when argmax_o S_o(c) is the same for all four cues.

**Sufficient condition [PROVED].** Let o₁ be the offset winner and let margin = O_{o₁} − max_{o≠o₁} O_o. If

  margin > 2·max_{o,c} |C_o(c)|,

then for every c and every o ≠ o₁:

  S_{o₁}(c) − S_o(c) ≥ margin − |C_{o₁}(c)| − |C_o(c)| > 0.

So o₁ wins for every cue, and accuracy equals the fraction of cues whose target is o₁: 0.25 under Task A's permutation.

**Measured** (`scripts/v05_decision_and_reset.py`; untrained, noise-free, seeds 1–20 × delays 2–6):

| | memory none | memory dual |
|---|---|---|
| cue-invariant cells | 99 / 100 | 97 / 100 |
| sufficient condition holds | 95 / 100 | 93 / 100 |
| median margin | 0.022 | 0.028 |
| median max \|C\| | 0.0013 | 0.0025 |
| median margin / max\|C\| | 21 | 12 |
| mean accuracy | 0.248 | 0.243 |
| offset spread from rest rates (3 × ptp r_rest,O) | 0.026 | 0.032 |
| offset spread from the go/context response (mean ptp of O − 3 r_rest) | 0.064 | 0.064 |
| offset winner = rest-rate winner | 14 / 20 seeds | 14 / 20 seeds |

**Precise statement of the failure.** In the untrained network, the cue-dependent part of the output neurons' go-window activity is 12–21× smaller than the cue-independent differences between output neurons. Those differences come mainly from the response to the go and context inputs, and partly from differing rest rates.

**The argmax rule is not wrong in itself.** It is reading a quantity dominated by cue-independent terms.

**Requirement on any learning [PROVED].** Suppose a cue c has target t(c) ≠ o₁. For the network to choose correctly, learning must produce

  (C_{t(c)}(c) − C_{o₁}(c)) > (O_{o₁} − O_{t(c)}).

Learning can reduce the right-hand side (change offsets), increase the left (amplify the cue term), or both. Untrained, the right-hand side is ≥ margin ≈ 0.02–0.03 and the left-hand side is ≤ 2·max|C| ≈ 0.003–0.005.

**Not known [UNRESOLVED].** Whether any weight setting within |w| ≤ w_max makes the network's own argmax correct (realisability). See falsification protocol F2. If none exists, no learning rule can succeed with this architecture and readout.

## 7. Noise and the decision signal [EMP, from frozen experiments; restated for the specification]

- Exploration noise ξ (σ_ξ = 0.1) is the **only** noise source in the model (taxonomy in `MODEL_ASSUMPTIONS_AND_LIMITATIONS.md` §3).
- At σ = 0.1, the per-step noise SD of an output rate is about 0.015, against a residual cue signal of about 0.002–0.004 at decision time (Experiment 004 §8).
- Noise in the go window alone drops decodability to 0.28–0.32.

**The tension [HYP, structural].** Reward-modulated rules need choice variability that correlates with the synapses being credited (v0.3 review P5). Here, that variability is injected in exactly the window where it masks the cue signal. The noise that makes credit assignment possible also makes the training choices nearly independent of the cue. Untested as a causal claim; see F4.
