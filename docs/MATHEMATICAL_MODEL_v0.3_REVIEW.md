# NEUROGENESIS v0.3: Equation-by-Equation Review

Date: 2026-12-11. Reviewer role: independent audit. Implementation status: **NOT STARTED**.

## 0. Source and scope

- **No v0.3 specification file exists** in `satvik10293/nural-network-prototype-1` or `satvik10293/topsecrete` (all branches checked, 2026-12-11). The equations below are reproduced **verbatim from the request message**. That message is the only source.
- **The updated Experiment 001 specification was not found.** The definitions of Groups A–D are unavailable. The only known property is the one stated in the request: *every group already has dual-timescale memory*. The review of 001 is limited to that. `EXPERIMENT_001_REVISED.md` is a redesign, not an edit.
- Prior evidence considered: `docs/HISTORICAL_RESEARCH_AUDIT.md`.

Labels: **PROVEN** = derived analytically here. **CHECKED** = derivation confirmed by a scalar scratch script (not a network, not an experiment, not committed). **TEST** = needs a numerical test (specified in `EXPERIMENT_001_REVISED.md`, not executed). **ASSUMPTION**, **UNRESOLVED**, **OPINION**.

### 0.1 Equations as received (v0.3)

```
(A1) H_j[k] = (1/√N_j) Σ_i w_ij x_i[k] + b_j
(A2) D_j[k] = tanh(H_j[k])
(B1) U[k]   = Σ_j a_j D_j[k] + β_f M_f[k] + β_s M_s[k] − g_I I[k] + b_s,   a_j ≥ 0, Σ_j a_j = 1, g_I ≥ 0
(C1) r[k]   = σ(U[k]/T),  σ(z) = 1/(1+e^{−z}),  T > 0
(D1) M_f[k+1] = λ_f M_f[k] + (1−λ_f) r[k]
(D2) M_s[k+1] = λ_s M_s[k] + (1−λ_s) M_f[k]
(D3) λ_f = e^{−Δt/τ_f},  λ_s = e^{−Δt/τ_s},  0 < τ_f < τ_s
(E1) I[k+1] = λ_I I[k] + (1−λ_I) u_I[k]
(F1) p_i[k+1] = λ_p p_i[k] + (1−λ_p) x_i[k]
(F2) q_j[k+1] = λ_q q_j[k] + (1−λ_q) r_j[k]
(F3) δ_ij[k]  = A_+ x_i[k] q_j[k] − A_− p_i[k] r_j[k]
(F4) e_ij[k+1] = λ_e e_ij[k] + (1−λ_e) δ_ij[k]
(F5) w_ij[k+1] = clip(w_ij[k] + η m_ij[k] e_ij[k], −w_max, w_max)
```

---

## 1. Summary of findings

| ID | Severity | Finding |
|---|---|---|
| P1 | **Major (ambiguity)** | Index `j` means *dendritic branch* in A/B but *postsynaptic neuron* in F (`r_j`, `q_j`). A branch has no `r`. The synapse identity (neuron, branch, input) is undefined. |
| P2 | **Major (likely error)** | F3 is **anti-causal** relative to canonical trace STDP. Pre-before-post *depresses*; post-before-pre *potentiates*. CHECKED: pre(t=5)→post(t=7) gives Σδ = −0.203; the reverse gives +0.203. |
| P3 | **Major** | With A₊ ≠ A₋, F3 has a timing-independent drift E[δ] ≈ (A₊−A₋)·x̄·r̄ (CHECKED: 0.1499 measured vs 0.15 predicted). Rates never reach 0 (sigmoid), so weights drift to the clip bounds. Only clip limits it; there is no homeostasis. |
| P4 | **Major** | `m_ij` is undefined. If it is a reward broadcast computed from task outcome, it is a **globally computed teaching signal**. The rule is a *three-factor rule with a global scalar modulator*, not "local learning". |
| P5 | **Major** | The model is deterministic. Reward-modulated Hebbian learning needs trial-to-trial variability that correlates with reward. Without an exploration-noise source, credit assignment for hidden units has no mechanism. |
| P6 | **Major (networks)** | Network update order is undefined. If `x_i[k]` = `r_i[k]` of another neuron at the same `k`, recurrent networks contain an algebraic loop. |
| P7 | Moderate | Positive memory feedback (β_f+β_s > 4T) can create **bistability**: a neuron can latch "on" after input removal, and inhibition can switch it off permanently (PROVEN; §5). |
| P8 | Moderate | `1/√N_j` normalisation assumes zero-mean products. With x ∈ (0,1) and learned weights, mean branch drive grows ∝ √N_j, so branch saturation depends on branch size. |
| P9 | Moderate | Convex `a_j` plus `tanh` bounds dendritic drive to (−1,1). The maximum swing of `r` caused by dendrites is tanh(1/(2T)) (PROVEN). T is the only dendritic gain. This is legitimate but must be stated. |
| P10 | Moderate | σ(0) = 0.5: with b_s = 0 every neuron transmits ~0.5 at rest. Resting rate must be set explicitly through b_s. |
| P11 | Moderate | Initialising M_f = M_s = 0 is inconsistent with a nonzero resting rate. It creates a start-up transient lasting ~τ_s that contaminates history tests. |
| P12 | Moderate | Inhibition in v0.3 is an **external, non-adaptive, subtractive filtered input**. "Adaptive inhibition" (from the NEUROGENESIS v0.2 list) is not present. |
| P13 | Minor | `q_j` (F2) and `M_f` (D1) are the same filter if τ_q = τ_f. Whether they are shared is unspecified. This matters for clean ablations. |
| P14 | Minor | Which parameters are learned is unspecified (a_j, b_j, b_s, β, T, g_I). If a_j were learned, no simplex-preserving update exists. |
| P15 | Minor | Weight update uses e[k] (not e[k+1]). This is consistent, but it gives a one-step credit lag: a coincidence at the reward step gets no credit. It must be stated. |
| P16 | Note | v0.3 has **no adaptive threshold**. A negative β acts as an activity-dependent threshold shift; a positive β acts as persistence. The sign decides which; v0.3 does not specify it. |

The equations are individually well-formed, bounded and dimensionally consistent: every quantity is dimensionless, with time in steps of Δt. The problems are ambiguity, one probable sign error, missing definitions, and stability conditions that are not stated. **Mathematical validity: CONDITIONAL.**

---

## 2. A. Dendritic computation (A1–A2)

**Variables.**
- x_i ∈ [0,1]: presynaptic rate (sigmoid output) or external input. Dimensionless. ASSUMPTION: external inputs are also in [0,1]. v0.3 does not state this.
- w_ij ∈ [−w_max, w_max]; b_j ∈ ℝ (learned or fixed: UNRESOLVED, P14); N_j = number of synapses on branch j.

**Consistency.** Well-formed. Bounds (PROVEN): |H_j − b_j| ≤ √N_j · w_max, and D_j ∈ (−1, 1).

**Normalisation (P8).** For iid w, x: E[H_j − b_j] = √N_j · E[w]E[x] and Var[H_j − b_j] = Var(wx). The 1/√N_j factor holds the *fluctuation* at O(1) but lets the *mean* grow with √N_j unless E[w]·E[x] = 0. Inputs are non-negative (sigmoid rates), so E[x] > 0. Zero mean therefore needs E[w] = 0, and plasticity with drift (P3) breaks that. Consequences:
- Branches of different sizes saturate differently. This is a **branch-size confound** in any branch comparison.
- Alternatives:
  - 1/N_j: bounds |H−b| ≤ w_max regardless of N, but each synapse's influence falls as 1/N.
  - Centring inputs (x − p): uses a presynaptic trace already present in F1.

**Decision (not a silent change):** keep 1/√N_j for v0.4. Require equal N_j across all branches in Experiment 001. Measure branch-saturation fraction versus N (test A6.3). Switch to 1/N_j only if that test fails its criterion. Small, equal N (≤ 8) keeps the effect bounded: |H−b| ≤ 2.83·w_max.

**tanh.** It is bounded, odd and smooth. It lets a branch push U negative even though inputs are non-negative, because the weights are signed. No gradient is used, so its derivative properties are irrelevant. The justification is "bounded saturating branch nonlinearity". This is the two-layer-neuron abstraction; it is not a biophysical model. Whether branches beat a single weighted sum is **unknown**, and the historical repo never tested it. Test A6.4 compares against a single-branch linear neuron.

---

## 3. B. Integration (B1) — the convex constraint

**Proven consequences of a_j ≥ 0, Σ a_j = 1:**
1. Σ_j a_j D_j ∈ (−1, 1). Dendritic drive is bounded independent of the number of branches. Adding branches **averages, never amplifies**.
2. With other terms held at c: r swings at most from σ((c−1)/T) to σ((c+1)/T). This swing is maximised at c = 0, where it equals **tanh(1/(2T))** (because σ(a) − σ(−a) = tanh(a/2)):
   - T = 1 → 0.46
   - T = 0.5 → 0.76
   - T = 0.25 → 0.96
3. **Identifiability.** Without a normalisation of a, a common scaling of (a, β_f, β_s, g_I, b_s) by c and of T by c leaves r unchanged. That is a non-identifiable direction. The convex constraint removes it and makes T the single gain parameter. **This is a valid reason to keep it.**
4. Sign. a_j ≥ 0 does not remove inhibitory branches, because D_j is signed through w. It removes only the ability to *invert* a branch at the soma. That ability is redundant with flipping the branch's weights.

**What the constraint does restrict.**
- (i) The ratio between dendritic drive and memory/inhibition terms is fixed by β and g_I relative to the unit dendritic scale.
- (ii) If a_j were learned, a simplex-preserving update would be needed (e.g. softmax parameterisation). v0.3 has none (P14).

**Decision:** keep convexity. Fix a_j = 1/B (uniform, not learned) for Experiment 001. Choose T so that tanh(1/(2T)) ≥ 0.75, i.e. **T ≤ 0.5**, giving dendrites enough authority over r. Changing the constraint is not justified by evidence; only stating its consequences is.

---

## 4. C. Activation (C1)

- r ∈ (0,1) mathematically. In float64, σ(z) rounds to exactly 1.0 for z ≳ 36.7, and underflows toward 0 near z ≈ −745. Numerical bounds are therefore [0,1], and the check must use the closed interval.
- Gain: ∂r/∂U = r(1−r)/T ≤ 1/(4T) (PROVEN). Small T approaches a step function: high sensitivity and saturation. Large T makes r ≈ 0.5 nearly constant.
- Stability: use a numerically stable logistic, e.g. `scipy.special.expit`, or the piecewise form exp(z)/(1+exp(z)) for z < 0. No overflow risk exists if implemented this way.
- **Saturation matters for learning even without gradients.** A saturated neuron has r ≈ const and q ≈ const. Then δ ≈ A₊x·const − A₋p·const, which is pure drift: no timing information (§7).
- Resting rate (P10): r_rest = σ(b_s/T) at zero drive. To target r_rest = 0.1, set b_s = T·logit(0.1) ≈ −2.197T. The value is a design choice; it must be reported in every experiment.

---

## 5. D. Fast and slow memory (D1–D3)

### 5.1 Distinct timescales? Yes (PROVEN, CHECKED)
D1–D2 form a linear cascade of two first-order low-pass filters of r. Impulse response to r[0] = 1:
- M_f[n] = (1−λ_f) λ_f^{n−1}, for n ≥ 1
- M_s[n] = (1−λ_f)(1−λ_s)(λ_s^{n−1} − λ_f^{n−1}) / (λ_s − λ_f), for n ≥ 2 (CHECKED to 1e−17)

M_s is a difference of exponentials. It rises over ~τ_f, decays over τ_s and has a 2-step delay. Both filters have DC gain 1.

### 5.2 Does M_s add information beyond M_f?
- At steady state, no: M_f = M_s = r̄ (PROVEN).
- During transients, yes. The two filters are linearly independent functionals of the r-history. Histories exist with identical M_f[k] and different M_s[k] (PROVEN by construction; e.g. a recent short burst versus an older long block, tuned to equal M_f). Two traces summarise history with two exponential basis functions, which separate "how much" from "how long ago". One trace cannot.
- **Whether that information improves any task is UNKNOWN.** It is a hypothesis for 001B (contrast P5).

### 5.3 Is M_s redundant?
Not redundant as a signal. It *is* nearly redundant with a single slow trace driven by r when τ_s ≫ τ_f: M_s ≈ EMA_{τ_s}(r), lagged by ~τ_f. The fair comparison for "dual" is therefore **"best single trace"**, not "no memory" (§8).

### 5.4 Positive feedback (P7): PROVEN, CHECKED
At constant inputs, let β = β_f + β_s and let c collect the other terms. Fixed points satisfy r = σ((c + βr)/T). The slope of the right side is β r(1−r)/T ≤ β/(4T).
- **β ≤ 4T ⇒ a unique fixed point for every c.**
- β > 4T ⇒ three fixed points (two stable) exist for a c-interval. That interval shrinks to zero as β ↓ 4T. CHECKED: T = 0.5, β = 3 gives 3 roots. At β = 2.1 the interval was too narrow for the search grid.

Local stability of the 2-D map (M_f, M_s), with s = r*(1−r*)/T and β_f, β_s ≥ 0:
```
J = [[λ_f + (1−λ_f) s β_f,  (1−λ_f) s β_s],
     [1−λ_s,                λ_s          ]]
det(I−J) = (1−λ_f)(1−λ_s)(1 − sβ)
```
J is non-negative, so the fixed point is stable iff sβ < 1 (M-matrix criterion). That holds globally when β < 4T.

Consequences:
- Bistability = **permanent persistence after input removal**. That is a latch, not memory in any useful sense, and it is exactly the "neuron stuck on" failure mode.
- Below the bound, positive feedback still **lengthens effective memory**. With β_s = 0: τ_eff ≈ τ_f / (1 − sβ_f) (PROVEN by linearisation). Near-critical gains therefore inflate the timescales: τ_f and τ_s are *not* the realised timescales.
- Mixed or negative β (adaptation): the fixed point is always unique (the map is decreasing in r). The Jacobian can have complex eigenvalues, which produce **damped ringing**. Instability requires very large |β|. The exact region is TEST (eigenvalue sweep, A6.2).

### 5.5 Update order
D2 uses M_f[k], not M_f[k+1]: a Jacobi (simultaneous) update. This is consistent and introduces the 2-step delay above. The Gauss–Seidel variant is a different model. **Decision: Jacobi, stated explicitly.**

### 5.6 Initialisation at zero (P11)
M = 0 represents "a history of zero activity". But r_rest = σ(·) > 0, so a zero start produces a rising transient of length ~5τ_s. Any history test inside that window is biased.

**Decision:** initialise at the resting fixed point (computed; unique under §5.4), or apply a burn-in of ≥ 5τ_s before measurement.

### 5.7 Naming
M_f and M_s are **activity traces (low-pass filters of the neuron's own output)**. They are not episodic, semantic or long-term memory. With τ_s ≈ tens of steps and per-trial reset, they **cannot** retain Task A across thousands of Task B trials. Cross-task retention in this model can only live in the weights (or in replay).

---

## 6. E. Inhibition (E1)

- E1 is a first-order filter of an external u_I ≥ 0 (ASSUMPTION: u_I ∈ [0,1]). In B1 it is subtractive: no shunting or divisive term.
- Mathematically, external inhibition is **just another filtered input with a negative coefficient**. It is not adaptive: it does not depend on the neuron's own activity and does not learn. Describe it as "external subtractive inhibitory input". It does not satisfy the v0.2 item "adaptive inhibition".
- Steady-state sensitivity (PROVEN, implicit differentiation, valid for sβ < 1): **dr*/dI* = −s g_I / (1 − sβ)**. Positive memory feedback amplifies inhibition by 1/(1−sβ).
- In the bistable regime, a brief inhibitory pulse can switch the neuron "off" permanently. Memory × inhibition is the dangerous interaction.
- **Sufficiency for 001A:** sufficient to characterise the response to inhibitory drive and its interaction with memory. Not sufficient to test any claim about *adaptive* inhibition.
- **Future networks (not 001):** generate u_I from dedicated inhibitory units, u_I,n[k] = Σ_m v_nm r_m^{inh}[k−1] with v_nm ≥ 0, keeping excitatory and inhibitory units separate. The E–I loop then needs its own stability analysis because it can oscillate. If u_I were a computed population average, that would be a non-local signal; it must come through explicit synapses. **No self-inhibition was added.**
- **Decision for 001B:** g_I = 0 in every group. Inhibition is not one of the five effects being separated, and including it adds a confound.

---

## 7. F. Learning rule (F1–F5)

### 7.1 Coherence and indexing (P1)
Synapse identity must be (n, b, i): neuron n, branch b, input i ∈ S_{n,b}. The post terms r_j and q_j must be the neuron's r_n and q_n. The alternative is a branch-local post signal D_{n,b}; that is a different, more "dendritic" rule and should be a future ablation.

### 7.2 Direction (P2): PROVEN, CHECKED
- Term A₊ x_i[k] q_j[k] = *current pre* × *trace of past post*, i.e. post-before-pre. It gets **A₊ (potentiation)**.
- Term A₋ p_i[k] r_j[k] = *trace of past pre* × *current post*, i.e. pre-before-post. It gets **A₋ (depression)**.
- Canonical pair-based trace STDP (as usually written in the trace formulation, e.g. Morrison, Diesmann & Gerstner 2008) potentiates pre-before-post.

v0.3 is therefore **anti-causal (anti-Hebbian in time)**. Either it is a transcription error, or it is intentional and must be named and justified. v0.4 proposes the causal orientation; **this needs the researcher's confirmation**.

### 7.3 Drift and stability (P3): PROVEN, CHECKED
- Each step |δ| ≤ max(A₊, A₋), because all factors lie in [0,1]. e is a convex average of δ, so |e| ≤ max(A₊, A₋).
- Weights are bounded only by clip.
- For uncorrelated stationary pre and post: E[δ] = (A₊ − A₋) x̄ r̄ ≠ 0 unless A₊ = A₋. Rates are bounded away from 0, so every synapse experiences constant drift. The modulator is not baseline-subtracted (P4), so m·e keeps that drift.
- Positive feedback (w↑ → r↑ → more potentiation) plus hard bounds is the classic recipe for **bimodal saturation at ±w_max**.
- Requirements:
  - A₊ = A₋ by default, so the expected update is driven by temporal asymmetry only.
  - m baseline-subtracted.
  - Report the fraction of weights at the bounds.
  - Soft (weight-dependent) bounds are a candidate remedy only if the saturation test fails. Not adopted without evidence.

### 7.4 Timing
- F2 ⇒ q[k] contains r up to k−1 only. F1 ⇒ p[k] contains x up to k−1. δ[k] is therefore well-defined, with strictly-past traces.
- F4–F5: δ[k] enters e[k+1], which first affects w at step k+1 (P15).
- Single event with modulator m at delay d ≥ 1 after a coincidence (PROVEN): **Δw = η·m·(1−λ_e)·λ_e^{d−1}·δ**. This is maximised at **λ_e = (d−1)/d**, so **τ_e ≈ d**. The eligibility timescale must be matched to the reward delay. Credit decays geometrically beyond it.
- Plasticity runs at every step. **Evaluation must freeze it (η = 0).** Otherwise evaluation modifies the model it measures.

### 7.5 Locality and the modulator (P4, P5)
- Synapse-available quantities: x_i, p_i (presynaptic), r_n, q_n (postsynaptic neuron), e, w. These are **local**.
- m_ij is undefined. The candidates are:
  - (a) A global scalar computed from task outcome, broadcast to all synapses (dopamine-like). The update is local in its variables, but **the teaching signal is globally computed**. Correct name: *three-factor plasticity with a globally broadcast scalar modulator*.
  - (b) A per-output-neuron error (target − r). That is a supervised delta-rule-like signal and must not be called "reward".
  - (c) Per-neuron learning signals delivered through feedback weights (e-prop-like). This is not specified and is UNRESOLVED.
- **Requirements of (a):**
  - m must be baseline-subtracted: m = R − R̄. Otherwise the rule is mostly unsupervised Hebbian scaled by average reward. This is a known requirement for reward-modulated STDP: Frémaux, Sprekeler & Gerstner 2010 (cited from memory, unverified).
  - In a deterministic network, the only trial-to-trial variability comes from different inputs. Hidden-unit credit needs injected noise whose correlation with R the eligibility trace can pick up (the node-perturbation / REINFORCE logic). **Exploration noise is a missing component (P5).**
- Is "local learning" achieved? **No**, if "local" includes the teaching signal. It is a local *update* with a global *scalar* signal. Credit assignment to hidden neurons is not solved by the rule; it relies on noise-reward correlation, which is slow and scales poorly with network size. That is UNRESOLVED and is exactly what 001B should measure.

### 7.6 Naming
Call F1–F5 a **continuous-signal, trace-based, three-factor plasticity rule** (temporally asymmetric if A₊ = A₋). It is not canonical STDP: there are no spikes, no spike-pair timing, and the v0.3 sign is reversed. It is not biologically validated.

---

## 8. The Experiment 001B confound

As described in the request, every group has dual-timescale memory, so **no contrast can attribute an effect to neuron memory**. "Group C vs Group D" then differs only in learning-rule components, and a memory benefit is unidentifiable. Additional confounds a redesign must close:
1. **Memory ablation must not change the learning rule.** If q_n ≡ M_f, removing M_f also removes the post-trace for plasticity. v0.4 keeps q_n separate (P13).
2. **Tuning budget.** The flagship must not receive more hyperparameter search than the controls.
3. **Replay is extra training and extra storage.** It needs a matched-update control and storage accounting.
4. **"Dual vs none" overstates dual.** The comparison must be dual vs *best single trace*.

`EXPERIMENT_001_REVISED.md` resolves these with a factorial design: learning {none, unmodulated, modulated-no-trace, modulated+trace} × soma memory {none, fast only, slow only, dual}, plus replay arms with a matched control.

---

## 9. Closest existing work (novelty risk: HIGH)

Cited from memory. **Unverified**, because this environment cannot reach publisher or arXiv hosts. Check every item before reuse.
- Two-layer dendritic neuron abstraction: Poirazi, Brannon & Mel (2003), *Neuron*.
- Trace-based STDP formulations: Morrison, Diesmann & Gerstner (2008), *Biol. Cybern.*. Weight dependence and soft bounds: van Rossum, Bi & Turrigiano (2000); Gütig et al. (2003).
- Three-factor rules and eligibility traces: Izhikevich (2007), *Cereb. Cortex*; Frémaux & Gerstner (2016), *Front. Neural Circuits*; Gerstner et al. (2018), *Front. Neural Circuits* (eligibility traces).
- Recurrent learning with eligibility traces and learning signals; neurons with a slow adaptive variable (closest overall): Bellec et al. (2018), NeurIPS (LSNN); Bellec et al. (2020), *Nat. Commun.* (e-prop).
- Multi-timescale memory variables: Benna & Fusi (2016), *Nat. Neurosci.*. Note that their timescales are *synaptic*, whereas v0.3's are *somatic activity traces*.
- Node perturbation / REINFORCE-style reward learning: Williams (1992); Fiete & Seung (2006), *PRL*.

OPINION: the v0.3 neuron is close to a rate-based version of an adaptive neuron with dendritic sub-units, trained by a three-factor rule. **No novelty claim is supported.**

---

## 10. Property status table

| Property | Status |
|---|---|
| All states bounded (r, D, M_f, M_s ∈ (0,1) or (−1,1); p, q ∈ [0,1]; \|e\| ≤ max A; \|w\| ≤ w_max) | PROVEN, given inputs in [0,1] |
| Unique steady state if β_f + β_s ≤ 4T | PROVEN, CHECKED |
| Bistability possible if β_f + β_s > 4T | PROVEN, CHECKED (β = 3, T = 0.5) |
| Local stability iff sβ < 1 (non-negative β) | PROVEN |
| Damped ringing with negative β | PROVEN possible; region TEST |
| M_s impulse response, DC gains | PROVEN, CHECKED |
| History-dependence exists if β ≠ 0 | PROVEN (trivial) |
| Inhibition amplification 1/(1−sβ) | PROVEN |
| Rule direction anti-causal | PROVEN, CHECKED |
| Drift (A₊−A₋)x̄r̄ | PROVEN, CHECKED |
| Optimal λ_e = (d−1)/d | PROVEN |
| Branch-size saturation in practice | TEST |
| Realised timescales under feedback | TEST |
| Any task benefit of branches, memory, modulation, eligibility, replay | UNKNOWN; 001B |
| Inputs in [0,1]; parameters fixed (except w) | ASSUMPTION |
| Per-neuron (local) modulators | UNRESOLVED |
| Hidden-unit credit assignment | UNRESOLVED |
