# NEUROGENESIS Mathematical Model v0.5 (implementation-aligned specification)

| Field | Value |
|---|---|
| Status | **DRAFT, not frozen.** Section 13 lists what must happen before a freeze. |
| What v0.5 is | An exact mathematical description of the code that ran frozen Experiments 001–004 (`MODEL_VERSION = "0.4-proposed"`, implementation commit f6bd820, unchanged since). |
| Behavioural change from v0.4-proposed | **None.** Every change in the change log (section 12) is type DOC: the text now matches the code. Every proposed behavioural correction is listed separately (section 12.2) and **not adopted**. |
| How alignment was checked | An independent re-implementation written from this text (`scripts/v05_reference_check.py`) reproduces the frozen implementation. It matched to ≤ 4.4e-16 in weights, with 0 reward and 0 evaluation mismatches. That covers 27 cases (9 learning configurations × 3 seeds × 300 trials), including high-η stress settings. |
| Version history | **v0.3:** historical equations, preserved verbatim in `MATHEMATICAL_MODEL_v0.3_REVIEW.md` §0.1. Unchanged. **v0.4-proposed:** `MATHEMATICAL_MODEL_v0.4.md`, the implemented model with its frozen experiment identity. Unchanged; it has known documentation errors, listed in section 12. **v0.5:** this file. |
| Model identity | v0.5 describes the *same* model as v0.4-proposed. The code keeps `MODEL_VERSION = "0.4-proposed"`, so frozen results stay attached to the model that produced them. Any behavioural change requires a new identity, such as `0.6-candidate`, plus new validation. |

**Evidence labels used throughout:**
- **[DEF]**: definition.
- **[PROVED]**: proved here or in `MATHEMATICAL_DERIVATIONS.md` / `STABILITY_ANALYSIS.md`, under the stated assumptions.
- **[NUM]**: numerical evidence. Computed, not proved; the seeds and the script are given.
- **[EMP]**: empirical observation from a frozen experiment.
- **[HYP]**: hypothesis.
- **[UNRESOLVED]**: unresolved.

**Deliverable mapping.** The mission listed separate hybrid-learning, memory and network-dynamics specifications. Here they are sections 6, 4–5 and 3/7–8 of this one file. This keeps exactly one copy of each equation, so the documents cannot drift apart. The other deliverables:
- `V03_MATHEMATICAL_AUDIT.md`
- `MATHEMATICAL_DERIVATIONS.md`
- `STABILITY_ANALYSIS.md`
- `MATHEMATICAL_FALSIFICATION_PROTOCOL.md`
- `MODEL_ASSUMPTIONS_AND_LIMITATIONS.md`
- `V05_VALIDATION_MATRIX.md`

---

## 1. Indices, time, dimensions

| Symbol | Meaning | Value in the frozen experiments |
|---|---|---|
| k | discrete step, Δt = 1, dimensionless; every τ is in steps | — |
| n | neuron index, n = 0…N−1 | N = 20 |
| b | dendritic branch of neuron n, b = 0…B−1 | B = 2 |
| i | synapse slot on branch (n, b), i = 0…N_b−1 | N_b = 4 |
| c | external channel, c = 0…C_ext−1 | C_ext = 6: cue 0–3, context 4, go 5 |
| (n, b, i) | one plastic synapse | N·B·N_b = 160 plastic weights |

Every state variable is dimensionless. Rates live in [0, 1].

## 2. Topology [DEF]

Populations, in index order (`network.py:45–47`):

| Population | Indices | Count |
|---|---|---|
| E (excitatory) | 0…11 | N_E = 12 |
| I (inhibitory) | 12…15 | N_I = 4 |
| O (output) | 16…19 | N_O = 4 |

**Source vector** at step k, of length C_ext + N = 26:
```
σ[k] = ( s_0[k], …, s_5[k],  r_0[k−1], …, r_19[k−1] )
```

**Dendritic sources** (`network.py:51–54`, `synapse.py:36–47`):
- Each neuron n has a fixed list src(n, b, i) of B·N_b = 8 distinct indices into σ.
- They are drawn once, uniformly without replacement, from the allowed pool 𝒫(n), using RNG stream `rng_for(seed, 0)`:

  𝒫(n) = {external channels 0–5} ∪ {E neurons} \ {n}

- **Only E neurons are dendritic sources.** I and O neurons never appear in any σ index that is used.
- An E neuron excludes itself; I and O neurons can draw every E neuron. |𝒫(E) = 17|, |𝒫(I) = 𝒫(O) = 18|.

**Inhibitory projection** V ∈ {0,1}^{N×N_I} (`network.py:56–64`), drawn from the same stream after the dendritic sources:
1. V_{n j} ~ Bernoulli(p_inh = 0.5), independently.
2. V_{I_j, j} = 0: no self-inhibition.
3. If a row is all zero, one admissible column (not self) is set to 1, chosen uniformly.

Every neuron, including I neurons, therefore receives ≥ 1 inhibitory input. I neurons inhibit each other.

**Row-normalised:** Ṽ_{n j} = V_{n j} / Σ_j V_{n j}.

**Output neurons project nowhere.** They are neither dendritic sources nor inhibitory sources.

**Initial weights:** w_{n,b,i}[0] ~ U(−w_init, w_init) with w_init = 1.0, drawn after the sources and before V (`synapse.py:47`). They are clipped to ±w_max = ±2 (a no-op at init).
- *DOC correction:* v0.4 §9 wrongly stated U(−0.1·w_max, 0.1·w_max) = U(−0.2, 0.2).

## 3. Neuron equations (one step k, all neurons) [DEF]

```
x_{n,b,i}[k] = σ_{src(n,b,i)}[k]                                         ∈ [0,1]
H_{n,b}[k]   = (1/√N_b) Σ_i w_{n,b,i}[k] x_{n,b,i}[k] + c_{n,b}          c = 0 in all experiments
D_{n,b}[k]   = tanh(H_{n,b}[k])                                          ∈ (−1,1)
U_n[k]       = (1/B) Σ_b D_{n,b}[k] + β_f M_{f,n}[k] + β_s M_{s,n}[k] − g_I I_n[k] + b_s + ξ_n[k]
r_n[k]       = σ(U_n[k] / T),  σ(z) = 1/(1+e^{−z})                        ∈ (0,1); float64 ∈ [0,1]
```

**Recurrent delay.** A neuron's rate r_m[k−1] reaches another neuron's U at step k through x.
- **One-step synaptic delay.** External input s[k] reaches U[k] in the *same* step.

**Soma bias** (`neuron.py:86–92`):

b_s = T·logit(r₀) − (β_f + β_s)·r₀ − tanh(c),  with r₀ = r_rest_target = 0.1.

- This is the rest of an *isolated* neuron with zero dendritic drive, zero inhibition and steady traces.
- It is **not** the network rest (section 8).
- Frozen values: b_s = −1.0986 (no memory), −1.1786 (fast only), −1.2586 (dual).

**Exploration noise** ξ_n[k] ~ 𝒩(0, σ_ξ²), iid over n and k:
- Drawn in training trials only, every step, including the decision window.
- Evaluation and burn-in use ξ ≡ 0.
- Stream: `rng_for(seed, 2, phase, trial)` in 001B.

Single-neuron parameter checks (`neuron.py:52–62`): T > 0; 0 < τ_f < τ_s; g_I ≥ 0; τ_I > 0; B ≥ 1; N_b ≥ 1; r₀ ∈ (0,1).

## 4. Soma activity traces ("memory") [DEF]

```
M_{f,n}[k+1] = λ_f M_{f,n}[k] + (1−λ_f) r_n[k]
M_{s,n}[k+1] = λ_s M_{s,n}[k] + (1−λ_s) M_{f,n}[k]       (Jacobi: the OLD M_f[k])
λ_x = exp(−1/τ_x)
```

**What the traces are.** These are low-pass filters of the neuron's *own* output. They are temporal filters, **not associative memory**: no content-addressable storage or recall mechanism exists anywhere in the model.

**Memory configurations** (`exp001b.py:28`); only β changes between them, so b_s changes with it:

| Configuration | β_f | β_s |
|---|---|---|
| none | 0 | 0 |
| fast | 0.8 | 0 |
| dual | 0.8 | 0.8 |

- τ_f = 4, τ_s = 24.
- **Note.** When β_s = 0, M_s is still updated but never read. It is a decoupled state with eigenvalue λ_s (`STABILITY_ANALYSIS.md` §3).
- The "slow only" single-trace variant in v0.4 §4 is **not implemented**. DOC correction: it is removed from the specification.

## 5. Inhibition [DEF]

```
u_{I,n}[k]  = Σ_j Ṽ_{n j} r_{I_j}[k−1]                 ∈ [0,1]     (network.py:70–75)
I_n[k+1]    = λ_I I_n[k] + (1−λ_I) u_{I,n}[k]           λ_I = exp(−1/τ_I), τ_I = 3
```

- g_I = 1 in every network experiment (001B, 002, 003, 004).
- *DOC correction:* v0.4 §5 said "external u_I; 001B uses g_I = 0". Both statements are wrong for the code.
- **Timing [PROVED by inspection]:** an I-neuron rate r_{I_j}[j] enters u_I[j+1], then I[j+2], then U[j+2]. Inhibition therefore acts with a **two-step** delay; dendritic recurrence acts with a one-step delay.
- **Not adaptive.** g_I, τ_I and V are fixed.
- Ablation only: `inh_scale` multiplies u_I (0 = inhibitory population silenced).

## 6. Plasticity (hybrid learning) [DEF]

**Synapse-local state:**
- p_{n,b,i}: presynaptic trace.
- e_{n,b,i}: eligibility.
- w_{n,b,i}: weight.

**Neuron-local state:** q_n, the postsynaptic trace. It is separate from M_f (decision D11).

**Global broadcast:** one scalar m[k].

**Pair term, two orientations** (`synapse.py:104–112`), both implemented. They are selected by `PlasticityParams.orientation`:
```
causal (working candidate):  δ_{n,b,i}[k] = A ( p_{n,b,i}[k] r_n[k] − x_{n,b,i}[k] q_n[k] )
v03 (historical, verbatim): δ_{n,b,i}[k] = A ( x_{n,b,i}[k] q_n[k] − p_{n,b,i}[k] r_n[k] )
```
- A₊ = A₋ = A = 1 (decision D5).
- The user's recovered form, A₊·x·Q − A₋·P·r, is the v03 form.

**Timing convention [DEF]:**
- p[k] and q[k] summarise steps strictly before k. x[k] and r[k] are the current step.
- "Pre before post" means x was high at an earlier step than r.
- For a **recurrent** synapse, x[k] = r_m[k−1]. A presynaptic *neuron* event at step j therefore appears in x at j+1.

**Sign [PROVED]** (unit pulses on a zero background, λ = e^{−1/τ}, τ_p = τ_q):

Σ_k δ = ± A (1−λ) λ^{L−1}, where L ≥ 1 is the lag between x and r pulses.

| Order | causal | v03 |
|---|---|---|
| pre-before-post | + | − |
| post-before-pre | − | + |
| simultaneous (L = 0) | 0 | 0 |

- Reproduced numerically by `scripts/v05_plasticity_sign.py`. v03 with pre at 5 and post at 7 gives −0.2031, as in the v0.3 review (P2).
- **Consequence [PROVED]:** in this pulse setting, a presynaptic *neuron* event that drives the postsynaptic neuron on the very next step (the fastest causal path) produces x and r in the *same* step. That gives **zero net δ under both orientations**. Details: `MATHEMATICAL_DERIVATIONS.md` §4.

**Orientation equivalence [PROVED; tested over whole trajectories].**
- For any A₊, A₋: δ_v03(A₊, A₋) = −δ_causal(A₋, A₊) at every step.
- e is linear in δ, and the weight update is η·m·e (three-factor) or η·δ (pairwise).
- Therefore, with A₊ = A₋ as frozen:
  - **v03 three-factor is exactly the causal three-factor rule trained on the negated modulator R̄ − R.**
  - v03 pairwise is exactly causal pairwise with −η.
- The two systems compute the *identical* weight update (η·m·e_v03 = η·(−m)·e_causal), so clipping acts on identical arguments and the trajectories coincide exactly.
- Verified by `tests/test_v05_spec.py::test_v03_equals_causal_with_negated_modulator`: Learner(v03) matches the reference (causal, m → −m) to < 1e-12 in weights over full noisy learning trajectories.

**Consequence.** The orientation question *is* the choice of the reward modulator's sign convention, relative to the eligibility. Neither is privileged by mathematics. If one orientation learns, the other is predicted to be pushed toward or below chance (`MATHEMATICAL_FALSIFICATION_PROTOCOL.md` G5).

**Updates, in this order within step k, after r[k] is known** (`synapse.py:115–134`):
```
three_factor:  if m[k] ≠ 0:  w ← clip(w + η m[k] e[k], −w_max, w_max)      (uses e[k]: one-step credit lag)
pairwise:      w ← clip(w + η δ[k], −w_max, w_max)                          (every step, no modulator)
none:          nothing (and e, p, q are not updated)
then:          e[k+1] = λ_e e[k] + (1−λ_e) δ[k];  p[k+1] = λ_p p + (1−λ_p) x[k];  q[k+1] = λ_q q + (1−λ_q) r[k]
```

**Defaults:** τ_p = τ_q = 3, τ_e = 8 (τ_e = 0 means λ_e = 0), w_max = 2. η and σ_ξ are tuned per group (section 10).

**Modulator** (`exp001b.py:98–114`):
- m[k] = R − R̄ at the last step of a training trial in three_factor mode; m[k] = 0 at every other step.
- R ∈ {0, 1} is set by the decision (section 7).
- R̄ starts at 0.25 (= 1/N_O) and is updated **once per training trial, after the trial**: R̄ ← λ_R R̄ + (1−λ_R) R, with τ_R = 50. This happens only in three_factor mode.
- m is a **globally computed teaching signal** broadcast to every synapse. The rule is not "local learning" in the strict sense.

**Credit window [PROVED by inspection].**
- The only weight change per three-factor trial happens at k = K−1, with e[K−1] = Σ_{j ≤ K−2} (1−λ_e) λ_e^{K−2−j} δ[j].
- δ[K−1], from the final decision step, **never receives credit**.
- Per trial, |Δw| ≤ η·A (derivations §5).

**Plasticity is off in evaluation**, and in burn-in.

## 7. Trial, reset, burn-in, decision [DEF]

**Burn-in.** Once per network, at construction (`network.py:94–99`):
- Start from z₀ = (r, M_f, M_s, I) = (r₀, r₀, r₀, 0), with r₀ = 0.1 found by 200-step bisection for the isolated neuron.
- Run 150 steps of zero external input, no noise, no plasticity.
- The end state is stored as `rest_state`.

**Trial structure** (`tasks.py:38–43`), K = 2 + d + 3 steps, delay d ∈ {2,…,6}:

| Channel | Active steps |
|---|---|
| cue c | steps 0–1 |
| context | every step, at value ctx ∈ {0, 1} |
| go | last 3 steps |

**Per-trial reset** (`exp001b.py:91–92`), at every trial start, training and evaluation:
- (r, M_f, M_s, I) ← `rest_state`. This is the burn-in snapshot: I ≠ 0, and the traces sit at the burn-in end, not at r₀.
- p ← x_rest := transmit(0, r_rest), computed **once, from the initial weights' rest state**.
- q ← r_rest.
- e ← 0.
- w and R̄ persist.
- *DOC correction:* v0.4 §9 stated I = 0 and M = r_rest at reset.
- **Stale rest:** `rest_state` and x_rest are **never recomputed after weights change**. Once learning has moved w, every trial starts off the current fixed point (section 8.3).

**Decision** (`exp001b.py:99–103`):

choice = argmax_{o ∈ O} Σ_{k ∈ last 3 steps} r_o[k]. Ties go to the lowest index (`np.argmax`).
- R = 1 if choice = target(cue), otherwise 0.
- Evaluation: 20 trials (4 cues × delays 2–6), noise-free, plasticity off; accuracy = mean R.

### 7.1 State variables (one network) [DEF]

| Variable | Shape | Range | Initial (network construction) | Trial-start value | Update |
|---|---|---|---|---|---|
| r (rate) | (N,) | [0,1] | r₀ = 0.1, then burn-in | `rest_state.r` | §3 |
| M_f, M_s | (N,) | [0,1] | r₀, then burn-in | `rest_state` | §4 |
| I | (N,) | [0,1] | 0, then burn-in | `rest_state.I` (≈ 0.08) | §5 |
| p | (N,B,N_b) | [0,1] | — | x_rest (from initial weights) | §6 |
| q | (N,) | [0,1] | — | `rest_state.r` | §6 |
| e | (N,B,N_b) | [−A, A] | — | 0 | §6 |
| w | (N,B,N_b) | [−w_max, w_max] | U(−w_init, w_init) | persists | §6 |
| R̄ | scalar | [0,1] | 0.25 | persists | §6 (per trial) |
| src, Ṽ | (N,B,N_b) int; (N,N_I) | fixed | drawn from seed | fixed | — |
| *intermediates:* x | (N,B,N_b) | [0,1] | | | §3 |
| H | (N,B) | [−4, 4] | | | §3 |
| D | (N,B) | (−1,1) | | | §3 |
| U | (N,) | ℝ with noise | | | §3 |
| u_I | (N,) | [0,1] | | | §5 |
| δ | (N,B,N_b) | [−A, A] | | | §6 |
| m | scalar | [−1, 1] | | | §6 |
| R | scalar | {0,1} | | | §7 |

### 7.2 Exact execution order [DEF; verified by `scripts/v05_reference_check.py`]

**One training trial** (cue c, context ctx, delay d, K = d + 5):
1. Reset: (r, M_f, M_s, I) ← `rest_state`; p ← x_rest; q ← `rest_state.r`; e ← 0.
2. For k = 0 … K−1, run the step below.
3. After the loop (three_factor only): R̄ ← λ_R R̄ + (1−λ_R) R.

**Step k:**
1. Draw ξ[k] ~ 𝒩(0, σ_ξ²·𝟙_N). Training with σ_ξ > 0 only; otherwise ξ = 0.
2. Snapshot r_prev ← r (this is r[k−1]).
3. Form the source vector σ[k] = (s[k], r_prev) and x[k] = σ[k]_src.
4. Compute H, D, U[k] (using M_f[k], M_s[k], I[k], ξ[k]), then r[k].
5. Compute u_I[k] from r_prev of the I neurons.
6. Update M_f[k+1] (from r[k]) and M_s[k+1] (from the old M_f[k]).
7. Update I[k+1] from u_I[k].
8. If k ≥ K−3, add r_O[k] to the go-window sum.
9. If k = K−1: choice = argmax of the go-window sum; R = 1[choice = target]; m = R − R̄ (three_factor and training). Otherwise m = 0.
10. Compute δ[k] from x[k], p[k], r[k], q[k].
11. Update w: three_factor, if m ≠ 0, w ← clip(w + η m e[k]); pairwise, w ← clip(w + η δ[k]).
12. Update e[k+1], p[k+1], q[k+1].

Steps 10–12 run only when plasticity mode ≠ none and the trial is a training trial. **Evaluation trials** run steps 1–9 with ξ = 0 and no plasticity. **Burn-in** runs steps 2–7 with s = 0 and ξ = 0.

## 8. Rest state

### 8.1 Definition [DEF]
The network rest is a fixed point z* = (r*, r*, r*, u_I(r*)) of the zero-input, noise-free step map, where r* solves

  r* = σ( ( D̄(r*) + (β_f+β_s) r* − g_I Ṽ r*_I + b_s ) / T ),  with D̄_n(r) = (1/B) Σ_b tanh(H_{n,b}(0, r)).

### 8.2 The rest-state mismatch, explained [NUM]
Source: `results/v05_analysis/rest_state.json`, seeds 1–20.
- b_s is derived for D̄ = 0 and I = 0. In the network, I* = Ṽ r*_I ≈ 0.08, because I neurons also rest near 0.08.
- Mean terms of U at the fixed point (dual):

| Term | Value |
|---|---|
| dendritic | +0.0007 |
| traces β r* | +0.131 (the derivation assumes 0.16) |
| **inhibition** | **−0.083** |
| b_s | −1.259 |

- So r* has mean 0.0819 (range 0.069–0.100) for dual and 0.0857 for none, not 0.1.
- **Cause:** the bias derivation omits the inhibition the network produces at rest. It is not a numerical or burn-in error.
- First-order check, gain s = r(1−r)/T = 0.18:

| Memory | Predicted Δr = s·(−g_I I*)/(1 − sβ) | Measured Δr |
|---|---|---|
| none | −0.016 | −0.014 |
| dual | −0.021 | −0.018 |

- **v0.5 decision:** a DOC correction. r_rest_target is the *isolated-neuron* rest; the network rest is r*. No re-tuning of b_s (section 12.2, B3).

### 8.3 Residual after burn-in [NUM]

| Quantity | dual | none |
|---|---|---|
| ‖r_burn − r*‖∞ | 1.5–1.8e-5 | ≤ 7e-17 |
| ‖z_burn − z*‖∞ (all states) | 1.4–1.6e-4 | 5–6e-5 (only the unread M_s) |
| spectral radius ρ of the step Jacobian at z* | 0.9666–0.9685 | 0.95919 = λ_s exactly (decoupled M_s) |
| measured late decay ratio (steps 200–400) | 0.965 | 0.95919 |

- For dual, the slowest mode (τ_eff = −1/ln ρ ≈ 30 steps) is slower than τ_s = 24, because positive trace feedback (β > 0) lengthens relaxation. 150 steps ≈ 5 τ_eff.
- The single-exponential fit differs from ρ by ≤ 0.003; the top eigenvalues form a near-degenerate cluster.
- **After learning** (`results/v05_analysis/decision_and_reset.json`, 1500 Task A trials, frozen hyper-parameters, seeds 1–3, memory none):

| Group | Δw norm | ‖stale rest − current r*‖∞ | max \|δ[0]\| at zero input |
|---|---|---|---|
| B_pairwise | 4.2–4.4 | **0.9–1.3e-3** | 8–11e-5 |
| C_three_factor | 0.03–0.05 | ~1e-5 | ~1e-6 |

  - In the untrained network, δ[0] = 0 exactly.
  - For B_pairwise the stale-rest offset is the **same order as the cue signal at decision time** (1–4e-3, Experiment 004). This is a property of the frozen 001B experiment, recorded as a limitation.

## 9. Bounds that always hold [PROVED] (`STABILITY_ANALYSIS.md` §1)
- r, M_f, M_s, I, u_I, p, q ∈ [0,1] for all k, given initial values in [0,1] (true by construction).
- |H| ≤ √N_b·w_max + |c| = 4.
- |D| < 1.
- |δ| ≤ A and |e| ≤ A.
- |m| ≤ 1.
- |w| ≤ w_max.
- U is bounded when ξ ≡ 0. With noise, U is unbounded but r ∈ [0,1].

**Boundedness is not stability.** Uniqueness of the network rest is **[UNRESOLVED]**: no proof; numerically one fixed point was found per seed. Local asymptotic stability of the rest is **[NUM]** (ρ < 1 on 40/40 seed × configuration cases). Nothing is known about convergence of learning.

## 10. Parameters (frozen experiments)

| Parameter | Symbol | Code-enforced range | Spec range (v0.4 §8) | Value used |
|---|---|---|---|---|
| temperature | T | > 0 | (0, 0.5] | 0.5 (003 stress test also 0.25) |
| trace weights | β_f, β_s | none | β_f+β_s ≤ 4T | 0/0, 0.8/0, 0.8/0.8 |
| trace timescales | τ_f, τ_s | 0 < τ_f < τ_s | τ_f ∈ [3,20], τ_s ≥ 5τ_f | 4, 24 |
| inhibition | g_I, τ_I | ≥ 0, > 0 | — | 1, 3 |
| branches / synapses | B, N_b | ≥ 1 | N_b ≤ 8 | 2, 4 (003: N_b = 4, 7, 12, 23) |
| weight bound / init | w_max, w_init | none checked | (0, 2] | 2, 1 |
| inhibitory density | p_inh | none | — | 0.5 |
| burn-in | — | none | — | 150 steps |
| plasticity traces | τ_p, τ_q, τ_e | > 0, > 0, ≥ 0 | [2,20], [2,20], [0.5d, 2d] | 3, 3, 8 |
| amplitude | A | ≥ 0 | (0,1] | 1 |
| learning rate | η | ≥ 0 | (0,1] | 001B tuned: 0.05 (C, C_v03, D), 0.8 (C_no_elig), 0.005 (pairwise) |
| exploration noise | σ_ξ | ≥ 0 | [0, 0.5] | 001B tuned: 0.1 |
| reward baseline | τ_R, R̄₀ | — | τ_R ∈ [10,200] | 50, 0.25 |

- 001B tuning had all 54 grid cells at chance except one (0.30). The selected η and σ are **first-in-grid ties**, not optima.
- **Range enforcement gap:** β_f+β_s ≤ 4T is reported (`monostable_guaranteed`) but not enforced. w_max, w_init and p_inh are unchecked. Recorded; not changed.

## 11. Capabilities: demonstrated vs not

| Capability | Status | Evidence |
|---|---|---|
| Bounded, finite dynamics | **demonstrated**: [PROVED] bounds plus [EMP] up to 132 neurons and 20,000 steps | §9; Experiment 003 |
| Trace timescales as specified | demonstrated [EMP] | 001A T6/T7 |
| Single-neuron bistability for β > 4T | [PROVED] and [EMP] | review §5; 001A T11 |
| Local stability of network rest | [NUM] | §8.3 |
| Cue encoding, noise-free / σ = 0.1 | decodable by an external linear readout (1.000 / 0.989 end of cue) [EMP] | 002, 004 |
| Retention across delay | **weak**: 21–42× attenuation of the cue signal after cue offset [EMP] | 004 |
| Network's own decision reflects the cue | **refuted** in the untrained network: argmax cue-invariant in 97–99% of cells [NUM] | §7; derivations §6 |
| Learning of any association by either orientation | **not demonstrated**. 001B both orientations at chance. Assay invalid, so [UNRESOLVED] | 001B |
| Benefit of more neurons | refuted for this model [EMP] | 003 |
| Associative memory, consolidation, recall, confidence, abstention, continual learning, generalisation beyond a linear readout, cognition | **no mechanism exists in the model**; not specified, not claimed | — |

## 12. Change log against v0.4-proposed

### 12.1 Adopted in v0.5: all DOC (the text now matches the code; behaviour unchanged)

| # | Item | v0.4 text | v0.5 (= code) |
|---|---|---|---|
| DOC1 | Initial weights | U(−0.2, 0.2) | U(−1, 1) |
| DOC2 | Inhibition | external u_I; "001B uses g_I = 0" | inhibitory population, row-normalised V, g_I = 1 (§2, §5) |
| DOC3 | Inhibition timing | "all RHS use step-k state" | two-step delay from I-neuron rate to U (§5) |
| DOC4 | Topology | absent | §2: pools, fan-in, E-only dendritic sources, O projects nowhere, I–I inhibition |
| DOC5 | Rest state | "network fixed point, unique because β ≤ 4T" | b_s from the isolated neuron; network rest r* ≈ 0.082/0.086; uniqueness unresolved (§8) |
| DOC6 | Per-trial reset | I = 0, M = r_rest | burn-in snapshot, I ≠ 0; p, q from the initial-weight rest; never recomputed (§7) |
| DOC7 | Reward / credit timing | "m at reward steps" | m only at k = K−1; uses e[K−1]; δ[K−1] uncredited; R̄₀ = 0.25, per-trial update (§6) |
| DOC8 | Decision rule | absent | argmax of the go-window sum; ties to lowest index (§7) |
| DOC9 | Pairwise baseline | absent | w ← clip(w + ηδ) every step (§6) |
| DOC10 | Inhibition ablation | absent | `inh_scale` (§5) |
| DOC11 | "slow only" trace variant | specified | not implemented; removed |
| DOC12 | Implementation status header | "NOT STARTED" | implemented at f6bd820 (stated here; the v0.4 file is left unedited as a frozen record) |
| DOC13 | Orientation status | "requires confirmation" | causal = working candidate (user decision, conditional); v03 kept, selectable (§6) |
| DOC14 | r_rest_target meaning | network rest | isolated-neuron rest |

### 12.2 Proposed behavioural changes: NOT adopted (each needs a new model identity and new validation)

| # | Proposal | Problem it addresses | Why not adopted now |
|---|---|---|---|
| B1 | Recompute rest_state and x_rest after weight changes, or reset to the current fixed point | stale rest (§8.3) | changes the 001B learning dynamics; test only inside a pre-registered learning experiment |
| B2 | Initialise w ~ U(−0.2, 0.2) as v0.4 wrote | DOC1 | would change every frozen result; there is no evidence either value is better |
| B3 | Derive b_s at the network operating point (include g_I·u_I*) | §8.2 | no evidence the 0.082 vs 0.1 difference matters; adds per-network fitting |
| B4 | Enforce β_f+β_s ≤ 4T, w_max and p_inh ranges in code | §10 | validation-only change; harmless, but still a code change, so deferred to the next identity |
| B5 | Any change to the decision rule, encoding gain, noise placement or plasticity | §11 failures | forbidden during specification work; candidates are listed as hypotheses in `MATHEMATICAL_FALSIFICATION_PROTOCOL.md` |

## 13. Before v0.5 may be frozen
1. The researcher reviews DOC1–DOC14 and confirms that none of them is in fact an intended behaviour that the *code* gets wrong.
2. `tests/test_v05_spec.py` (reference alignment, sign table, bounds) passes. It does at commit time.
3. The limitations in `MODEL_ASSUMPTIONS_AND_LIMITATIONS.md` are accepted as stated.

The open critical gaps are recorded as limitations, not resolved:
- network-rest uniqueness;
- no learning demonstrated;
- the output decision failure;
- the noise/credit tension.

The user's freeze rule allows that, but it means **v0.5 is a faithful description of a model that has not yet learned anything.**
