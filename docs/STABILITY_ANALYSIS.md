# NEUROGENESIS v0.5: Stability, Boundedness and Convergence

Companion to `NEUROGENESIS_MATHEMATICAL_MODEL_v0.5.md`.

**Central rule of this document:** *bounded activation is not network stability, and neither is learning convergence.* Each property below is stated separately, with its own evidence level.

| Property | Status |
|---|---|
| Boundedness of every state variable | **[PROVED]**, for all parameters and all inputs in [0,1] |
| Uniqueness of the single-neuron rest (β ≤ 4T) | **[PROVED]** |
| Uniqueness of the *network* rest | **[PROVED] for 7/20 no-memory networks at their initial weights. [UNRESOLVED] otherwise.** Numerically one fixed point was found in all 40 cases. |
| Local asymptotic stability of the network rest | **[NUM]**: spectral radius 0.959–0.968 < 1, 40/40 |
| Global convergence to rest from any state | **[UNRESOLVED]**; [EMP] recovery in every frozen test |
| Stability of driven dynamics | [EMP] only: Experiment 003, up to 132 neurons and 20,000 steps |
| Convergence of learning | **[UNRESOLVED]: no result of any kind**; no learning has been demonstrated |

---

## 1. Boundedness [PROVED]

Assume external inputs s ∈ [0,1], and initial r, M_f, M_s, I, p, q ∈ [0,1].

1. **Rates.** r = σ(U/T) ∈ (0,1) for any finite U. In float64, σ rounds to exactly 1.0 for z ≳ 36.7, so r ∈ [0,1]. The stable piecewise form never overflows (`neuron.py:22–30`). This holds even when noise makes U unbounded.
2. **Presynaptic signals.** x is either s ∈ [0,1] or r ∈ [0,1].
3. **Traces and inhibition.** M_f, M_s, I, p and q are each updated as λ·(old) + (1−λ)·(new) with λ ∈ (0,1). The new value is r, M_f, u_I, x or r respectively, each in [0,1]. A convex combination of values in [0,1] stays in [0,1]; by induction this holds for all k. u_I is a convex combination (Ṽ rows sum to 1) of I-neuron rates, so u_I ∈ [0,1].
4. **Dendrites.** |H| ≤ (1/√N_b)·N_b·w_max + |c| = √N_b·w_max + |c| (= 4 at N_b = 4, w_max = 2, c = 0). |D| = |tanh H| < 1.
5. **Soma potential without noise.** |U| ≤ 1 + |β_f| + |β_s| + g_I + |b_s|.
6. **Learning quantities.** |δ| ≤ A, |e| ≤ A, |m| ≤ 1, |w| ≤ w_max (derivations §5).

**What this does *not* give.** These bounds hold for any parameters and any weights. They therefore cannot distinguish a network that settles to rest from one that oscillates, latches, or wanders chaotically inside [0,1]^N. Boundedness is a property of the squashing functions, not of the network.

## 2. Uniqueness of the network rest state

### 2.1 Reduction [PROVED]
At a fixed point of the zero-input step map, M_f = M_s = r and I = Ṽ r_I. So every fixed point has the form z* = (r*, r*, r*, Ṽ r*_I), where r* solves r = Φ(r) with

  Φ(r) = σ( ( D̄(r) + β r − g_I Ṽ r_I + b_s ) / T ),  β = β_f + β_s.

Uniqueness of the network rest is therefore equivalent to uniqueness of the fixed point of Φ on [0,1]^N. Φ maps [0,1]^N into itself.

### 2.2 Sufficient condition: contraction [PROVED]
The Jacobian is JΦ = diag(σ′/T)·(J_D + β𝟙 − g_I Ṽ_I), where:
- σ′ ≤ 1/4;
- |∂D̄_n/∂r_m| ≤ (1/B) Σ_{(b,i): src = m} |w_{n,b,i}|/√N_b, because tanh′ ≤ 1;
- ‖Ṽ‖∞ = 1.

Hence, for all r:

  ‖JΦ(r)‖∞ ≤ L := (1/(4T)) · ( max_n (1/B)Σ_{b,i ∈ recurrent} |w_{n,b,i}|/√N_b + β + g_I ).

If L < 1, Φ is a contraction in the ∞-norm on the convex set [0,1]^N (mean-value inequality), and Banach's theorem gives exactly one fixed point. Fixed-point iteration also converges from any r in [0,1]^N. *Caveat:* that is the reduced map, not the full trace dynamics.

### 2.3 Evaluating the bound

| Case | L | Uniqueness proved? |
|---|---|---|
| Worst case allowed by the constraints (all 8 synapses recurrent, \|w\| = w_max = 2), no memory | (4 + 0 + 1)/2 = **2.5** | no |
| Worst case, dual (β = 1.6) | (4 + 1.6 + 1)/2 = **3.3** | no |
| Actual initial weights, seeds 1–20, no memory | 0.94 – 1.13 | **yes for 7/20 seeds** (3, 6, 8, 9, 11, 18, 19) |
| Actual initial weights, seeds 1–20, dual | 1.74 – 1.93 | no, on any seed |

Source: `results/v05_analysis/rest_state.json` (`lipschitz_actual_init`, plus (β+g_I)/(4T)). The smallest margin below 1 among the proved seeds is 0.002 (L = 0.998). That is far above float64 rounding in computing L (about 1e-15).

**Conclusion [PROVED].**
- The single-neuron condition β ≤ 4T does **not** imply network uniqueness. v0.4 §9 claimed it did; that is correction DOC5.
- For the dual-memory networks used in every learning arm with memory, uniqueness is **not proved**. The trace feedback β alone contributes β/(4T) = 0.8, and inhibition contributes g_I/(4T) = 0.5.
- After learning the weights change, so even the 7 proved cases need the bound re-evaluated.
- L > 1 does **not** imply non-uniqueness. The bound is sufficient only, and it uses the global worst-case gain σ′ = 1/4, whereas at rest σ′/T ≈ 0.15.

### 2.4 Numerical search [NUM]
Damped Newton from the burn-in state plus 40 uniformly random starts in [0,1]^N, for each of 20 seeds × {none, dual}. Exactly one fixed point was found every time (residual ≤ 4e-17).
- This is evidence, not proof: a finite search cannot rule out further fixed points.

## 3. Local stability of the rest [NUM]

**Full state z = (r_prev, M_f, M_s, I) ∈ ℝ^{4N}.** The step Jacobian at z* (`scripts/v05_rest_state.py`, analytic) has the block form

```
      r_prev        M_f                    M_s              I
r'  [ S J_D        S β_f                  S β_s            −S g_I        ]
M_f'[ (1−λ_f)S J_D  λ_f + (1−λ_f) S β_f    (1−λ_f) S β_s    −(1−λ_f) S g_I ]
M_s'[ 0            (1−λ_s)                λ_s              0             ]
I'  [ (1−λ_I) Ṽ_I   0                      0                λ_I           ]
```
with S = diag(r*(1−r*)/T).

| Memory | spectral radius ρ (20 seeds) | Slowest mode | ‖r_burn − r*‖∞ after 150 steps |
|---|---|---|---|
| none | 0.959189 = λ_s exactly | M_s, which is updated but unread when β_s = 0. **r itself converges to machine precision.** | ≤ 7e-17 |
| dual | 0.9666 – 0.9685 | near-degenerate cluster of coupled trace modes; τ_eff = −1/ln ρ ≈ 30 steps > τ_s = 24, because the positive trace feedback β slows relaxation | 1.5 – 1.8e-5 |

- The measured late-time decay (steps 200–400 after burn-in) is 0.965 for dual, within 0.003 of ρ. The near-degeneracy of the top eigenvalues explains the gap. For none it is 0.95919, matching ρ.
- **Interpretation.** ρ < 1 in 40/40 cases means the rest state is locally asymptotically stable at the initial weights, with relaxation time about 30 steps (dual) or 24 steps (unread M_s, none).
- This is numerical evidence: float64 eigenvalues, no interval bounds. It says nothing about states far from rest, and nothing after weights change.

**Effect on the frozen experiments [EMP, from §3].**
- With dual memory, trials start 1.6e-5 away from the rest of the initial weights.
- Trials last 7–11 steps, less than one τ_eff. Every trial therefore inherits a slow drift that is identical across cues.
- That drift is 2–3 orders of magnitude smaller than the cue signal at decision time (1–4e-3), so it does not explain any frozen result.

## 4. Single-neuron latch [PROVED, from the v0.3 review §5]
- For β > 4T, a single neuron can have three steady states: it can latch "on" after input is removed.
- The frozen experiments use β ≤ 1.6 < 4T = 2.
- The code reports `monostable_guaranteed`, but **does not enforce** it (spec §10, proposal B4).

## 5. Driven dynamics [EMP only]

From the frozen experiments:
- 001A: T1–T4, T10, including extreme parameters.
- Network dynamics N1–N3.
- Experiment 003: S1–S8 at 20, 36, 68 and 132 neurons, 20,000 steps, noise up to σ = 0.6.

All runs bounded, finite, recovering after input, and bitwise reproducible.

**No theorem covers input-driven or noisy trajectories.** In particular:
- no input-to-state stability result;
- no bound on the recovery time from an arbitrary state.

## 6. Learning dynamics [UNRESOLVED]
- No convergence result exists, or is claimed, for either orientation, the three-factor rule or the pairwise rule.
- [EMP] 001B: three-factor arms moved weights by Δw ≈ 0.12 in norm and nothing saturated. Pairwise moved Δw ≈ 8.7, with 9.9% of weights at the clip bound. In pairwise, clipping is the only limit on growth (v0.3 review P3), and that is consistent with saturation.
- Any future convergence claim needs either a derivation (none is available for a scalar-reward three-factor rule in a recurrent network with these nonlinearities) or a pre-registered experiment.
