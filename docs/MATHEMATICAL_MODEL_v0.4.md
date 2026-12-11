# NEUROGENESIS Mathematical Model v0.4 (PROPOSED)

Status: **proposal**. Every change from v0.3 is labelled `[C#]` and traced to a review finding in `MATHEMATICAL_MODEL_v0.3_REVIEW.md` (`P#`). Unlabelled equations are unchanged from v0.3. Implementation status: **NOT STARTED**.

**Why a v0.4 is justified:** v0.3 has an index ambiguity (P1), a probable sign inversion (P2), an undefined modulator (P4), no network update order (P6) and no exploration source (P5). A network cannot be implemented unambiguously from v0.3. These are corrections, not additions of mechanism.

**Requires researcher confirmation before freezing:** [C2] (plasticity direction).

---

## 1. Indices and time
- Neurons n = 1…N_neu. Branches b = 1…B per neuron. Synapses i ∈ S_{n,b}, with |S_{n,b}| = N_b equal for all (n, b). **[C1]**
- Discrete step k, Δt = 1 (dimensionless). All τ are in steps. Every quantity is dimensionless.
- Plastic weight: w_{n,b,i}. **[C1]**

## 2. Inputs **[C4]**
- x_{n,b,i}[k] = s_i[k] if source i is an external channel, with s_i[k] ∈ [0,1] (ASSUMPTION, stated).
- x_{n,b,i}[k] = r_m[k−1] if source i is neuron m. That is a one-step synaptic delay, which removes the algebraic loop.

## 3. Neuron
```
H_{n,b}[k] = (1/√N_b) Σ_{i∈S_{n,b}} w_{n,b,i}[k] x_{n,b,i}[k] + c_{n,b}          (c = branch bias, fixed)
D_{n,b}[k] = tanh(H_{n,b}[k])
U_n[k]     = Σ_b a_b D_{n,b}[k] + β_f M_{f,n}[k] + β_s M_{s,n}[k] − g_I I_n[k] + b_s + ξ_n[k]     [C6]
r_n[k]     = σ(U_n[k] / T)
```
- a_b = 1/B, fixed, not learned. **[C8]**
- ξ_n[k] ~ N(0, σ_ξ²), iid across n and k, **training only**. ξ ≡ 0 in evaluation. **[C6]** Justification: P5 (credit assignment needs reward-correlated variability). It is ablated in 001B.

## 4. Soma traces (activity filters, not "memory systems")
```
M_{f,n}[k+1] = λ_f M_{f,n}[k] + (1−λ_f) r_n[k]
M_{s,n}[k+1] = λ_s M_{s,n}[k] + (1−λ_s) M_{f,n}[k]          (Jacobi: uses M_f[k]) [C9]
λ_x = exp(−1/τ_x)
```
Ablation conventions (no other parameter changes):
- *none*: β_f = β_s = 0.
- *fast only*: β_s = 0.
- *slow only*: a single trace M_1[k+1] = λ_s M_1 + (1−λ_s) r[k] with coefficient β_1, and β_f = β_s = 0.
- *dual*: as above.

## 5. Inhibition (external subtractive input) **[C10]**
```
I_n[k+1] = λ_I I_n[k] + (1−λ_I) u_{I,n}[k],   u_I ∈ [0,1]
```
Not adaptive. Experiment 001B uses g_I = 0.

## 6. Plasticity: continuous three-factor rule with global scalar modulator
```
p_{n,b,i}[k+1] = λ_p p[k] + (1−λ_p) x_{n,b,i}[k]          (presynaptic trace)
q_n[k+1]       = λ_q q_n[k] + (1−λ_q) r_n[k]             (postsynaptic trace, SEPARATE from M_f) [C11]
δ_{n,b,i}[k]   = A_+ p_{n,b,i}[k] r_n[k] − A_− x_{n,b,i}[k] q_n[k]      [C2: causal orientation]
e_{n,b,i}[k+1] = λ_e e[k] + (1−λ_e) δ[k]
w_{n,b,i}[k+1] = clip(w[k] + η m[k] e[k], −w_max, w_max)
```
- **[C2]** v0.3 had A₊·x·q − A₋·p·r, which is anti-causal (P2). v0.4 swaps the *pairing*: pre-before-post potentiates. If the anti-causal form was intended, keep v0.3's pairing and name it "anti-causal".
- **[C3]** Default A₊ = A₋ = A (no timing-independent drift; P3). Unequal values are allowed only as a declared variant.
- **[C5] Modulator.** m_{n,b,i}[k] = m[k] = R[k] − R̄[k], broadcast identically to every plastic synapse. R[k] ∈ {0,1} at reward steps; m[k] = 0 at other steps. R̄[k+1] = λ_R R̄[k] + (1−λ_R) R[k], updated at reward steps only. **This is a globally computed teaching signal** and must be described as such.
- Weight update uses e[k], i.e. one-step credit lag (P15, unchanged, stated).
- Plasticity is frozen (η = 0) during evaluation.

## 7. Update order for one step k (Jacobi; all right-hand sides use step-k state)
1. Read external inputs s[k] and delayed rates r[k−1]; form x[k].
2. Draw ξ[k] (training) or set it to 0 (evaluation).
3. Compute H, D, U, r[k] for all neurons.
4. Compute δ[k] from p[k], q[k], x[k], r[k].
5. If k is a reward step: compute R[k] and m[k] = R[k] − R̄[k]; otherwise m[k] = 0.
6. w[k+1] = clip(w[k] + η m[k] e[k]).
7. Update e[k+1], p[k+1], q[k+1], M_f[k+1], M_s[k+1], I[k+1], and R̄[k+1] (if reward step).

## 8. Parameter constraints and ranges

| Parameter | Range / rule | Reason |
|---|---|---|
| T | (0, 0.5] in 001 | dendritic swing tanh(1/(2T)) ≥ 0.76 |
| b_s | set so that r_rest ∈ [0.05, 0.2]; report the value | P10 |
| β_f + β_s (or β_1) | **≤ 4T** (hard) | uniqueness of steady state; no latch (P7) |
| β_f, β_s individually | [−4T, 4T] | sign is a declared hyperparameter (P16) |
| τ_f | [3, 20] | τ_f ≫ Δt, otherwise M_f degenerates to a 1-step delay |
| τ_s | [5τ_f, 200] | timescale separation ≥ 5 |
| τ_p, τ_q | [2, 20] | |
| τ_e | [0.5·d, 2·d], d = reward delay from cue | optimum λ_e = (d−1)/d |
| A₊ = A₋ = A | (0, 1] | |
| η | (0, 1] | |
| w_max | (0, 2] | |
| N_b | equal for all branches; ≤ 8 in 001 | P8 |
| σ_ξ | [0, 0.5] in units of U | |
| λ_R | τ_R ∈ [10, 200] reward events | |

## 9. Initial conditions **[C7]**
- w ~ U(−0.1·w_max, 0.1·w_max). The sparse topology mask is drawn from the seed.
- r_rest: the unique solution of r = σ((Σ_b a_b tanh(c_b) + β r + b_s)/T), with zero external input, no noise and recurrent input at rest. Solve by bisection (unique because β ≤ 4T).
- M_f = M_s = q = r_rest. p = rest value of the source (0 for silent external channels, r_rest for neurons). e = 0. I = 0. R̄ = 1/C (chance reward rate, C = number of response classes).
- Per-trial reset (001B): soma traces, I, p, q and e reset to the values above at trial start. Weights and R̄ persist.

## 10. Numerical conventions
- float64 throughout. Logistic via a stable form (`scipy.special.expit` or piecewise). The bounds check uses [0,1], because σ rounds to 1.0 above z ≈ 36.7.
- Assert finiteness of every state each step in tests. Deterministic RNG: NumPy `PCG64` from `SeedSequence(seed).spawn(...)`, with separate streams for topology, initial weights, task and noise. Single-threaded BLAS.
- Report the realised timescales (fitted decay constants), not only the nominal τ.

## 11. Explicitly NOT in v0.4
Adaptive threshold (other than the negative-β equivalent), adaptive or self-inhibition, dynamic topology, structural plasticity, calcium, ion channels, spikes, learned a_b / β / T, per-neuron modulators.
