# Experiment 001: Results

- **Protocol:** `docs/EXPERIMENT_001_REVISED.md`, frozen at commit 0dd3e6f before any run.
- **Code:** commit f6bd820, which is unchanged in 4bba6b7. Every manifest records `source_dirty: false`.
- **Environment:** Python 3.13.18, NumPy 2.5.5, 4 CPUs, BLAS threads = 1.
- **Labels used below:** FACT = measured. EXPLORATORY = not pre-registered.

## 001A: Single neuron (5 seeds; variants A–E)

**Decision (pre-registered rule): ITERATE.** 15 of 186 gated checks failed. There were no stability failures.

| Test | Expected | Actual | Result |
|---|---|---|---|
| T1 zero input | r stays at rest (< 1e-9) | 0.0 deviation, all variants | 25/25 PASS |
| T2 constant input | matches the bisection fixed point (< 1e-6) | error 0.0 | 25/25 PASS |
| T3 repeated pulses | bounded and finite | bounded | 25/25 PASS |
| T4 input then silence | recovers within 10·τ_s | recovered | 25/25 PASS |
| T5 history (no-memory variants A, D) | \|Δr\| < 1e-12 | 0.0 | 10/10 PASS |
| T5 history (memory variants B, C, E) | \|Δr\| ≥ 0.01 | seed 11 only; 0.0015–0.0038 on seeds 12–15 | 3/15 PASS |
| T5b dual-specific history | fast-only < 1e-6 and dual ≥ 1e-3 | dual 0.00088 (seed 13), 0.00065 (seed 15) | 3/5 PASS |
| T6 fitted τ_f | 4 ± 2% | 4.000 | 10/10 PASS |
| T7 fitted τ_s | 24 ± 5% | 24.000 | 10/10 PASS |
| T8 inhibition, linear prediction | within 15% at u_I = 0.1 | within 15% | 5/5 PASS (sign check also 5/5) |
| T9 memory × inhibition | within 15% at u_I = 0.1 | seed 11: amplification 3.93 vs predicted 2.65 (48%) | 4/5 PASS (sign check 5/5) |
| T10 extreme parameters | finite; states in [0,1] | all finite and bounded | 16/16 PASS |
| T11 bistability (β = 3 > 4T) | latch demonstrated (descriptive) | latch demonstrated | 5/5 as expected |

**Why the gated checks failed.** Both causes are real effects, not bugs.

T5 and T5b:
- The measured Δr matches the linear prediction s·(β_f ΔM_f + β_s ΔM_s) to 3–4 digits.
- On seeds 12 and 13 the drive at x = 0.8 is negative, so the "history" is a suppression.
- At these parameters, the memory effect on the rate is real but small: 1e-3 to 1e-2.

T9:
- At u_I = 0.1, the linear prediction fails because of curvature near sβ ≈ 0.62.
- The measured amplification converges to the predicted 2.649 as u_I shrinks: 0.03 → 2.94, 0.01 → 2.74, 0.001 → 2.658.

Cost: 21 µs per neuron-step.

## Network dynamics (20 neurons; seeds 21–25)

**PASS:**
- N1 bounded and finite.
- N2 recovers.
- N3 bitwise reproducible.

| Configuration | History L2 | Recovery (steps) | E mean during input |
|---|---|---|---|
| dual memory + inhibition | 6.5e-3 | 16.5 | 0.083 |
| no memory + inhibition | 4.5e-5 | 0.5 | 0.086 |
| dual memory, inhibition silenced | 9.5e-3 | 33.7 | 0.106 |
| no memory, inhibition silenced | 0 | 0 | 0.102 |

- Noisy run (σ = 0.6, 5000 steps): bounded, with 4% of samples below a rate of 0.01 and none above 0.99.

## 001B: Network learning (20 test seeds; tuned on dev seeds 101–103)

**Every neural arm is at chance.** Chance is 0.25.

| Group | acc A after A | acc A after B | acc B after B | acc A′ | Δw norm | Saturated |
|---|---|---|---|---|---|---|
| A_fixed | 0.247 ± 0.011 | 0.247 | 0.250 | 0.250 | 0 | 0 |
| B_pairwise | 0.250 ± 0.000 | 0.250 | 0.253 | 0.250 | 8.66 | 9.9% |
| C_three_factor | 0.250 ± 0.000 | 0.250 | 0.250 | 0.250 | 0.12 | 0 |
| C_v03_orientation | 0.247 | 0.247 | 0.250 | 0.250 | 0.12 | 0 |
| C_no_eligibility | 0.250 | 0.253 | 0.250 | 0.250 | 5.77 | 1.5% |
| D_fast_memory | 0.247 | 0.247 | 0.250 | 0.250 | 0.13 | 0 |
| D_dual_memory | 0.245 ± 0.022 | 0.242 | 0.250 | 0.250 | 0.13 | 0 |
| E_replay | 0.245 | 0.237 | 0.250 | 0.250 | 0.17 | 0 |
| E_ctrl_extra_training | 0.245 | 0.240 | 0.250 | 0.250 | 0.18 | 0 |
| **table_bandit** (non-neural) | **1.000** | **1.000** | **1.000** | **1.000** | — | — |
| reservoir_readout (supervised) | 0.250 | 0.250 | 0.250 | 0.250 | — | — |

- No neural arm reached the target on any seed.
- table_bandit reached the target on 20/20 seeds: median 300 trials for A and B, 250 for A′.
- There were no non-finite runs.
- In tuning, all 54 grid cells scored 0.25 on dev seeds, except C_no_eligibility at η = 0.8 (0.30). The "best" hyper-parameters are therefore arbitrary first-in-grid ties.

**Primary contrasts (Holm-corrected paired bootstrap).** All failed.

| Contrast | Mean difference | Confidence interval | Threshold | Result |
|---|---|---|---|---|
| P1 C − A | +0.0025 | [0, 0.01] | 5 pp | FAIL |
| P2 C − B | 0.0 | [0, 0] | 5 pp | FAIL |
| P3 D − C | −0.005 | [−0.02, 0] | 5 pp | FAIL |
| P4 D − D_fast | −0.0025 | [−0.01, 0] | 3 pp | FAIL |
| P5 E − E_ctrl | −0.0025 | [−0.01, 0] | 5 pp | FAIL |

**Pre-registered reading:**
- P1 fails and C ≈ A, which maps to "KILL this rule form".
- P3, P4 and P5 failing maps to: neuron memory, the slow trace and replay are not justified.

## Validity problem: the positive control failed

The supervised reservoir readout is at exactly 0.25 on every seed. So **this experiment could not have detected learning even from a supervised learner.** The pre-registered KILL reading therefore rests on an insensitive test. I report it, but I do not treat it as evidence about the rule.

**EXPLORATORY diagnostic** (`scripts/diag_cue_information.py`; output in `results/diagnostics/cue_information.txt`). Setup: fixed initial weights, no noise, seeds 1–10.

| Arm | Cue separation in go-window rates | Within-cue spread | Nearest-centroid decode (leave-one-delay-out) | Distinct output choices / 4 |
|---|---|---|---|---|
| no memory | 9.3e-4 | 4.0e-4 | 0.87 | 1.1 |
| dual memory | 1.8e-3 | 4.4e-4 | 1.00 | 1.1 |

**Interpretation:**
- FACT: cue information does reach the go window and is decodable. Dual memory roughly doubles the separation and decodes perfectly.
- FACT: that information is about 1e-3 in rate units, against a resting rate of 0.1. The output argmax is set by fixed per-neuron offsets, so the network gives the same answer to (almost) every cue.
- HYPOTHESIS: the bottleneck is signal scale, not the learning rule. The weight changes the reward-modulated rule makes (Δw norm ≈ 0.12 over 1500 trials) are far too small to overcome the offsets. The unscaled delta-rule readout cannot either.

**Probable causes** (from the 001A analysis):
- low gain s = r(1−r)/T ≈ 0.18 at rest 0.1;
- inputs averaged by 1/√N_b and the convex branch sum;
- a 2-step cue followed by a 2–6-step delay;
- a single scalar reward per trial.

## Decision: ITERATE on the experimental design. The rule is not yet killed.

The pre-registered rule says KILL. I am not applying it, because the positive control failed. Applying it would be a conclusion drawn from a broken instrument. This deviation is stated openly, not hidden.

**Next cheapest test (to be pre-registered before running):**
1. **Positive-control gate.** Build a standardised-feature logistic readout. It must reach ≥ 0.9 on Task A before any rule comparison is run.
2. **Fix the signal scale.**
   - Raise input gain by one of: dropping 1/√N_b for positive inputs (P8), or raising the cue amplitude or cue duration.
   - Or read out from the go-window *change from rest* instead of raw rates.
   - Choose one, justified only by the positive control.
3. **Rerun P1–P5 unchanged.** Kill criterion: if, with a passing positive control, C − A is still < 5 pp, kill the rule form.

## Answer to the slow-memory question

Yes. Removing slow memory makes the hypothesis easier to test without losing its central purpose. The case for that:
- In this design M_s is a within-trial activity filter. Retention across tasks can only live in weights or replay.
- Its measured effect on the rate is 1e-3 to 1e-2 (001A).
- It does improve decodability in the diagnostic, but it produced no behavioural difference in 001B.

Keep it only as the D vs D_fast contrast arm.
