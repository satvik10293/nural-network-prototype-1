# Experiment 001 (Revised): Pre-registered Protocol

Model: `MATHEMATICAL_MODEL_v0.4.md` (v0.3 plus labelled corrections). Written and committed **before** any 001A/001B result was produced. Any later deviation must be recorded in a "Deviations" section appended below. The pre-registered text must not be edited.

The original 001 specification (Groups A–D) was never found. This protocol replaces it and closes the confound in which every group had dual memory.

## Common fixed settings (a priori, not tuned)

| Setting | Value |
|---|---|
| Branches B, synapses per branch N_b | 2, 4 |
| T | 0.5 (4T = 2) |
| Resting rate | b_s chosen per configuration so the isolated neuron's rest is r_rest = 0.1 |
| Branch bias c | 0 |
| β_f, β_s (when enabled) | 0.8, 0.8 (β_f + β_s = 1.6 < 4T); positive sign = persistence |
| τ_f, τ_s | 4, 24 (ratio 6) |
| g_I, τ_I | 1.0, 3 |
| A₊ = A₋ | 1.0 |
| τ_p = τ_q | 3 |
| τ_e | 8 |
| τ_R | 50 reward events |
| w_max | 2.0; initial w ~ U(−1, 1) |
| Precision, RNG | float64; NumPy PCG64 via SeedSequence |

---

## 001A: Single-neuron dynamics (implementation verification, not a scientific claim)

- Neuron: one neuron, B = 2, N_b = 4, external inputs only, plasticity off.
- Variants:
  - N-A: no memory (β = 0, g_I = 0)
  - N-B: fast only (β_f = 0.8)
  - N-C: dual (0.8, 0.8)
  - N-D: inhibition only (β = 0, g_I = 1)
  - N-E: dual + inhibition
- Weights: fixed, drawn from 5 seeds (11–15). Results are reported per seed.

| Test | Input | Expected (from analysis) | Pass criterion |
|---|---|---|---|
| T1 zero input | x = 0, 200 steps, from rest | r stays at rest | \|r − r_rest\| < 1e−9 for all k |
| T2 constant input | x = 0.8 on all synapses, 300 steps | converges to unique fixed point | final \|Δr\| < 1e−8; matches bisection fixed point within 1e−6 |
| T3 repeated pulses | 5-step pulses every 20 steps, ×10 | bounded periodic response; memory accumulates | all states in bounds; no NaN |
| T4 input then silence | 100 steps at 0.8, then 0 | return to rest | recovery time (\|r − r_rest\| < 0.01) finite and < 10·τ_s |
| T5 history dependence | two histories (H1: 0.8 for 50 steps then 10 steps 0; H2: 60 steps 0), then identical probe | N-A: identical; memory variants: different | N-A \|Δr\| < 1e−12; N-C \|Δr\| ≥ 0.01 |
| T5b dual-specific history | H1/H2 constructed so M_f is equal at probe | fast-only cannot distinguish; dual can | N-B \|Δr\| < 1e−6; N-C \|Δr\| ≥ 1e−3 |
| T6 fast decay | β = 0, pulse then silence | M_f decays at λ_f | fitted τ within 2% of 4 |
| T7 slow decay | same | M_s asymptotic decay at λ_s | fitted τ (late tail) within 5% of 24 |
| T8 controlled inhibition | constant drive, step u_I = 0.5 | r decreases; steady-state Δr ≈ −s·g_I·ΔI/(1−sβ) | sign correct; magnitude within 15% of the linear prediction for small u_I = 0.1 |
| T9 memory × inhibition | N-E vs N-D at the same drive | amplification 1/(1−sβ) | measured ratio within 15% of predicted |
| T10 extremes | T ∈ {0.05, 5}; τ_f ∈ {1.01, 50}; τ_s ∈ {τ_f + 1, 2000}; x ∈ {0, 1}; w = ±w_max; β = 4T (boundary) | bounded, finite | no NaN/inf; r ∈ [0,1]; M ∈ [0,1]; I ∈ [0,1] |
| T11 bistability demo | β_f + β_s = 3 > 4T | latch possible (expected failure mode) | documented; **not** a fail |

**001A decision:** PASS if T1–T10 pass for all variants and seeds. ITERATE if any analytic-match test fails (math or implementation error). FAIL if non-finite or unbounded states occur.

---

## 001B: 20-neuron network, local learning

### Network
- 20 neurons:
  - 12 excitatory hidden (E), indices 0–11
  - 4 inhibitory (I), indices 12–15
  - 4 output (O), indices 16–19
- Every neuron has B = 2 branches × N_b = 4 = 8 synapses, drawn without replacement from 18 sources: 6 external channels + 12 E neurons, excluding self. Density 8/18. Topology is fixed per seed.
- Neuron-sourced inputs use r[k−1] (synchronous, one-step delay).
- Inhibition: u_I,n[k] = Σ_m v_nm r_m[k−1] / Σ_m v_nm over the 4 I neurons. v_nm = 1 with probability 0.5 (at least one per neuron), v_nn = 0. Fixed, not plastic.
- Plastic synapses: all 160 dendritic synapses (learning groups only). The inhibitory projections v are never plastic.
- Reset: every trial starts from a stored state, obtained by a 150-step burn-in with zero input, no noise and no plasticity.

### Tasks
- External channels: 0–3 cue, 4 context, 5 go.
- Trial: cue (2 steps) → delay D ∈ {2..6} uniform (no cue) → go window (3 steps, go = 1). Context = 1 for the whole trial in Task B.
- Decision: argmax over O-neuron mean rate in the go window.
- Reward R = 1 if correct else 0, delivered at the last go step.

| Task | Context | Mapping (cue → response) |
|---|---|---|
| A | 0 | identity [0,1,2,3] |
| B | 1 | [2,3,0,1] |
| A′ (shifted A) | 0 | [1,0,2,3] |

- Phases: A 1,500 trials → B 1,500 → A′ 1,000. Cue and delay are drawn iid.
- Evaluation: all 4 cues × 5 delays = 20 deterministic trials per task (no noise, plasticity frozen). Run every 100 training trials and at phase ends. Chance = 25%.

### Groups (differ only in the named mechanism)

| Group | Plasticity | Modulator | Eligibility | Soma memory | Replay |
|---|---|---|---|---|---|
| A | none | – | – | none | – |
| B | pairwise: w += η·δ every step | none | none | none | – |
| C | three-factor | m = R − R̄ (global broadcast) | τ_e = 8 | none | – |
| C-v03 | as C, v0.3 rule orientation (anti-causal) | same | same | none | – |
| C-noelig | as C, λ_e = 0 | same | none | none | – |
| D-fast | as C | same | same | fast only (β_f = 0.8) | – |
| D | as C | same | same | dual | – |
| E | as D | same | same | dual | replay |
| E-ctrl | as D | same | same | dual | matched extra updates on **current-phase** trials |

- All groups receive the same training noise ξ (σ_ξ from tuning), the same topology, the same initial weights, the same trial sequences and the same evaluation sets per seed.
- **Replay (E):**
  - Buffer: up to 64 trial records (cue, context, delay, correct response) per completed phase.
  - Every 10 training trials in phases B and A′, 5 trials from earlier phases are re-run offline (noise on, plasticity on, reward against the stored response).
  - E-ctrl runs the same number of extra trials, drawn from the current phase's task.
  - Buffer bytes are reported.

### Baselines (separate category)
1. **Table-bandit** (non-neural): Q[(context, cue), response], α = 0.1, ε = 0.1 in training, greedy in evaluation. Same reward signal. This is a simple solution of the task, not a competitor for locality claims.
2. **Fixed reservoir + supervised delta readout**: group-A dynamics with dual memory, plus a 4×13 linear readout on mean E rates in the go window, trained with a label delta rule (lr 0.1). It is supervised, labelled as such, and measures whether cue information is decodable.
3. **Chance** = 25%.

### Tuning (equal budget per learning group)
- Grid η × σ_ξ: 3 × 3.
  - Groups C, C-v03, C-noelig, D-fast, D: η ∈ {0.05, 0.2, 0.8}.
  - Group B: η ∈ {0.005, 0.02, 0.08}, because it updates every step instead of once per trial.
  - σ_ξ ∈ {0.1, 0.3, 0.6} for all.
- Dev seeds 101–103. Phase A only. Selection metric: mean dev Task-A accuracy at the end of phase A.
- E and E-ctrl inherit D's selection. A and the baselines are not tuned.
- Test seeds 1–20 are never used in tuning.

### Metrics
- Accuracy on A, B and A′ at each checkpoint.
- acc_A_after_A, acc_A_after_B (retention), acc_B_after_B, acc_A′_after_A′, acc_B_after_A′.
- Forgetting = acc_A_after_A − acc_A_after_B.
- Trials-to-target: the first checkpoint with accuracy ≥ 0.8 sustained at the next checkpoint; censored at the phase length.
- Weight change ‖Δw‖, saturation fraction (|w| ≥ 0.99·w_max).
- Rate distribution (mean, fraction r > 0.99 or r < 0.01), finiteness.
- Runtime and peak RSS.

### Primary contrasts (paired over 20 test seeds; percentile bootstrap, 10,000 resamples; Holm over P1–P5)

| ID | Contrast | Metric | Threshold |
|---|---|---|---|
| P1 | C − A (does three-factor learning learn?) | acc_A_after_A | ≥ +5 pp and Holm CI > 0 |
| P2 | C − B (modulated eligibility vs pairwise) | acc_A_after_A | ≥ +5 pp, CI > 0 |
| P3 | D − C (neuron memory) | acc_A_after_A | ≥ +5 pp, CI > 0 |
| P4 | D − D-fast (dual vs fast only) | acc_A_after_A | ≥ +3 pp, CI > 0 |
| P5 | E − E-ctrl (replay vs matched extra training) | acc_A_after_B | ≥ +5 pp, CI > 0 |

Secondary (descriptive, no decision weight): C vs C-v03, C vs C-noelig, forgetting, A′ adaptation, B learning, the baselines.

### Decision rules (pre-registered)
- P1 fails → "local three-factor learning not demonstrated in this network". Overall **ITERATE** (if C is above chance on dev) or **KILL** this rule form (if C ≈ A).
- P3 fails → neuron memory not justified for this task; remove it from the next design.
- P4 fails → slow trace not justified; use a single trace.
- P5 fails → replay not justified over extra training.
- A Table-bandit win is expected and is reported, not hidden. It shows the task is easy for non-neural methods; the claim under test is narrower: can *this local rule in this network* learn, retain and adapt.

### Compute budget
- Cap: 2 CPU-hours total.
- If the measured pilot cost exceeds the cap, reduce test seeds to 10 and record the deviation.

---

## Deviations log (appended after the protocol was frozen; the text above is unchanged)

- **DV1: proceeding past 001A = ITERATE.**
  - 001A returned ITERATE: 15 of 186 gated checks failed.
  - All failures are effect-size or linear-approximation failures:
    - T5: history effect below 0.01 on seeds where the drive at x = 0.8 is weak or negative.
    - T5b: dual history effect below 1e-3 on 2 seeds.
    - T9: 48% deviation from the *linear* prediction at u_I = 0.1. It converges to the prediction as u_I → 0.
  - There were no stability failures: T1–T4 and T10 all pass.
  - The build instruction gates network learning on *unstable* dynamics only, so 001B was run anyway.
  - The thresholds were not changed.
- **DV2: implementation choices not fixed by the protocol.**
  - The modulator is delivered once per trial, at the last go-window step.
  - The replay buffer holds the last 64 trials per phase.
  - These were fixed in code (commit f6bd820) before any official 001B run.
- **DV3: the pre-registered KILL reading for P1 is not applied.**
  - Reason: the supervised positive control (reservoir_readout) was also at chance, so the experiment had no sensitivity to learning.
  - An exploratory diagnostic was added afterwards: `scripts/diag_cue_information.py`.
  - The decision is ITERATE on the experimental design. See `docs/EXPERIMENT_001_RESULTS.md`.
