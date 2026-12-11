# Experiment 003: Controlled network scaling (results)

- **Protocol:** `docs/EXPERIMENT_003_SCALING_PROTOCOL.md`, frozen at commit 40a36c6 before any confirmatory run.
- **Confirmatory run:** seeds 401–420, source commit 40a36c6, `source_dirty: false`.
- **Raw data:** `results/experiment_003/`.
  - `confirm_summary.json`: summary, contrasts and decision.
  - `confirm_per_seed.json` / `.csv`: per-seed metrics.
  - `confirm_info_raw.json` and `confirm_stability_raw.json`: every prediction and stability record.
  - The `dev_*` files: the development stage.
  - `*_manifest.json`.
  - 3 plots: `accuracy_vs_size.png`, `information_vs_size.png`, `cost_vs_size.png`.
- **Labels used below:** FACT = measured. INTERPRETATION = my reading of the facts.

## Decision (pre-registered rule): REJECT SCALING
- No larger size improved noise robustness (M2) or matched-feature representation (M1).
- No size reached the assay gate, so learning (Test D) was not run.
- The 68-neuron network was significantly worse than the 20-neuron control on M2.
- The size of the effect matters for interpreting this decision:
  - **The harm is small.** It is 2.5 pp (0.289 → 0.264), with both values near chance (0.25).
  - **The REJECT SCALING versus KEEP 20 distinction rests on that small effect.** Either outcome gives the same practical conclusion: **do not build larger at this stage.**

## S0: Control identity (FACT)
For seeds 1–20, the 20-neuron configuration under both policies is bit-identical to the 001B/002 network: sources, weights, inhibitory projections and rest state (20/20).

## Per-size results (confirmatory seeds 401–420, density policy = primary; mean [95% bootstrap CI])

| Size | Stability (S1–S8) | Readout, noise-free (held-out delay) | Readout, σ = 0.1 | Readout, σ = 0.3 | A. Output argmax (noise-free) | B. Change-from-rest (noise-free) | Learning | Steps/s (1 core) | Worker RSS | Synapses |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 (control) | PASS (40/40 runs) | 1.000 | 0.289 [0.276, 0.301] | 0.258 | 0.250 | 0.267 [0.23, 0.32] | not tested (gate failed) | 25,167 | 43 MB | 160 |
| 36 | PASS | 1.000 | 0.273 [0.260, 0.285] | 0.253 | 0.250 | 0.263 | not tested | 24,393 | 48 MB | 504 |
| 68 | PASS | 1.000 | 0.264 [0.248, 0.277] | 0.250 | 0.250 | 0.250 | not tested | 21,340 | 58 MB | 1,632 |
| 132 | PASS | 1.000 | 0.269 [0.255, 0.283] | 0.253 | 0.263 | 0.242 | not tested | 15,818 | 78 MB | 6,072 |

**Fan-in policy (secondary):**

| Size | Readout, σ = 0.1 | Change-from-rest | Synapses | Steps/s |
|---|---|---|---|---|
| 20 | 0.289 | — | 160 | — |
| 36 | 0.276 | — | 288 | — |
| 68 | 0.269 | — | 544 | — |
| 132 | 0.265 | 0.28 | 1,056 | 18,515 |

**Controls, at every size and under both policies:**
- Input-only classifier: 0.250.
- Shuffled labels: 0.26–0.27 noise-free and 0.25–0.26 at σ = 0.1.

## Pre-registered contrasts (larger size − 20; unpaired bootstrap; Holm; pass needs CI > 0 and a gain ≥ 5 pp)

| Contrast | 36 | 68 | 132 |
|---|---|---|---|
| M2 noise robustness (`all`, σ = 0.1) | −1.6 pp [−3.7, +0.6], d = −0.53 | **−2.5 pp [−4.4, −0.6]**, d = −0.78 | −2.0 pp [−4.1, +0.2], d = −0.64 |
| M1 matched 20-neuron subset (σ = 0.1) | −1.5 pp [−3.4, +0.4] | **−3.0 pp [−5.2, −0.7]** | **−3.0 pp [−5.0, −1.1]** |
| M3 output argmax, noise-free (descriptive) | 0.0 | 0.0 | +1.25 pp [0, +5] |
| M3 change-from-rest, noise-free (descriptive) | −0.5 pp | −1.75 pp | −2.5 pp |
| M2 under the fan-in policy (descriptive) | −1.2 pp | −1.9 pp | **−2.3 pp [−4.2, −0.5]** |

- None of the contrasts passes.
- Sensitivity check, not pre-registered: with a stricter two-sided Bonferroni 98.3% CI, M2 at 68 is still < 0 ([−4.9, −0.2] pp). So are M1 at 68 and 132.

## Test A: Stability (FACT)
All 320 confirmatory stability runs pass S1–S8: 4 sizes × 2 policies × 2 memory settings × 20 seeds, plus the 8 extreme-parameter configurations on 3 seeds.

**Long run (20,000 steps, σ = 0.3):**
- mean rate 0.096–0.100;
- fraction of samples with rate > 0.99: 0;
- fraction with rate < 0.01: 0.02–0.07%.

**Recovery after input removal:** median 0 steps; maximum 24 (20 neurons), 11, 11 and 7 steps (132, density policy).

**Other measurements:**
- Zero-input residual relative to burn-in: about 1.7e-5 at every size, settling to a fixed point. This is the known residual of the 150-step burn-in.
- The inhibitory population reduces mean rate by 0.016–0.018 at every size.

**Connectivity (density policy):**

| Size | Fan-in | Density | Inhibitory in-degree | Neurons receiving each cue |
|---|---|---|---|---|
| 20 | 8 | 0.46 | 1.9 | 9 |
| 36 | 14 | 0.48 | 3.8 | 17 |
| 68 | 24 | 0.45 | 7.9 | 30 |
| 132 | 46 | 0.45 | 15.8 | 60 |

Under the fan-in policy, density falls from 0.46 to 0.08 and only about 10 neurons receive each cue at every size.

## Test B: Information (density policy; FACT)

| Size | Cue separation (noise-free) | Within-cue spread (noise-free) | Between/within ratio | Median per-neuron Fisher (noise-free) | Mean cue signal per neuron | Noise spread, σ = 0.1 | SNR, σ = 0.1 | Median Fisher, σ = 0.1 |
|---|---|---|---|---|---|---|---|---|
| 20 | 0.00175 | 0.00043 | 4.2 | 11.8 | 0.0090 | 0.042 | 0.042 | 0.011 |
| 36 | 0.00170 | 0.00039 | 4.4 | 13.6 | 0.0076 | 0.055 | 0.031 | 0.011 |
| 68 | 0.00155 | 0.00032 | 4.8 | 15.5 | 0.0051 | 0.075 | 0.021 | 0.0096 |
| 132 | 0.00159 | 0.00031 | 5.2 | 18.5 | 0.0038 | 0.104 | 0.015 | 0.0099 |

What the table shows:
- **INTERPRETATION: larger networks represent the cue slightly *more cleanly* without noise.** The between/within ratio rises from 4.2 to 5.2, and the median Fisher ratio from 11.8 to 18.5. But accuracy is already at the ceiling (1.000), so this gives no measurable advantage.
- **The total cue separation does not grow with size** (about 0.0016–0.0018). Under the density policy, each extra neuron *dilutes* the per-neuron cue signal (0.0090 → 0.0038).
  - INTERPRETATION: with N_b growing 4 → 23, each cue synapse's contribution is scaled by 1/√N_b and shares the branch with more inputs.
  - Under the fan-in policy, the extra neurons do not receive the cue at all (about 10 receivers at every size).
- **Noise spread grows as about √N** while the cue separation stays flat, so the SNR at σ = 0.1 *falls* (0.042 → 0.015). The per-neuron noisy Fisher ratio does not improve (0.011 → 0.0099).
- **H1 (noise averaging) is falsified for this model.** Averaging needs signal that is redundant across neurons. Here, adding neurons adds independent noise but no new cue signal.
  - A readout with N + 1 parameters per class, trained on a fixed 1,000 trials, also loses a little accuracy as N grows. The matched 20-neuron subset does no better, so this is not the whole explanation.

## Test C: Decision mechanisms (FACT)
- **A. Original output argmax:** still chance at every size, typically one fixed choice for all cues (mean distinct choices 1.0–1.1).
- **B. Change-from-rest:** produces slightly more cue-dependent choices (1.1–1.95 distinct), but its accuracy does not differ from chance (0.24–0.28).
  - Its descriptive "mapped" accuracy, relabelled on training delays, reaches 0.39–0.43 under the fan-in policy at 68–132 neurons. That only shows that some output neurons respond differently to some cues.
- **C. Trained linear readout:** 1.000 noise-free, near chance under training noise.
- **INTERPRETATION:** untrained networks of any size cannot map cue *c* to output *c*. Change-from-rest removes the fixed output offsets, but no learning has occurred to make the mapping correct.

## Test D: Learning
**Not run**, as pre-registered before the confirmatory data. The noisy-readout gate (≥ 0.90 at σ = 0.1) failed at every size:
- development seeds: best 0.301;
- confirmatory seeds: best 0.289, at 20 neurons.

No learning comparison was made, so no global reward broadcast was used in this experiment.

## Resources (confirmatory stage)

| Measure | Value |
|---|---|
| Wall time | 871 s |
| CPU time (workers) | 3,456 s = 0.96 CPU-hours (budget 2 CPU-hours) |
| Peak RSS | 107 MB main process; 78 MB largest worker |
| Per-seed info-job CPU | 2.2 s (20) → 3.8 → 11 → 60 s (132) |

- Most of the per-seed CPU time is the 132-feature readout fits, not the network.
- The simulation itself slows only from 25.2k to 15.8k steps/s (1.6×) for 38× more synapses.
- Development stage (seeds 101–105): 222 s wall time, 874 CPU-s.

## Failed runs
None. No crashes, non-finite values or timeouts.

## Deviations
1. **S1 criterion changed** on development seed 101, before the freeze. This is disclosed in the protocol.
2. **Decision logic revised** before the freeze: M3 made descriptive, and the REJECT/KEEP split added. This is disclosed in the protocol.
3. **Development stage run from uncommitted source.** It is exploratory and recorded as such in `dev_manifest.json`.
4. **Post-hoc Bonferroni sensitivity check** added in this document. It is not decision-bearing.
5. **Naming.** `docs/EXPERIMENT_003_PROTOCOL_DRAFT.md`, the signal-to-noise draft, remains a separate, unrun candidate experiment.

## What this shows and does not show
- **It shows:**
  - Scaling this model to 132 neurons, under either connectivity policy, keeps it stable and CPU-cheap.
  - It does **not** improve cue representation under training noise, noise robustness, or decision accuracy.
  - At 68–132 neurons, noisy decodability is slightly worse.
- **It does not show** anything about learning, which was not tested, or about scaling under a model where the cue signal is amplified rather than diluted.
- **INTERPRETATION: the binding constraint identified in Experiment 002 is unchanged.** The cue signal (about 1e-3 in rate) sits far below the training noise. Adding neurons with the same input encoding does not create more cue signal.
- **Next candidate step:** the unrun signal-to-noise draft (cue amplitude/duration, or lower exploration noise), tested at 20 neurons.
