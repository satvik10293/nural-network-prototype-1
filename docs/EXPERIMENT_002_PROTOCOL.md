# Experiment 002: Learning-assay validation (pre-registered protocol)

**Status:** frozen before any test-seed run. It is committed together with the code that implements it, `neurogenesis/exp002.py`. Results are reported in `docs/EXPERIMENT_002_RESULTS.md`. Any change made after the freeze goes in a Deviations section of that file; this file is not edited.

## Question
Does the **unchanged** 20-neuron network of Experiment 001B carry enough Task-A cue information in its decision window to support an independent trained linear readout?

- If yes: 001B's chance-level result does not, by itself, show that the learning rules failed.
- If no: the assay cannot test learning, and the cause must be found (information absent, or present but inaccessible).

## Fixed: what this experiment does not change
- The architecture, the neuron equations (v0.4-proposed), the plasticity equations, and all 001B code, results and criteria.
- Networks are built exactly as in 001B: `Network(network_config(memory), rng_for(seed, 0))`.
- Networks are only run forward. A hash of the weights and inhibitory projections is checked before and after every job.

## Task, decision window and features
- **Task A of 001B:** context 0, mapping identity, 4 cues, delays {2, 3, 4, 5, 6}. The trial sequence and reset are identical to `Learner.trial`.
- **Decision window:** the 3 go steps. This is the window 001B used for its argmax output.
- **Feature sets** (each is the mean over the decision window):

| Name | Content | Role |
|---|---|---|
| `all20` | rates of all 20 neurons | **primary** |
| `exc12` | 12 E rates | the 001B reservoir_readout features |
| `out4` | 4 output rates | secondary |
| `input_window` | 6 external input channels during the decision window | control D: input-only classifier |
| `input_cue` | external input during the cue steps | pipeline reference; not a network test |

## Network configurations
- **dual** (β_f = β_s = 0.8): the network used by 001B's failed positive control. **Primary.**
- **none** (β = 0): the A_fixed network. Secondary.

## Seeds
- **Original:** 1–20, the 001B test seeds.
- **Fresh:** 201–220, never run before this experiment.
  - Reason: the exploratory 001B diagnostic already examined seeds 1–10 under the deterministic regime. That diagnostic gave a nearest-centroid accuracy of 1.00 for dual and 0.87 for none. The gate is therefore also required on unseen networks.
- **Dev (pilot only):** 101–103.

## Data regimes and splits (no example is shared across splits)
Readouts are trained **per network seed**. The network seed is the unit of replication, and nothing is pooled across seeds during training.

**Regime D: deterministic, σ = 0 (the conditions under which 001B measured accuracy). PRIMARY.**
- Each network has exactly 20 distinct trials (4 cues × 5 delays).
- Held-out-delay folds:

| Fold | Test delay | Validation delay | Train delays |
|---|---|---|---|
| 0 | 2 | 3 | 4, 5, 6 |
| 1 | 3 | 4 | 2, 5, 6 |
| 2 | 4 | 5 | 2, 3, 6 |
| 3 | 5 | 6 | 2, 3, 4 |
| 4 | 6 | 2 | 3, 4, 5 |

- Per fold: 12 train, 4 validation, 4 test. Every trial is tested exactly once, by a model that never saw its delay.
- This measures generalisation to held-out sequences: both interpolation (delays 3–5) and extrapolation (delays 2 and 6).

**Regime N: noisy, σ ∈ {0.1, 0.3} (the noise used during 001B training; 0.1 was selected for all tuned arms). DESCRIPTIVE.**
- Per seed and σ: 1000 train, 250 validation and 250 test trials, with cue and delay drawn i.i.d.
- Trial specifications use stream `rng_for(seed, 300, split, σ·1000)`.
- Noise uses stream `rng_for(seed, 301, split, σ·1000, i)`. These streams are disjoint from 001B's streams (0–4, 50).

## Readout
- **Model:** multinomial logistic regression (NumPy, damped Newton). Features are standardised with **training-split statistics only**.
- **Loss:** mean cross-entropy + λ/2‖W‖², with the bias unpenalised.
- **λ grid:** {1e-4, 1e-3, 1e-2, 1e-1, 1, 10}.
- **λ selection:** on the validation split only. Highest accuracy wins; ties go to the lowest cross-entropy, then to the larger λ.
- The model is fitted on the training split only. The test split is scored once, after selection.

## Controls (Test 3)

| Control | Definition |
|---|---|
| A. Original neural output | argmax of output-neuron go-window rates on the same test trials (001B's response rule) |
| B. Independent trained readout | `all20`; also reported on `exc12` and `out4` |
| C. Table-bandit | rerun from the 001B code (Test 1); must reproduce 1.000 |
| D. Input-only classifier | `input_window`; expected ≈ chance, because no cue is present in the decision window. `input_cue` is reported as a pipeline reference (expected 1.0). |
| E. Shuffled labels | training and validation labels permuted (5 permutations per fold in D, 2 per σ in N); test labels true |

## Test 1: reproduction
- Rerun all 9 groups (with the 001B tuned η and σ) and both baselines, on seeds 1–20 with the full phase schedule.
- **PASS** requires every summary record to be identical to `results/exp001b/runs.json`.

## Test 4: information analysis (per seed, then averaged)
Measured on the decision-window `all20` rates:
- Signal magnitude: mean |r − r_rest| and L2 norm.
- Between-class separation: mean distance of the cue centroids from the grand centroid.
- Within-class spread: mean distance to the class centroid.
- Their ratio, and per-neuron Fisher ratios.
- Output-neuron mean rate, the cue-dependent range of output rates, the argmax margin, and the number of distinct choices.
- Pooled confusion matrices and per-class accuracy for A and B.
- Accuracy by held-out delay.
- The same measures on the noisy test splits.

## Leakage checks (all must pass; any failure means "leakage detected")
- **L1:** the test delay is never among the training or validation delays (Regime D).
- **L2:** no test feature row is identical to any training or validation row (Regime D).
- **L3:** the same as L2 for Regime N.
- **L4:** temporal independence. Recomputing test trials in reversed order (with the same per-trial noise streams) gives bit-identical features, so no state carries over between trials.
- **L5:** the RNG streams are disjoint from 001B's.
- **L6:** network weights are unchanged by the experiment.
- **L7:** the fresh seeds are disjoint from every seed used before.

## Pass criteria (gated)
- **G1:** Test 1 reproduces 001B exactly (every summary record identical).
- **G2:** readout B (`all20`, dual, Regime D, pooled held-out accuracy) is **≥ 0.90** on seeds 1–20 **and** on seeds 201–220.
- **G3:** shuffled-label control E (same setting) has pooled accuracy in **[0.15, 0.35]** on both seed sets.
- **G4:** table-bandit acc_A_after_A = 1.000 on all 20 seeds.
- **G5:** no leakage detected.

## Decision rules
- **PASS:** G1–G5 all hold. Document the assay validation and draft a *separate* pre-registered Experiment 003. Do not claim that NEUROGENESIS learns.
- **ITERATE:** G2 or G3 fails. Investigate input encoding, timing, output activity and task design; decide whether the information is absent or inaccessible. Do not change the learning rule or the network size.
- **FAIL:** G1 fails (001B is not reproducible) or G5 fails (leakage). The assay itself is untrustworthy.

The `none` configuration and Regime N have no gating weight. Their pre-registered interpretation:
- **Regime N.** Readout accuracy at σ = 0.1 is the information available to a learner trained under 001B's training noise. If it is < 0.90 while Regime D passes, the cue information is present but **not robust to the training noise**. Experiment 003 must then treat signal-to-noise as the first-order problem.

## Pilot (development seeds 101–103 only; run before this freeze to check the pipeline)
The pipeline ran in 7.7 s. All leakage checks passed.

| Configuration | Regime | Readout `all20` | Network output | Shuffled | Input-only | `input_cue` |
|---|---|---|---|---|---|---|
| dual | D | 1.00 | 0.25 | 0.25 | 0.25 | 1.00 |
| dual | N, σ = 0.1 | 0.27 | — | — | — | — |
| dual | N, σ = 0.3 | 0.28 | — | — | — | — |
| none | D | 1.00 | — | — | — | — |
| none | N, σ = 0.1 | 0.27 | — | — | — | — |

- The design, thresholds and analysis were not changed after the pilot.
- One test in `tests/test_exp002.py` was corrected before the pilot: its synthetic data had a Bayes ceiling of about 0.95, below its own 0.95 threshold. The separation was raised from 3σ to 5σ; the classifier code was unchanged.

## Budget
- Under 30 CPU-minutes.
- Outputs go to `results/experiment_002/`: summary, raw per-seed predictions, deterministic features, the reproduction record, plots and the manifest.
