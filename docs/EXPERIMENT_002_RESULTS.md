# Experiment 002: Results (learning-assay validation)

- **Protocol:** `docs/EXPERIMENT_002_PROTOCOL.md`, frozen and pushed at commit a0805c5 before any test-seed run.
- **Code commit:** a0805c5, `source_dirty: false`.
- **Runtime:** 197 s wall time on 4 workers (12.8 CPU-minutes); peak memory 98 MB in the main process.
- **Raw data:** `results/experiment_002/`.
  - `summary.json`
  - `raw_per_seed.json` (every prediction, plus the deterministic features)
  - `test1_reproduction.json`
  - `pilot_dev_seeds.json`
  - `manifest.json`
  - 5 PNG plots
- **Labels used below:** FACT = measured. INTERPRETATION = my reading of the facts.

## Decision: PASS
All pre-registered gates held. The assay is valid **under the conditions 001B used to measure accuracy**, which were noise-free. The noisy-regime results below limit what that means.

| Gate | Result |
|---|---|
| G1 reproduction | 220 of 220 001B run summaries identical |
| G2 readout ≥ 0.90, seeds 1–20 | 1.000 |
| G2 readout ≥ 0.90, fresh seeds 201–220 | 1.000 |
| G3 shuffled labels in [0.15, 0.35] | 0.237 (seeds 1–20) / 0.245 (fresh) |
| G4 table bandit = 1.000 | 1.000 on 20/20 seeds |
| G5 leakage checks L1–L7 | all passed; no leakage detected |

## Test 1: Reproduction of 001B (FACT)
- All 9 groups and both baselines were rerun on seeds 1–20 with the full schedule. All 220 summary records are bit-identical to `results/exp001b/runs.json`.
- Task-A accuracy after phase A reproduced exactly:
  - A_fixed 0.2475
  - C_three_factor 0.25
  - D_dual_memory 0.245
  - table_bandit 1.0
  - reservoir_readout 0.25

## Tests 2 and 3: Readout and controls
The table shows pooled accuracy on held-out delays in the deterministic regime (σ = 0, as in 001B evaluation). Each cell covers 400 test trials.

| Control | dual, seeds 1–20 | dual, fresh | none, seeds 1–20 | none, fresh |
|---|---|---|---|---|
| A. Original network output (argmax) | 0.243 | 0.250 | 0.248 | 0.250 |
| **B. Trained readout, all 20 rates** | **1.000** | **1.000** | 0.988 | 0.983 |
| B′. Readout, 12 E rates (the 001B reservoir's features) | 1.000 | 1.000 | 0.993 | 0.983 |
| B″. Readout, 4 output rates only | 0.995 | 0.998 | 0.975 | 0.943 |
| C. Table bandit (rerun) | 1.000 | — | — | — |
| D. Input-only (decision-window input) | 0.250 | 0.250 | 0.250 | 0.250 |
| D′. Input at cue time (pipeline reference) | 1.000 | 1.000 | 1.000 | 1.000 |
| E. Shuffled labels | 0.237 | 0.245 | 0.236 | 0.236 |

Further facts for the dual configuration:
- **Per seed:** the readout scores 1.00 on every one of the 40 seeds.
- **Per class:** readout B scores 1.00 on every class. The network output's per-class accuracy is 0.17 / 0.40 / 0.15 / 0.25 on seeds 1–20.
- **Network-output confusion matrix (seeds 1–20):** every row is the same distribution, [20, 40, 15, 25], within ±3. **The network's own output ignores the cue.** It gives the same answer for every cue on 19 of 20 seeds, and on 20 of 20 fresh seeds.
- **Readout B confusion matrix:** diagonal, 100 per class.
- **Generalisation to held-out delays:** accuracy is 1.00 for every held-out delay, both interpolated (3–5) and extrapolated (2, 6). For the none configuration, the lowest is 0.9625, at delay 2.
- **Selected λ:** always 1e-4, the smallest value in the grid (100 of 100 folds for dual). Validation could not tell the λ values apart, and the tie-break chose the lowest cross-entropy.

## Test 4: Information analysis (dual, seeds 1–20, mean per seed)

| Quantity | Deterministic (σ = 0) | σ = 0.1 (001B training noise) | σ = 0.3 |
|---|---|---|---|
| Resting mean rate | 0.082 | 0.082 | 0.082 |
| Signal \|r − r_rest\| (mean per neuron) | 0.0088 | 0.0129 | 0.0272 |
| Between-cue separation (L2) | 0.0018 | 0.0049* | 0.0154* |
| Within-cue spread (L2) | 0.00046 (delay only) | 0.040 | 0.136 |
| Between / within | 4.0 | 0.12 | 0.11 |
| Median per-neuron Fisher ratio | 10.8 | 0.012 | 0.010 |
| Output: cue-dependent range of output rates | 0.0014 | 0.0043 | 0.011 |
| Output: mean argmax margin | 0.012 | 0.013 | 0.030 |
| **Readout B accuracy (held out)** | **1.000** | **0.281** | **0.255** |
| Network output accuracy | 0.243 | 0.255 | 0.250 |
| Shuffled control | 0.237 | 0.251 | 0.246 |

\* Under noise, the between-cue figure is inflated by noise in the class centroids; it is not cue signal.

Readout B accuracy on held-out trials under noise, by seed set and configuration:

| Configuration and seeds | σ = 0.1 | σ = 0.3 |
|---|---|---|
| dual, seeds 1–20 | 0.281 | 0.255 |
| dual, fresh | 0.287 | 0.255 |
| none, seeds 1–20 | 0.255 | 0.253 |
| none, fresh | 0.271 | 0.249 |

Chance is 0.25. With 5,000 test trials, dual at σ = 0.1 is about 5 standard errors above chance: real, but useless for the task.

### Is the information absent, or inaccessible?

1. **FACT: cue information is present in the decision window, and it generalises.**
   - It is linearly decodable at 100% on held-out delays, including extrapolation, on 40 independent networks.
   - It is absent from the decision-window input (0.25), so the network's internal dynamics carry it across the delay.
   - Dual memory roughly doubles the between-cue separation compared with no memory: 0.0018 vs 0.0009.
2. **FACT: it is inaccessible to the network's own output.**
   - The cue-dependent part of the output rates (about 0.0014) is roughly 10× smaller than the fixed differences between output neurons (argmax margin about 0.012).
   - So the argmax is fixed by those offsets, and the same output neuron wins for every cue.
   - This is why 001B scored 0.25. It also explains why 001B's reservoir readout failed: its unscaled raw rates sit on a 0.08 offset with cue differences of about 1e-3, and it used a fixed learning rate. This experiment's readout standardises the features first.
3. **FACT: the information does not survive the noise the learners trained with.**
   - At σ = 0.1, noise-driven within-cue spread is about 20× the deterministic cue separation.
   - Readout accuracy falls to 0.28, and to 0.255 at σ = 0.3.
   - In 001B, every tuned three-factor arm learned at σ = 0.1 (the lowest value in the grid).
4. **INTERPRETATION: 001B tested two things at once, and both were broken.**
   - **Evaluation:** a noise-free argmax over output neurons whose fixed offsets swamp a 1e-3 signal.
   - **Learning:** a reward signal computed from choices made in a regime where the cue is roughly 0.1× the noise in the network's own activity. Even a perfect supervised linear readout, given 1,000 labelled noisy trials, gets 0.28.
   - So chance-level learning in 001B is **expected from the signal-to-noise ratio alone**. It is not evidence for or against the learning rule.

## Deviations
None from the frozen protocol. Points to record:
- **λ at the grid boundary.** The selected λ is always 1e-4. A smaller λ could not raise accuracy, which is already 1.000, so this does not affect any gate.
- **Size of `raw_per_seed.json`.** At 8.6 MB it is committed so that every prediction can be audited. The noisy feature matrices are not saved; they can be regenerated exactly from the seeds and stream IDs.
- **Previous look at seeds 1–10.** The exploratory 001B diagnostic had examined seeds 1–10. The fresh seeds 201–220 give the same result: 1.000 for dual.

## What this does and does not show
- **It shows:** the 001B assay *can* detect cue information with a correctly scaled trained readout, under noise-free evaluation. The 001B reproduction is exact. The table-bandit control behaves as expected. There is no leakage.
- **It does not show:** that NEUROGENESIS learns, or that any of its learning mechanisms work. P1–P5 remain untested in any meaningful sense.
- **New finding for Experiment 003:** the binding constraint is signal-to-noise, not just signal scale.
  - The cue signal is about 1e-3 against about 0.04 of training-noise spread at σ = 0.1.
  - Any scaling change must make the assay readout pass **at the training noise level**, not only at σ = 0.

The next step is drafted in `docs/EXPERIMENT_003_PROTOCOL_DRAFT.md`. It is not frozen and not run.
