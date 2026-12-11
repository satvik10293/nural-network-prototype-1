# Experiment 003: Controlled network scaling (protocol)

**Status:** frozen before any confirmatory-seed run. It is committed with `neurogenesis/exp003_scaling.py` and the development-stage results. Results go in `docs/EXPERIMENT_003_SCALING_RESULTS.md`. Any later change is recorded there as a deviation; this file is not edited.

**Relation to earlier documents:**
- `docs/EXPERIMENT_003_PROTOCOL_DRAFT.md`, the signal-to-noise and P1–P5 draft written after Experiment 002, is **not** this experiment. It stays an unrun draft, renamed in meaning to a "candidate later experiment".
- The researcher redirected "Experiment 003" to scaling.
- Experiments 001 and 002 code, results and protocols are unchanged.

## Research question
Does network scale give measurable computational advantages in:
- cue representation;
- robustness to noise;
- decision accuracy;
- learning (only if the assay gate passes);

at an acceptable computational cost?

**Not assumed:** that larger networks perform better.

## Hypotheses and falsification
- **H1 (noise averaging).** Noise is independent per neuron while the cue signal is shared. A linear readout over more neurons should therefore be more robust to the 001B training noise (σ = 0.1).
- **Falsified if:** no larger size improves held-out noisy readout accuracy by ≥ 5 percentage points over the 20-neuron control. The test is Holm-corrected across the three larger sizes.
- **H2 (matched features).** Any gain comes from better per-neuron representation, not just more readout features. It is tested with a fixed random 20-neuron subset of each network.

## Configurations

| Size | E | I | O | Fan-in (density policy) | Synapses per branch, density / fan-in policy |
|---|---|---|---|---|---|
| 20 (control) | 12 | 4 | 4 | 8 | 4 / 4 |
| 36 | 24 | 8 | 4 | 14 | 7 / 4 |
| 68 | 48 | 16 | 4 | 24 | 12 / 4 |
| 132 | 96 | 32 | 4 | 46 | 23 / 4 |

**Connectivity policy:**
- **Primary: constant connection density.**
  - Fan-in = 2 · round((8/18) · (6 + n_E) / 2).
  - Achieved density is 0.45–0.48 (measured from the networks built).
- **Secondary: constant fan-in of 8.** This is the exact original neuron; density falls to 0.08 at 132 neurons.
- Both policies are reported. The primary policy decides; the secondary separates neuron count from fan-in.

**Identical across sizes:**
- neuron equations (v0.4-proposed);
- the `Network` class, unmodified;
- 2 branches;
- w ~ U(−1, 1), w_max 2;
- inhibitory projection probability 0.5 with row-normalisation;
- burn-in 150 steps;
- input encoding (6 channels);
- tasks, noise distribution N(0, σ) per neuron per step, the decision window, and the readout procedure;
- seed method `rng_for(seed, 0)`.

**Unavoidable scaling differences (documented, not corrected):**
1. Under the density policy, N_b grows from 4 to 23. The 1/√N_b factor keeps the variance of the dendritic drive unchanged for zero-mean weights, but the per-branch sum averages over more inputs.
2. The number of neurons receiving each cue channel grows with size under the density policy (about 9 → 59) but stays about 9–10 under the fan-in policy.
3. Each neuron averages over more inhibitory inputs (in-degree about 2 → 16), so u_I fluctuates less.
4. A readout over N neurons has N + 1 parameters per class while the number of training trials is fixed. The 20-neuron subset control addresses this.

**Memory:**
- Tests B and C use the dual configuration (β_f = β_s = 0.8), the Experiment 002 primary.
- Test A uses both dual and none.

## Seeds
- **Development:** 101–105. Already run; results below.
- **Confirmatory:** 401–420, never used before, all sizes and policies.
- **S0 identity check:** seeds 1–20.
- Network seeds are independent across sizes, so comparisons between sizes are **unpaired**.

## S0: the control is the original network
For seeds 1–20, the 20-neuron networks under both policies must be bit-identical to `Network(network_config("dual"), rng_for(s, 0))`: sources, weights, inhibitory projections and rest state. The check is also a unit test.

## Test A: Stability (each size × policy × {dual, none} × seed)

| Check | Procedure | Pass condition |
|---|---|---|
| S1 zero input | 1000 steps | settles to a fixed point (last-step change < 1e-9) and stays within 1e-3 of the burn-in rest |
| S2 constant input | cue 0 + go, 500 steps | converges (last-step change < 1e-6) |
| S3 repeated pulses | 10 × (2 on, 20 off) | finite, bounded |
| S4 removal and recovery | 200 random-input steps, then 800 silent | all neurons back within 0.01 of rest in < 800 steps |
| S5 inhibitory response | random input, inhibition on vs silenced | mean rate is lower with inhibition on |
| S6 extreme valid parameters | 8 configurations on the first 3 seeds of each stage: T ∈ {0.1, 0.25, 0.5}, β_f + β_s up to 0.99·4T, g_I ∈ {0, 1, 4}, τ_s ∈ {24, 200}, σ = 0.6, random input, 500 steps | finite, all states in [0, 1] |
| S7 long run | 20,000 steps, random input, σ = 0.3 | finite, bounded |
| S8 bounds | all runs | states in [0, 1] |

**Measured:** rate distribution (mean, SD, 1/50/99th percentiles, fraction > 0.99, fraction < 0.01, histogram), the SD of population activity, recovery time, steps per second, worker peak RSS, synapse count, fan-in, density, inhibitory in-degree, and the number of neurons receiving each cue.

## Test B: Information (Experiment 002 procedure)
**Data:**
- **Deterministic:** held-out-delay folds. Test delay d; validation delay next(d); train the other 3.
- **Noisy (σ = 0.1 and 0.3):** 1000 train, 250 validation and 250 test trials, with independent noise streams.

**Readout:** the same as Experiment 002.
- Multinomial logistic regression, standardised with training statistics only.
- λ ∈ {1e-4 … 10}, selected on validation only.
- Trained per seed; nothing is pooled across seeds.
- The optimiser assembles the identical Hessian blockwise for speed. A unit test confirms the solutions match Experiment 002's to 1e-6.

**Feature sets:**
- `all` (primary)
- `exc`
- `out4`
- `sub20`: a fixed random 20-neuron subset, `rng_for(seed, 503)`
- `input_window`: control

**Shuffled-label control:** 5 permutations per fold in the deterministic regime, 2 per σ in the noisy regime.

**Measures:**
- between-cue separation, within-cue spread, and their ratio;
- per-neuron Fisher ratios (median, max);
- signal magnitude;
- SNR = deterministic between-cue separation / noisy within-cue spread, at σ = 0.1 and 0.3.

**Leakage checks:**
- held-out delay disjoint from training and validation;
- no duplicate rows between test and training/validation;
- reversed-order recomputation is identical;
- network hash unchanged;
- RNG streams (500–504) disjoint from 001 and 002;
- confirmatory seeds unused before.

## Test C: Decision mechanisms (same test trials)
- **A. Original output argmax** of output-neuron go-window rates. This is the primary historical comparison.
- **B. Change-from-rest:** argmax(go-window mean output rate − the network's resting output rate). A separate condition, not a replacement for A.
- **C. Trained linear readout:** from Test B.

Untrained networks have no reason to map cue *c* to output *c*, so A and B are expected at chance. Also reported, descriptively:
- the number of distinct choices;
- the "mapped" accuracy: the best output-to-cue relabelling fitted on training (and validation) trials, scored on test trials. It is an upper bound on what relabelling alone could give.

## Test D: Learning (conditional)
- **Gate:** noisy readout (`all`, σ = 0.1, dual, density policy) ≥ 0.90 on the development seeds for a size. The confirmatory seeds must then also pass before learning results are interpreted.
- **If the gate passes:** a separate frozen addendum will run the 001B groups on that size with dev-only tuning, compared against the 20-neuron 001B baseline. The global reward broadcast in the three-factor arms will be named as such.
- **Development outcome (below): the gate failed at every size. Test D is therefore not run in this experiment.** This is decided now, before any confirmatory data.

## Statistics (confirmatory seeds 401–420)
- Each larger size is compared with the 20-neuron control, under the density policy.
- **Method:** unpaired bootstrap of the difference in means (10,000 resamples). Holm step-down across the 3 sizes, with CI level 1 − 0.05/(m − i). Cohen's d is reported.
- **A contrast passes** when Holm rejects (CI > 0) **and** the difference is ≥ 5 pp.

| Contrast | Metric | Role |
|---|---|---|
| M1 matched representation | `sub20` accuracy at σ = 0.1 | decision-bearing |
| M2 noise robustness | `all` accuracy at σ = 0.1 | decision-bearing |
| M3 decision | deterministic accuracy of A (raw) or B (change-from-rest) | descriptive only, since untrained mappings are arbitrary |
| M2-fanin | as M2, under the fan-in policy | descriptive |

All metrics are reported per seed and as means with 95% CIs.

## Decision rules (pre-registered)
- **ITERATE:**
  - a larger size passes the gate on both development and confirmatory seeds (then Test D is needed before BUILD LARGER); **or**
  - M1 or M2 passes for some size: scale measurably improves noisy representation, but not to the gate.
- **REJECT SCALING:** no M1 or M2 gain, **and** (some larger size is significantly worse on M2, i.e. Holm CI upper bound < 0, **or** some larger size fails Test A).
- **KEEP 20:** no M1 or M2 gain, and no significant harm. The extra computation buys nothing.
- **BUILD LARGER:** not reachable in this experiment, because it requires Test D.

**Cost.** Report wall time, CPU time, peak RSS, synapses and steps per second.
- **Budget:** 2 CPU-hours for the confirmatory run.
- If the run exceeds the budget, report it. Do not reduce seeds silently.

## Development results (seeds 101–105; exploratory; used to fix S1 and the Test D outcome; source was uncommitted at the time)
- **Test A:** all sizes, both policies and both memory settings pass S1–S8. Steps per second: 24.7k (20 neurons) → 15.7k (132, density policy).
- **Noisy readout `all`, σ = 0.1** (gate 0.90):

| Size | Density policy | Fan-in policy |
|---|---|---|
| 20 | 0.301 | 0.301 |
| 36 | 0.271 | 0.261 |
| 68 | 0.281 | 0.254 |
| 132 | 0.250 | 0.249 |

- **Deterministic readout:** 1.00 at every size.
- **Original output argmax:** 0.25 at every size, with a single distinct choice.

**S1 criterion change (made before freezing, on development seed 101):**
- The draft criterion was "drift < 1e-6". It failed at **20 neurons as well**, because the 150-step burn-in leaves a 1.5e-5 residual from the slow trace before the network settles on a fixed point.
- 001's network-dynamics run had already recorded this residual (`rest_shift_vs_burn_in` 1.48e-5).
- The criterion was redefined as above. This is not instability.

The decision logic was also revised before freezing: M3 was made descriptive, and the REJECT SCALING versus KEEP 20 split was added. No confirmatory data existed at that point.

## Reproduction
```bash
python -m pytest
```
```bash
python -m neurogenesis.exp003_scaling --stage dev
```
```bash
python -m neurogenesis.exp003_scaling --stage confirm
```
Run with `OPENBLAS_NUM_THREADS=1`, on 4 worker processes. The confirm stage reads `results/experiment_003/dev_summary.json` for the Test D gate.
