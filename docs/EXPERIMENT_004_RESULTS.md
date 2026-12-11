# Experiment 004: Input encoding and signal-integrity audit (results)

- **Protocol:** `docs/EXPERIMENT_004_PROTOCOL.md`, frozen at commit ff015c9 before any confirmatory run.
- **Confirmatory run:** seeds 501–520, source ff015c9, `source_dirty: false`.
- **Runtime:** 347 s wall time on 4 workers; peak memory 103 MB in the main process.
- **Data:** `results/experiment_004/`.
  - `confirm_summary.json`: all statistics and the classification.
  - `confirm_raw.json`: per seed, condition, delay and step.
  - `dev_*`: the development stage.
  - Manifests.
  - `decoding_by_step.png` and `signal_decomposition.png`.
- **Labels used below:** FACT = measured or read from source. INTERPRETATION = my reading of the facts. All CIs are 95% bootstrap intervals over the 20 seeds.

## 1. Research question and hypothesis
**Question:** does the current input encoding produce distinguishable neural representations, and at which stage is cue information degraded or lost?

**H4** (pre-registered after the development pilot):
- The cue is encoded distinguishably, with end-of-cue decoding ≥ 0.90 at the training noise level σ = 0.1.
- Loss happens after cue offset.

**Result: H4 PASSED.** End-of-cue decoding is 0.989 [0.986, 0.992]. Go-window decoding is 0.266 [0.257, 0.275]. The pre-registered drop at cue offset (E4) is significant.

## 2. Files inspected (read in full; every claim below was checked against these files)
- **Model:** `neurogenesis/neuron.py`, `synapse.py`, `network.py`, `tasks.py`.
- **Noise and learning loop:** `neurogenesis/exp001b.py` (in particular `Learner.trial`), `baselines.py`.
- **Earlier experiments:** `exp002.py`, `exp003_scaling.py`, `experiment_runner.py`.
- **Documents:**
  - `docs/MATHEMATICAL_MODEL_v0.4.md`
  - `EXPERIMENT_001_REVISED.md` and `EXPERIMENT_001_RESULTS.md`
  - `EXPERIMENT_002_PROTOCOL.md` and `EXPERIMENT_002_RESULTS.md`
  - `EXPERIMENT_003_SCALING_PROTOCOL.md` and `EXPERIMENT_003_SCALING_RESULTS.md`
- **Configuration:** `requirements.txt`, `pytest.ini`.

## 3. The actual encoding mechanism (FACT, from source)

| # | Question | Answer | Source |
|---|---|---|---|
| 1 | Numerical representation | A 6-channel external vector. Channels 0–3 = cue, 4 = context, 5 = go. Cue *c* sets channel *c* = 1.0 for the first 2 steps (`CUE_STEPS`), otherwise 0. Context = 0 for Task A. Go = 1.0 on the last 3 steps. | `tasks.py:35–40` |
| 2 | Format | **One-hot**, amplitude 1, binary, 2 steps long. Not population coding, not learned. | same |
| 3 | Which neurons receive it | Each neuron draws 8 of its sources (2 branches × 4) without replacement from {6 external channels} ∪ {12 E neurons, excluding itself}. Whichever neurons drew channel *c* receive cue *c*. Measured: **8.66 [8.26, 9.05] neurons per cue** (minimum 4 in any seed; 0 seeds with a cue reaching ≤ 1 neuron), of which 5.2 E, 1.7 I and **1.8 output** neurons. | `network.py:51–56`, `synapse.py:36–47` |
| 4 | Input weights | w ~ U(−1, 1) per synapse, clipped to ±2. Measured cue-synapse weights: mean −0.005, mean \|w\| 0.515. | `synapse.py:46` |
| 5 | Fixed, random or learned | Random per seed, then **fixed** in this audit and in every non-learning arm. In the 001B learning arms *all* synapses, including input synapses, are plastic. | `exp001b.py`, `synapse.plasticity_step` |
| 6 | Entry into the dendrites | x[n,b,i] = source[source_index[n,b,i]]; H_{n,b} = (1/√N_b) Σ_i w x + c_b, with N_b = 4 and c_b = 0. So one cue synapse adds w/2 to its branch. | `neuron.dendrites` |
| 7 | Dendritic transform | D = tanh(H), then a convex soma sum Σ_b (1/B) D_b = the mean of the 2 branches. | `neuron.dendrites`, `integrate` |
| 8 | Somatic transform | U = D̄ + β_f M_f + β_s M_s − g_I I + b_s + ξ, and r = σ(U/T), with T = 0.5, β_f = β_s = 0.8 (dual), g_I = 1, b_s = −1.2586 (derived for rest 0.1). Measured rest rate 0.082 (range 0.067–0.098); gain r(1−r)/T = 0.151. | `neuron.integrate`, `activation`, `NeuronParams.b_s` |
| 9 | Same cue → same input? | **Yes, bit-identical**: the input synaptic vector x at k = 0 was identical across every noisy trial of a cue, in all conditions and seeds. ξ enters U after the dendrites. | measured (`input_bit_identical`) |
| 10 | Different cues → distinguishable activity? | **Yes.** Minimum pairwise input distance 3.16. Minimum pairwise U distance at k = 0: 0.484 [0.463, 0.505]. Cue-dependent D in 18.7 of 20 neurons. Mean pairwise distance in rates 0.089 at k = 0. | measured |

Notes:
- b_s is derived assuming zero synaptic drive, but recurrent E input at rest is not zero. Rest rates and gains therefore differ per neuron (0.067–0.098).
- None of this is biologically realistic encoding. It is a random fixed projection of a one-hot code.

## 4. Noise mechanisms (FACT, from source)
**Only one stochastic term exists in the network dynamics:** ξ_n[k] in U (`neuron.integrate`, line 107).

| Property | Value |
|---|---|
| Distribution | N(0, σ²), i.i.d. over neurons and steps (`exp001b.py:96`: `noise_rng.normal(0, sigma, n)`) |
| Where it enters | added to the somatic potential U, before the sigmoid. It reaches synapses and recurrent activity only indirectly, through r. |
| Parameters | σ is tuned per learning arm from {0.1, 0.3, 0.6}. 0.1 was selected for every arm in 001B. |
| When present | **training trials only** (`learn and sigma > 0`), at every step of the trial: encoding, delay and decoding. Evaluation trials use ξ = 0, per v0.4 spec [C6]. |
| Type | **Exploration noise** (for credit assignment), not representational noise. The model has no representational noise at evaluation. |

**Not present:** input noise, synaptic transmission noise, weight noise, and noise in inhibition or traces.

**Other randomness, which is not noise:**
- network topology and initial weights: fixed per seed (quenched);
- cue/delay sampling in 001B schedules;
- the table-bandit's ε-greedy choices.

**Consequence for conditions C/D/E:**
- **C (input noise off):** not runnable; the source does not exist.
- **D (neuron noise off):** identical to A.
- **E (other sources off):** not runnable; there are none.

These are blockers, not omissions. I added timing restrictions of the single existing ξ instead (W conditions), as pre-registered.

## 5. Cryptographic encryption
**Cryptographic encryption is not part of the current neural signal-processing model.**
- A repository-wide search found no encryption code or cryptography libraries; `requirements.txt` lists numpy, matplotlib and pytest only.
- The only related call is `hashlib.sha256` (`exp002.py:58`, `exp003_scaling.py:72`). It fingerprints weight arrays so experiments can verify they did not modify the network. It is a keyless one-way hash with no confidentiality function: not encryption, and not part of the model.
- **Neural encoding** (Section 3) and **noise robustness** (Sections 4 and 8) are unrelated to cryptography and are analysed separately.

## 6. Conditions and controls
- **A_no_noise:** the evaluation regime.
- **B_train_noise_0.1:** the 001B training configuration (primary).
- **B_noise_0.3.**
- **W_cue_only / W_delay_only / W_go_only:** ξ = 0.1 restricted to one window. Each condition differs from A in one variable.
- **Memory configurations:** dual (primary) and none.
- **Delays:** 2 and 6 (6 primary).
- **Data:** 200 train / 50 validation / 100 test trials per cue, per seed, condition and delay.
- **Readout:** the unchanged Experiment 002 readout, trained per seed and per step.
- **Analytic cross-check at k = 0:** expected d′ = ‖ΔU‖/σ.
  - σ = 0.1: empirical 5.85 / 5.91 (delays 2 / 6) vs analytic 5.78. **Passes**; the small upward bias is the expected finite-sample effect.
  - σ = 0.3: 2.06–2.08 vs 1.93, within 8%.

## 7. Seeds and reproducibility
- **Confirmatory:** 20 networks (seeds 501–520) for each memory configuration.
- **Development:** 101–105.
- **Noise streams:** `rng_for(seed, 601, …)`, disjoint from Experiments 001–003.
- **Verification during the run:** each instrumented step was checked to reproduce `Network.step` exactly (asserted).
- **Tests:** 43 unit and integration tests pass.

## 8. Results

### 8a. Evaluation regime (σ = 0): nothing becomes indistinguishable, but the signal shrinks about 42×
Dual network, delay 6, mean pairwise distance between cue representations in r:

| Step | k = 0 | k = 1 (end of cue) | k = 2 (cue off) | k = 3 | k = 5 | k = 7 (last delay step) | go window |
|---|---|---|---|---|---|---|---|
| Distance | 0.089 | 0.092 | **0.0070** | 0.0063 | 0.0041 | 0.0025 | **0.0022** |
| Smallest pair (any seed) | 0.054 | 0.055 | 0.0030 | 0.0028 | 0.0020 | 0.0013 | 0.0011 |

The go-window column is the mean of r over the 3 go steps.

- **FACT:** every cue pair stays distinct at every stage. The 001B output argmax is nevertheless at chance: 0.237 [0.212, 0.250], with 1.1 distinct choices out of 4 (E7).
- The noise-free go-window readout (1.000) is the Experiment 002 result and is not re-claimed here.

**Cue-specific part of U, decomposed into the existing terms** (dual, noise-free; mean norm over the 4 cues):

| Step | D̄ (dendritic) | of which H_ext | of which H_rec | β·M (traces) | −g_I·I (inhibition) |
|---|---|---|---|---|---|
| k = 0 | 0.354 | 0.371 | 0 | 0 | 0 |
| k = 1 | 0.355 | 0.371 | 0.017 | 0.010 | 0 |
| k = 2 (cue off) | 0.017 | 0 | 0.017 | 0.018 | 0.012 |
| k = 3 | 0.0013 | 0 | 0.0013 | 0.015 | 0.020 |
| k = 7 | 0.0006 | 0 | 0.0006 | 0.0077 | 0.0048 |
| k = 10 | 0.0004 | 0 | 0.0004 | 0.0063 | 0.0030 |

**INTERPRETATION:**
- While the cue is on, the representation is almost entirely the **direct external drive**.
- At offset, the cue-specific drive falls from 0.355 to term norms of 0.017–0.018 each (at most 0.047 if the terms were simply added; they partly overlap). The recurrent part (H_rec) is only about 5% of the input drive at k = 1 and has mostly faded by k = 3.
- **Early in the delay, inhibition and the memory traces carry the cue about equally.** Inhibition is larger at k = 3–4 (0.020 vs 0.015, and 0.015 vs 0.013); they are equal at k = 5. **From about k = 5 onward the traces dominate**, because β·M decays slowly as τ_s implies and the inhibitory term decays faster. In the no-memory network, inhibition is the only carry term.
- In the no-memory network the trace term is 0 and the go-window separation is about 3× smaller (0.00076 vs 0.0022 at delay 6; smallest pair 4.7e-5 vs 1.1e-3).
- **Cancellation check** (EXPLORATORY, post hoc: `scripts/exp004_term_cancellation.py` → `results/experiment_004/posthoc_term_cancellation.json`; noise-free, delay 6, seeds 501–520):
  - The summed cue-specific U deviation is **1.2–1.6× the largest single term** at every delay step (dual network). No partial cancellation was observed.
  - Memory and inhibition terms are nearly orthogonal: cosine −0.03 to 0.14.
  - In the no-memory network, the sum ≈ the inhibition term (ratio 1.00–1.26).
  - So recurrent and carry-over drive is **small, not cancelled**. This is not a transmission defect.

### 8b. Learner's regime (σ = 0.1, every step): decoding by stage (dual)

| Stage | Delay 2 | Delay 6 |
|---|---|---|
| S1 integration (k = 0) | 0.986 [0.983, 0.988] | 0.984 [0.980, 0.988] |
| S2 end of cue (k = 1) | 0.988 [0.984, 0.991] | 0.989 [0.986, 0.992] |
| S3 first delay step (cue off) | 0.319 [0.309, 0.330] | 0.322 [0.309, 0.336] |
| S4 last delay step | 0.309 [0.300, 0.317] | 0.270 [0.260, 0.280] |
| S5 go window | 0.311 [0.299, 0.325] | 0.266 [0.257, 0.275] |
| Output argmax in the go window | 0.251 | 0.252 |

**Drops between stages, in percentage points (delay 6):**

| Transition | Drop | Pre-registered rule |
|---|---|---|
| S2 → S3 (cue offset) | **66.7 [65.4, 68.0]** | E4 true |
| S3 → S4 (delay) | 5.2 [3.8, 6.6] | below the 10 pp rule: E5 false |
| S4 → S5 (go transition) | 0.4 [−1.0, 1.8] | E5b false |

**Further facts at σ = 0.1:**
- Trial-to-trial SD per neuron is **about 0.015 at every step**.
- Pairwise d′ falls from 5.89 (k = 1) to 0.75 (k = 2) and 0.63 (k = 10).
- σ = 0.3 already degrades encoding: S2 = 0.636.
- The no-memory network looks the same (S2 0.988 → S3 0.297 → S5 0.249).

### 8c. Which noise window destroys the information? (go-window decoding)

| ξ = 0.1 applied during | Dual, delay 2 | Dual, delay 6 | None, delay 2 | None, delay 6 |
|---|---|---|---|---|
| Cue only | 0.997 | 0.997 | 0.822 | 0.798 |
| Delay only | **0.980** | **0.744** | 0.681 | 0.335 |
| Go window only | **0.318** | **0.282** | 0.284 | 0.260 |
| All steps (B) | 0.311 | 0.266 | 0.282 | 0.249 |

**INTERPRETATION:**
1. **Noise during encoding is harmless.** The cue signal (about 0.09) is about 6× the noise SD.
2. **Noise during the delay masks each delay step**: decoding there is about 0.3, but it **does not erase** the stored cue identity.
   - In the dual network, the go window recovers to 0.98 (delay 2) and 0.74 (delay 6) once the noise stops.
   - Without memory traces it recovers far less (0.68 / 0.34).
   - So the memory traces do protect cue information against delay noise, more so for short delays.
3. **Noise in the go window alone is sufficient** to drop decoding to near chance. The residual signal at decision time (about 0.002–0.004 in rate, d′ about 0.7) is about 4–7× smaller than the per-step noise SD (0.015).

## 9. Where cue information is lost (pre-registered classification; dual, σ = 0.1)

| Code | Mechanism | Delay 2 | Delay 6 | Evidence |
|---|---|---|---|---|
| E1 | Incorrect input encoding | **no** | **no** | one-hot inputs are distinct (minimum distance 3.16); every cue reaches ≥ 4 neurons |
| E2 | Weak initial representation | **no** | **no** | S2 = 0.988 / 0.989 |
| E3 | Loss in dendritic integration | **no** | **no** | U distinct at k = 0 (minimum 0.48); analytic check passes |
| E4 | Loss at cue offset (low carry-over) | **yes** | **yes** | 66.7 pp drop; cue-specific U drive 0.355 → terms ≤ 0.018 each |
| E5 | Memory degradation within the delay | no | no | 1.1 / 5.2 pp, below the 10 pp rule |
| E5b | Loss at the go transition | no | no | about 0 pp |
| E6 | Noise overwhelms the signal (learner's regime) | **yes** | **yes** | noise-free go representations distinct; S5 at σ = 0.1 = 0.31 / 0.27 |
| E7 | Output decoding failure | **yes** | **yes** | noise-free argmax 0.237 |

**Answer (at the selected training noise σ = 0.1): a combination of three mechanisms, none of which is the input encoding.**

Scope warning: at σ = 0.3, which is also a value in the 001B grid, the initial representation itself is degraded. End-of-cue decoding is 0.636 [0.622, 0.651]. At that noise level E2 (weak initial representation) would also be true.
1. **Retention gain at cue offset is low.** Only about 5–13% of the encoding drive is carried into the delay, by the memory traces, inhibition and recurrence. Early in the delay inhibition and traces contribute about equally; the traces dominate from about k = 5. The cue-specific signal at decision time is about 21× smaller than at encoding at delay 2 (0.092 → 0.0043) and about 42× smaller at delay 6 (→ 0.0022).
2. **In the learner's regime, exploration noise at the decision steps overwhelms that attenuated signal.** Delay noise mostly masks rather than erases (8c).
3. **The 001B output argmax cannot read even the noise-free signal.** The cue-dependent output differences are about 1e-3, while the fixed differences between output neurons are about 1e-2 (Experiment 002). Only about 1.8 output neurons receive each cue directly.

**The current encoding is adequate for what it is:** a random fixed projection of a one-hot cue that is strongly distinguishable while the cue is present. It does not by itself produce persistent activity. Persistence depends on the traces (τ_f = 4, τ_s = 24, β = 0.8), which charge for only 2 cue steps.

## 10. Limitations and alternative explanations
- **Linear readouts only.** A non-linear decoder could do somewhat better under noise, but the d′ values (about 0.7) bound what any decoder of a single step can achieve.
- **Per-step decoding understates stored information** (8c). The network state includes traces that the rate vector at one step does not fully expose, so "loss" at S3/S4 under noise means *loss of instantaneous decodability*, not erasure.
- **Only Task A, delays 2 and 6, one cue amplitude and duration, and untrained weights.** Learning changes weights and could in principle raise the carry-over gain. That is untested here.
- **The decomposition uses norms of the cue-specific deviations of each U term.** The terms can partially cancel; their signs are not analysed.
- **The E4 label is "loss at cue offset".** The decomposition, together with the post-hoc cancellation check, shows low carry-over, not a malfunction of recurrent transmission.
- **E6 adds little evidence on its own.** It fires whenever the noise-free signal is non-zero and S5 < 0.90. The real evidence that noise is what overwhelms the signal is the window localisation in 8c.
- **The 10 pp threshold is a pre-registered convention.** The 5.2 pp delay drop at delay 6 is real (CI > 0) but below it.

## 11. Hypothesis outcome
**H4: PASSED** on confirmatory seeds 501–520. The pre-registered rules held; no thresholds were changed. There were no failed runs.

**H4 passing confirms *where* the failure is. It does not show that anything works.**

**Deviations and disclosures:**
1. **Uncommitted development code.** The development stage ran from uncommitted code: `dev_manifest.json` records `source_dirty: true`, based on 712fab0. The confirmatory run was clean (ff015c9).
2. **Uncorrected figures in one commit.** Commit 3f9cc67 contained uncorrected figures in this document (go-window separation, attenuation factors). They were fixed in 9ab2bae.
3. **Post-hoc cancellation check.** Added after the confirmatory run; exploratory and not decision-bearing.

## 12. Recommended next experiment
These measurements point to retention gain at cue offset and readout-time noise, not encoding. A redesign of encoding or architecture is **not** indicated.

The next step should test the cheapest manipulations that do not touch the model, pre-registered, at 20 neurons:
1. **Cue duration (task side).** With τ_f = 4, two cue steps charge M_f to only 1 − e^(−2/4) ≈ 39% of its steady value, and M_s much less.
   - Prediction: 6–8 cue steps should roughly double or triple the retained trace signal.
   - That is still about 3–4× short of d′ ≈ 3 at σ = 0.1. **This must be measured, not assumed.**
2. **Exploration noise during the decision window.**
   - Measure decoding when the training noise is applied only outside the go window.
   - Caveat: removing noise from the decision window may remove the very choice variability the three-factor rule depends on for credit assignment.
   - Whether the three-factor rule still gets usable choice variability is itself a learning question (Experiment 001B P1).
3. **Only if (1) and (2) leave the go-window d′ far below what learning needs** should a model-side change be proposed: a larger β within the monostable bound β ≤ 4T, or larger τ. That would require a v0.5 spec and researcher sign-off.

None of these may be tuned on confirmatory seeds. No claim about learning is supported by this experiment.
