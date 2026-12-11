# Experiment 004: Input encoding and signal-integrity audit (protocol)

**Status:** frozen before any confirmatory-seed run. It is committed together with `neurogenesis/exp004_encoding.py` and the development-stage outputs. Results go in `docs/EXPERIMENT_004_RESULTS.md`. Any later change is recorded there as a deviation; this file is not edited.

## Question
Does the current input encoding produce distinguishable neural representations, and at which stage does cue information become degraded or lost?

## Hypothesis H4 (written after the development pilot; see "Development results")
1. The cue is encoded distinguishably at presentation, even at the training noise level (σ = 0.1).
2. The information is lost **after** cue offset, not at encoding.

**H4 passes** if, for the dual network at σ = 0.1 and delay 6, all of the following hold:
- end-of-cue decoding (S2) is ≥ 0.90;
- go-window decoding (S5) is < 0.90;
- at least one pre-registered post-cue drop (E4, E5 or E5b) is significant.

**H4 is falsified if** S2 < 0.90. In that case the initial representation itself is weak.

## Scope rules
- No change to the model, the network, the noise distribution or the encoding.
- No lesions.
- No new noise sources.
- The network is the unchanged 20-neuron 001B/002/003 construction: `Network(network_config(memory), rng_for(seed, 0))`.
- Each instrumented step recomputes U from the same state and noise, then calls the real `Network.step`. The code asserts that the rates are identical.

## Regimes (kept separate)
- **Evaluation regime (σ = 0):** the model as evaluated. By the v0.4 spec, ξ is training-only. Experiment 002 already found no loss before the output decoder here (go-window readout 1.000). That is not re-claimed as new.
- **Learner's regime (σ = 0.1, plus 0.3):** what the three-factor rule experiences during training. Any "noise overwhelms" conclusion applies to this regime only.

## Conditions (each differs from A in exactly one variable)

| Name | Noise ξ in U (`neuron.integrate`) | Note |
|---|---|---|
| A_no_noise | none | evaluation regime |
| B_train_noise_0.1 | N(0, 0.1²), every step | the existing training configuration (primary) |
| B_noise_0.3 | N(0, 0.3²), every step | existing 001B grid value |
| W_cue_only_0.1 | σ = 0.1 on cue steps only | timing restriction of the same source |
| W_delay_only_0.1 | σ = 0.1 on delay steps only | timing restriction |
| W_go_only_0.1 | σ = 0.1 on go-window steps only | timing restriction |

**Not runnable as separate conditions (blockers):**
- **C (input noise off):** no input-noise source exists. External inputs are deterministic (`tasks.trial_inputs`).
- **D (neuron noise off):** ξ is the only dynamic noise source, so D is identical to A.
- **E (other sources off):** there are no other noise sources in the dynamics.
- **Other randomness, which is not noise:**
  - Topology and weights are drawn once per seed and then fixed (quenched).
  - Cue and delay sampling exists in 001B trial schedules but not here, where trials are balanced and enumerated.

The existing memory configurations, **dual** (β_f = β_s = 0.8, primary) and **none** (β = 0), are each run under every condition.

## Stages (synchronous update: recurrent effects arrive one step after their cause)

| Stage | Step | Quantities |
|---|---|---|
| S0 input | k = 0 | external synaptic inputs x, dendritic sum H. Deterministic even under noise, because ξ enters U after the dendrites; bit-identity is checked. |
| S1 integration | k = 0 | U and r |
| S2 end of cue | k = 1 | r; recurrent effects of the cue first arrive |
| S3 first delay step | k = 2 | r; **the cue is switched off at this step** |
| S4 last delay step | k = 1 + delay | r |
| S5 before decoding | go-window mean, the decision variable of 001B | r |

- Delays 2 and 6 are used, with every stage aligned by step. Delay 6 is primary.
- Decoding is also reported at every step.

## Measures (per seed, then mean and 95% bootstrap CI over seeds)

**Encoding facts:**
- receivers per cue channel, and receiving output neurons;
- input weights;
- rest rates and gain r(1−r)/T;
- b_s.

**Condition A (deterministic):**
- pairwise distances between cue representations at x, H, U and r for every step; minimum and mean over the 6 pairs;
- signal magnitude ‖μ_c − r_rest‖;
- the number of neurons with cue-dependent D (k = 0) and cue-dependent r (each step);
- **decomposition of the cue-specific part of U** into its existing additive terms: dendritic mean D̄, β_f M_f + β_s M_s, and −g_I I. H is further split into its external and recurrent source parts. No model change is involved.
- output argmax accuracy on all 20 evaluation trials.

**Noisy conditions:**
- 200 train / 50 validation / 100 test trials per cue, per seed, delay and condition;
- per-step held-out decoding with the Experiment 002 readout (`exp002.select_and_test`, unchanged), trained per seed;
- pairwise linear d′ with the pooled within-cue covariance from the training split (shrinkage 0.1 toward isotropic) and means from the test split;
- trial-to-trial SD;
- go-window decoding and argmax accuracy.

**Analytic cross-check:** at k = 0, ξ is i.i.d., so the U-level d′ must equal ‖ΔU‖/σ. **The empirical value must be within 15%**; otherwise there is a bug. Finite-sample bias makes the empirical value slightly high.

## Mechanism classification (pre-registered; primary = dual, σ = 0.1; reported for delays 2 and 6)

| Code | Mechanism | Rule |
|---|---|---|
| E1 | Incorrect input encoding | some pair of cues gives identical input vectors x, or some cue reaches 0 neurons in some seed |
| E2 | Weak initial representation | S2 decoding < 0.90 |
| E3 | Information loss in dendritic integration | some pair of cues has identical U at k = 0, or no neuron has cue-dependent D |
| E4 | Loss at cue offset (recurrent and trace carry-over) | drop S2 → S3 ≥ 10 pp with CI > 0 |
| E5 | Memory degradation during the delay | drop S3 → S4 ≥ 10 pp with CI > 0 |
| E5b | Loss at the go transition | drop S4 → S5 ≥ 10 pp with CI > 0 |
| E6 | Noise overwhelms the signal (learner's regime) | the noise-free go representations are distinct (minimum pairwise distance > 1e-12), but S5 decoding < 0.90 at σ = 0.1 |
| E7 | Output decoding failure | noise-free output argmax accuracy ≤ 0.35 |

- **Combination outcome:** several codes may be true at once; all are reported.
- **E4 interpretation rule (fixed now):** S3 is the first step without input. A significant E4 drop means the representation is carried mainly by the present input, and the recurrent and trace pathways transfer only a small fraction of it. The U-term decomposition says which pathway carries what remains. E4 is **not** to be reported as a defect in recurrent transmission unless the decomposition shows recurrent drive being cancelled or erased.
- **Window localisation (descriptive):** S5 accuracy under W_cue, W_delay and W_go shows during which period noise destroys the cue information.

## Seeds and RNG
- **Development:** 101–105, already run; results below.
- **Confirmatory:** 501–520, unused before; one network per seed, for both memory settings.
- **Noise stream:** `rng_for(seed, 601, σ·1000, window, delay, split, cue, i)`. It is disjoint from Experiment 001 (0–4, 50), Experiment 002 (300, 301, 400) and Experiment 003 (500–504). Stream 600 is reserved and unused.

## Encryption question (answered by inspection, not by experiment)
- `grep` over all tracked `.py`, `.md`, `.txt` and `.ini` files found no encryption.
- The only hits were:
  - `hashlib.sha256` in `exp002.py:58` and `exp003_scaling.py:72`. It fingerprints the weight arrays to check that experiments do not modify the network. It is a keyless one-way hash: it provides no confidentiality and is not encryption.
  - Text matches such as "rsa" inside "reversal".
- `requirements.txt` lists only numpy, matplotlib and pytest.
- **Cryptographic encryption is not part of the current neural signal-processing model.**

## Development results (seeds 101–105; exploratory; produced by this code before the freeze)
Dual network, σ = 0.1:

| Stage | Delay 2 | Delay 6 |
|---|---|---|
| S1 (k = 0) | 0.986 | 0.991 |
| S2 end of cue | 0.993 | 0.988 |
| S3 first delay step | 0.306 | 0.308 |
| S4 last delay step | 0.291 | 0.254 |
| S5 go window | 0.288 | 0.265 |

- **Rates, mean pairwise distance (condition A):** 0.092 at k = 1 → 0.0067 at k = 2.
- **Trial SD at σ = 0.1:** about 0.015.
- **Go-window accuracy by noise window (delay 2 / delay 6):**
  - W_cue: 0.998 / 0.999
  - W_delay: 0.987 / 0.758
  - W_go: 0.317 / 0.276
- **Analytic check:** empirical d′ 5.98 / 6.00 vs analytic 5.86. Passes.
- **Classification:** E4, E6 and E7 true; all others false. H4 passes.
- **Bug fixed during development:** the k = 0 d′ was computed for conditions with no noise at k = 0, giving a meaningless value of about 1e14. It is now reported only where noise is present at k = 0.

## Reproduction
```bash
python -m neurogenesis.exp004_encoding --stage dev
```
```bash
python -m neurogenesis.exp004_encoding --stage confirm
```
Run with `OPENBLAS_NUM_THREADS=1`, on 4 worker processes. Outputs go to `results/experiment_004/`.
