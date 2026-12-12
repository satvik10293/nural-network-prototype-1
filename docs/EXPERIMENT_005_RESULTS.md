# Experiment 005: Results (in progress: G4 only)

Structure as registered in the analysis plan §8. **Only G4 has been executed.** It ran with explicit researcher authorisation, 2026-12-12. G2-planted, G2, G3 and G5 have not run and need separate authorisation.

## 1. Decision summary

| Gate | Status | Verdict |
|---|---|---|
| G1 | passed at execution (section 2) | specification and implementation agree |
| G4 | **completed** | descriptive; no verdict by design (preregistration §4) |
| G2-planted, G2, G3, G5 | not run | none |

G4 changes no parameter and selects nothing. All four σ go forward to G3, as preregistered.

## 2. G1 record (at execution)

- **Commit and lock.** Execution commit `4e65684bab823c42744fabe3ca0dbf7efcda1b93`, clean tree with no untracked files, equal to the remote. Lock commit `84c1d7d318652c93a81888a157b51d133e972332`.
- **Preflight and lock.** `check_lock() == []` and `preflight() == []`.
- **Environment and configuration.**
  - cma 4.6.0, NumPy 2.5.5, Python 3.13.18, scipy-openblas 0.3.34, `OPENBLAS_NUM_THREADS=1`, 4 CPUs.
  - Model hashes equal `MODEL_SHA256` (5/5).
  - CONFIG equals the preregistered block; CONFIG sha256 `0936a251…`.
- **Tests and reference check.**
  - `pytest tests -W error::DeprecationWarning`: 286 passed.
  - `scripts/v05_reference_check.py`: WORST rest 4.16e-17, w 4.44e-16, reward_mismatches 0, eval_mismatches 0.
  - Model-integrity tests: 3 passed.
- **Record.** Outputs are in `results/experiment_005/g4_execution_record/`.

## 3. G4 tables

**Run and files.**
- Run `g4__20261212T151415264902Z__1071`.
- Command: `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python -m neurogenesis.exp005 g4 --approved`.
- Timing: 15:14:15.27Z to 15:14:35.58Z, 20.3 s wall, 4 workers.
- Jobs: 160/160 completed, 0 failed, 0 interrupted.
- Result file `results/experiment_005/g4.json`, sha256 `98dac3ab…` (equal to its manifest).
- Summary: `results/experiment_005/g4_summary.{md,json,png}`, from `scripts/exp005_g4_report.py`, which reads `g4.json` only.

**Design.**
- 20 confirmatory seeds (701–720); memory none (primary) and dual; plasticity off (initial weights).
- 20 cells (4 cues × delays 2–6).
- 50 noisy realisations per cell for σ > 0 (1,000 trials per seed); 1 per cell at σ = 0 (20 trials).

Cells below are the **median [min, max] over the 20 seeds**. The noise-to-signal ratio (NSR) is per seed: (noise SD of the go-window sum) ÷ (noise-free cue signal of that seed and memory).

### memory = none (primary)

| measure | σ = 0 | σ = 0.03 | σ = 0.1 | σ = 0.3 |
|---|---|---|---|---|
| MI minus shuffle (bits) [primary] | 0 [0, 0.666] | 0.00011 [−0.0021, 0.0154] | 0.00081 [−0.0040, 0.0078] | 0.00081 [−0.0036, 0.0065] |
| MI plug-in (bits) | 0 [0, 0.811] | 0.0028 [0, 0.0207] | 0.0067 [0.0025, 0.0144] | 0.0075 [0.0030, 0.0130] |
| MI of shuffled labels, mean (bits) | 0 [0, 0.145] | 0.0023 [0, 0.0073] | 0.0065 [0.0042, 0.0075] | 0.0066 [0.0061, 0.0069] |
| MI Miller–Madow (bits) [secondary] | 0 [0, 0.847] | 0.00011 [−0.0020, 0.0161] | 0.0017 [−0.0040, 0.0092] | 0.0010 [−0.0034, 0.0065] |
| reward rate | 0.25 [0.25, 0.25] | 0.25 [0.200, 0.279] | 0.249 [0.225, 0.267] | 0.2535 [0.219, 0.276] |
| noise SD per step | 0 | 0.0047 [0.0043, 0.0058] | 0.0159 [0.0145, 0.0194] | 0.0523 [0.0486, 0.0637] |
| noise SD of go-window sum | 0 | 0.0082 [0.0074, 0.0100] | 0.0276 [0.0254, 0.0338] | 0.0908 [0.0855, 0.1100] |
| cue signal, noise-free max\|C\| | 0.00120 [0.00059, 0.00308] | (same: one value per seed × memory) | | |
| noise-to-signal ratio | 0 (no noise) | 6.86 [2.65, 16.1] | 23.0 [8.9, 53.8] | 76.2 [29.1, 177] |
| cue term of the noisy mean | 0.00120 [0.00059, 0.00308] | 0.0025 [0.0021, 0.0042] | 0.0073 [0.0062, 0.0099] | 0.0248 [0.0194, 0.0275] |

### memory = dual (secondary)

| measure | σ = 0 | σ = 0.03 | σ = 0.1 | σ = 0.3 |
|---|---|---|---|---|
| MI minus shuffle (bits) [primary] | 0 [0, 0.866] | 0.0026 [−0.0008, 0.0514] | 0.00083 [−0.0037, 0.0123] | 0.00061 [−0.0032, 0.0048] |
| MI plug-in (bits) | 0 [0, 1.000] | 0.0060 [0, 0.0536] | 0.0064 [0.0011, 0.0165] | 0.0071 [0.0033, 0.0112] |
| MI of shuffled labels, mean (bits) | 0 [0, 0.134] | 0.0024 [0, 0.0072] | 0.0065 [0.0042, 0.0075] | 0.0065 [0.0061, 0.0069] |
| MI Miller–Madow (bits) [secondary] | 0 [0, 1.036] | 0.0031 [−0.0005, 0.0515] | 0.0018 [−0.0034, 0.0122] | 0.00059 [−0.0032, 0.0047] |
| reward rate | 0.25 [0.00, 0.25] | 0.25 [0.187, 0.298] | 0.246 [0.224, 0.275] | 0.253 [0.226, 0.275] |
| noise SD per step | 0 | 0.0045 [0.0041, 0.0057] | 0.0154 [0.0139, 0.0191] | 0.0514 [0.0473, 0.0633] |
| noise SD of go-window sum | 0 | 0.0081 [0.0073, 0.0101] | 0.0273 [0.0250, 0.0343] | 0.0921 [0.0854, 0.1135] |
| cue signal, noise-free max\|C\| | 0.00233 [0.00127, 0.00396] | (same) | | |
| noise-to-signal ratio | 0 (no noise) | 3.62 [1.94, 6.82] | 12.2 [6.7, 22.9] | 41.4 [22.3, 75.3] |
| cue term of the noisy mean | 0.00233 [0.00127, 0.00396] | 0.0032 [0.0023, 0.0044] | 0.0076 [0.0064, 0.0099] | 0.0254 [0.0195, 0.0282] |

**Registered figure.** `results/experiment_005/g4_summary.png` shows MI minus shuffle, reward rate and NSR against σ, as median and range over seeds.

**Per-seed observations at σ = 0.** These are descriptive, from the same rows, not a registered measure.

- Memory none: 18 of 20 seeds choose the same output for every cue (MI 0, reward 0.25). The exceptions are seeds 713 (MI 0.54 bits) and 714 (0.81 bits); both have reward 0.25.
- Memory dual: 17 of 20 seeds choose the same output for every cue. The exceptions are seeds 709 (MI 1.0 bit, reward 0.00), 713 (MI 0.69, reward 0.15) and 714 (MI 0.11, reward 0.25).

## 4.–7. G2-planted, G2, G3, G5

Not run. Each requires separate researcher authorisation.

## 8. Deviations and failures

**Deviations from the protocol: none.** Seeds, σ, trial counts, CONFIG, model, statistics and stopping rules were exactly as registered. The run was not repeated, and no result was selected or discarded.

Notes, not deviations:
- `scripts/exp005_g4_report.py` was written after the data existed. It implements the table and figure the analysis plan §2 specifies: median and range per σ × memory, with NSR computed per seed as defined.
- The event log holds 159 `job_start` events for 160 `job_done` events. Job 8 (seed 703, none, σ = 0; 0.037 s) finished before its start notification reached the parent. The telemetry writer by design never writes `job_start` after `job_done`. Its row, `job_done` event and result are all present.
- Telemetry errors: 0. Unparseable lines: 0. `rows.jsonl` is complete and equal to the result rows.

## 9. Compute: actual vs budget

| | Budget (compute budget §3) | Actual |
|---|---|---|
| G4 CPU | ≈ 0.02 h (≈ 72 s) | 75.2 s job CPU (0.021 h) |
| Wall time | not budgeted | 20.3 s on 4 workers |
| Memory | not budgeted | main process peak RSS 40.7 MB (worker RSS not measured) |

The cumulative compute cap of 6 CPU-h is far from reached.

## 10. What G4 does and does not show

**Shows.** This covers the network at its initial weights, with plasticity off.

- **Choice information is absent at every noise level.**
  - Training-time choices carry essentially no information about the cue at any registered σ, in either memory condition.
  - The median MI minus its shuffle baseline is at most 0.0026 bits (out of a 2-bit maximum), and every σ > 0 range includes negative values.
  - The reward rate is at chance (0.25) in every condition.
- **The noise-free cue signal is very small.**
  - At the output it is a median 0.0012 (none) and 0.0023 (dual).
  - Even the smallest training noise (σ = 0.03) produces go-window-sum noise 3.6× (dual) to 6.9× (none) larger than that signal, by median NSR. Every seed has NSR > 1 at every σ > 0 (minimum 1.94).
  - Noise SD grows roughly in proportion to σ, about 0.3σ for the go-window sum, and is nearly identical in both memory conditions.
- **Memory conditions differ in signal, not noise.** Dual memory has about twice the cue signal of memory none, hence about half the NSR. Neither condition shows choice-level cue information above the shuffle baseline.

**Does not show.**
- **Training noise causing information loss.** This cannot be established, because at σ = 0 the choice already ignores the cue in 18/20 (none) and 17/20 (dual) seeds. Noise cannot remove choice information that is not there.
- **Where the information is lost.** G4 measures information in the *choice*. It does not measure cue information inside the network (at cue end or in the go window), so those values are **unavailable** here. That question was addressed by Experiment 004, which G4 does not repeat.
- **Anything about learning.** No plasticity ran. G4 cannot say whether the three-factor rule, the supervised control or the causal/v03 comparison will succeed or fail; that is the job of G2, G3 and G5.
- **A pass, a fail or a choice of σ.** G4 has no threshold, and all four σ go to G3 unchanged.

**Unexpected-looking but explained.**
- **Plug-in MI rises with σ.** It goes from 0.0028 to 0.0075 bits (none), but the shuffle baseline rises by the same amount. Noisier choices spread over more outputs, which inflates the plug-in estimator's bias. MI minus shuffle stays near 0.
- **The noisy-mean cue term also rises with σ.** It is about 2× the residual noise SD of a 50-sample mean (sd_sum / √50) at every σ. That is consistent with residual noise maximised over 16 cue × output entries, not with a growing cue signal.

**Limitations.**
- Initial weights only, at a single network size.
- 20 seeds, summarised as median and range; no confidence intervals were registered.
- The σ = 0 statistics rest on 20 deterministic trials per seed.
- The MI estimator is biased at finite samples, which is mitigated by shuffle subtraction (primary) and Miller–Madow correction (secondary).
- The no-fake-progress list in `MATHEMATICAL_FALSIFICATION_PROTOCOL.md` §5 applies: none of these numbers is evidence that the network learns.
