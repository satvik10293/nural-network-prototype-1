# Experiment 005: Analysis Plan

Companion to `EXPERIMENT_005_PREREGISTRATION.md`. Every computation below is implemented in `neurogenesis/exp005.py` before execution, and the named function is the one that will be applied. Results are reported **whatever they are**, including the stages a gate stops.

## 1. General rules
- **Unit of analysis:** one network seed. All confirmatory statistics use the 20 confirmatory seeds 701–720. Dev seeds 601–605 are used only for G2-planted and for η/σ selection, and are never pooled into confirmatory statistics.
- **Accuracy:** always the network's own frozen decision (argmax of go-window output sums, ties to the lowest index), noise-free evaluation.
- **Missing or failed runs:**
  - a non-finite state, an exception, or a pycma crash is recorded and counted as a **failure** of that seed at that stage (accuracy 0 for pass counts);
  - it is never silently dropped;
  - it is listed under "Deviations / failures".
- **Rounding:** report accuracies as fractions of trials (e.g. 7/8), not only as decimals.
- **No outcome-dependent re-analysis.** Any additional analysis is labelled EXPLORATORY and cannot change a decision.

## 2. G4 (descriptive), per seed × memory × σ (`g4_job`, `g4_signal`)

**Data.** 20 cells (4 cues × delays 2–6) × 50 noise realisations; σ = 0 is deterministic, so 1 realisation. The go-window rates r_o[k], k = 1..3, o = 1..4, are kept per trial.

| Measure | Exact definition |
|---|---|
| MI (primary) | plug-in I(cue; choice) in bits from the 4 × 4 contingency table of all trials, **minus** the mean plug-in MI over 200 permutations of the cue labels (stream 26) |
| MI (secondary) | Miller–Madow corrected: each entropy + (m − 1)/(2N ln 2), with m the number of non-empty bins |
| Reward rate | fraction of trials with choice = Task A target |
| Noise SD, per step | SD (ddof = 1) across realisations of r_o[k], averaged over o, k and cells (0 at σ = 0) |
| Noise SD, sum | SD (ddof = 1) across realisations of S_o = Σ_k r_o[k], averaged over o and cells |
| Cue signal | noise-free max_{o,c} \|C_o(c)\| (derivations §6) per delay, averaged over delays. One value per seed × memory. |
| Noise-to-signal | (noise SD, sum) ÷ (cue signal) |
| Also reported | cue term of the noisy mean (max\|C\| computed on mean S across realisations) |

**Report.** For each σ and memory, one table with median and range over seeds of every measure. Plus one figure: MI, reward rate and NSR against σ. No pass/fail. G4 changes no parameter, and all 4 σ values go forward (preregistration §4).

## 3. G2-planted (optimiser validity) (`planted_teacher`, `g2_planted_validity`)

Per dev seed × level, report:
- teacher constructible yes/no, the selected (hardest) draw index and its difficulty (mean distinct choices per delay);
- the teacher's labels and its own minimum and mean margins;
- held-out agreement of the selected student;
- all restarts, including reallocation restarts.

**Validity at a level:** successes (8/8 held-out agreement among constructible seeds) ≥ 4.

**Use.** Validity gates only the declaration of G2 FAIL (preregistration §5).

## 4. G2 realisability (`g2_job`, `g2_outcome`, `gate_after_g2`)

**Per job** (seed × memory × level), saved:
- baseline (w0) train and held-out accuracy, and held-out margins;
- for each restart (3 planned, plus reallocation restarts that spend evaluations left unused by early termination, up to 60,000 per job): x0 kind, maxfevals, CMA seed, evaluations used, stop reason, best training objective, curve (best objective vs evaluations, ≤ 200 points), train and held-out accuracy, per-trial margins, full best vector;
- the selected restart, the number of restarts and the total evaluations used.

**Outcome per memory × level:**
- n_pass = #seeds with held-out accuracy ≥ 0.9 (8/8);
- n_fail = #seeds with held-out accuracy < 0.5 (≤ 3/8);
- n_train_fit = #seeds with train accuracy ≥ 0.9 (≥ 11/12);
- verdict:
  - PASS if n_pass ≥ 15;
  - else, if n_fail ≥ 15 and the optimiser is validated at that level: FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS if n_train_fit ≥ 15, otherwise FAIL_NOT_EXPRESSIBLE;
  - else INCONCLUSIVE (including a FAIL pattern without validation).
- Decision-bearing: memory none. Level (b) gives the architecture verdict; level (a) gates G3.

**Gate** (`gate_after_g2`, memory none):
- (b) FAIL_NOT_EXPRESSIBLE → STOP;
- (b) FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS → STOP_REPORT;
- (a) PASS → PROCEED_G3;
- (b) PASS with (a) not PASS → STOP_REPORT;
- otherwise STOP_REPORT.

**Report:**
1. A table with seeds in rows and columns: baseline held-out, selected held-out, train accuracy, min held-out margin. One table per level and memory.
2. A histogram of held-out k/8.
3. Convergence curves for all restarts.
4. Secondary: held-out accuracy after re-burn-in with the selected weights, and whether any seed's pass/fail status changes. Descriptive only.

## 5. G3 supervised positive control (`learning_job`, `select_cell`, `g3_outcome`)

**Dev:** per σ, mean final accuracy over the 5 dev seeds for each η_s. Selection is the argmax, ties to the **smaller** η. All dev rows are saved and reported.

**Confirmatory**, per σ:
- supervised final accuracy per seed (k/20) and n_pass = #seeds ≥ 18/20;
- fixed and shuffled-target means, each with its leak test (`control_leaks`): leak iff mean ≥ 0.30 (chance + 0.05) **and** the one-sided 95% percentile-bootstrap lower bound (10,000 resamples, rng `rng_for(0, 5007)`) is > 0.25;
- PASS(σ) = n_pass ≥ 15 **and** no control leaks.
- S_G3 = {σ : PASS(σ)}.

**Also reported:** learning curves (mean ± range over seeds), final Δw norm and saturation fraction, all descriptive.

## 6. G5 causal vs v03 (`select_cell`, `g5_analysis`)

**Dev:**
- the full grid of dev means for causal and v03 at every (η, σ ∈ S_G3);
- cell score = max(causal, v03);
- selection = argmax with ties to the larger η, then the larger σ;
- the whole grid is reported.

**Confirmatory**, at the selected cell. Per seed, the final accuracy of: fixed, shuffled, causal, v03, supervised.

**Statistics** (`holm_directional` in `exp005.py`, rng `rng_for(0, 5005)`):
- Paired differences per seed for C1–C5.
- 10,000 bootstrap resamples of seeds, giving bootstrap means b.
- p-values:
  - C1–C4 ('greater'): p = P*(b ≤ 0).
  - C5 (two-sided): p = 2·min(P*(b ≤ 0), P*(b ≥ 0)).
- Rank contrasts by p, ties by name.
- The contrast at Holm rank i is rejected iff p ≤ α/(5 − i + 1), α = 0.05, and all earlier ranks were rejected.
- Reported CIs: one-sided lower bound at the Holm level for C1–C4; two-sided for C5.
- PASS (C1–C4) = rejected **and** mean ≥ 0.05.
- `metrics.holm_contrasts` is **not** used. It ranks by a two-sided p but rejects one-sidedly, so a strongly negative contrast can block the chain (preregistration §10, item 8).

**C5 direction:** "causal > v03" if rejected with mean > 0, "v03 > causal" if rejected with mean < 0, otherwise "not resolved".

**Controls:** fixed and shuffled get the same leak test as in G3; a leak makes G5 UNINTERPRETABLE.

**Decision table:** preregistration §7, applied by `g5_analysis` exactly as implemented.

**One-sided prediction:** if causal learns, record whether the upper one-sided 95% bootstrap bound of C3 (rng `rng_for(0, 5006)`) is < 0.05.

**Report:**
- table of per-arm means and ranges, all five contrasts (mean, Holm-adjusted CI, rank, pass);
- the decision;
- learning curves per arm;
- Δw norm and saturation (descriptive; never evidence of learning).

**Effect-size statement:** the mean paired difference in accuracy with its CI. No other effect sizes are decision-bearing.

## 7. Reproducibility record (per stage)

`results/experiment_005/manifest_<stage>.json` records:
- commit SHA and `source_dirty`;
- Python, NumPy and cma versions; platform;
- full CONFIG and seeds;
- model-file hashes;
- the preregistration lock commit (the run refuses unless every locked file matches it);
- start time and wall time.
- the environment record (Python, NumPy, cma, SciPy, BLAS/LAPACK, platform, thread variables) and `preflight: passed`;
- `result_sha256`, the SHA-256 of the stage file it accompanies;
- `inputs` (path, SHA-256, manifest SHA-256 and producing run of each upstream file the stage read) and `inputs_chain` (every upstream file verified, transitively).

`<stage>.json` holds every per-seed row and the summed job CPU seconds. The manifest also records the CONFIG SHA-256 and the telemetry run id.

**Per-run telemetry** (preregistration §9a): `results/experiment_005/runs/<run_id>/` holds `events.jsonl`, `rows.jsonl`, `result.json` and `manifest.json`. These are an execution record only. No statistic or decision in this plan reads them; when a stage was run more than once, the results document lists every run and states which one the decision uses (the stage file at `results/experiment_005/<stage>.json`, i.e. the last completed run), and any rerun is reported as a deviation with its reason.

**Provenance and refusal rules** (preregistration §9b):
- a stage refuses to run if any upstream file is missing, has no manifest, does not match the hash its manifest records, was produced under another lock, CONFIG or model, or has changed since a downstream stage consumed it;
- an analysis reads a stage file only if its SHA-256 equals the manifest's `result_sha256`; a file that does not match is not used, and the deviation policy (preregistration §9) applies;
- when an upstream stage is rerun, every stage that consumed the earlier file is rerun before use, and each rerun is reported as a deviation;
- a failed or interrupted rerun never replaces the earlier stage file's provenance: the results document reports which run produced the file it uses.

**Comparing runs:** only runs with the same lock commit and CONFIG SHA-256 are comparable.

The results document must list both the preregistration SHA and the execution SHA, and compare actual CPU with `EXPERIMENT_005_COMPUTE_BUDGET.md`.

## 8. Results document structure (`docs/EXPERIMENT_005_RESULTS.md`, written after execution)
1. Decision summary: the furthest gate reached, and each verdict.
2. G1 record.
3. G4 tables.
4. G2-planted.
5. G2.
6. G3, if run.
7. G5, if run.
8. Deviations and failures.
9. Compute: actual vs budget.
10. What the result does and does not show. The no-fake-progress list in `MATHEMATICAL_FALSIFICATION_PROTOCOL.md` §5 applies.
