# Experiment 005: Preregistration (learning-assay gate)

| Field | Value |
|---|---|
| Status | **PRE-REGISTERED, NOT APPROVED FOR EXECUTION.** No G4, G2, G3 or G5 stage has been run. The code refuses to run any stage without `--approved`. |
| Question | **Can the existing model (v0.5 = v0.4-proposed as implemented) learn a simple, controlled association at all?** |
| Model | v0.4-proposed as implemented, described exactly by `docs/NEUROGENESIS_MATHEMATICAL_MODEL_v0.5.md`. Model files are hash-locked to implementation commit f6bd820 (`MODEL_SHA256` in `neurogenesis/exp005.py`; checked by the tests and again at run time). |
| Code | `neurogenesis/exp005.py`: experiment code only; no model file is modified. |
| Companion documents | `EXPERIMENT_005_ANALYSIS_PLAN.md` (statistics and reporting), `EXPERIMENT_005_COMPUTE_BUDGET.md` (cost) |
| Source of values | Every pre-registered value is in `CONFIG` (`neurogenesis/exp005.py`), quoted verbatim in §11. `tests/test_exp005_protocol.py` fails if the two differ. |
| Lock | Lock commit: `84c1d7d318652c93a81888a157b51d133e972332`. This is recorded in the commit after the final preregistration commit. Earlier locks are listed in §12 (lock history). Before any computation every stage runs `preflight()` and refuses on any problem: every locked file must be byte-identical to its blob in the lock commit (compared with the lock commit, not HEAD; deletions and line-ending changes included), and this document's text must match its lock-commit version except for this line; no untracked importable file or shadowing module may be present; cma and NumPy must be exactly the pinned versions, imported from site-packages (§9b). Locked files (`LOCKED_FILES`, 35): the model files; every repository module the execution path imports or can statically reach; every file G1 executes (all `tests/*.py`, the modules and scripts they import or run, `pytest.ini`); the analysis plan, the compute budget, `requirements.txt` and the hardening baseline snapshot. Scope and exclusions with reasons: `docs/EXPERIMENT_005_HARDENING.md` §2. |

**Inherited researcher decisions (2026-12-12):**
- DOC1–DOC14 are accepted. B1–B5 stay unadopted.
- Causal plasticity is the working **convention**, not a demonstrated advantage.
- No architecture changes, no equation changes, no scaling, no changes to Experiments 001–004.

**Evidence labels:**
- **[PROVED]**: proved in `MATHEMATICAL_DERIVATIONS.md` / `STABILITY_ANALYSIS.md`.
- **[EMP]**: observed in a frozen experiment.
- **[HYP]**: hypothesis.

---

## 1. Why this experiment, and why in this order

- 001B tested causal vs v03 learning. Both arms were at chance, but its positive control was at chance too, so learning **was never measurable** [EMP].
- Before learning, the network's own decision ignores the cue in 97–99% of seed × delay cells. Cue-independent output offsets are 12–21× the cue term [PROVED condition, NUM].
- With A₊ = A₋, the v03 rule is exactly the causal rule trained on R̄ − R [PROVED, trajectory-tested]. G5 is therefore a **reward-sign comparison**.

The sequence runs from cheapest and most decisive to most expensive. Each gate can stop it:

```
G1 alignment ─► G4 noise (descriptive, always) ─► G2-planted (optimiser validity) ─► G2 realisability
     │                                                                                  │
     └─ fail: STOP, the spec or code is wrong                                           ├─ (b) FAIL_NOT_EXPRESSIBLE ─► STOP: architecture cannot express Task A
                                                                                        ├─ (b) FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS ─► STOP & REPORT
                                                                                        ├─ (a) PASS ─► G3 supervised positive control
                                                                                        ├─ (a) not PASS, (b) PASS ─► STOP & REPORT
                                                                                        └─ inconclusive ─► STOP & REPORT
G3 passes at σ-set S ≠ ∅ ─► G5 causal vs v03 at one cell chosen on dev seeds;  S = ∅ ─► STOP, G5 not run
```

**Why G3 is gated on level (a), not (b).** The supervised control updates only the 32 output-neuron weights, so it can reach only what those weights can express. If only level (b) passes, an output-only control would be uninformative. The sequence then stops and returns to the researcher. Any supervised rule for hidden weights is a backprop-like design question, outside this protocol.

## 2. Common design (all stages)

- **Task.** Task A only (context 0, mapping cue c → output c, chance 0.25), with the frozen trial structure (spec §7):
  - cue for 2 steps;
  - delay d ∈ {2,…,6};
  - go window of 3 steps.
- **Decision.** The frozen rule: argmax of output rates summed over the go window, ties to the lowest index. Accuracy is always the **network's own decision accuracy**.
- **Network.** Memory "none" is **primary**; it is the 001B C-arm configuration used for the orientation comparison. Memory "dual" is a **secondary, descriptive** configuration in G4 and G2 only.
- **Networks are built exactly as in 001B:** `network_config(memory)`, topology and initial weights w0 from `rng_for(seed, 0)`.
- **Seeds (fresh, disjoint from every earlier experiment):**
  - dev: 601–605;
  - confirmatory: 701–720.
  - The same 20 confirmatory networks are used in G4, G2, G3 and G5, so realisability and learning pair by seed.
- **RNG streams.** New ids 20–27, disjoint from 001B's 1–4 and 50. Stream 0 stays the topology stream so the networks are identical to 001B's construction.
- **Evaluation pipeline.** Trials always start from `rest_state`, the burn-in rest of the network's **initial** weights. This is exactly what `Learner.evaluate` does after learning moves w (spec §7, "stale rest"). G2 therefore measures a ceiling for precisely what G3 and G5 can be scored on.
- **Noise.** σ_train is the only noise source (spec §3). Evaluation is always noise-free.

## 3. G1: specification alignment (recorded at preregistration; repeated at execution)

**Requirement.** At execution time, before G4:
- `PYTHONPATH=. pytest tests` passes;
- `scripts/v05_reference_check.py` reports worst weight difference < 1e-12 and 0 mismatches;
- model-file hashes equal `MODEL_SHA256`.

Record the execution commit SHA next to the preregistration SHA. Any failure: STOP. G1 is exactly `pytest tests` (the locked test modules; the dashboard's own tests live in `dashboard/tests/` and are not part of G1), run with `-W error::DeprecationWarning`.

**G1 record taken before the Experiment 005 files were added** (commit 9e799a4832b7f7ee9c07c5ee696b8608f66c0893; Python 3.13.18, NumPy 2.5.5, Linux). The protocol tests are re-run at the lock commit named in the header table.
```
tests/test_v05_spec.py ....... 7 passed in 1.52s
full suite: 50 passed (before the Experiment 005 tests were added)
scripts/v05_reference_check.py  WORST {'rest': 4.16e-17, 'w': 4.44e-16, 'reward_mismatches': 0, 'eval_mismatches': 0, 'R_bar': 0.0}
model files: sha256 identical to f6bd820 (5/5)
```

## 4. G4: training-noise characterisation (descriptive; no pass/fail)

**Purpose.** Measure the noise/credit tension (derivations §7) *before* any learning is run, as the researcher asked. **G4 results may not be used to change the model or any threshold.**

**Design.**
- Confirmatory seeds, memory none (primary) and dual (secondary), plasticity off (initial weights).
- σ_train ∈ {0, 0.03, 0.1, 0.3}.
- For each of the 20 cells (4 cues × delays 2–6), run 50 training-style trials with independent noise (stream 20). σ = 0 is deterministic, so it gets 1 trial per cell.
- Noise is added at every step, exactly as in training.

**Measures**, per seed × σ; exact definitions in the analysis plan §2:
1. **Mutual information** between cue and training-time choice: plug-in MI in bits, minus the mean over 200 cue-label permutations (stream 26). Miller–Madow MI is reported alongside.
2. **Reward rate**: fraction of noisy choices equal to the Task A target.
3. **Per-step output-rate noise SD**: SD across the 50 realisations of r_o[k], averaged over output neurons, the 3 go steps and the 20 cells. Also the SD of the go-window sum S_o.
4. **Cue signal magnitude**: the noise-free cue term max_{o,c}|C_o(c)| (derivations §6), averaged over delays.
5. **Noise-to-signal ratio**: SD(S_o) ÷ cue signal, both on the go-window-sum scale.

**σ selection for G3 (pre-registered; uses no G4 outcome).** All four σ values go forward to G3.
- This removes a researcher degree of freedom. G3 at four σ values costs seconds of CPU (compute budget §3).
- G4 serves interpretation: it shows which σ regimes are noise-dominated.

## 5. G2: realisability (diagnostic existence search)

**This is not a learning mechanism and never counts as evidence that NEUROGENESIS learns.** It asks whether any weight setting within the constraints makes the network's own decision correct. If none exists, no learning rule can succeed with this architecture, encoding and decision rule.

**HYPOTHESIS H2.** For Task A, with the frozen topology, encoding and decision rule, some weight setting with |w| ≤ 2 makes the noise-free argmax correct on ≥ 90% of held-out trials.

**Levels:**
- **(a)** the 32 output-neuron weights vary, all others stay at w0;
- **(b)** all 160 weights vary.

**Data split:**
- Optimise on delays {2, 4, 6}: 12 trials.
- Evaluate on held-out delays {3, 5}: 8 trials.
- The search and selection never evaluate held-out trials. A test spies on the evaluator to confirm this.

**Optimiser.** pycma CMA-ES, version pinned `cma==4.6.0`. Gradient-free and rank-based.

| Setting | Value |
|---|---|
| bounds | [−2, 2], pycma `BoundTransform` (candidates always feasible) |
| σ0 | 1.0 = one quarter of the box width, following the pycma guidance (σ0 ≈ ¼ of the search range) |
| population | pycma default 4 + ⌊3 ln n⌋: 14 for (a), 19 for (b) |
| budget | 20,000 evaluations per restart, 3 restarts |
| restart 1 x0 | the seed's own w0 (restricted to output weights for level a) |
| restarts 2–3 x0 | uniform in the box (stream 21) |
| CMA internal seed | drawn from stream 27 |
| stopping | each restart ends at its maxfevals (20,000) or at any pycma default termination criterion; the reason is recorded |
| full budget | **60,000 evaluations per job.** Evaluations left unused by early termination are spent on additional restarts from uniform starts in the box (stream 21) until fewer than one population remains. "After the full budget" means exactly this. |

**Objective** (minimised): f = −(n_correct_train + mean_margin_train / 7), with margin = S_target − max_{o≠target} S_o.
- |margin| ≤ 3, so the margin term can never reverse a difference in n_correct. Within equal n_correct, candidates are ordered by mean margin.
- The induced ranking is the **same for every divisor > 6**, and CMA-ES uses only rankings. The 7 is therefore not a free parameter (tested).
- **Why not cross-entropy:** a softmax over go-window sums needs a temperature, which would be an arbitrary constant.

**Selection.** The lowest training objective across all restarts (3 planned plus any reallocation restarts); ties go to the earliest restart. Then evaluate held-out **once**. All restarts are saved, including failed ones.

**Optimiser validity check (G2-planted)**, run before G2 on dev seeds, memory none, both levels:
1. Draw 2,000 teacher weight settings uniformly in the box (stream 25), per seed and level.
2. Among draws whose noise-free labels depend on the cue at ≥ 1 training delay **and** ≥ 1 held-out delay, choose the **hardest**: the most distinct choices per delay, averaged over delays 2–6. Ties go to the earliest draw. The teacher's own minimum and mean margins are recorded, because tiny teacher margins make 8/8 agreement brittle.
3. Run the identical search (same 60,000-evaluation budget) against the teacher's labels.
4. Success means held-out agreement of 8/8. The optimiser is **validated** at a level if it succeeds on ≥ 4 of 5 seeds.

**What "validated" means.** The search can recover a cue-dependent decision pattern that this architecture is known to realise, at the same budget. It does **not** show that the search would find a full 4-way permutation if one exists: random teachers are typically easier than Task A (§10, item 13).

If validation fails, or teachers cannot be constructed, a G2 FAIL is reclassified as INCONCLUSIVE. A G2 PASS stands regardless, because a found solution is constructive.

**Outcomes per level** (memory none is decision-bearing; dual is reported with the same rule, descriptively):

| Outcome | Rule | Meaning with 8 held-out trials |
|---|---|---|
| **PASS** | held-out accuracy ≥ 0.9 on ≥ 15/20 seeds | 8/8 correct on ≥ 15 seeds |
| **FAIL_NOT_EXPRESSIBLE** | held-out accuracy < 0.5 on ≥ 15/20 seeds, after the full budget, with the optimiser validated, **and** train accuracy ≥ 0.9 on fewer than 15 seeds | ≤ 3/8 held-out on ≥ 15 seeds, and the training delays are not fitted either (≥ 11/12 on < 15 seeds) |
| **FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS** | as above, but train accuracy ≥ 0.9 on ≥ 15 seeds | delays {2,4,6} fitted (≥ 11/12), held-out delays {3,5} not |
| **INCONCLUSIVE** | anything else, including a FAIL pattern without a validated optimiser | — |

**A FAIL is practical evidence, not a proof of non-existence.** The decision-bearing level for the architecture verdict is **(b)**. Only FAIL_NOT_EXPRESSIBLE supports "the architecture cannot express Task A". FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS is a narrower finding: G3 and G5 train and score on all five delays, so the held-out split is stricter than they need, and the sequence stops for a researcher decision (§10, item 12). The level-(a) outcome gates G3.

**Also recorded:**
- initial-weight baseline accuracy (train and held-out) and margins;
- convergence curves (best training objective vs evaluations);
- stopping reasons;
- per-trial margins at the selected solution.
- **Secondary (descriptive):** re-burn-in with the selected weights and re-evaluate held-out, to show whether the verdict depends on the stale-rest pipeline.

## 6. G3: supervised positive control (only if G2 gate = PROCEED_G3)

**HYPOTHESIS H3.** A learner that is *told the correct answer* can reach ≥ 90% within the 001B training schedule, updating only the network's own output weights. This shows the assay can register learning at all.

**Schedule.**
- 1,500 Task A training trials: cue and delay uniform (stream 22); training noise at σ (stream 23).
- Noise-free evaluation on the frozen 20 trials (4 cues × delays 2–6) at trial 0 and every 100 trials.
- **Final accuracy** = the evaluation at trial 1,500.

**Rule** (supervised delta rule; uses the target, so it is a positive control, not a local rule). At the end of each training trial with noisy choice ĉ and target t:

  Δw_{o,b,i} = η_s (1[o=t] − 1[o=ĉ]) · Σ_{k∈go} [r_o(1−r_o)/T]·[(1−D_{o,b}²)/(B√N_b)]·x_{o,b,i}[k],

then clip to ±2.
- Output neurons project nowhere and β = 0 for memory none. So this is **exactly** the gradient of S_t − S_ĉ with respect to the output weights, checked by finite differences in the tests.
- It is local in form: presynaptic input × postsynaptic gain × error.

**Arms**, at every σ in the grid:
- supervised;
- fixed network;
- shuffled-target supervised: the target is drawn uniformly at random each trial (stream 24), which is the supervised analogue of shuffled reward.

**Tuning.**
- η_s ∈ {0.1, 0.3, 1, 3, 10, 30}, selected per σ on dev seeds by mean final accuracy.
- Ties go to the **smaller** η. A tie at ceiling is harmless for the supervised arm, and a smaller η keeps the shuffled-target control's variance low: random mappings learned with a large η scatter widely around chance.
- The shuffled control uses the same η_s.

**PASS at σ:**
- the supervised arm reaches ≥ 0.9 (that is, ≥ 18/20) on ≥ 15/20 confirmatory seeds; **and**
- neither control **leaks**. A control leaks iff its mean is ≥ 0.30 (chance + the 0.05 learning threshold) **and** its one-sided 95% bootstrap lower bound is > 0.25: significantly *and* materially above chance (`control_leaks`).
- *Why not a ±0.05 band around chance:* a shuffled control learns random mappings, so its per-seed accuracies scatter (SD up to about 0.2, SE about 0.045). It could leave a band about one SE wide by chance alone. Below-chance controls do not indicate leakage of the cue–target association and are reported, not penalised.

**Outputs.**
- S_G3 = the set of σ values that pass.
- If S_G3 = ∅, **STOP: G5 is neither run nor interpreted.**
- If S_G3 = {0} only, exploration noise destroys learnability even for a told-the-answer learner. That is recorded as a finding.

## 7. G5: causal vs v03 (only if G2 and G3 pass)

**This is a reward-sign comparison** (derivations §3a). Conditions are identical across arms:
- initial weights;
- seeds;
- trial sequence (stream 22);
- noise (stream 23);
- random-target draws (stream 24);
- evaluation.

**Arms**, memory none, 1,500 trials:

| Arm | Rule |
|---|---|
| fixed | η = 0 |
| shuffled | causal three-factor, but R = 1[choice = random target] (stream 24). The reward rate stays ≈ 0.25 and the cue contingency is removed. |
| causal | three-factor, causal orientation |
| v03 | three-factor, v03 orientation |
| supervised | the G3 rule at its η_s for the chosen σ, as a same-run positive control |

**Hyperparameter selection, dev seeds only:**
- Grid: η ∈ {0.0125, 0.05, 0.2, 0.8, 3.2} × σ ∈ S_G3.
- Each (η, σ) cell is scored by **max(causal dev mean, v03 dev mean)**. This is symmetric, so neither orientation gets a tuning advantage.
- The best cell is used for **all** arms. Ties go to the larger η, then the larger σ.
- Explicit all-chance rule: if every cell ties (including the case where all are at chance), the tie-break still picks one cell deterministically. No re-tuning is allowed.

**Primary contrasts**: confirmatory seeds, final accuracy, paired by seed. Paired percentile bootstrap, 10,000 resamples, with Holm step-down over all five (`holm_directional` in `exp005.py`).
- Each p-value matches its alternative: one-sided ('greater') for C1–C4, two-sided for C5.
- **Not** the existing `metrics.holm_contrasts`: see §10, item 8.

| ID | Contrast | Threshold |
|---|---|---|
| C1 | causal − fixed | ≥ 0.05 |
| C2 | causal − shuffled | ≥ 0.05 |
| C3 | v03 − fixed | ≥ 0.05 |
| C4 | v03 − shuffled | ≥ 0.05 |
| C5 | causal − v03 | two-sided; direction reported if the Holm-adjusted CI excludes 0 |

A C1–C4 contrast passes if it is Holm-rejected (one-sided p ≤ its Holm level, which is equivalent to the one-sided Holm-adjusted lower bound > 0) **and** its mean is ≥ 0.05.

**Decisions (mechanical, implemented in `g5_analysis`):**

| Result | Decision |
|---|---|
| fixed or shuffled control leaks (significantly and materially above chance; same rule as §6) | **UNINTERPRETABLE**: the assay leaks |
| C1 and C2 pass | **Learning demonstrated, causal convention.** Always state that it uses a global teaching signal. |
| C3 and C4 pass | Learning demonstrated with the negated modulator. **Reverse D4.** |
| both orientations pass | **ALARM**: predicted not to happen to first order. Audit the controls, reward leakage and clip saturation before any claim. |
| none pass | **KILL**: the scalar-reward three-factor rule, under both reward signs, does not learn Task A within 1,500 trials |

**One-sided prediction.** If causal learns, v03 does not: the upper CI of C3 < 0.05. Recorded as confirmed or disconfirmed.

**Secondary (descriptive):**
- learning curves;
- Δw norm;
- saturation;
- supervised-arm pass count in the same run.

## 8. Global kill and stop conditions
1. **G2 level (b) FAIL_NOT_EXPRESSIBLE** (optimiser validated): the current architecture and decision rule cannot express a 4-way delayed association (practical evidence). Do not add subsystems to compensate. Any redesign is a new model identity with its own preregistration.
2. **G2 level (b) FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS:** STOP and report. The researcher decides whether all-delay realisability (what G3/G5 actually need) should be tested under a new preregistration.
3. **G2 level (a) not PASS, level (b) PASS:** STOP and report. The researcher decides the next step.
4. **G3 fails at every σ:** STOP. The assay cannot register learning even with the answer given. G5 is neither run nor interpreted.
5. **G5 KILL:** the rule form is killed for this task and budget.
6. **Scaling is not an admissible rescue** (Experiment 003; researcher rule).

## 9. Safeguards (researcher's list, with how each is enforced)

| # | Safeguard | Enforcement |
|---|---|---|
| 1 | No confirmatory seed tuning | all selection functions read dev-seed results only (`g3_dev`, `g5_dev` stages); confirmatory stages read the saved selection |
| 2 | No threshold changes after results | thresholds live in `CONFIG`; the test locks them to §11 of this document; the decision functions apply them mechanically. **The run refuses unless every locked file is byte-identical to the lock commit** (`check_lock`, part of `preflight`, §9b). |
| 3 | Save raw per-seed results | every job returns a per-seed record; stages save all rows to `results/experiment_005/<stage>.json`. With telemetry (default), every completed job's row is also appended to `runs/<run_id>/rows.jsonl` the moment it finishes (§9a) |
| 4 | Save configurations and seeds | `manifest_<stage>.json`: full CONFIG, its SHA-256, seeds, commit, versions; per-run copies in `runs/<run_id>/` so a rerun never overwrites an earlier run. All result files are written atomically, and each manifest records the SHA-256 of its stage file and of every upstream file the stage consumed (§9b) |
| 5 | Save failed optimisation runs | all restarts per job saved (the 3 planned plus any reallocation restarts, §5), with stop reasons and curves; planted problems saved even when not constructible. If a later job crashes, completed jobs are already on disk (§9a) |
| 6 | Report actual CPU time | `cpu_s` per job (process time) plus stage wall time in the manifest; per-job wall time and a heartbeat in the event log; compared with the budget |
| 7 | Software versions and SHAs | manifest records the commit, `source_dirty`, Python, NumPy, cma, and model-file hashes. **Refuses to run if the model hashes differ**, or unless cma 4.6.0 and NumPy 2.5.5 are installed and imported from site-packages (§9b). The full environment (including BLAS/LAPACK) is recorded with every run. |
| 8 | Reproducible | all randomness from `rng_for(seed, stream, …)` plus a pycma seed derived from stream 27; single-threaded BLAS; deterministic job order |
| 9 | Weight movement ≠ learning | Δw is a secondary descriptive measure only; no decision reads it |
| 10 | Learning must improve the network's own decision against controls | every decision uses the network's own argmax accuracy vs fixed and shuffled controls |

## 9a. Execution telemetry (observational only)

Added before any execution, at the researcher's request (2026-12-12), together with the re-lock in §12.

- **What it records.** `neurogenesis/exp005_telemetry.py` writes, per stage run, `results/experiment_005/runs/<run_id>/`:
  - `events.jsonl`: run_start (commit, lock commit, CONFIG SHA-256, versions, seeds, workers), pool_start, job_start, job_done (job key, scalar results, learning curve or restart objectives, CPU and wall time), job_error (with traceback), phase, a heartbeat every 10 s, and run_end (completed / failed / interrupted / refused, plus the stage's recorded outcome fields);
  - `rows.jsonl`: the full row of each completed job, written before its job_done event;
  - `result.json` and `manifest.json`: per-run copies of the stage outputs.
  - All files are append-only and each record is flushed and fsync'ed.
- **What it must not do.** Change any computation, RNG stream, seed, threshold, statistical procedure or decision. Jobs are the same functions with the same arguments; results are returned in job order exactly as before. Telemetry pools use spawned workers (no fork while the heartbeat thread runs); the stage computations are seeded per job, so the start method cannot affect results.
- **Evidence of equivalence** (instrument checks on smoke seed 9001, outside every registered seed set; `tests/test_exp005_telemetry.py`, `scripts/exp005_telemetry_overhead.py`):
  - learning jobs (causal, v03, supervised, shuffled), G4 jobs and reduced-budget G2 jobs give identical results with telemetry on and off, timing fields excluded;
  - the end-to-end CLI on a smoke configuration writes an identical stage file with and without telemetry;
  - a failing job leaves every completed job in `rows.jsonl` and records a job_error with its traceback.
- **Overhead** (measured, compute budget §6): about 0.2 s per stage (worker start-up) plus about 0.2 ms per event. This is negligible against the ≈ 1.35 CPU-h budget.
- **Disabling.** `--no-telemetry` runs the stage exactly as before (no `runs/` directory). The default is telemetry on.
- **Telemetry failures are reported, never fatal.** A failed log write is counted and reported (`telemetry_error` events; `telemetry_error_count`, `telemetry_errors`, `rows_complete` in run_end). The heartbeat survives its own failures. A cut-off record costs one unparseable line. If run_end cannot be appended it is written to `run_end.json`. Readers distinguish completed, failed, interrupted, refused, running, telemetry failure, corrupted log and stale.
- **Status is never decided by telemetry.** Verdicts come only from the decision functions and the saved stage files. A dashboard reading these logs is an observer with no authority to start, stop or change a run.

## 9b. Pre-execution hardening (preflight, provenance, atomic writes)

Added before any execution, at the researcher's request (2026-12-12), together with the re-lock in §12. Infrastructure only: no equation, scientific function, setting, seed, noise value, statistical test, threshold, stopping condition, trial count or budget changed (evidence: `docs/EXPERIMENT_005_HARDENING.md`).

- **Preflight.** Every stage refuses before any computation, and before a run directory is created, unless `preflight()` reports no problem:
  - the lock (above);
  - the untracked-file and import-shadowing policy (P1–P4, `neurogenesis/exp005_preflight.py`);
  - exact dependencies: `cma==4.6.0` (from CONFIG) and `numpy==2.5.5`, checked by installed version and import origin.
  - NumPy is pinned because `numpy.random.Generator` streams are not guaranteed identical across NumPy versions.
- **Upstream provenance.** Each stage's registered inputs are:
  - g4 and g2_planted: none;
  - g2 ← g2_planted; g2_secondary ← g2; g3_dev ← g2; g3 ← g3_dev; g5_dev ← g3;
  - g5 ← g5_dev, g3_dev.

  Before a stage runs, the whole upstream chain is verified: each file's hash against its manifest; the lock, CONFIG and model hashes it was produced under; the inputs it recorded; and that no file it consumed has changed since. Any mismatch refuses. Stages read only the verified bytes. Each manifest records `inputs` and `inputs_chain`. A rerun of an upstream stage therefore forces downstream reruns, which are reported as deviations.
- **Atomic writes.** Result files are written to a temporary file in the same directory, fsync'ed and moved into place, so a crash or write failure never leaves a partial result. The stage file is written before its manifest (the commit point). A failure between the two leaves a pair whose hashes disagree, which every downstream stage refuses.

**Deviation policy.** Any deviation from this document is reported in the results under "Deviations", with its reason, as in Experiments 001–004. A deviation that would change a decision makes that decision **INCONCLUSIVE**.

## 10. Known methodological problems (not resolved by this preregistration)
1. **Threshold granularity.** G2 has 8 held-out trials, so PASS requires 8/8 and FAIL requires ≤ 3/8. G3/G5 evaluation has 20 trials, so ≥ 90% means ≥ 18/20. The thresholds are the researcher's and are kept; their effective strictness is stated here.
2. **A G2 FAIL may be undeclarable.** If random teachers never produce cue-dependent labels, the optimiser cannot be validated, and FAIL becomes INCONCLUSIVE. That is conservative toward the strong claim, but it can leave the architecture question open.
3. **Stale rest in G2 primary.** Candidates are scored from the initial weights' rest, matching the learners, not from their own rest. The secondary re-burn-in shows sensitivity for selected solutions only.
4. **Budget scope.** 1,500 trials is the 001B Task A phase. A G5 KILL is scoped to that budget. A slower rule is not excluded.
5. **One task.** Task A, context 0. Nothing here tests context switching, retention or generalisation.
6. **G3 tests output-weight learnability only.** G5 trains all 160 weights. G3 passing does not show hidden-weight credit assignment is feasible, and G2(b) is G5's only ceiling.
7. **Windows / i7-1165G7 untested.** The timing is from Linux (budget doc).
8. **Flaw found in the shared statistics helper (fixed for Experiment 005 only).** `metrics.holm_contrasts`, used by frozen 001B, ranks contrasts by a two-sided p-value but rejects one-sidedly (lower CI > 0).
   - A strongly *negative* contrast therefore ranks first, fails, and blocks every later contrast.
   - In G5's own predicted scenario (one reward sign learns while the other is pushed below chance), it could hide real learning. A synthetic test reproduced exactly this.
   - Experiment 005 uses `holm_directional`, with a regression test.
   - `metrics.py` is unchanged because frozen 001B depends on it. 001B's verdicts are unaffected: there, negative contrasts did rank first, but no contrast had a lower CI > 0 or a mean ≥ its threshold.
9. **pycma internals.** The `seed` option sets NumPy's legacy global RNG inside each worker process. Model randomness never uses it, but this is a shared global state, recorded for completeness.
10. **σ "selected using G4".** The pre-registered selection is "all four grid values", fixed before G4 runs. A G4-dependent selection would add a forking path, and four values cost seconds. If the researcher prefers a G4-dependent rule, it must be written into this document before the lock.
11. **Shuffled reward in G3.** The supervised arm has no reward, so its control is a shuffled *target* (a uniform random target per trial). G5 uses a true shuffled reward (reward computed against a random target).
12. **The G2 held-out split is stricter than G3/G5 need.** G2 tests generalisation to delays {3, 5}. G3 and G5 train and score on all delays 2–6. FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS therefore does not exclude G3/G5 success; this is why it stops for a researcher decision rather than killing the architecture.
13. **The planted teacher is easier than Task A.** Random teachers mostly produce offset-dominated label patterns, not 4-way permutations. Choosing the hardest of 2,000 draws narrows this gap but does not close it. Validation is evidence of search competence, not a guarantee.
14. **The lock binds this repository state only.** It cannot prevent a deliberate edit followed by a new lock commit. Re-locks made before any stage has run are listed in §12. Any re-lock after execution has started must be reported as a deviation.

## 11. Pre-registered configuration (verbatim `CONFIG`; machine-checked)

<!-- CONFIG-BEGIN -->
```json
{
 "experiment": "005",
 "model_version": "0.4-proposed",
 "spec": "docs/NEUROGENESIS_MATHEMATICAL_MODEL_v0.5.md",
 "task": {
  "name": "A",
  "context": 0,
  "mapping": [0, 1, 2, 3],
  "chance": 0.25
 },
 "memory_primary": "none",
 "memory_secondary": "dual",
 "seeds_dev": [601, 602, 603, 604, 605],
 "seeds_confirm": [701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 718, 719, 720],
 "seeds_prior_used": [
  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
  [101, 102, 103, 104, 105],
  [201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220],
  [401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420],
  [501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520],
  [9001]
 ],
 "streams": {
  "topology_and_w0": 0,
  "g4_noise": 20,
  "g2_restart_x0": 21,
  "trials": 22,
  "train_noise": 23,
  "random_target": 24,
  "planted_teacher": 25,
  "g4_shuffle": 26,
  "g2_cma_seed": 27
 },
 "streams_prior_used": [0, 1, 2, 3, 4, 50],
 "sigma_grid": [0.0, 0.03, 0.1, 0.3],
 "g4": {
  "reps_per_cell": 50,
  "delays": [2, 3, 4, 5, 6],
  "n_shuffles": 200
 },
 "g2": {
  "levels": {
   "a_output_only": 32,
   "b_all": 160
  },
  "train_delays": [2, 4, 6],
  "heldout_delays": [3, 5],
  "optimiser": "pycma CMA-ES",
  "cma_version": "4.6.0",
  "sigma0": 1.0,
  "bounds": [-2.0, 2.0],
  "popsize": "pycma default 4+floor(3 ln n)",
  "maxfevals_per_restart": 20000,
  "restarts": 3,
  "total_evals_per_job": 60000,
  "restart_x0": ["w0", "uniform_box", "uniform_box"],
  "budget_rule": "restarts run until maxfevals or a pycma default termination; evaluations left unused by early termination are spent on additional uniform_box restarts until total_evals_per_job is reached",
  "train_fit_min": 0.9,
  "objective": "minimise -(n_correct_train + mean_margin_train / 7)",
  "selection": "lowest train objective across restarts; ties -> earliest restart; held-out never used",
  "evaluation_pipeline_primary": "frozen: reset to burn-in rest of INITIAL weights (as Learner.evaluate)",
  "evaluation_pipeline_secondary": "re-burn-in with selected weights (selected solution only)",
  "pass": {
   "heldout_acc_min": 0.9,
   "seeds_min": 15
  },
  "fail": {
   "heldout_acc_below": 0.5,
   "seeds_min": 15
  },
  "decision_level": "b_all",
  "planted": {
   "seeds": "seeds_dev",
   "max_teacher_draws": 2000,
   "success_heldout_agreement": 1.0,
   "validity_min_successes": 4,
   "teacher_choice": "among draws with cue-dependent labels at >=1 train and >=1 held-out delay, the draw maximising mean distinct choices per delay (delays 2-6); ties -> earliest"
  }
 },
 "learning": {
  "trials": 1500,
  "eval_every": 100,
  "eval_delays": [2, 3, 4, 5, 6],
  "tau_R": 50.0,
  "R_bar0": 0.25,
  "plasticity": {
   "A": 1.0,
   "tau_p": 3.0,
   "tau_q": 3.0,
   "tau_e": 8.0
  },
  "g3_eta_grid": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
  "g5_eta_grid": [0.0125, 0.05, 0.2, 0.8, 3.2],
  "g3_tie_break": "smaller eta",
  "g5_tie_break": "larger eta, then larger sigma",
  "pass": {
   "acc_min": 0.9,
   "seeds_min": 15
  },
  "control_rule": "leak iff the control's mean accuracy exceeds chance by >= g5_threshold AND its one-sided 95% bootstrap lower bound > chance (significantly and materially above chance)",
  "g5_threshold": 0.05,
  "alpha": 0.05,
  "n_boot": 10000
 },
 "compute_cap_cpu_hours": 6.0
}
```
<!-- CONFIG-END -->

## 12. Lock history

| Lock commit | Date | Status | Reason |
|---|---|---|---|
| `a1c7bca5cfb5195b206d83e2c3115111c221fe6a` | 2026-12-12 | superseded before any execution | first lock |
| `ae859bcca40588a94342abf1a535a25170bb3f56` | 2026-12-12 | superseded before any execution | researcher-approved additions before any execution: execution telemetry (§9a) and the safeguard 5 wording ("all restarts", not "all 3 restarts"). CONFIG, thresholds, seeds, streams, model files and statistics are unchanged; the CONFIG block in §11 is byte-identical to the a1c7bca block. |
| current (header table) | 2026-12-12 | active | researcher-approved pre-execution hardening after an independent audit (§9b): expanded lock scope (35 files, compared with the lock commit), untracked-file and shadowing policy, exact cma and NumPy pins, upstream provenance, atomic result writes, telemetry failure reporting. CONFIG, thresholds, seeds, streams, model files, scientific functions and statistics are unchanged; the CONFIG block in §11 is byte-identical to the a1c7bca and ae859bc blocks. |

No Experiment 005 stage had run at any of these locks (`results/experiment_005/` held only instrument checks: timing, telemetry and hardening checks; no stage file, no manifest, no run directory).
