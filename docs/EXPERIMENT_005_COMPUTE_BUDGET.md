# Experiment 005: Compute Budget

| Field | Value |
|---|---|
| Expected total | **≈ 1.35 CPU-hours** (≈ 20–25 min wall on 4 workers) |
| Hard cap | **6.0 CPU-hours** (`CONFIG["compute_cap_cpu_hours"]`) |
| Status | Pre-registered. The timings below come from runtime-only benchmarks; no accuracy was computed. |

## 1. Corrections to earlier figures (stated openly)

**My earlier figure was wrong.** `MATHEMATICAL_FALSIFICATION_PROTOCOL.md` G2 said "≤ 1 CPU-hour total (each evaluation is 20 trials ≈ 0.01 s)". That omitted the ×20 seeds × 2 levels multiplier, and it used an unmeasured per-evaluation cost.

**The researcher's correction is right about the trial count but needs three adjustments:**

| Researcher's figure | Adjustment |
|---|---|
| 20,000 × 3 × 20 = 1.2 M trial evaluations | (i) The training objective uses **12** trials (delays 2, 4, 6 × 4 cues), not 20. That gives **720,000** trial evaluations per seed × level × memory. |
| — | (ii) That is **per job**. G2 has 20 seeds × 2 levels × 2 memories = **80 jobs** → **57.6 M** trial evaluations, plus 10 planted-validity jobs (7.2 M). |
| 0.01 s per trial | (iii) **Measured: 0.314 ms per trial** (unbatched, frozen `Network.step`), 32× faster. At 0.01 s per trial the full G2 would take about 160 CPU-hours. At the measured unbatched cost it takes about 5.0 CPU-hours. |

**What changes it further:**
- G2 uses a batched evaluator that calls the same model functions over a CMA-ES population. It costs about 0.36 ms per 12-trial evaluation, about 10× less than the unbatched 3.77 ms.
- A test checks that it equals `Network.step` to < 1e-12 with identical choices.
- pycma's own overhead dominates at 160 dimensions.

## 2. Measured costs

Linux, Python 3.13.18, NumPy 2.5.5, single core, BLAS threads = 1, process time. Source: `scripts/exp005_timing.py` → `results/experiment_005/timing.json`, plus the pycma overhead measurement below. Seed 9001, outside every Experiment 005 seed set.

| Quantity | Measured |
|---|---|
| Unbatched trial (`Network.step`) | 0.314 ms (3.77 ms per 12-trial evaluation) |
| Batched G2 evaluation (12 trials), memory none, n = 32 / 160 | 0.378 / 0.329 ms |
| Batched G2 evaluation, memory dual, n = 32 / 160 | 0.362 / 0.396 ms |
| pycma overhead, n = 160, 20,000 evaluations (sphere function, ask/tell only) | 14.45 s |
| pycma overhead, n = 32 (sphere stopped at 6,090 evaluations by tolfun after 0.41 s; scaled to 20,000) | ≈ 1.35 s |
| One learning run (1,500 trials + 16 evaluations × 20 trials = 1,820 trials): fixed / causal / supervised | 0.98 / 1.01 / 0.84 s |

## 3. Stage budgets (expected = measured unit cost × pre-registered counts)

| Stage | Work (from `budget_counts()`) | Unit cost | Expected CPU |
|---|---|---|---|
| G1 | full pytest + reference check | — | ≈ 0.01 h |
| G4 | 120,800 noisy trials (2 memories × 20 seeds × (3 σ × 50 + 1) × 20 cells) + 200 shuffles per job | 0.35 ms per trial | ≈ 0.02 h |
| G2-planted | 10 jobs (5 dev seeds × 2 levels) × 3 × 20,000 evaluations + ≤ 2,000 teacher draws per job | as G2 | ≈ 0.13 h |
| G2 level (a) | 40 jobs × 3 restarts × (20,000 × 0.37 ms + 1.35 s) | 26.3 s per job | ≈ 0.29 h |
| G2 level (b) | 40 jobs × 3 restarts × (20,000 × 0.36 ms + 14.45 s) | 65.1 s per job | ≈ 0.72 h |
| G2 secondary | 80 re-burn-ins + held-out evaluations | ≈ 10 ms each | < 0.01 h |
| G3 dev + confirm | 120 + 240 learning runs | ≈ 1.0 s | ≈ 0.10 h |
| G5 dev + confirm | ≤ 200 (only if all 4 σ pass G3) + 100 learning runs | ≈ 1.0 s | ≤ 0.08 h |
| **Total** | | | **≈ 1.35 CPU-h** |

**Budget reallocation does not change these counts.** Each G2 and G2-planted job spends exactly 60,000 evaluations (minus less than one population). Evaluations a restart leaves unused by early termination go to extra restarts (preregistration §5). The rows above therefore count 60,000 evaluations per job. pycma overhead is roughly proportional to evaluations, so it is also unchanged to first order. Level (a) runs at n = 32 terminated early in timing (tolfun at 6,090 evaluations), so level (a) will usually run more than 3 restarts.

**Wall-clock estimate:**
- 4 workers on this machine: about 20–25 min.
- **Windows i7-1165G7 (4 cores, 8 GB): untested.** Expected to be the same order. Peak memory per worker is expected to be ≤ 200 MB (≤ 110 MB measured in Experiment 003).

## 4. Cap and stop rule (pre-registered)
- **Hard cap: 6.0 CPU-hours**, about 4.4× the expected total.
- After each stage, compute actual cumulative CPU plus the projected cost of the remaining stages, scaling projections by the ratio of measured to expected cost in the stages completed so far. If this exceeds the cap, **STOP and report**.
- **Do not trim budgets, seeds or restarts to fit.** Trimming would be a protocol deviation that makes the affected decision INCONCLUSIVE.
- Actual CPU per job (`cpu_s`) and stage wall time are saved and reported against this table.

## 5. Pre-registered work counts (machine-checked against `budget_counts()`)

<!-- COUNTS-BEGIN -->
```json
{"g2_jobs": 80, "g2_evaluations": 4800000, "g2_trial_evaluations": 57600000, "planted_jobs": 10, "planted_evaluations": 600000, "learning_runs": 660, "trials_per_learning_run": 1820, "g3_dev_runs": 120, "g3_runs": 240, "g5_dev_runs": 200, "g5_runs": 100, "g4_trials": 120800}
```
<!-- COUNTS-END -->

## 6. Telemetry overhead (measured; `scripts/exp005_telemetry_overhead.py`, `results/experiment_005/telemetry_check.json`)

Measured on this machine (4 CPUs, Python 3.13.18), smoke seed 9001, 16 learning jobs on 4 workers, three alternating repetitions:

| Measure | Value |
|---|---|
| one fsync'ed event write | ≈ 0.18 ms |
| 16 jobs without telemetry (forked pool) | 3.76–3.86 s |
| 16 jobs with telemetry (spawned pool, event log, heartbeat) | 4.01–4.09 s |
| difference (median) | ≈ 0.22 s per pool, mostly spawned-worker start-up |
| results identical | yes (one SHA-256 over all six runs, timing fields excluded) |

For the full protocol this is about 0.2 s per stage plus about 0.4 ms per job (two events): under 2 s of wall time across roughly 1,400 jobs, far below 0.1% of the ≈ 1.35 CPU-h budget. The counts in §5 are unchanged.

**Re-measured after the pre-execution hardening** (`results/experiment_005/hardening_telemetry_check.json`; same script, machine and seed, 2026-12-12):
- one event write ≈ 0.21 ms;
- 16 jobs took 6.07–6.48 s without telemetry and 6.11–6.88 s with it;
- the median difference is −0.03 s, within run-to-run noise (this machine was slower than in the first measurement);
- the learning-result SHA-256 is identical to the first measurement (`716bf518…`).

The preflight and provenance checks add a fixed, sub-second cost per stage (git calls and hashing). The estimate above is unchanged, and so are the counts in §5.

