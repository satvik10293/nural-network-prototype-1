# NEUROGENESIS: Experiment roadmap and inventory

| Field | Value |
|---|---|
| Purpose | One place listing every NEUROGENESIS experiment, its actual status, its registered verdict and what it depends on. |
| Authority | **None.** This is an index. The frozen protocols, results documents and result files are authoritative; where this page and those differ, they win. It changes no protocol, threshold or verdict. |
| Status as of | 2026-12-12. Experiment 005 lock commit `84c1d7d318652c93a81888a157b51d133e972332` (supersedes `ae859bc`; preregistration §12). No Experiment 005 stage has run. |
| Machine-readable copy | `dashboard/registry.json` (used by the read-only dashboard; the dashboard checks each quoted verdict against its source file). |

## 1. Status vocabulary

Two separate axes. Do not mix them.

**Lifecycle**
- **completed**: run, results committed.
- **frozen**: protocol and code committed before the confirmatory run; no further changes allowed.
- **locked**: Experiment 005 only. Machine-checked lock (`check_lock`); execution refuses if any locked file changes.
- **pending**: ready, but needs the researcher's explicit authorisation.
- **blocked**: cannot run until a named earlier gate returns a specific recorded outcome.
- **draft**: written, never frozen, never run.
- **proposed**: an idea only; not registered.

**Registered verdict**: always quoted word for word from the results file or results document, e.g. PASS, ITERATE, REJECT SCALING, H4 PASSED. A "pass" of an instrument or a diagnostic is never evidence that NEUROGENESIS learns.

## 2. Inventory

| ID | Question | Lifecycle | Registered verdict | Source of verdict |
|---|---|---|---|---|
| 001A | Single-neuron dynamics behave as derived (bounds, timescales, history, inhibition, reproducibility, ablations; weights frozen) | completed, frozen | **ITERATE**: 15 of 186 gated checks failed; no stability failure | `results/exp001a/results.json` → `summary.decision` |
| 001-ND | 20-neuron network dynamics (bounded, recovers, reproducible) | completed, frozen | **PASS** | `results/network_dynamics/results.json` → `summary.decision` |
| 001B | Local three-factor learning, memory, replay; Task A then B; retention | completed, frozen | **ITERATE** on the experimental design (the registered rule said KILL; not applied because the positive control failed) | `docs/EXPERIMENT_001_RESULTS.md`; contrasts in `results/exp001b/analysis.json` |
| 002 | Is the learning assay valid? Is cue information present? | completed, frozen | **PASS** (assay valid under noise-free evaluation) | `results/experiment_002/summary.json` → `decision.decision` |
| 003-draft | Signal-to-noise changes, then rerun 001B's P1–P5 | **draft**: never frozen, never run | — | `docs/EXPERIMENT_003_PROTOCOL_DRAFT.md` |
| 003 | Does a larger network (20 → 132 neurons) give a usable signal under training noise? | completed, frozen | **REJECT SCALING** | `results/experiment_003/confirm_summary.json` → `decision.decision` |
| 004 | Where is the cue signal lost (encoding, delay, go, decoding)? | completed, frozen | **H4 PASSED** (locates the loss; demonstrates no learning) | `results/experiment_004/confirm_summary.json` → `classification.H4_passed`; `docs/EXPERIMENT_004_RESULTS.md` |
| v0.5 analyses | Spec–code agreement, rest state, plasticity sign, decision inequality | completed | evidence only (no verdict) | `results/v05_analysis/*.json` |
| 005.G1 | Specification–implementation agreement | evidence recorded; formal check at execution | — | preregistration §3 |
| 005.G4 | Training-noise characterisation (descriptive) | **pending**: awaiting authorisation | — | preregistration §4 |
| 005.G2-planted | Can the optimiser recover a planted cue-dependent pattern? | **blocked**: runs after G4 | — | preregistration §5 |
| 005.G2 | Does any weight setting solve Task A (held-out delays)? | **blocked**: needs G2-planted | — | preregistration §5 |
| 005.G3 | Can the assay register learning at all (supervised positive control)? | **blocked**: needs G2 gate = PROCEED_G3 | — | preregistration §6 |
| 005.G5 | Causal vs v03 reward sign | **blocked**: needs G3 to pass at ≥ 1 σ | — | preregistration §7 |
| NAL | Noise-assisted learning | **proposed**, unregistered | — | §6 of this page |

## 3. Historical findings (Experiments 001–004)

All values below were checked against the committed result files on 2026-12-12.

### 001A: single neuron (seeds 11–15, variants A–E)
- Registered decision rule: PASS if T1–T10 all pass; ITERATE if an analytic-match test fails; FAIL on non-finite or unbounded states.
- **Result: ITERATE.** 15 of 186 gated checks failed:
  - the T5 history effect for the memory variants reached ≥ 0.01 on seed 11 only (0.0015–0.0038 on seeds 12–15);
  - T5b dual-specific history failed on 2 of 5 seeds;
  - T9 memory × inhibition failed on seed 11 (48% off the linear prediction).
- All stability, timescale (τ_f = 4.000, τ_s = 24.000), recovery and extreme-parameter checks passed.
- **001B ran anyway**, under recorded deviation DV1 (`docs/EXPERIMENT_001_REVISED.md`): the build instruction gated learning on *unstable* dynamics only. This is the historical record; it is not re-labelled here.

### 001B: network learning (test seeds 1–20)
- Registered primary contrasts P1–P5 (Holm, paired bootstrap): P1 C − A, P2 C − B, P3 D − C, P5 E − E_ctrl at ≥ 5 pp; P4 D − D_fast at ≥ 3 pp; each with CI > 0. Retention enters only through P5 (accuracy on A after B).
- **Not in the registered protocol:** a "≥ 10 pp retention gain over the pairwise baseline" criterion or a "Task B within 5 pp" criterion. They are not added retroactively.
- **Result: every neural arm was at chance (0.25)**; all five contrasts failed. The table bandit scored 1.000. The supervised reservoir readout (the positive control) scored 0.250, so the instrument could not register learning.
- **Decision: ITERATE** on the experimental design. The registered rule said KILL; it was not applied because the positive control failed. That deviation is stated in the results document.
- Retention and forgetting were never testable: nothing learned Task A in the first place.

### 002: learning-assay validation (seeds 1–20 and fresh 201–220)
- **Result: PASS** on all of its own gates. Note the gate names: **002.G1–002.G5** (reproduction, readout, shuffled labels, table bandit, leakage), which are unrelated to 005.G1–G5.
- Verified values (`results/experiment_002/summary.json`, dual memory, noise-free):

| Quantity | Value |
|---|---|
| trained linear readout | 1.000 (original and fresh seeds, every held-out delay). Without memory: 0.988 / 0.983, lowest 0.9625 at delay 2 |
| shuffled-label control | 0.237 (original), 0.245 (fresh) |
| network's own argmax output | 0.243 (original), 0.250 (fresh); the same answer for every cue on 19/20 and 20/20 seeds |
| between-cue separation | 0.0018 |
| resting rate | 0.082 |
| within-cue spread at σ = 0.1 | 0.040, about 22× the noise-free separation |

- **Finding:** the cue information is present in the network's state, but the network's own output does not use it, and training noise of 0.1 swamps it.

### 003: controlled network scaling (frozen 40a36c6, results 712fab0; confirmatory seeds 401–420)
- Conditions actually run: sizes 20, 36, 68, 132 neurons; density and fan-in connectivity policies; dual and no memory; σ = 0, 0.1, 0.3. Decision readouts: original argmax, change-from-rest (the "baseline-corrected" mode) and a trained linear readout. **A "normalized" output mode was not part of the protocol.**
- **Result: REJECT SCALING.** The noisy-readout gate (≥ 0.90 at σ = 0.1) failed at every size (best confirmatory 0.289, at 20 neurons); no larger size improved noise robustness; the 68-neuron network was significantly worse on M2 (by 2.5 pp, both near chance). Learning (Test D) was therefore not run.
- Scaling is also excluded by researcher rule as a rescue for later experiments.

### 004: input-encoding and signal-integrity audit (confirmatory seeds 501–520)
- **Result: H4 PASSED.** Cue decoding is 0.989 at the end of the cue and 0.266 in the go window; the drop at cue offset is significant.
- It locates the failure (low retention at cue offset, then exploration noise at the decision steps overwhelming the attenuated signal; noise-free argmax 0.237). **It does not show that anything works.**

## 4. Experiment 005: the current gated protocol (locked; not run)

Authoritative text: `docs/EXPERIMENT_005_PREREGISTRATION.md`; statistics: `docs/EXPERIMENT_005_ANALYSIS_PLAN.md`; cost: `docs/EXPERIMENT_005_COMPUTE_BUDGET.md` (≈ 1.35 CPU-h expected, 6 CPU-h cap).

| Gate | Purpose | Pass / outcome rule (summary; the preregistration governs) |
|---|---|---|
| G1 | Spec and code agree | full test suite passes; reference check worst difference < 1e-12 with 0 mismatches; model hashes equal f6bd820. Evidence so far: 4.4e-16 at 9e799a4 and at the lock commit. Formal check at execution. |
| G4 | Characterise training noise | **Descriptive only; no thresholds.** MI(cue; choice), reward rate, per-step noise SD, cue signal, noise-to-signal ratio at σ ∈ {0, 0.03, 0.1, 0.3}. All four σ go to G3. |
| G2-planted | Optimiser validity | Per dev seed (601–605): 8/8 held-out agreement with a planted teacher. Validated at a level if ≥ 4 of 5 seeds succeed. Validation does not show the search would find a full Task A solution. |
| G2 | Realisability of Task A | Per seed: held-out 8/8 counts toward PASS, ≤ 3/8 toward FAIL; 4–7/8 counts toward neither. **Verdict over 20 seeds:** PASS if ≥ 15 seeds at 8/8; FAIL_NOT_EXPRESSIBLE or FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS if ≥ 15 seeds at ≤ 3/8 with a validated optimiser (split by training fit); otherwise INCONCLUSIVE. |
| G3 | Assay sensitivity (supervised positive control) | Supervised arm ≥ 18/20 on ≥ 15/20 seeds at a σ, **and** neither control leaks (leak = mean ≥ 0.30 and one-sided 95% lower bound > 0.25). Shuffled-target results below chance are not leakage. |
| G5 | Causal vs v03 (a reward-sign comparison within one mechanism, since v03 = causal with the modulator negated when A₊ = A₋) | Holm-corrected one-sided contrasts vs fixed and shuffled controls at ≥ 0.05; decisions: learning demonstrated (causal or v03), ALARM, KILL, or UNINTERPRETABLE if a control leaks. |

### Dependency and execution diagram

```
COMPLETED (frozen, historical)
  001A ITERATE ──DV1──► 001B ITERATE (positive control failed) ──► 002 PASS (info present; output ignores it)
                                                                     ├──► 003 REJECT SCALING ──► 004 H4 PASSED (locates loss)
                                                                     └──► 003-draft (never frozen, never run)

LOCKED, NOT RUN (Experiment 005; each step needs the previous recorded outcome)
  lock check ✔ ─► G1 (at execution) ─► G4 [PENDING: awaiting authorisation]
                                        └─► G2-planted ─► G2 ─┬─ (b) FAIL_NOT_EXPRESSIBLE ──────────► STOP: architecture verdict
                                                              ├─ (b) FAIL_DOES_NOT_GENERALISE ───────► STOP: researcher decision
                                                              ├─ (a) PASS ─► G3 ─┬─ no σ passes ─────► STOP: G5 not run
                                                              │                  └─ σ-set ≠ ∅ ─► G5 ─► LEARNING / ALARM / KILL / UNINTERPRETABLE
                                                              └─ otherwise ──────────────────────────► STOP & REPORT

PROPOSED (unregistered)
  NAL ── only after 005 completes, and only meaningful if something learns (G3 and G5)
```

## 5. Frozen versus proposed

| Class | Items | Rule |
|---|---|---|
| Frozen, historical | 001A, 001-ND, 001B, 002, 003, 004, the v0.3 record, the v0.4-proposed implementation (hash-locked at f6bd820) | Never modified. New questions get new experiments. |
| Locked, not run | 005.G1–G5 | Runs only with explicit researcher authorisation, in the order above. Any change before execution requires a new lock, recorded in the preregistration's lock history. |
| Draft | 003-draft | Not frozen and not run. Its questions were taken up by 003, 004 and 005; it would need its own freeze to be used. |
| Proposed | NAL | Not registered; no code; no approval. |

## 6. Proposed: noise-assisted learning (NAL), unregistered

**IDEA.** There may be an amount of training noise that improves learning, exploration or generalisation.

**Why it may work.** In a three-factor rule, training noise is the exploration that creates reward-correlated choice variability; with no noise there is no credit signal.

**Why it may fail.** In this model, noise at σ = 0.1 is already about 22× the cue separation (002), and decision-step noise is the identified loss mechanism (004). A noise optimum for *learning* cannot be measured if nothing learns.

**Assumptions:** (1) some arm learns in 005 (G3 at least; G5 for the unsupervised rule); (2) the effect of noise is not just the σ selection already done in 005.

**Biggest unknown.** Whether G5 shows any learning at all.

**Overlap with 005.** 005 already trains at σ ∈ {0, 0.03, 0.1, 0.3} (G3 for every σ; G5 at the dev-selected σ), with noise-free evaluation. The genuinely new elements would be evaluation under noise and trials-to-learn as a function of σ.

**Proposed design (for later registration):**
- groups: zero, low, moderate and high training noise;
- each evaluated under clean and noisy evaluation;
- measures: learning success rate, held-out generalisation, noise robustness, trials to criterion, stability across seeds.

**Cheapest first trial.** A descriptive re-read of 005's per-σ G3 and G5-dev learning curves (no new runs).

**Kill criteria.** If 005 ends with G3 failing at every σ, or G5 KILL, NAL is not run in this form. If the descriptive re-read shows no σ-dependence beyond seed noise, do not register it.

**Recommendation: DELAY** until 005 is complete. Register it independently. No change to v0.3, v0.4-proposed or the 005 protocol to accommodate it.

## 7. Execution order (current)

1. Documentation-only lock verification: **done, superseded** (lock `ae859bc`; `check_lock()` returns no problems; 89 tests pass).
1b. Pre-G4 hardening and re-lock: **done** (independent audit, then: expanded lock, untracked/shadowing policy, exact dependency pins, upstream provenance, atomic writes, telemetry failure reporting, dashboard status accuracy; `docs/EXPERIMENT_005_HARDENING.md`; current lock `84c1d7d`, named in the preregistration header). No scientific setting changed and no stage ran.
2. G4: **awaiting authorisation.**
3. G2-planted, then G2.
4. G3, only if the G2 gate records PROCEED_G3.
5. G5, only if G3 records a non-empty σ-set.

The dashboard (`python -m dashboard`) observes this sequence. It cannot start, stop, rerun or modify anything.
