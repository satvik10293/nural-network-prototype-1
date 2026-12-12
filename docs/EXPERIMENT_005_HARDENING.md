# Experiment 005: pre-execution hardening (infrastructure only)

This pass was researcher-ordered after the independent audit of `fab97b3`. It is infrastructure hardening only. **No Experiment 005 stage has run.**

It does not change:

- the model;
- any equation or scientific computation;
- any seed, threshold, trial count, budget, statistical test, stopping rule or decision rule.

## 1. Baseline (recorded before any change)

| Item | Value |
|---|---|
| Repository / branch | `satvik10293/nural-network-prototype-1` / `claude/adoring-heisenberg-bi1jwe` |
| Baseline commit | `fab97b3ce9fe9d2f4be08c89740d0c1959e19422`. The working tree was clean, and `origin` was at the same commit. |
| Experiment 005 lock at baseline | `ae859bcca40588a94342abf1a535a25170bb3f56` |
| Model files (sha256, raw bytes) | neuron `d6d9b268…`, synapse `93dea284…`, network `0ca765a6…`, tasks `0862f812…`, exp001b `8becbefb…`. All equal `MODEL_SHA256` (f6bd820). |
| `neurogenesis/metrics.py` | `815f6465…` |
| CONFIG sha256 | `0936a2513a2dade0c3a2ece5d8e7fb69a7c9d5cee0b93651f7decd093ae19478` |
| Preregistration CONFIG block sha256 | `951fa24dc43585deb7b13bc92ddf872b29b20375e33b25000c926fc03b319402` |
| Registered values | confirmatory seeds 701–720; dev seeds 601–605; σ ∈ {0, 0.03, 0.1, 0.3}; G4: 50 repetitions per cell, delays 2–6, 200 shuffles; G2: 20,000 evaluations per restart × 3 restarts (60,000 per job), PASS held-out ≥ 0.9 on ≥ 15 seeds, FAIL < 0.5 on ≥ 15 seeds; learning: 1,500 trials, pass ≥ 0.9 on ≥ 15 seeds, G5 threshold 0.05, α 0.05, 10,000 bootstrap samples |
| Test suite | `pytest -W error::DeprecationWarning`: **109 passed** (tests/ including the dashboard tests) |
| Environment | Python 3.13.18; NumPy 2.5.5 (scipy-openblas 0.3.34, 64-bit int, DYNAMIC_ARCH); cma 4.6.0; SciPy not installed; matplotlib 3.11.2; pytest 9.2.0; Linux x86-64 |

The full baseline records are committed:

- `results/experiment_005/hardening_baseline_snapshot.json`, produced by `scripts/exp005_integrity_snapshot.py`. It holds per-file hashes, a hash of the source of each of the 27 scientific functions in `exp005.py`, and the registered values.
- `results/experiment_005/hardening_baseline_smoke.json`, produced by `scripts/exp005_smoke_outputs.py`. It holds the actual outputs of `g4_job`, `g4_signal`, `learning_job` (all arms) and one full-budget `g2_job` on the non-confirmatory smoke seed 9001. Combined sha256: `99637c4800c9191d2fdeb475784439db71fff95790a7bfbeaa4eb52d8b81efa3`.

**Evidence for the lock scope** was gathered by tracing imports and file opens with a Python audit hook.

The execution path (`neurogenesis.exp005` + telemetry + cma) imports:

- `neurogenesis/__init__.py`, `exp001b`, `exp005`, `exp005_telemetry`, `experiment_runner`, `metrics`, `network`, `neuron`, `synapse`, `tasks`.

G1 (`pytest tests` at baseline) additionally executed:

- `neurogenesis/exp002.py`, `neurogenesis/exp003_scaling.py`;
- `scripts/v05_plasticity_sign.py`, `scripts/v05_rest_state.py`, `scripts/v05_reference_check.py`;
- every `tests/*.py`;
- `pytest.ini`;
- and, through `tests/test_dashboard.py`, the dashboard package and historical result files.

`scripts/v05_reference_check.py` reads and rewrites `results/v05_analysis/reference_check.json`.


## 2. Lock scope

**Rule.** A file is locked if it can change what a stage computes, what it records, how G1 validates the code, or how results are interpreted. Every locked file must be byte-identical to its blob in the lock commit named in the preregistration (`check_lock`, comparing git blob SHA-1s against `git ls-tree <lock commit>`, never against HEAD).

**Locked (`LOCKED_FILES` in `neurogenesis/exp005.py`, 35 files):**

| Group | Files | Why |
|---|---|---|
| Model | `neuron.py`, `synapse.py`, `network.py`, `tasks.py`, `exp001b.py` | the equations; also hash-checked against f6bd820 (`MODEL_SHA256`) |
| Execution path | `neurogenesis/__init__.py`, `exp005.py`, `exp005_telemetry.py`, `exp005_preflight.py`, `metrics.py`, `experiment_runner.py` | imported by `python -m neurogenesis.exp005` (traced, and tested at run time) |
| Statically reachable | `baselines.py`, `exp001a.py`, `network_dynamics.py` | reachable only through function-level imports (`exp001b` → `baselines`; `experiment_runner.main` → `exp001a`, `network_dynamics`). Locked so the rule "every module reachable by any import statement" holds without argument (tested by an AST closure) |
| G1 modules | `exp002.py`, `exp003_scaling.py`, `scripts/v05_reference_check.py`, `scripts/v05_plasticity_sign.py`, `scripts/v05_rest_state.py`, `scripts/exp005_integrity_snapshot.py` | executed by `pytest tests` |
| G1 tests and configuration | all 10 `tests/*.py`, `pytest.ini` | G1 is `pytest tests`; an edited test or configuration could make G1 pass vacuously |
| Registered texts and reference data | `docs/EXPERIMENT_005_ANALYSIS_PLAN.md`, `docs/EXPERIMENT_005_COMPUTE_BUDGET.md`, `requirements.txt`, `results/experiment_005/hardening_baseline_snapshot.json` | the analysis rules, budget and stop rule, the exact dependency pins, and the reference against which G1 checks that no scientific function changed |

The preregistration is not in `LOCKED_FILES`, because its Lock commit line differs by design. Instead its text must equal the lock-commit version with only that line blanked.

**Excluded, with reasons:**

| Excluded | Reason it cannot affect execution, science or G1 |
|---|---|
| `dashboard/` (including `dashboard/tests/`) | A read-only observer. Execution and G1 never import it (closure tests). Its tests were moved out of `tests/` so that G1 again has the composition it had at ae859bc and does not run observer code. |
| Other docs (results documents, protocols of Experiments 001–004, mathematical documents, roadmap, this document) | Narrative. Neither execution nor G1 reads them. The v0.5 model description is authoritative only through the model files, which are locked. |
| `neurogenesis/exp004_encoding.py` | Experiment 004 only; no import path reaches it from execution or G1 |
| `scripts/` other than those above (fixture generator, timing, smoke, overhead and spawn checks, Experiment 004 and v0.5 diagnostics) | Instrument and evidence scripts. They are never run by execution or G1; what they produced is committed as evidence. |
| `results/` | Data. Stage inputs are hash-verified by provenance (section 5) instead of locked; historical results are fixed by git history. The one file G1 compares against (the baseline snapshot) is locked. |
| `.gitignore` | The untracked-file check walks the filesystem and compares with `git ls-files`; it does not use ignore rules, so `.gitignore` cannot hide a file from it. |

**Tests** (`tests/test_exp005_hardening.py`, run inside a throwaway copy of the working tree that is committed and locked to its own commit):
- appending to, or changing one byte in, each of the 35 locked files and the preregistration fails the lock and names the file;
- converting each locked file to CRLF gives a specific line-endings message;
- deleting each gives `protected file missing: <path>`;
- a tampered file committed without re-locking is detected;
- a lock line naming a non-existent commit refuses;
- editing excluded files (dashboard, roadmap, this document, fixture and evidence scripts) leaves the lock intact;
- the static and runtime import closures of the execution path, every test module, every repository module or script a test imports or runs, and `pytest.ini` are all inside the lock.

**Limitation (unchanged and deliberate).** The lock binds a repository state. It cannot stop a deliberate edit followed by a new lock commit; preregistration §10 item 14 and the lock history in §12 make every such re-lock visible.

## 3. Untracked files and import shadowing

The policy is stated in the docstring of `neurogenesis/exp005_preflight.py` and enforced by `preflight()` before any computation:

- **P1.** Any untracked file with an importable or auto-executed suffix (`.py .pyc .pyo .pyd .so .pth`), anywhere in the repository, is rejected. Not scanned: `.git/`, `__pycache__/`, `.pytest_cache/`, top-level `results/` (data, never on `sys.path`), and directories holding a `pyvenv.cfg` (virtual environments).
- **P2.** Every `.py` under `tests/` must be locked, because G1 collects `tests/` wholesale.
- **P3.** In the directories put on `sys.path` (repository root, `scripts/`, `tests/`), no file or package may carry the name of a standard-library module, a third-party module the protected path imports (numpy, cma, pytest and its helpers, matplotlib) or an auto-imported name (`conftest`, `sitecustomize`, `usercustomize`), tracked or not, unless it is locked.
- **P4.** numpy and cma must be imported from the interpreter's site-packages, not from the repository or another `sys.path` entry.

Everything else is accepted: documents, screenshots, notes, data, non-Python files and results.

Every problem names its path. Tests cover a rejected `cma.py`, `numpy.py`, `metrics.py`, `numpy/` and `cma/` packages, `scripts/json.py`, `tests/conftest.py`, an untracked test module, `neurogenesis/extra.py`, `sitecustomize.py`, `.pth`, `.pyc` and `.so` files, tracked-but-unlocked shadowing, and accepted harmless files and virtual environments. A preflight refusal happens before a run directory is created.

## 4. Dependencies and the NumPy decision

- `cma` must be exactly `CONFIG["g2"]["cma_version"]` = 4.6.0 and `numpy` exactly 2.5.5. Both installed metadata and import origin are checked (P4): a version string alone is not accepted as verification. Problems give an actionable `pip install name==version`.
- **NumPy is pinned (`numpy==2.5.5` in `requirements.txt`).** Reason: Experiment 005 draws `normal`, `uniform`, `integers` and `permutation` from `numpy.random.Generator` streams (`rng_for`), and NEP 19 does not promise identical Generator streams across NumPy versions. cma's legacy `RandomState` seeding is stable, but the network streams are not guaranteed. The pin is the version every recorded check and the baseline used. It is not an upgrade or a downgrade.
- SciPy is not used by the protocol and is not installed; it is recorded as `null`.
- The environment record (`environment_record()`, stored in every run's `run_start` event and manifest) holds Python, implementation, platform, CPU count, NumPy, cma, SciPy, pytest, matplotlib, BLAS and LAPACK (name, version, OpenBLAS configuration) and the thread environment variables. It is recorded only and never used in a computation.
- Consequence: G1 now fails in an environment with any other NumPy or cma version. This is intended, because preflight would refuse there anyway.

## 5. Upstream provenance

- `STAGE_INPUTS` registers exactly the upstream stage files each stage reads:
  - g4 and g2_planted: none;
  - g2 ← g2_planted; g2_secondary ← g2; g3_dev ← g2; g3 ← g3_dev; g5_dev ← g3;
  - g5 ← g5_dev, g3_dev.
  - A test checks that this table equals the `_load` calls in every branch of the unchanged `_execute`.
- Before any computation, `verify_inputs` checks the whole chain recursively. For each upstream file:
  - the file and its manifest exist;
  - the manifest belongs to that stage;
  - its `result_sha256` equals the file's hash;
  - it was produced under the current lock, CONFIG hash and model hashes;
  - its recorded inputs are exactly its registered dependencies;
  - every upstream file it consumed still has the hash it recorded.
- Any problem refuses the run before a run directory is created.
- `_load` serves only verified results, parsed from exactly the bytes that were hashed, so a file swapped between the check and the read cannot be used.
- Each manifest and `run_start` event records `inputs` (path, SHA-256, manifest SHA-256 and producing run of each direct input) and `inputs_chain` (every file verified).
- Per-run copies are never rewritten, so a run's provenance survives an upstream rerun. The rerun makes downstream stages refuse until they are rerun, and that rerun is reported as a deviation.
- The dashboard shows the recorded hashes and whether each file matches its manifest. It recomputes no decision.

## 6. Atomic result writes

`save_json`:
1. serialises completely first;
2. writes a unique temporary file in the destination directory;
3. flushes and fsyncs;
4. sets the usual file mode;
5. `os.replace`s it over the destination;
6. on POSIX, fsyncs the directory.

On any failure the temporary file is removed and the previous file is untouched. The bytes are unchanged: historical result files re-serialise byte-identically (tested).

A stage writes, in order, the per-run copies, the stage file and then its manifest (the commit point).

- A failure before the stage-file replace leaves the previous stage file and manifest intact and consistent.
- A failure in the window between the two replaces leaves a new stage file next to the old manifest. This pair is inconsistent: every downstream stage refuses it, the dashboard flags the hash mismatch, and the run's own `runs/<id>/result.json` copy holds the new result.
- Both cases are tested.

**Platform limits.**
- `os.replace` is atomic on POSIX and on Windows within one volume.
- On Windows, a reader holding the destination open can make the replace fail. It is retried 5 times, then raised, and the previous file stays.
- Windows has no directory fsync, so the rename may not survive a power loss there.
- None of this Windows behaviour has been run on Windows. No Windows compatibility is claimed.

## 7. Telemetry honesty

- An event-log or rows write failure never stops or alters the science:
  - it is counted, kept (first 20) and printed to stderr;
  - it is reported in a `telemetry_error` event as soon as a write succeeds again;
  - it is summarised in `run_end` (`telemetry_error_count`, `telemetry_errors`, `rows_complete`).
- The heartbeat thread survives its own write and snapshot failures.
- A record cut off mid-write costs exactly one unparseable line; the next record is written on a fresh line.
- If `run_end` itself cannot be appended, the same record goes atomically to `run_end.json`. If that fails too, `end()` still does not raise.
- Reader statuses:
  - completed, failed, interrupted, refused (from `run_end` or `run_end.json`);
  - running;
  - **telemetry_failure** (silent log after recorded telemetry errors; the process may still be computing);
  - **corrupted_log** (silent log containing unparseable lines);
  - **stale** (silent log, cause unknown);
  - unreadable.
- The design stays append-only. The telemetry and preflight modules reference no RNG, seed, CONFIG or model name (tested on the AST), and results with failing telemetry writes equal results without telemetry (tested).

## 8. Dashboard status

- A gate's lifecycle follows its **latest run**. A failed, interrupted, stale, refused, telemetry-failed or corrupted latest run is shown as such, even when an older completed run's result file is still on disk.
- That file is reported separately, with:
  - the run that produced it;
  - its SHA-256;
  - whether it matches its manifest;
  - the inputs it consumed.
- Each card shows the latest run and the last completed run, and each run page shows the integrity of its event log.
- The quoted verdict carries the run it came from and whether that is the latest run.
- Warnings cover:
  - a latest run that did not complete;
  - telemetry failures;
  - unparseable lines;
  - hash mismatches.
- Still read-only, 127.0.0.1 only, GET/HEAD only, no subprocess, no writes and no external requests (tests unchanged).
- The dashboard tests now run with `pytest dashboard/tests`, outside G1.

## 9. Verification

**New lock.**
- Lock commit `84c1d7d318652c93a81888a157b51d133e972332`. It supersedes `ae859bcca40588a94342abf1a535a25170bb3f56`, which is kept in preregistration §12; no stage ran under either.
- The commits after it change only the preregistration's Lock line and unlocked files (dashboard registry, UI and tests; this report; the roadmap): `git diff --name-only 84c1d7d HEAD` lists no locked file.

**Scientific equivalence**, all non-confirmatory, on smoke seeds 9001/9002, which are outside every registered seed set:

| Check | Baseline (fab97b3) | After hardening | Result |
|---|---|---|---|
| Science-function AST hashes, model and metrics file hashes, CONFIG sha256 `0936a251…`, preregistered CONFIG block sha256 `951fa24d…`, registered values (`exp005_integrity_snapshot.py --compare`) | `hardening_baseline_snapshot.json` | `hardening_final_snapshot.json` | 0 scientific differences. 11 infrastructure functions changed (lock, preflight, provenance, manifest, writes, `main`) |
| Actual outputs of `g4_job` (both memories × 4 σ), `g4_signal`, `learning_job` (6 arms), one full-budget `g2_job` (`exp005_smoke_outputs.py`) | combined `99637c48…` | combined `99637c48…` | identical |
| Telemetry on vs off, 16 learning jobs × 6 runs, plus G4 (`exp005_telemetry_overhead.py`) | learning `716bf518…` | learning `716bf518…`; G4 identical | identical |
| Full-budget G2: in-process, spawned with 1 worker, spawned with 2 workers (`exp005_g2_spawn_check.py`) | `83c255d4…` | `83c255d4…` (all three) | identical |
| `scripts/v05_reference_check.py` | worst w 4.44e-16, 0 mismatches | worst w 4.44e-16, 0 mismatches | identical |

Telemetry overhead (re-measured):
- one event write ≈ 0.21 ms;
- median wall-time difference −0.03 s (−0.5 %), within run-to-run noise (compute budget §6).

**Tests.**
- G1 (`pytest tests -W error::DeprecationWarning`): 286 passed. At the baseline it was 109 tests, including the dashboard tests.
- G1 now contains the locked protocol, telemetry and hardening tests; the dashboard tests moved out.
- Dashboard: `pytest dashboard/tests`, 25 passed (including a check that the dashboard registry names the current lock).

**Lock tamper check against the real lock** (clean clone): every one of the 35 locked files is detected when edited, converted to CRLF or deleted. The preregistration is detected when edited or deleted. Its CRLF-for-LF conversion is accepted by design: the text check normalises line endings, as `test_prereg_text_lock_normalisation` asserts, so content cannot change that way.

**Known limitations (non-blocking).**
- Preflight and provenance refusals happen before a run exists, so they leave no telemetry record; the command's error message is the record. A `refused` run status covers refusals raised during a stage, such as the G2 gate.
- Single-threaded BLAS (safeguard 8) depends on `OPENBLAS_NUM_THREADS=1` being set on the command line; the code does not set it. This predates this pass. The environment record captures the value with every run.
- `scripts/v05_reference_check.py` rewrites `results/v05_analysis/reference_check.json` during G1 with identical bytes.
- No Windows run, so no Windows compatibility is claimed (section 6).
