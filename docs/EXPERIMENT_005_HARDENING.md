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

The remaining sections, covering design, policy and verification, are added by the hardening commits below.
