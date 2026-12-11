# NEUROGENESIS v0.5: Validation Matrix

Each mathematical claim in `NEUROGENESIS_MATHEMATICAL_MODEL_v0.5.md` is linked to the test, script or frozen experiment that checks it, with the observed result.

**How a claim counts as validated.** It must be checked by something that observes the code's actual behaviour. Prose and derivations alone are not enough.
- Status **PASS**: the check ran and agreed.
- Status **PARTIAL**: it agreed only under the stated conditions.
- Status **FAIL**: the check contradicts the claim.
- Status **NONE**: there is no check.

`tests/` runs under `PYTHONPATH=. pytest`: 50 tests at commit time.

## 1. Specification ↔ implementation alignment

| Claim (spec §) | Check | Result | Status |
|---|---|---|---|
| All of §2–§7 describe the code exactly | `scripts/v05_reference_check.py`: independent re-implementation from the spec text vs `Learner.trial`; 9 configurations × 3 seeds × 300 trials | max weight diff 4.4e-16; 0 reward and 0 evaluation mismatches; R̄ identical | **PASS** |
| Same, kept enforced | `tests/test_v05_spec.py::test_reference_implementation_matches_code` | pass | PASS |
| Synchronous update (§3) | `tests/test_network.py` (reference loop) | pass | PASS |
| M_s uses the old M_f (§4) | `tests/test_neuron.py` | pass | PASS |
| Trace timescales τ_f = 4, τ_s = 24 | 001A T6/T7: fitted 4.000 / 24.000 | pass | PASS |
| Plasticity update order (§6) | `tests/test_synapse.py`; reference check | pass | PASS |
| Decision rule (§7) | reference check (choices identical over 8,640 trials: 27 cases × 320) | pass | PASS |
| Tie rule (lowest index) | by inspection only: both implementations call `np.argmax`, and float sums essentially never tie | — | NONE (inspection) |
| Execution order §7.2 | reference check implements §7.2 literally | pass | PASS |

## 2. Derived properties

| Claim | Where proved | Numerical check | Result | Status |
|---|---|---|---|---|
| States bounded in [0,1]; \|H\| ≤ 4; \|δ\|, \|e\| ≤ A; \|w\| ≤ w_max | stability §1 | `test_bounds_under_noise` (σ = 3, 2000 steps); 001A T10; Experiment 003 S-tests | bounded | **PASS** |
| Single-neuron rest unique for β ≤ 4T | derivations §1 | 001A T1–T2 (fixed point to 1e-6) | agrees | PASS |
| Latch for β > 4T | review §5 | 001A T11 | demonstrated | PASS |
| Network rest ≠ 0.1, caused by inhibition at rest | derivations §2 | `scripts/v05_rest_state.py`: U terms; linear prediction within about 0.003 | agrees | PASS |
| Network-rest uniqueness | stability §2.2 (sufficient condition) | bound L < 1 on 7/20 none seeds, 0/20 dual; multistart finds 1 fixed point in 40/40 | proved only for 7/20 | **PARTIAL** |
| Local stability of rest | — (numerical) | ρ = 0.959–0.968 < 1, 40/40; late decay ratio within 0.003 of ρ | agrees | PASS [NUM] |
| Burn-in residual 1.5–1.8e-5 (dual), 0 (none) | stability §3 | `test_rest_state_analysis` | agrees | PASS |
| Pair-term sign table, both orientations | derivations §3 | `scripts/v05_plasticity_sign.py`; `test_sign_table` (reproduces v0.3's −0.2031) | exact | **PASS** |
| v03 ≡ causal with m → −m (pairwise: η → −η) | derivations §3a | `test_v03_equals_causal_with_negated_modulator` (full trajectories, < 1e-12); `test_single_step_delta_is_exactly_negated` | exact | **PASS** |
| Timing identity (rate term + timing term) | derivations §3 | `test_timing_identity` (error < 1e-14; 1.1e-16 on 200 sequences) | exact | PASS |
| δ = 0 at steady state | derivations §3 consequence 5 | untrained δ[0] = 0 exactly | agrees | PASS |
| Stale rest after learning | spec §8.3 | `scripts/v05_decision_and_reset.py` | 1e-3 (pairwise), 1e-5 (three-factor) | PASS [NUM] |
| Decision cue-invariance condition | derivations §6 | same script, 200 seed × delay cells | condition holds in 188/200; invariance in 196/200 | PASS |
| Per-trial \|Δw\| ≤ ηA | derivations §5 | — | — | NONE (trivial bound, untested) |

## 3. Capability claims

| Claim | Check | Result | Status |
|---|---|---|---|
| Cue information reaches the decision window (noise-free) | Experiment 002 (external readout 1.000; held-out delays; fresh seeds) | yes | PASS |
| Cue information survives σ_train = 0.1 | Experiments 002/004 | 0.28 at the decision window | **FAIL** |
| Encoding adequate at σ = 0.1 | Experiment 004 | 0.989 end of cue | PASS (σ ≤ 0.1 only) |
| Network's own decision reads the cue (untrained) | 002; v05 decision script | cue-invariant | **FAIL** |
| A correct weight setting exists | falsification G2 | not run | **NONE** |
| Learning, causal orientation | 001B C_three_factor | chance; assay invalid | **NONE (unresolved)** |
| Learning, v03 orientation | 001B C_v03_orientation (identical seeds, η, σ) | chance; assay invalid | **NONE (unresolved)** |
| Memory traces improve learning | 001B P3/P4 | chance; assay invalid | NONE |
| More neurons help | Experiment 003 | no; 68 worse | **FAIL** |
| Windows / i7-1165G7 behaviour | — | not run | NONE |

## 4. Gate status for the next step
- G1: PASS.
- G2: not run.
- G3: not run.
- G4: not run.
- **No rule comparison may be interpreted until G2 and G3 pass** (falsification protocol §1).
