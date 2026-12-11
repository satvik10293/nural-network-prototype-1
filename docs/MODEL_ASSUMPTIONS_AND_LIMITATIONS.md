# NEUROGENESIS v0.5: Assumptions and Limitations

Every item is either an assumption the mathematics relies on, or a limitation that a reader of any NEUROGENESIS result must know. Nothing here is a plan to fix anything. Fixes are proposals (spec §12.2) or pre-registered tests (falsification protocol).

## 1. Modelling assumptions

| # | Assumption | Consequence if false |
|---|---|---|
| A1 | Time is discrete, Δt = 1, and every τ is in steps. No physical time unit is implied. | Timescale claims are in steps only. |
| A2 | External inputs s ∈ [0,1]. | The bounds in stability §1 need s ∈ [0,1]. |
| A3 | Synchronous (Jacobi) update: every neuron reads r[k−1]. | A different order would make a different model. |
| A4 | Rates are continuous (no spikes). Traces are linear filters of the neuron's own rate. | "Memory" means temporal filtering only. |
| A5 | Topology is fixed per seed. No structural plasticity, growth or pruning. | — |
| A6 | Only dendritic weights w learn. T, β, g_I, b_s, c, V and a_b = 1/B are fixed. | — |
| A7 | The teaching signal is one global scalar, m = R − R̄, computed outside the network by comparing the choice with the target. | The rule is a three-factor rule with a global modulator, not purely local learning. |
| A8 | One reward per trial, delivered at the last step. | Credit for earlier events relies on e (τ_e = 8) alone. |
| A9 | float64 throughout, with a stable logistic and single-threaded BLAS. | Bitwise reproducibility is verified on Linux only. |
| A10 | τ_p = τ_q and A₊ = A₋. | The timing identity (derivations §3) requires both. |

## 2. Model-identity and specification limitations
- **L1.** v0.5 describes v0.4-proposed exactly. The documentation corrections DOC1–DOC14 change no behaviour. The v0.4 file still contains the wrong statements; it is kept as a frozen historical record.
- **L2.** Parameter ranges are only partly enforced (spec §10). β ≤ 4T, w_max, w_init and p_inh are unchecked.
- **L3.** r_rest_target = 0.1 is the isolated-neuron rest. The network rests at about 0.082 (dual) or 0.086 (none).
- **L4.** The trial-start state and the presynaptic-trace reset value are computed once, from the initial weights. After learning they are stale: about 1e-3 for pairwise, about 1e-5 for three-factor. Frozen 001B pairwise results carry this confound.
- **L5.** The "slow only" trace variant described in v0.4 was never implemented.

## 3. Noise: taxonomy and what exists

The user required six noise types to be separated:

| Type | Present in the model? | Where | Value used |
|---|---|---|---|
| **Training noise** σ_train | **yes, and the only noise in the model.** ξ ~ 𝒩(0, σ²) is added to U for every neuron at every step of a training trial, including the decision window. | spec §3 | 001B: 0.1 (first-in-grid tie); Experiments 002–004 also 0.3 and 0.6 |
| Evaluation noise | no: ξ ≡ 0 in evaluation | — | 0 |
| Input noise (on s) | no | — | — |
| Neuronal noise | only as ξ above, which *is* neuronal (additive on U); there is no separate intrinsic noise | — | — |
| Synaptic noise (on w or transmission) | no | — | — |
| Communication noise (on x or u_I) | no | — | — |

**σ_train findings so far** (all EMP, from the frozen experiments):
- At σ = 0.1, the per-step SD of an output rate is about 0.015, against a residual cue signal of about 0.002–0.004 at decision time.
- External-readout decoding drops from 1.000 to about 0.28.
- Noise in the go window alone is sufficient for that drop.
- Delay-only noise is partly tolerated (dual memory recovers to 0.98 at delay 2).

**Unknown:** whether any σ_train lets three-factor learning both explore and receive a cue-dependent reward signal. Falsification protocol G4 is defined to measure this first, as the user asked.

## 4. Evidence limitations
- **L6. No learning has ever been demonstrated.** 001B: every arm at chance, both orientations included, but the positive control failed. The question is therefore unanswered, not answered negatively.
- **L7.** The network's own decision is cue-invariant before learning (derivations §6). Whether any weight setting can make it correct is unknown (falsification G2).
- **L8.** After cue offset, cue information is attenuated 21–42× before the decision (Experiment 004).
- **L9.** Larger networks did not help; 68 neurons was significantly worse (Experiment 003). Scaling is rejected for this model.
- **L10.** Network-rest uniqueness is proved for 7/20 no-memory initial networks only. Local stability is numerical. Convergence of learning has no result at all (stability analysis).
- **L11.** Every task is synthetic: 4 cues, 2 contexts, delays 2–6, 20 evaluation trials per task. Accuracies on 20 trials have a resolution of 0.05.
- **L12.** Literature citations in earlier documents are from memory and unverified. Publisher and arXiv hosts are not reachable from this environment.

## 5. Platform limitations
- **L13.** Measured on Linux, Python 3.13, NumPy 2.x, 4 CPUs:
  - peak memory ≤ 110 MB;
  - about 25,000 network steps/s on one core at 20 neurons;
  - Experiment 003 used 0.96 CPU-hours.
- **The target platform (Windows, i7-1165G7, 8 GB RAM, CPU only) is untested.** Bitwise reproducibility across operating systems and BLAS builds is not established. The code uses only NumPy (no compiled extensions), so it is expected, not verified, to run there.

## 6. Capabilities with no mechanism in the model

The model contains no mechanism for:
- associative or content-addressable memory;
- consolidation;
- recall;
- confidence or abstention;
- continual learning (beyond the frozen 001B replay arm, which was not justified);
- generalisation beyond a fixed linear readout;
- network-level cognition.

**None of these is specified in v0.5, and none may be claimed.** Specifying them now would be decoration: the measured bottleneck is that the model has not learned a 4-way association.
