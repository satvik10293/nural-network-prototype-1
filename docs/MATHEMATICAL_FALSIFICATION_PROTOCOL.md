# NEUROGENESIS v0.5: Mathematical Falsification Protocol and Learning-Assay Gate

| Field | Value |
|---|---|
| Status | **DEFINITION ONLY. Nothing in this file has been run.** |
| Before any test here runs | It must be copied into a frozen, pre-registered experiment protocol (proposed name: Experiment 005), with seeds, grids and budgets fixed, and approved by the researcher. |
| Scope | This file changes no model equation and no frozen protocol. |

**Purpose.** Answer one question before anything else is built:

> **Can the existing model (v0.5 = v0.4-proposed as implemented) learn a simple, controlled association at all?**

If it cannot, every capability beyond that is premature: consolidation, recall, confidence, continual learning.

**Falsification rule.** Every test below states the result that would make us **abandon** the claim. A claim with no such result is not tested here.

---

## 0. Why no valid learning assay exists yet [EMP]

| Experiment | What it validated | Why it does not validate a *learning* assay |
|---|---|---|
| 001B | — | Its positive control (unscaled supervised readout) was at chance. The instrument could not detect learning. |
| 002 | Cue information is *decodable* from network states by an external, standardised logistic readout: 1.000 noise-free, 0.28 at σ = 0.1 | An external readout is not the network's own decision. It does not show that the network's argmax can be made correct, or that a learner can find such weights within budget. |
| 004 | Encoding adequate at σ = 0.1; loss at cue offset; output argmax cue-invariant | Diagnostic only |

Derivations §6 shows the untrained network's own decision is cue-invariant in 97–99% of seed × delay cells. That is expected before learning. A valid assay must show that learning **can** change it.

## 1. The learning-assay gate (all four must pass before any rule comparison is interpreted)

### G1. Specification alignment
- Already **PASS**: `tests/test_v05_spec.py`, `scripts/v05_reference_check.py`.
- Must be re-run after any code change.
- Fail means: stop; the specification or code is wrong.

### G2. Realisability: does a correct weight setting exist? (falsifies the architecture for this task)

**HYPOTHESIS.** For Task A (4 cues → 4 outputs, delays 2–6), with the frozen topology, encoding and decision rule, some weight setting with |w| ≤ w_max makes the noise-free network argmax correct on ≥ 90% of trials.

**TEST.** Offline weight search per seed. This is a **diagnostic existence search, not a learning mechanism, and not a claim about NEUROGENESIS learning.** It uses no backprop through the model code: a gradient-free optimiser (e.g. CMA-ES or (1+λ) evolution) on a smooth surrogate, the softmax cross-entropy of go-window sums. Two levels:
- (a) output-neuron weights only: 32 weights;
- (b) all 160 weights.

Optimise on delays {2, 4, 6} and evaluate on the held-out delays {3, 5}.

**BASELINE.** Initial weights: about 0.25 (measured).

**METRIC.** Held-out noise-free argmax accuracy per seed. Also report the margin from derivations §6.

**PASS.** ≥ 0.9 held-out accuracy on ≥ 15/20 seeds at level (b).

**FAIL / KILL.** < 0.5 on ≥ 15/20 seeds at level (b) after the pre-registered budget (proposal: 20,000 evaluations × 3 restarts per seed). This would support: **the current architecture and decision rule cannot express this association.** No learning rule can then succeed, and the correct decision is to change the architecture (as a new model identity) or kill it for this task.

**Caveat.** A failed search is not proof of non-existence. It is a pre-registered practical criterion, stated as such.

**COST.** Proposal: ≤ 1 CPU-hour total (each evaluation is 20 trials ≈ 0.01 s). **Corrected 2026-12-12:** this figure was wrong. It omitted the ×20 seeds × 2 levels multiplier and used an unmeasured cost. See `EXPERIMENT_005_COMPUTE_BUDGET.md` §1: ≈ 1.0 CPU-h for G2 measured, 6 CPU-h cap for the whole experiment.

### G3. Assay sensitivity: can a learner that is *told the answer* succeed within the same budget?

**HYPOTHESIS.** With the 001B schedule (1500 Task A trials), the frozen evaluation and the same exploration noise, an online learner that updates only the network's own weights and uses the **correct target** (a supervised positive control, not a local rule) reaches ≥ 0.9.

**TEST.** A supervised delta rule on output-neuron dendritic weights, driven by target-vs-choice error. Run at σ_train ∈ {0, 0.1} (see G4). Identical seeds, trial sequences and noise streams to the rule arms.

**PASS.** Mean ≥ 0.9 on ≥ 15/20 seeds at σ_train = 0.1.

**FAIL meaning:**
- If G2 passes but G3 fails, the budget, noise level or credit path makes learning undetectable. The rule comparison would be uninterpretable, exactly as in 001B. **Do not run G5.**
- If G3 passes only at σ_train = 0, exploration noise is the obstacle. Record it and go to G4.

### G4. σ_train characterisation (the noise the user asked to investigate first)

**Fact.** σ_train (ξ, training only) is the model's only noise source (assumptions doc §3). Sweeping it is a parameter sweep, not a model change.

**TEST.** Untrained network, σ_train ∈ {0, 0.03, 0.1, 0.3}.

**METRICS:**
1. Mutual information between cue and *training-time* choice: the cue-dependence of the choices the reward is assigned to.
2. Reward rate.
3. Per-step output-rate noise SD versus the cue term max|C| (derivations §6).

**PURPOSE.** Measure the noise/credit tension (derivations §7). Choose the σ_train values that G3 and G5 must include.

**No pass/fail.** Descriptive; it sets the grid.

**Chance controls (required in G3 and G5):**
- fixed network (η = 0);
- shuffled-reward three-factor arm (R permuted across trials).

Both must be within 5 pp of 0.25. Otherwise the assay is leaking.

## 2. The rule comparison: run only if G1–G3 pass

### G5. Causal vs v03 orientation under identical conditions

The user requires:
- identical seeds, initial weights, trial sequences, noise streams and reward definition;
- η and σ_train grids pre-registered and identical for both orientations;
- tuning on dev seeds only;
- the configurable `orientation` parameter (already implemented).

**Arms:**
- fixed (η = 0);
- shuffled reward;
- causal three-factor;
- v03 three-factor;
- supervised positive control from G3.

**PRIMARY CONTRASTS** (paired by seed, Holm-corrected bootstrap, 20 confirmatory seeds):
- P1: causal − fixed ≥ 5 pp.
- P1′: v03 − fixed ≥ 5 pp.
- P2: causal vs v03, two-sided, reported in both directions.

**Proved constraint on interpreting G5** (derivations §3a): with A₊ = A₋, the v03 rule is *exactly* the causal rule trained on R̄ − R. The two arms are therefore a **reward-sign comparison**.

**Pre-registered one-sided prediction:** if causal learns (P1 passes), v03 is pushed toward or below chance (v03 − fixed ≤ 0). Test this alongside P2.

**DECISIONS:**

| Result | Decision |
|---|---|
| P1 passes | Local three-factor learning demonstrated for this task (with a global teaching signal; never call it "local learning" without that qualifier) |
| P1 and P1′ both fail while G2 and G3 passed | **KILL this rule form for this task.** The assay is valid and the rule cannot use it. |
| v03 − causal > 0 significantly | Under causal pairing, the eligibility is anti-aligned with the reward gradient in this network. Reverse D4: v03, the negated-modulator convention, becomes the working candidate. |
| Both above fixed, P2 null | **Predicted not to happen** (to first order, the two arms climb opposite reward gradients). Treat it as an alarm: check the shuffled-reward control, reward leakage and clip saturation before believing it. |

**Budget.** At most 2× the CPU time of 001B. **No scaling runs until P1 passes** (user rule; Experiment 003 already rejected scaling for this model).

## 3. Targeted hypotheses from the v0.5 analysis (cheap diagnostics; each needs pre-registration)

| ID | Hypothesis | Cheapest test | Abandon the hypothesis if |
|---|---|---|---|
| F6 | Zero-lag cancellation (derivations §3 consequence 2, §4) removes most of the timing term on the direct cue→output path | Decompose e[K−1] in real 001B-condition trials into the rate term and the timing term (a λ_e-weighted analogue of the §3 identity, which is exact only for plain sums; it must be derived and verified before use) for cue synapses onto output neurons | timing term ≥ 50% of \|e\| on those synapses |
| F7 | The first-order "rate" term (derivations §3 consequence 4) biases weights independently of cue–response timing | Same decomposition. Compare the term's sign consistency across cues. | rate term < 10% of \|e\|, or not cue-invariant |
| F8 | The stale rest state (spec §8.3) affects pairwise-rule results | Pairwise arm with and without rest recomputation every 100 trials (proposal B1; a behavioural variant, so a new identity is required) | accuracy and Δw identical within CI |
| F9 | Learned weights keep a unique, stable rest | Repeat `scripts/v05_rest_state.py` on post-training weights | a second fixed point, or ρ ≥ 1, on any seed (that would be a finding against stability, not a bug) |
| F10 | Retention is limited by attenuation at cue offset, not by noise alone | Already measured descriptively in 004. No new test until the gate passes. | — |

## 4. Global kill conditions (stated in advance)
1. **G2 fails:** the current architecture cannot express a 4-way delayed association with its own decision rule. Report that, and do not add subsystems to compensate. Any redesign is a new model identity with its own falsification protocol.
2. **G2 and G3 pass but G5 P1 and P1′ fail:** the scalar-reward three-factor rule (both orientations) is killed for this task.
3. **Only scaling would rescue it:** not admissible. Experiment 003 rejected scaling, and the user's rule forbids substituting neuron count for understanding.

## 5. What would *not* count as evidence (no fake progress)
- Tests passing, the code running, or plots looking plausible.
- External-readout decodability (Experiment 002). It shows information is present, not that the network uses it.
- Weight change (Δw > 0) without an accuracy change.
- Above-chance accuracy that is not significantly above the shuffled-reward control.
