# Experiment 003: Signal-to-noise scaling, then P1–P5 (DRAFT; NOT FROZEN, NOT RUN)

This document is a draft. Nothing in it is a result. It must be reviewed, completed and frozen in a commit before any confirmatory run.

## Why this experiment
Experiment 002 found three things:
- Task-A cue information is present in the 001B network's decision window (readout 1.000 at σ = 0).
- The network's argmax output cannot access it.
- It is destroyed by the exploration noise the learners used (readout 0.28 at σ = 0.1).

001B's P1–P5 therefore never had a fair test.

## Hypothesis H3
A change to signal scale, justified in advance, makes the cue linearly decodable **at the training noise level**. Once it does, the three-factor rule (C) beats fixed weights (A) by ≥ 5 pp.

**Kill criterion:** if Stage 1 passes and P1 still fails, kill this rule form for this task.

## Constraints (carried over)
- No change to plasticity equations.
- No increase in network size.
- No backpropagation.

Candidate changes are **ordered by how little they alter the model**:
1. **S1. Task side: cue amplitude and/or cue duration.** For example, cue on for the whole delay, or cue amplitude > 1. This changes the task only, not the model.
2. **S2. Exploration noise.** Lower σ_train below 0.1, with grid values {0.01, 0.03}. Trade-off: the three-factor rule needs noise for credit assignment.
3. **S3. Decision rule.** Respond from the output's go-window *change from its own resting rate* instead of the raw rate. This removes the fixed offsets that decide the argmax (Experiment 002, point 2). It changes the 001B response rule, so it must be justified and applied to all arms.
4. **S4. Model-side input gain.** Drop 1/√N_b for positive inputs (review item P8). This is an equation change, so it would require a v0.5 spec and researcher sign-off first.

## Stage 1: Selection on development seeds only (101–110; never test seeds)
- For each candidate (alone, then in combination, in the order above), run the frozen `exp002` readout pipeline at the candidate's σ_train.
- **Select the least invasive candidate** whose `all20` readout reaches **≥ 0.90 at σ_train** on dev seeds, with the shuffled control in [0.15, 0.35].
- If no candidate up to S3 passes: stop, and report that the task is infeasible for this network at the noise levels it can learn with. S4 then needs a separate decision.

## Stage 2: Freeze
- Commit the chosen change, the Stage 1 evidence and this protocol, then freeze.
- From that point, nothing may be tuned after seeing test results.

## Stage 3: Confirmatory run (fresh test seeds 301–320)
1. **Assay gate first:** the Experiment 002 readout at σ_train must be ≥ 0.90 on the test seeds. If it fails, the experiment stops at ITERATE, and no learning claim is made either way.
2. **Then rerun 001B's groups, baselines and primary contrasts unchanged:**
   - The η grid stays as in 001B, but tuning uses dev seeds only.
   - Contrasts P1–P5 keep their 001B thresholds, with Holm correction.
3. **Report all of:**
   - Experiment 002's readout trained on the same noisy trials: the upper bound for a linear readout.
   - The table bandit: the non-neural reference.
   - The 001B results: kept, not replaced.

## Still open before freezing
- Whether S3 counts as a change to "the original task". It needs the researcher's decision.
- The number of dev seeds and the exact S1 amplitude and duration grid.
- Whether P1–P5 thresholds stay at 5/5/5/3/5 pp. Proposal: keep them.
