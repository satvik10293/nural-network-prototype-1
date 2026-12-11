# Research Decisions: NEUROGENESIS

Append-only. Each entry: decision, reason, evidence status, what would reverse it.

## Made (2026-12-11)

| # | Decision | Reason | Reverse if |
|---|---|---|---|
| D1 | Build in `nural-network-prototype-1/neurogenesis/`; leave `topsecrete` untouched | `topsecrete` has no reusable neuron implementation (its V1 router is a random-feature readout; see `HISTORICAL_RESEARCH_AUDIT.md`); the user asked to preserve history | Researcher asks for consolidation |
| D2 | Synapse index (n, b, i); post terms use neuron r_n | v0.3 index `j` was ambiguous (P1) | A branch-local post signal is chosen deliberately |
| D3 | Neuron-to-neuron input uses r[k−1]; Jacobi update | Removes the algebraic loop (P6); defines synchronous semantics | – |
| D4 | Causal rule orientation is the primary rule; v0.3 orientation kept as arm C-v03 | v0.3 is anti-causal (P2); measuring both avoids a silent change | Researcher confirms anti-causal was intended **and** C-v03 ≥ C |
| D5 | A₊ = A₋ | Removes timing-independent drift (P3) | – |
| D6 | Modulator m = R − R̄, broadcast globally; **described as a global teaching signal** | m was undefined (P4); baseline subtraction is needed | Per-neuron modulators are specified |
| D7 | Add training-only exploration noise ξ to U, equal in all groups | No other source of reward-correlated variability (P5) | A noise-free variant learns equally (not tested in 001B) |
| D8 | Keep convex a_b = 1/B and 1/√N_b; equal N_b | Convexity is a valid normalisation; there is no evidence to change it | Branch-saturation test fails |
| D9 | β_f + β_s ≤ 4T; positive sign; fixed, not tuned | Guarantees a unique steady state; avoids a tuning advantage for memory groups | – |
| D10 | Initialise at rest / burn-in; b_s per configuration so the isolated r_rest = 0.1 | Zero init is inconsistent (P11); equal resting rate across variants | – |
| D11 | q_n separate from M_f | Memory ablation must not change the learning rule | – |
| D12 | 001B groups: factorial-style arms in which C has **no** soma memory | Resolves the "every group has dual memory" confound | – |
| D13 | Inhibition from 4 fixed inhibitory neurons (normalised, non-negative, no self-connections); identical in all 001B groups | User required inhibitory population effects; holding it constant prevents a confound | – |
| D14 | Pre-register 001B before running | Avoid moving criteria | – |

## Rejected

| Option | Why rejected |
|---|---|
| Learned a_b, β, T, biases | Unneeded capacity; would confound memory comparisons |
| Soft weight bounds | No evidence of saturation yet; add only if measured |
| Switching to 1/N_b normalisation | Not justified before the saturation test |
| BPTT RNN baseline in 001B | Requires an autograd framework or a hand-written BPTT; deferred; listed as a limitation |
| Calcium, structural plasticity, dynamic topology | Out of scope |

## Remaining uncertainties
- Whether anti-causal (v0.3) or causal orientation was intended.
- Whether any per-neuron (genuinely local) modulator is achievable.
- Hidden-unit credit assignment with a scalar reward at this scale.
- Whether slow memory is needed at all (see the final answer in the review).
- Literature citations are from memory and unverified (network access to publishers is blocked).

## Made (2026-12-11, v0.5 specification work; researcher decisions recorded verbatim in intent)

| # | Decision | Reason | Reverse if |
|---|---|---|---|
| D15 | All v0.5 deliverables go to `nural-network-prototype-1`, branch `claude/adoring-heisenberg-bi1jwe`. `topsecrete` stays untouched. No merge to `main`. | Researcher decision | Researcher asks |
| D16 | Version history: v0.3 = historical equations (verbatim, review §0.1); **v0.4-proposed = the implemented model as frozen in Experiments 001–004** (the file `MATHEMATICAL_MODEL_v0.4.md` is left unedited, including its known errors); v0.5 = implementation-aligned specification | Avoids a version-name collision with frozen results | — |
| D17 | v0.5 contains documentation corrections only (DOC1–DOC14). Any behavioural change needs a new model identity and new validation; proposals B1–B5 are recorded, not adopted. `MODEL_VERSION` stays "0.4-proposed". | Researcher rule: documentation corrections ≠ behaviour changes | — |
| D18 | Causal orientation = **working candidate, conditionally**. v03 is preserved, selectable and tested side by side. This does not claim causal is correct. **Note (proved after the decision, derivations §3a):** with A₊ = A₋, v03 is exactly causal with the reward modulator negated, so this decision fixes a reward-sign convention, and the requested comparison is a reward-sign comparison. | Researcher decision, based on the proved sign inversion of v03 | G5 shows v03 > causal significantly |
| D19 | No rule comparison is interpreted, and no scaling run, until the learning-assay gate (G1–G3 in `MATHEMATICAL_FALSIFICATION_PROTOCOL.md`) passes | 001B's instrument could not detect learning; Experiment 003 rejected scaling | — |
| D20 | The rest-state mismatch (0.082 vs 0.1) is explained (inhibition omitted from the b_s derivation), not tuned away. r_rest_target is redefined in the text as the isolated-neuron rest. | Researcher rule: investigate, do not adjust | Evidence that the operating point matters |

## Remaining uncertainties (update, v0.5)
- Orientation: the researcher confirmed causal as the working candidate, conditionally. **Which orientation learns is unresolved.**
- New: whether any weight setting makes the network's own decision correct (realisability, G2).
- New: network-rest uniqueness for dual-memory networks.
