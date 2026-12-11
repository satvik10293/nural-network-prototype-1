# v0.3 Mathematical Audit: Status Under v0.5

- **Authoritative v0.3 record:** `MATHEMATICAL_MODEL_v0.3_REVIEW.md` §0.1. These are the equations exactly as received. No v0.3 file has ever existed in either repository (Phase 1 inspection, 2026-12-11).
- **This file does not restate or modify v0.3.** It records what has happened to each v0.3 finding since then, and adds the findings the v0.5 work produced.

**Labels:**
- **RESOLVED-DOC**: the specification now defines it, and the code matches.
- **RESOLVED-BEHAVIOUR**: a behaviour was chosen and implemented in v0.4-proposed.
- **OPEN**: no resolution.
- **EVIDENCE**: an experiment bears on it.

## 1. Recovered equations compared with the v0.3 record

| Item | v0.3 §0.1 | Researcher's recovered version (Phase 1 message) | Note |
|---|---|---|---|
| Soma bias in U (B1) | `+ b_s` | `+ b_j` | b_j is v0.3's *branch* bias (A1). It does not belong in U. Treated as a transcription difference; v0.5 keeps b_s (soma) and c_{n,b} (branch). |
| Pair term (F3) | A₊ x q − A₋ p r | A₊·x·Q − A₋·P·r | **Identical.** This is the v03 (anti-causal) orientation. |
| Everything else | — | consistent | — |

## 2. Status of the v0.3 review findings

| ID | Finding (short) | Status in v0.5 | Where |
|---|---|---|---|
| P1 | index j ambiguous | RESOLVED-DOC: synapse (n, b, i) | spec §1 |
| P2 | F3 anti-causal | RESOLVED-BEHAVIOUR **conditionally**. Causal is the working candidate (user decision, 2026-12-11); v03 is kept and selectable. **New, proved:** with A₊ = A₋, v03 = causal with the modulator negated (R̄ − R), so the choice is a reward-sign convention. Neither is privileged until a valid assay exists. **Which one learns: OPEN.** | spec §6; derivations §3a; falsification G5 |
| P3 | A₊ ≠ A₋ drift | RESOLVED-BEHAVIOUR (A₊ = A₋). Refined: a non-timing first-order term remains in finite trials. | derivations §3, consequence 4 |
| P4 | m undefined | RESOLVED: m = R − R̄, global broadcast | spec §6 |
| P5 | no variability source | RESOLVED-BEHAVIOUR (training-only ξ). New: noise/credit tension. | derivations §7 |
| P6 | update order | RESOLVED: Jacobi, one-step recurrent delay; inhibition has two steps | spec §3, §5 |
| P7 | bistability for β > 4T | PROVED (single neuron); unenforced in code | stability §4 |
| P8 | 1/√N_b scaling | OPEN. Experiment 003 varied N_b with size; not isolated. | — |
| P9 | dendritic swing bounded by tanh(1/(2T)) | PROVED; unchanged | — |
| P10 | resting rate needs b_s | RESOLVED, but b_s sets the *isolated* rest; the network rests at about 0.082 | spec §8; derivations §2 |
| P11 | zero-init transient | RESOLVED (burn-in); residual 1.6e-5 (dual) | stability §3 |
| P12 | inhibition non-adaptive, external | Partly superseded: in the network, inhibition comes from an inhibitory population (g_I = 1). Still non-adaptive. | spec §5 |
| P13 | q vs M_f shared? | RESOLVED: separate | spec §6 |
| P14 | which parameters learn | RESOLVED: only w | spec §6 |
| P15 | one-step credit lag | RESOLVED-DOC and sharpened: δ at the decision step is never credited; the only update is at k = K−1 | spec §6 |
| P16 | sign of β | RESOLVED: positive, fixed | spec §4, §10 |

## 3. New findings from the v0.5 work (not in the v0.3 review)

| ID | Finding | Evidence level |
|---|---|---|
| N1 | Network-rest uniqueness does not follow from β ≤ 4T. Proved for 7/20 no-memory networks only; unresolved for dual. | PROVED / UNRESOLVED |
| N2 | The network rest (about 0.082) differs from r_rest_target (0.1) because the b_s derivation omits inhibition at rest | PROVED form, NUM values |
| N3 | Same-step x and r contribute nothing to δ (both orientations), and the fastest causal paths appear at zero lag in synapse variables | PROVED |
| N4 | The output decision is cue-invariant because cue-independent offsets exceed the cue term 12–21× | PROVED condition, NUM |
| N5 | The trial-start state is stale after learning (about 1e-3 for pairwise) | NUM |
| N6 | v0.4's written initial weights, inhibition and reset differ from the code; the code is what produced every result | inspection, DOC1–DOC14 |
| N7 | v03 three-factor ≡ causal three-factor with m → −m (pairwise: η → −η) | PROVED; trajectory-tested |
