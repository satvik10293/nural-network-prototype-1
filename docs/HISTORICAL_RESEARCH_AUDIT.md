# Historical Research Audit — `satvik10293/topsecrete`

Audit date: 2026-12-11. Scope: everything in `topsecrete` (1 branch `main`, no tags, 111 commits, 2026-10-04 → 2026-10-08, 5,042 tracked files, HEAD `7ec35b9`).
`topsecrete` was **not modified**. Working tree verified clean after the audit.

Labels: **RESULT** = number recorded in the repo's own result files (I read it; I did not re-run it unless stated). **VERIFIED-BY-ME** = I re-ran or re-computed it. **FACT** = checkable in source/git. **OPINION** = my interpretation. **UNKNOWN** = not established.

---

## 0. What I did and did not verify

| Check | Outcome |
|---|---|
| Full git history read (111 commits), authorship, file lifecycle | FACT. All commits on `main`. 3 identities: 29 `dileeprao boinapalli`, 82 `satvik10293` (two noreply IDs). |
| V1 frozen-hash manifest (`research_v2/v1_frozen_hashes.json`) vs files at HEAD | **VERIFIED-BY-ME**: 58 files checked, 0 mismatches. V1 evidence is intact. |
| Trial 001 re-run (scratch copy, isolated venv, repo untouched) | **VERIFIED-BY-ME**: every headline number and the confusion matrix reproduce exactly (36.0% → 81.33%, baseline 57.0%, 865 pruned, PASS). |
| Diagnostics on the Trial 001 network (below, §3.1) | **VERIFIED-BY-ME**. Small read-only measurements, no change to repo code. |
| All other results (V1 suite, V2, mass search, Phase 1, engine, E3–E5) | **RESULT as recorded, not re-executed.** ~4,800 of the 5,042 files are per-seed/per-run JSON; I read the reports, summaries, protocols and source, not every run file. |
| The spec "NEUROGENESIS v0.2" | **Not in this repo or its history.** Searches for `neurogenesis`, `dendrit`, `STDP`, `v0.2` hit only a V1 sentence saying growth "is not neurogenesis". Comparisons in §9 use the 13-item list from your prompt, not the spec text. |
| Original ChatGPT-era code | **Not recoverable here.** The first commit (`dd8cf0c`) already says "preserve Trial 001". `experiment/neural_router.py` never existed in this git history; the actual files are `research/trial_001_historical/{neural_router.py,run_experiment.py}`. "Preserved byte-for-byte" can be checked only for reproducibility, not against an earlier version. |

---

## 1. Timeline (what was actually done)

| Date | Commits | Program | Decision recorded |
|---|---|---|---|
| Oct 4 | dd8cf0c–990f428 | Trial 001 preserved → V1 falsification suite (19 fixed trials, 10 seeds) → V2 dual-memory | V1 **STOP**; V2 **STOP** |
| Oct 4 | 19f4ecd–dd3414b | Mass architecture search (520 configs, 26 families, 520→50→10→3) | **NO ARCHITECTURE FOUND** |
| Oct 5 | b3aaa9b–5291734 | Phase 1 adaptive-memory tournament (600 configs, 30 families, 80 tests) | **NO ARCHITECTURE FOUND** |
| Oct 5–6 | 5691f99–5d207f0 | Autonomous research engine, 16 generations; a second concurrent engine joined at fab81b0 | Mixed; see §6.5 |
| Oct 7 | 3281d91–f32a53a | "Digital nervous system" dashboard + causal-learning falsification | PARTIAL EVIDENCE |
| Oct 8 | 78277ad–7ec35b9 | Experiments 3, 4, 5 (learned trust; open world; reversible memory) | E3/E5 "mechanism works, complexity not justified"; E4 PARTIAL |

Pattern worth stating plainly (OPINION): after Trial 001 the project stopped being about neurons. By the mass search it was a memory/adaptation benchmark program, and the winners were trees, key-value archives and event logs.

---

## 2. Existing architectures

### 2.1 Trial 001 / V1 "NeuralRouter" (`research/trial_001_historical/`, derived copy `research/common/neural_router.py`)
- Task: route a request (6 features in [0,1]) to `DIRECT_SKILL / LOCAL_MODEL / CLOUD_MODEL`. Labels come from a **hand-written threshold rule** (`make_data` / `policy`). FACT.
- 528 "neurons" = 13 input + 512 hidden + 3 output. Input = `[x, 1−x, 1]`.
- Each hidden unit has 6 randomly chosen input synapses (4,608 total synapses with 1,536 hidden→output edges).
- No recurrence, no dendrites, no spikes, no per-neuron state beyond a fixed threshold.

### 2.2 V2 "DualMemoryRouter" (`research_v2/architecture/`)
- Fixed encoder, 128 features (bias + 6 raw + 48 sigmoid axis units + random 2–3-way sigmoid products), `/√128`. **Not learned.**
- One linear softmax readout with two weight copies per edge (fast, slow), a 300-slot class-quota episodic replay buffer, importance damping, per-class norm caps, pruning.
- "Neurons" here are fixed feature units. The only plastic parameters are readout weights.

### 2.3 Mass-search families (`research_mass_search/engine/architectures.py`)
26 candidate families + 9 baseline families, including `eligibility_trace`, `reward_modulated`, `synaptic_intelligence`, `ewc`, `reservoir`, `sparse_recurrent`, `dynamic_sparse`, `prune_regrow`, `fast_weights`, `dual_memory`, `episodic_knn`, `adaptive_tree_memory`, `learned_encoder_memory`.

### 2.4 Phase 1 memory systems (`brain_phase1/`)
Key-value/consolidation/verifier systems (stable core + adaptive overlay + provenance + replay). Memory benchmark, not neural-unit research.

### 2.5 Research engine (`neural_research_engine/`)
Generation loop with sealed holdouts, falsifier, novelty checker, research graph. Winning family `trust_archive` is a trust-weighted key-value archive. Non-neural.

### 2.6 Dashboards / E3–E5
Stdlib-Python symbolic simulations (reflex router, bounded working memory, confidence/source-aware memory). The dashboards visualise measured state; they are not neural models. E5's candidate is "exact contextual current belief + append-only episodic history".

---

## 3. Existing mathematical mechanisms (from the code, not the prose)

### 3.1 Trial 001 / V1 neuron
```
a_in   = [x, 1−x, 1]                         (13)
u_j    = Σ_{i∈S_j} w_ji · a_i                |S_j| = 6, random, fixed
h_j    = max(0, u_j − θ_j) / √512            θ_j ~ U(0.2, 1.2), set once, never updated
z_k    = Σ_j v_jk · h_j                      v ~ N(0, 0.005)
p      = softmax(z)
```
Learning (per example, online, 1 pass):
```
Δw_ji = 5e-5 · a_i · h_j                     "Hebbian", input→hidden only
Δv_jk = 1.0  · (y_k − p_k) · h_j             softmax delta rule on the readout
```
Pruning every 100 steps: delete edge if `|w| < 0.025` and `usage < 3` (usage = coactivation count).
Growth (V1 suite only): every 100 steps restore a random 5% of missing **output** edges.

**VERIFIED-BY-ME diagnostics (Trial 001, seed 17):**
- Input→hidden: mean |w₀| = 0.360, mean |Δw| after 1000 steps = 4.3e-4 (**0.12% of weight scale**). The hidden layer is effectively a **fixed random ReLU feature map**.
- Hidden→output: mean |Δw| = 0.204 vs init 0.004 (51×). All learning is in the readout.
- 220 of 512 hidden units (43%) never fire on any of 300 test inputs.
- The step-100 prune removed 865 edges: **792 output edges, 73 input edges**: overwhelmingly edges of units that never fire. A 0.0 pp drop is therefore expected, not evidence of intelligent pruning.
- Thresholds are written only at init; no code path adapts them.

Interpretation (OPINION, strongly supported by the above): V1 = random-feature model (extreme-learning-machine style) with a logistic readout, plus cosmetic Hebbian/pruning/usage code. The label "neural router" overstates what adapts.

### 3.2 V2
```
φ(x) ∈ R^128 (fixed)
z   = (W_slow + α·W_fast)ᵀ φ,  α = 1
g   = φ ⊗ (onehot(y) − softmax(z))
W_fast ← 0.999·W_fast + 1.0·g          (replay: 0.1·g)
W_slow ← 1.0·W_slow   + 0.05·g / (1 + 20·importance)
importance ← 0.995·importance + 0.005·g²
column-wise ‖W‖ cap 12;  replay every 25 steps, batch 24;  prune |W|<.005 & usage-freq<.02 (every 500 after 1000)
```
Slow weights **do not decay** (`slow_decay = 1.0`), so "slow memory" is an undecayed small-LR accumulator; there is no transfer rule from fast to slow except shared gradient.

### 3.3 Mass-search `eligibility_trace` family (only place a trace appears)
```
E ← d·E + h ⊗ (onehot(action) − p);   ΔW ∝ reward · E · mask
```
Trace on **readout** weights, scalar reward times trace. Screened with 20 configs, mean stage-1 balanced 0.412 (worst of all families), eliminated at stage 1. I did not audit whether the implementation is faithful, so "eligibility traces failed" is **not** established; "this implementation did poorly in a screen" is.

### 3.4 Credit assignment
No hidden-layer credit assignment exists anywhere. The output delta rule is local (pre-activity × label error) but it requires the **full correct-action label** (the code and report say so explicitly: "supervised corrective feedback, not scalar-reward discovery"). No backprop, but also no learning of hidden representations.

---

## 4. Implemented learning rules

| Rule | Where | Needs | Hidden-layer effect |
|---|---|---|---|
| Softmax delta rule (readout) | V1, V2, mass-search | Full label | None |
| Tiny Hebbian (5e-5) | V1 | Local pre/post | ~0 (see §3.1) |
| Fast/slow weight pair + replay | V2, mass-search `dual_replay`, `replay_*` | Label + buffer | None (encoder fixed) |
| Importance damping (EMA g²) | V2 | Label | None |
| Eligibility trace × reward | mass-search only, stage-1 screen | Reward | None |
| Usage-based pruning / random-edge growth | V1, V2 | Counters | Structure only |
| EWC, synaptic intelligence, fast weights, reservoir | mass-search screens | Label | Not substantiated |
| **STDP, spike timing, three-factor with dendritic/local error, adaptive threshold, adaptive inhibition, per-neuron memory** | **Not implemented anywhere** | | |

---

## 5. Experimental results (recorded)

### 5.1 Trial 001 (seed 17, 1,000 train / 300 test) — RESULT, reproduced
- Accuracy 36.0% → 81.3%; hand rule baseline 57.0%.
- Test class counts 16 / 101 / 183. Recall: DIRECT 0/16 = **0%**, LOCAL 62.4%, CLOUD 98.9%. Balanced accuracy **53.8%**.
- Unpruned paired control: identical accuracy. Latency 0.036 ms.
- Gate (post−pre ≥ 0.10, acc ≥ 0.80, pruned > 0, drop ≤ 3pp) → **PASS / CONTINUE TESTING**.
- OPINION: the gate had no per-class criterion, the baseline was deliberately partial, and no strong baseline (tree) was run. The PASS was a product of gate design. To the project's credit, the next step (V1 suite) was built to falsify exactly this.

### 5.2 V1 falsification suite (19 fixed trials, 10 seeds) — decision **STOP**
- 4 passed (noise, pruning, extra_generalization, extra_pruning_recovery); 15 failed.
- Neural balanced accuracy 82.6% (sd 1.68pp, range 80.0–84.7) vs decision tree **99.0%**; paired difference −16.38pp, CI [−17.54, −15.21].
- Ablations (full − ablated, pp, paired 95% CI): no_reward **+46.9** [41.2, 52.5]; fixed_synapses +47.0; **no_hebbian −0.011 [−0.036, 0.014]**; no_pruning +0.011 [−0.014, 0.036]; no_usage +0.40 [0.245, 0.555]; after-drift no_plasticity_after_initial +14.7.
- Concept drift: neural 94.9% vs online logistic 94.7% vs tree 87.5%. Neural overlearning attack (5,000 cloud-only): 33.3% (collapse). Forgetting up to 13.9pp. 5,000- vs 500-neuron gain: fail. Growth benefit 0.00pp.
- Report defect: the "strongest evidence for" paragraph contains unrendered template text (`{100*pruning[-1]['state_reduction']:.1f}%`), so that sentence was never filled in.

### 5.3 V2 (6 frozen global gates) — decision **STOP**, 5 of 6 fail
- Static balanced 88.6% (V1 82.6%, tree 99.0%, MLP 96.6%). LOCAL recall 73.9%.
- Drift 96.4% vs online logistic 94.7% (+1.72pp, CI [1.13, 2.31]); frozen adaptation gate (≤0.8× samples or ≥5pp) **failed**.
- Max forgetting **23.2pp** (V1 13.9): regression. Overlearning: 68.1% (V1 33.3%) but LOCAL recall collapses to 9.1%.
- Passed: stability gate only. Compression: natural pruning removed 1.5% of state; gate failed.
- Ablations (pp): slow memory +4.04 retention; fast memory +3.64 static; replay +3.36 retention; consolidation +2.81; **homeostasis −1.43 (favours removal)**; importance +0.03 (null); pruning −0.09 (null).
- Replay-control caveat (recorded by the authors): V2 vs replay-logistic differences confound encoder with dual timescales.

### 5.4 Mass architecture search — **NO ARCHITECTURE FOUND**
- 520 sampled (519 unique), 1,280 runs, 36 seeds. Best finalist `C0234` `adaptive_tree_memory`: holdout balanced 96.87%, max forgetting **42.0pp**, 6/10 gates. Best control `B_TREE`: 98.89%, forgetting 2.11pp.
- Families eliminated at stage 1 include `eligibility_trace`, `reward_modulated`, `synaptic_intelligence`, `ewc`, `reservoir`, `sparse_recurrent`, `fast_weights`, `dual_memory`, `sparse_feedforward`.
- Mechanism removals: memory −17.7pp; drift_reset ≈0 balanced but −51.7pp recovery; one replay removal is explicitly confounded with the shared buffer.
- Header trap: the README/report say "RESEARCH PROGRAM STATUS: GO". The report states this is "by user instruction". It is a program label, not evidence.

### 5.5 Phase 1 memory tournament — **NO ARCHITECTURE FOUND**
- 600 configs, 30 families, 1,300 valid + 311 invalidated runs; 80 tests.
- Best simple control `B_FREQUENCY` (validation memory accuracy 100%).
- Finalists `P0318/P0085` (consolidation_verifier): **0% on reversal (X→Y→X) on all ten holdout seeds**, noise 55.6%; `P0263` (forgetting_threshold): total forgetting.
- Verifier removal −50pp recovery; consolidation removal −11.1pp accuracy/+100pp forgetting; slow-component removal changed nothing measurable.

### 5.6 Research engine (16 generations, 46 architecture experiments, 369 configs, 1,596 runs)
- Gens 1–7: `change_point_archive` held 1.000 holdouts, but its controls were last-value/majority only; promotion labels for Gens 1–2 were self-invalidated; an independent concurrent line showed a **versioned event log scores 1.000 and matches every finalist** → "NO ARCHITECTURE PROMOTED". Same audit: 120 nominal design fingerprints = **21 executable behaviors**.
- Gens 10–16: `trust_archive` 1.000 holdouts, 100% poison resistance, 31,034 B vs 1,893,547 B for the event log. Current status says `REPLICATED`. The journal itself calls Gen 10 only "PROMISING" until full replication.
- UNKNOWN (not audited by me): whether the Gen 11–16 matched-baseline cohorts are sufficient to count that as a real advantage. Note a saturated 1.000 holdout cannot discriminate; the only visible advantage is state size, and the winner is a key-value store, not a neural substrate.

### 5.7 Dashboard line (RESULT)
- **Causal falsification** (7 conditions × 10 seeds): full 96.5% vs flat baseline **98.2%** (−1.67pp); learning vs no-learning +79.8pp; frozen 75.7%; `no_reflex` = full. Verdict PARTIAL EVIDENCE; baseline-advantage gate failed.
- **E3** (WORLD_C, 20 seeds): full accuracy 83.7%; best simple `last_value`; learned-trust effect −1.6pp, generalization advantage −3.1pp; reversal 62.2%, retention 92.2%. Gates: context ✓, unseen keys ✓, unseen values ✓, source ✗, retention ✗, reversal ✗, baseline ✗. Verdict "MECHANISMS WORK, COMPLEXITY NOT JUSTIFIED". Unresolved: the "unseen values ✓" gate coexists with 26.9% unseen-value accuracy; I did not read the gate code to reconcile it.
- **E4** (WORLD_F, 30 seeds): best simple `bayesian`; paired difference −0.16pp CI [−0.41, +0.08]; only `episodic` and `plasticity` mechanisms flagged as working; verdict PARTIAL EVIDENCE.
- **E5** (WORLD_I, 30 seeds, 10,000 facts): all 9 gates ✓; paired difference vs best baseline (`episodic_recency`) **0.0, CI [0, 0]**; the candidate is exact belief + append-only history. Verdict "MECHANISM WORKS, COMPLEXITY NOT JUSTIFIED".

---

## 6. Failed hypotheses (do not describe these as open)

1. *A sparse threshold network with Hebbian plasticity and pruning beats simple routers.* Failed (tree 99.0% vs 82.6%).
2. *Hebbian input plasticity contributes.* Null, and by arithmetic: the update is ~0.1% of weight scale. This falsifies **this implementation at lr 5e-5**, not Hebbian learning.
3. *Usage-based pruning gives safe compression.* "Safe to 50%" is an artifact of 43% dead units; V2 natural pruning gave 1.5% state reduction; compression gate failed.
4. *Structural growth helps.* 0.00pp. (And it was random readout-edge restoration, not neurogenesis.)
5. *Scale helps.* Fail.
6. *Fast/slow weight memory + replay passes global gates.* Fail 5/6 (components helped, whole did not).
7. *Mass search finds an adaptive substrate.* None; a retained-data tree dominated.
8. *Immutable slow consolidation supports reversal.* Failed on all 10 holdout seeds.
9. *Learned source trust beats simple baselines.* E3 negative (−1.6pp); E4 ≈0.
10. *Change-point archive is a promoted architecture.* Invalidated by the event-log control.
11. *Homeostatic norm caps improve overlearning resistance.* V2: favours removal.

---

## 7. What worked / failed / was never properly tested

**Worked (with evidence):**
- Supervised online readout update (necessary: +47pp vs no reward/fixed). A logistic regression doing logistic-regression things; online logistic matches it on drift.
- Slow weights and replay as continual-learning aids on a fixed encoder (+3 to +4pp retention; large overlearning effects).
- Verification/provenance for correction and poisoning recovery (Phase 1: −50pp recovery when removed).
- Explicit versioned/contextual memory for reversal (E5; but equals a trivial baseline).
- Process: frozen protocols, sealed holdouts, paired-seed CIs, invalidated-run archiving, matched controls.

**Failed:** §6.

**Never properly tested (unknown, not negative):**
- Any hidden-layer learning at meaningful strength (STDP, local-error, three-factor, dendritic).
- Per-neuron fast/slow state, adaptive thresholds, adaptive inhibition, dendritic branches: **never implemented**.
- Eligibility-trace and reward-modulated learning beyond a 20-config readout-only screen with an unaudited implementation.
- Temporal sequence tasks: every task is static classification or key-value streams. Nothing tests history-dependent computation on a temporal signal.
- Real (non-synthetic) data; compute-matched comparisons (explicitly disclaimed in V1 README).
- Representation learning: the encoder is fixed in V1 and V2; `learned_encoder_memory` exists only as a mass-search family.

---

## 8. Unresolved problems
1. Does anything in this lineage learn representations? Currently no (VERIFIED for V1; by design for V2).
2. The benchmark favours trees by construction: labels are axis-aligned thresholds, the native form of a decision tree. Any static-routing comparison on this generator is uninformative about neurons. (OPINION, strongly supported.)
3. Memory benchmarks saturate: a versioned event log scores 1.000, so these benchmarks cannot separate designs on accuracy.
4. LOCAL_MODEL class is consistently the weakest (62–74% recall; 9.1% after attack). Never explained.
5. V2 regressions: max forgetting rose from 13.9 to 23.2pp.
6. E3 gate/metric inconsistency (§5.7).
7. Pre-repo history and the original ChatGPT design reasoning are missing.

---

## 9. Differences from NEUROGENESIS v0.2

Compared against the **13 items in your Phase 1 prompt** (spec text unavailable).

| NEUROGENESIS item | In `topsecrete`? | Notes |
|---|---|---|
| 1 Individually adaptive neurons | **No** | All neurons share one global rule; the only per-unit adaptive quantity is edge weights on the readout. |
| 2 Six components (dendrites, integration, activation, inhibition, state, axon) | **Partial** | Integration + activation exist (weighted sum + shifted ReLU). Dendrites, inhibition, per-neuron state: absent. Axon ≈ fixed fan-out. |
| 3 Fast/slow internal memory | **Different** | Exists in V2 as per-synapse fast/slow readout weights, not neuron-internal state. |
| 4 Adaptive thresholds | **No** | θ fixed at init. |
| 5 Adaptive inhibition | **No** | No inhibitory path. V2 norm cap is a weight bound, not inhibition. |
| 6 Local synaptic learning | **Partial** | Readout delta rule is local given a **full label**; hidden synapses effectively static. |
| 7 Hebbian & STDP | Hebbian: **nominal, ineffective**. STDP: **absent** | |
| 8 Eligibility traces + reward modulation | **Screen only** | Readout-only family eliminated at stage 1; implementation unaudited. |
| 9 Cooperation/competition | **No** | No lateral interaction. |
| 10 Emergent specialization | **Never measured** | Hidden units are random and fixed; 43% dead. |
| 11 Collective memory | **Different** | Replay buffer and key-value stores are external memory, not distributed state. |
| 12 Network-level feedback / credit assignment | **No** | Output error only; no hidden credit assignment. |
| 13 Optional structural adaptation | **Superficial** | Edge deletion; random readout-edge restoration. No neurons are created. |

OPINION: NEUROGENESIS v0.2 is **not** a continuation of V1/V2 in mechanism. It is a new hypothesis family. What it inherits is the **evidence-burden precedent**: in this repo every bio-flavoured addition contributed ~0 or was dominated by a trivial baseline.

---

## 10. Reusable components
- **Protocol machinery**: frozen config before run, sealed holdouts, manifest hashing (`v1_frozen_hashes.json`, `experiment{3,4,5}_manifest.json`), invalidated-run archives, paired-seed CI reporting, ablation switches.
- `research/common/{data,baselines,metrics}.py`: synthetic router generator, tree/logistic/MLP/online-logistic/rule baselines. Reuse the baselines; do **not** reuse the generator unmodified for neuron claims.
- `NeuralRouter` (V1) as the **"random feature + readout" control**: the honest floor that any adaptive-neuron claim must beat.
- V2 fast/slow readout + `EpisodicMemory` as the **"memory in weights" control** for fast/slow tests.
- Versioned event log / key-value control for any memory claim (the repo's best lesson).
- `neural_research_engine` novelty checker idea (nominal fingerprints vs executable behaviors: 120 → 21) and falsifier/checkpoint code.
- Dead-unit and weight-drift diagnostics from §3.1 (cheap and decisive).

---

## 11. Experiments that should not be repeated without modification
1. Trial 001 as designed (single seed, imbalanced classes, partial baseline). Keep as historical.
2. Any static routing comparison against trees on this generator.
3. Hebbian ablation at lr 5e-5 on a fixed random hidden layer (null by arithmetic).
4. "Safe pruning up to X%" on networks with large dead-unit fractions; report dead-unit counts first.
5. Random readout-edge growth.
6. Re-running mass-search/Phase 1 families with near-duplicate parameters.
7. Immutable-slow-consolidation reversal tests (known failure).
8. Any memory benchmark where a versioned event log scores 1.000, or whose controls are only last-value/majority.
9. Promotion decisions based on saturated holdouts.

---

## 12. Bottom line (OPINION)
1. The strongest conclusion in your own history is a negative one, and it was reached properly: **no neural substrate in this repo beat a decision tree on static routing, and the bio-inspired parts (Hebbian, pruning, growth, homeostasis, importance) were null.**
2. The wins came from supervised readout updates, replay, slow weights and explicit versioned memory, none of which are neuron-level mechanisms.
3. Nothing here tests the central NEUROGENESIS claim (adaptive per-neuron computation). That makes Experiment 001 genuinely new, and gives it the burden of beating both the random-feature control and the V2 fast/slow-weights control on **temporal** tasks where trees and event logs are not trivially optimal.
4. Before building: obtain the v0.2 spec. I have not seen it.
