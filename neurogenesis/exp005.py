"""Experiment 005: learning-assay gate (G1, G4, G2, G3, G5). Pre-registered in docs/EXPERIMENT_005_*.md.

Single source of truth for every pre-registered value: CONFIG below. The preregistration quotes it in a
machine-readable block and tests/test_exp005_protocol.py asserts that the two are identical.

Nothing in this module changes the model. It reuses the frozen v0.4-proposed implementation
(neuron.py, synapse.py, network.py, tasks.py, exp001b.network_config) and only adds:
  * a batched forward evaluator that calls the SAME model functions over a batch of weight settings
    (tested to equal Network.step / Learner.evaluate);
  * a trial loop for G3/G5 that is a copy of Learner.trial with two declared additions
    (random-target reward for the shuffled control; a supervised output-weight update for the positive control),
    tested to equal Learner.trial exactly when those additions are off.

The G2 optimiser is a DIAGNOSTIC EXISTENCE SEARCH (gradient-free CMA-ES). It is not a learning mechanism
and its results are never evidence that NEUROGENESIS learns.

Run (only after explicit researcher approval; every stage refuses without --approved). Order:
    pytest (G1)  ->  g4  ->  g2_planted  ->  g2  ->  g2_secondary  ->  g3_dev  ->  g3  ->  g5_dev  ->  g5
    python -m neurogenesis.exp005 <stage> --approved [--workers 4]
Timing only (no accuracies): python scripts/exp005_timing.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .exp001b import network_config
from .experiment_runner import RESULTS, ROOT, manifest, rng_for, save_json
from .network import Network
from .neuron import (NeuronState, activation, dendrites, integrate, sigmoid, update_inhibition,
                     update_traces)
from .synapse import PlasticityParams, PlasticityState, plasticity_step
from .tasks import GO_STEPS, N_CUES, TASK_A, phase_trials, trial_inputs

# =============================================================================================
# PRE-REGISTERED CONFIGURATION (single source of truth)
# =============================================================================================
CONFIG = {
    "experiment": "005",
    "model_version": "0.4-proposed",
    "spec": "docs/NEUROGENESIS_MATHEMATICAL_MODEL_v0.5.md",
    "task": {"name": "A", "context": 0, "mapping": [0, 1, 2, 3], "chance": 0.25},
    "memory_primary": "none",
    "memory_secondary": "dual",           # G4 and G2 only, descriptive
    "seeds_dev": [601, 602, 603, 604, 605],
    "seeds_confirm": list(range(701, 721)),
    "seeds_prior_used": [list(range(1, 21)), list(range(101, 106)), list(range(201, 221)),
                         list(range(401, 421)), list(range(501, 521)), [9001]],
    "streams": {"topology_and_w0": 0, "g4_noise": 20, "g2_restart_x0": 21, "trials": 22,
                "train_noise": 23, "random_target": 24, "planted_teacher": 25, "g4_shuffle": 26,
                "g2_cma_seed": 27},
    "streams_prior_used": [0, 1, 2, 3, 4, 50],
    "sigma_grid": [0.0, 0.03, 0.1, 0.3],
    "g4": {"reps_per_cell": 50, "delays": [2, 3, 4, 5, 6], "n_shuffles": 200},
    "g2": {
        "levels": {"a_output_only": 32, "b_all": 160},
        "train_delays": [2, 4, 6], "heldout_delays": [3, 5],
        "optimiser": "pycma CMA-ES", "cma_version": "4.6.0",
        "sigma0": 1.0, "bounds": [-2.0, 2.0], "popsize": "pycma default 4+floor(3 ln n)",
        "maxfevals_per_restart": 20000, "restarts": 3, "total_evals_per_job": 60000,
        "restart_x0": ["w0", "uniform_box", "uniform_box"],
        "budget_rule": "restarts run until maxfevals or a pycma default termination; evaluations left unused by early "
                       "termination are spent on additional uniform_box restarts until total_evals_per_job is reached",
        "train_fit_min": 0.9,
        "objective": "minimise -(n_correct_train + mean_margin_train / 7)",
        "selection": "lowest train objective across restarts; ties -> earliest restart; held-out never used",
        "evaluation_pipeline_primary": "frozen: reset to burn-in rest of INITIAL weights (as Learner.evaluate)",
        "evaluation_pipeline_secondary": "re-burn-in with selected weights (selected solution only)",
        "pass": {"heldout_acc_min": 0.9, "seeds_min": 15},
        "fail": {"heldout_acc_below": 0.5, "seeds_min": 15},
        "decision_level": "b_all",
        "planted": {"seeds": "seeds_dev", "max_teacher_draws": 2000, "success_heldout_agreement": 1.0,
                    "validity_min_successes": 4,
                    "teacher_choice": "among draws with cue-dependent labels at >=1 train and >=1 held-out delay, the "
                                      "draw maximising mean distinct choices per delay (delays 2-6); ties -> earliest"},
    },
    "learning": {
        "trials": 1500, "eval_every": 100, "eval_delays": [2, 3, 4, 5, 6],
        "tau_R": 50.0, "R_bar0": 0.25, "plasticity": {"A": 1.0, "tau_p": 3.0, "tau_q": 3.0, "tau_e": 8.0},
        "g3_eta_grid": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
        "g5_eta_grid": [0.0125, 0.05, 0.2, 0.8, 3.2],
        "g3_tie_break": "smaller eta",
        "g5_tie_break": "larger eta, then larger sigma",
        "pass": {"acc_min": 0.9, "seeds_min": 15},
        "control_rule": "leak iff the control's mean accuracy exceeds chance by >= g5_threshold AND its one-sided 95% "
                        "bootstrap lower bound > chance (significantly and materially above chance)",
        "g5_threshold": 0.05, "alpha": 0.05, "n_boot": 10000,
    },
    "compute_cap_cpu_hours": 6.0,
}
MODEL_FILES = ("neurogenesis/neuron.py", "neurogenesis/synapse.py", "neurogenesis/network.py",
               "neurogenesis/tasks.py", "neurogenesis/exp001b.py")
# sha256 (LF-normalised) of the model files at implementation commit f6bd820, unchanged since (tests check)
MODEL_SHA256 = {
    "neurogenesis/neuron.py": "d6d9b26838ad8bd3969c8815a04740c3bfc8976b0a65b8c508d44101feef4dab",
    "neurogenesis/synapse.py": "93dea284dcccd12da5c8154644eed649913866027aea20fd15184d5997c6c480",
    "neurogenesis/network.py": "0ca765a6bd782820fc42598241ee004ff765de7e80dc6d25a1004be9a125fa79",
    "neurogenesis/tasks.py": "0862f8120d2944090a79e53f5e9662ce6403cf9f342bf25a7f0f8b3ba0563e15",
    "neurogenesis/exp001b.py": "8becbefb30e02c6d41290130565193ad3fd5b1b795f49eb6ad03c21d62d8cf81",
}

# Files locked to the final preregistration commit (named in EXPERIMENT_005_PREREGISTRATION.md, "Lock commit").
# At run time each must be byte-identical to its blob in that commit, so CONFIG, decision rules, analysis plan,
# budget, the execution path and the whole G1 validation path cannot change after results are seen without the run
# refusing. Scope (evidence and exclusions: docs/EXPERIMENT_005_HARDENING.md section 2):
#   execution path   = every repository module imported by `python -m neurogenesis.exp005` (traced), and every
#                      module statically reachable from it through any import statement (tested);
#   G1 path          = every file `pytest tests` and scripts/v05_reference_check.py execute (traced), plus pytest.ini;
#   registered texts = analysis plan, compute budget, requirements, hardening baseline snapshot (the preregistration
#                      is text-checked separately).
LOCKED_FILES = MODEL_FILES + (
    # execution path
    "neurogenesis/__init__.py", "neurogenesis/exp005.py", "neurogenesis/exp005_telemetry.py",
    "neurogenesis/exp005_preflight.py", "neurogenesis/metrics.py", "neurogenesis/experiment_runner.py",
    # reachable from the execution path only through function-level imports (exp001b -> baselines;
    # experiment_runner.main -> exp001a, network_dynamics); locked so that every statically reachable module is
    "neurogenesis/baselines.py", "neurogenesis/exp001a.py", "neurogenesis/network_dynamics.py",
    # modules executed only by G1 tests
    "neurogenesis/exp002.py", "neurogenesis/exp003_scaling.py",
    "scripts/v05_reference_check.py", "scripts/v05_plasticity_sign.py", "scripts/v05_rest_state.py",
    "scripts/exp005_integrity_snapshot.py",
    # every test collected by G1, and its configuration
    "tests/test_exp001b.py", "tests/test_exp002.py", "tests/test_exp003_scaling.py", "tests/test_exp005_protocol.py",
    "tests/test_exp005_telemetry.py", "tests/test_exp005_hardening.py", "tests/test_network.py", "tests/test_neuron.py",
    "tests/test_synapse.py", "tests/test_v05_spec.py", "pytest.ini",
    # registered documents and dependencies
    "docs/EXPERIMENT_005_ANALYSIS_PLAN.md", "docs/EXPERIMENT_005_COMPUTE_BUDGET.md", "requirements.txt",
    # reference against which G1 checks that no scientific function changed (tests/test_exp005_hardening.py)
    "results/experiment_005/hardening_baseline_snapshot.json",
)
PREREG = ROOT / "docs" / "EXPERIMENT_005_PREREGISTRATION.md"

OUT = RESULTS / "experiment_005"
S = CONFIG["streams"]


def model_file_hashes() -> dict:
    return {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in MODEL_FILES}


def prereg_config_block() -> dict:
    import re
    m = re.search(r"<!-- CONFIG-BEGIN -->\s*```json\s*(.*?)```\s*<!-- CONFIG-END -->", PREREG.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1)) if m else {}


def prereg_lock_commit() -> str | None:
    import re
    m = re.search(r"Lock commit: `([0-9a-f]{40})`", PREREG.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def normalise_prereg(text: str) -> str:
    """The preregistration with its Lock commit line blanked and line endings normalised. The lock commit holds
    the document with `PENDING`; the next commit only writes the SHA into that line. Everything else must match."""
    import re
    return re.sub(r"Lock commit: `[^`]*`", "Lock commit: `X`", text.replace("\r\n", "\n"))


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _locked_blob_shas(sha: str) -> dict | None:
    """{path: git blob sha1} of the locked files in the lock commit (None if git or the commit is unavailable)."""
    import subprocess
    try:
        out = subprocess.run(["git", "ls-tree", "-r", "-z", sha, "--", *LOCKED_FILES], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode("utf-8", "surrogateescape")
    except Exception:
        return None
    blobs = {}
    for rec in filter(None, out.split("\0")):
        meta, path = rec.split("\t", 1)
        blobs[path] = meta.split()[2]
    return blobs


def check_lock() -> list[str]:
    """Problems that forbid execution (empty list = OK). Every locked file must exist and be byte-identical to its
    blob in the registered lock commit (not HEAD), so committed edits and line-ending changes are both detected."""
    import subprocess
    problems = []
    missing = [f for f in LOCKED_FILES if not (ROOT / f).is_file()]
    problems += [f"protected file missing: {f}" for f in missing]
    if not any(f in MODEL_FILES for f in missing) and model_file_hashes() != MODEL_SHA256:
        problems.append("model files differ from f6bd820")
    if not PREREG.is_file():
        return problems + ["preregistration missing: docs/EXPERIMENT_005_PREREGISTRATION.md"]
    if prereg_config_block() != json.loads(json.dumps(CONFIG)):
        problems.append("CONFIG differs from the preregistration block")
    sha = prereg_lock_commit()
    if sha is None:
        return problems + ["preregistration has no lock commit"]
    blobs = _locked_blob_shas(sha)
    if blobs is None:
        return problems + [f"cannot read lock commit {sha} (git unavailable or commit missing)"]
    for f in LOCKED_FILES:
        if f in missing:
            continue
        if f not in blobs:
            problems.append(f"protected file {f} is not part of lock commit {sha}")
            continue
        data = (ROOT / f).read_bytes()
        if _git_blob_sha1(data) != blobs[f]:
            if _git_blob_sha1(data.replace(b"\r\n", b"\n")) == blobs[f]:
                problems.append(f"protected file {f}: line endings differ from lock commit {sha} "
                                f"(CRLF; check out with core.autocrlf=false)")
            else:
                problems.append(f"protected file {f} differs from lock commit {sha}")
    r = subprocess.run(["git", "show", f"{sha}:docs/EXPERIMENT_005_PREREGISTRATION.md"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0 or normalise_prereg(r.stdout) != normalise_prereg(PREREG.read_text(encoding="utf-8")):
        problems.append(f"preregistration text differs from lock commit {sha} (beyond the Lock commit line)")
    return problems


def preflight() -> list[str]:
    """Everything that must hold before a stage may compute: the lock, the untracked-file / shadowing policy and
    the exact dependency versions and origins (neurogenesis/exp005_preflight.py)."""
    from . import exp005_preflight as P
    problems = check_lock()
    problems += P.untracked_problems(ROOT, frozenset(LOCKED_FILES))
    problems += P.dependency_problems({"cma": CONFIG["g2"]["cma_version"], "numpy": P.NUMPY_REQUIRED}, ROOT)
    problems += P.package_origin_problem(ROOT)
    return problems


def make_net(seed: int, memory: str) -> Network:
    """Identical construction to 001B: network_config(memory), rng_for(seed, 0)."""
    return Network(network_config(memory), rng_for(seed, S["topology_and_w0"]))


# =============================================================================================
# Batched forward evaluator (G2): the SAME model functions, vectorised over weight settings
# =============================================================================================
class BatchEval:
    """Noise-free, plasticity-free trials of Task A for a batch of weight settings.
    Every trial starts from net.rest_state (the burn-in rest of the network's INITIAL weights), exactly as
    Learner.evaluate does after learning has moved the weights (spec 7, 'stale rest')."""

    def __init__(self, net: Network, delays):
        self.net, self.p = net, net.cfg.neuron
        self.delays = list(delays)
        self.seqs = {d: np.stack([trial_inputs(c, TASK_A.context, d) for c in range(N_CUES)]) for d in self.delays}
        self.targets = np.array([TASK_A.target(c) for c in range(N_CUES)])
        self.denom = np.maximum(net.v.sum(axis=1), 1e-12)

    def sums(self, W: np.ndarray) -> np.ndarray:
        """W: (P, n, B, N_b) full weight settings. Returns go-window sums (P, n_delays*4, 4)."""
        net, p, rs = self.net, self.p, self.net.rest_state
        P = W.shape[0]
        out = []
        for d in self.delays:
            seq = self.seqs[d]                                        # (4, K, 6)
            shape = (P, N_CUES, net.cfg.n)
            r = np.broadcast_to(rs.r, shape).copy(); Mf = np.broadcast_to(rs.Mf, shape).copy()
            Ms = np.broadcast_to(rs.Ms, shape).copy(); I = np.broadcast_to(rs.I, shape).copy()
            Ssum = np.zeros((P, N_CUES, len(net.out)))
            K = seq.shape[1]
            for k in range(K):
                r_prev = r
                ext = np.broadcast_to(seq[:, k], (P, N_CUES, net.cfg.n_ext))
                source = np.concatenate([ext, r_prev], axis=-1)
                x = source[..., net.syn.source]                         # (P, 4, n, B, N_b)
                D = dendrites(W[:, None], x, p)
                U = integrate(D, Mf, Ms, I, p)
                r = activation(U, p)
                u_I = (r_prev[..., net.inh] @ net.v.T) / self.denom
                Mf, Ms = update_traces(Mf, Ms, r, p)
                I = update_inhibition(I, u_I, p)
                if k >= K - GO_STEPS:
                    Ssum += r[..., net.out]
            out.append(Ssum)
        return np.concatenate(out, axis=1)

    def target_vector(self) -> np.ndarray:
        return np.tile(self.targets, len(self.delays))


def margins(Ssum: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """S_target - max_{o != target} S_o, per candidate and trial (derivations 6)."""
    P, T, O = Ssum.shape
    st = Ssum[:, np.arange(T), targets]
    other = Ssum.copy()
    other[:, np.arange(T), targets] = -np.inf
    return st - other.max(axis=-1)


def objective(Ssum: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """-(n_correct + mean_margin/7). |margin| <= 3 (sums of 3 rates in [0,1]), so mean_margin/7 lies in
    (-3/7, 3/7) and never reverses an n_correct difference; within equal n_correct the order is that of the
    mean margin. The induced RANKING is identical for every divisor > 6, so CMA-ES (rank-based) is unaffected
    by the choice of 7. Correct := np.argmax == target (ties -> lowest index, as the frozen decision rule)."""
    correct = (Ssum.argmax(axis=-1) == targets).sum(axis=-1)
    return -(correct + margins(Ssum, targets).mean(axis=-1) / 7.0)


def accuracy(Ssum: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return (Ssum.argmax(axis=-1) == targets).mean(axis=-1)


# =============================================================================================
# G2: realisability (diagnostic existence search)
# =============================================================================================
def _expand(net: Network, w0: np.ndarray, X: np.ndarray, level: str) -> np.ndarray:
    W = np.broadcast_to(w0, (len(X),) + w0.shape).copy()
    if level == "a_output_only":
        W[:, net.out] = X.reshape(len(X), len(net.out), *w0.shape[1:])
    else:
        W[:] = X.reshape(W.shape)
    return np.clip(W, -net.cfg.w_max, net.cfg.w_max)          # no-op for BoundTransform output (asserted in tests)


def _x0(net: Network, w0: np.ndarray, level: str) -> np.ndarray:
    return (w0[net.out] if level == "a_output_only" else w0).ravel().copy()


def cma_search(net, w0, level, train_eval, targets_train, seed, restart, x0, maxfevals=None) -> dict:
    import cma
    g2 = CONFIG["g2"]
    maxfevals = g2["maxfevals_per_restart"] if maxfevals is None else maxfevals
    cma_seed = int(rng_for(seed, S["g2_cma_seed"], level == "b_all", restart).integers(1, 2 ** 31 - 1))
    es = cma.CMAEvolutionStrategy(x0, g2["sigma0"], {"bounds": g2["bounds"], "maxfevals": maxfevals,
                                                     "seed": cma_seed, "verbose": -9})
    curve = []
    while not es.stop():
        X = np.array(es.ask())
        f = objective(train_eval.sums(_expand(net, w0, X, level)), targets_train)
        es.tell(list(X), f.tolist())
        curve.append((int(es.countevals), float(es.result.fbest)))
    xb = np.asarray(es.result.xbest)
    return dict(restart=restart, cma_seed=cma_seed, x0_kind=("w0" if restart == 0 else "uniform_box"),
                maxfevals=int(maxfevals), xbest=xb.tolist(),
                fbest=float(es.result.fbest), evals=int(es.result.evaluations),
                stop={k: str(v) for k, v in es.stop().items()}, curve=curve[:: max(1, len(curve) // 200)])


def g2_job(args) -> dict:
    """One seed x memory x level. targets=None -> Task A; otherwise planted teacher labels (len 20)."""
    seed, memory, level, planted = args
    t0 = time.process_time()
    g2 = CONFIG["g2"]
    net = make_net(seed, memory)
    w0 = net.syn.weight.copy()
    tr, ho = BatchEval(net, g2["train_delays"]), BatchEval(net, g2["heldout_delays"])
    y_tr, y_ho = tr.target_vector(), ho.target_vector()
    teacher = None
    if planted:
        teacher = planted_teacher(net, w0, level, seed)
        if teacher is None:
            return dict(seed=seed, memory=memory, level=level, planted=True, constructible=False,
                        cpu_s=time.process_time() - t0)
        y_tr, y_ho = np.array(teacher["labels_train"]), np.array(teacher["labels_heldout"])
    base_tr = tr.sums(w0[None]); base_ho = ho.sums(w0[None])
    runs, used, restart = [], 0, 0
    n = g2["levels"][level]
    popsize = 4 + int(3 * math.log(n))
    while used < g2["total_evals_per_job"]:
        maxfe = min(g2["maxfevals_per_restart"], g2["total_evals_per_job"] - used)
        if restart >= g2["restarts"] and maxfe < popsize:
            break
        if restart == 0:
            x0 = _x0(net, w0, level)
        else:
            x0 = rng_for(seed, S["g2_restart_x0"], level == "b_all", restart).uniform(*g2["bounds"], n)
        res = cma_search(net, w0, level, tr, y_tr, seed, restart, x0, maxfe)
        used += res["evals"]
        restart += 1
        Wb = _expand(net, w0, np.array([res["xbest"]]), level)
        s_tr, s_ho = tr.sums(Wb), ho.sums(Wb)
        res.update(train_acc=float(accuracy(s_tr, y_tr)[0]), heldout_acc=float(accuracy(s_ho, y_ho)[0]),
                   train_margins=margins(s_tr, y_tr)[0].tolist(), heldout_margins=margins(s_ho, y_ho)[0].tolist())
        runs.append(res)
    sel = min(range(len(runs)), key=lambda i: (runs[i]["fbest"], i))   # train objective only
    return dict(seed=seed, memory=memory, level=level, planted=bool(planted), constructible=True,
                teacher=teacher, baseline=dict(train_acc=float(accuracy(base_tr, y_tr)[0]),
                                               heldout_acc=float(accuracy(base_ho, y_ho)[0]),
                                               heldout_margins=margins(base_ho, y_ho)[0].tolist()),
                runs=runs, n_restarts=len(runs), evals_used=int(used), selected=sel,
                heldout_acc=runs[sel]["heldout_acc"], train_acc=runs[sel]["train_acc"],
                cpu_s=time.process_time() - t0)


def planted_teacher(net, w0, level, seed):
    """Optimiser-validity check: random teacher weights in the box whose noise-free labels depend on the cue
    at >= 1 train delay AND >= 1 held-out delay. Returns labels or None if none in max_teacher_draws."""
    pc = CONFIG["g2"]["planted"]
    rng = rng_for(seed, S["planted_teacher"], level == "b_all")
    n = CONFIG["g2"]["levels"][level]
    tr, ho = BatchEval(net, CONFIG["g2"]["train_delays"]), BatchEval(net, CONFIG["g2"]["heldout_delays"])
    best = None
    for start in range(0, pc["max_teacher_draws"], 200):
        X = rng.uniform(*CONFIG["g2"]["bounds"], (200, n))
        W = _expand(net, w0, X, level)
        st, sh = tr.sums(W), ho.sums(W)
        lt, lh = st.argmax(-1), sh.argmax(-1)                          # (200, 12), (200, 8)
        for j in range(200):
            dist_t = [len(set(lt[j, 4 * i:4 * i + 4])) for i in range(3)]
            dist_h = [len(set(lh[j, 4 * i:4 * i + 4])) for i in range(2)]
            if max(dist_t) > 1 and max(dist_h) > 1:
                difficulty = float(np.mean(dist_t + dist_h))           # mean distinct choices per delay
                if best is None or difficulty > best["difficulty"]:
                    mt, mh = margins(st[j:j + 1], lt[j])[0], margins(sh[j:j + 1], lh[j])[0]
                    best = dict(draw=start + j, difficulty=difficulty, labels_train=lt[j].tolist(),
                                labels_heldout=lh[j].tolist(), teacher_min_margin=float(min(mt.min(), mh.min())),
                                teacher_mean_margin=float(np.mean(np.r_[mt, mh])))
    return best


def g2_secondary(seed, memory, level, xbest) -> dict:
    """Re-burn-in with the selected weights and re-evaluate held-out (descriptive)."""
    net = make_net(seed, memory)
    W = _expand(net, net.syn.weight.copy(), np.array([xbest]), level)[0]
    net.syn.weight[:] = W
    net.state = NeuronState.at_rest(net.cfg.n, net.cfg.neuron)
    net.rest_state = net.burn_in()
    ho = BatchEval(net, CONFIG["g2"]["heldout_delays"])
    return dict(seed=seed, memory=memory, level=level, heldout_acc_reburn=float(accuracy(ho.sums(W[None]), ho.target_vector())[0]))


# =============================================================================================
# G3 / G5: trial loop (copy of Learner.trial + declared additions)
# =============================================================================================
class Trainer:
    """arm: fixed | causal | v03 | shuffled (causal + random-target reward) | supervised | shuffled_supervised."""

    def __init__(self, seed: int, arm: str, eta: float, sigma: float, memory: str = "none"):
        lc = CONFIG["learning"]
        self.seed, self.arm, self.eta, self.sigma = seed, arm, eta, sigma
        self.net = make_net(seed, memory)
        self.w0 = self.net.syn.weight.copy()
        mode = "three_factor" if arm in ("causal", "v03", "shuffled") else "none"
        self.pp = PlasticityParams(mode=mode, orientation="v03" if arm == "v03" else "causal",
                                   eta=eta, **lc["plasticity"])
        self.pp.validate()
        self.R_bar = lc["R_bar0"]
        self.l_R = math.exp(-1 / lc["tau_R"])
        self.x_rest = self.net.syn.transmit(self.net.rest_source_vector())

    def trial(self, cue, delay, learn, noise_rng=None, aux_rng=None) -> int:
        net, pp, p = self.net, self.pp, self.net.cfg.neuron
        net.reset()
        pst = PlasticityState.at_rest(self.x_rest, net.rest_state.r)
        seq = trial_inputs(cue, TASK_A.context, delay)
        out_sum = np.zeros(len(net.out)); R = 0.0; R_mod = 0.0
        sup = learn and self.arm in ("supervised", "shuffled_supervised")
        G = np.zeros_like(net.syn.weight[net.out]) if sup else None
        rand_target = int(aux_rng.integers(N_CUES)) if aux_rng is not None else None
        for k, ext in enumerate(seq):
            noise = noise_rng.normal(0.0, self.sigma, net.cfg.n) if (learn and self.sigma > 0) else 0.0
            x, r = net.step(ext, noise)
            if k >= len(seq) - GO_STEPS:
                out_sum += r[net.out]
                if sup:   # exact d r_o[k] / d w_o (outputs project nowhere; beta = 0 for memory none)
                    D = dendrites(net.syn.weight[net.out], x[net.out], p)
                    g = (r[net.out] * (1 - r[net.out]) / p.T)[:, None] * (1 - D ** 2) / p.branches / math.sqrt(p.synapses_per_branch)
                    G += g[..., None] * x[net.out]
            m = 0.0
            if k == len(seq) - 1:
                choice = int(np.argmax(out_sum))
                R = float(choice == TASK_A.target(cue))
                if learn and pp.mode == "three_factor":
                    R_mod = float(choice == rand_target) if self.arm == "shuffled" else R
                    m = R_mod - self.R_bar
            if learn and pp.mode != "none":
                plasticity_step(net.syn, pst, x, r, m, pp)
        if learn and pp.mode == "three_factor":
            self.R_bar = self.l_R * self.R_bar + (1 - self.l_R) * R_mod
        if sup:
            t = rand_target if self.arm == "shuffled_supervised" else TASK_A.target(cue)
            err = np.eye(len(net.out))[t] - np.eye(len(net.out))[choice]
            net.syn.weight[net.out] += self.eta * err[:, None, None] * G
            net.syn.clip()
        return int(R)

    def evaluate(self) -> float:
        return float(np.mean([self.trial(c, d, False) for c in range(N_CUES)
                              for d in CONFIG["learning"]["eval_delays"]]))


def learning_job(args) -> dict:
    seed, arm, eta, sigma = args
    t0 = time.process_time()
    lc = CONFIG["learning"]
    T = Trainer(seed, arm, eta, sigma)
    specs = phase_trials(rng_for(seed, S["trials"]), lc["trials"])
    curve = [(0, T.evaluate())]
    for i, (c, d) in enumerate(specs):
        T.trial(int(c), int(d), True, rng_for(seed, S["train_noise"], i), rng_for(seed, S["random_target"], i))
        if (i + 1) % lc["eval_every"] == 0:
            curve.append((i + 1, T.evaluate()))
    w = T.net.syn.weight
    return dict(seed=seed, arm=arm, eta=eta, sigma=sigma, final_acc=curve[-1][1], curve=curve,
                dw_norm=float(np.linalg.norm(w - T.w0)), saturation=T.net.syn.saturation_fraction(),
                finite=bool(np.all(np.isfinite(w))), cpu_s=time.process_time() - t0)


# =============================================================================================
# G4: training-noise characterisation (descriptive; plasticity off)
# =============================================================================================
def entropy_bits(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_information(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> dict:
    """Plug-in MI (bits) and Miller-Madow corrected MI."""
    joint = np.zeros((na, nb))
    np.add.at(joint, (a, b), 1)
    N = len(a)
    ha, hb, hab = entropy_bits(joint.sum(1)), entropy_bits(joint.sum(0)), entropy_bits(joint.ravel())
    mm = lambda c: (np.count_nonzero(c) - 1) / (2 * N * math.log(2))
    return dict(plugin=ha + hb - hab,
                miller_madow=(ha + mm(joint.sum(1))) + (hb + mm(joint.sum(0))) - (hab + mm(joint.ravel())))


def g4_job(args) -> dict:
    seed, memory, si = args
    t0 = time.process_time()
    sigma = CONFIG["sigma_grid"][si]
    g4 = CONFIG["g4"]
    net = make_net(seed, memory)
    cells = [(c, d) for d in g4["delays"] for c in range(N_CUES)]
    reps = g4["reps_per_cell"] if sigma > 0 else 1
    rates = np.zeros((len(cells), reps, GO_STEPS, len(net.out)))
    for ci, (c, d) in enumerate(cells):
        for rep in range(reps):
            nr = rng_for(seed, S["g4_noise"], si, ci, rep)
            net.reset()
            seq = trial_inputs(c, TASK_A.context, d)
            for k, ext in enumerate(seq):
                noise = nr.normal(0.0, sigma, net.cfg.n) if sigma > 0 else 0.0
                _, r = net.step(ext, noise)
                if k >= len(seq) - GO_STEPS:
                    rates[ci, rep, k - (len(seq) - GO_STEPS)] = r[net.out]
    Ssum = rates.sum(axis=2)                                         # (cells, reps, 4)
    choice = Ssum.argmax(-1)
    cue = np.array([c for c, _ in cells])[:, None].repeat(reps, 1)
    target = np.array([TASK_A.target(c) for c, _ in cells])[:, None]
    mi = mutual_information(cue.ravel(), choice.ravel(), N_CUES, len(net.out))
    shr = rng_for(seed, S["g4_shuffle"], si)
    sh = [mutual_information(shr.permutation(cue.ravel()), choice.ravel(), N_CUES, len(net.out))["plugin"]
          for _ in range(g4["n_shuffles"])]
    sd_step = float(rates.std(axis=1, ddof=1).mean()) if reps > 1 else 0.0
    sd_sum = float(Ssum.std(axis=1, ddof=1).mean()) if reps > 1 else 0.0
    mean_S = Ssum.mean(axis=1).reshape(len(g4["delays"]), N_CUES, len(net.out))   # (delay, cue, o)
    cue_term = mean_S - mean_S.mean(axis=1, keepdims=True)
    signal_noisy_mean = float(np.abs(cue_term).max(axis=(1, 2)).mean())
    return dict(seed=seed, memory=memory, sigma=sigma, n_trials=int(choice.size),
                mi_plugin=mi["plugin"], mi_miller_madow=mi["miller_madow"], mi_shuffle_mean=float(np.mean(sh)),
                mi_minus_shuffle=mi["plugin"] - float(np.mean(sh)),
                reward_rate=float((choice == target).mean()),
                sd_step=sd_step, sd_sum=sd_sum, signal_of_noisy_mean=signal_noisy_mean,
                cpu_s=time.process_time() - t0)


def g4_signal(seed, memory) -> float:
    """Noise-free cue term max|C| (derivations 6), mean over delays 2..6 -- the G4 'signal'."""
    net = make_net(seed, memory)
    ev = BatchEval(net, CONFIG["g4"]["delays"])
    S_ = ev.sums(net.syn.weight[None])[0].reshape(len(CONFIG["g4"]["delays"]), N_CUES, len(net.out))
    C = S_ - S_.mean(axis=1, keepdims=True)
    return float(np.abs(C).max(axis=(1, 2)).mean())


# =============================================================================================
# Pre-registered decision rules (applied mechanically to saved results)
# =============================================================================================
def select_cell(scores: dict, prefer_larger_eta: bool = True) -> tuple:
    """scores[(eta, sigma)] = dev mean final accuracy. Argmax. Ties: G5 -> larger eta, then larger sigma;
    G3 (prefer_larger_eta=False) -> smaller eta (a tie at ceiling is harmless and a smaller eta keeps the
    shuffled-target control's variance low)."""
    best = max(scores.values())
    ties = [k for k, v in scores.items() if v == best]
    if prefer_larger_eta:
        return max(ties, key=lambda k: (k[0], k[1]))
    return min(ties, key=lambda k: (k[0], -k[1]))


def control_leaks(values) -> dict:
    """Leakage test for a control arm: leak iff the mean over seeds is >= chance + g5_threshold (material, the
    same size as the learning threshold) AND the one-sided 95% percentile-bootstrap lower bound > chance
    (significant). Replaces a two-sided +/-0.05 band, which a high-variance control (random mappings) could
    leave by chance alone, and avoids flagging a low-variance control for a trivial 1-pp deviation."""
    from .metrics import paired_bootstrap
    v = np.asarray(values, dtype=np.float64)
    b = paired_bootstrap(v, rng_for(0, 5007), CONFIG["learning"]["n_boot"])
    lo = float(np.quantile(b, CONFIG["learning"]["alpha"]))
    ch = CONFIG["task"]["chance"]
    return dict(mean=float(v.mean()), lower95=lo,
                leak=bool(lo > ch and v.mean() - ch >= CONFIG["learning"]["g5_threshold"]))


def g2_planted_validity(planted_rows: list, level: str) -> dict:
    pc = CONFIG["g2"]["planted"]
    rows = [r for r in planted_rows if r["level"] == level]
    cons = [r for r in rows if r["constructible"]]
    succ = sum(r["heldout_acc"] >= pc["success_heldout_agreement"] for r in cons)
    return dict(constructible=len(cons), successes=int(succ), valid=bool(succ >= pc["validity_min_successes"]))


def g2_outcome(rows: list, level: str, memory: str, validity: dict) -> dict:
    g2 = CONFIG["g2"]
    sel = [r for r in rows if r["level"] == level and r["memory"] == memory and not r["planted"]]
    acc = [r["heldout_acc"] for r in sel]
    n_pass = sum(a >= g2["pass"]["heldout_acc_min"] for a in acc)
    n_fail = sum(a < g2["fail"]["heldout_acc_below"] for a in acc)
    n_fit = sum(r.get("train_acc", 0.0) >= g2["train_fit_min"] for r in sel)
    if n_pass >= g2["pass"]["seeds_min"]:
        verdict = "PASS"                         # a found solution is constructive; validity not required
    elif n_fail >= g2["fail"]["seeds_min"]:
        if not validity["valid"]:
            verdict = "INCONCLUSIVE_OPTIMISER_NOT_VALIDATED"
        elif n_fit >= g2["pass"]["seeds_min"]:
            verdict = "FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS"   # fits delays {2,4,6}, fails on {3,5}
        else:
            verdict = "FAIL_NOT_EXPRESSIBLE"
    else:
        verdict = "INCONCLUSIVE"
    return dict(level=level, memory=memory, n_seeds=len(acc), n_pass=int(n_pass), n_fail=int(n_fail),
                n_train_fit=int(n_fit), verdict=verdict)


def gate_after_g2(out_a: dict, out_b: dict) -> str:
    if out_b["verdict"] == "FAIL_NOT_EXPRESSIBLE":
        return "STOP: architecture cannot express Task A with its own decision rule (practical evidence, not proof)"
    if out_b["verdict"] == "FAIL_DOES_NOT_GENERALISE_ACROSS_DELAYS":
        return "STOP_REPORT: weights fit the training delays but do not generalise to held-out delays"
    if out_a["verdict"] == "PASS":
        return "PROCEED_G3"
    if out_b["verdict"] == "PASS":
        return "STOP_REPORT: realisable only with hidden weights; an output-only supervised control cannot test it"
    return "STOP_REPORT: G2 inconclusive"


def g3_outcome(rows: list) -> dict:
    lc = CONFIG["learning"]
    res = {}
    for sigma in CONFIG["sigma_grid"]:
        get = lambda arm: [r["final_acc"] for r in rows if r["arm"] == arm and r["sigma"] == sigma]
        sup = get("supervised")
        n_pass = sum(a >= lc["pass"]["acc_min"] for a in sup)
        ctrl = {arm: control_leaks(get(arm)) for arm in ("fixed", "shuffled_supervised")}
        ctrl_ok = not any(c["leak"] for c in ctrl.values())
        res[str(sigma)] = dict(n_pass=int(n_pass), n=len(sup), controls=ctrl, controls_ok=bool(ctrl_ok),
                               passed=bool(n_pass >= lc["pass"]["seeds_min"] and ctrl_ok))
    res["sigma_set_for_g5"] = [s for s in CONFIG["sigma_grid"] if res[str(s)]["passed"]]
    return res


def holm_directional(diffs: dict, alternative: dict, thresholds: dict, rng, alpha: float, n_boot: int) -> dict:
    """Holm step-down on paired percentile-bootstrap p-values, with each contrast's p-value matching its
    pre-registered alternative: 'greater' -> p = P*(mean <= 0); 'two-sided' -> p = 2 min(P*(<=0), P*(>=0)).
    Rejection at Holm rank i (1-based) needs p <= alpha/(m-i+1) and all earlier ranks rejected.
    (metrics.holm_contrasts ranks by two-sided p but rejects one-sidedly, so a strongly NEGATIVE contrast can
    block the chain; it is left unchanged because frozen 001B used it -- see the preregistration, section 10.)
    PASS = rejected and mean >= threshold ('greater'); for 'two-sided' the direction is reported."""
    from .metrics import paired_bootstrap
    boots = {k: paired_bootstrap(v, rng, n_boot) for k, v in diffs.items()}
    pv = {}
    for k, b in boots.items():
        lo_tail, hi_tail = float(np.mean(b <= 0)), float(np.mean(b >= 0))
        pv[k] = lo_tail if alternative[k] == "greater" else min(1.0, 2 * min(lo_tail, hi_tail))
    order = sorted(diffs, key=lambda k: (pv[k], k))
    m, out, still = len(order), {}, True
    for i, k in enumerate(order):
        level = alpha / (m - i)
        b, mean = boots[k], float(np.mean(diffs[k]))
        reject = still and pv[k] <= level
        still = still and reject
        if alternative[k] == "greater":
            ci = (float(np.quantile(b, level)), float("inf"))
        else:
            ci = tuple(float(x) for x in np.quantile(b, [level / 2, 1 - level / 2]))
        out[k] = dict(mean=mean, sd=float(np.std(diffs[k], ddof=1)), p_boot=pv[k], alternative=alternative[k],
                      holm_rank=i + 1, level=level, ci_low=ci[0], ci_high=ci[1], holm_reject=bool(reject),
                      threshold=thresholds[k],
                      passed=bool(reject and (mean >= thresholds[k] if alternative[k] == "greater" else True)),
                      direction=(None if alternative[k] == "greater" else
                                 ("positive" if reject and mean > 0 else "negative" if reject and mean < 0 else "unresolved")),
                      n=len(diffs[k]))
    return out


def _upper_one_sided(diff: np.ndarray, lc: dict) -> float:
    """Upper one-sided 95% percentile-bootstrap bound of a paired mean difference (v03 prediction check)."""
    from .metrics import paired_bootstrap
    return float(np.quantile(paired_bootstrap(diff, rng_for(0, 5006), lc["n_boot"]), 1 - lc["alpha"]))


def g5_analysis(rows: list) -> dict:
    lc = CONFIG["learning"]
    by = {}
    for r in rows:
        by.setdefault(r["arm"], {})[r["seed"]] = r["final_acc"]
    seeds = CONFIG["seeds_confirm"]
    d = lambda a, b: np.array([by[a][s] - by[b][s] for s in seeds])
    th = lc["g5_threshold"]
    diffs = {"C1_causal_minus_fixed": d("causal", "fixed"), "C2_causal_minus_shuffled": d("causal", "shuffled"),
             "C3_v03_minus_fixed": d("v03", "fixed"), "C4_v03_minus_shuffled": d("v03", "shuffled"),
             "C5_causal_minus_v03": d("causal", "v03")}
    alt = {k: ("two-sided" if k.startswith("C5") else "greater") for k in diffs}
    thresholds = {k: (0.0 if k.startswith("C5") else th) for k in diffs}
    hc = holm_directional(diffs, alt, thresholds, rng_for(0, 5005), lc["alpha"], lc["n_boot"])
    c5 = hc["C5_causal_minus_v03"]
    means = {a: float(np.mean(list(by[a].values()))) for a in by}
    controls = {a: control_leaks(list(by[a].values())) for a in ("fixed", "shuffled")}
    controls_ok = not any(c["leak"] for c in controls.values())
    causal_learns = hc["C1_causal_minus_fixed"]["passed"] and hc["C2_causal_minus_shuffled"]["passed"]
    v03_learns = hc["C3_v03_minus_fixed"]["passed"] and hc["C4_v03_minus_shuffled"]["passed"]
    if not controls_ok:
        decision = "UNINTERPRETABLE: a control is significantly above chance (leakage)"
    elif causal_learns and v03_learns:
        decision = "ALARM: both reward signs learn (predicted not to happen); audit controls before any claim"
    elif causal_learns:
        decision = "LEARNING DEMONSTRATED (causal convention, global teaching signal)"
    elif v03_learns:
        decision = "LEARNING DEMONSTRATED (v03 = negated-modulator convention); reverse D4"
    else:
        decision = "KILL: scalar-reward three-factor rule (both reward signs) does not learn Task A within the budget"
    return dict(contrasts=hc, means=means, controls=controls, controls_ok=bool(controls_ok), causal_learns=bool(causal_learns),
                v03_learns=bool(v03_learns),
                c5_direction={"positive": "causal>v03", "negative": "v03>causal"}.get(c5["direction"], "no difference resolved"),
                v03_prediction_if_causal_learns=(None if not causal_learns else
                                                 bool(_upper_one_sided(diffs["C3_v03_minus_fixed"], lc) < th)),
                decision=decision)


def budget_counts() -> dict:
    """Pre-registered work units (upper bounds); used by EXPERIMENT_005_COMPUTE_BUDGET.md and tests."""
    g2, lc = CONFIG["g2"], CONFIG["learning"]
    n_conf, n_dev, n_sig = len(CONFIG["seeds_confirm"]), len(CONFIG["seeds_dev"]), len(CONFIG["sigma_grid"])
    evals_per_job = g2["maxfevals_per_restart"] * g2["restarts"]
    trials_per_eval = len(g2["train_delays"]) * N_CUES
    g2_jobs = n_conf * len(g2["levels"]) * 2                      # memories none + dual
    planted_jobs = n_dev * len(g2["levels"])
    run_trials = lc["trials"] + (lc["trials"] // lc["eval_every"] + 1) * N_CUES * len(lc["eval_delays"])
    g3_dev_runs = n_dev * len(lc["g3_eta_grid"]) * n_sig
    g3_runs = n_conf * n_sig * 3
    g5_dev_runs = n_dev * 2 * len(lc["g5_eta_grid"]) * n_sig      # upper bound: all sigma pass G3
    g5_runs = n_conf * 5
    g4_trials = 2 * n_conf * ((n_sig - 1) * CONFIG["g4"]["reps_per_cell"] + 1) * N_CUES * len(CONFIG["g4"]["delays"])
    return dict(g2_jobs=g2_jobs, g2_evaluations=g2_jobs * evals_per_job,
                g2_trial_evaluations=g2_jobs * evals_per_job * trials_per_eval,
                planted_jobs=planted_jobs, planted_evaluations=planted_jobs * evals_per_job,
                learning_runs=g3_dev_runs + g3_runs + g5_dev_runs + g5_runs, trials_per_learning_run=run_trials,
                g3_dev_runs=g3_dev_runs, g3_runs=g3_runs, g5_dev_runs=g5_dev_runs, g5_runs=g5_runs,
                g4_trials=g4_trials)


# =============================================================================================
# CLI with an approval guard
# =============================================================================================
def _pool(fn, jobs, workers, run=None, fields=()):
    """Run jobs; results in job order. workers <= 0 runs in-process. With a telemetry Run the SAME functions
    receive the SAME arguments; the Run only records events (exp005_telemetry)."""
    if run is not None:
        return run.map(fn, jobs, workers, fields)
    if workers <= 0:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs))


def _phase(run, name):
    if run is not None:
        run.phase(name)


def _g2_secondary_job(args):
    return g2_secondary(*args)


# ---- upstream provenance -------------------------------------------------------------------------------------
# The registered stage dependencies: the upstream stage files each stage reads (exactly what _execute loads).
STAGE_INPUTS = {"g4": (), "g2_planted": (), "g2": ("g2_planted",), "g2_secondary": ("g2",), "g3_dev": ("g2",),
                "g3": ("g3_dev",), "g5_dev": ("g3",), "g5": ("g5_dev", "g3_dev")}
_VERIFIED: dict = {}          # name -> parsed upstream result, parsed from exactly the bytes that were hashed


def _load(name):
    """An upstream stage result. Only results verified by verify_inputs (hash, manifest, lock, CONFIG, chain) are
    served, parsed from the very bytes that were hashed; anything else refuses."""
    if name not in _VERIFIED:
        raise SystemExit(f"upstream result {name} was not verified before use (verify_inputs)")
    return _VERIFIED[name]


def _verify_upstream(name: str, chain: dict, problems: list, parsed: dict) -> None:
    if name in chain:
        return
    rel = f"results/experiment_005/{name}.json"
    entry = dict(path=rel, sha256=None, manifest=f"results/experiment_005/manifest_{name}.json", manifest_sha256=None,
                 produced_by_run=None)
    chain[name] = entry
    n0 = len(problems)
    f, mf = OUT / f"{name}.json", OUT / f"manifest_{name}.json"
    if not f.is_file():
        problems.append(f"missing upstream result {rel} (stage {name} must complete first)")
        return
    data = f.read_bytes()
    entry["sha256"] = hashlib.sha256(data).hexdigest()
    if not mf.is_file():
        problems.append(f"{rel}: its manifest is missing, so its provenance cannot be established")
        return
    mdata = mf.read_bytes()
    entry["manifest_sha256"] = hashlib.sha256(mdata).hexdigest()
    try:
        man = json.loads(mdata)
    except ValueError:
        problems.append(f"{entry['manifest']} is not valid JSON")
        return
    entry["produced_by_run"] = (man.get("telemetry") or {}).get("run_id")
    if man.get("experiment") != f"exp005_{name}":
        problems.append(f"{entry['manifest']} belongs to {man.get('experiment')!r}, not exp005_{name}")
    if man.get("result_sha256") is None:
        problems.append(f"{entry['manifest']} records no result hash (provenance unavailable)")
    elif man["result_sha256"] != entry["sha256"]:
        problems.append(f"{rel} was modified or replaced after it was produced "
                        f"(sha256 {entry['sha256'][:12]}, manifest records {man['result_sha256'][:12]})")
    if man.get("prereg_lock_commit") != prereg_lock_commit():
        problems.append(f"{rel} was produced under lock {man.get('prereg_lock_commit')}, not the current lock")
    if man.get("config_sha256") != config_sha256():
        problems.append(f"{rel} was produced under a different CONFIG (sha256 {str(man.get('config_sha256'))[:12]})")
    if man.get("model_file_sha256") != MODEL_SHA256:
        problems.append(f"{rel} was produced with different model files")
    rec = man.get("inputs")
    if not isinstance(rec, dict) or set(rec) != set(STAGE_INPUTS.get(name, ())):
        problems.append(f"{entry['manifest']}: recorded inputs {sorted(rec) if isinstance(rec, dict) else rec} do not match "
                        f"the registered dependencies of {name} {list(STAGE_INPUTS.get(name, ()))}")
        rec = {}
    for up, r in rec.items():
        _verify_upstream(up, chain, problems, parsed)
        now = chain[up]["sha256"]
        if now is not None and r.get("sha256") != now:
            problems.append(f"results/experiment_005/{up}.json changed after {name} consumed it (recorded "
                            f"{str(r.get('sha256'))[:12]}, now {now[:12]}): rerun {name}, reported as a deviation, first")
    if len(problems) == n0:
        parsed[name] = json.loads(data)


def verify_inputs(stage: str) -> tuple[dict, dict, dict, list]:
    """(parsed direct inputs, direct-input provenance, full verified chain, problems) for a stage. G4 and
    G2-planted have no upstream inputs."""
    chain, problems, parsed = {}, [], {}
    for name in STAGE_INPUTS[stage]:
        _verify_upstream(name, chain, problems, parsed)
    direct = {n: chain[n] for n in STAGE_INPUTS[stage]}
    return {n: parsed[n] for n in STAGE_INPUTS[stage] if n in parsed}, direct, chain, problems


def config_sha256() -> str:
    from .experiment_runner import to_jsonable
    return hashlib.sha256(json.dumps(to_jsonable(CONFIG), sort_keys=True).encode()).hexdigest()


G4_FIELDS = ("seed", "memory", "sigma_index")
G2_FIELDS = ("seed", "memory", "level", "planted")
LEARN_FIELDS = ("seed", "arm", "eta", "sigma")


def _execute(stage: str, workers: int, run=None) -> dict:
    """The stage computations (unchanged from the locked a1c7bca version apart from passing `run`)."""
    conf, dev, grid = CONFIG["seeds_confirm"], CONFIG["seeds_dev"], CONFIG["sigma_grid"]
    mems = (CONFIG["memory_primary"], CONFIG["memory_secondary"])
    lc = CONFIG["learning"]
    result: dict
    if stage == "g4":
        rows = _pool(g4_job, [(s, m, si) for m in mems for s in conf for si in range(len(grid))], workers, run, G4_FIELDS)
        _phase(run, "g4_signal")
        result = dict(rows=rows, signal={f"{m}:{s}": g4_signal(s, m) for m in mems for s in conf})
    elif stage == "g2_planted":
        rows = _pool(g2_job, [(s, mems[0], lv, True) for lv in CONFIG["g2"]["levels"] for s in dev], workers, run, G2_FIELDS)
        result = dict(rows=rows, validity={lv: g2_planted_validity(rows, lv) for lv in CONFIG["g2"]["levels"]})
    elif stage == "g2":
        validity = _load("g2_planted")["validity"]
        rows = _pool(g2_job, [(s, m, lv, False) for m in mems for lv in CONFIG["g2"]["levels"] for s in conf], workers, run, G2_FIELDS)
        outs = {f"{m}:{lv}": g2_outcome(rows, lv, m, validity[lv]) for m in mems for lv in CONFIG["g2"]["levels"]}
        result = dict(rows=rows, outcomes=outs,
                      gate=gate_after_g2(outs[f"{mems[0]}:a_output_only"], outs[f"{mems[0]}:b_all"]))
    elif stage == "g2_secondary":
        prev = _load("g2")["rows"]
        rows = _pool(_g2_secondary_job, [(r["seed"], r["memory"], r["level"], r["runs"][r["selected"]]["xbest"]) for r in prev],
                     0, run, ("seed", "memory", "level"))
        result = dict(rows=rows)
    elif stage == "g3_dev":
        if _load("g2")["gate"] != "PROCEED_G3":
            raise SystemExit("gate after G2 does not permit G3")
        rows = _pool(learning_job, [(s, "supervised", e, sg) for s in dev for e in lc["g3_eta_grid"] for sg in grid], workers, run, LEARN_FIELDS)
        sel = {}
        for sg in grid:
            sc = {(e, sg): float(np.mean([r["final_acc"] for r in rows if r["eta"] == e and r["sigma"] == sg]))
                  for e in lc["g3_eta_grid"]}
            sel[str(sg)] = select_cell(sc, prefer_larger_eta=False)[0]
        result = dict(rows=rows, eta_by_sigma=sel)
    elif stage == "g3":
        sel = _load("g3_dev")["eta_by_sigma"]
        jobs = [(s, arm, sel[str(sg)], sg) for sg in grid for s in conf for arm in ("supervised", "fixed", "shuffled_supervised")]
        rows = _pool(learning_job, jobs, workers, run, LEARN_FIELDS)
        result = dict(rows=rows, outcome=g3_outcome(rows))
    elif stage == "g5_dev":
        sset = _load("g3")["outcome"]["sigma_set_for_g5"]
        if not sset:
            raise SystemExit("G3 passed at no sigma: G5 must not be run or interpreted")
        rows = _pool(learning_job, [(s, arm, e, sg) for s in dev for arm in ("causal", "v03")
                                    for e in lc["g5_eta_grid"] for sg in sset], workers, run, LEARN_FIELDS)
        sc = {(e, sg): max(float(np.mean([r["final_acc"] for r in rows if r["arm"] == arm and r["eta"] == e and r["sigma"] == sg]))
                           for arm in ("causal", "v03")) for e in lc["g5_eta_grid"] for sg in sset}
        result = dict(rows=rows, cell=select_cell(sc))
    else:  # g5
        eta, sg = _load("g5_dev")["cell"]
        eta_sup = _load("g3_dev")["eta_by_sigma"][str(sg)]
        jobs = [(s, arm, eta, sg) for s in conf for arm in ("fixed", "shuffled", "causal", "v03")]
        jobs += [(s, "supervised", eta_sup, sg) for s in conf]
        rows = _pool(learning_job, jobs, workers, run, LEARN_FIELDS)
        result = dict(rows=rows, analysis=g5_analysis([r for r in rows if r["arm"] != "supervised"]),
                      supervised_n_pass=int(sum(r["final_acc"] >= lc["pass"]["acc_min"] for r in rows if r["arm"] == "supervised")))
    result["cpu_s_jobs"] = float(sum(r.get("cpu_s", 0.0) for r in result.get("rows", [])))
    return result


def _run_meta(stage: str, workers: int, inputs: dict, environment: dict) -> dict:
    import sys
    from .experiment_runner import git_revision
    return dict(experiment="005", protocol="docs/EXPERIMENT_005_PREREGISTRATION.md",
                prereg_lock_commit=prereg_lock_commit(), source=git_revision(), config_sha256=config_sha256(),
                model_hashes_match=model_file_hashes() == MODEL_SHA256, workers=int(workers),
                seeds_confirm=CONFIG["seeds_confirm"], seeds_dev=CONFIG["seeds_dev"],
                python=environment.get("python"), numpy=environment.get("numpy"), cma=environment.get("cma"),
                platform=environment.get("platform"), environment=environment, preflight="passed",
                inputs=inputs, argv=sys.argv[1:])


def stage_manifest(stage: str, result: dict, t0: float, inputs: dict, chain: dict, environment: dict,
                   run_id: str | None) -> dict:
    from .experiment_runner import json_bytes
    m = manifest("exp005_" + stage, CONFIG, CONFIG["seeds_confirm"], t0)
    m["model_file_sha256"] = model_file_hashes()
    m["prereg_lock_commit"] = prereg_lock_commit()
    m["cma_version"] = environment.get("cma")
    m["config_sha256"] = config_sha256()
    m["telemetry"] = dict(enabled=run_id is not None, run_id=run_id)
    m["environment"] = environment
    m["preflight"] = "passed"
    m["inputs"] = inputs                       # exact upstream files consumed: path + sha256 (direct dependencies)
    m["inputs_chain"] = chain                  # every upstream file verified transitively at start
    m["result_sha256"] = hashlib.sha256(json_bytes(result)).hexdigest()
    return m


def _write_stage_outputs(stage: str, result: dict, m: dict, run) -> None:
    """Atomic writes in this order: per-run copies, the stage file, then its manifest (the commit point). Each file is
    either its previous or its new complete version. A failure before the stage file is replaced leaves the previous
    stage file and manifest intact and consistent. A failure between the two replaces leaves the new stage file next
    to the old manifest: that pair's hashes disagree, so every downstream stage refuses it and the dashboard flags it;
    the new result is in runs/<id>/result.json, the previous one in the earlier run's copy."""
    if run is not None:
        save_json(run.dir / "result.json", result)
        save_json(run.dir / "manifest.json", m)
    if save_json(OUT / f"{stage}.json", result) != m["result_sha256"]:
        raise RuntimeError("stage file hash does not match its manifest")
    save_json(OUT / f"manifest_{stage}.json", m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["g4", "g2_planted", "g2", "g2_secondary", "g3_dev", "g3", "g5_dev", "g5"])
    ap.add_argument("--approved", action="store_true", help="explicit researcher approval to execute Experiment 005")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="0 = run jobs in-process")
    ap.add_argument("--no-telemetry", action="store_true", help="disable the per-job event log and heartbeat")
    a = ap.parse_args()
    if not a.approved:
        raise SystemExit("Experiment 005 is pre-registered but NOT approved for execution. Pass --approved only "
                         "after explicit researcher approval.")
    problems = preflight()
    if problems:
        raise SystemExit("refusing to run (preflight): " + "; ".join(problems))
    parsed, inputs, chain, problems = verify_inputs(a.stage)
    if problems:
        raise SystemExit("refusing to run (upstream provenance): " + "; ".join(problems))
    _VERIFIED.clear()
    _VERIFIED.update(parsed)
    from .exp005_preflight import environment_record
    env = environment_record()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    run = None
    if not a.no_telemetry:
        from .exp005_telemetry import Run
        run = Run(OUT, a.stage, meta=_run_meta(a.stage, a.workers, inputs, env))
    try:
        result = _execute(a.stage, a.workers, run)
        _phase(run, "saving")
        m = stage_manifest(a.stage, result, t0, inputs, chain, env, run.id if run else None)
        _write_stage_outputs(a.stage, result, m, run)
    except SystemExit as e:
        if run is not None:
            run.end("refused", message=str(e))
        raise
    except KeyboardInterrupt:
        if run is not None:
            run.end("interrupted", message="KeyboardInterrupt")
        raise
    except BaseException as e:
        if run is not None:
            run.end("failed", message=f"{type(e).__name__}: {e}")
        raise
    if run is not None:
        run.end("completed", result_file=f"results/experiment_005/{a.stage}.json", result_sha256=m["result_sha256"],
                outcome={k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
