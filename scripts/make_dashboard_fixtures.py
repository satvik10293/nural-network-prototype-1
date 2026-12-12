"""TEST FIXTURES for the dashboard. NOT RESEARCH DATA.

Builds synthetic Experiment 005 run logs with the real telemetry writer (neurogenesis.exp005_telemetry.Run),
every run flagged fixture=true, every row flagged fixture=true, protocol identity set to obviously fake
values, and metric values that are plain linear ramps or constants (deliberately artificial). No model code
runs. The target directory must be outside the repository's results/ folder; the script refuses otherwise.

    python scripts/make_dashboard_fixtures.py progressed DIR   # completed, failed, interrupted runs; PROCEED path
    python scripts/make_dashboard_fixtures.py inconclusive DIR # G2 recorded INCONCLUSIVE; G3/G5 stopped
    python scripts/make_dashboard_fixtures.py live DIR [--jobs 40 --sleep 1.5]   # a genuinely running fixture run
Serve with:  python -m dashboard --fixtures DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurogenesis.exp005_telemetry import Run  # noqa: E402
from neurogenesis.experiment_runner import json_bytes, save_json  # noqa: E402

REAL_RESULTS = (ROOT / "results").resolve()
FAKE = dict(experiment="005", protocol="TEST FIXTURE", prereg_lock_commit="f" * 40, config_sha256="fixture-config-1",
            source=dict(commit="0" * 40, source_dirty=False), model_hashes_match=None, python="fixture", numpy="fixture",
            cma="fixture", workers=0, argv=["fixture"])


def guard(root: Path) -> Path:
    root = Path(root).resolve()
    if root == REAL_RESULTS or REAL_RESULTS in root.parents or root == ROOT:
        raise SystemExit("refusing: fixtures must never be written into the repository's results/ directory")
    return root


# ---- synthetic jobs (no model code; values are artificial ramps) ----
def learning_job(args):
    seed, arm, eta, sigma, sleep = args
    if arm == "boom":
        raise RuntimeError("TEST FIXTURE: simulated job failure")
    time.sleep(sleep)
    slope = {"supervised": 0.0005, "causal": 0.0002, "v03": 0.0, "fixed": 0.0, "shuffled": 0.0,
             "shuffled_supervised": 0.0}.get(arm, 0.0)
    off = (seed % 5) * 0.01
    curve = [[t, round(min(1.0, 0.25 + off + slope * t), 4)] for t in range(0, 1501, 100)]
    return dict(fixture=True, seed=seed, arm=arm, eta=eta, sigma=sigma, final_acc=curve[-1][1], curve=curve,
                dw_norm=round(slope * 1000, 4), saturation=0.0, finite=True, cpu_s=sleep)


def g2_job(args):
    seed, memory, level, planted, acc = args
    if acc == "boom":
        raise RuntimeError("TEST FIXTURE: simulated job failure")
    return dict(fixture=True, seed=seed, memory=memory, level=level, planted=planted, constructible=True,
                heldout_acc=acc, train_acc=min(1.0, acc + 0.25), evals_used=60000, n_restarts=3,
                runs=[dict(fbest=-8.0 - i, evals=20000) for i in range(3)], cpu_s=0.0)


def g4_job(args):
    seed, memory, si = args
    if memory == "boom":
        raise RuntimeError("TEST FIXTURE: simulated job failure")
    sigma = [0.0, 0.03, 0.1, 0.3][si]
    return dict(fixture=True, seed=seed, memory=memory, sigma=sigma, n_trials=20, mi_plugin=0.0, mi_miller_madow=0.0,
                mi_shuffle_mean=0.0, mi_minus_shuffle=0.0, reward_rate=0.25, sd_step=sigma * 0.1, sd_sum=sigma * 0.3,
                signal_of_noisy_mean=0.002, cpu_s=0.0)


def fixture_inputs(root, stage):
    """Provenance of the upstream files a stage reads (same registered dependency table as exp005)."""
    from neurogenesis.exp005 import STAGE_INPUTS
    out = {}
    for up in STAGE_INPUTS.get(stage, ()):
        f = root / "experiment_005" / f"{up}.json"
        man = json.loads((root / "experiment_005" / f"manifest_{up}.json").read_text()) if \
            (root / "experiment_005" / f"manifest_{up}.json").exists() else {}
        out[up] = dict(path=f"results/experiment_005/{up}.json",
                       sha256=hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None,
                       produced_by_run=(man.get("telemetry") or {}).get("run_id"))
    return out


def run_stage(root, stage, fn, jobs, fields, status, result=None, config="fixture-config-1", age_s=0.0):
    inputs = fixture_inputs(root, stage)
    meta = dict(FAKE, config_sha256=config, inputs=inputs, preflight="TEST FIXTURE (not run)")
    run = Run(root / "experiment_005", stage, meta=meta, fixture=True, heartbeat_s=10)
    try:
        run.map(fn, jobs, 0, fields)
    except RuntimeError as e:
        run.end("failed", message=f"RuntimeError: {e}")
        return run
    if status == "completed":
        man = dict(experiment=f"exp005_{stage}", fixture=True, prereg_lock_commit=FAKE["prereg_lock_commit"],
                   config_sha256=config, telemetry=dict(enabled=True, run_id=run.id), inputs=inputs,
                   result_sha256=hashlib.sha256(json_bytes(result)).hexdigest())
        save_json(run.dir / "result.json", result)
        save_json(run.dir / "manifest.json", man)
        save_json(root / "experiment_005" / f"{stage}.json", result)
        save_json(root / "experiment_005" / f"manifest_{stage}.json", man)
        run.end("completed", result_file=f"results/experiment_005/{stage}.json", result_sha256=man["result_sha256"],
                outcome={k: v for k, v in result.items() if k != "rows"})
    elif status == "interrupted":
        run.end("interrupted", message="KeyboardInterrupt (TEST FIXTURE)")
    elif status == "stale":                     # killed without run_end: stop the heartbeat, age the log
        run._stop.set()
        run._hb.join(timeout=15)
        age(run.dir, age_s or 3600.0)
    return run


def age(run_dir: Path, seconds: float) -> None:
    from neurogenesis.exp005_telemetry import utc_iso
    p = run_dir / "events.jsonl"
    out = []
    for line in p.read_text().splitlines():
        e = json.loads(line)
        e["t"] -= seconds
        e["utc"] = utc_iso(e["t"])
        out.append(json.dumps(e))
    p.write_text("\n".join(out) + "\n")


SEEDS = [701, 702, 703, 704]


def g4_result(rows):
    return dict(fixture=True, rows=rows, signal={})


def build_progressed(root: Path) -> None:
    root = guard(root)
    g4 = [(s, m, si) for m in ("none", "dual") for s in SEEDS for si in range(4)]
    run_stage(root, "g4", g4_job, g4, ("seed", "memory", "sigma_index"), "completed", g4_result([g4_job(j) for j in g4]),
              config="fixture-config-0")
    run_stage(root, "g4", g4_job, g4, ("seed", "memory", "sigma_index"), "completed", g4_result([g4_job(j) for j in g4]))
    pl = [(s, "none", lv, True, 1.0) for lv in ("a_output_only", "b_all") for s in (601, 602, 603, 604, 605)]
    run_stage(root, "g2_planted", g2_job, pl, ("seed", "memory", "level", "planted"), "completed",
              dict(fixture=True, rows=[g2_job(j) for j in pl],
                   validity={lv: dict(constructible=5, successes=5, valid=True) for lv in ("a_output_only", "b_all")}))
    g2 = [(s, m, lv, False, 1.0) for m in ("none", "dual") for lv in ("a_output_only", "b_all") for s in SEEDS]
    run_stage(root, "g2", g2_job, g2[:5] + [(999, "none", "b_all", False, "boom")], ("seed", "memory", "level", "planted"),
              "completed", None)  # first attempt: fails (see below)
    rows = [g2_job(j) for j in g2]
    outs = {f"{m}:{lv}": dict(level=lv, memory=m, n_seeds=4, n_pass=4, n_fail=0, n_train_fit=4, verdict="PASS")
            for m in ("none", "dual") for lv in ("a_output_only", "b_all")}
    run_stage(root, "g2", g2_job, g2, ("seed", "memory", "level", "planted"), "completed",
              dict(fixture=True, rows=rows, outcomes=outs, gate="PROCEED_G3"))
    g3 = [(s, arm, 1.0, 0.1, 0.0) for s in SEEDS for arm in ("supervised", "fixed", "shuffled_supervised")]
    run_stage(root, "g3", learning_job, g3[:4], ("seed", "arm", "eta", "sigma"), "stale")
    run_stage(root, "g3_dev", learning_job, [(601, "supervised", e, 0.1, 0.0) for e in (0.1, 1.0)],
              ("seed", "arm", "eta", "sigma"), "completed", dict(fixture=True, rows=[], eta_by_sigma={"0.1": 1.0}))
    run_stage(root, "g3", learning_job, g3, ("seed", "arm", "eta", "sigma"), "completed",
              dict(fixture=True, rows=[learning_job(j) for j in g3],
                   outcome={"0.1": dict(n_pass=0, n=4, controls={}, controls_ok=True, passed=True), "sigma_set_for_g5": [0.1]}))
    run_stage(root, "g5_dev", learning_job, [(601, "causal", 0.2, 0.1, 0.0), (601, "boom", 0.2, 0.1, 0.0)],
              ("seed", "arm", "eta", "sigma"), "failed")
    run_stage(root, "g5_dev", learning_job, [(601, "causal", 0.2, 0.1, 0.0)], ("seed", "arm", "eta", "sigma"), "interrupted")
    # a G4 rerun that fails after an earlier G4 run completed: the old g4.json stays on disk
    run_stage(root, "g4", g4_job, g4[:3] + [(999, "boom", 0)], ("seed", "memory", "sigma_index"), "failed")
    telemetry_failure_run(root)


def telemetry_failure_run(root):
    """A g5_dev run whose heartbeat writes fail (real Run, failures injected into its log writer); the log then goes
    silent without a final status, as when telemetry stops writing while the computation may still be going."""
    run = Run(root / "experiment_005", "g5_dev", meta=dict(FAKE, inputs=fixture_inputs(root, "g5_dev")), fixture=True,
              heartbeat_s=0.05)
    real = run.events.append
    state = {"n": 0}

    def flaky(obj):
        if obj.get("kind") == "heartbeat" and state["n"] < 3:
            state["n"] += 1
            raise OSError(28, "No space left on device (TEST FIXTURE: injected)")
        return real(obj)
    run.events.append = flaky
    time.sleep(0.4)
    run.map(learning_job, [(601, "causal", 0.2, 0.1, 0.0)], 0, ("seed", "arm", "eta", "sigma"))
    run._stop.set()
    run._hb.join(timeout=5)
    age(run.dir, 3600.0)


def build_inconclusive(root: Path) -> None:
    root = guard(root)
    g4 = [(s, "none", si) for s in SEEDS for si in range(4)]
    run_stage(root, "g4", g4_job, g4, ("seed", "memory", "sigma_index"), "completed", g4_result([g4_job(j) for j in g4]))
    pl = [(s, "none", lv, True, 1.0) for lv in ("a_output_only", "b_all") for s in (601, 602)]
    run_stage(root, "g2_planted", g2_job, pl, ("seed", "memory", "level", "planted"), "completed",
              dict(fixture=True, rows=[g2_job(j) for j in pl],
                   validity={lv: dict(constructible=2, successes=2, valid=False) for lv in ("a_output_only", "b_all")}))
    g2 = [(s, "none", lv, False, a) for lv in ("a_output_only", "b_all") for s, a in zip(SEEDS, (0.625, 0.75, 0.5, 0.875))]
    outs = {f"none:{lv}": dict(level=lv, memory="none", n_seeds=4, n_pass=0, n_fail=0, n_train_fit=4, verdict="INCONCLUSIVE")
            for lv in ("a_output_only", "b_all")}
    run_stage(root, "g2", g2_job, g2, ("seed", "memory", "level", "planted"), "completed",
              dict(fixture=True, rows=[g2_job(j) for j in g2], outcomes=outs, gate="STOP_REPORT: G2 inconclusive"))
    corrupted_run(root)


def corrupted_run(root):
    """A g5_dev run whose event log ends in a record cut off mid-write and has no final status."""
    run = run_stage(root, "g5_dev", learning_job, [(601, "causal", 0.2, 0.1, 0.0)],
                    ("seed", "arm", "eta", "sigma"), "stale", age_s=3600.0)
    with open(run.dir / "events.jsonl", "a", encoding="utf-8") as f:
        f.write('{"schema":"neurogenesis.exp005.telemetry/1","kind":"job_do')


def live(root: Path, n: int, sleep: float) -> None:
    root = guard(root)
    jobs = [(701 + i // 5, ("causal", "v03", "fixed", "shuffled", "supervised")[i % 5], 0.2, 0.1, sleep) for i in range(n)]
    run = Run(root / "experiment_005", "g5", meta=FAKE, fixture=True, heartbeat_s=2)
    run.map(learning_job, jobs, 0, ("seed", "arm", "eta", "sigma"))
    run.end("completed", message="TEST FIXTURE live run finished")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["progressed", "inconclusive", "live"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--jobs", type=int, default=40)
    ap.add_argument("--sleep", type=float, default=1.5)
    a = ap.parse_args()
    {"progressed": build_progressed, "inconclusive": build_inconclusive}.get(a.kind, lambda r: live(r, a.jobs, a.sleep))(a.root)
    print(f"TEST FIXTURE data written to {a.root.resolve()}")
