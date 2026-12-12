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
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurogenesis.exp005_telemetry import Run  # noqa: E402
from neurogenesis.experiment_runner import save_json  # noqa: E402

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
    sigma = [0.0, 0.03, 0.1, 0.3][si]
    return dict(fixture=True, seed=seed, memory=memory, sigma=sigma, n_trials=20, mi_plugin=0.0, mi_miller_madow=0.0,
                mi_shuffle_mean=0.0, mi_minus_shuffle=0.0, reward_rate=0.25, sd_step=sigma * 0.1, sd_sum=sigma * 0.3,
                signal_of_noisy_mean=0.002, cpu_s=0.0)


def run_stage(root, stage, fn, jobs, fields, status, result=None, config="fixture-config-1", age_s=0.0):
    meta = dict(FAKE, config_sha256=config)
    run = Run(root / "experiment_005", stage, meta=meta, fixture=True, heartbeat_s=10)
    try:
        run.map(fn, jobs, 0, fields)
    except RuntimeError as e:
        run.end("failed", message=f"RuntimeError: {e}")
        return run
    if status == "completed":
        save_json(run.dir / "result.json", result)
        save_json(root / "experiment_005" / f"{stage}.json", result)
        run.end("completed", result_file=f"results/experiment_005/{stage}.json",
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
