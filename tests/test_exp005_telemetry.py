"""Experiment 005 telemetry: logging must not change any scientific result, and must keep completed jobs when
a later job fails.

These tests use the SMOKE seed 9001 (the timing seed, outside every registered seed set), reduced budgets
and temporary output directories. They exercise the execution plumbing only. They are NOT a run of any
Experiment 005 stage and carry no evidence about learning.
"""
import json
import sys
import time

import pytest

from neurogenesis import exp005 as X
from neurogenesis import exp005_telemetry as T

SMOKE = 9001


def _strip(obj):
    """Remove timing fields, which legitimately differ between runs."""
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in ("cpu_s", "cpu_s_jobs")}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _canon(obj):
    from neurogenesis.experiment_runner import to_jsonable
    return json.dumps(_strip(to_jsonable(obj)), sort_keys=True)


def _events(run_dir):
    return [json.loads(l) for l in (run_dir / "events.jsonl").read_text().splitlines()]


def _rows(run_dir):
    p = run_dir / "rows.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def test_smoke_seed_is_outside_registered_seeds():
    assert SMOKE not in X.CONFIG["seeds_dev"] + X.CONFIG["seeds_confirm"]


def test_pool_results_identical_with_and_without_telemetry(tmp_path):
    """Real learning and G4 jobs: in-process without telemetry vs a spawned 2-worker pool with telemetry.
    (The forked-pool comparison is in scripts/exp005_telemetry_overhead.py; forking inside a pytest process
    that other tests left multi-threaded only produces a DeprecationWarning unrelated to telemetry.)"""
    jobs = [(SMOKE, "causal", 0.2, 0.1), (SMOKE, "v03", 0.2, 0.1),
            (SMOKE, "supervised", 1.0, 0.1), (SMOKE, "shuffled", 0.2, 0.1)]
    off = X._pool(X.learning_job, jobs, 0)
    run = T.Run(tmp_path, "smoke_learning", heartbeat_s=0.2)
    on = X._pool(X.learning_job, jobs, 2, run, X.LEARN_FIELDS)
    run.end("completed")
    assert _canon(off) == _canon(on)
    rows = _rows(run.dir)
    assert sorted(r["idx"] for r in rows) == [0, 1, 2, 3]
    assert _canon([r["row"] for r in sorted(rows, key=lambda r: r["idx"])]) == _canon(off)
    g4_jobs = [(SMOKE, "none", 1), (SMOKE, "dual", 3)]
    run2 = T.Run(tmp_path, "smoke_g4", heartbeat_s=0.2)
    assert _canon(X._pool(X.g4_job, g4_jobs, 0)) == _canon(X._pool(X.g4_job, g4_jobs, 2, run2, X.G4_FIELDS))
    run2.end("completed")


def test_g2_results_identical_with_and_without_telemetry(monkeypatch, tmp_path):
    cfg = json.loads(json.dumps(X.CONFIG))
    cfg["g2"]["maxfevals_per_restart"], cfg["g2"]["total_evals_per_job"] = 60, 180
    monkeypatch.setattr(X, "CONFIG", cfg)                 # in-process (workers=0), so the patch applies
    jobs = [(SMOKE, "none", "a_output_only", False), (SMOKE, "none", "b_all", False)]
    off = X._pool(X.g2_job, jobs, 0)
    run = T.Run(tmp_path, "smoke_g2", heartbeat_s=0.2)
    on = X._pool(X.g2_job, jobs, 0, run, X.G2_FIELDS)
    run.end("completed")
    assert _canon(off) == _canon(on)
    done = [e for e in _events(run.dir) if e["kind"] == "job_done"]
    assert [e["summary"]["heldout_acc"] for e in done] == [r["heldout_acc"] for r in off]
    assert all(len(e["summary"]["restart_fbest"]) == r["n_restarts"] for e, r in zip(done, off))


def _smoke_config(monkeypatch, tmp_path):
    cfg = json.loads(json.dumps(X.CONFIG))
    cfg["seeds_confirm"] = [SMOKE]
    cfg["g4"]["reps_per_cell"], cfg["g4"]["n_shuffles"] = 4, 5
    monkeypatch.setattr(X, "CONFIG", cfg)
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "check_lock", lambda: [])


def test_main_stage_output_identical_with_and_without_telemetry(monkeypatch, tmp_path):
    """End-to-end CLI plumbing on a smoke configuration written to a temporary directory."""
    outs = {}
    for flag in (["--no-telemetry"], []):
        d = tmp_path / ("off" if flag else "on")
        _smoke_config(monkeypatch, d)
        monkeypatch.setattr(sys, "argv", ["exp005", "g4", "--approved", "--workers", "0"] + flag)
        X.main()
        outs[bool(flag)] = (d, json.loads((d / "g4.json").read_text()))
    (d_off, r_off), (d_on, r_on) = outs[True], outs[False]
    assert _canon(r_off) == _canon(r_on)
    assert not (d_off / "runs").exists()
    (run_dir,) = list((d_on / "runs").iterdir())
    assert json.loads((run_dir / "result.json").read_text()) == r_on
    m = json.loads((d_on / "manifest_g4.json").read_text())
    assert m["telemetry"] == dict(enabled=True, run_id=run_dir.name)
    ev = _events(run_dir)
    kinds = [e["kind"] for e in ev if e["kind"] != "heartbeat"]
    n = len(r_on["rows"])
    assert kinds[0] == "run_start" and kinds[1] == "pool_start" and kinds[-1] == "run_end"
    assert kinds.count("job_start") == n and kinds.count("job_done") == n
    assert ev[-1]["status"] == "completed" and ev[-1]["jobs_done"] == n == ev[-1]["jobs_total"]
    assert ev[0]["config_sha256"] == X.config_sha256() and ev[0]["fixture"] is False
    assert all(e["schema"] == T.SCHEMA for e in ev)


@pytest.mark.parametrize("workers", [0, 2])
def test_failed_job_keeps_completed_records(tmp_path, workers):
    jobs = [(0, 0.0, False), (1, 0.0, False), (2, 0.6, True), (3, 0.0, False)]
    run = T.Run(tmp_path, f"probe_fail_{workers}", heartbeat_s=0.2)
    with pytest.raises(RuntimeError, match="failed on purpose"):
        X._pool(T._probe_job, jobs, workers, run, ("index",))
    run.end("failed", message="probe")
    done_idx = {r["idx"] for r in _rows(run.dir)}
    assert {0, 1} <= done_idx and 2 not in done_idx
    errs = [e for e in _events(run.dir) if e["kind"] == "job_error"]
    assert len(errs) == 1 and errs[0]["idx"] == 2 and "failed on purpose" in errs[0]["traceback"]
    assert _events(run.dir)[-1]["status"] == "failed"
    if workers == 0:
        assert 3 not in {e.get("idx") for e in _events(run.dir) if e["kind"] == "job_start"}


@pytest.mark.parametrize("exc, status", [(KeyboardInterrupt, "interrupted"), (RuntimeError, "failed"),
                                         (SystemExit, "refused")])
def test_main_records_terminal_status(monkeypatch, tmp_path, exc, status):
    _smoke_config(monkeypatch, tmp_path)

    def boom(stage, workers, run):
        raise exc("simulated")
    monkeypatch.setattr(X, "_execute", boom)
    monkeypatch.setattr(sys, "argv", ["exp005", "g4", "--approved", "--workers", "0"])
    with pytest.raises(exc):
        X.main()
    (run_dir,) = list((tmp_path / "runs").iterdir())
    end = _events(run_dir)[-1]
    assert end["kind"] == "run_end" and end["status"] == status
    assert not (tmp_path / "g4.json").exists()


def test_heartbeat_runs_and_stops(tmp_path):
    run = T.Run(tmp_path, "probe_hb", heartbeat_s=0.05)
    time.sleep(0.3)
    run.end("completed")
    n = sum(e["kind"] == "heartbeat" for e in _events(run.dir))
    assert n >= 2
    time.sleep(0.2)
    assert sum(e["kind"] == "heartbeat" for e in _events(run.dir)) == n
    assert _events(run.dir)[-1]["kind"] == "run_end"


def test_job_start_never_after_job_done(tmp_path):
    jobs = [(i, 0.0, False) for i in range(12)]
    run = T.Run(tmp_path, "probe_order", heartbeat_s=0.2)
    X._pool(T._probe_job, jobs, 3, run, ("index",))
    run.end("completed")
    seen_done = set()
    for e in _events(run.dir):
        if e["kind"] == "job_done":
            seen_done.add(e["idx"])
        if e["kind"] == "job_start":
            assert e["idx"] not in seen_done


def test_probe_job_is_not_used_by_any_stage():
    src = (X.ROOT / "neurogenesis" / "exp005.py").read_text(encoding="utf-8")
    assert "_probe_job" not in src
