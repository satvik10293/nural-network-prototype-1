"""Read-only research dashboard (dashboard/): safety, honesty and status inference.

Every synthetic run here is written to a pytest tmp directory with the real telemetry writer and flagged
fixture=true. Nothing is written into the repository's results/ directory, and no Experiment 005 stage runs.
"""
from __future__ import annotations

import ast
import http.client
import importlib.util
import json
import re
import threading
import time
from pathlib import Path

import pytest

from dashboard import data, server
from neurogenesis.exp005_telemetry import Run

REPO = Path(__file__).resolve().parents[2]
DASH = REPO / "dashboard"


def _fixtures():
    spec = importlib.util.spec_from_file_location("make_dashboard_fixtures", REPO / "scripts" / "make_dashboard_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FX = _fixtures()


@pytest.fixture(scope="module")
def progressed(tmp_path_factory):
    root = tmp_path_factory.mktemp("fx_progressed")
    FX.build_progressed(root)
    return root


@pytest.fixture(scope="module")
def inconclusive(tmp_path_factory):
    root = tmp_path_factory.mktemp("fx_inconclusive")
    FX.build_inconclusive(root)
    return root


def _exp(st, eid):
    return next(e for e in st["experiments"] if e["id"] == eid)


# ---- 1. read-only and localhost-only by construction ----------------------------------------------
def test_bound_to_loopback_only_and_no_host_option():
    assert server.HOST == "127.0.0.1"
    src = (DASH / "server.py").read_text()
    assert "--host" not in src and "0.0.0.0" not in src


def test_dashboard_code_has_no_process_control_or_file_writes():
    banned_calls = {"system", "popen", "Popen", "run", "call", "check_call", "check_output", "spawn", "kill",
                    "remove", "unlink", "rmtree", "rename", "replace", "write_text", "write_bytes", "mkdir"}
    for f in DASH.glob("*.py"):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
                assert not any(n and n.split(".")[0] in ("subprocess", "shutil", "signal", "multiprocessing")
                               for n in names), f"{f.name} imports a process/file-control module"
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name == "run" and isinstance(fn, ast.Attribute) and getattr(fn.value, "id", "") == "subprocess":
                    pytest.fail(f"{f.name} calls subprocess.run")
                assert name not in banned_calls - {"run", "call", "replace"}, f"{f.name} calls {name}()"
                if name == "open":                      # only read modes
                    mode = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else \
                        next((k.value.value for k in node.keywords if k.arg == "mode"), "r")
                    assert not set(mode) & set("wax+"), f"{f.name} opens a file for writing"


def test_static_ui_has_no_controls_inline_code_or_external_resources():
    html = (DASH / "static" / "index.html").read_text()
    js = (DASH / "static" / "app.js").read_text()
    for s in (html, js):
        assert "<form" not in s and 'method="post"' not in s.lower()
        # the only absolute URLs are plain links to commits on github.com (no resource is loaded from them)
        for m in re.finditer(r"https?://[^\s\"'`]*", s):
            assert m.group(0).startswith("https://github.com/"), m.group(0)
            assert s[max(0, m.start() - 6):m.start()] == 'href="', "absolute URL used for something other than a link"
    assert "<script>" not in html and " style=" not in html and " style=" not in js
    assert "POST" not in js and "XMLHttpRequest" not in js and "WebSocket" not in js
    fetches = re.findall(r"fetch\(([^)]*)\)", js)
    assert fetches and all(f.startswith("path,") and 'method: "GET"' in f for f in fetches)
    assert all(p.startswith("/api/") for p in re.findall(r'api\(`([^`]*)`\)', js) + re.findall(r'api\("([^"]*)"\)', js))
    for word in ("Start", "Stop", "Rerun", "Run stage", "Delete"):
        assert f">{word}<" not in html and f">{word}<" not in js


# ---- 2. HTTP behaviour --------------------------------------------------------------------------------
@pytest.fixture()
def serve():
    started = []

    def _start(root=None):
        srv = server.make_server(0, root)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        started.append(srv)
        return srv.server_address[1]

    yield _start
    for srv in started:
        srv.shutdown()
        srv.server_close()


def _req(port, method, path, host="127.0.0.1"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, headers={"Host": f"{host}:{port}"})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, dict(r.getheaders()), body


def test_http_read_only_host_check_and_traversal(serve, progressed):
    port = serve(progressed)
    assert server.make_server  # bound address
    st, h, _ = _req(port, "GET", "/")
    assert st == 200 and "default-src 'self'" in h["Content-Security-Policy"] and h["Cache-Control"] == "no-store"
    for m in ("POST", "PUT", "DELETE", "PATCH"):
        assert _req(port, m, "/api/state")[0] == 405
    assert _req(port, "GET", "/api/state", host="evil.example")[0] == 403
    for bad in ("/raw/results/../../../etc/passwd", "/raw/results/%2e%2e/%2e%2e/README.md", "/raw/docs/../neurogenesis/model.py",
                "/raw/results/experiment_005/x.py", "/static/../server.py", "/raw/etc/passwd"):
        assert _req(port, "GET", bad)[0] == 404, bad
    st, _, body = _req(port, "GET", "/api/compare?a=..&b=../..")
    assert st == 200 and json.loads(body)["comparable"] is False


def test_server_socket_is_loopback(serve):
    srv = server.make_server(0, None)
    try:
        assert srv.server_address[0] == "127.0.0.1"
    finally:
        srv.server_close()


# ---- 3. displayed values equal the files; missing values are unavailable, not zero ----------------
def test_real_metrics_equal_json_pointer_values_and_verdicts_verified():
    st = data.state(data.Source())
    assert st["mode"] == "real"
    n = 0
    for e in st["experiments"]:
        for m in e.get("metrics", []):
            found, value = data.json_pointer(json.loads((REPO / m["source"]["file"]).read_text()), m["source"]["pointer"])
            assert found and m["available"] and m["value"] == value, (e["id"], m["label"])
            n += 1
        v = e.get("verdict")
        if v and v.get("checks"):
            assert v["verified"], (e["id"], v)
    assert n >= 20
    # historical verdicts exactly as recorded
    want = {"001A": "ITERATE", "001B": "ITERATE", "002": "PASS", "003": "REJECT SCALING"}
    for eid, text in want.items():
        assert _exp(st, eid)["verdict"]["text"] == text


def test_missing_metrics_are_none_never_zero(progressed):
    st = data.state(data.Source(progressed))     # fixture root holds no historical result files
    e = _exp(st, "002")
    assert e["metrics"] and all(m["value"] is None and m["available"] is False for m in e["metrics"])
    assert e["verdict"]["verified"] is False
    r = data.run_detail(data.Source(progressed), next(x["run_id"] for x in st["runs"] if x["status"] == "failed"))
    assert r["outcome"] is None and r["recorded_verdict"] is None


def test_run_rows_match_rows_file(progressed):
    src = data.Source(progressed)
    for r in data.list_runs(src):
        d = Path(r["dir"])
        rows = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()] if (d / "rows.jsonl").exists() else []
        jobs = data.run_jobs(d)
        assert r["jobs_done"] in (None, len(jobs)) and len(rows) == len(jobs)
        for j, row in zip(jobs, rows):
            assert j["idx"] == row["idx"] and j["key"] == row["key"]
            for k, v in j["summary"].items():
                if not isinstance(v, (list, dict)):
                    assert row["row"][k] == v


# ---- 4. fixture labelling ------------------------------------------------------------------------------
def test_fixture_mode_is_bannered_everywhere(serve, progressed):
    port = serve(progressed)
    for path in ("/api/state", "/api/compare?a=x&b=y"):
        body = json.loads(_req(port, "GET", path)[2])
        assert body["_mode"] == "fixture" and body["_banner"] == "TEST FIXTURE — NOT RESEARCH DATA"
    st = json.loads(_req(port, "GET", "/api/state")[2])
    assert st["runs"] and all(r["fixture"] for r in st["runs"])
    assert all(r["protocol"]["lock_commit"] == "f" * 40 for r in st["runs"])
    html = _req(port, "GET", "/")[2].decode()
    assert "TEST FIXTURE" in html


def test_real_mode_has_no_banner(serve):
    body = json.loads(_req(serve(None), "GET", "/api/state")[2])
    assert body["_mode"] == "real" and "_banner" not in body


def test_fixture_run_inside_a_real_root_raises_a_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "REAL_RESULTS", tmp_path.resolve())   # stand-in for results/, never the real one
    r = Run(tmp_path / "experiment_005", "g4", meta=dict(FX.FAKE), fixture=True, heartbeat_s=10)
    r.end("interrupted")
    st = data.state(data.Source(tmp_path))
    assert st["mode"] == "real"
    assert any("TEST FIXTURE" in w for w in st["warnings"])


def test_fixture_generator_refuses_the_repository_results_dir():
    with pytest.raises(SystemExit):
        FX.guard(REPO / "results")
    with pytest.raises(SystemExit):
        FX.guard(REPO / "results" / "experiment_005")


# ---- 5. status inference: completed, running, failed, interrupted, stale, inconclusive -----------
def test_statuses_in_progressed_fixture(progressed):
    st = data.state(data.Source(progressed))
    by = {}
    for r in st["runs"]:
        by.setdefault((r["stage"], r["status"]), []).append(r)
    assert ("g2", "failed") in by and ("g2", "completed") in by
    assert ("g5_dev", "interrupted") in by and ("g5_dev", "failed") in by
    assert ("g3", "stale") in by and ("g4", "failed") in by and ("g5_dev", "telemetry_failure") in by
    failed = by[("g2", "failed")][0]
    assert failed["errors"] and "simulated job failure" in failed["errors"][0]["message"]
    assert failed["in_flight"] == [] and failed["outcome"] is None
    stale = by[("g3", "stale")][0]
    assert "killed or crashed" in stale["status_basis"] and "cannot tell" in stale["status_basis"]
    assert stale["in_flight"] == []
    assert _exp(st, "005.G2")["lifecycle"] == "completed"
    assert _exp(st, "005.G2")["verdict"]["text"].startswith("(b) PASS")
    assert _exp(st, "005.G5")["lifecycle"] == "interrupted"
    assert any("more than one completed run" in w for w in st["warnings"])


def test_inconclusive_is_shown_as_recorded_and_downstream_stops(inconclusive):
    st = data.state(data.Source(inconclusive))
    g2 = _exp(st, "005.G2")
    assert g2["lifecycle"] == "completed" and "INCONCLUSIVE" in g2["verdict"]["text"]
    assert g2["verdict"]["category"] == "inconclusive"
    assert _exp(st, "005.G3")["lifecycle"] in ("stopped", "blocked")
    assert st["overview"]["inconclusive"] >= 1
    # this fixture also holds a g5_dev run whose log went silent with an unparseable line: shown as such, never
    # as completed and never hidden behind the G2 stop
    g5 = _exp(st, "005.G5")
    assert g5["lifecycle"] == "corrupted_log" and g5["verdict"] is None
    (run,) = [r for r in st["runs"] if r["stage"] == "g5_dev"]
    assert run["status"] == "corrupted_log" and run["integrity"]["bad_lines"] == 1 and run["integrity"]["ok"] is False
    assert any("unparseable" in w for w in st["warnings"])


# ---- 5b. latest run vs result file; telemetry failures; provenance hashes ---------------------------
def test_failed_rerun_is_not_shown_as_a_successful_latest_run(progressed):
    st = data.state(data.Source(progressed))
    g4 = _exp(st, "005.G4")
    assert g4["lifecycle"] == "failed"
    assert g4["latest_run"]["status"] == "failed"
    rec = g4["files"]["g4"]
    assert rec["exists"] and rec["matches_manifest"] is True
    assert rec["produced_by_run"] == g4["last_completed_run"]["run_id"] != g4["latest_run"]["run_id"]
    assert "still the result of an earlier run" in g4["lifecycle_basis"] and rec["produced_by_run"] in g4["lifecycle_basis"]
    assert g4["verdict"] is None or g4["verdict"]["from_latest_run"] is False
    failed = next(r for r in st["runs"] if r["run_id"] == g4["latest_run"]["run_id"])
    assert failed["errors"] and "simulated job failure" in failed["errors"][0]["message"]
    assert any("005.G4: the latest run (failed)" in w for w in st["warnings"])


def test_telemetry_failure_is_not_a_plain_stale_run(progressed):
    st = data.state(data.Source(progressed))
    (r,) = [r for r in st["runs"] if r["status"] == "telemetry_failure"]
    assert r["integrity"]["telemetry_failed_writes"] == 3 and r["integrity"]["ok"] is False
    assert "telemetry write failure" in r["status_basis"] and "check the process" in r["status_basis"]
    assert r["integrity"]["telemetry_errors"][0]["error"].startswith("OSError")
    assert any("telemetry write failure" in w for w in st["warnings"])


def test_final_status_from_run_end_json_fallback(tmp_path):
    run = Run(tmp_path / "experiment_005", "g4", meta=dict(FX.FAKE), fixture=True, heartbeat_s=10)
    real = run.events.append

    def fail_run_end(obj):
        if obj.get("kind") == "run_end":
            raise OSError(28, "No space left on device (test)")
        return real(obj)
    run.events.append = fail_run_end
    run.end("failed", message="simulated")
    r = data.parse_run(run.dir, now=time.time() + 3600)
    assert r["status"] == "failed" and "run_end.json" in r["status_basis"]
    assert r["integrity"]["final_status_source"].startswith("run_end.json")


def test_provenance_hashes_are_displayed_as_recorded(progressed, tmp_path):
    st = data.state(data.Source(progressed))
    g3 = _exp(st, "005.G3")
    rec = g3["files"]["g3"]
    assert rec["sha256"] == data.file_sha256(progressed / "experiment_005" / "g3.json") == rec["recorded_sha256"]
    run = next(r for r in st["runs"] if r["run_id"] == rec["produced_by_run"])
    up = run["protocol"]["inputs"]["g3_dev"]
    assert up["sha256"] == data.file_sha256(progressed / "experiment_005" / "g3_dev.json")
    assert rec["inputs"] == run["protocol"]["inputs"]
    g4run = next(r for r in st["runs"] if r["stage"] == "g4")
    assert g4run["protocol"]["inputs"] == {}
    # a result file altered after its manifest was written is flagged, and its recorded verdict is still quoted
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(progressed, copy)
    f = copy / "experiment_005" / "g3.json"
    f.write_bytes(f.read_bytes().replace(b"\n", b"\n ", 1))
    data._cache.clear()
    st2 = data.state(data.Source(copy))
    g3b = _exp(st2, "005.G3")
    assert g3b["files"]["g3"]["matches_manifest"] is False
    assert "does not match the hash recorded in its manifest" in g3b["lifecycle_basis"]
    assert any("does not match" in w for w in st2["warnings"])
    assert g3b["verdict"]["text"] == g3["verdict"]["text"]


def test_running_then_stale_then_completed(tmp_path):
    out = tmp_path / "experiment_005"
    run = Run(out, "g5", meta=dict(FX.FAKE), fixture=True, heartbeat_s=1)
    try:
        run.emit("pool_start", n_jobs=3, workers=0)
        t0 = time.time()
        run._job_start(0, {"seed": 701, "arm": "causal"}, 0, t0)
        run._job_done(0, {"seed": 701, "arm": "causal"}, {"final_acc": 0.25}, t0)
        run._job_start(1, {"seed": 702, "arm": "causal"}, 0, t0)
        r = data.parse_run(run.dir)
        assert r["status"] == "running" and r["jobs_done"] == 1 and r["jobs_total"] == 3
        assert r["progress"] == pytest.approx(1 / 3) and [j["idx"] for j in r["in_flight"]] == [1]
        assert r["seeds_with_completed_job"] == [701] and r["outcome"] is None
        later = data.parse_run(run.dir, now=time.time() + 3600)
        assert later["status"] == "stale" and later["in_flight"] == [] and [j["idx"] for j in later["unfinished"]] == [1]
        assert later["elapsed_s"] < 60                    # measured to the last event, not to "now"
    finally:
        run.end("completed", outcome={"x": 1})
    r = data.parse_run(run.dir)
    assert r["status"] == "completed" and r["status_basis"] == "run_end event" and r["outcome"] == {"x": 1}


def test_no_progress_without_a_pool_start(tmp_path):
    run = Run(tmp_path / "experiment_005", "g4", meta=dict(FX.FAKE), fixture=True, heartbeat_s=10)
    try:
        r = data.parse_run(run.dir)
        assert r["jobs_total"] is None and r["jobs_done"] is None and r["progress"] is None
    finally:
        run.end("refused", message="test")


def test_truncated_log_line_is_skipped_and_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "REAL_RESULTS", (tmp_path / "elsewhere").resolve())
    run = Run(tmp_path / "experiment_005", "g4", meta=dict(FX.FAKE), fixture=True, heartbeat_s=10)
    run.end("completed", outcome={})
    with open(run.dir / "events.jsonl", "a") as f:
        f.write('{"kind": "job_do')                       # a crash mid-write
    r = data.parse_run(run.dir)
    assert r["bad_lines"] == 1 and r["status"] == "completed"
    assert any("unparseable" in w for w in data.state(data.Source(tmp_path))["warnings"])


def test_real_gate_lifecycle_follows_files_on_disk():
    """Derived from whatever is in results/ now, so it stays valid before, during and after an approved run."""
    src = data.Source()
    st = data.state(src)
    chain = [("005.G4", "g4", None), ("005.G2-planted", "g2_planted", "g4"), ("005.G2", "g2", "g2_planted"),
             ("005.G3", "g3", "g2"), ("005.G5", "g5", "g3")]
    for gid, stage, prereq in chain:
        e = _exp(st, gid)
        if e["runs"]:                                  # lifecycle then comes from run logs (fixture tests cover it)
            continue
        if (src.exp005() / f"{stage}.json").exists():
            assert e["lifecycle"] == "completed", gid
        elif prereq is None:
            assert e["lifecycle"] == "pending", gid    # G4: awaiting authorisation
        elif not (src.exp005() / f"{prereq}.json").exists():
            assert e["lifecycle"] == "blocked", gid
        else:
            assert e["lifecycle"] in ("pending", "stopped"), gid
    assert _exp(st, "NAL")["lifecycle"] == "proposed"


# ---- 6. history survives a restart; comparisons refuse mismatched protocols ----------------------
def test_state_survives_server_restart(serve, progressed):
    def snapshot(port):
        s = json.loads(_req(port, "GET", "/api/state")[2])
        return ([(r["run_id"], r["status"], r["jobs_done"], r["outcome"]) for r in s["runs"]],
                [(e["id"], e["lifecycle"], (e.get("verdict") or {}).get("text")) for e in s["experiments"]])

    a = snapshot(serve(progressed))
    b = snapshot(serve(progressed))                   # a fresh server process state, same files
    data._cache.clear()                               # drop the in-memory cache: everything re-read from disk
    c = snapshot(serve(progressed))
    assert a == b == c and len(a[0]) >= 10


def test_compare_refuses_different_config_and_accepts_same(progressed):
    src = data.Source(progressed)
    g4 = [r for r in data.list_runs(src) if r["stage"] == "g4" and r["status"] == "completed"]
    assert len(g4) == 2
    res = data.compare(src, g4[0]["run_id"], g4[1]["run_id"])
    assert res["comparable"] is False and any("config_sha256" in x for x in res["reasons"])
    g2 = [r for r in data.list_runs(src) if r["stage"] == "g2"]
    res = data.compare(src, g4[0]["run_id"], g2[0]["run_id"])
    assert res["comparable"] is False and any("different stages" in x for x in res["reasons"])
    same = data.compare(src, g4[0]["run_id"], g4[0]["run_id"])
    assert same["comparable"] is True and same["rows"]


def test_registry_names_the_current_experiment_005_lock():
    from neurogenesis import exp005
    reg = json.loads((DASH / "registry.json").read_text())
    locks = {e["protocol"]["lock_commit"] for e in reg["experiments"]
             if e["id"].startswith("005.") and "lock_commit" in (e.get("protocol") or {})}
    assert locks == {exp005.prereg_lock_commit()}
