"""Read-only data layer for the NEUROGENESIS dashboard.

Rules this module follows:
- it only READS files (results, docs, git refs); it never writes, never starts processes, never imports the
  model or the experiment code;
- every value it reports comes from a file, with the file path and JSON pointer attached;
- a value that is missing is reported as None (shown as "unavailable"), never as 0;
- verdicts are quoted from recorded fields or documents, never recomputed. A quote that cannot be found in
  its cited source is flagged UNVERIFIED;
- execution status of an Experiment 005 run is inferred only from its event log (run_end, or the age of the
  last event), and is labelled as an observation.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REAL_RESULTS = (REPO / "results").resolve()
REGISTRY = Path(__file__).resolve().parent / "registry.json"
TELEMETRY_SCHEMA = "neurogenesis.exp005.telemetry/1"
MIN_STALE_S = 60.0

_cache: dict = {}


# ---- file access ------------------------------------------------------------------------------------
def _cached(path: Path, loader, kind: str):
    try:
        st = path.stat()
    except OSError:
        return None
    key = (kind, str(path), st.st_mtime_ns, st.st_size)
    if key not in _cache:
        if len(_cache) > 512:
            _cache.clear()
        _cache[key] = loader(path)
    return _cache[key]


def read_json(path: Path):
    def load(p):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return _cached(path, load, "json")


def read_text(path: Path):
    def load(p):
        try:
            return p.read_text(encoding="utf-8")
        except OSError:
            return None
    return _cached(path, load, "text")


def file_sha256(path: Path):
    """sha256 of a file's bytes (for showing whether a result file matches the hash its manifest recorded)."""
    def load(p):
        try:
            return hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            return None
    return _cached(path, load, "sha256")


def read_jsonl(path: Path) -> tuple[list, int]:
    """Records of a JSON-lines file and the number of unparseable lines (e.g. a truncated last line)."""
    text = read_text(path)
    if text is None:
        return [], 0
    out, bad = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            bad += 1
    return out, bad


def json_pointer(doc, pointer: str):
    """(found, value) for an RFC 6901 pointer."""
    if doc is None:
        return False, None
    cur = doc
    for part in [p.replace("~1", "/").replace("~0", "~") for p in pointer.split("/")[1:]]:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


class Source:
    """Resolves repository paths. results/... paths map into the active data root (real or fixture)."""

    def __init__(self, data_root: Path | None = None):
        self.data_root = (Path(data_root) if data_root else REAL_RESULTS).resolve()
        self.fixture = self.data_root != REAL_RESULTS

    def path(self, rel: str) -> Path:
        if rel.startswith("results/"):
            return self.data_root / rel[len("results/"):]
        return REPO / rel

    def exp005(self) -> Path:
        return self.data_root / "experiment_005"


# ---- git (read-only, no subprocess) ------------------------------------------------------------------
def git_head() -> dict:
    g = REPO / ".git"
    head = read_text(g / "HEAD")
    if head is None:
        return dict(branch=None, commit=None)
    head = head.strip()
    if not head.startswith("ref: "):
        return dict(branch=None, commit=head)
    ref = head[5:]
    sha = read_text(g / ref)
    if sha is None:
        packed = read_text(g / "packed-refs") or ""
        sha = next((l.split()[0] for l in packed.splitlines() if l.endswith(" " + ref)), None)
    return dict(branch=ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref,
                commit=sha.strip() if sha else None)


def lock_commit() -> str | None:
    import re
    text = read_text(REPO / "docs" / "EXPERIMENT_005_PREREGISTRATION.md") or ""
    m = re.search(r"Lock commit: `([0-9a-f]{40})`", text)
    return m.group(1) if m else None


# ---- registry and historical experiments ------------------------------------------------------------
def load_registry() -> dict:
    reg = read_json(REGISTRY)
    if reg is None:
        raise RuntimeError(f"cannot read {REGISTRY}")
    return reg


def resolve_metric(src: Source, m: dict) -> dict:
    found, value = json_pointer(read_json(src.path(m["file"])), m["pointer"])
    return dict(label=m["label"], value=value if found else None, available=found, fmt=m.get("fmt"),
                source=dict(file=m["file"], pointer=m["pointer"]))


def check_verdict(src: Source, v: dict | None) -> dict | None:
    """Quote check. Verified iff every cited source contains the quoted verdict."""
    if not v:
        return None
    checks = []
    if "file" in v:
        found, value = json_pointer(read_json(src.path(v["file"])), v["pointer"])
        checks.append(dict(kind="file", file=v["file"], pointer=v["pointer"], found=found, value=value,
                           ok=found and value == v.get("expect", v["text"])))
    if "doc" in v:
        text = read_text(src.path(v["doc"]))
        checks.append(dict(kind="doc", file=v["doc"], quote=v["quote"], found=text is not None,
                           ok=text is not None and v["quote"] in text))
    return dict(text=v["text"], category=v.get("category", "none"), checks=checks,
                verified=bool(checks) and all(c["ok"] for c in checks))


def manifest_record(src: Source, rel: str | None) -> dict | None:
    if not rel:
        return None
    m = read_json(src.path(rel))
    if m is None:
        return dict(file=rel, available=False)
    cfg = m.get("config")
    return dict(file=rel, available=True, experiment=m.get("experiment"), source=m.get("source"),
                python=m.get("python"), numpy=m.get("numpy"), seeds=m.get("seeds"),
                runtime_seconds=m.get("runtime_seconds"), config_keys=sorted(cfg) if isinstance(cfg, dict) else None)


# ---- Experiment 005 runs ------------------------------------------------------------------------------
def parse_run(run_dir: Path, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    events, bad = read_jsonl(run_dir / "events.jsonl")
    start = next((e for e in events if e.get("kind") == "run_start"), None)
    end = next((e for e in reversed(events) if e.get("kind") == "run_end"), None)
    end_source = "run_end event"
    if end is None:                                   # fallback written when the run_end event could not be appended
        fb = read_json(run_dir / "run_end.json")
        if isinstance(fb, dict) and fb.get("kind") == "run_end":
            end, end_source = fb, "run_end.json (fallback: the run_end event could not be appended to the log)"
    tel = [e for e in events if e.get("kind") == "telemetry_error"]
    tel_count = max(sum(int(e.get("failed_writes") or 0) for e in tel), int((end or {}).get("telemetry_error_count") or 0))
    rows_complete = (end or {}).get("rows_complete", tel[-1].get("rows_complete") if tel else True)
    pools = [e for e in events if e.get("kind") == "pool_start"]
    done = {e["idx"]: e for e in events if e.get("kind") == "job_done"}
    starts = {e["idx"]: e for e in events if e.get("kind") == "job_start"}
    errors = [e for e in events if e.get("kind") == "job_error"]
    beats = [e for e in events if e.get("kind") == "heartbeat"]
    phases = [e for e in events if e.get("kind") == "phase"]
    last_t = max((e.get("t", 0) for e in events), default=None)
    hb = (start or {}).get("heartbeat_s") or 10.0
    stale_after = max(MIN_STALE_S, 6 * float(hb))
    if end is not None:
        status, status_basis = end.get("status", "unknown"), end_source
    elif start is None:
        status, status_basis = "unreadable", ("no run_start event" + (f"; {bad} unparseable line(s)" if bad else ""))
    elif last_t is not None and now - last_t <= stale_after:
        status, status_basis = "running", f"last event {now - last_t:.0f} s ago (threshold {stale_after:.0f} s)"
    else:
        silent = f"no final status and no event for {now - last_t:.0f} s (threshold {stale_after:.0f} s)"
        if tel_count:
            status = "telemetry_failure"
            status_basis = (f"{silent}; {tel_count} telemetry write failure(s) were recorded before the log went "
                            "silent, so the run may still be computing: check the process before calling it interrupted")
        elif bad:
            status = "corrupted_log"
            status_basis = (f"{silent}; {bad} unparseable line(s) in the event log: the log is incomplete, "
                            "and no completion can be claimed from it")
        else:
            status = "stale"
            status_basis = (f"{silent}: the process was killed or crashed, or its telemetry stopped writing without "
                            "recording why; the log cannot tell which, so no completion is claimed")
    total = sum(p.get("n_jobs", 0) for p in pools) if pools else None
    errored = {e.get("idx") for e in errors}
    open_jobs = sorted(i for i in starts if i not in done and i not in errored)
    # Started jobs with no result. Only a live run has jobs "in flight"; after a run ends (or goes stale)
    # the same jobs are reported as unfinished, never as still running.
    in_flight = open_jobs if status == "running" else []
    unfinished = [] if status == "running" else open_jobs
    seeds_done = sorted({e.get("key", {}).get("seed") for e in done.values() if e.get("key", {}).get("seed") is not None})
    last_done = max(done.values(), key=lambda e: e.get("t", 0)) if done else None
    s = start or {}
    return dict(
        run_id=run_dir.name, dir=str(run_dir), stage=s.get("stage"), fixture=bool(s.get("fixture", False)),
        schema_ok=all(e.get("schema") == TELEMETRY_SCHEMA for e in events), bad_lines=bad,
        started_utc=s.get("utc"), started_t=s.get("t"), ended_utc=(end or {}).get("utc"),
        # elapsed runs to run_end, or to now while running; a stale run is measured to its last event only
        elapsed_s=((end or {}).get("t") or (now if status == "running" else last_t)) - s["t"] if s.get("t") else None,
        status=status, status_basis=status_basis, last_event_t=last_t,
        last_event_age_s=(now - last_t) if last_t else None,
        protocol=dict(lock_commit=s.get("prereg_lock_commit"), config_sha256=s.get("config_sha256"),
                      source=s.get("source"), model_hashes_match=s.get("model_hashes_match"),
                      python=s.get("python"), numpy=s.get("numpy"), cma=s.get("cma"), workers=s.get("workers"),
                      argv=s.get("argv"), inputs=s.get("inputs"), environment=s.get("environment"),
                      preflight=s.get("preflight")),
        integrity=dict(ok=not bad and not tel_count and bool(rows_complete), bad_lines=bad,
                       telemetry_failed_writes=tel_count, rows_complete=bool(rows_complete),
                       telemetry_errors=((end or {}).get("telemetry_errors") or
                                         [x for e in tel for x in (e.get("recent") or [])])[:20],
                       final_status_source=end_source if end is not None else None),
        jobs_total=total, jobs_done=len(done) if pools else None,
        progress=(len(done) / total) if total else None,
        in_flight=[dict(idx=i, key=starts[i].get("key"), worker_pid=starts[i].get("worker_pid"),
                        running_s=now - starts[i].get("started_t", now) if status == "running" else None)
                   for i in in_flight][:32],
        unfinished=[dict(idx=i, key=starts[i].get("key"), worker_pid=starts[i].get("worker_pid")) for i in unfinished][:32],
        seeds_with_completed_job=seeds_done,
        last_completed=dict(idx=last_done["idx"], key=last_done.get("key"), summary=last_done.get("summary"))
        if last_done else None,
        phase=phases[-1].get("name") if phases else None,
        heartbeat=beats[-1] if beats else None,
        errors=[dict(idx=e.get("idx"), key=e.get("key"), error_type=e.get("error_type"), message=e.get("message"),
                     traceback=e.get("traceback"), utc=e.get("utc")) for e in errors],
        end_message=(end or {}).get("message"),
        outcome=(end or {}).get("outcome"),
        result_file=(end or {}).get("result_file"),
        result_sha256=(end or {}).get("result_sha256"),
        has_result_copy=(run_dir / "result.json").exists(),
        n_events=len(events),
    )


def run_jobs(run_dir: Path) -> list:
    """Per-job summaries (job_done events) in job order."""
    events, _ = read_jsonl(run_dir / "events.jsonl")
    return sorted(([dict(idx=e["idx"], key=e.get("key"), summary=e.get("summary"), wall_s=e.get("wall_s"), utc=e.get("utc"))
                    for e in events if e.get("kind") == "job_done"]), key=lambda r: r["idx"])


def run_log(run_dir: Path, n: int = 60) -> list:
    events, _ = read_jsonl(run_dir / "events.jsonl")
    out = []
    for e in events[-n:]:
        brief = {k: v for k, v in e.items() if k in ("utc", "kind", "idx", "key", "status", "name", "message",
                                                     "error_type", "jobs_done", "jobs_total", "n_jobs")}
        out.append(brief)
    return out


def list_runs(src: Source, now: float | None = None) -> list:
    root = src.exp005() / "runs"
    if not root.is_dir():
        return []
    runs = [parse_run(d, now) for d in sorted(root.iterdir()) if d.is_dir()]
    return sorted(runs, key=lambda r: r.get("started_t") or 0, reverse=True)


# ---- Experiment 005 gate status (observation of recorded files only) ----------------------------------
def _cat(text: str | None) -> str:
    if not text:
        return "none"
    t = text.upper()
    if t.startswith(("PASS", "LEARNING DEMONSTRATED", "PROCEED")):
        return "pass"
    if t.startswith(("FAIL", "KILL", "STOP: ARCHITECTURE")):
        return "fail"
    if t.startswith(("INCONCLUSIVE", "ALARM", "UNINTERPRETABLE", "STOP_REPORT")):
        return "inconclusive"
    return "none"


def recorded_verdict(stage: str, result: dict | None) -> dict | None:
    """Quote the decision fields a completed stage recorded. Nothing is recomputed."""
    if result is None:
        return None
    if stage == "g4":
        return dict(text="descriptive (no verdict by design)", category="descriptive", fields={})
    if stage == "g2_planted":
        v = result.get("validity") or {}
        parts = [f"{lv}: validated={x.get('valid')} ({x.get('successes')} successes, {x.get('constructible')} constructible)"
                 for lv, x in v.items()]
        return dict(text="; ".join(parts) or None, category="descriptive", fields=dict(validity=v))
    if stage == "g2":
        outs = result.get("outcomes") or {}
        b = (outs.get("none:b_all") or {}).get("verdict")
        a = (outs.get("none:a_output_only") or {}).get("verdict")
        gate = result.get("gate")
        return dict(text=f"(b) {b}; (a) {a}; gate: {gate}", category=_cat(b), fields=dict(outcomes=outs, gate=gate))
    if stage == "g2_secondary":
        return dict(text="descriptive (re-burn-in sensitivity)", category="descriptive", fields={})
    if stage == "g3_dev":
        return dict(text=f"selected eta by sigma: {result.get('eta_by_sigma')}", category="descriptive",
                    fields=dict(eta_by_sigma=result.get("eta_by_sigma")))
    if stage == "g3":
        o = result.get("outcome") or {}
        sset = o.get("sigma_set_for_g5")
        text = None if sset is None else (f"passed at sigma {sset}" if sset else "passed at no sigma")
        return dict(text=text, category=("pass" if sset else "fail") if sset is not None else "none", fields=dict(outcome=o))
    if stage == "g5_dev":
        return dict(text=f"selected cell (eta, sigma): {result.get('cell')}", category="descriptive",
                    fields=dict(cell=result.get("cell")))
    if stage == "g5":
        an = result.get("analysis") or {}
        d = an.get("decision")
        return dict(text=d, category=_cat(d), fields=dict(analysis=an, supervised_n_pass=result.get("supervised_n_pass")))
    return None


def stage_file_record(src: Source, stage: str) -> dict:
    """What is on disk for a stage: the result file, the hash its manifest recorded and the run that produced it.
    Read and compared only; nothing scientific is recomputed."""
    f, mf = src.exp005() / f"{stage}.json", src.exp005() / f"manifest_{stage}.json"
    man = read_json(mf) if mf.exists() else None
    rec = (man or {}).get("result_sha256")
    actual = file_sha256(f) if f.exists() else None
    return dict(stage=stage, exists=f.exists(), path=f"results/experiment_005/{stage}.json", sha256=actual,
                manifest_exists=man is not None, recorded_sha256=rec,
                matches_manifest=(actual == rec) if (actual and rec) else None,
                produced_by_run=((man or {}).get("telemetry") or {}).get("run_id"),
                inputs=(man or {}).get("inputs"))


def gate_status(src: Source, exp: dict, runs: list) -> dict:
    """Lifecycle of a gate from its runs and files. The latest run decides the displayed state: a failed,
    interrupted, stale, refused or telemetry-failed latest run is shown as such even when an older completed run's
    result file is still on disk (that file is reported separately, with the run that produced it)."""
    stages = exp.get("stages") or []
    stage_files = {s: read_json(src.exp005() / f"{s}.json") for s in stages}
    files = {s: stage_file_record(src, s) for s in stages}
    stage_runs = [r for r in runs if r.get("stage") in stages]          # newest first
    running = [r for r in stage_runs if r["status"] == "running"]
    latest = stage_runs[0] if stage_runs else None
    last_ok = next((r for r in stage_runs if r["status"] == "completed"), None)
    final = exp.get("decision_stage") or (stages[-1] if stages else None)
    ffile = files.get(final) or {}
    origin = (f" (produced by run {ffile['produced_by_run']})" if ffile.get("produced_by_run") else
              " (no telemetry run recorded for it)") if ffile.get("exists") else ""
    if running:
        lifecycle, basis = "running", f"run {running[0]['run_id']} is running"
    elif latest is not None and latest["status"] != "completed":
        lifecycle = latest["status"]
        basis = f"latest run {latest['run_id']} ({latest['stage']}): {latest['status']}"
        if ffile.get("exists"):
            basis += f"; {ffile['path']} is still the result of an earlier run{origin}, not of the latest run"
    elif final and stage_files.get(final) is not None:
        lifecycle, basis = "completed", f"{ffile['path']} exists{origin}"
    else:
        lifecycle, basis = _prerequisite(src, exp)
        if latest is not None:
            basis += f"; latest run {latest['run_id']} ({latest['stage']}) completed"
    for st, fr in files.items():
        if fr["exists"] and fr["matches_manifest"] is False:
            basis += f"; WARNING {fr['path']} does not match the hash recorded in its manifest"
    verdict = None
    for s in reversed(stages):
        if stage_files.get(s) is not None and s not in ("g2_secondary",):
            verdict = recorded_verdict(s, stage_files[s])
            if verdict:
                verdict["source"] = f"results/experiment_005/{s}.json"
                verdict["source_run"] = files[s]["produced_by_run"]
                verdict["from_latest_run"] = (latest is not None and files[s]["produced_by_run"] == latest["run_id"])
                break
    return dict(lifecycle=lifecycle, basis=basis, verdict=verdict,
                stage_files={s: f is not None for s, f in stage_files.items()}, files=files,
                latest_run=dict(run_id=latest["run_id"], stage=latest["stage"], status=latest["status"]) if latest else None,
                last_completed_run=dict(run_id=last_ok["run_id"], stage=last_ok["stage"]) if last_ok else None,
                runs=[r["run_id"] for r in stage_runs])


def _prerequisite(src: Source, exp: dict) -> tuple[str, str]:
    eid = exp["id"]
    r = lambda s: read_json(src.exp005() / f"{s}.json")
    if eid == "005.G4":
        return "pending", "awaiting explicit researcher authorisation"
    if eid == "005.G2-planted":
        return ("pending", "G4 completed; awaiting authorisation") if r("g4") is not None else ("blocked", "runs after G4")
    if eid == "005.G2":
        return ("pending", "G2-planted completed; awaiting authorisation") if r("g2_planted") is not None \
            else ("blocked", "needs G2-planted (optimiser validity)")
    if eid == "005.G3":
        g2 = r("g2")
        if g2 is None:
            return "blocked", "needs the G2 gate"
        return ("pending", "G2 gate recorded PROCEED_G3") if g2.get("gate") == "PROCEED_G3" \
            else ("stopped", f"not run: G2 gate recorded '{g2.get('gate')}'")
    if eid == "005.G5":
        g3 = r("g3")
        if g3 is None:
            return "blocked", "needs G3"
        sset = (g3.get("outcome") or {}).get("sigma_set_for_g5")
        return ("pending", f"G3 passed at sigma {sset}") if sset else ("stopped", "not run: G3 passed at no sigma")
    return "blocked", "unknown prerequisite"


# ---- top-level state ----------------------------------------------------------------------------------
def experiment_view(src: Source, exp: dict, runs: list) -> dict:
    v = dict(exp)
    v["metrics"] = [resolve_metric(src, m) for m in exp.get("metrics", [])]
    v["plots"] = [dict(file=p, available=src.path(p).exists()) for p in exp.get("plots", [])]
    v["manifest_record"] = manifest_record(src, exp.get("manifest"))
    if exp.get("stages"):
        g = gate_status(src, exp, runs)
        v["lifecycle"], v["lifecycle_basis"] = g["lifecycle"], g["basis"]
        v["verdict"], v["stage_files"], v["runs"] = g["verdict"], g["stage_files"], g["runs"]
        v["files"], v["latest_run"], v["last_completed_run"] = g["files"], g["latest_run"], g["last_completed_run"]
        if v["verdict"]:
            v["verdict"]["verified"] = True   # quoted directly from the stage file it names
    else:
        v["verdict"] = check_verdict(src, exp.get("verdict"))
        v["lifecycle_basis"] = "registry (historical record)" if exp.get("lifecycle") == "completed" else "registry"
    return v


def overview(experiments: list) -> dict:
    lc = [e["lifecycle"] for e in experiments]
    cats = [(e.get("verdict") or {}).get("category", "none") for e in experiments]
    return dict(total=len(experiments), completed=lc.count("completed"), running=lc.count("running"),
                pending=lc.count("pending"), blocked=lc.count("blocked"),
                stopped=lc.count("stopped"),
                interrupted=sum(x in ("interrupted", "stale", "telemetry_failure", "corrupted_log", "refused") for x in lc),
                failed_runs=lc.count("failed"), proposed=lc.count("proposed"), draft=lc.count("draft"),
                passed=cats.count("pass"), failed=cats.count("fail"), inconclusive=cats.count("inconclusive"),
                iterate=cats.count("iterate"), descriptive=cats.count("descriptive"))


def state(src: Source, now: float | None = None) -> dict:
    reg = load_registry()
    runs = list_runs(src, now)
    exps = [experiment_view(src, e, runs) for e in reg["experiments"]]
    warnings = []
    if not src.fixture and any(r["fixture"] for r in runs):
        warnings.append("A run flagged as a TEST FIXTURE was found in the real results directory.")
    if any(not r["schema_ok"] for r in runs):
        warnings.append("Some run logs have an unexpected schema.")
    if any(r["bad_lines"] for r in runs):
        warnings.append("Some run logs contain unparseable lines (e.g. truncated by a crash); they were skipped "
                        "and the affected runs are marked as having an incomplete log.")
    for r in runs:
        if r["integrity"]["telemetry_failed_writes"]:
            warnings.append(f"Run {r['run_id']}: {r['integrity']['telemetry_failed_writes']} telemetry write failure(s) "
                            "recorded; its event log is incomplete (the computation itself is unaffected).")
    for e in exps:
        for fr in (e.get("files") or {}).values():
            if fr["exists"] and fr["matches_manifest"] is False:
                warnings.append(f"{fr['path']} does not match the result hash recorded in its manifest.")
        lr = e.get("latest_run")
        if lr and lr["status"] not in ("completed", "running") and any(fr["exists"] for fr in (e.get("files") or {}).values()):
            warnings.append(f"{e['id']}: the latest run ({lr['status']}) did not complete; the result file on disk "
                            "is from an earlier run.")
    stages = [r["stage"] for r in runs if r["status"] == "completed"]
    for s in sorted({x for x in stages if stages.count(x) > 1}):
        warnings.append(f"Stage {s} has more than one completed run; the stage file holds the last one.")
    return dict(
        mode="fixture" if src.fixture else "real", data_root=str(src.data_root),
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now or time.time())),
        git=git_head(), lock_commit=lock_commit(), repository=reg.get("repository"),
        overview=overview(exps), experiments=exps, runs=runs, warnings=warnings,
        categories=reg.get("categories"),
    )


def compare(src: Source, a: str, b: str) -> dict:
    root = src.exp005() / "runs"
    for rid in (a, b):                         # run ids name a directory directly under runs/, nothing else
        d = root / rid
        if not rid or "/" in rid or "\\" in rid or rid in (".", "..") or not d.is_dir() or d.parent != root:
            return dict(comparable=False, reasons=[f"unknown run {rid!r}"], a=None, b=None)
    ra, rb = parse_run(root / a), parse_run(root / b)
    reasons = []
    if ra["stage"] != rb["stage"]:
        reasons.append(f"different stages ({ra['stage']} vs {rb['stage']})")
    for k in ("lock_commit", "config_sha256"):
        if ra["protocol"].get(k) != rb["protocol"].get(k) or ra["protocol"].get(k) is None:
            reasons.append(f"different or missing {k}")
    if ra["fixture"] != rb["fixture"]:
        reasons.append("one run is a test fixture")
    if reasons:
        return dict(comparable=False, reasons=reasons, a=ra, b=rb)
    ja = {json.dumps(j["key"], sort_keys=True): j for j in run_jobs(root / a)}
    jb = {json.dumps(j["key"], sort_keys=True): j for j in run_jobs(root / b)}
    rows = [dict(key=json.loads(k), a=(ja.get(k) or {}).get("summary"), b=(jb.get(k) or {}).get("summary"))
            for k in sorted(set(ja) | set(jb))]
    return dict(comparable=True, reasons=[], a=ra, b=rb, rows=rows)


def run_detail(src: Source, run_id: str) -> dict | None:
    d = src.exp005() / "runs" / run_id
    if not d.is_dir() or d.parent != src.exp005() / "runs":
        return None
    r = parse_run(d)
    r["jobs"] = run_jobs(d)
    r["log"] = run_log(d)
    res = read_json(d / "result.json")
    r["recorded_verdict"] = recorded_verdict(r["stage"], res) if res is not None else None
    r["files"] = [f"results/experiment_005/runs/{run_id}/{p.name}" for p in sorted(d.iterdir()) if p.is_file()]
    return r
