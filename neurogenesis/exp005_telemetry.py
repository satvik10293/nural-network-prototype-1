"""Experiment 005 execution telemetry: append-only per-job event log, heartbeat and crash-safe job records.

Observational only. Nothing here touches model state, RNG streams, seeds, thresholds or statistics:
- jobs are the same functions with the same arguments as without telemetry;
- results are returned in job order, exactly as `ProcessPoolExecutor.map` returns them;
- the only additions are writes to files under results/experiment_005/runs/<run_id>/.

Files per run (all append-only, one JSON object per line, flushed and fsync'ed per record):
- events.jsonl: run_start, pool_start, job_start, job_done, job_error, heartbeat, phase, run_end;
- rows.jsonl:   the full result row of every completed job, written BEFORE its job_done event, so a crash
                in a later job never loses a completed job;
- result.json / manifest.json: copies of the stage outputs, written by exp005.main at the end of a run;
- run_end.json: written only if the run_end event itself could not be appended (fallback final status).

Telemetry failures never stop or alter the science. A failed write (disk full, I/O error, a dead file handle) is
caught, counted, printed to stderr, and reported as a `telemetry_error` event as soon as a write succeeds again, and
in run_end (`telemetry_error_count`, `telemetry_errors`, `rows_complete`). The heartbeat thread survives its own
write failures and keeps trying. A record cut off mid-write is terminated before the next record is appended, so it
costs exactly one unparseable line (which readers count and report) and never corrupts the following record.

Status a reader may infer (the dashboard does this; this module never does):
- run_end present  -> its status (completed / failed / interrupted / refused);
- no run_end and the last event is recent -> running;
- no run_end and no event for several heartbeat periods -> stale (killed or crashed, or telemetry stopped writing;
  the log cannot tell which); telemetry_failure if telemetry_error events were recorded before the silence;
  corrupted_log if the silent log also holds unparseable lines.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .experiment_runner import to_jsonable

SCHEMA = "neurogenesis.exp005.telemetry/1"
HEARTBEAT_S = 10.0
_MAX_CURVE = 200
_MAX_ERRORS = 20


def utc_iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class JsonlLog:
    """Append-only JSON-lines file. One open/append/flush/fsync per record: a record is either fully on disk or
    (after a crash or failed write mid-record) a truncated line, which readers must skip and report. If the file
    does not end with a newline (a previous record was cut off), a newline is written first, so the cut-off record
    stays a single bad line and the new record is intact."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def append(self, obj: dict) -> None:
        line = (json.dumps(to_jsonable(obj), separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            with open(self.path, "ab+") as f:
                f.seek(0, os.SEEK_END)
                if f.tell() > 0:
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        line = b"\n" + line
                f.write(line)
                f.flush()
                os.fsync(f.fileno())


# ---- worker side ------------------------------------------------------------------------------------
_Q = None


def _worker_init(q) -> None:
    global _Q
    _Q = q


def _traced(fn, idx, job):
    """Runs fn(job) unchanged; reports (idx, pid, start time) to the parent first, and also returns the start
    time with the row (the live notification can arrive after the result)."""
    t = time.time()
    if _Q is not None:
        _Q.put((idx, os.getpid(), t))
    return t, fn(job)


def _probe_job(args):
    """NON-SCIENTIFIC probe used only to test the telemetry path (tests, dashboard fixtures).
    args = (index, sleep_s, fail). Never used by any Experiment 005 stage."""
    i, sleep_s, fail = args
    t0 = time.process_time()
    time.sleep(sleep_s)
    if fail:
        raise RuntimeError(f"probe job {i} failed on purpose")
    return dict(probe=True, index=int(i), value=float(i) * 0.01, cpu_s=time.process_time() - t0)


def summarise_row(row) -> dict:
    """Scalar fields of a result row (plus a learning curve or restart objectives when present). A copy of
    recorded values: nothing is computed from them."""
    if not isinstance(row, dict):
        return {}
    out = {k: v for k, v in row.items() if v is None or isinstance(v, (bool, int, float, str))}
    curve = row.get("curve")
    if isinstance(curve, list) and len(curve) <= _MAX_CURVE:
        out["curve"] = curve
    runs = row.get("runs")
    if isinstance(runs, list) and runs and isinstance(runs[0], dict) and "fbest" in runs[0]:
        out["restart_fbest"] = [r.get("fbest") for r in runs]
        out["restart_evals"] = [r.get("evals") for r in runs]
    return out


class Run:
    """One execution of one Experiment 005 stage."""

    def __init__(self, out_dir: Path, stage: str, meta: dict | None = None, fixture: bool = False,
                 heartbeat_s: float = HEARTBEAT_S):
        self.t0 = time.time()
        stamp = datetime.fromtimestamp(self.t0, timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.id = f"{stage}__{stamp}__{os.getpid()}"
        self.stage = stage
        self.dir = Path(out_dir) / "runs" / self.id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.events = JsonlLog(self.dir / "events.jsonl")
        self.rows = JsonlLog(self.dir / "rows.jsonl")
        self._state = threading.RLock()
        self.jobs_total = 0
        self.done: set[int] = set()
        self.started: dict[int, float] = {}
        self.cpu_done = 0.0
        self._ended = False
        self.heartbeat_s = float(heartbeat_s)
        self._err_lock = threading.Lock()
        self.telemetry_errors: list[dict] = []        # first _MAX_ERRORS failures, kept for run_end
        self.telemetry_error_count = 0
        self._unreported = 0                          # failures not yet reported in a telemetry_error event
        self.rows_complete = True
        self.emit("run_start", stage=stage, pid=os.getpid(), host_platform=platform.platform(),
                  heartbeat_s=self.heartbeat_s, fixture=bool(fixture), **(meta or {}))
        self._stop = threading.Event()
        self._hb = threading.Thread(target=self._heartbeat, name="exp005-heartbeat", daemon=True)
        self._hb.start()

    # ---- low level ----
    def emit(self, kind: str, **fields) -> bool:
        """Append one event. Never raises on a write failure (the science must not depend on logging): the failure
        is recorded and reported later. Returns whether the event reached the log."""
        t = time.time()
        try:
            self.events.append(dict(schema=SCHEMA, kind=kind, t=t, utc=utc_iso(t), run_id=self.id, **fields))
        except Exception as e:
            self._telemetry_failed("events.jsonl", kind, e)
            return False
        self._report_errors()
        return True

    def _telemetry_failed(self, target: str, kind: str, exc: BaseException) -> None:
        with self._err_lock:
            self.telemetry_error_count += 1
            self._unreported += 1
            if len(self.telemetry_errors) < _MAX_ERRORS:
                self.telemetry_errors.append(dict(utc=utc_iso(time.time()), target=target, kind=kind,
                                                  error=f"{type(exc).__name__}: {exc}"))
        try:
            print(f"[exp005 telemetry] write to {target} failed ({kind}): {type(exc).__name__}: {exc}", file=sys.stderr)
        except Exception:
            pass

    def _report_errors(self) -> None:
        """After a successful write, report failures that happened since the last report (one event)."""
        with self._err_lock:
            n, self._unreported = self._unreported, 0
            recent = list(self.telemetry_errors[-5:])
            total = self.telemetry_error_count
        if n:
            t = time.time()
            try:
                self.events.append(dict(schema=SCHEMA, kind="telemetry_error", t=t, utc=utc_iso(t), run_id=self.id,
                                        failed_writes=n, total_failed_writes=total, recent=recent,
                                        rows_complete=self.rows_complete))
            except Exception:
                with self._err_lock:
                    self._unreported += n

    def _heartbeat(self) -> None:
        """Survives its own failures: a failed snapshot or write is recorded and the next period tries again."""
        while not self._stop.wait(self.heartbeat_s):
            try:
                self.emit("heartbeat", **self._snapshot())
            except Exception as e:                          # snapshot failure; emit itself never raises
                self._telemetry_failed("heartbeat", "heartbeat", e)

    def _snapshot(self) -> dict:
        with self._state:
            in_flight = sorted(i for i in self.started if i not in self.done)
            snap = dict(jobs_done=len(self.done), jobs_total=self.jobs_total, in_flight=in_flight[:32],
                        n_in_flight=len(in_flight), cpu_s_done=self.cpu_done,
                        elapsed_s=time.time() - self.t0)
        try:
            from .metrics import peak_rss_mb
            snap["main_peak_rss_mb"] = peak_rss_mb()
        except Exception:
            snap["main_peak_rss_mb"] = None
        snap["loadavg"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
        return snap

    def phase(self, name: str, **fields) -> None:
        self.emit("phase", name=name, **fields)

    # ---- per job ----
    def _key(self, job, fields) -> dict:
        if not isinstance(job, (tuple, list)):
            return {}
        return {f: job[k] for k, f in enumerate(fields) if k < len(job)}

    def _job_start(self, gidx, key, pid, t) -> None:
        with self._state:
            self.started[gidx] = t
        self.emit("job_start", idx=gidx, key=key, worker_pid=pid, started_t=t)

    def _job_done(self, gidx, key, row, started_t=None) -> None:
        now = time.time()
        try:
            self.rows.append(dict(idx=gidx, key=key, row=row))       # persisted before the event
        except Exception as e:
            self.rows_complete = False
            self._telemetry_failed("rows.jsonl", "row", e)
        cpu = row.get("cpu_s") if isinstance(row, dict) else None
        with self._state:
            self.done.add(gidx)
            if isinstance(cpu, (int, float)):
                self.cpu_done += float(cpu)
            st = started_t if started_t is not None else self.started.get(gidx)
            n_done, total = len(self.done), self.jobs_total
        self.emit("job_done", idx=gidx, key=key, summary=summarise_row(row),
                  wall_s=(now - st) if st is not None else None, jobs_done=n_done, jobs_total=total)

    def _job_error(self, gidx, key, exc: BaseException) -> None:
        self.emit("job_error", idx=gidx, key=key, error_type=type(exc).__name__, message=str(exc),
                  traceback="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))

    def map(self, fn, jobs, workers: int, fields=()) -> list:
        """Same results, same order as ProcessPoolExecutor(workers).map(fn, jobs) (workers <= 0: in-process,
        in job order). Spawned workers, so no fork happens while the heartbeat thread runs."""
        jobs = list(jobs)
        with self._state:
            offset = self.jobs_total
            self.jobs_total += len(jobs)
        self.emit("pool_start", fn=getattr(fn, "__name__", str(fn)), n_jobs=len(jobs), offset=offset,
                  workers=int(workers), fields=list(fields), jobs_total=self.jobs_total)
        results = [None] * len(jobs)
        if workers <= 0:
            for i, job in enumerate(jobs):
                key = self._key(job, fields)
                self._job_start(offset + i, key, os.getpid(), time.time())
                try:
                    row = fn(job)
                except BaseException as e:
                    self._job_error(offset + i, key, e)
                    raise
                results[i] = row
                self._job_done(offset + i, key, row)
            return results
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        keys = [self._key(job, fields) for job in jobs]

        def listen():
            while True:
                item = q.get()
                if item is None:
                    return
                i, pid, t = item
                with self._state:     # held across check and emit: job_start is never written after job_done
                    if (offset + i) not in self.done:
                        self._job_start(offset + i, keys[i], pid, t)

        lt = threading.Thread(target=listen, name="exp005-job-start", daemon=True)
        lt.start()
        try:
            with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_worker_init, initargs=(q,)) as ex:
                futs = {ex.submit(_traced, fn, i, job): i for i, job in enumerate(jobs)}
                for fut in as_completed(futs):
                    i = futs[fut]
                    try:
                        t_start, row = fut.result()
                    except BaseException as e:
                        self._job_error(offset + i, keys[i], e)
                        ex.shutdown(wait=True, cancel_futures=True)
                        raise
                    results[i] = row
                    self._job_done(offset + i, keys[i], row, t_start)
        finally:
            q.put(None)
            lt.join(timeout=10)
        return results

    def end(self, status: str, **fields) -> None:
        """Final status. Never raises. If the run_end event cannot be appended, the same record is written
        atomically to run_end.json; if that fails too, the run will read as stale and stderr says why."""
        if self._ended:
            return
        self._ended = True
        self._stop.set()
        self._hb.join(timeout=self.heartbeat_s + 5)
        try:
            snap = self._snapshot()
        except Exception as e:
            snap = dict(snapshot_error=f"{type(e).__name__}: {e}")
        with self._err_lock:
            errs = dict(telemetry_error_count=self.telemetry_error_count, telemetry_errors=list(self.telemetry_errors),
                        rows_complete=self.rows_complete)
        rec = dict(status=status, wall_s=time.time() - self.t0, **snap, **errs, **fields)
        if self.emit("run_end", **rec):
            return
        with self._err_lock:                       # include the failure of the run_end event itself
            rec.update(telemetry_error_count=self.telemetry_error_count,
                       telemetry_errors=list(self.telemetry_errors))
        try:
            from .experiment_runner import save_json
            t = time.time()
            save_json(self.dir / "run_end.json", dict(schema=SCHEMA, kind="run_end", t=t, utc=utc_iso(t),
                                                      run_id=self.id, fallback=True, **rec))
        except Exception as e:
            try:
                print(f"[exp005 telemetry] final status {status!r} could not be recorded: {type(e).__name__}: {e}",
                      file=sys.stderr)
            except Exception:
                pass
