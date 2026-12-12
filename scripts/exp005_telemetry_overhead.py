"""Telemetry overhead and equivalence check for Experiment 005 (instrument check; NOT an experiment stage).

Uses only the timing/smoke seed 9001, which is outside every registered seed set. Measures:
1. the cost of one fsync'ed event write (micro-benchmark);
2. wall time of the same 16 learning jobs (4 workers) without telemetry (forked pool) and with telemetry
   (spawned pool + event log + heartbeat), alternating 3 times;
3. whether the job results are identical (timing fields excluded).

Writes results/experiment_005/telemetry_check.json. Temporary run directories are deleted afterwards.
Run:  PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python scripts/exp005_telemetry_overhead.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurogenesis import exp005 as X  # noqa: E402
from neurogenesis import exp005_telemetry as T  # noqa: E402
from neurogenesis.experiment_runner import save_json, to_jsonable  # noqa: E402

SMOKE = 9001


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in ("cpu_s",)}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def digest(rows) -> str:
    return hashlib.sha256(json.dumps(strip(to_jsonable(rows)), sort_keys=True).encode()).hexdigest()


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="exp005_telemetry_"))
    try:
        # 1. event write cost
        log = T.JsonlLog(tmp / "bench.jsonl")
        ev = dict(schema=T.SCHEMA, kind="job_done", idx=1, key=dict(seed=701, arm="causal", eta=0.2, sigma=0.1),
                  summary=dict(final_acc=0.25, curve=[[i * 100, 0.25] for i in range(16)], cpu_s=1.0))
        n = 500
        t0 = time.perf_counter()
        for _ in range(n):
            log.append(ev)
        us_per_event = (time.perf_counter() - t0) / n * 1e6

        # 2/3. same jobs with and without telemetry
        arms = ("causal", "v03", "supervised", "shuffled")
        jobs = [(SMOKE, arms[i % 4], (0.2, 1.0)[i % 2], (0.03, 0.1)[(i // 4) % 2]) for i in range(16)]
        off_t, on_t, digests = [], [], set()
        for rep in range(3):
            t = time.perf_counter()
            off = X._pool(X.learning_job, jobs, 4)
            off_t.append(time.perf_counter() - t)
            run = T.Run(tmp, f"overhead_{rep}")
            t = time.perf_counter()
            on = X._pool(X.learning_job, jobs, 4, run, X.LEARN_FIELDS)
            on_t.append(time.perf_counter() - t)
            run.end("completed")
            digests |= {digest(off), digest(on)}
            n_events = sum(1 for _ in open(run.dir / "events.jsonl"))
        g4_jobs = [(SMOKE, "none", 2), (SMOKE, "dual", 3)]
        run = T.Run(tmp, "equiv_g4")
        g4_same = digest(X._pool(X.g4_job, g4_jobs, 2)) == digest(X._pool(X.g4_job, g4_jobs, 2, run, X.G4_FIELDS))
        run.end("completed")
        out = dict(
            note="Instrument check on smoke seed 9001 (outside all registered seeds). Not an Experiment 005 stage.",
            cpus=os.cpu_count(), python=sys.version.split()[0],
            event_write_us=us_per_event,
            learning_jobs=len(jobs), workers=4,
            wall_s_without_telemetry=off_t, wall_s_with_telemetry=on_t,
            median_overhead_s=statistics.median(on_t) - statistics.median(off_t),
            median_overhead_pct=100 * (statistics.median(on_t) / statistics.median(off_t) - 1),
            events_per_run=n_events,
            learning_results_identical=len(digests) == 1, learning_result_sha256=sorted(digests),
            g4_results_identical=g4_same,
            g2_note="G2 equivalence is tested in tests/test_exp005_telemetry.py with a reduced budget",
        )
        save_json(ROOT / "results" / "experiment_005" / "telemetry_check.json", out)
        print(json.dumps(out, indent=1))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
