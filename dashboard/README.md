# NEUROGENESIS research dashboard (phase 1, read-only)

```bash
python -m dashboard            # real results/ at http://127.0.0.1:8765/
```

```bash
python -m dashboard --fixtures /some/tmp/dir --port 8766   # TEST FIXTURE data, red banner on every page
```

Python standard library only. No build step, no external network requests.

## What it is

An observer of files already on disk. It reads:

- `dashboard/registry.json` (experiment metadata, protocol references, JSON pointers to metrics and verdicts);
- `results/**` (historical summaries and manifests; Experiment 005 stage files);
- `results/experiment_005/runs/<run_id>/events.jsonl` and `rows.jsonl`, written by `neurogenesis/exp005_telemetry.py` when an approved stage runs;
- `docs/*.md` (for verdict quotes);
- `.git/HEAD` and refs (read as files; no subprocess).

## What it is not

- It has no start, stop, rerun or edit controls. The server answers GET and HEAD only, and every other method returns 405.
- It binds to `127.0.0.1` only, and there is no option to change that. Requests with a Host header other than `127.0.0.1` or `localhost` get 403.
- It never computes a scientific decision. Verdicts are quoted from the file that recorded them. A "✓ quoted from source" mark means the dashboard re-read that file, or document, and found the same text. Otherwise the verdict is marked UNVERIFIED.
- It never fills gaps:
  - a metric it cannot find is shown as *unavailable*, not 0;
  - progress is shown only once a `pool_start` event records the job count;
  - statistics and decisions appear only after `run_end status=completed`.

## Status inference for Experiment 005 runs

| status | basis |
|---|---|
| completed / failed / interrupted / refused | the `run_end` event's `status` |
| running | no `run_end`, and the last event (heartbeat every 10 s) is at most max(60 s, 6 × heartbeat) old |
| completed / failed / interrupted / refused (fallback) | `run_end.json`, written when the `run_end` event itself could not be appended |
| telemetry_failure | no `run_end`, silent for longer than that, and telemetry write failures were recorded first: the process may still be computing, so check it before calling the run interrupted |
| corrupted_log | no `run_end`, silent, and the event log holds unparseable lines: no completion can be claimed from it |
| stale | no `run_end`, silent, no recorded telemetry failure and no bad line: killed or crashed (e.g. SIGKILL, power loss), or telemetry stopped without recording why. The dashboard cannot tell which |
| unreadable | no `run_start` event |

A gate's lifecycle is set in this order:

1. **running**, if any of its runs is running;
2. otherwise the **latest run's status**, if that run did not complete (failed, interrupted, refused, stale, telemetry_failure, corrupted_log), even when an older completed run's stage file is still on disk;
3. otherwise **completed**, if its decision-stage file exists;
4. otherwise **pending** (G4, awaiting authorisation), **blocked** (prerequisite stage file missing), or **stopped** (the recorded gate says not to proceed).

Each gate also shows:
- the latest run and the last completed run;
- for each stage file: the run that produced it, its SHA-256, whether it matches the hash in its manifest, and the upstream inputs it consumed (as recorded; nothing is recomputed);
- for each run: event-log integrity (unparseable lines, telemetry write failures, whether `rows.jsonl` is complete, where the final status came from) and the upstream inputs recorded at its start.

A quoted verdict names the run that produced it and whether that is the latest run.

## Test fixtures

`scripts/make_dashboard_fixtures.py` writes synthetic run logs with the real telemetry writer:

- every run has `fixture=true`;
- the lock commit is `ffff…`, the config hash is `fixture-config-*`, and metric values are linear ramps;
- the script refuses to write inside the repository's `results/`.

Serving a directory other than `results/` puts the dashboard in fixture mode. In fixture mode:

- every page carries a red "TEST FIXTURE — NOT RESEARCH DATA" banner;
- every API response carries `_mode` and `_banner`.

If a fixture-flagged run is ever found inside the real `results/`, a warning is shown.

```bash
python scripts/make_dashboard_fixtures.py progressed DIR     # completed, failed, interrupted, stale and telemetry-failure runs; a failed G4 rerun
```

```bash
python scripts/make_dashboard_fixtures.py inconclusive DIR   # G2 recorded INCONCLUSIVE; G3 stopped; a g5_dev run with a corrupted log
```

```bash
python scripts/make_dashboard_fixtures.py live DIR --jobs 40 --sleep 1.5   # a genuinely running run
```

## Tests

`dashboard/tests/test_dashboard.py` (run with `pytest dashboard/tests`; not part of Experiment 005's G1, which is `pytest tests`) checks:

- loopback binding, read-only HTTP, the Host check and path traversal;
- that the dashboard code imports no process-control module and writes no files;
- displayed metrics equal their JSON-pointer values, and real verdict quotes are verified;
- missing values show as `None`, not 0;
- fixture labelling;
- every run status, including a failed rerun after a completed run, telemetry failure, a corrupted log and a fallback final status;
- result-file hashes and manifest matches shown as recorded, with mismatches flagged;
- restart persistence;
- that the comparison view refuses runs with a different stage, lock or CONFIG hash.
