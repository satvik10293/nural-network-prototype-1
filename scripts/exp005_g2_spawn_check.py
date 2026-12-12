"""Smoke check, NOT a registered stage: G2 job results are identical in-process and in the spawned telemetry pool.

Two level (a) G2 jobs at the full registered budget (60,000 evaluations) on seeds 9001 (the timing seed) and 9002,
both outside the dev and confirmatory sets. Compared: in-process; spawned pool with 1 worker (jobs back to back in
one process, so leaked global RNG state would show); spawned pool with 2 workers. cpu_s is excluded from the hash.
Writes results/experiment_005/telemetry_g2_spawn_check.json. About 3 minutes.
"""
import hashlib, json, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, ".")
from neurogenesis import exp005 as E
from neurogenesis.exp005_telemetry import Run

def strip(r):
    r = dict(r); r.pop("cpu_s", None); r.pop("wall_s", None)
    r["runs"] = [{k: v for k, v in x.items() if k not in ("cpu_s", "wall_s", "time_s")} for x in r.get("runs", [])]
    return r

def h(rows): return hashlib.sha256(json.dumps([strip(r) for r in rows], sort_keys=True, default=str).encode()).hexdigest()

if __name__ == "__main__":
    reg = set(E.CONFIG["seeds_dev"]) | set(E.CONFIG["seeds_confirm"])
    jobs = [(9001, "none", "a_output_only", False), (9002, "none", "a_output_only", False)]
    assert not ({j[0] for j in jobs} & reg)
    t = time.time(); base = [E.g2_job(j) for j in jobs]; tb = time.time() - t
    out = {"in_process": h(base), "in_process_s": round(tb, 1)}
    for w in (1, 2):
        with tempfile.TemporaryDirectory() as d:
            run = Run(Path(d), "smoke_g2", meta={}, fixture=True)
            t = time.time(); rows = run.map(E.g2_job, jobs, w, E.G2_FIELDS); run.end("completed")
            out[f"spawn_{w}w"] = h(rows); out[f"spawn_{w}w_s"] = round(time.time() - t, 1)
    out["identical"] = len({out["in_process"], out["spawn_1w"], out["spawn_2w"]}) == 1
    out["heldout_acc"] = [r.get("heldout_acc") for r in base]
    out["n_restarts"] = [len(r.get("runs", [])) for r in base]
    out["note"] = "smoke check, not a registered stage; seeds outside dev/confirm sets"
    Path("results/experiment_005/telemetry_g2_spawn_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
