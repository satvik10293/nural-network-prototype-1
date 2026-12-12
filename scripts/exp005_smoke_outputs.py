"""Infrastructure check, NOT an Experiment 005 stage: hashes of the actual scientific outputs of the Experiment 005
job functions on the non-confirmatory smoke seed 9001 (the registered timing seed; outside the dev and confirmatory
sets). Used to show that infrastructure changes leave scientific outputs byte-identical.

Covers: g4_job for both memories x all 4 sigma values, g4_signal for both memories, learning_job for every arm
(short trial count via the job's own arguments is not possible, so the registered trial count is used), and one
full-budget level (a) g2_job. cpu_s/time fields are excluded from the hashes. About 2 minutes.

    PYTHONPATH=. python scripts/exp005_smoke_outputs.py [--out FILE]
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

from neurogenesis import exp005 as X  # noqa: E402
from neurogenesis.experiment_runner import to_jsonable  # noqa: E402

SMOKE = 9001
TIMING = {"cpu_s", "wall_s", "time_s"}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in TIMING}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def h(o) -> str:
    return hashlib.sha256(json.dumps(strip(to_jsonable(o)), sort_keys=True).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    assert SMOKE not in X.CONFIG["seeds_dev"] + X.CONFIG["seeds_confirm"]
    t0 = time.time()
    out = {}
    for m in ("none", "dual"):
        for si in range(len(X.CONFIG["sigma_grid"])):
            out[f"g4_job:{m}:{si}"] = h(X.g4_job((SMOKE, m, si)))
        out[f"g4_signal:{m}"] = h(X.g4_signal(SMOKE, m))
    for arm, eta in (("causal", 0.2), ("v03", 0.2), ("fixed", 0.2), ("shuffled", 0.2), ("supervised", 1.0),
                     ("shuffled_supervised", 1.0)):
        out[f"learning_job:{arm}"] = h(X.learning_job((SMOKE, arm, eta, 0.1)))
    out["g2_job:none:a_output_only"] = h(X.g2_job((SMOKE, "none", "a_output_only", False)))
    res = dict(note="infrastructure check on smoke seed 9001; not an Experiment 005 stage", outputs=out,
               combined_sha256=hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest(),
               seconds=round(time.time() - t0, 1))
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
