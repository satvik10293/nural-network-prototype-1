"""Read-only integrity snapshot of Experiment 005's scientific surface (no stage runs, nothing is written
unless --out is given).

Records:
- sha256 of the model files and the scientific computation modules (raw bytes);
- sha256 of the source text of every top-level function and class in neurogenesis/exp005.py, so a diff
  between two snapshots shows exactly which functions changed;
- the CONFIG sha256 (exp005.config_sha256) and the preregistration CONFIG block sha256;
- registered seeds, sigma grid, G4 settings, G2 budgets and the decision thresholds.

    PYTHONPATH=. python scripts/exp005_integrity_snapshot.py [--out FILE] [--compare OTHER.json]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCIENCE_FILES = ("neurogenesis/neuron.py", "neurogenesis/synapse.py", "neurogenesis/network.py",
                 "neurogenesis/tasks.py", "neurogenesis/exp001b.py", "neurogenesis/metrics.py")
# Functions in exp005.py that are infrastructure (CLI, lock, provenance), not science. Everything else is science.
INFRA = {"model_file_hashes", "prereg_config_block", "prereg_lock_commit", "normalise_prereg", "check_lock",
         "_pool", "_phase", "_g2_secondary_job", "_load", "config_sha256", "_execute", "_run_meta", "main",
         "preflight", "verify_inputs", "_verify_upstream", "_git_blob_sha1", "_locked_blob_shas", "stage_manifest",
         "_write_stage_outputs"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def snapshot() -> dict:
    from neurogenesis import exp005 as X
    src = (ROOT / "neurogenesis/exp005.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            funcs[n.name] = sha(ast.get_source_segment(src, n).encode())
    prereg = (ROOT / "docs/EXPERIMENT_005_PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- CONFIG-BEGIN -->\s*```json\s*(.*?)```\s*<!-- CONFIG-END -->", prereg, re.S)
    C = X.CONFIG
    return dict(
        files={f: sha((ROOT / f).read_bytes()) for f in SCIENCE_FILES},
        exp005_science_functions={k: v for k, v in sorted(funcs.items()) if k not in INFRA},
        exp005_infra_functions={k: v for k, v in sorted(funcs.items()) if k in INFRA},
        config_sha256=X.config_sha256(),
        prereg_config_block_sha256=sha(m.group(1).encode()) if m else None,
        model_hashes_match=X.model_file_hashes() == X.MODEL_SHA256,
        registered=dict(seeds_confirm=C["seeds_confirm"], seeds_dev=C["seeds_dev"], sigma_grid=C["sigma_grid"],
                        g4=C["g4"], streams=C["streams"],
                        g2_budget=dict(maxfevals_per_restart=C["g2"]["maxfevals_per_restart"],
                                       restarts=C["g2"]["restarts"], total_evals_per_job=C["g2"]["total_evals_per_job"]),
                        g2_pass=C["g2"]["pass"], g2_fail=C["g2"]["fail"],
                        learning=C["learning"]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compare", type=Path)
    a = ap.parse_args()
    s = snapshot()
    if a.out:
        a.out.write_text(json.dumps(s, indent=1) + "\n")
    if a.compare:
        o = json.loads(a.compare.read_text())
        diffs = []
        for sect in ("files", "exp005_science_functions"):
            for k in sorted(set(s[sect]) | set(o[sect])):
                if s[sect].get(k) != o[sect].get(k):
                    diffs.append(f"{sect}:{k}")
        for k in ("config_sha256", "prereg_config_block_sha256", "model_hashes_match", "registered"):
            if s[k] != o[k]:
                diffs.append(k)
        print(json.dumps(dict(compared_with=str(a.compare), scientific_differences=diffs,
                              infra_functions_changed=sorted(k for k in set(s["exp005_infra_functions"]) | set(o["exp005_infra_functions"])
                                                             if s["exp005_infra_functions"].get(k) != o["exp005_infra_functions"].get(k))),
                         indent=1))
        sys.exit(1 if diffs else 0)
    if not a.out:
        print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
