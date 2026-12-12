"""Reproducible experiment execution: manifests, seeding, result saving, CLI.

Usage (from repository root):
    python -m neurogenesis.experiment_runner exp001a
    python -m neurogenesis.experiment_runner network_dynamics
    python -m neurogenesis.experiment_runner exp001b [--seeds 20] [--skip-tuning]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import peak_rss_mb
from .neuron import MODEL_VERSION

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def git_revision() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return "unknown"
    status = run("status", "--porcelain", "--", "neurogenesis", "tests")
    return dict(commit=run("rev-parse", "HEAD"), source_dirty=bool(status))


def to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)          # "inf"/"nan" kept explicit, never silently dropped
    return obj


def json_bytes(obj: Any) -> bytes:
    """The exact bytes save_json writes (format unchanged: indent=1, insertion order, trailing newline, ASCII)."""
    return (json.dumps(to_jsonable(obj), indent=1, sort_keys=False) + "\n").encode("utf-8")


def save_json(path: Path, obj: Any) -> str:
    """Atomic JSON write; returns the sha256 of the bytes written.

    The object is serialised completely first, written to a unique temporary file in the destination directory,
    flushed and fsync'ed, and only then moved over the destination with os.replace (atomic on POSIX and on Windows
    within one volume). If any step fails the previous file is untouched and the temporary file is removed, so a
    destination is either the previous complete file or the new complete file, never a partial one. On POSIX the
    directory is fsync'ed afterwards so the rename itself survives power loss (not available on Windows).
    Bytes are LF-terminated on every platform (all existing results were written on Linux with LF)."""
    import hashlib
    import tempfile
    data = json_bytes(obj)                          # serialisation errors happen before anything touches disk
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            if os.name != "nt":                     # mkstemp creates 0600; keep the previous / usual mode
                os.fchmod(f.fileno(), (path.stat().st_mode & 0o777) if path.exists() else 0o644)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(5):                    # Windows: replace fails while a reader holds the file open
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    if os.name != "nt":
        try:
            dfd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass
    return hashlib.sha256(data).hexdigest()


def rng_for(seed: int, *stream: int) -> np.random.Generator:
    """Independent, reproducible stream per (seed, purpose...)."""
    return np.random.default_rng(np.random.SeedSequence([seed, *stream]))


def manifest(name: str, config: Any, seeds: list[int], started: float) -> dict:
    return dict(experiment=name, model_version=MODEL_VERSION, source=git_revision(),
                python=sys.version.split()[0], numpy=np.__version__, platform=platform.platform(),
                seeds=seeds, config=to_jsonable(config), runtime_seconds=time.time() - started,
                peak_rss_mb=peak_rss_mb(), blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["exp001a", "network_dynamics", "exp001b"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--skip-tuning", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.experiment == "exp001a":
        from .exp001a import run
        run(a.out or RESULTS / "exp001a")
    elif a.experiment == "network_dynamics":
        from .network_dynamics import run
        run(a.out or RESULTS / "network_dynamics")
    else:
        from .exp001b import run
        run(a.out or RESULTS / "exp001b", n_seeds=a.seeds, skip_tuning=a.skip_tuning)


if __name__ == "__main__":
    main()
