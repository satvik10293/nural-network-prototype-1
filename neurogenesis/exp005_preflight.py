"""Experiment 005 execution preflight: import-shadowing policy, dependency enforcement, environment record.

Infrastructure only. Nothing here touches model state, RNG streams, seeds, thresholds or statistics. Used by
exp005.preflight(), which every stage runs (after check_lock) before any computation; any problem refuses execution.

Untracked / shadowing policy (docs/EXPERIMENT_005_HARDENING.md section 3 states it in prose):

P1  Any file NOT tracked by git whose suffix makes it importable or auto-executed by Python
    (.py .pyc .pyo .pyd .so .pth) anywhere in the repository is rejected.
    Not scanned: .git/, every __pycache__/ (bytecode caches; Python only uses them for a source file that exists,
    and P1 covers untracked sources), results/ (data; never on sys.path), .pytest_cache/, and any directory holding
    a pyvenv.cfg (a virtual environment: the interpreter's own packages).
P2  tests/ is collected wholesale by G1 (`pytest tests`): every .py file under tests/, tracked or not, must be a
    locked file.
P3  In the directories Python puts on sys.path for execution or G1 (the repository root, scripts/, tests/), no file
    or package directory may carry the name of a module the protected path imports from outside the repository
    (the standard library, numpy, cma, pytest and its helpers) or a name Python/pytest auto-imports
    (conftest, sitecustomize, usercustomize), unless it is a locked file. `neurogenesis/` is the locked package.
P4  The installed numpy and cma must resolve to the interpreter's site-packages, not to the repository or any other
    directory on sys.path (catches PYTHONPATH shadowing outside the repository).

Everything else (documents, screenshots, notes, data files, untracked non-Python files) is accepted.
"""
from __future__ import annotations

import importlib.metadata as md
import importlib.util
import os
import platform
import site
import subprocess
import sys
import sysconfig
from pathlib import Path

PY_SUFFIXES = {".py", ".pyc", ".pyo", ".pyd", ".so", ".pth"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
SKIP_TOP = {"results"}
IMPORT_ROOTS = ("", "scripts", "tests")          # directories put on sys.path by execution or G1
THIRD_PARTY = {"numpy", "cma", "pytest", "_pytest", "pluggy", "iniconfig", "packaging", "matplotlib", "py"}
AUTO_IMPORTED = {"conftest", "sitecustomize", "usercustomize"}
PROTECTED_NAMES = frozenset(set(sys.stdlib_module_names) | THIRD_PARTY | AUTO_IMPORTED | {"neurogenesis"})

# Exact versions this protocol requires. cma comes from the registered CONFIG (exp005 passes it in); NumPy is
# pinned to the version the protocol was validated with (decision and reasons: hardening doc section 4).
NUMPY_REQUIRED = "2.5.5"


# ---- untracked files and shadowing ----------------------------------------------------------------
def tracked_files(root: Path) -> set[str] | None:
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached"], cwd=root, capture_output=True, check=True).stdout
    except Exception:
        return None
    return {p for p in out.decode("utf-8", "surrogateescape").split("\0") if p}


def _module_name(entry: Path) -> str | None:
    if entry.is_dir():
        return entry.name if any((entry / f"__init__{s}").exists() for s in PY_SUFFIXES) else None
    if entry.suffix in PY_SUFFIXES:
        return entry.name.split(".", 1)[0]
    return None


def untracked_problems(root: Path, locked: set[str] | frozenset[str]) -> list[str]:
    root = Path(root).resolve()
    tracked = tracked_files(root)
    if tracked is None:
        return ["cannot list tracked files (git unavailable or not a repository): untracked-file check impossible"]
    problems = []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        rel_d = d.relative_to(root).as_posix()
        dirnames[:] = sorted(n for n in dirnames
                             if n not in SKIP_DIRS and not (rel_d == "." and n in SKIP_TOP)
                             and not (d / n / "pyvenv.cfg").exists())
        for f in sorted(filenames):
            rel = (d / f).relative_to(root).as_posix()
            suffix = Path(f).suffix
            if suffix in PY_SUFFIXES and rel not in tracked:
                problems.append(f"P1 untracked Python file {rel}: it could be imported or executed (remove it)")
            elif rel.startswith("tests/") and suffix == ".py" and rel not in locked:
                problems.append(f"P2 {rel} is not a locked file but would run during G1 (pytest tests)")
    for top in IMPORT_ROOTS:
        base = root / top if top else root
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            name = _module_name(entry)
            rel = entry.relative_to(root).as_posix()
            if name is None or name not in PROTECTED_NAMES:
                continue
            if rel == "neurogenesis" or rel in locked:
                continue
            problems.append(f"P3 {rel} shadows the module '{name}' (it sits on sys.path for execution or G1)")
    return sorted(set(problems))


# ---- dependencies ----------------------------------------------------------------------------------
def _site_dirs() -> list[str]:
    dirs = {sysconfig.get_paths().get(k) for k in ("purelib", "platlib")}
    try:
        dirs |= set(site.getsitepackages())
    except AttributeError:
        pass
    if site.ENABLE_USER_SITE:
        dirs.add(site.getusersitepackages())
    return sorted(os.path.realpath(x) for x in dirs if x)


def _origin(name: str) -> str | None:
    mod = sys.modules.get(name)
    spec = getattr(mod, "__spec__", None) if mod is not None else importlib.util.find_spec(name)
    if spec is None:
        return None
    if spec.origin and spec.origin not in ("built-in", "frozen", "namespace"):
        return os.path.realpath(spec.origin)
    locs = list(spec.submodule_search_locations or [])
    return os.path.realpath(locs[0]) if locs else None


def dependency_problems(required: dict[str, str], root: Path, version_of=md.version, origin_of=_origin,
                        site_dirs=None) -> list[str]:
    """Exact-version and import-origin checks. A dependency counts as verified only if its installed distribution
    has exactly the required version AND the module Python imports for it lives in site-packages."""
    root = os.path.realpath(root)
    sites = _site_dirs() if site_dirs is None else [os.path.realpath(s) for s in site_dirs]
    problems = []
    for name, want in required.items():
        try:
            have = version_of(name)
        except md.PackageNotFoundError:
            problems.append(f"required dependency {name}=={want} is not installed "
                            f"(install it: pip install {name}=={want}, or pip install -r requirements.txt)")
            continue
        if have != want:
            problems.append(f"{name} {have} is installed but the protocol requires exactly {name}=={want} "
                            f"(pip install {name}=={want})")
        org = origin_of(name)
        if org is None:
            problems.append(f"{name}: the installed distribution has no importable module (reinstall {name}=={want})")
        elif org == root or org.startswith(root + os.sep):
            problems.append(f"{name} would be imported from {org}, inside the repository (shadowing file)")
        elif not any(org == s or org.startswith(s + os.sep) for s in sites):
            problems.append(f"{name} would be imported from {org}, outside the interpreter's site-packages "
                            f"(shadowed via PYTHONPATH or sys.path?)")
    return problems


def package_origin_problem(root: Path) -> list[str]:
    """`neurogenesis` must be the repository's own package."""
    org = _origin("neurogenesis")
    want = os.path.realpath(Path(root) / "neurogenesis" / "__init__.py")
    return [] if org == want else [f"neurogenesis would be imported from {org}, not from {want}"]


def environment_record() -> dict:
    """Interpreter and numerical stack as installed (recorded with every run; never used in any computation)."""
    def ver(d):
        try:
            return md.version(d)
        except md.PackageNotFoundError:
            return None
    rec = dict(python=sys.version.split()[0], implementation=platform.python_implementation(),
               platform=platform.platform(), machine=platform.machine(), cpu_count=os.cpu_count(),
               numpy=ver("numpy"), cma=ver("cma"), scipy=ver("scipy"), pytest=ver("pytest"),
               matplotlib=ver("matplotlib"), numpy_required=NUMPY_REQUIRED,
               thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                          "MKL_NUM_THREADS", "PYTHONHASHSEED", "PYTHONPATH")},
               blas=None, lapack=None)
    try:
        import numpy as np
        deps = np.show_config(mode="dicts").get("Build Dependencies", {})
        for k in ("blas", "lapack"):
            b = deps.get(k) or {}
            rec[k] = {x: b.get(x) for x in ("name", "version", "openblas configuration") if b.get(x) is not None}
    except Exception as e:                                      # recording must never block or alter a run
        rec["blas"] = f"unavailable: {type(e).__name__}"
    return rec
