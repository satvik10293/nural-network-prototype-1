"""Experiment 005 pre-execution hardening: lock completeness, untracked-file / shadowing policy, exact
dependencies, upstream provenance, atomic result writes and honest telemetry failure reporting.

Infrastructure tests only. Nothing here runs an Experiment 005 stage: stage executions below use a stub in place of
the stage computation, temporary output directories and synthetic upstream files; the only real network jobs are
telemetry probes or none at all. Passing tests are NOT evidence that NEUROGENESIS learns.
"""
import ast
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from neurogenesis import exp005 as X
from neurogenesis import exp005_preflight as P
from neurogenesis import exp005_telemetry as T
from neurogenesis import experiment_runner as ER
from neurogenesis.experiment_runner import json_bytes, save_json

ROOT = Path(__file__).resolve().parents[1]
PREREG_REL = "docs/EXPERIMENT_005_PREREGISTRATION.md"
EXCLUDED_EXAMPLES = ("dashboard/data.py", "dashboard/static/app.js", "dashboard/tests/test_dashboard.py",
                     "docs/EXPERIMENT_ROADMAP.md", "docs/EXPERIMENT_005_HARDENING.md", "docs/MATHEMATICAL_MODEL_v0.4.md",
                     "scripts/make_dashboard_fixtures.py", "scripts/exp005_smoke_outputs.py")


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false",
                           "-c", "core.autocrlf=false", *args], cwd=cwd, capture_output=True, check=True, text=True).stdout


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ================================================================================================
# 1. Lock completeness
# ================================================================================================
def test_locked_files_exist_and_are_tracked():
    tracked = P.tracked_files(ROOT)
    assert len(set(X.LOCKED_FILES)) == len(X.LOCKED_FILES)
    for f in X.LOCKED_FILES:
        assert (ROOT / f).is_file(), f
        assert f in tracked, f"{f} is locked but not tracked by git"


def _repo_module_file(name: str) -> str | None:
    """Repository file a dotted module name resolves to, from the import roots used by execution and G1."""
    parts = name.split(".")
    for base in ("", "scripts", "tests"):
        stem = Path(base, *parts) if base else Path(*parts)
        for cand in (stem.with_suffix(".py"), stem / "__init__.py"):
            if (ROOT / cand).is_file():
                return cand.as_posix()
    return None


def _imports(path: Path) -> set[str]:
    """Absolute module names imported by a file (relative imports resolved inside the neurogenesis package)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = "neurogenesis" + ("." + base if base else "")
            names.add(base)
            names |= {f"{base}.{a.name}" for a in node.names}       # `from pkg import module`
    return names


def test_static_import_closure_of_execution_path_is_locked():
    """Every repository module reachable by any import statement (module level or inside functions) from the
    stage entry point is locked."""
    seen, todo = set(), ["neurogenesis/exp005.py"]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for name in _imports(ROOT / f):
            g = _repo_module_file(name)
            if g is not None:
                todo.append(g)
    assert {"neurogenesis/exp005_telemetry.py", "neurogenesis/exp005_preflight.py", "neurogenesis/metrics.py",
            "neurogenesis/experiment_runner.py", "neurogenesis/network.py"} <= seen
    assert seen <= set(X.LOCKED_FILES), sorted(seen - set(X.LOCKED_FILES))


def test_runtime_import_closure_of_execution_path_is_locked():
    code = ("import json, sys, neurogenesis.exp005, neurogenesis.exp005_telemetry, neurogenesis.exp005_preflight, "
            "neurogenesis.metrics; print(json.dumps(sorted({getattr(m, '__file__', None) or '' for m in "
            "list(sys.modules.values())})))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT)}).stdout
    files = [Path(f).resolve() for f in json.loads(out) if f]
    repo = sorted(f.relative_to(ROOT).as_posix() for f in files if f.is_relative_to(ROOT))
    assert repo and set(repo) <= set(X.LOCKED_FILES), sorted(set(repo) - set(X.LOCKED_FILES))


def test_g1_validation_path_is_locked():
    """G1 = `pytest tests`: every test module, everything they import or run from the repository, and the pytest
    configuration are locked; nothing pytest would auto-load is left outside the lock."""
    locked = set(X.LOCKED_FILES)
    tests = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("*.py"))
    assert set(tests) <= locked, sorted(set(tests) - locked)
    for t in tests:
        src = (ROOT / t).read_text(encoding="utf-8")
        for name in _imports(ROOT / t):
            g = _repo_module_file(name)
            assert g is None or g in locked, f"{t} imports {g}, which is not locked"
        for node in ast.walk(ast.parse(src)):              # scripts run as subprocesses by a test
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("run", "check_output", "Popen", "run_path"):
                for c in ast.walk(node):
                    if isinstance(c, ast.Constant) and isinstance(c.value, str) and re.fullmatch(r"scripts/\w+\.py", c.value):
                        assert c.value in locked, f"{t} executes {c.value}, which is not locked"
    assert "pytest.ini" in locked
    assert not list(ROOT.glob("conftest.py")) and not list((ROOT / "tests").rglob("conftest.py"))
    assert "testpaths = tests" in (ROOT / "pytest.ini").read_text()


def test_registered_documents_are_locked():
    locked = set(X.LOCKED_FILES)
    for f in ("docs/EXPERIMENT_005_ANALYSIS_PLAN.md", "docs/EXPERIMENT_005_COMPUTE_BUDGET.md", "requirements.txt"):
        assert f in locked
    assert PREREG_REL not in locked          # text-checked separately (its Lock commit line differs by design)


TAMPER_SCRIPT = textwrap.dedent(r'''
    import json, os, re, subprocess, sys
    from pathlib import Path
    import neurogenesis.exp005 as X
    R = X.ROOT
    PRE = "docs/EXPERIMENT_005_PREREGISTRATION.md"
    excluded = json.loads(sys.argv[1])
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false",
                        "-c", "core.autocrlf=false", *a], cwd=R, check=True, capture_output=True)
    out = dict(root=str(R), baseline=X.check_lock(), append={}, inplace={}, crlf={}, delete={}, excluded={})
    for f in list(X.LOCKED_FILES) + [PRE]:
        p = R / f
        orig = p.read_bytes()
        p.write_bytes(orig + b"\n# tamper\n")
        out["append"][f] = X.check_lock()
        i = orig.index(b"\n") - 1 if b"\n" in orig[1:] else 0
        p.write_bytes(orig[:i] + (b"Z" if orig[i:i + 1] != b"Z" else b"Y") + orig[i + 1:])
        out["inplace"][f] = X.check_lock()
        if f != PRE:
            p.write_bytes(orig.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            out["crlf"][f] = X.check_lock()
        p.unlink()
        out["delete"][f] = X.check_lock()
        p.write_bytes(orig)
    out["restored"] = X.check_lock()
    for f in excluded:
        p = R / f
        orig = p.read_bytes()
        p.write_bytes(orig + b"\n<!-- edited -->\n")
        out["excluded"][f] = X.check_lock()
        p.write_bytes(orig)
    # a tampered protected file committed WITHOUT re-locking (comparison is against the lock commit, not HEAD)
    m = R / "neurogenesis" / "metrics.py"
    m.write_bytes(m.read_bytes() + b"\n# committed tamper\n")
    git("commit", "-q", "-am", "tamper")
    out["committed"] = X.check_lock()
    # a lock line naming a commit that does not exist
    pre = R / PRE
    txt = pre.read_text(encoding="utf-8")
    pre.write_text(re.sub(r"Lock commit: `[0-9a-f]{40}`", "Lock commit: `" + "0" * 40 + "`", txt), encoding="utf-8")
    out["bad_commit"] = X.check_lock()
    print(json.dumps(out))
''')


@pytest.fixture(scope="module")
def tamper_report(tmp_path_factory):
    """A throwaway copy of the working tree, committed and locked to its own commit, then tampered file by file."""
    dst = tmp_path_factory.mktemp("lockcopy") / "repo"
    listing = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode().split("\0")
    for rel in filter(None, listing):
        src = ROOT / rel
        if (rel.startswith("results/") and rel not in X.LOCKED_FILES) or not src.is_file():
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst / rel)
    _git(dst, "init", "-q")
    _git(dst, "add", "-A")
    _git(dst, "commit", "-q", "-m", "lock")
    lock = _git(dst, "rev-parse", "HEAD").strip()
    pre = dst / PREREG_REL
    pre.write_text(re.sub(r"Lock commit: `[^`]*`", f"Lock commit: `{lock}`", pre.read_text(encoding="utf-8")),
                   encoding="utf-8")
    _git(dst, "commit", "-q", "-am", "record lock")
    r = subprocess.run([sys.executable, "-c", TAMPER_SCRIPT, json.dumps(EXCLUDED_EXAMPLES)], cwd=dst,
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(dst)})
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert Path(rep["root"]).resolve() == dst.resolve()          # the copy was checked, not this checkout
    return rep


def test_lock_copy_baseline_passes(tamper_report):
    assert tamper_report["baseline"] == []
    assert tamper_report["restored"] == []


@pytest.mark.parametrize("f", list(X.LOCKED_FILES) + [PREREG_REL])
def test_editing_any_protected_file_fails_the_lock(tamper_report, f):
    for mode in ("append", "inplace"):
        problems = tamper_report[mode][f]
        assert problems, f"{mode} edit of {f} not detected"
        if f == PREREG_REL:
            assert any("preregistration text differs" in p for p in problems)
        else:
            assert any(f in p and "differs from lock commit" in p for p in problems), problems


@pytest.mark.parametrize("f", X.LOCKED_FILES)
def test_line_ending_change_is_detected_with_a_specific_message(tamper_report, f):
    assert any(f in p and "line endings differ" in p for p in tamper_report["crlf"][f]), tamper_report["crlf"][f]


@pytest.mark.parametrize("f", X.LOCKED_FILES)
def test_deleting_a_protected_file_fails_clearly(tamper_report, f):
    assert f"protected file missing: {f}" in tamper_report["delete"][f]


def test_deleting_the_preregistration_fails_clearly(tamper_report):
    assert any("preregistration missing" in p for p in tamper_report["delete"][PREREG_REL])


def test_committed_tamper_without_relock_is_detected(tamper_report):
    assert any("neurogenesis/metrics.py differs from lock commit" in p for p in tamper_report["committed"])


def test_unknown_lock_commit_refuses(tamper_report):
    assert any("cannot read lock commit" in p for p in tamper_report["bad_commit"])


@pytest.mark.parametrize("f", EXCLUDED_EXAMPLES)
def test_editing_an_excluded_file_leaves_the_lock_intact(tamper_report, f):
    assert f not in X.LOCKED_FILES
    assert tamper_report["excluded"][f] == []


# ================================================================================================
# 2. Untracked files and import shadowing
# ================================================================================================
@pytest.fixture
def mini_repo(tmp_path):
    r = tmp_path / "mini"
    for rel, txt in {"neurogenesis/__init__.py": "", "neurogenesis/core.py": "", "tests/test_ok.py": "",
                     "scripts/tool.py": "", "README.md": "x"}.items():
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text(txt)
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "init")
    return r, frozenset({"neurogenesis/__init__.py", "neurogenesis/core.py", "tests/test_ok.py"})


def test_untracked_policy_clean_repo_passes(mini_repo):
    r, locked = mini_repo
    assert P.untracked_problems(r, locked) == []


@pytest.mark.parametrize("rel, rules", [
    ("cma.py", {"P1", "P3"}),
    ("numpy.py", {"P1", "P3"}),
    ("metrics.py", {"P1"}),
    ("numpy/__init__.py", {"P1", "P3"}),
    ("cma/__init__.py", {"P1", "P3"}),
    ("scripts/json.py", {"P1", "P3"}),
    ("tests/conftest.py", {"P1", "P3"}),
    ("tests/test_extra.py", {"P1"}),
    ("neurogenesis/extra.py", {"P1"}),
    ("neurogenesis/metrics.py", {"P1"}),
    ("sitecustomize.py", {"P1", "P3"}),
    ("evil.pth", {"P1"}),
    ("stray.pyc", {"P1"}),
    ("cma.cpython-313-x86_64-linux-gnu.so", {"P1", "P3"}),
    ("dashboard/helper.py", {"P1"}),
])
def test_untracked_importable_files_are_rejected_by_name(mini_repo, rel, rules):
    r, locked = mini_repo
    (r / rel).parent.mkdir(parents=True, exist_ok=True)
    (r / rel).write_text("")
    problems = P.untracked_problems(r, locked)
    assert problems, rel
    shown = rel.split("/")[0] if "P3" in rules and rel.endswith("__init__.py") else rel
    assert any(shown in p for p in problems), problems
    assert {p.split()[0] for p in problems} == rules, problems


def test_tracked_but_unlocked_shadowing_and_tests_are_rejected(mini_repo):
    r, locked = mini_repo
    (r / "random.py").write_text("")
    (r / "tests" / "test_new.py").write_text("")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "more")
    problems = P.untracked_problems(r, locked)
    assert any(p.startswith("P3 random.py") for p in problems)
    assert any(p.startswith("P2 tests/test_new.py") for p in problems)
    assert not any(p.startswith("P1") for p in problems)


@pytest.mark.parametrize("rel", ["notes.md", "screenshot.png", "docs/draft.txt", "scripts/data.csv",
                                 "results/experiment_005/scratch.py", "neurogenesis/__pycache__/core.cpython-313.pyc",
                                 ".pytest_cache/v/cache/x.py"])
def test_harmless_untracked_files_are_accepted(mini_repo, rel):
    r, locked = mini_repo
    (r / rel).parent.mkdir(parents=True, exist_ok=True)
    (r / rel).write_bytes(b"x")
    assert P.untracked_problems(r, locked) == []


def test_virtualenv_inside_repo_is_not_scanned(mini_repo):
    r, locked = mini_repo
    (r / "venv" / "lib").mkdir(parents=True)
    (r / "venv" / "pyvenv.cfg").write_text("home = /usr\n")
    (r / "venv" / "lib" / "numpy.py").write_text("")
    assert P.untracked_problems(r, locked) == []


def test_real_repository_has_no_untracked_or_shadowing_problems():
    assert P.untracked_problems(ROOT, frozenset(X.LOCKED_FILES)) == []


def test_preflight_refuses_before_any_run_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "check_lock", lambda: [])
    monkeypatch.setattr(P, "untracked_problems", lambda root, locked: ["P1 untracked Python file cma.py: ..."])
    monkeypatch.setattr(P, "dependency_problems", lambda req, root: [])
    monkeypatch.setattr(P, "package_origin_problem", lambda root: [])
    assert X.preflight() == ["P1 untracked Python file cma.py: ..."]
    monkeypatch.setattr(sys, "argv", ["exp005", "g4", "--approved", "--workers", "0"])
    with pytest.raises(SystemExit, match=r"refusing to run \(preflight\): P1 untracked Python file cma.py"):
        X.main()
    assert not (tmp_path / "runs").exists() and not (tmp_path / "g4.json").exists()


# ================================================================================================
# 3. Dependencies
# ================================================================================================
SITE = "/opt/site-packages"


def _deps(version_of, origin_of=lambda n: f"{SITE}/{n}/__init__.py", root="/repo"):
    return P.dependency_problems({"cma": "4.6.0"}, Path(root), version_of=version_of, origin_of=origin_of,
                                 site_dirs=[SITE])


def test_dependency_missing_is_refused_with_install_instruction():
    def missing(name):
        raise md.PackageNotFoundError(name)
    (p,) = _deps(missing)
    assert "not installed" in p and "pip install cma==4.6.0" in p


def test_dependency_wrong_version_is_refused():
    (p,) = _deps(lambda n: "4.5.1")
    assert "cma 4.5.1 is installed" in p and "exactly cma==4.6.0" in p


def test_dependency_correct_version_passes():
    assert _deps(lambda n: "4.6.0") == []


def test_dependency_version_alone_is_not_verification():
    """Metadata says 4.6.0, but the module Python would import is a shadowing file or missing."""
    assert "inside the repository" in _deps(lambda n: "4.6.0", lambda n: "/repo/cma.py")[0]
    assert "outside the interpreter's site-packages" in _deps(lambda n: "4.6.0", lambda n: "/elsewhere/cma.py")[0]
    assert "no importable module" in _deps(lambda n: "4.6.0", lambda n: None)[0]


def test_real_environment_has_exact_dependencies():
    import cma
    import numpy as np
    assert P.dependency_problems({"cma": X.CONFIG["g2"]["cma_version"], "numpy": P.NUMPY_REQUIRED}, ROOT) == []
    assert P.package_origin_problem(ROOT) == []
    assert cma.__version__ == X.CONFIG["g2"]["cma_version"] and np.__version__ == P.NUMPY_REQUIRED


def test_requirements_pin_the_enforced_versions():
    req = {l.split("==")[0].strip(): l.split("==")[1].strip()
           for l in (ROOT / "requirements.txt").read_text().splitlines() if "==" in l}
    assert req["cma"] == X.CONFIG["g2"]["cma_version"]
    assert req["numpy"] == P.NUMPY_REQUIRED


def test_environment_record_is_accurate():
    import cma
    import numpy as np
    rec = P.environment_record()
    assert rec["python"] == platform.python_version()
    assert rec["numpy"] == np.__version__ and rec["cma"] == cma.__version__
    try:
        scipy = md.version("scipy")
    except md.PackageNotFoundError:
        scipy = None
    assert rec["scipy"] == scipy
    assert rec["numpy_required"] == P.NUMPY_REQUIRED
    assert isinstance(rec["blas"], dict) and rec["blas"].get("name")
    assert isinstance(rec["lapack"], dict) and rec["lapack"].get("name")
    json.dumps(rec)


# ================================================================================================
# 4. Upstream provenance
# ================================================================================================
def _produce(out: Path, name: str, result: dict, inputs: dict | None = None) -> str:
    m = X.stage_manifest(name, result, time.time(), inputs or {}, {}, {}, None)
    assert save_json(out / f"{name}.json", result) == m["result_sha256"]
    save_json(out / f"manifest_{name}.json", m)
    return m["result_sha256"]


def _inp(name: str, sha: str) -> dict:
    return {name: dict(path=f"results/experiment_005/{name}.json", sha256=sha)}


@pytest.fixture
def out(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "_VERIFIED", {})
    return tmp_path


def test_registered_dependencies_are_exactly_what_each_stage_loads():
    """STAGE_INPUTS equals the _load calls in each branch of _execute (the unchanged stage computations)."""
    src = ast.parse((ROOT / "neurogenesis" / "exp005.py").read_text(encoding="utf-8"))
    fn = next(n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "_execute")

    def loads_in(stmts):
        return {c.args[0].value for st in stmts for c in ast.walk(st)
                if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "_load"}
    cur = next(n for n in fn.body if isinstance(n, ast.If))
    loads = {}
    while True:
        loads[cur.test.comparators[0].value] = loads_in(cur.body)
        if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
            cur = cur.orelse[0]
        else:
            loads["g5"] = loads_in(cur.orelse)
            break
    assert loads == {s: set(d) for s, d in X.STAGE_INPUTS.items()}
    assert X.STAGE_INPUTS["g4"] == () and X.STAGE_INPUTS["g2_planted"] == ()


def test_g4_has_no_upstream_inputs(out):
    assert X.verify_inputs("g4") == ({}, {}, {}, [])


def test_correct_upstream_passes_and_is_parsed_from_hashed_bytes(out):
    sha = _produce(out, "g2_planted", dict(rows=[], validity={"a": {"valid": True}}))
    parsed, direct, chain, problems = X.verify_inputs("g2")
    assert problems == []
    assert parsed == {"g2_planted": dict(rows=[], validity={"a": {"valid": True}})}
    assert direct["g2_planted"]["sha256"] == sha == _sha(out / "g2_planted.json")
    assert direct["g2_planted"]["path"] == "results/experiment_005/g2_planted.json"
    assert direct["g2_planted"]["manifest_sha256"] == _sha(out / "manifest_g2_planted.json")


def test_missing_upstream_refuses(out):
    (p,) = X.verify_inputs("g2")[3]
    assert "missing upstream result results/experiment_005/g2_planted.json" in p


def test_modified_upstream_refuses(out):
    _produce(out, "g2_planted", dict(rows=[], validity={"a": {"valid": False}}))
    f = out / "g2_planted.json"
    f.write_bytes(f.read_bytes().replace(b"false", b"true "))
    assert any("modified or replaced" in p for p in X.verify_inputs("g2")[3])


def test_truncated_upstream_refuses(out):
    _produce(out, "g2_planted", dict(rows=list(range(50))))
    f = out / "g2_planted.json"
    f.write_bytes(f.read_bytes()[:40])
    assert any("modified or replaced" in p for p in X.verify_inputs("g2")[3])


def test_upstream_without_manifest_refuses(out):
    _produce(out, "g2_planted", dict(rows=[]))
    (out / "manifest_g2_planted.json").unlink()
    assert any("manifest is missing" in p for p in X.verify_inputs("g2")[3])


@pytest.mark.parametrize("key, value, msg", [("experiment", "exp005_g4", "belongs to"),
                                             ("config_sha256", "0" * 64, "different CONFIG"),
                                             ("prereg_lock_commit", "1" * 40, "not the current lock"),
                                             ("model_file_sha256", {}, "different model files"),
                                             ("result_sha256", None, "no result hash"),
                                             ("inputs", {"g4": {}}, "do not match the registered dependencies")])
def test_inconsistent_upstream_manifest_refuses(out, key, value, msg):
    _produce(out, "g2_planted", dict(rows=[]))
    mf = out / "manifest_g2_planted.json"
    m = json.loads(mf.read_text())
    m[key] = value
    save_json(mf, m)
    assert any(msg in p for p in X.verify_inputs("g2")[3])


def test_upstream_rerun_after_consumption_refuses_downstream(out):
    """g2 consumed g2_planted v1; g2_planted is then rerun (v2, valid manifest): g3_dev, which reads g2, refuses."""
    v1 = _produce(out, "g2_planted", dict(rows=[], token=1))
    _produce(out, "g2", dict(rows=[], gate="PROCEED_G3"), _inp("g2_planted", v1))
    assert X.verify_inputs("g3_dev")[3] == []
    v2 = _produce(out, "g2_planted", dict(rows=[], token=2))
    assert v1 != v2
    problems = X.verify_inputs("g3_dev")[3]
    assert any("g2_planted.json changed after g2 consumed it" in p for p in problems), problems
    chain = X.verify_inputs("g3_dev")[2]
    assert set(chain) == {"g2", "g2_planted"}


def test_g5_verifies_both_registered_inputs(out):
    a = _produce(out, "g2_planted", dict(rows=[]))
    b = _produce(out, "g2", dict(rows=[], gate="PROCEED_G3"), _inp("g2_planted", a))
    c = _produce(out, "g3_dev", dict(rows=[], eta_by_sigma={}), _inp("g2", b))
    d = _produce(out, "g3", dict(rows=[], outcome={}), _inp("g3_dev", c))
    e = _produce(out, "g5_dev", dict(rows=[], cell=[0.1, 0.1]), _inp("g3", d))
    parsed, direct, chain, problems = X.verify_inputs("g5")
    assert problems == [] and set(direct) == {"g5_dev", "g3_dev"} and set(parsed) == {"g5_dev", "g3_dev"}
    assert set(chain) == {"g5_dev", "g3", "g3_dev", "g2", "g2_planted"}
    assert direct["g5_dev"]["sha256"] == e


def test_load_refuses_unverified_results(out):
    _produce(out, "g2", dict(rows=[]))
    with pytest.raises(SystemExit, match="not verified"):
        X._load("g2")


_TOKENS = iter(range(1, 10_000))


def _stub_execute(stage, workers, run=None):
    """Stands in for the stage computation (no science): reads exactly the registered inputs through _load."""
    res = dict(rows=[], stage=stage, token=next(_TOKENS))
    for n in X.STAGE_INPUTS[stage]:
        res[f"read_{n}"] = X._load(n)["token"]
    if stage == "g2":
        res["gate"] = "PROCEED_G3"
    return res


def _main(monkeypatch, stage):
    monkeypatch.setattr(sys, "argv", ["exp005", stage, "--approved", "--workers", "0"])
    X.main()


def test_main_records_provenance_and_keeps_old_run_records_after_upstream_rerun(monkeypatch, out):
    monkeypatch.setattr(X, "preflight", lambda: [])
    monkeypatch.setattr(X, "_execute", _stub_execute)
    _main(monkeypatch, "g2_planted")
    v1 = _sha(out / "g2_planted.json")
    _main(monkeypatch, "g2")
    m_g2 = json.loads((out / "manifest_g2.json").read_text())
    assert m_g2["inputs"]["g2_planted"]["sha256"] == v1
    assert m_g2["result_sha256"] == _sha(out / "g2.json")
    assert m_g2["preflight"] == "passed" and m_g2["environment"]["cma"] == md.version("cma")
    (g2_run,) = [d for d in (out / "runs").iterdir() if d.name.startswith("g2__")]
    start = json.loads((g2_run / "events.jsonl").read_text().splitlines()[0])
    assert start["inputs"]["g2_planted"]["sha256"] == v1
    end = json.loads((g2_run / "events.jsonl").read_text().splitlines()[-1])
    assert end["status"] == "completed" and end["result_sha256"] == m_g2["result_sha256"]
    run_manifest = (g2_run / "manifest.json").read_bytes()
    # upstream rerun
    _main(monkeypatch, "g2_planted")
    assert _sha(out / "g2_planted.json") != v1
    assert (g2_run / "manifest.json").read_bytes() == run_manifest          # history unchanged
    assert json.loads((out / "manifest_g2.json").read_text())["inputs"]["g2_planted"]["sha256"] == v1
    n_runs = len(list((out / "runs").iterdir()))
    with pytest.raises(SystemExit, match=r"upstream provenance.*changed after g2 consumed it"):
        _main(monkeypatch, "g3_dev")
    assert len(list((out / "runs").iterdir())) == n_runs                  # refused before a run started
    assert not (out / "g3_dev.json").exists()


def test_main_refuses_modified_upstream(monkeypatch, out):
    monkeypatch.setattr(X, "preflight", lambda: [])
    monkeypatch.setattr(X, "_execute", _stub_execute)
    _main(monkeypatch, "g2_planted")
    f = out / "g2_planted.json"
    f.write_bytes(f.read_bytes().replace(b'"stage"', b'"stagE"'))
    with pytest.raises(SystemExit, match="modified or replaced"):
        _main(monkeypatch, "g2")
    assert not (out / "g2.json").exists()


# ================================================================================================
# 5. Atomic JSON writes
# ================================================================================================
@pytest.mark.parametrize("rel", ["results/exp001b/manifest.json", "results/exp001b/analysis.json",
                                 "results/experiment_002/summary.json"])
def test_save_json_bytes_identical_to_historical_format(tmp_path, rel):
    """Results written before the change re-serialise to the same bytes: the file format is unchanged."""
    src = ROOT / rel
    obj = json.loads(src.read_text())
    sha = save_json(tmp_path / "x.json", obj)
    assert (tmp_path / "x.json").read_bytes() == src.read_bytes() == json_bytes(obj)
    assert sha == _sha(src)


def _leftovers(d: Path):
    return [p.name for p in d.iterdir() if p.name.endswith(".tmp")]


def test_save_json_success_and_mode(tmp_path):
    p = tmp_path / "r.json"
    sha = save_json(p, {"a": [1, 2.5, "x"]})
    assert json.loads(p.read_text()) == {"a": [1, 2.5, "x"]} and sha == _sha(p)
    if os.name != "nt":
        assert p.stat().st_mode & 0o777 == 0o644
        os.chmod(p, 0o640)
        save_json(p, {"b": 1})
        assert p.stat().st_mode & 0o777 == 0o640
    assert _leftovers(tmp_path) == []


def test_serialisation_failure_preserves_previous_file(tmp_path):
    p = tmp_path / "r.json"
    save_json(p, {"v": 1})
    before = p.read_bytes()
    with pytest.raises(TypeError):
        save_json(p, {"v": object()})
    assert p.read_bytes() == before and _leftovers(tmp_path) == []


@pytest.mark.parametrize("exc", [OSError(28, "No space left on device"), KeyboardInterrupt()])
def test_write_failure_preserves_previous_file(monkeypatch, tmp_path, exc):
    p = tmp_path / "r.json"
    save_json(p, {"v": 1})
    before = p.read_bytes()

    def fail(fd):
        raise exc
    monkeypatch.setattr(ER.os, "fsync", fail)
    with pytest.raises(type(exc)):
        save_json(p, {"v": 2, "big": list(range(1000))})
    assert p.read_bytes() == before and _leftovers(tmp_path) == []


def test_replace_failure_preserves_previous_file(monkeypatch, tmp_path):
    p = tmp_path / "r.json"
    save_json(p, {"v": 1})
    before = p.read_bytes()

    def fail(a, b):
        raise OSError(5, "I/O error")
    monkeypatch.setattr(ER.os, "replace", fail)
    with pytest.raises(OSError):
        save_json(p, {"v": 2})
    assert p.read_bytes() == before and _leftovers(tmp_path) == []


def test_first_write_failure_leaves_no_destination(monkeypatch, tmp_path):
    def fail(a, b):
        raise OSError(5, "I/O error")
    monkeypatch.setattr(ER.os, "replace", fail)
    with pytest.raises(OSError):
        save_json(tmp_path / "new.json", {"v": 1})
    assert not (tmp_path / "new.json").exists() and _leftovers(tmp_path) == []


def test_stage_file_write_failure_keeps_previous_stage_and_manifest(monkeypatch, out):
    """A failure while writing a new stage result leaves the previous result AND its manifest, still consistent."""
    _produce(out, "g2_planted", dict(rows=[], token="old"))
    before = ((out / "g2_planted.json").read_bytes(), (out / "manifest_g2_planted.json").read_bytes())
    new = dict(rows=[], token="new")
    m = X.stage_manifest("g2_planted", new, time.time(), {}, {}, {}, None)
    real = ER.os.replace

    def fail_on_stage(a, b):
        if str(b).endswith("g2_planted.json"):
            raise OSError(28, "No space left on device")
        return real(a, b)
    monkeypatch.setattr(ER.os, "replace", fail_on_stage)
    with pytest.raises(OSError):
        X._write_stage_outputs("g2_planted", new, m, None)
    assert ((out / "g2_planted.json").read_bytes(), (out / "manifest_g2_planted.json").read_bytes()) == before
    assert X.verify_inputs("g2")[3] == []


def test_failure_between_stage_file_and_manifest_is_refused_downstream(monkeypatch, out):
    """The one non-atomic window: the new stage file replaced, its manifest not. The pair is then inconsistent and
    every downstream stage refuses it (the previous result survives in that run's runs/<id>/result.json copy)."""
    _produce(out, "g2_planted", dict(rows=[], token="old"))
    new = dict(rows=[], token="new")
    m = X.stage_manifest("g2_planted", new, time.time(), {}, {}, {}, None)
    real = ER.os.replace

    def fail_on_manifest(a, b):
        if str(b).endswith("manifest_g2_planted.json"):
            raise OSError(28, "No space left on device")
        return real(a, b)
    monkeypatch.setattr(ER.os, "replace", fail_on_manifest)
    with pytest.raises(OSError):
        X._write_stage_outputs("g2_planted", new, m, None)
    assert json.loads((out / "g2_planted.json").read_text())["token"] == "new"
    assert any("modified or replaced" in p for p in X.verify_inputs("g2")[3])
    assert _leftovers(out) == []


# ================================================================================================
# 6. Telemetry failure reporting (observational only)
# ================================================================================================
def _events(d: Path):
    good, bad = [], 0
    for line in (d / "events.jsonl").read_text().splitlines():
        try:
            good.append(json.loads(line))
        except ValueError:
            bad += 1
    return good, bad


def _flaky(log, fail_kinds=None, n=None):
    """Make a JsonlLog fail for some records (kinds, or the first n matching records)."""
    real = log.append
    state = dict(left=n)

    def append(obj):
        hit = fail_kinds is None or obj.get("kind") in fail_kinds
        if hit and (state["left"] is None or state["left"] > 0):
            if state["left"] is not None:
                state["left"] -= 1
            raise OSError(28, "No space left on device (injected)")
        return real(obj)
    log.append = append


def test_heartbeat_failure_is_reported_and_heartbeat_survives(tmp_path):
    run = T.Run(tmp_path, "probe_hb_fail", heartbeat_s=0.03)
    _flaky(run.events, {"heartbeat"}, n=3)
    deadline = time.time() + 5
    while time.time() < deadline and not any(e["kind"] == "telemetry_error" for e in _events(run.dir)[0]):
        time.sleep(0.02)
    assert run._hb.is_alive()
    run.end("completed")
    ev, bad = _events(run.dir)
    errs = [e for e in ev if e["kind"] == "telemetry_error"]
    assert errs and sum(e["failed_writes"] for e in errs) == 3 and bad == 0
    assert errs[0]["recent"][0]["target"] == "events.jsonl" and errs[0]["recent"][0]["kind"] == "heartbeat"
    end = ev[-1]
    assert end["kind"] == "run_end" and end["status"] == "completed" and end["telemetry_error_count"] == 3
    assert any(e["kind"] == "heartbeat" for e in ev)                    # it kept beating after the failures


def test_heartbeat_snapshot_failure_does_not_kill_the_thread(tmp_path):
    run = T.Run(tmp_path, "probe_snap_fail", heartbeat_s=0.03)
    real = run._snapshot
    calls = dict(n=0)

    def snap():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("snapshot failed (injected)")
        return real()
    run._snapshot = snap
    time.sleep(0.3)
    assert run._hb.is_alive()
    run.end("completed")
    assert run.telemetry_error_count >= 2
    assert _events(run.dir)[0][-1]["telemetry_error_count"] >= 2


@pytest.mark.parametrize("workers", [0, 2])
def test_event_write_failures_do_not_change_results(tmp_path, workers):
    jobs = [(i, 0.0, False) for i in range(6)]
    off = X._pool(T._probe_job, jobs, 0)
    run = T.Run(tmp_path, f"probe_ev_fail_{workers}", heartbeat_s=0.2)
    _flaky(run.events, {"job_start", "job_done"}, n=4)
    on = X._pool(T._probe_job, jobs, workers, run, ("index",))
    run.end("completed")
    strip = lambda rows: [{k: v for k, v in r.items() if k != "cpu_s"} for r in rows]
    assert strip(on) == strip(off)
    rows = [json.loads(l) for l in (run.dir / "rows.jsonl").read_text().splitlines()]
    assert sorted(r["idx"] for r in rows) == list(range(6))                 # rows unaffected
    ev, _ = _events(run.dir)
    assert ev[-1]["telemetry_error_count"] == 4 and ev[-1]["rows_complete"] is True
    assert sum(e["failed_writes"] for e in ev if e["kind"] == "telemetry_error") == 4


def test_row_write_failure_is_reported_as_incomplete_rows(tmp_path):
    run = T.Run(tmp_path, "probe_rows_fail", heartbeat_s=0.2)
    _flaky(run.rows, None, n=1)
    out = X._pool(T._probe_job, [(i, 0.0, False) for i in range(3)], 0, run, ("index",))
    run.end("completed")
    assert [r["index"] for r in out] == [0, 1, 2]
    end = _events(run.dir)[0][-1]
    assert end["rows_complete"] is False and end["telemetry_errors"][0]["target"] == "rows.jsonl"


def test_partial_record_costs_one_line_and_next_record_is_intact(tmp_path):
    run = T.Run(tmp_path, "probe_partial", heartbeat_s=5)
    with open(run.dir / "events.jsonl", "ab") as f:
        f.write(b'{"schema":"x","kind":"job_do')                         # a record cut off mid-write
    run.phase("after_partial")
    run.end("completed")
    ev, bad = _events(run.dir)
    assert bad == 1
    assert [e["kind"] for e in ev][-2:] == ["phase", "run_end"] and ev[-2]["name"] == "after_partial"


def test_final_status_write_failure_falls_back_to_run_end_json(tmp_path):
    run = T.Run(tmp_path, "probe_end_fail", heartbeat_s=5)
    _flaky(run.events, {"run_end"})
    run.end("failed", message="simulated")
    fb = json.loads((run.dir / "run_end.json").read_text())
    assert fb["kind"] == "run_end" and fb["status"] == "failed" and fb["fallback"] is True
    assert fb["telemetry_error_count"] >= 1 and fb["run_id"] == run.id
    assert not any(e["kind"] == "run_end" for e in _events(run.dir)[0])


def test_end_never_raises_even_if_every_write_fails(monkeypatch, tmp_path):
    run = T.Run(tmp_path, "probe_all_fail", heartbeat_s=5)
    _flaky(run.events, None)

    def fail(*a, **k):
        raise OSError(30, "Read-only file system (injected)")
    monkeypatch.setattr(ER, "save_json", fail)
    run.end("completed")                                                   # must not raise
    assert not (run.dir / "run_end.json").exists()


def test_runs_persist_across_restarts(tmp_path):
    """A new run (e.g. after a crash and restart) never touches an earlier run's records."""
    r1 = T.Run(tmp_path, "probe_restart", heartbeat_s=5)
    r1.emit("phase", name="first")                                         # simulate a crash: no run_end
    before = (r1.dir / "events.jsonl").read_bytes()
    r1._stop.set()
    r2 = T.Run(tmp_path, "probe_restart", heartbeat_s=5)
    r2.end("completed")
    assert r1.dir != r2.dir and (r1.dir / "events.jsonl").read_bytes() == before
    log = T.JsonlLog(r1.dir / "events.jsonl")
    log.append(dict(kind="extra"))
    assert (r1.dir / "events.jsonl").read_bytes().startswith(before)       # append-only, never truncated


def test_telemetry_and_preflight_never_touch_rng_or_science():
    """Neither module references an RNG, a seed, CONFIG or a model object (names used in code, not prose)."""
    banned = {"CONFIG", "rng_for", "default_rng", "RandomState", "seed", "random", "Network", "Learner", "S"}
    for mod in ("exp005_telemetry.py", "exp005_preflight.py"):
        tree = ast.parse((ROOT / "neurogenesis" / mod).read_text(encoding="utf-8"))
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        used |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        assert not used & banned, (mod, used & banned)


# ================================================================================================
# 7. Scientific calculations unchanged by the hardening pass
# ================================================================================================
def test_science_functions_settings_and_model_unchanged_since_hardening_baseline():
    """AST hashes of every scientific function in exp005, the model and metrics files, CONFIG, the preregistered
    CONFIG block and the registered values equal the snapshot taken at fab97b3 before the hardening pass."""
    base = ROOT / "results" / "experiment_005" / "hardening_baseline_snapshot.json"
    r = subprocess.run([sys.executable, "scripts/exp005_integrity_snapshot.py", "--compare", str(base)], cwd=ROOT,
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    rep = json.loads(r.stdout)
    assert r.returncode == 0 and rep["scientific_differences"] == [], rep
