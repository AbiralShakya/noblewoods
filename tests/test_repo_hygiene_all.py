"""Whole-repository hygiene: every script compiles and finds its modules, and no tracked text names a private machine."""
import ast
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("vlsr", "workloads", "silicon", "arch", "tools", "repro")          # arch: not in the repository at present
SCRIPTS = sorted(p for folder in (*FOLDERS, "physical") for p in (ROOT / folder).rglob("*.py")
                 if "node_modules" not in p.parts)

# A home directory counts when it names a user; "/Users/someone/" is the placeholder the UI tests use.
PRIVATE = re.compile(r"/Users/(?!someone/)[A-Za-z0-9_.-]|aegbo" + "simba|ae" + r"5750|\bdella\b|wsl" r"3070|\badroit\b", re.I)

# Run by path, as the documentation and their docstrings say to, so they have to find the checkout themselves.
RUN_BY_PATH = ("physical/fastercap/geom/asap7_beol.py", "physical/openroad/gemmini/collect_blocks.py",
               "physical/openroad/gemmini/collect_signoff_top.py", "physical/openroad/gemmini/compare_macro_route.py",
               "physical/openroad/gemmini/make_assembly_config.py", "physical/openroad/sim/vector_accuracy.py",
               "repro/rack_sweep.py", "tools/check_numeric_provenance.py", "tools/readme_ranges.py")


def _id(path):
    return path.relative_to(ROOT).as_posix()


def test_every_python_file_compiles(tmp_path):
    failures = []
    for path in SCRIPTS:
        try:
            py_compile.compile(str(path), cfile=str(tmp_path / "out.pyc"), dfile=_id(path), doraise=True)
        except py_compile.PyCompileError as error:
            failures.append(f"{_id(path)}: {error.msg.strip()}")
    assert len(SCRIPTS) > 100
    assert failures == []


def test_first_party_imports_name_modules_that_exist():
    """Imports inside functions included; the package's old name and the removed arch package count as missing."""
    def exists(module):
        path = ROOT.joinpath(*module.split("."))
        return path.is_dir() or path.with_suffix(".py").is_file()

    first_party, missing = {*FOLDERS, "physical", "noblewoods"}, []
    for path in SCRIPTS:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                modules = [node.module]
            else:
                continue
            missing += [f"{_id(path)}:{node.lineno}: {module}" for module in modules
                        if module.split(".")[0] in first_party and not exists(module)]
    assert missing == []


def test_tracked_text_names_no_private_machine_or_account():
    if not shutil.which("git") or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout.decode().split("\0")
    leaks, read = [], 0
    for name in filter(None, tracked):
        path = ROOT / name
        if path == Path(__file__).resolve() or name.endswith(".gz") or not path.is_file():
            continue
        if PRIVATE.search(name):
            leaks.append(name)
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        read += 1
        text = data.decode("utf-8", errors="replace")
        if PRIVATE.search(text):
            leaks += [f"{name}:{number}" for number, line in enumerate(text.splitlines(), 1) if PRIVATE.search(line)]
    assert read > 1000
    assert leaks == []


@pytest.mark.parametrize("text, private", [
    ("/Users/" + "jane/work", True), ("ssh della" + "-gpu", True), ("ae" + "5750", True), ("ADROIT" + " cluster", True),
    ("/Users/someone/work", False), ('r"/Users/"', False), ("modelLabel", False), ("maladroit", False)])
def test_private_pattern(text, private):
    assert bool(PRIVATE.search(text)) is private


@pytest.mark.parametrize("script", RUN_BY_PATH)
def test_script_starts_by_path(script, tmp_path):
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    run = subprocess.run([sys.executable, str(ROOT / script), "--help"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_operating_point_without_runs_keeps_its_results():
    results = ROOT / "physical/power/operating_point.json"
    before = results.read_bytes()
    try:
        run = subprocess.run([sys.executable, str(results.with_suffix(".py"))], capture_output=True, text=True)
        assert run.returncode != 0 and "usage" in run.stderr
        assert results.read_bytes() == before
    finally:
        results.write_bytes(before)


def test_repro_b300_hardware_loads():
    """repro/b300.py runs on its own copy of the B300 description, which the engine has to accept."""
    from vlsr.spec import load_hardware

    assert load_hardware(str(ROOT / "repro/inputs/b300_lessons.yaml")).name


def test_run_all_does_not_replace_a_folder_that_is_not_a_virtualenv(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("bash is absent")
    (tmp_path / "keep.txt").write_text("data")
    run = subprocess.run(["bash", str(ROOT / "repro/run_all.sh"), str(tmp_path)], capture_output=True, text=True,
                         env={**os.environ, "PYTHON": "false"})         # were it to go on, it would stop at the virtualenv
    assert run.returncode == 2 and "not a virtualenv" in run.stderr
    assert (tmp_path / "keep.txt").read_text() == "data"
