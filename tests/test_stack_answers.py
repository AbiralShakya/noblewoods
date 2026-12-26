"""The finished answers the Circuits tab opens with: the same as a run, and gone when anything they rest on changes."""
import json
import math
import subprocess
import sys

import pytest

from vlsr.stack import Runner, answers, opening_spec

FRESH = answers.current()
needs_fresh = pytest.mark.skipif(not FRESH, reason="made by another engine or mapper, so not used here. Before a release: python -m vlsr.stack.answers build")


def ask(model="llama3_2_1b", phase="decode", context=4096, spec=None):
    return {"spec": spec or opening_spec(), "model": model, "phase": phase, "batch": 16, "context": context}


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(close, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a == b or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9))
    return a == b


@needs_fresh
def test_an_answer_is_what_the_engine_says():
    run = subprocess.run([sys.executable, "-m", "vlsr.stack.point"], input=json.dumps(ask()), capture_output=True, text=True)
    assert close(json.loads(run.stdout.splitlines()[-1]), answers.find(ask()))


@needs_fresh
def test_the_layout_and_the_comments_of_the_chip_file_do_not_matter_and_its_numbers_do():
    import yaml
    spec = yaml.safe_load(opening_spec())
    assert answers.find(ask(spec="# mine\n" + yaml.safe_dump(spec))) == answers.find(ask())
    spec["accuracy"] = "ideal"
    assert answers.find(ask(spec=yaml.safe_dump(spec))) is None
    assert answers.find({**ask(), "batch": 15}) is None and answers.find({**ask(), "architecture": True}) is None


@needs_fresh
def test_a_changed_file_another_mapper_or_a_setting_sends_it_to_the_engine(monkeypatch):
    assert answers.find(ask())
    with monkeypatch.context() as m:
        real = answers._hash
        m.setattr(answers, "_hash", lambda path: "changed" if path.name == "evaluate.py" else real(path))
        assert answers.find(ask()) is None
    with monkeypatch.context() as m:
        m.setattr(answers, "_mapper", lambda: "none")
        assert answers.find(ask()) is None
    monkeypatch.setenv("VLSR_NO_CACHE", "1")
    assert answers.find(ask()) is None


@needs_fresh
def test_the_tab_gets_it_without_starting_a_process(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started the engine"))
    assert Runner().run(ask(), "one")["ok"]


def test_a_text_that_is_no_chip_file_goes_to_the_engine():
    assert answers.find(ask(spec="a: [")) is None
    assert answers.find(ask(spec="nothing")) is None


def test_every_file_named_is_one_an_installed_copy_has():
    files = json.loads((answers.FOLDER / "files.json").read_text())["files"]
    assert {name.split("/")[0] for name in files if not name.startswith("tests/fixtures/hf_configs/")} <= {"vlsr", "data", "examples", "silicon", "workloads"}
    assert not [name for name in files if name.endswith((".md", ".toml"))]
