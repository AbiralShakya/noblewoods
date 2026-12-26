"""vlsr bundle: an experiment that can be run again from its own folder, and pages held against it."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from vlsr import bundle, design
from vlsr.cli import main

ROOT = Path(__file__).resolve().parents[1]
POINT = {"model": "smollm2_135m", "chip": "nw45_vlsr_realistic_128", "phase": "decode", "batch": 2, "context": 512, "reference": "nw45_vlsr_realistic"}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bundle")
    bundle.write(folder, bundle.make(POINT))
    return folder


def test_it_holds_what_the_number_rests_on(made):
    b = json.loads((made / "bundle.json").read_text())
    assert b["chip"]["sha256"] == bundle.sha256((ROOT / "examples/chips/nw45_vlsr_realistic_128.yaml").read_bytes())
    assert (made / "chip.yaml").read_text() == (ROOT / "examples/chips/nw45_vlsr_realistic_128.yaml").read_text()
    assert {q["kind"] for q in b["quantities"]} <= set(bundle.KINDS) and b["timing"]["set_by"] in b["timing"]["periods_ns"] and b["area"][0]["fits"]
    ops = list(csv.DictReader((made / "operations.csv").open()))
    step = next(q["value"] for q in b["quantities"] if q["quantity"] == "step_time_s")
    assert sum(float(o["time_s"]) for o in ops) == pytest.approx(step, rel=1e-9)
    assert sum(r["time_s"] for r in b["mapper"]["used"]) == pytest.approx(step, rel=1e-6)
    assert all(o["planned_by"] for o in ops if o["kind"] == "matmul") and any(o["tile"] for o in ops)
    text = "".join(p.read_text() for p in made.iterdir())
    assert str(ROOT) not in text and str(Path.home()) + "/" not in text                     # a bundle can be sent to anybody


def test_the_one_that_waits_pays_for_it(made):
    e = json.loads((made / "bundle.json").read_text())["energy"]
    own, other = e["same_traffic_j_per_token"] - e["busy_j_per_token"], e["reference_pace"]
    assert own == pytest.approx(e["idle_w"] * (e["same_traffic_period_s"] - json.loads((made / "report.json").read_text())["summary"]["step_time_s"]) / other["tokens"], rel=1e-9, abs=1e-15)


def test_it_comes_out_again_and_an_edit_does_not(made, tmp_path):
    found = bundle.check(made)
    assert found["same"] and found["engine_same"], bundle.check_text(found)
    for path in made.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    chip = (tmp_path / "chip.yaml").read_text()
    (tmp_path / "chip.yaml").write_text(chip.replace("rows_per_cycle: 16", "rows_per_cycle: 8"))
    found = bundle.check(tmp_path)
    assert not found["same"] and found["edited_files"] == ["chip.yaml"] and found["operations_that_differ"]
    assert "chip.yaml" in bundle.check_text(found)


def test_a_missing_accelforge_is_on_every_answer(monkeypatch, capsys):
    monkeypatch.setattr(design, "missing_mapper_note", lambda stated=None: "The analytic mapper made this result")
    assert main(["roofline", "smollm2_135m", "nw45_final_fast", "--ctx", "512"]) == 0
    assert capsys.readouterr().out.count("The analytic mapper made this result") == 1
    assert main(["rack", "smollm2_135m", "nw45_final_fast", "--gpus", "1,3", "--context", "512", "--no-cache"]) == 0
    assert capsys.readouterr().out.count("The analytic mapper made this result") == 1
    assert main(["roofline", "smollm2_135m", "nw45_final_fast", "--ctx", "512", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert "analytic" in answer["mapper_warning"] and "analytic" in answer["hooks"]["mapper"]["warning"]


def test_pages_are_held_against_their_bundle(tmp_path):
    spec = importlib.util.spec_from_file_location("pages", ROOT / "scripts/check_docs_against_bundles.py")
    pages = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pages)
    held = {("nw45_vlsr_realistic", "qwen3_8b", 16): {"tokens_per_s": 260.96, "j_per_token": 0.2412, "same_traffic": None, "bundle": "a"},
            ("nw45_vlsr_realistic_128", "qwen3_8b", 16): {"tokens_per_s": 326.7, "j_per_token": 0.2220, "same_traffic": [0.2413], "bundle": "b"}}
    page = tmp_path / "page.md"
    page.write_text("""# Qwen3-8B

`nw45_vlsr_realistic` gives 261.0 tokens/s with 16 users. `nw45_vlsr_realistic` gives 263.0 tokens/s with 16 users.
Before the change `nw45_vlsr_realistic` gave 263.0 tokens/s with 16 users.

| Users | 64x64, tok/s | 128x64, tok/s | 128x64, mJ a token, same traffic |
|---|---:|---:|---:|
| 16 | 263.0 | 326.7 | 241.3 |
""")
    seen = [(row["shown"], row["verdict"]) for row in pages.judge(page, held)]
    assert seen == [("261.0", "agrees"), ("263.0", "DISAGREES"), ("263.0", "other case"), ("263.0", "other case"), ("326.7", "agrees"), ("241.3", "agrees")]
    page.write_text("<!-- bundles: dated, as it was -->\n" + page.read_text())
    assert "DISAGREES" not in {row["verdict"] for row in pages.judge(page, held)}
