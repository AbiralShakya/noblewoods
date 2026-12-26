"""What the app says each chip is, and what it does with a model in a format the chip cannot take."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

from vlsr import ui_engine as E
from vlsr import ui_server

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(ui_server.create_app(hosted=False), base_url="http://localhost") as c:
        yield c


def ask(client, model, chip):
    answer = client.post("/api/frontier", json={"model": model, "phase": "decode", "context": 512, "batches": [1], "chips": [chip], "tp": 4}).json()
    return answer["series"][0]["points"][0]


def test_the_facts_are_what_the_presets_say():
    done = subprocess.run([sys.executable, "scripts/chip_facts.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-500:]
    facts = json.loads((ROOT / "vlsr/presets/chip_facts.json").read_text())
    assert "80 GB of HBM3, 3.35 TB/s" in facts["nvidia_h100_sxm"] and "44.2 GB of SRAM" in facts["cerebras_wse3"]


def test_every_chip_says_whether_it_was_built():
    rows = {p["id"]: p for p in E.all_presets()}
    assert {p["status"] for p in rows.values()} == {"built", "design", "template"}
    assert all(p["facts"] for p in rows.values() if p["status"] != "template")
    assert rows["chip:nw7_vlsr_realistic"]["status"] == "design" and rows["fabric_speculative"]["status"] == "template"
    assert "19 times too fast" in rows["cerebras_wse3"]["record"]["decode"] and not rows["groq_tsp"]["record"]


def test_a_format_the_chip_cannot_take_is_replaced_and_said(client):
    point = ask(client, "inkling_2_mini", "fabric_hbm_hybrid_cache")
    assert point["feasible"] and point["formats"].startswith("INT8")
    assert "NVFP4" in point["format_note"] and "no unit" in point["format_note"]


def test_a_refusal_is_a_sentence_about_the_chip(client):
    for model, chip, said in (("qwen4_35b_a3b", "intel_gaudi3", "integer compare"), ("inkling_2_mini", "google_tpu_v6e", "computes in FP32"), ("qwen3_8b", "groq_tsp", "Does not fit")):
        point = ask(client, model, chip)
        assert not point["feasible"] and said in point["infeasible_reason"], point["infeasible_reason"]
        assert "'" not in point["infeasible_reason"].replace("chip's", "").replace("model's", "")
