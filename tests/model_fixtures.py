"""Small decoder inputs for integration tests that retain physical topology."""

import json
from pathlib import Path

import pytest
import yaml


COMPACT_DECODER = Path(__file__).parent / "fixtures" / "compact_decoder.json"
LONG_PREFILL_CONTEXT = 1024


@pytest.fixture
def integration_mapper():
    return "analytic"


@pytest.fixture
def full_workload():
    return False


def long_prefill(design):
    workload = yaml.safe_load(design.read_text()).get("workload", {})
    context = workload.get("context")
    return workload.get("phase") == "prefill" and isinstance(context, int) and context >= LONG_PREFILL_CONTEXT


def compact_prefill(design):
    config = yaml.safe_load(design.read_text())
    workload = config["workload"]
    model = design.parent / workload["model"]
    if model.exists():
        workload["model"] = str(model.resolve())
    workload["context"] = 32
    return config


def compact_decode(design):
    config = yaml.safe_load(design.read_text())
    hardware = config["hardware"]
    if isinstance(hardware, dict) and (floorplan := hardware.get("floorplan")):
        if isinstance(floorplan, str):
            hardware["floorplan"] = str((design.parent / floorplan).resolve())
        elif "file" in floorplan:
            floorplan["file"] = str((design.parent / floorplan["file"]).resolve())
    workload = config["workload"]
    workload.update(model=str(COMPACT_DECODER), context=32)
    for stage in workload.get("pipeline", {}).get("stages", ()):
        stage["layers"] = 1
    return config


def compact_expert_decode(design, tmp_path):
    config = yaml.safe_load(design.read_text())
    workload = config["workload"]
    source = json.loads((design.parent / workload["model"]).read_text())
    # Keep the expert widths, route membership and payload sizes.
    source.update(num_hidden_layers=1, vocab_size=64)
    model = tmp_path / "expert.json"
    model.write_text(json.dumps(source))
    workload.update(model=str(model), context=8)
    routing = workload["build"]["expert_routing"]
    routing["file"] = str((design.parent / routing["file"]).resolve())
    config["options"]["mapper"] = "analytic"
    return config
