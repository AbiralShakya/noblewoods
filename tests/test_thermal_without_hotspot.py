"""A physical design that states no thermal model runs where HotSpot is not installed."""
from pathlib import Path

import pytest

from noblewoods.backends import HOTSPOT_MISSING_REASON
from noblewoods.cli import main
from noblewoods.design import evaluate_config
from noblewoods.mappers.base import EvaluationError
from noblewoods.spec import load_yaml

pytestmark = pytest.mark.usefixtures("hotspot_default")

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/design/causal_attention.yaml"


@pytest.fixture
def no_hotspot(monkeypatch, tmp_path):
    monkeypatch.setenv("NOBLEWOODS_HOTSPOT", str(tmp_path / "missing" / "hotspot"))


def _config():
    config = load_yaml(EXAMPLE)
    config["workload"]["model"] = str(EXAMPLE.with_suffix(".json"))
    return config


def test_published_example_reports_thermal_unchecked_without_hotspot(no_hotspot, capsys):
    result = evaluate_config(_config())
    thermal = result["constraints"]["thermal"]
    assert thermal["status"] == "unchecked"
    assert thermal["reason"] == HOTSPOT_MISSING_REASON
    assert thermal["model"] == "w_per_mm2"
    assert main(["design", str(EXAMPLE), "--offline"]) == 0
    assert f"| {HOTSPOT_MISSING_REASON}" in capsys.readouterr().out


def test_stated_hotspot_model_still_requires_hotspot(no_hotspot):
    config = _config()
    config["hardware"] = {"extends": "fabric_hbm", "thermal": {"model": "hotspot"}}
    with pytest.raises(EvaluationError, match="third_party/hotspot/install.sh"):
        evaluate_config(config)
