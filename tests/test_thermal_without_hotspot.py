"""A physical design that states no thermal model runs where HotSpot is not installed."""
from pathlib import Path

import pytest

from vlsr.backends import HOTSPOT_MISSING_REASON
from vlsr.cli import main
from vlsr.design import evaluate_config
from vlsr.mappers.base import EvaluationError
from vlsr.spec import load_yaml

pytestmark = pytest.mark.usefixtures("hotspot_default")

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/design/causal_attention.yaml"


@pytest.fixture
def no_hotspot(monkeypatch, tmp_path):
    monkeypatch.setenv("VLSR_HOTSPOT", str(tmp_path / "missing" / "hotspot"))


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


@pytest.mark.parametrize("model", [None, "hotspot"])
def test_an_excluded_thermal_solve_is_labeled_the_same_with_and_without_hotspot(monkeypatch, model):
    from vlsr import backends

    config = _config()
    config["hardware"] = {"extends": "fabric_hbm", **({"thermal": {"model": model}} if model else {})}
    config["options"] = {**config.get("options", {}), "exclude_terms": ["thermal"]}
    results = []
    for installed in (True, False):
        monkeypatch.setattr(backends, "hotspot_installed", lambda installed=installed: installed)
        results.append(evaluate_config(config))
    with_solver, without = results
    assert without["results"]["metrics_scope"] == "nominal counterfactual"
    assert without["constraints"]["thermal"]["status"] == "counterfactual: thermal excluded"
    assert without["constraints"]["thermal"] == with_solver["constraints"]["thermal"]
    for key in ("metrics_scope", "feasible", "tokens_per_s", "step_time_s"):
        assert without["results"][key] == with_solver["results"][key]
    assert without["latency"] == with_solver["latency"] and without["cost_proxy"] == with_solver["cost_proxy"]


def test_the_power_density_model_has_no_solve_to_exclude():
    config = _config()
    config["hardware"] = {"extends": "fabric_hbm", "thermal": {"model": "w_per_mm2"}}
    config["options"] = {**config.get("options", {}), "exclude_terms": ["thermal"]}
    result = evaluate_config(config)
    assert result["constraints"]["thermal"]["status"] == "unchecked"
    assert result["results"]["metrics_scope"] == "estimated"
