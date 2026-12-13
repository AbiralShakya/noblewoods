import json
from pathlib import Path

import pytest

from noblewoods.cli import main
from noblewoods.design import evaluate_config
from noblewoods.spec import load_yaml
CAUSAL_ATTENTION = Path(__file__).resolve().parents[1] / "examples/design/causal_attention.yaml"


def _over_density(thermal):
    config = load_yaml(CAUSAL_ATTENTION)
    config["workload"]["model"] = str(CAUSAL_ATTENTION.with_suffix(".json"))
    # A die power-density cap far below the workload's mapped density.
    config["hardware"] = {"extends": "fabric_hbm", "system": {"packages": 1, "between": None},
                          "thermal": {"max_w_per_mm2": 1e-4, **thermal}}
    return config


@pytest.mark.parametrize("thermal", [{}, {"model": "w_per_mm2"}], ids=["no-model", "stated-density-model"])
def test_default_density_model_uses_one_policy_with_reason_in_console_and_json(thermal, tmp_path, capsys):
    config = _over_density(thermal)
    result = evaluate_config(config)
    policy = result["comparison_scope"]["power_thermal_policy"]
    assert policy["thermal"] == "throttle"
    constraints = result["constraints"]
    reasons = [text for text in (*constraints["infeasibility_reasons"], *constraints["warnings"]) if "thermal budget" in text]
    assert reasons and all("die power density" in text for text in reasons)

    design = tmp_path / "design.json"
    design.write_text(json.dumps(config))
    out = tmp_path / "out.json"
    code = main(["design", str(design), "--json-out", str(out)])
    console = capsys.readouterr()
    written = json.loads(out.read_text())
    assert written["comparison_scope"]["power_thermal_policy"]["thermal"] == "throttle"
    assert code == (2 if written["results"]["feasible"] is False else 0)
    line = next(text for text in (console.out + console.err).splitlines() if text.startswith("  Thermal policy"))
    assert "throttle" in line and all(reason in line for reason in reasons)


def _default_path(thermal):
    config = _over_density({})
    config["hardware"]["thermal"] = thermal
    return config


def _design_run(config, tmp_path, capsys):
    design = tmp_path / "design.json"
    design.write_text(json.dumps(config))
    out = tmp_path / "out.json"
    main(["design", str(design), "--json-out", str(out)])
    console = capsys.readouterr()
    return json.loads(out.read_text()), console.out + console.err


def test_default_path_without_density_limit_is_unchecked_with_reason_in_console_and_json(tmp_path, capsys):
    # fabric_hbm states max_w_per_mm2 0.5; null deletes the inherited limit, so no density limit is stated.
    written, console = _design_run(_default_path({"max_w_per_mm2": None}), tmp_path, capsys)
    thermal = written["constraints"]["thermal"]
    reason = "thermal.max_w_per_mm2 not stated"
    assert thermal["model"] == "w_per_mm2" and thermal["status"] == "unchecked" and thermal["reason"] == reason
    assert "w_per_mm2" not in thermal and f"thermal unchecked: {reason}" in written["constraints"]["warnings"]
    line = next(text for text in console.splitlines() if text.startswith("  Thermal policy"))
    assert f"thermal unchecked: {reason}" in line and "model" not in line


def test_default_path_with_density_limit_runs_the_density_screen(tmp_path, capsys):
    # A limit far above the mapped density: the screen runs and passes.
    written, console = _design_run(_default_path({"max_w_per_mm2": 1e3}), tmp_path, capsys)
    thermal = written["constraints"]["thermal"]
    assert thermal["model"] == "w_per_mm2" and "status" not in thermal and thermal["max_w_per_mm2"] == 1e3
    assert thermal["area_mm2"] > 0 and 0 < thermal["w_per_mm2"] < 1e3
    assert not any(text.startswith("thermal unchecked") for text in written["constraints"]["warnings"])
    line = next(text for text in console.splitlines() if text.startswith("  Thermal policy"))
    assert "model w_per_mm2 (no thermal model stated)" in line and "unchecked" not in line
