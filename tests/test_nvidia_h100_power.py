"""The advertised H100 module power envelope."""

import json
from pathlib import Path

import yaml

from noblewoods.cli import main
from noblewoods.run import load_hw


def test_module_power_envelope():
    hw = load_hw("nvidia_h100_sxm")

    assert hw.package.power_limit_w == 700
    # The measured 73.3 W bare idle is charged once, with no component leakage beside it.
    assert hw.package.static_power_w == 73.3
    assert not any(unit.leakage_w for unit in hw.compute) and not any(level.leakage_w for level in hw.memory)
    assert hw.thermal.max_w_per_mm2 is None


def test_partial_decode_discloses_unchecked_module_cap(tmp_path, capsys):
    example = Path(__file__).resolve().parents[1] / "examples/design/hbm_decode.yaml"
    data = yaml.safe_load(example.read_text())
    data["hardware"] = "nvidia_h100_sxm"
    data["workload"]["model"] = str((example.parent / data["workload"]["model"]).resolve())
    config = tmp_path / "case.yaml"
    config.write_text(yaml.safe_dump(data))
    output = tmp_path / "design.json"

    assert main(["design", str(config), "--offline", "--json-out", str(output)]) == 0

    report = json.loads(output.read_text())
    assert report["kind"] == "partial"
    assert report["results"]["power_w"] is None
    assert report["results"]["feasible"] is None
    cap = report["constraints"]["board_power_constraint"]
    assert cap["status"] == "unchecked"
    assert cap["field"] == "package.power_limit_w"
    assert cap["limit_w_per_rank"] == 700
    # The measured module idle covers the PHY and HBM standby, so neither is missing.
    assert "links.hbm_phy.leakage_w_per_lane" not in cap["missing"]
    assert "memory.hbm.leakage_w" not in cap["missing"]
    disclosures = report["hardware"]["unpublished_inputs"]
    assert report["results"]["unpublished_inputs"] == disclosures
    assert all(disclosures[path]["status"] == "unavailable" for path in cap["missing"])
    console = capsys.readouterr().out
    missing = ", ".join(cap["missing"])
    assert f"Clock limits      package.power_limit_w (700 W/chip) unchecked. Missing: {missing}" in console
