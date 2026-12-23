"""The advertised H100 module power envelope."""

import json
from pathlib import Path

import yaml

from vlsr.cli import main
from vlsr.run import load_hw


def test_module_power_envelope():
    hw = load_hw("nvidia_h100_sxm")

    assert hw.package.power_limit_w == 700
    # The measured 73.3 W bare idle is charged once, with no component leakage beside it.
    assert hw.package.static_power_w == 73.3
    assert not any(unit.leakage_w for unit in hw.compute) and not any(level.leakage_w for level in hw.memory)
    assert hw.thermal.max_w_per_mm2 is None


def test_decode_checks_the_module_cap_and_names_the_rate_nobody_publishes(tmp_path, capsys):
    example = Path(__file__).resolve().parents[1] / "examples/design/hbm_decode.yaml"
    data = yaml.safe_load(example.read_text())
    data["hardware"] = "nvidia_h100_sxm"
    data["workload"]["model"] = str((example.parent / data["workload"]["model"]).resolve())
    config = tmp_path / "case.yaml"
    config.write_text(yaml.safe_dump(data))
    output = tmp_path / "design.json"

    assert main(["design", str(config), "--offline", "--json-out", str(output)]) == 0

    report = json.loads(output.read_text())
    results = report["results"]
    # The H100's lookup rate for this row size is unpublished. The step used to stop there; it is now priced at the slow end and says so (vlsr/lookup_bound.py).
    (bounded,) = results["bounded_inputs"]["inputs"]
    assert bounded["path"] == "memory.hbm.indexed_consumer_intake" and bounded["value"] == bounded["low"] < bounded["high"]
    assert report["kind"] == "inference" and results["feasible"] is True and 0 < results["power_w"] < 700
    console = capsys.readouterr().out
    assert "Board power limit package.power_limit_w (700 W/chip) evaluated" in console and "is not published: priced at" in console
