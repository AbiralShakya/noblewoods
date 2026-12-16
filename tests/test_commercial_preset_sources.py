"""Check sourced hardware limits at the boundaries represented by the presets."""

import json

from noblewoods.cli import main
from noblewoods.run import load_hw


def test_mi300x_firmware_board_cap():
    hw = load_hw("amd_mi300x")
    assert hw.package.power_limit_w == 750
    assert hw.package.static_power_w is None
    configured = load_hw("amd_mi300x", patch={"package": {"power_limit_w": 600}})
    assert configured.package.power_limit_w == 600


def test_mi300x_cap_scope_in_console_and_json(tmp_path, capsys):
    field = "package.power_limit_w"
    config = tmp_path / "design.yaml"
    config.write_text("hardware: amd_mi300x\n")
    report = tmp_path / "inspection.json"

    assert main(["design", str(config), "--inspect", "--json-out", str(report)]) == 0
    entry = json.loads(report.read_text())["fabric"]["input_evidence"]["fields"][field]
    assert entry["value"] == 750
    assert entry["kind"] == "asserted"
    assert "Table 3.1, U0915" in entry["reason"]
    line = next(line.strip() for line in capsys.readouterr().out.splitlines() if line.strip().startswith(f"{field} ="))
    assert line == f"{field} = {entry['value']} [asserted] {entry['reason']}"
