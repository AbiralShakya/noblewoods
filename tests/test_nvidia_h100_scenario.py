"""Console and JSON attribution for the H100 scenario."""

import json

import pytest

from noblewoods.asserted import LABEL
from noblewoods.cli import main


def test_asserted_scenario_is_reported_in_console_and_json(tmp_path, capsys):
    config = tmp_path / "design.yaml"
    config.write_text("hardware: nvidia_h100_sxm\n")
    output = tmp_path / "result.json"

    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    field = "memory.smem.bandwidth"
    row = json.loads(output.read_text())["fabric"]["asserted"][field]
    console = capsys.readouterr().out

    assert row["classification"] == LABEL
    assert row["scope"] == "memory.smem"
    assert row["value"] == pytest.approx(234.24e9)
    assert "docs.nvidia.com" in row["source"]
    assert f"{field} = {row['value']} [{LABEL}] {row['source']} | scope {row['scope']}" in console
