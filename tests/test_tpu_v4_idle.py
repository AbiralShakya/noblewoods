import json

from noblewoods.cli import main


def test_tpu_v4_idle_evidence_covers_asic_and_hbm(tmp_path, capsys):
    config = tmp_path / "design.json"
    config.write_text(json.dumps({"hardware": "google_tpu_v4"}))
    output = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    idle = fields["package.static_power_w"]
    assert idle["value"] == 90
    assert idle["kind"] == "published"
    assert "2304.01433v3" in idle["source"]
    assert "Table 4, measured per-chip ASIC plus HBM idle" in idle["source"]
    assert f"package.static_power_w = 90 [published] {idle['source']}" in capsys.readouterr().out
