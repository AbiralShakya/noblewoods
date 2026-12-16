import json

from noblewoods.cli import main


def test_tpu_v5e_published_ici_ports_and_installed_ceiling(tmp_path, capsys):
    config = tmp_path / "design.json"
    config.write_text(json.dumps({"hardware": "google_tpu_v5e"}))
    output = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    field = "system.interconnect.links_per_chip"
    evidence = fields[field]
    assert evidence["value"] == 4
    assert evidence["kind"] == "published"
    source = "https://docs.cloud.google.com/tpu/docs/v5e#system-architecture"
    assert source in evidence["source"]
    console = capsys.readouterr().out
    assert f"{field} = 4 [published] {source}" in console

    service = fields["system.interconnect.link_bandwidth"]
    assert service["value"] == "45GB/s"
    assert service["kind"] == "asserted"
    for text in (service["reason"], console):
        assert "installed ceiling is 400 GB/s / 4 / 2 = 50 GB/s per port per direction" in text
