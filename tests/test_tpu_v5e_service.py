import json

from noblewoods.cli import main


def test_tpu_v5e_asserted_ici_service(tmp_path, capsys):
    config = tmp_path / "design.json"
    config.write_text(json.dumps({"hardware": "google_tpu_v5e"}))
    output = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    field = "system.interconnect.link_bandwidth"
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    evidence = fields[field]
    assert evidence["value"] == "45GB/s"
    assert evidence["kind"] == "asserted"
    console = capsys.readouterr().out
    assert f"{field} = 45GB/s [asserted]" in console
    for text in (evidence["reason"], console):
        assert "installed ceiling is 400 GB/s / 4 / 2 = 50 GB/s per port per direction" in text
        assert "https://docs.cloud.google.com/tpu/docs/v5e#system-architecture" in text
        assert "https://jax-ml.github.io/scaling-book/tpus/" in text

    field = "memory.hbm.access_granularity_bytes"
    granule = fields[field]
    assert granule["value"] == 512
    assert granule["kind"] == "published"
    document = "https://gherkinlabs.com/v5e-tensorcore-instructions#lengths"
    location = "DMA Memories and Lengths, addressing and nonzero lengths for transfers touching VMEM"
    scope = "HBM accesses staged through VMEM use whole rows of 16 × 32 B."
    assert granule["source"] == f"{document}, {location}"
    assert granule["scope"] == scope
    assert f"{field} = 512 [published] {document}, {location} | scope {scope}" in console
