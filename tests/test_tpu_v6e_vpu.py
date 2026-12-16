import json

from noblewoods.cli import main
from noblewoods.run import load_hw


def test_tpu_v6e_vpu_count_uses_product_architecture(tmp_path, capsys):
    hardware = load_hw("google_tpu_v6e")
    vpu = next(unit for unit in hardware.compute if unit.name == "vpu")
    assert vpu.count == 1

    config = tmp_path / "v6e.yaml"
    config.write_text("hardware: google_tpu_v6e\n", encoding="utf-8")
    output = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    count = fields["compute.vpu.count"]
    assert count["value"] == 1
    assert count["kind"] == "published"
    assert "https://docs.cloud.google.com/tpu/docs/v6e#system-architecture" in count["source"]
    assert "one 128-by-8 VPU per TensorCore and one TensorCore per chip" in count["source"]
    assert f"compute.vpu.count = 1 [published] {count['source']}" in capsys.readouterr().out
