import json

from noblewoods.cli import main


def test_tpu_v6e_stream_assumption_in_console_and_json(tmp_path, capsys):
    config = tmp_path / "v6e.yaml"
    config.write_text("hardware: google_tpu_v6e\n", encoding="utf-8")
    output = tmp_path / "inspection.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    fields = json.loads(output.read_text())["fabric"]["input_evidence"]["fields"]
    assert fields["memory.hbm.bandwidth"]["value"] == "1638GB/s"
    stream = fields["memory.hbm.stream_efficiency"]
    assert stream["value"] == 0.89
    assert stream["kind"] == "asserted"
    assert "https://trainstation-project.github.io/blog/flat/" in stream["reason"]
    assert "memory.hbm.stream_efficiency = 0.89 [asserted]" in capsys.readouterr().out
