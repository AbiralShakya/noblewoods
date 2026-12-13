"""Output identity controls for model provenance and package endpoints."""

import hashlib
import json
from pathlib import Path

from noblewoods.cli import _print_model_source, main
from noblewoods.design import _summary, inspect_config
from noblewoods.ir import Scenario
from noblewoods.run import ModelSource
from noblewoods.spec import load_yaml


def test_design_provenance_and_endpoint_identity(tmp_path, capsys):
    config = Path("examples/models/Llama-3.2-1B.config.json").read_bytes()
    digest = hashlib.sha256(config).hexdigest()

    def model_line(path, revision=None):
        source = ModelSource(path.name, base_dir=path.parent, revision=revision)
        workload = _summary(source, Scenario("decode", 1, 8), 1)
        assert workload["model"] == str(path)
        assert workload["model_source"]["config_file_sha256"] == digest
        _print_model_source(workload)
        return capsys.readouterr().out

    first = tmp_path / "checkout-a" / "downloads" / "model.json"
    second = tmp_path / "checkout-b" / "checkpoint" / "config.json"
    for path in (first, second):
        path.parent.mkdir(parents=True)
        path.write_bytes(config)
    local_line = f"  Model source      local configuration, config sha256 {digest}"
    assert model_line(first) == model_line(second.parent) == (
        f"{local_line} (local file without a recorded repository)\n"
    )
    assert model_line(first, revision="release") == (
        f"  Model source      local configuration, revision release, config sha256 {digest}"
        " (local file without a recorded repository)\n"
    )
    sidecar = second.with_name("_source.json")
    sidecar.write_text(json.dumps({"revision": "release"}))
    assert model_line(second) == (
        f"  Model source      local configuration, revision release, config sha256 {digest}"
        " (local copy with _source.json)\n"
    )
    sidecar.write_text(json.dumps({"repo_id": "example/checkpoint", "revision": "release"}))
    repo_line = f"  Model source      example/checkpoint @ release, config.json sha256 {digest}"
    assert model_line(second) == f"{repo_line} (local copy with _source.json)\n"
    _print_model_source({"model_source": {"repo_id": "example/checkpoint", "revision": "release",
                                         "config_file_sha256": digest, "copy": "Hugging Face Hub"}})
    assert capsys.readouterr().out == f"{repo_line} (Hugging Face Hub)\n"
    _print_model_source({"model": str(first)})
    assert capsys.readouterr().out == ""

    named = Path("examples/design/network_pair_named.yaml")
    declared = load_yaml(named)
    fabric = load_yaml("examples/systems/package_network_hardware.yaml")
    endpoint = declared["hardware"]["system"]["network_endpoint"]
    fabric["system"]["network_endpoint"] = endpoint
    assert inspect_config(named)["fabric"]["network_endpoint"] == endpoint
    assert inspect_config({"hardware": fabric})["fabric"]["network_endpoint"] == endpoint
    output = tmp_path / "result.json"
    assert main(["design", str(named), "--json-out", str(output)]) == 0
    assert json.loads(output.read_text())["hardware"]["network_endpoint"] == endpoint
    assert "conditional channel and endpoint budgets" in capsys.readouterr().out

    del endpoint["io_gbps"], endpoint["io_pj_per_bit"]
    derived = {**endpoint, "io_gbps": None, "io_pj_per_bit": None, "derived": ("io_gbps", "io_pj_per_bit")}
    assert inspect_config(declared, config_dir=named.parent)["fabric"]["network_endpoint"] == derived
    assert inspect_config({"hardware": fabric})["fabric"]["network_endpoint"] == derived
