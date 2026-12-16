"""CLI coverage for attention workloads on local-SRAM rate presets."""

import json
from pathlib import Path

import pytest
import yaml

from noblewoods.cli import main


DESIGNS = Path(__file__).resolve().parents[1] / "examples" / "design"


@pytest.mark.parametrize("preset,tier", [("cerebras_wse3", "sram"), ("groq_tsp", "mem_sram")])
def test_rate_preset_attention_example(preset, tier, tmp_path, capsys):
    config = DESIGNS / f"rate_{preset}_attention.yaml"
    output = tmp_path / "attention.json"

    assert main(["design", str(config), "--detail", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    design = json.loads(output.read_text())
    workload = design["workload"]
    metrics = design["results"]
    report = design["report"]
    constraints = design["constraints"]
    capacity = constraints["capacity_bytes"][tier]

    assert workload["precision"]["compute"] == "fp16"
    assert metrics["feasible"] is constraints["feasible"] is True
    assert metrics["tokens_per_step_system"] == 16
    assert metrics["step_time_s"] > 0
    assert report["kernels_per_step"] == 3
    assert [op["name"] for op in report["ops"]] == ["qk", "softmax", "pv"]
    assert [op["bytes_by_level"][tier] for op in report["ops"]] == [2048, 1536, 1536]
    assert capacity["required"] == 3584 <= capacity["total"]

    ranks = f"{workload['active_ranks']}/{workload['installed_ranks']} ranks"
    assert f"{workload['model']} | prefill | batch 1 | context 16 | {ranks}" in console
    capacity_line = next(line for line in console.splitlines() if line.startswith(f"    {tier} ("))
    reserved = capacity["required"] - capacity["used"]
    assert (f"{capacity['used'] / 2**20:.2f} resident + {reserved / 2**20:.2f} reserved "
            f"/ {capacity['total'] / 2**20:.2f}") in capacity_line
    completion = constraints["memory_completion"]
    assert completion["status"] == "complete"
    assert not completion["missing"]
    assert f"Memory completion {completion.get('qualification', 'complete')}" in console


@pytest.mark.parametrize("preset", ["cerebras_wse3", "groq_tsp"])
def test_rate_preset_checks_local_sram_for_decode(preset, tmp_path, capsys):
    config = DESIGNS / "hbm_decode.yaml"
    design = yaml.safe_load(config.read_text())
    design["hardware"] = preset
    workload = design["workload"]
    workload["model"] = str((DESIGNS / workload["model"]).resolve())
    workload["parallelism"] = {"tp": 1}
    input_path = tmp_path / "decode.yaml"
    input_path.write_text(yaml.safe_dump(design))

    if preset == "cerebras_wse3":
        output = tmp_path / "decode.json"
        assert main(["design", str(input_path), "--json-out", str(output)]) == 0
        result = json.loads(output.read_text())
        capacity = result["constraints"]["capacity_bytes"]["sram"]
        assert 0 < capacity["required"] <= capacity["total"]
        assert result["results"]["step_time_s"] > 0
        # Removing the indexed-read inputs must still refuse the embedding gather.
        from noblewoods import design as api
        raw = api._read_mapping(api._rate_paths()[preset], check_finite=False)
        sram = next(level for level in raw["memory"] if level["name"] == "sram")
        for field in ("access_granularity_bytes", "random_access_efficiency"):
            sram[field] = None
            sram["evidence"].pop(field, None)
        design["hardware"] = raw
        input_path.write_text(yaml.safe_dump(design))

    assert main(["design", str(input_path)]) == 2
    error = capsys.readouterr().err
    assert "Traceback" not in error
    if preset == "groq_tsp":
        assert "tensor 'embed_tokens' (embedding_table" in error
        assert "fits in no memory level of 'groq_tsp' (mem_sram:" in error
    else:
        assert "gather 'embed' reads 'embed_tokens' from memory level 'sram'" in error
        assert "missing random-read parameters: access_granularity_bytes, random_access_efficiency" in error
