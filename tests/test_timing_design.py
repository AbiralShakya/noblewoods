"""Published GPU timing ceilings through the design entry point."""

import json
from pathlib import Path

import pytest
import yaml

from vlsr.cli import main
from vlsr.design import evaluate_config, inspect_config
from vlsr.mappers.accelforge import accelforge_available
from vlsr.run import load_hw


GPU_CONFIGS = Path(__file__).resolve().parents[1] / "validation" / "gpu" / "design"


@pytest.mark.parametrize(
    ("card", "tier", "supply", "bf16_peak"),
    [("a100_pcie_80gb", "hbm", 1935e9, 311.86944e12), ("rtx3070", "dram", 448e9, 40.6272e12)],
)
def test_gpu_design_ceiling_is_sourced_and_energy_unavailable(tmp_path, capsys, card, tier, supply, bf16_peak):
    hardware = GPU_CONFIGS / f"{card}.yaml"
    model = tmp_path / "config.json"
    model.write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 128,
        "intermediate_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 128, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5, "tie_word_embeddings": False,
    }))
    design = {
        "hardware": str(hardware),
        "workload": {
            "model": model.name, "phase": "decode", "context": 64,
            "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16"),
        },
    }
    config = tmp_path / "design.yaml"
    config.write_text(yaml.safe_dump(design))
    inspection = inspect_config(config)
    bandwidth = inspection["fabric"]["memory"][tier]["bandwidth"]
    assert bandwidth["device_peak_bytes_per_s"] == supply
    assert bandwidth["weight_port_bytes_per_s"] is None
    assert bandwidth["effective_weight_bytes_per_s"] is None
    device_timing = inspection["fabric"]["memory"][tier]["dram_timing"]
    assert 0 < device_timing["effective_bytes_per_s"] < supply
    assert device_timing["rated_per_instance_bytes_per_s"] * device_timing["instances"] == supply
    assert device_timing["ns_per_burst"]["refresh"] > 0
    assert 2 * load_hw(hardware).compute[0].peak_macs_per_s("bf16") == pytest.approx(bf16_peak)
    path = tmp_path / "result.json"
    assert main(["design", str(config), "--detail", "--json-out", str(path)]) == 0
    output = capsys.readouterr()
    result = json.loads(path.read_text())
    assert "energy unavailable" in output.out
    assert "package.area_mm2" not in result["results"]["metric_coverage"]["power_density"]
    assert "tokens/s" in output.out
    assert result["results"]["tokens_per_j"] is None
    range_metrics = result["estimate_range"]["optimistic"]["metrics"]
    assert range_metrics["tokens_per_j"] is None
    assert range_metrics["energy_j"] is None
    assert result["results"]["step_time_s"] > 0
    assert result["constraints"]["energy_j_per_rank"] is None
    if accelforge_available():  # the analytic mapper keeps no native plan count or fallback record
        mapping = result["constraints"]["mapping"]
        assert mapping["native_gemms"] == 0
        matrix_fallbacks = [message for message in mapping["fallback_messages"]
                            if "weight-stationary systolic unit" in message]
        assert matrix_fallbacks
        assert all(message in output.out for message in mapping["fallback_messages"])
    assert result["constraints"]["bytes_moved_by_tier"]["smem"] > 0
    assert result["constraints"]["bytes_moved_by_tier"][tier] > 0
    charged = result["constraints"]["dram_timing"][tier]
    assert charged["charged_service_s"] > charged["rated_service_s"]
    assert charged["sensitivity"]["longer_tRFC_service_s"] > charged["charged_service_s"]
    assert "pin peak" in output.out and "DQ turnaround" in output.out
    assert all(op["energy_j"] is None for op in result["report"]["ops"])
    scratch = result["constraints"]["capacity_bytes"]["smem"]
    assert 0 < scratch["reserved_scratch"] <= scratch["total"]

    graph = {
        "pools": {"card": {"hardware": str(hardware)}},
        "stages": [{"name": "forward", "pool": "card", "workload": {**design["workload"], "model": str(model)}}],
        "schedule": {"policy": "sequential", "requests": {"decode_tokens": 1}},
    }
    scheduled = evaluate_config(graph, detail=True)
    assert scheduled["stages"][0]["seconds_per_call"] == pytest.approx(result["results"]["step_time_s"])
    assert scheduled["results"]["energy_j_per_request"] is None
    assert scheduled["stages"][0]["energy_j_per_call"] is None
    assert scheduled["stages"][0]["constraints"]["dram_timing"][tier] == charged
    assert scheduled["cost_proxy"] is None
    assert scheduled["hardware"]["pools"]["card"]["fabric"]["memory"][tier]["bandwidth"] == bandwidth

    graph["pools"]["reference"] = {"hardware": "fabric_hbm"}
    graph["stages"].append({"name": "other", "pool": "reference", "workload": graph["stages"][0]["workload"]})
    graph["schedule"] = {"policy": "mixed", "requests": {"forward": 1, "other": 1}}
    config.write_text(yaml.safe_dump(graph))
    assert main(["design", str(config), "--json-out", str(path)]) == 0
    pool_report = json.loads(path.read_text())["hardware"]["pools"]
    assert set(pool_report) == {"card", "reference"}
    console = capsys.readouterr().out
    assert "Pool card" in console and "Pool reference" in console
    assert pool_report["reference"]["fabric"]["memory"]["hbm"]["bandwidth"]["weight_port_bytes_per_s"] > 0

    bad = yaml.safe_load(hardware.read_text())
    next(level for level in bad["memory"] if level["name"] == tier)["data_io_bits"] *= 2
    design["hardware"] = bad
    with pytest.raises(ValueError, match="peak bandwidth disagrees with width and lane rate"):
        evaluate_config(design)
