"""Rate format input and common evaluator identity."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.design import evaluate_config, inspect_config
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import hardware_from_dict, load_yaml

pytestmark = pytest.mark.usefixtures("hotspot_default")


def _bare():
    return {
        "name": "array",
        "compute": [{"name": "matrix", "kind": "systolic", "shape": [4, 4], "freq_ghz": 1,
                     "macs_per_pe_per_cycle": {"bf16": 1},
                     "source": "https://example.org/spec#matrix"}],
        "memory": [{"name": "store", "technology": "sram", "capacity": "16MiB", "bandwidth": "32GB/s",
                    "stream_efficiency": 1, "energy_pj_per_bit": None,
                    "source": "https://example.org/spec#sram"}],
    }


def _rates(bare):
    return {**deepcopy(bare), "format": "noblewoods.rates/1", "limitations": ["Nominal compute and memory ports."],
            "memory": [{**record, "attachment": "local SRAM"} for record in bare["memory"]]}


def test_rates_share_the_bare_evaluator_representation():
    bare = _bare()
    legacy, explicit = [hardware_from_dict(item) for item in (bare, _rates(bare))]
    assert explicit.compute == legacy.compute
    assert explicit.memory == legacy.memory
    assert explicit.compute[0].peak_macs_per_s("bf16") == 16e9
    assert explicit.memory[0].capacity_bytes == 16 * 1024 * 1024
    assert explicit.memory[0].bandwidth_bytes_per_s == 32e9


@pytest.mark.parametrize(("bandwidth", "seconds"), [("32GB/s", 32e-9), ("128GB/s", 16e-9)])
def test_rate_roofline_and_renaming(bandwidth, seconds):
    bare = _bare()
    bare["compute"] = [{"name": "lanes", "kind": "vector", "freq_ghz": 1,
                        "vector_rates": {"add:bf16": 16}, "assertion": "16 lanes issue one add per cycle."}]
    bare["memory"][0]["bandwidth"] = bandwidth
    weights = Tensor("weight", "weight", 1024, "bf16")
    op = Op("update", "vector", "decode", 256, "bf16", (Access(weights, 1024),),
            vector_ops={"add": 256})
    workload = Workload("test", "decode", 1, 1, 1, [op])
    data = _rates(bare)
    report = evaluate(hardware_from_dict(data), workload, include_latency=False)
    assert report.step_time_s == pytest.approx(seconds, rel=1e-12, abs=0)
    data["compute"][0]["name"] = "processor"
    data["memory"][0]["name"] = "storage"
    renamed = evaluate(hardware_from_dict(data), workload, include_latency=False)
    assert renamed.step_time_s.hex() == report.step_time_s.hex()


def test_direct_matrix_hard_ceiling_and_compulsory_port():
    data = _rates(_bare())
    data["compute"] = [{"name": "products", "kind": "matrix", "macs_per_s": {"bf16": "64GMAC/s"},
                        "operand_ingress_bytes_per_s": "8GB/s", "hard_rate_ceiling": True,
                        "assertion": "64 MACs and eight input bytes per nanosecond."}]
    data["memory"][0].update(bandwidth="64GB/s", shared_ceiling_bytes_per_s="64GB/s")
    weights = Tensor("w", "weight", 64, "bf16")
    inputs = Tensor("x", "activation", 64, "bf16")
    op = Op("gemm", "matmul", "decode", 128, "bf16", (Access(weights, 64), Access(inputs, 64)),
            m=4, n=4, k=4)
    workload = Workload("test", "decode", 1, 1, 1, [op])
    report = evaluate(hardware_from_dict(data), workload, include_latency=False, floor_boundary={})
    assert report.step_time_s == pytest.approx(16e-9, rel=1e-12, abs=0)
    assert report.physical_floor["resources"]["compute:products:mac"]["seconds"] == 1e-9
    assert report.physical_floor["resources"]["intake:products:read"]["seconds"] == 16e-9
    assert "products" not in report.effective_clock_ghz


def test_unpriced_external_idle_cannot_satisfy_board_cap():
    data = _rates(_bare())
    data["compute"] = [{"name": "lanes", "kind": "vector", "freq_ghz": 1, "flops_per_cycle": 16,
                        "energy_pj_per_flop": 1000, "leakage_w": 0,
                        "assertion": "Declared operating point for a hypothetical chip."}]
    data["memory"][0].update(location="off_package", energy_pj_per_bit=0)
    data["package"] = {"area_mm2": 100, "power_limit_w": 1, "assertion": "Declared board limit and die size."}
    data["thermal"] = {"model": "w_per_mm2", "policy": "reject", "max_w_per_mm2": 1,
                       "assertion": "Declared die test limit."}
    weights = Tensor("w", "weight", 64, "bf16")
    op = Op("add", "vector", "decode", 128, "bf16", (Access(weights, 64),))
    workload = Workload("test", "decode", 1, 1, 1, [op])
    missing = evaluate(hardware_from_dict(data), workload, include_latency=False)
    assert missing.summary()["power_w"] is None
    assert missing.metric_coverage["board_power"] == ["memory.store.leakage_w"]
    assert missing.thermal_checked
    assert missing.summary()["step_time_s"] == 8e-9
    data["memory"][0]["leakage_w"] = 0
    complete = evaluate(hardware_from_dict(data), workload, include_latency=False)
    assert complete.metric_coverage["board_power"] == []
    assert complete.summary()["step_time_s"] > missing.step_time_s
    assert "power limit" in complete.clock_limited_by


def test_rate_override_rebinds_sourced_field():
    from noblewoods.run import load_hw

    data = _rates(_bare())
    with pytest.raises(ValueError, match=r"hardware.compute.matrix.freq_ghz: override requires"):
        load_hw(data, patch={"compute": [{"name": "matrix", "freq_ghz": 2}]})
    hw = load_hw(data, patch={"compute": [{"name": "matrix", "freq_ghz": 2,
                                         "assertion": "Double the nominal clock for the feasibility sweep."}]})
    row = hw.meta["rate_inputs"]["compute"][0]
    assert row["evidence"]["freq_ghz"]["kind"] == "asserted"
    assert row["evidence"]["shape.0"]["kind"] == "published"
    changed = load_hw(data, overrides={"memory.store.bandwidth": "16GB/s"})
    assert changed.memory[0].bandwidth_bytes_per_s == 16e9
    assert changed.meta["rate_inputs"]["memory"][0]["evidence"]["bandwidth"]["kind"] == "asserted"


def test_rate_memory_installed_on_the_characterized_host():
    data = {
        "hardware": {"extends": "fabric_hbm", "tiers": [
            {"name": "sram", "size": None, "regions": None, "active_banks_per_region": None,
             "rates": {"capacity": "16MiB", "bandwidth": "32GB/s", "stream_efficiency": 1,
                       "area_mm2": 100, "latency_ns": 8,
                       "assertion": "Allocate the prototype SRAM rectangle and shared port."}}]},
    }
    tier = inspect_config(data)["fabric"]["memory"]["sram"]
    assert tier["bandwidth"]["device_peak_bytes_per_s"] == 32e9
    assert tier["area_mm2"] == 100
    data["hardware"]["tiers"][0]["rates"]["area_mm2"] = 900
    with pytest.raises(ValueError, match="SRAM consumes more area than the die"):
        inspect_config(data)


def test_time_only_collective_uses_the_named_rank_service():
    data = _rates(_bare())
    data["system"] = {"chips": 2, "interconnect": {"topology": "ring", "link_bandwidth": "32GB/s",
                                                  "links_per_chip": 1, "latency_us": 0.1,
                                                  "assertion": "One ring link per rank with the stated service."},
                      "assertion": "The two endpoints form the installed ring."}
    op = Op("reduction", "collective", "decode", 0, "bf16", collective="all_reduce", collective_bytes=3200)
    workload = Workload("test", "decode", 1, 1, 1, [op],
                        {"parallelism": {"tp": 2},
                         "collectives": {"reduction": {"axis": "tp", "group_size": 2, "payload_bytes": 3200}}})
    report = evaluate(hardware_from_dict(data), workload)
    assert report.step_time_s == pytest.approx(0.3e-6, rel=1e-12, abs=0)
    assert report.summary()["energy_by_component"] is None
    assert "system.interconnect.energy_pj_per_bit" in report.metric_coverage["dynamic_energy"]


@pytest.fixture
def small_model(tmp_path):
    model = tmp_path / "config.json"
    model.write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 32,
        "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 32, "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5, "tie_word_embeddings": False,
    }))
    return str(model)


@pytest.mark.parametrize("wire_priced", [True, False])
@pytest.mark.usefixtures("isolated_thermal")
def test_sparse_mixed_memory_charges_cross_pool_transfer(small_model, wire_priced):
    mixed = {"extends": "fabric_hbm", "tiers": [
        {"name": "sram", "size": None, "regions": None, "active_banks_per_region": None,
         "rates": {"capacity": "16MiB", "bandwidth": "32GB/s", "stream_efficiency": 1,
                   "area_mm2": 100, "latency_ns": 8, "access_granularity_bytes": 32,
                   "random_access_efficiency": 1, "assertion": "Local SRAM with a 32-byte port."}}]}
    graph = {
        "pools": {"source": {"hardware": mixed}, "target": {"hardware": "fabric_hbm"}},
        "stages": [{"name": name, "pool": pool, "workload": {"model": small_model, "context": 8, "phase": phase},
                    "placement": [{"class": "kv_cache", "level": "sram"}]}
                   for name, pool, phase in (("prompt", "source", "prefill"), ("decode", "target", "decode"))],
        "links": {"path": {"attachment": "scaleup_board", "lanes": 4, "lane_gbps": 45, "length_mm": 50,
                           "price_energy": wire_priced}},
        "transfers": [{"from": "prompt", "to": "decode", "tensor": "kv_cache", "link": "path"}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1}},
        "options": {"exclude_terms": ["thermal"]},
    }
    result = evaluate_config(graph)
    transfer, = result["transfers"]
    assert transfer["seconds_per_request"] > transfer["link_seconds_per_request"] > 0
    assert transfer["source_buffer_j_per_request"] is None
    assert transfer["missing_energy"] == {"source": ["memory.sram.energy_pj_per_bit"],
                                          **({} if wire_priced else {"wire": ["links.path.energy_pj_per_bit"]})}
    assert transfer["target_buffer_j_per_request"] > 0
    if wire_priced:
        assert transfer["link_energy_j_per_request"] > 0
    else:
        assert transfer["link_energy_j_per_request"] is None
    assert result["stages"][1]["energy_j_per_request"] > 0
    assert result["results"]["energy_j_per_request"] is None

    if not wire_priced:
        graph["schedule"].update(simulation={"arrival_rates_rps": [2000], "duration_s": 0.025, "warmup_s": 0,
                                              "max_batch_size": 1, "arrival_process": "regular"},
                                 slo={"ttft_s": 1, "tpot_s": 1})
        graph["schedule"]["requests"].update(decode_tokens=4, mix=[{"prompt_tokens": 8, "output_tokens": 4}])
        # Unpriced wire energy cannot be checked against the board limit, so serving is refused
        # and no load simulation runs.
        refused = evaluate_config(graph)
        assert refused["results"]["feasible"] is False and "simulation" not in refused
        assert any("wire energy is unavailable" in reason for reason in refused["results"]["infeasibility_reasons"])


def test_time_only_speculation_prices_both_reachable_branches(small_model):
    profile = Path(__file__).resolve().parents[1] / "validation" / "gpu" / "design" / "a100_pcie_80gb.yaml"
    workload = {"model": small_model, "context": 8, "phase": "decode",
                "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
    graph = {
        "pools": {"shared": {"hardware": str(profile)}},
        "stages": [{"name": name, "pool": "shared", "workload": workload} for name in ("draft", "verify")],
        "schedule": {"policy": "speculative", "draft": "draft", "verifier": "verify", "lookahead": 2,
                     "acceptance": 0.5, "assume_compatible_tokenizers": True},
    }
    result = evaluate_config(graph, detail=True)
    proposal = result["stages"][0]
    branches = proposal["constraints"]["branches"]
    assert set(branches) == {"without_catchup", "with_catchup"}
    assert result["results"]["energy_j_per_request"] is None
    assert "draft_with_catchup" in result["detail"]
    expected = sum(branches[name]["probability"] * result["detail"][detail]["step_time_s"]
                   for name, detail in (("without_catchup", "draft_round"), ("with_catchup", "draft_with_catchup")))
    assert proposal["service_seconds_per_request"] == expected


@pytest.mark.parametrize(("card", "instances", "width", "rate"),
                         [("a100_pcie_80gb", 5, 1024, 1935e9), ("rtx3070", 8, 32, 448e9)])
def test_rate_pin_organization_reproduces_gpu_command_timing(card, instances, width, rate):
    path = Path(__file__).resolve().parents[1] / "validation" / "gpu" / "design" / f"{card}.yaml"
    hw = hardware_from_dict(load_yaml(path))
    tier = hw.memory[-1]
    pins = hw.meta["rate_description"]["memory"][tier.name]
    assert tier.bandwidth_bytes_per_s == rate
    assert pins["instances"] == instances
    assert pins["device_io_bits"] == width
    assert pins["dram_timing"]["rated_per_instance_bytes_per_s"] * instances == rate


@pytest.mark.parametrize(
    ("section", "field", "value", "path"),
    [("compute", "source", None, "hardware.compute.matrix.shape"),
     ("compute", "freq_ghz", True, "hardware.compute.matrix.freq_ghz"),
     ("compute", "concurrent_with", ["missing"], "hardware.compute.matrix.concurrent_with"),
     ("memory", "capacity", "16unknown", "hardware.memory.store.capacity"),
     ("memory", "stream_efficiency", None, "hardware.memory.store.stream_efficiency"),
     ("memory", "data_io_bits", 16, "hardware.memory.store.device_io_bits")],
)
def test_invalid_rate_field_path(section, field, value, path):
    data = _rates(_bare())
    record = data[section][0]
    if value is None:
        record.pop(field)
    else:
        record[field] = value
    with pytest.raises(ValueError, match=path):
        hardware_from_dict(data)


@pytest.mark.parametrize("priced", [False, True])
def test_unused_transfer_has_zero_incremental_energy(small_model, priced):
    rate = {"capacity": "16MiB", "bandwidth": "16GB/s", "stream_efficiency": 1, "area_mm2": 100,
            "latency_ns": 8, "access_granularity_bytes": 32, "random_access_efficiency": 1,
            "assertion": "Declared local SRAM port and installed array dimensions."}
    if priced:
        rate["energy_pj_per_bit"] = 2
    mixed = {"extends": "fabric_hbm", "tiers": [{"name": "sram", "size": None, "regions": None,
                                               "active_banks_per_region": None, "rates": rate}]}
    result = evaluate_config({
        "pools": {"a": {"hardware": mixed}, "b": {"hardware": "fabric_hbm"}},
        "stages": [{"name": stage, "pool": pool, "workload": {"model": small_model, "phase": phase, "context": 8},
                    "placement": [{"class": "kv_cache", "level": "sram"}]}
                   for stage, pool, phase in (("prompt", "a", "prefill"), ("generate", "b", "decode"))],
        "links": {"path": {"attachment": "scaleup_board", "lanes": 4, "lane_gbps": 45, "length_mm": 50,
                           "price_energy": priced}},
        "transfers": [{"from": "prompt", "to": "generate", "tensor": "kv_cache", "link": "path"}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 4, "prefill_fraction": 0}},
        "options": {"exclude_terms": ["thermal"]},
    })
    prompt, decode = result["stages"]
    transfer, = result["transfers"]
    assert prompt["calls_per_request"] == transfer["calls_per_request"] == 0
    assert transfer["bytes_per_call"] > 0 and transfer["seconds_per_request"] == 0
    assert transfer["source_copy_j_per_request"] == transfer["energy_j_per_request"] == 0
    assert "missing_energy" not in transfer
    assert decode["calls_per_request"] == 4 and decode["energy_j_per_request"] > 0
    assert result["results"]["energy_j_per_request"] == decode["energy_j_per_request"]
    assert result["results"]["tokens_per_j"] is None
    assert result["results"]["nominal_tokens_per_j"] == 4 / decode["energy_j_per_request"]


def test_mixed_controller_requires_closed_geometry_and_domain():
    design = load_yaml(Path(__file__).resolve().parents[1] / "examples/design/rate_mixed_attention.yaml")
    original = design["hardware"]
    different_clock = deepcopy(original)
    different_clock["clock_domains"] = {"mode": "shared"}
    alternate = different_clock["logic"]["compute"][1]
    alternate["freq_ghz"] /= 2
    with pytest.raises(ValueError, match=rf"hardware.logic.compute.{alternate['name']}.freq_ghz:.*crossing"):
        inspect_config({"hardware": different_clock})
    other_die = deepcopy(original)
    other_die["dies"].append({"name": "separate", "role": "logic", "node": "freepdk45", "area_mm2": 100})
    with pytest.raises(ValueError, match=r"dies.*exactly one compute die.*disconnected"):
        inspect_config({"hardware": other_die})


def test_separate_logic_dies_have_independently_budgeted_clocked_endpoints():
    mixed = load_yaml(Path(__file__).resolve().parents[1] / "examples/design/rate_mixed_attention.yaml")["hardware"]
    for unit in mixed["logic"]["compute"]:
        unit["freq_ghz"] *= 0.5
    mixed["logic"]["compute"][0]["operand_ingress_bytes_per_s"] = "32GB/s"
    inspection = inspect_config({
        "pools": {"producer": {"hardware": mixed}, "consumer": {"hardware": "fabric_hbm"}},
        "stages": [{"name": "prompt", "pool": "producer"}, {"name": "generate", "pool": "consumer"}],
        "links": {"path": {"attachment": "scaleup_board", "lanes": 4, "lane_gbps": 45, "length_mm": 50}},
        "transfers": [{"from": "prompt", "to": "generate", "tensor": "kv_cache", "link": "path"}],
    })
    endpoints = inspection["links"]["path"]["endpoints"]
    source, target = endpoints["producer"], endpoints["consumer"]
    assert source["clock_ghz"] == 0.25 and target["clock_ghz"] != source["clock_ghz"]
    for route in (source, target):
        assert route["bandwidth_bytes_per_s"] >= route["requested_bytes_per_s"]
        assert 0 < route["track_area_mm2"] <= route["track_budget_mm2"]
        assert 0 < route["area_mm2"] <= route["available_cell_area_mm2"]
