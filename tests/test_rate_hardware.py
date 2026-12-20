"""Rate format input and common evaluator identity."""

from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path

import pytest

from noblewoods.cli import _print_memory_controllers
from noblewoods.evaluate import evaluate, hardware_sources
from noblewoods.design import evaluate_config, inspect_config
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.mappers.base import GatherMemoryCharacterizationError, LevelTraffic, declared_traffic, transfer_times
from noblewoods.memory_completion import memory_paths
from noblewoods.spec import hardware_from_dict, load_yaml

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")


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


def test_residual_idle_placement_requires_its_own_source():
    data = _rates(_bare())
    path = "meta.thermal_attribution.package_static_residual"
    residual = {"destinations": "off_stack"}
    data["meta"] = {"thermal_attribution": {"source": "https://example.org/link", "package_static_residual": residual}}
    with pytest.raises(ValueError, match=r"package_static_residual\.source: required"):
        hardware_from_dict(data)
    residual["source"] = {"document": "Idle power characterization", "location": "Table 2"}
    sources = hardware_sources(hardware_from_dict(data))
    assert sources[path] == "Idle power characterization, Table 2"
    assert sources["meta.thermal_attribution"] == "https://example.org/link"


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
                       "access_granularity_bytes": 8, "indexed_read_issue_ns": 2,
                       "assertion": "Allocate the prototype SRAM rectangle and shared port."}}]},
    }
    tier = inspect_config(data)["fabric"]["memory"]["sram"]
    assert tier["bandwidth"]["device_peak_bytes_per_s"] == 32e9
    assert tier["area_mm2"] == 100
    from noblewoods.design import _hardware_config, _load_design_hardware

    installed = _load_design_hardware(_hardware_config(data, Path.cwd()))
    sram = next(level for level in installed.memory if level.name == "sram")
    assert sram.access_granularity_bytes == 8
    assert sram.indexed_read_issue_ns == 2
    issue_path = "memory.sram.indexed_read_issue_ns"
    source = "The experiment issues one aligned word every six nanoseconds."
    override = {**data, "asserted": {issue_path: {"value": 6, "scope": "memory.sram", "source": source}}}
    inspected = inspect_config(override)
    fields = inspected["fabric"]["input_evidence"]["fields"]
    level = next(level for level in inspected["memory"] if level["name"] == "sram")
    assert fields[issue_path] == {"kind": "asserted", "value": 6, "scope": "memory.sram", "reason": source}
    assert fields["memory.sram.per_instance.indexed_read_issue_ns"]["value"] == 2
    assert level["indexed_read_issue_ns"] == 6
    assert level["assumptions"]["indexed_read_issue_ns"] == source
    rates = data["hardware"]["tiers"][0]["rates"]
    rates["random_row_max_bytes"] = 8
    with pytest.raises(ValueError, match="indexed_read_issue_ns is incompatible with random_row_max_bytes"):
        inspect_config(data)
    del rates["random_row_max_bytes"]
    rates["area_mm2"] = 900
    with pytest.raises(ValueError, match="SRAM consumes more area than the die"):
        inspect_config(data)


@pytest.mark.parametrize("row_bytes", [16, 32])
def test_local_fabric_rate_preserves_indexed_row_scope(row_bytes):
    from noblewoods.design import _hardware_config, _load_design_hardware

    rates = {
        "capacity": "16MiB", "bandwidth": "32GB/s", "stream_efficiency": 1,
        "area_mm2": 100, "latency_ns": 8, "access_granularity_bytes": 8,
        "assertion": "Allocate the prototype SRAM rectangle and shared port.",
        "random_access_efficiency": 0.25,
        "evidence": {"random_access_efficiency": {
            "kind": "asserted", "reason": "Charge one quarter of the port rate for 32-byte rows.",
            "row_bytes": 32,
        }},
    }
    tier = {"name": "sram", "size": None, "regions": None, "active_banks_per_region": None, "rates": rates}
    data = {"hardware": {"extends": "fabric_hbm", "tiers": [tier]}}
    hw = _load_design_hardware(_hardware_config(data, Path.cwd()))
    sram = next(level for level in hw.memory if level.name == "sram")
    table = Tensor("table", "embedding_table", 1024, "int8")
    gather = Op("lookup", "gather", "decode", 0, "int8", (Access(table, row_bytes),),
                gather_rows=1, gather_row_bytes=row_bytes)
    if row_bytes == 16:
        with pytest.raises(GatherMemoryCharacterizationError,
                           match="16-byte row; missing random-read parameters: random_access_efficiency"):
            declared_traffic(gather, {"table": sram}, hw)
    else:
        traffic = declared_traffic(gather, {"table": sram}, hw)
        assert traffic["sram"]["table"].read_bytes == 32
        assert transfer_times(hw, traffic, 1.0)["memory:sram"] == pytest.approx(32 / (32e9 * 0.25))


def test_generated_openram_indexed_schedule_binds_declaration_and_clock_evidence():
    data = {"hardware": {"extends": "fabric_hbm",
                         "tiers": [{"name": "sram", "indexed_read_schedule": "serial"}]}}
    inspected = inspect_config(data)
    fabric = inspected["fabric"]
    schedule = fabric["memory"]["sram"]["indexed_read_schedule"]
    fields = fabric["input_evidence"]["fields"]
    level = next(level for level in inspected["memory"] if level["name"] == "sram")
    mode = "memory.sram.indexed_read_schedule"
    clock = "memory.sram.sram_rated_clock_ghz"
    design_clock = "memory.sram.sram_design_clock_ghz"
    min_period = "memory.sram.sram_macro_min_period_ns"
    issue = fields["memory.sram.indexed_read_issue_ns"]

    assert level["access_granularity_bytes"] == 8
    assert fields[mode]["value"] == schedule["mode"] == "serial"
    assert fields[mode]["kind"] == fields[design_clock]["kind"] == "asserted"
    assert fields[min_period]["kind"] == "characterized"
    assert "OpenRAM" in fields[min_period]["source"]
    assert fields[clock]["inputs"] == [design_clock, min_period]
    assert fields[clock]["value"] == schedule["clock_ghz"] <= fields[design_clock]["value"]
    assert 1 / fields[clock]["value"] >= fields[min_period]["value"]
    assert issue["kind"] == "derived"
    assert issue["inputs"] == [mode, clock]
    assert issue["value"] == level["indexed_read_issue_ns"] == pytest.approx(1 / fields[clock]["value"])
    assert "H-tree propagation is modeled separately" in issue["source"]

    source = "The experiment issues one aligned word every six nanoseconds."
    issue_path = "memory.sram.indexed_read_issue_ns"
    data["asserted"] = {issue_path: {"value": 6, "scope": "memory.sram", "source": source}}
    inspected = inspect_config(data)
    issue = inspected["fabric"]["input_evidence"]["fields"][issue_path]
    level = next(level for level in inspected["memory"] if level["name"] == "sram")
    assert issue["kind"] == "asserted"
    assert issue["value"] == level["indexed_read_issue_ns"] == 6
    assert issue["reason"] == level["assumptions"]["indexed_read_issue_ns"] == source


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


def _priced_transfer_pool(hardware):
    """Price array rails and installed idle independently of the explicit cross-pool wire."""
    from priced_inputs import priced

    return {"hardware": priced(hardware, transport=True)}


@pytest.mark.parametrize("wire_priced", [True, False])
@pytest.mark.usefixtures("isolated_thermal")
def test_sparse_mixed_memory_charges_cross_pool_transfer(small_model, wire_priced):
    mixed = {"extends": "fabric_hbm", "tiers": [
        {"name": "sram", "size": None, "regions": None, "active_banks_per_region": None,
         "rates": {"capacity": "16MiB", "bandwidth": "32GB/s", "stream_efficiency": 1,
                   "area_mm2": 100, "latency_ns": 8, "access_granularity_bytes": 32,
                   "random_access_efficiency": 1, "assertion": "Local SRAM with a 32-byte port."}}]}
    graph = {
        "pools": {"source": _priced_transfer_pool(mixed), "target": _priced_transfer_pool("fabric_hbm")},
        "stages": [{"name": name, "pool": pool, "workload": {"model": small_model, "context": 8, "phase": phase},
                    "placement": [{"class": "kv_cache", "level": "sram"}]}
                   for name, pool, phase in (("prompt", "source", "prefill"), ("decode", "target", "decode"))],
        "links": {"path": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 45, "length_mm": 50,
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


def test_rated_gddr6_device_burst_supplies_completion_granule():
    data = _rates(_bare())
    data["memory"] = [{
        "name": "store", "technology": "gddr6", "capacity": "1GiB", "bandwidth": "56GB/s",
        "data_io_bits": 32, "device_io_bits": 32, "lane_rate_gbps": 14,
        "location": "off_package", "attachment": "external GDDR6",
        "assertion": "Synthetic device organization for the x16 channel and BL16 service test.",
    }]
    hw = hardware_from_dict(data)
    level, = hw.memory
    assert level.access_granularity_bytes is None
    assert level.dram_timing["organization"]["burst_bytes"] == 32
    traffic = {"store": {"operand": LevelTraffic(read_bytes=12)}}
    path, = memory_paths(hw, traffic)
    assert "memory.store.access_granularity_bytes" not in path.missing
    assert any(stage.name == "store read data" and stage.beat_s > 0 for stage in path.stages)
    untimed = replace(hw, memory=[replace(level, dram_timing=None, controller_pipeline=None)])
    path, = memory_paths(untimed, traffic)
    assert "memory.store.access_granularity_bytes" in path.missing

    data["memory"][0].update(link="host", io_included=False, controller_pipeline={
        "clock_ghz": 1, "request_cycles": 1, "response_cycles": 1, "memory_side_links": 0,
        "source": "Synthetic host controller boundary.",
    })
    data["links"] = {"host": {
        "kind": "serdes", "lanes": 8, "lane_rate_gbps": 8, "wires_per_bit": 1,
        "latency_ns": 1, "assertion": "Synthetic host transport.",
    }}
    path, = memory_paths(hardware_from_dict(data), traffic)
    assert "memory.store.access_granularity_bytes" in path.missing
    host = next(stage for stage in path.stages if stage.name == "return host data")
    assert host.beat_s == 0
    assert host.stream_s == pytest.approx(12 / 8e9, abs=1e-16)

    data["memory"][0]["access_granularity_bytes"] = 64
    path, = memory_paths(hardware_from_dict(data), traffic)
    assert "memory.store.access_granularity_bytes" not in path.missing
    assert next(stage for stage in path.stages if stage.name == "return host data").beat_s > 0


def test_declared_hbm3_pin_budget_requires_a_supported_timed_attachment():
    data = _rates(_bare())
    source = {"document": "JEDEC JESD238A", "location": "Table 1, cited by document number"}
    data["memory"] = [{
        "name": "store", "technology": "hbm3", "capacity": "16GiB", "bandwidth": "716.8GB/s",
        "data_io_bits": 1024, "device_io_bits": 1024, "lane_rate_gbps": 5.6,
        "location": "package_25d", "attachment": "silicon interposer", "link": "bump",
        "request_path": ["bump"], "io_included": False, "source": source,
    }]
    data["links"] = {"bump": {
        "kind": "interposer_25d", "lanes": 1024, "lane_rate_gbps": 5.6, "wires_per_bit": 1,
        "latency_ns": 0.027, "assertion": "Declared 27 ps transit for the test route.",
    }}
    hw = hardware_from_dict(data)
    tier, = hw.memory
    description = hw.meta["rate_description"]
    phase = json.loads(json.dumps(description["memory"]["store"]["memory_interface"]))
    pins = phase["hbm3_pins"]
    assert "routed_dq" not in pins
    assert phase["qualification"] == "unresolved"
    sample = pins["read"]["sample_after_rl_ns"]
    assert pins["read"]["valid_by_after_rl_ns"] == pytest.approx(2.55)
    assert tier.controller_pipeline["read_pin_sample_ns"] == sample
    assert "analog_phy_endpoint" in hw.links["bump"].timing_unknown
    console = StringIO()
    _print_memory_controllers(description, file=console)
    assert "Device command phase unresolved" in console.getvalue()
    assert f"sample at RL + {sample:.9g} ns" in console.getvalue()
    assert "Unresolved host" in console.getvalue()

    pipe = {key: value for key, value in tier.controller_pipeline.items()
            if key not in ("read_pin_sample_ns", "read_pin_source")}
    baseline = replace(hw, memory=[replace(tier, controller_pipeline=pipe)])
    burst = tier.dram_timing["organization"]["burst_bytes"]
    read = {"store": {"operand": LevelTraffic(read_bytes=burst)}}
    before, after = (
        next(stage for stage in memory_paths(config, read)[0].stages if stage.name == "store read data")
        for config in (baseline, hw)
    )
    assert (after.delay_s - before.delay_s) * 1e9 == pytest.approx(sample)
    assert (after.beat_s, after.stream_s) == (before.beat_s, before.stream_s)

    unsupported = deepcopy(data)
    unsupported["memory"][0].update(bandwidth="640GB/s", lane_rate_gbps=5)
    unsupported["links"]["bump"]["lane_rate_gbps"] = 5
    other = hardware_from_dict(unsupported)
    assert "read_pin_sample_ns" not in other.memory[0].controller_pipeline
    untimed = deepcopy(data)
    del untimed["links"]["bump"]["latency_ns"]
    no_attachment = hardware_from_dict(untimed)
    assert "read_pin_sample_ns" not in no_attachment.memory[0].controller_pipeline

    unqualified = []
    explicit_geometry = deepcopy(data)
    explicit_geometry["memory"][0].update(
        capacity="14GiB", device_capacity="16GiB",
        dq_geometry={"selected_bits": 1024, "alternatives_bits": [896, 1024],
                     "basis": "Active channels of the test stack."},
    )
    geometry_hw = hardware_from_dict(explicit_geometry)
    assert geometry_hw.memory[0].controller_pipeline["read_pin_sample_ns"] == sample
    for fixture, hop_fields in (
        (data, {"kind": "serdes"}), (data, {"lane_rate_gbps": 6.4}), (data, {"wires_per_bit": 2}),
        (explicit_geometry, {"lane_rate_gbps": 6.4}),
    ):
        incompatible = deepcopy(fixture)
        incompatible["links"]["bump"].update(hop_fields)
        compiled = hardware_from_dict(incompatible)
        assert compiled.links["bump"].lane_rate_gbps == incompatible["links"]["bump"]["lane_rate_gbps"]
        assert "read_pin_sample_ns" not in compiled.memory[0].controller_pipeline
        assert "hbm3_pins" not in compiled.meta["rate_description"]["memory"]["store"]["memory_interface"]
        unqualified.append((compiled, {}))

    for config, fields in (
        (other, {}),
        (no_attachment, {}),
        *unqualified,
        (hw, {"read_pin_sample_ns": 1.0}),
        (hw, {"read_pin_source": "authored delay"}),
    ):
        bad_pipe = {**tier.controller_pipeline, **fields}
        bad = replace(config, memory=[replace(config.memory[0], controller_pipeline=bad_pipe)])
        with pytest.raises(ValueError, match="timed HBM3 device attachment and its JESD238A speed-bin"):
            bad.validate()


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
        "pools": {"a": _priced_transfer_pool(mixed), "b": _priced_transfer_pool("fabric_hbm")},
        "stages": [{"name": stage, "pool": pool, "workload": {"model": small_model, "phase": phase, "context": 8},
                    "placement": [{"class": "kv_cache", "level": "sram"}]}
                   for stage, pool, phase in (("prompt", "a", "prefill"), ("generate", "b", "decode"))],
        "links": {"path": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 45, "length_mm": 50,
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
    assert result["results"]["tokens_per_j"] is not None
    assert result["results"]["tokens_per_j"] == 4 / decode["energy_j_per_request"]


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
        "links": {"path": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 45, "length_mm": 50}},
        "transfers": [{"from": "prompt", "to": "generate", "tensor": "kv_cache", "link": "path"}],
    })
    endpoints = inspection["links"]["path"]["endpoints"]
    source, target = endpoints["producer"], endpoints["consumer"]
    assert source["clock_ghz"] == 0.25 and target["clock_ghz"] != source["clock_ghz"]
    for route in (source, target):
        assert route["bandwidth_bytes_per_s"] >= route["requested_bytes_per_s"]
        assert 0 < route["track_area_mm2"] <= route["track_budget_mm2"]
        assert 0 < route["area_mm2"] <= route["available_cell_area_mm2"]
