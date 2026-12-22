"""Physical ownership and refusal of mismatched or unavailable process collateral."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import subprocess
from subprocess import check_output

import pytest
import yaml

from vlsr.backends import openram, openroad
from vlsr.cli import main
from vlsr.fabric import compile_fabric
from vlsr.presets import preset_path
from vlsr.process_nodes import process_evidence, validate_process_evidence
from vlsr.process_quicklook import quick_look
from vlsr.spec import load_yaml


@pytest.mark.parametrize("bad_node", [None, 7, ["asap7"], "ASAP7", "freepdk7"])
def test_malformed_or_unknown_process_has_a_named_field(bad_node):
    fabric = load_yaml(preset_path("fabric_hbm"))
    die = fabric["dies"][0]
    die["node"] = bad_node
    with pytest.raises(ValueError, match=rf"hardware\.dies\.{die['name']}\.node: expected a process node"):
        compile_fabric(fabric)


def test_local_sram_cannot_use_another_dies_wiring_or_bitcells():
    fabric = load_yaml(preset_path("fabric_hbm"))
    fabric["dies"][0]["node"] = "asap7"
    fabric["tiers"][0]["node"] = "freepdk45"
    field = fabric["tiers"][0]["name"]
    with pytest.raises(ValueError, match=rf"hardware\.tiers\.{field}\.node: freepdk45 cannot .* asap7 die"):
        compile_fabric(fabric)


def test_incompatible_carrier_attachment_needs_endpoint_evidence():
    fabric = load_yaml(preset_path("fabric_hbm"))
    fabric["dies"].append({"name": "carrier", "role": "io", "node": "asap7", "area_mm2": 30})
    fabric["tiers"][-1]["host"] = "carrier"
    fabric["carrier_link"] = {"host": "carrier", "attachment": "hybrid_bond", "window_mm2": 10}
    with pytest.raises(ValueError, match=r"hardware\.carrier_link\.attachment: no characterized freepdk45 to asap7"):
        compile_fabric(fabric)


@pytest.mark.parametrize("mode", [[], ["--inspect"]])
def test_unavailable_sram_refuses_the_design_before_mapping(tmp_path, capsys, mode):
    fabric = load_yaml(preset_path("fabric_hbm"))
    fabric["dies"][0]["node"] = "asap7"
    config = tmp_path / "node.yaml"
    config.write_text(yaml.safe_dump({"hardware": fabric}))
    output = tmp_path / "result.json"
    assert main(["design", str(config), "--json-out", str(output), *mode]) == 2
    err = capsys.readouterr().err
    tier = fabric["tiers"][0]["name"]
    assert f"hardware.tiers.{tier}.node: asap7 lacks characterization for SRAM macro" in err
    assert "Traceback" not in err
    refusal = json.loads(output.read_text())
    assert set(refusal) == {"field", "reason", "status"}
    assert refusal["status"] == "unavailable"


def test_mislabelled_openram_and_openroad_records_are_refused(tmp_path, monkeypatch):
    ram = tmp_path / "test-node.json"
    ram.write_text(json.dumps({"schema": "vlsr.sram.openram/1", "tech": "freepdk45"}))
    monkeypatch.setattr(openram, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="expected an OpenRAM table for 'test-node'"):
        openram.load_table("test-node")
    road = tmp_path / "test-platform_characterization.json"
    road.write_text(json.dumps({"platform": "nangate45"}))
    with pytest.raises(ValueError, match="expected 'test-platform'"):
        openroad._load("test-platform", str(tmp_path))


def test_alternating_nodes_reuses_the_matching_component_record():
    first = process_evidence("freepdk45")
    asap7 = process_evidence("asap7")
    assert first["sram"]["status"] == "characterized bank profile"
    assert asap7["sram"]["status"] == "partial characterization"
    assert process_evidence("freepdk45") == first


def test_roadmap_tight_pitch_wire_is_separate_from_device_scaling():
    point = {"node_nm": 14, "length_mm": 0.010, "lane_gbps": 4}
    short = quick_look(point)
    long = quick_look({**point, "length_mm": 0.100})
    smaller = quick_look({**point, "node_nm": 10})
    assert short["device_anchor"] == smaller["device_anchor"] == "asap7"
    assert short["inverter"]["fanout"] == 4
    assert long["lane"]["lane_rate_gbps"] < short["lane"]["lane_rate_gbps"]
    assert smaller["wire_r_ohm_per_um"] > short["wire_r_ohm_per_um"]
    assert smaller["device_delay_ratio"] < short["device_delay_ratio"]
    assert long["device_delay_ratio"] == short["device_delay_ratio"]
    low, high = short["sensitivity"]["wire_capacitance"]
    assert low["lane_rate_gbps"] > short["lane"]["lane_rate_gbps"] > high["lane_rate_gbps"]
    assert low["wire_energy_pj_per_bit"] < high["wire_energy_pj_per_bit"]


def test_quick_look_console_and_json_agree_when_rate_exceeds_budget(tmp_path, capsys):
    config = tmp_path / "process.yaml"
    config.write_text("process_quick_look: {node_nm: 14, length_mm: 0.010, lane_gbps: 1000}\n")
    output = tmp_path / "rates.json"
    assert main(["design", str(config), "--quick-look", "--json-out", str(output)]) == 2
    row = json.loads(output.read_text())
    console = capsys.readouterr().out
    assert "scaled, not characterized" in console
    assert "exceeds budget" in console
    assert f"{row['lane']['lane_rate_gbps']:.4g} Gb/s" in console
    assert row["lane"]["within_lane_budget"] is False


@pytest.mark.parametrize("option", ["--write-floorplan", "--floorplan-svg"])
def test_quick_look_rejects_floorplan_outputs(tmp_path, capsys, option):
    config = tmp_path / "process.yaml"
    config.write_text("process_quick_look: {node_nm: 14, length_mm: 0.010, lane_gbps: 4}\n")
    output = tmp_path / "floorplan"
    assert main(["design", str(config), "--quick-look", option, str(output)]) == 2
    assert option in capsys.readouterr().err
    assert not output.exists()


def test_quick_look_rejects_nonphysical_on_die_length():
    with pytest.raises(ValueError, match=r"process_quick_look\.length_mm:.*reticle diagonal"):
        quick_look({"node_nm": 14, "length_mm": 1e100, "lane_gbps": 4})


def test_catalog_keeps_circuit_evidence_distinct_from_an_available_fabric(tmp_path, capsys):
    output = tmp_path / "catalog.json"
    assert main(["design", "--catalog", "--json-out", str(output)]) == 0
    row = json.loads(output.read_text())["process_nodes"]["asap7"]
    assert row["fabric_profile"] == "available without local SRAM"
    assert row["components"]["parallel_lane"]["operating_point"]["clock_ghz"] == 2
    assert row["components"]["sram"]["min_period_ns"] is None
    assert row["components"]["upper_metal_wires"]["loaded_line_check"]["points"][0]["passed"]
    assert row["components"]["gemmini_int8_4x4"]["route"]["setup_slack_ns"] > 0
    assert row["components"]["gemmini_bf16_4x4"]["route"]["period_ns"] == 4.5
    console = capsys.readouterr().out
    assert "asap7 (predictive, asap7): fabric available without local SRAM" in console
    assert "Unavailable: bank-level SRAM cycle and power" in console
    assert "hold 0.0496338 ns" in console


def _external_fabric(node):
    fabric = load_yaml(preset_path("fabric_hbm"))
    fabric["dies"][0].update(node=node, controller_length_mm=0.1)
    fabric["tiers"] = [dict(name="dram", technology="ddr5_6400_subchannel", attachment="ddr5_board",
                           host="logic")]
    fabric["system"] = dict(packages=1, chips_per_package=1)
    fabric["logic"]["array_count"] = 2
    return fabric


def test_remote_memory_evaluates_with_owner_compute_wire_and_paid_registers(tmp_path, capsys):
    fabric = _external_fabric("asap7")
    hw = compile_fabric(fabric)
    assert hw.tech == "asap7"
    assert hw.compute[0].shape == (4, 4)
    assert hw.compute[0].freq_ghz == pytest.approx(1 / 4.5)
    deliver = hw.links["logic_controller_to_bank"]
    assert deliver.derived_from["layer"] == "M7"
    assert deliver.fixed_pj_per_bit == 0
    assert hw.meta["controller_clock_power_w"][deliver.name] > 0
    memory = hw.meta["fabric"]["memory"]["dram"]
    window = memory["read_window"]
    assert window["reserved_bytes"] == window["minimum_outstanding_transactions"] * window["transaction_bytes"]
    assert window["installed_bits"] > window["reserved_bytes"] * 8
    assert window["clock_power_w"] > 0 and window["area_mm2"] > 0
    assert memory["bandwidth"]["effective_weight_bytes_per_s"] <= deliver.bandwidth_bytes_per_s

    from vlsr.ir import Access, Op, Tensor, Workload
    from vlsr.run import save_workload

    weights = Tensor("w", "weight", 32, "bf16")
    inputs = Tensor("x", "activation", 8, "bf16")
    output_tensor = Tensor("y", "activation", 8, "bf16")
    operation = Op("projection", "matmul", "decode", 32, "bf16",
                   (Access(inputs, read_bytes=8), Access(weights, read_bytes=32),
                    Access(output_tensor, write_bytes=8)), m=1, n=4, k=4)
    save_workload(Workload("projection", "decode", 1, 1, 1, [operation]), tmp_path / "model.json")
    config = tmp_path / "system.yaml"
    # Replace the DDR5 estimates with a controlled, explicit circuit and attachment idle.
    # Price them with the synthetic fixtures so the component energy ledger can be reconciled.
    from test_dram_energy_paths import _reference_dram_circuit

    def ddr5_rails(node):
        # The fixture is written on HBM rails; DDR5 supplies the array from VDD and the DQ from VDDQ.
        rename = {"VDDC": "VDD", "VDDQL": "VDDQ"}
        if isinstance(node, dict):
            merged = {}
            for key, value in node.items():
                value = ddr5_rails(value)
                key = rename.get(key, key)
                merged[key] = merged.get(key, 0) + value if isinstance(value, (int, float)) and key in merged else value
            return merged
        if isinstance(node, list):
            return [ddr5_rails(item) for item in node]
        return rename.get(node, node) if isinstance(node, str) else node

    fabric["asserted"] = {
        "memory.dram.dram_circuit": {
            "scope": "memory.dram", "value": ddr5_rails(_reference_dram_circuit()), "source": "Synthetic board DRAM circuit fixture.",
        },
        "links.dram_attachment.leakage_w_per_lane": {
            "scope": "links.dram_attachment", "value": 1e-6, "source": "Synthetic attachment standby fixture.",
        },
    }
    design = {"hardware": fabric, "workload": {
        "model": "./model.json", "phase": "decode", "batch": 1, "context": 1}}
    config.write_text(yaml.safe_dump(design))
    output = tmp_path / "result.json"
    args = ["design", str(config), "--json-out", str(output), "--offline", "--detail"]
    assert main(args) == 0, capsys.readouterr().err
    result = json.loads(output.read_text())
    report = result["report"]
    native = result["hardware"]["logic"]["routed_vector_arithmetic"]
    bf16_mul = native["precisions"]["bf16"]["instructions"]["mul"]
    console = capsys.readouterr().out
    assert native["capture"] == "data/process_nodes/asap7.json#components.fpnew_vector_bank"
    assert native["replay_manifest"] == "data/process_nodes/asap7_replay.json"
    assert native["source"] in console
    assert f"Capture record: {native['capture']}." in console
    assert f"Replay manifest: {native['replay_manifest']}." in console
    assert bf16_mul["opcode"] == "bf16_mul"
    assert (f"mul ({bf16_mul['opcode']}) {bf16_mul['incremental_pj_per_op']:.4g} pJ/op at "
            f"{bf16_mul['operations_per_cycle_per_bank']:.4g} op/bank-cycle") in console
    assert report["feasible"] is not False
    assert report["physical_floor"]["limiting_resource"] == "link:logic_controller_to_bank:shared"
    assert report["step_time_s"] >= 48 / deliver.bandwidth_bytes_per_s
    assert report["chip_energy_j"] == pytest.approx(sum(report["energy_by_component"].values()))
    completion = report["memory_completion"]
    assert completion["status"] == "complete" and not completion["missing"]
    assert {"links.dram_attachment.analog_phy_endpoint", "links.dram_attachment.phy_and_protocol_endpoint",
            "memory.dram.controller_physical_implementation"} <= set(completion["estimated"])
    fabric["dies"][0]["controller_length_mm"] = 2
    config.write_text(yaml.safe_dump(design))
    assert main(args) == 0, capsys.readouterr().err
    longer = json.loads(output.read_text())["report"]
    assert longer["step_time_s"] > report["step_time_s"]
    assert longer["ops"][0]["terms_s"]["memory_completion"] > report["ops"][0]["terms_s"]["memory_completion"]
    route = compile_fabric(fabric).links[deliver.name]
    assert route.latency_ns > deliver.latency_ns
    assert route.lane_rate_gbps == deliver.lane_rate_gbps


def test_registered_geometry_can_limit_the_accepted_rate():
    from silicon.links import characterize_link

    short = characterize_link("route", "asap7", "wire_2d", layer="M7", length_mm=0.01, clock_ghz=2)
    long = characterize_link("route", "asap7", "wire_2d", layer="M7", length_mm=0.1, clock_ghz=2)
    wider = characterize_link("route", "asap7", "wire_2d", layer="M8", length_mm=0.1, clock_ghz=2)
    assert long.derived_from["span_budget_ns"] > short.derived_from["span_budget_ns"]
    assert long.lane_rate_gbps < short.lane_rate_gbps
    assert wider.lane_rate_gbps > long.lane_rate_gbps
    assert long.energy_pj_per_bit > short.energy_pj_per_bit
    assert long.latency_ns >= long.derived_from["span_budget_ns"]
    with pytest.raises(ValueError, match=r"clock_ghz: exceeds the routed endpoint"):
        characterize_link("route", "asap7", "wire_2d", layer="M7", length_mm=0.01, clock_ghz=2.1)


def test_asap7_logic_names_its_routed_compute_clock(capsys):
    from vlsr.cli import _print_characterized_compute
    from vlsr.logic import logic_profile
    from vlsr.process_nodes import process_node

    logic = logic_profile("banked_45nm", process=process_node("asap7", "hardware.dies.node"))
    clock = logic["routed_compute_clock"]
    assert clock["binding"] == ["Gemmini BF16", "FPnew vector bank"]
    assert clock["clock_ghz"] == min(clock["ceilings_ghz"].values())
    assert clock["mac_pipeline_stages"] == 0
    _print_characterized_compute({"logic": logic})
    assert "Gemmini BF16 and FPnew vector bank ceiling" in capsys.readouterr().out


def test_asap7_vector_prices_native_precision_from_capture(monkeypatch):
    from vlsr import process_routed_logic
    from vlsr.ir import Op
    from vlsr.mappers.base import vector_cycles, vector_energy_j

    evidence = deepcopy(process_evidence("asap7"))
    capture = evidence["fpnew_vector_bank"]
    windows = capture["activity"]
    fp32_mul = max(window["mul"][1] for window in windows.values())
    bf16_mul = max(window["bf16_mul"][1] for window in windows.values())
    hw = compile_fabric(_external_fabric("asap7"))
    unit = hw.compute[1]
    assert unit.leakage_w == pytest.approx(unit.count * capture["idle_leakage_w"])
    assert capture["provenance"]["replay_manifest"] in unit.source
    assert unit.energy_pj_per_vector_op["flop:fp32"] == pytest.approx(fp32_mul)
    assert unit.energy_pj_per_vector_op["flop:bf16"] == pytest.approx(bf16_mul)
    op = Op("multiply", "vector", "decode", 2, "bf16", vector_ops={"mul": 2})
    assert vector_cycles(op, unit)[0] == 2 * capture["issue_cycles"]["bf16_mul"] / unit.count
    assert vector_energy_j(unit, op.vector_ops, "bf16") == pytest.approx(2 * bf16_mul * 1e-12, abs=0)
    assert vector_energy_j(unit, op.vector_ops, "fp32") == pytest.approx(2 * fp32_mul * 1e-12, abs=0)

    windows["random"]["bf16_mul"][1] *= 2
    monkeypatch.setattr(process_routed_logic, "process_evidence", lambda _: evidence)
    updated = compile_fabric(_external_fabric("asap7")).compute[1]
    assert vector_energy_j(updated, op.vector_ops, "bf16") == pytest.approx(4 * bf16_mul * 1e-12, abs=0)
    assert vector_energy_j(updated, {"flop": 2}, "bf16") == pytest.approx(4 * bf16_mul * 1e-12, abs=0)
    assert updated.energy_pj_per_flop == unit.energy_pj_per_flop


def test_asap7_vector_conversion_uses_directional_capture(monkeypatch):
    from vlsr import process_routed_logic
    from vlsr.evaluate import evaluate
    from vlsr.ir import Access, Op, Tensor, Workload

    evidence = deepcopy(process_evidence("asap7"))
    capture = evidence["fpnew_vector_bank"]
    cases = (("bf16", "fp32", "bf16_to_float"), ("fp32", "bf16", "float_to_bf16"))
    elements = 64

    def measure():
        hw = compile_fabric(_external_fabric("asap7"))
        unit = hw.unit("vpu")
        observed = {}
        for source, result, opcode in cases:
            src = Tensor("source", "activation", elements * (2 if source == "bf16" else 4), source)
            dst = Tensor("result", "activation", elements * (2 if result == "bf16" else 4), result)
            op = Op(opcode, "vector", "decode", 0, "fp32",
                    (Access(src, read_bytes=src.bytes), Access(dst, write_bytes=dst.bytes)),
                    vector_ops={"convert": elements}, vector_conversions=((source, result, elements, False),))
            record = evaluate(hw, Workload(opcode, "decode", 1, 1, 1, [op]), floor_boundary={}).ops[0]
            work = record.physical_floor["resources"]
            row = work[f"compute:vpu:{opcode}"]
            assert row["required_work"] == elements
            assert {key for key in work if key.startswith("compute:vpu:")} == {f"compute:vpu:{opcode}"}
            energy = max(window[opcode][1] for window in capture["activity"].values()) * elements * 1e-12
            seconds = elements * capture["issue_cycles"][opcode] / (unit.count * unit.freq_ghz * 1e9)
            assert record.energy_by_component["compute:vpu"] == pytest.approx(energy, abs=0)
            assert row["seconds"] == pytest.approx(seconds, abs=0)
            observed[opcode] = record.energy_by_component["compute:vpu"], row["seconds"]
        return observed

    original = measure()
    capture["activity"]["random"]["bf16_to_float"][1] *= 2
    capture["issue_cycles"]["bf16_to_float"] *= 2
    monkeypatch.setattr(process_routed_logic, "process_evidence", lambda _: evidence)
    updated = measure()
    assert updated["bf16_to_float"][0] > original["bf16_to_float"][0]
    assert updated["bf16_to_float"][1] == pytest.approx(2 * original["bf16_to_float"][1])
    assert updated["float_to_bf16"] == original["float_to_bf16"]


def test_asap7_scaled_conversion_issues_its_recipe_on_the_directional_bank():
    from dataclasses import replace

    from vlsr.evaluate import evaluate
    from vlsr.ir import Access, Op, Tensor, Workload
    from vlsr.mappers.base import EvaluationError

    capture = process_evidence("asap7")["fpnew_vector_bank"]
    hw = compile_fabric(_external_fabric("asap7"))
    elements = 64
    source = Tensor("source", "activation", 2 * elements, "bf16")
    result = Tensor("result", "activation", 2 * elements, "bf16")
    op = Op("rescale", "vector", "decode", 0, "fp32",
            (Access(source, read_bytes=source.bytes), Access(result, write_bytes=result.bytes)),
            vector_ops={"convert": elements}, vector_conversions=(("bf16", "bf16", elements, True),))
    workload = Workload(op.name, "decode", 1, 1, 1, [op])
    record = evaluate(hw, workload, floor_boundary={}).ops[0]
    recipe = {"bf16_to_float": "bf16_to_float", "fp32_mul": "mul", "float_to_bf16": "float_to_bf16"}
    work = {key: row["required_work"] for key, row in record.physical_floor["resources"].items()
            if key.startswith("compute:")}
    assert work == {f"compute:vpu:{issued}": elements for issued in recipe}
    energy = sum(max(window[opcode][1] for window in capture["activity"].values()) for opcode in recipe.values())
    assert record.energy_by_component["compute:vpu"] == pytest.approx(elements * energy * 1e-12)

    dependent = replace(op, vector_dependency=("convert",))
    with pytest.raises(EvaluationError, match="dependent conversion requires characterized result latency"):
        evaluate(hw, replace(workload, ops=[dependent]))


@pytest.mark.parametrize("opcode", ["bf16_to_float", "float_to_bf16"])
def test_asap7_vector_conversion_needs_result_latency_for_dependency(opcode):
    from dataclasses import replace

    from vlsr.evaluate import evaluate
    from vlsr.ir import Op, Workload
    from vlsr.mappers.base import EvaluationError

    hw = compile_fabric(_external_fabric("asap7"))
    op = Op(opcode, "vector", "decode", 0, "fp32", vector_ops={opcode: 64})
    workload = Workload(opcode, "decode", 1, 1, 1, [op])
    record = evaluate(hw, workload, floor_boundary={}).ops[0]
    assert record.physical_floor["resources"][f"compute:vpu:{opcode}"]["required_work"] == 64

    dependent = replace(op, vector_dependency=(opcode,))
    with pytest.raises(EvaluationError, match="dependent conversion requires characterized result latency"):
        evaluate(hw, replace(workload, ops=[dependent]))


def test_hbm_path_requires_an_endpoint_model_for_the_declared_process():
    fabric = load_yaml(preset_path("fabric_hbm"))
    fabric["dies"][0]["node"] = "asap7"
    fabric["tiers"] = fabric["tiers"][-1:]
    with pytest.raises(
        ValueError,
        match=r"^links\.fabric_lane\.derive\.kind: asap7 covers registered on-die wires; "
              r"this attachment needs its own endpoint characterization$",
    ):
        compile_fabric(fabric)


def test_placed_ddr5_delivery_reports_owner_metal():
    from vlsr.floorplan_export import generate_floorplan

    root = Path(__file__).resolve().parents[1]
    fabric = load_yaml(root / "examples" / "process" / "registered_ddr5.yaml")["hardware"]
    del fabric["dies"][0]["controller_length_mm"]
    depths = {"logic": {"phy/dram/0": {"depth_mm": 0.12, "source": "Design: exploratory board PHY strip."}}}
    plan, _, _ = generate_floorplan(fabric, depths)
    hw = compile_fabric({**fabric, "floorplan": plan})
    floorplan = hw.meta["fabric"]["floorplan"]
    scope = floorplan["default_assumptions"]["bus.layers"]
    assert scope["value"] == ["M7"]
    assert scope["basis"] == "One characterized ASAP7 upper-metal plane, M7."
    assert hw.links["logic_controller_to_bank"].derived_from["tech"] == "asap7"


def test_registered_window_nominal_repricing_replaces_the_installed_circuit():
    from vlsr.design import evaluate_config, inspect_config
    from vlsr.mappers.base import link_path
    from vlsr.range_defaults import nominal_hardware

    sample = Path(__file__).resolve().parents[1] / "examples/process/registered_ddr5.yaml"
    raw = compile_fabric(load_yaml(sample)["hardware"])
    link = raw.links["dram_attachment"]
    assert link.leakage_w_per_lane == pytest.approx(0.5e-12 * 1.1**2 * 3.2e9)
    assert "Engineering estimate" in link.assumptions["leakage_w_per_lane"]
    assert link.energy_pj_per_bit == 5
    selected = nominal_hardware(raw)
    window = raw.meta["fabric"]["memory"]["dram"]["read_window"]
    installed = selected.meta["fabric"]["memory"]["dram"]["read_window"]
    old_die = raw.meta["fabric"]["dies"][0]["placement_budget"]
    die = selected.meta["fabric"]["dies"][0]["placement_budget"]
    for key in ("controller_route_mm2", "die_used_mm2"):
        assert die[key] == pytest.approx(old_die[key] - window["area_mm2"] + installed["area_mm2"])
    path = link_path(next(tier for tier in selected.memory if tier.name == "dram"))
    assert path == tuple(dict.fromkeys(path)) and path.count(installed["buffer_link"]) == 1
    twice = nominal_hardware(selected)
    assert twice.meta["fabric"]["memory"]["dram"]["read_window"] == installed
    assert twice.links == selected.links
    assert twice.meta["controller_clock_power_w"] == selected.meta["controller_clock_power_w"]
    inspected = inspect_config(sample)
    result = evaluate_config(sample, detail=True)
    assert inspected["fabric"]["memory"]["dram"]["read_window"] == installed
    assert result["hardware"]["memory"]["dram"]["read_window"] == installed
    assert result["hardware"]["dies"][0]["placement_budget"] == die
    assert result["results"]["feasible"]


def test_inferred_carrier_preserves_the_reference_area_arithmetic():
    from vlsr.fabric_routes import _characterize, _controller_policy
    from silicon.links import area_from_width, inverter_width_um
    from silicon.tech import load_tech

    hardware = compile_fabric(load_yaml(preset_path("fabric_hbm_hybrid_cache")))
    route = hardware.meta["fabric"]["controller_routes"]["carrier"]
    policy = _controller_policy()
    tech = load_tech(policy["technology"])
    _, circuit = _characterize(policy["technology"], route["route_length_mm"], route["clock_ghz"], policy["layer"])
    receiver_width = inverter_width_um(tech, tech.circuit("full_swing")["rx_mult"])
    placed_cells = circuit.cell_area_um2 + area_from_width(tech, receiver_width)
    placed_cells += 2 * tech.circuit("boundary_ff")["area_um2"]
    assert route["area_mm2"] == route["lane_count"] * placed_cells / 1e6


@pytest.mark.parametrize("tech", ["45nm", "./technology.yaml", "asap7"])
def test_public_derived_link_cannot_set_another_technology(tmp_path, capsys, tech):
    config = tmp_path / "timing.yaml"
    config.write_text(yaml.safe_dump({"hardware": {
        "name": "route", "tech": "asap7",
        "compute": [{"name": "core", "kind": "vector", "freq_ghz": 1, "flops_per_cycle": 2}],
        "memory": [{"name": "mem", "capacity_bytes": 1048576, "bandwidth_bytes_per_s": 1000000000,
                    "energy_pj_per_bit": 0, "technology": "sram", "stream_efficiency": 1,
                    "io_included": False, "link": "route"}],
        "links": {"route": {"derive": {"kind": "wire_2d", "layer": "M6", "length_mm": 0.01, "tech": tech}}},
        "package": {}, "system": {},
    }}))
    assert main(["design", str(config), "--inspect"]) == 2
    assert "links.route.derive.tech: comes from the owning hardware" in capsys.readouterr().err


def test_inherited_technology_file_resolves_at_its_declaration(tmp_path):
    from vlsr.design import _hardware

    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "base.yaml").write_text("format: vlsr.rates/1\ntech: ./technology.yaml\n")
    loaded = _hardware({"format": "vlsr.rates/1", "extends": "parent/base.yaml"}, tmp_path)
    assert Path(loaded["tech"]) == parent / "technology.yaml"


def test_malformed_derive_pairs_are_refused():
    from vlsr.spec import hardware_from_dict

    with pytest.raises(ValueError, match=r"links\.route\.derive: expected a mapping"):
        hardware_from_dict({"name": "root", "tech": "asap7", "compute": [],
                            "links": {"route": {"derive": [["kind", "wire_2d"]]}}})


@pytest.mark.parametrize(("component", "bad_key"), [
    ("gemmini_int8_4x4", "hold_slack_ns"), ("gemmini_bf16_4x4", "hold_slack_ns"),
    ("fpnew_vector_bank", "detailed_route_violations"), ("parallel_lane", "activity"),
    ("upper_metal_wires", "bound_ps"),
])
def test_characterization_refuses_physical_contradictions(component, bad_key):
    evidence = deepcopy(process_evidence("asap7"))
    row = evidence[component]
    if bad_key == "activity":
        row[bad_key] = []
    elif bad_key == "bound_ps":
        row["loaded_line_check"]["points"][0][bad_key] = 0
    else:
        row["route"][bad_key] = -1
    with pytest.raises(ValueError, match=component):
        validate_process_evidence(evidence)


def test_registered_lane_reconciles_seeded_transitions_and_useful_bit_energy():
    parallel = process_evidence("asap7")["parallel_lane"]
    idle, alternating, prbs = parallel["activity"]
    state, previous, transitions = 0x95FA30B2, 0, 0
    for _ in range(128):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        value = state & 0xFFFF
        transitions += (value ^ previous).bit_count()
        previous = value
    assert transitions == prbs["transitions"] == prbs["capture_transitions"] == 1019
    assert alternating["transitions"] == alternating["capture_transitions"] == 2032
    assert idle["transitions"] == idle["capture_transitions"] == 0
    idle_dynamic_w = idle["internal_w"] + idle["wire_switching_w"]
    for row in parallel["activity"]:
        assert row["window_ps"] == [1500, 66000]
        assert row["bits_checked"] == 16 * 128
        assert (row["vcd_annotated_pins"], row["unannotated_pins"]) == (267, 2)
        assert row["leakage_w"] > 0
        dynamic_w = row["internal_w"] + row["wire_switching_w"]
        assert row["dynamic_pj_per_useful_bit"] == pytest.approx(dynamic_w * 64500 / (16 * 128))
        if row["transitions"]:
            assert row["incremental_pj_per_transition"] == pytest.approx(
                (dynamic_w - idle_dynamic_w) * 64500 / row["transitions"])


def test_openrcx_environment_residual_and_excluded_m8_point():
    from silicon.links import characterize_link

    metal = process_evidence("asap7")["upper_metal_wires"]
    m7 = metal["loaded_line_check"]
    assert m7["pitch_um"] == 0.064
    assert len(m7["adjacent_via_ohm"]) == 2
    assert [row["length_um"] for row in m7["environment_comparison"]["points"]] == [10, 100]
    for point in m7["environment_comparison"]["points"]:
        bound = next(row["bound_ps"] for row in m7["points"] if row["length_um"] == point["length_um"])
        assert point["environment_residual_ps"] == pytest.approx(
            point["stripline_median_ps"] - point["bare_median_ps"])
        assert 0 < point["bare_median_ps"] < point["stripline_median_ps"] <= bound
    rejected, = metal["rejected_points"]
    assert rejected["geometry"]["layer"] == "M8"
    assert max(rejected["relative_changes"].values()) > rejected["tolerance"] == 0.05
    route = characterize_link("route", "asap7", "wire_2d", layer="M8", length_mm=0.1, clock_ghz=2)
    assert route.lane_pitch_um > rejected["geometry"]["width_um"] + rejected["geometry"]["spacing_um"]


def test_replay_ties_qualified_components_to_fixed_inputs_and_controls():
    root = Path(__file__).resolve().parents[1]
    evidence = process_evidence("asap7")
    manifest_file = evidence["gemmini_bf16_4x4"]["provenance"]["replay_manifest"]
    manifest = json.loads((root / "data" / "process_nodes" / manifest_file).read_text())
    assert manifest["schema"] == "vlsr.process-replay/1"
    revisions = manifest["local_file_revisions"]
    assert revisions.keys() <= manifest["local_file_sha256"].keys()
    for path, digest in manifest["local_file_sha256"].items():
        shipped_path = root / "physical" / "asap7_replay" / path
        if path in revisions and shipped_path.is_file():
            content = shipped_path.read_bytes()
        elif path in revisions:
            # The replay's file revision must be in this checkout's history (git cat-file -e); release and squashed
            # checkouts do not carry 9c2827a's tree, where the release test run deselects this case.
            ref = f"{revisions[path]}:{path}"
            if subprocess.run(["git", "cat-file", "-e", ref], cwd=root, capture_output=True).returncode:
                pytest.skip(f"{ref} is not in this checkout's git history (shallow or squashed history)")
            content = check_output(["git", "show", ref], cwd=root)
        else:
            content = (root / path).read_bytes()
        assert sha256(content).hexdigest() == digest, path
    for case in ("gemmini_int8_4x4", "gemmini_bf16_4x4", "fpnew_vector_bank"):
        assert evidence[case]["provenance"]["replay_manifest"] == manifest_file
        work = manifest["useful_work_and_boundaries"][case]
        assert work["asap7_period_ps"] == evidence[case]["route"]["period_ns"] * 1000
        control = manifest["freepdk45_control"][case]
        assert work["control_period_ps"] == 1000 * control["clock_shifted_activity_period_ns"]
        assert control["certified_setup_slack_ns"] >= 0 and control["certified_hold_slack_ns"] >= 0
        paired = control["paired_activity"]
        if case.startswith("gemmini"):
            assert [sample["stimulus_sha256"] for sample in paired] == [
                sample["stimulus_sha256"] for sample in evidence[case]["activity"]]
            assert all(row["asap7_phase_windows_cycles"] == row["freepdk45_phase_windows_cycles"] for row in paired)
        else:
            assert len(paired) == 2 * len(evidence[case]["activity"]["real"])
            assert all(sample["window_cycles"] == 256 and sample["retired_operations"] > 0 for sample in paired)
    assert manifest["sram_read_column"]["xyce_model_level"] == 107
    assert set(manifest["archive_file_sha256"]["macro_read"]) >= {
        "power/power_read.sp", "power/power_leak.sp", "power/power.json"}
    assert evidence["sram_write_column"]["parasitics_sha256"] == manifest["archive_file_sha256"]["macro_read"][
        "parasitics.json"]
