"""Named attachments and the leakage fixed point for characterized components."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from vlsr import thermal_characterization
from vlsr.backends import hotspot, openroad
from vlsr._resources import resource_path
from vlsr.ir import Workload
from vlsr.run import load_hw
from vlsr.thermal import PackageThermal, select_operating_point
from vlsr.thermal_characterization import (LOGIC_ENERGY_STATUS, MIXED_ENERGY_BASIS, NOMINAL_ENERGY_BASIS,
                                                 SPLIT_ENERGY_BASIS,
                                                 clock_checks, internal_energy_law, internal_energy_sweep,
                                                 logic_at_temperature, logic_energy_basis, logic_energy_status,
                                                 nominal_energy_qualification, point_at, sram_organization,
                                                 trusted_routed_logic_digests)

pytestmark = pytest.mark.usefixtures("hotspot_default")


SRAM = {
    "source": "Test fixture for OpenRAM macro measurements",
    "tech": "freepdk45", "process": "TT", "vdd": 1, "banks": 1, "ports": "1rw", "words": 512, "word_bits": 64,
    "points": [
        {"temperature_c": 25, "leakage_w": 1, "min_period_ns": 2, "read_delay_ns": 1, "read_pj": 2, "write_pj": 4},
        {"temperature_c": 50, "leakage_w": 2, "min_period_ns": 3, "read_delay_ns": 2, "read_pj": 4, "write_pj": 6},
        {"temperature_c": 75, "leakage_w": 4, "min_period_ns": 4, "read_delay_ns": 3, "read_pj": 6, "write_pj": 8},
    ],
}
REFERENCE_HASH = json.loads(resource_path("data", "openroad", "nangate45_inverter_nominal.json").read_text())[
    "reference_sha256"]
LOGIC = {
    "source": "Test fixture for routed block measurements",
    "top": "test_array", "inputs_sha256": {"netlist": "a" * 64, "vcd": "b" * 64},
    "qualification": {
        "passed": False, "temperature_c": 25, "voltage": 1.1, "cells": ["INV_X1"],
        "reference_sha256": REFERENCE_HASH, "characterized_sha256": "c" * 64,
        "missing_characterization": [], "unmatched_points": [],
        "metrics": {
            "delay": {"samples": 2, "by_arc": [
                {"cell": "INV_X1", "kind": kind, "reference_si": 10e-12, "characterized_si": measured,
                 "within_bound": True}
                for kind, measured in (("cell_rise", 10.5e-12), ("cell_fall", 10e-12))
            ]},
            "transition": {"samples": 1, "by_arc": [
                {"cell": "INV_X1", "reference_si": 10e-12, "characterized_si": 10e-12, "within_bound": True},
            ]},
            "leakage": {"samples": 1, "by_arc": [
                {"cell": "INV_X1", "reference_si": 5e-9, "characterized_si": 5e-9, "within_bound": True},
            ]},
        },
    },
    "points": [
        {"temperature_c": 25, "leakage_w": 1, "clock_min_period_s": {"clk": 1e-9}, "internal_w": 1, "switching_w": 2,
         "linked_cells": ["INV_X1"], "liberty_sha256": "c" * 64},
        {"temperature_c": 75, "leakage_w": 4, "clock_min_period_s": {"clk": 3e-9}, "internal_w": 3, "switching_w": 4,
         "linked_cells": ["INV_X1"], "liberty_sha256": "d" * 64},
    ],
}


@pytest.fixture
def characterized_package(tmp_path):
    memory = tmp_path / "macro.json"
    logic = tmp_path / "block.json"
    memory.write_text(json.dumps(SRAM))
    logic.write_text(json.dumps(LOGIC))
    hardware = tmp_path / "package.yaml"
    hardware.write_text(f"""extends: fabric_hbm
thermal:
  characterization:
    memory:sram: {{file: macro.json}}
    compute:mxu:
      file: block.json
      clock: clk
      block: test_array
      netlist_sha256: "{'a' * 64}"
      activity_sha256: "{'b' * 64}"
      energy_field: energy_pj_per_mac
      energy_keys: [bf16]
""")
    return hardware


@pytest.fixture
def trusted_characterized_package(characterized_package, monkeypatch):
    digest = sha256(characterized_package.with_name("block.json").read_bytes()).hexdigest()
    monkeypatch.setattr(thermal_characterization, "TRUSTED_ROUTED_LOGIC_TABLE_DIGESTS", frozenset({digest}))
    return characterized_package


def test_ordered_fabric_overrides_preserve_compile_context(tmp_path, monkeypatch):
    from vlsr.design import _load_design_hardware
    from vlsr.evaluate import apply_overrides
    from vlsr.spec import load_yaml
    from test_floorplan_regressions import hardware_blocks, local_hardware, port

    examples = Path(__file__).resolve().parents[1] / "examples"
    plan = load_yaml(examples / "floorplans/hbm.yaml")
    chips = plan["package"]["chips"]
    placed_hbm = load_hw({"extends": "fabric_hbm", "floorplan": plan},
                         overrides={"floorplan.package.ranks": chips}, retain_declaration=True)
    assert placed_hbm.meta["fabric_declaration"]["floorplan"]["package"]["chips"] == chips
    with pytest.raises(ValueError, match="floorplan.package.chips: specify only one override"):
        apply_overrides(placed_hbm, {"floorplan.package.ranks": chips, "floorplan.package.chips": chips})

    delivery = load_yaml(examples / "design/power_delivery.yaml")
    asserted_raw = {**delivery["hardware"], "asserted": delivery["asserted"]}
    rated_raw = local_hardware()
    rated_raw["system"] = {"packages": 1, "chips_per_package": 1}
    rated_raw["logic"] = {"compute": [{
        "name": "matrix", "kind": "systolic", "count": 1, "shape": [4, 4], "freq_ghz": 0.5,
        "macs_per_pe_per_cycle": {"bf16": 1}, "operand_ingress_bytes_per_s": "4GB/s", "area_mm2": 20,
        "assertion": "One 4 by 4 matrix array with a local operand port.",
    }]}
    hardware_blocks(rated_raw)["serving/handoff"] = port("east", attach_to="array/0")
    macro = tmp_path / "macro.json"
    macro.write_text(json.dumps(SRAM))
    for raw, tier in ((asserted_raw, "sram"), (rated_raw, "local")):
        raw["thermal"] = {"model": "hotspot", "ambient_c": 40,
                          "characterization": {f"memory:{tier}": {"file": macro.name}}}

    monkeypatch.chdir(tmp_path)
    asserted = load_hw(asserted_raw, retain_declaration=True)
    rated = _load_design_hardware(rated_raw, serving=True, pool="producer")
    direct = load_hw(asserted_raw, overrides={"system.source": "Declared scenario",
                                             "thermal.ambient_c": 45, "package.inductance_ph": "0.2 nH"})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    compiled = {"system.source": "Declared scenario"}
    warmer = {"thermal.ambient_c": 45}
    inductance = "package.inductance_ph"
    receipt_field = asserted.meta["asserted_inputs"][inductance]["field"]
    patched = apply_overrides(apply_overrides(asserted, compiled), {receipt_field: "0.2 nH"})
    patched = apply_overrides(patched, warmer)
    batched = apply_overrides(asserted, {**compiled, **warmer, receipt_field: "0.2 nH"})
    for mixed in (direct, batched):
        assert mixed.system.source == patched.system.source
        assert mixed.thermal == patched.thermal
        assert mixed.meta["asserted_inputs"] == patched.meta["asserted_inputs"]
    placed = apply_overrides(apply_overrides(rated, compiled), warmer)
    placed = apply_overrides(placed, {"thermal.ambient_c": 50})
    for original, edited, ambient in ((asserted, patched, 45), (rated, placed, 50)):
        assert edited.meta["thermal_component_characterization"] == original.meta["thermal_component_characterization"]
        assert edited.system.source == compiled["system.source"]
        assert edited.thermal.ambient_c == ambient
        assert original.thermal.ambient_c == 40
    assert asserted.meta["asserted_inputs"][inductance]["value"] == 100
    assert patched.meta["asserted_inputs"][inductance]["value"] == 200
    assert patched.meta["fabric"]["power_delivery"]["first_droop"]["inductance_ph"] == 200
    assert "serving/handoff" in placed.meta["fabric"]["floorplan"]["dies"]["logic"]["blocks"]
    assert "asserted_inputs" not in placed.meta


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_characterized_components_heat_at_the_solved_junction(trusted_characterized_package, monkeypatch):
    hw = load_hw(trusted_characterized_package)
    thermal = PackageThermal(hw, active_ranks=1)

    def solve(power, **_):
        # The two components share a lumped 2 K/W thermal resistance to 40 C.
        tj = 40 + 2 * sum(power.values())
        return {"power_on_stack_w": power, "block_temperature_c": dict.fromkeys(power, tj),
                "margin_c": 85 - tj, "tj_c": {}, "grid": [1, 1]}

    monkeypatch.setattr(thermal, "solve", solve)
    result = thermal.assess({"compute:mxu": 1.0, "static:compute:mxu": 1.0, "static:memory:sram": 2.0})
    assert result["margin_c"] > 0
    assert result["status"] == "unqualified SRAM temperature"
    assert result["operating_point_qualification"] == "unqualified"
    failure, = result["sram_temperature_failures"]
    assert failure["component"] == "memory:sram"
    assert failure["temperature_range_c"][0] == pytest.approx(50, abs=0.02)
    assert failure["temperature_range_c"][1] > failure["qualified_range_c"][1]
    assert result["leakage_feedback"]["status"] == "converged"
    assert result["leakage_w_per_rank"] == pytest.approx({"static:compute:mxu": 2, "static:memory:sram": 2}, rel=2e-4)
    assert result["power_map_power_w_per_package"] == pytest.approx(5, rel=2e-4)
    sampled = result["component_characterization"]
    assert sampled["compute:mxu"]["temperature_c"] == pytest.approx(50, abs=0.02)
    assert sampled["compute:mxu"]["clock_period_s"] == pytest.approx(2e-9, rel=1e-4, abs=0)
    assert sampled["memory:sram"]["status"] == "outside characterization"
    assert {"min_period_ns", "read_delay_ns", "read_pj", "write_pj"}.isdisjoint(sampled["memory:sram"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_interpolation_is_bounded_and_has_separate_metric_units(trusted_characterized_package):
    hw = load_hw(trusted_characterized_package)
    table = hw.meta["thermal_component_characterization"]["memory:sram"]
    point = point_at(table, 37.5)
    assert point["leakage_w"] == pytest.approx(2 ** 0.5)
    assert point["read_delay_ns"] == 1.5
    assert point["read_pj"] == 3
    assert point["write_pj"] == 5
    assert point_at(table, 25) == SRAM["points"][0]
    with pytest.raises(ValueError, match="outside the characterization range"):
        point_at(table, 75.1)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_declining_leakage_is_rejected_with_its_field(trusted_characterized_package):
    rows = [dict(row) for row in SRAM["points"]]
    rows[1]["leakage_w"] = 0.5
    trusted_characterized_package.with_name("macro.json").write_text(json.dumps({**SRAM, "points": rows}))
    with pytest.raises(ValueError, match=r"hardware\.thermal\.characterization\.memory:sram\.file: leakage must increase"):
        load_hw(trusted_characterized_package)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_routed_table_must_have_a_passing_nominal_comparison(characterized_package):
    characterized_package.with_name("block.json").write_text(json.dumps({**LOGIC, "qualification": {"passed": False}}))
    with pytest.raises(ValueError, match="passing nominal Liberty qualification"):
        load_hw(characterized_package)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize(("change", "diagnostic"), [
    ({"top": "other_array"}, "matching installed routed implementation"),
    ({"inputs_sha256": {"netlist": "a" * 64, "vcd": "c" * 64}}, "activity_sha256"),
    ({"qualification": {**LOGIC["qualification"], "voltage": 0.7}}, "fixed nominal supply"),
])
def test_routed_table_must_match_the_installed_block(characterized_package, change, diagnostic):
    characterized_package.with_name("block.json").write_text(json.dumps({**LOGIC, **change}))
    with pytest.raises(ValueError, match=diagnostic):
        load_hw(characterized_package)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_sram_reprices_accesses_before_committing_the_schedule(trusted_characterized_package, monkeypatch):
    import vlsr.evaluate as evaluator
    from vlsr.backends import hotspot, openram
    from vlsr.cli import _print_thermal_constraints
    from vlsr.design import _constraints
    from vlsr.run import ModelSource
    from vlsr.thermal_wafer import WaferThermal

    from conftest import characterize_for_test
    from vlsr.hardware_coverage import network_standby_gaps

    shipped = load_hw(trusted_characterized_package)
    invocations = []

    def price(hardware, _, **options):
        tier = next(level for level in hardware.memory if level.name == "sram")
        invocations.append((tier, hardware.unit("mxu")))
        return SimpleNamespace(feasible=True, warnings=[], clock_domains={}, terms={}, thermal_detail={
            "component_characterization": {"memory:sram": {"temperature_c": 62.5}, "compute:mxu": {"temperature_c": 62.5}},
        })

    workload = Workload("priced elsewhere", "decode", 1, 1, 1)
    def without_port_idle(hw):
        assert not network_standby_gaps(hw)
        links = dict(hw.links)
        links["fabric_between"] = replace(links["fabric_between"], leakage_w_per_lane=None)
        return replace(hw, links=links)

    # Withhold the port idle input explicitly to exercise the unqualified service path.
    incomplete = without_port_idle(shipped)
    assert network_standby_gaps(incomplete) == {"links.fabric_between.leakage_w_per_lane"}
    with monkeypatch.context() as patch:
        patch.setattr(evaluator, "_evaluate", price)
        unresolved = evaluator.evaluate(incomplete, workload)
    assert unresolved.thermal_detail["component_service_feedback"]["status"] != "converged"
    assert unresolved.feasible is None and unresolved.thermal_checked is False
    assert unresolved.terms["thermal"] is False
    assert unresolved.thermal_detail["status"] == "unqualified component service"

    hw = characterize_for_test(shipped, timing=False)
    assert not network_standby_gaps(hw)
    baseline = next(level for level in hw.memory if level.name == "sram")
    macro = openram.macro(**sram_organization())
    invocations.clear()
    with monkeypatch.context() as patch:
        patch.setattr(evaluator, "_evaluate", price)
        result = evaluator.evaluate(hw, workload)
    assert result.thermal_detail["component_service_feedback"]["status"] == "converged"
    assert result.thermal_detail["component_service_feedback"]["used_temperature_c"] == {
        "memory:sram": 62.5,
    }
    assert len(invocations) == 3
    hot, logic = invocations[-1]
    assert hot.latency_ns == pytest.approx(baseline.latency_ns - macro["clk_to_dout_ns"] + 2.5)
    assert hot.energy_pj_per_bit == pytest.approx(baseline.energy_pj_per_bit - macro["read_pj_per_bit"] + 5 / 64)
    assert hot.write_energy_pj_per_bit == pytest.approx(
        baseline.write_energy_pj_per_bit - macro["write_pj_per_bit"] + 7 / 64)
    assert hot.bandwidth_bytes_per_s == baseline.bandwidth_bytes_per_s
    assert logic is hw.unit("mxu")

    thermal = PackageThermal(hw, active_ranks=1)

    def solve(power, **_):
        return {"power_on_stack_w": power, "block_temperature_c": dict.fromkeys(power, 50),
                "margin_c": 35, "tj_c": {}, "grid": [1, 1]}

    monkeypatch.setattr(thermal, "solve", solve)
    detail = thermal.assess({"compute:mxu": 1, "static:compute:mxu": 1, "static:memory:sram": 2})
    assert detail["leakage_feedback"]["status"] == "converged"
    assert json.loads(json.dumps(detail))["logic_energy_status"] == LOGIC_ENERGY_STATUS
    assert json.loads(json.dumps(detail))["logic_energy_basis"] == {"compute:mxu": NOMINAL_ENERGY_BASIS}
    point = detail["component_characterization"]["compute:mxu"]
    assert "internal_w" not in point and "switching_w" not in point
    assert point["nominal_timing"]["errors"]["delay"]["max_absolute_error_s"] == pytest.approx(0.5e-12)
    assert clock_checks({"compute:mxu": point}, {"compute:mxu": 0.6})["compute:mxu"]["exceeded"]
    detail.update(limiting="logic", ambient_c=40, operating_clock_factor=1, default_assumptions={})
    console = StringIO()
    _print_thermal_constraints({"thermal": detail}, file=console)
    assert LOGIC_ENERGY_STATUS in console.getvalue()
    assert "delay 0.5 ps (2 points)" in console.getvalue()
    assert "Energy basis   nominal: no internal/load split (compute:mxu)" in console.getvalue()

    table = trusted_characterized_package.with_name("block.json")
    for changes in ("linked cell", "timing arc", "measured delay"):
        unqualified = deepcopy(LOGIC)
        receipt = unqualified["qualification"]
        if changes == "linked cell":
            for row in unqualified["points"]:
                row["linked_cells"].append("DFF_X1")
        elif changes == "timing arc":
            receipt["missing_characterization"] = [["INV_X1", "ZN", "A", "cell_fall", ""]]
        else:
            receipt["metrics"]["delay"]["by_arc"][0]["characterized_si"] = 20e-12
        table.write_text(json.dumps(unqualified))
        with pytest.raises(ValueError, match="passing nominal Liberty qualification"):
            load_hw(trusted_characterized_package)

    omitted = deepcopy(LOGIC)
    delay = omitted["qualification"]["metrics"]["delay"]
    delay["by_arc"].pop()
    delay["samples"] = len(delay["by_arc"])
    table.write_text(json.dumps(omitted))
    with pytest.raises(ValueError, match=r"compute:mxu\.file: installed routed logic requires a trusted table"):
        load_hw(trusted_characterized_package)
    table.write_text(json.dumps(LOGIC))
    with monkeypatch.context() as patch:
        patch.setattr(thermal_characterization, "TRUSTED_ROUTED_LOGIC_TABLE_DIGESTS", frozenset())
        with pytest.raises(ValueError, match="complete nominal Liberty arc and point coverage"):
            load_hw(trusted_characterized_package)

    shipped_wafer = load_hw("fabric_wafer_sram")
    wafer = characterize_for_test(shipped_wafer, timing=False)
    thermal = WaferThermal(wafer, active_ranks=1, link_die_fraction=1.0)
    unit = next(iter(wafer.meta["compute_powered_idle_w"]))
    power = {f"static:clock:{unit}": 1.0, f"static:clock_tree:compute:{unit}": 2.0}
    reticles, remote = thermal.place(power)
    assert remote == {}
    assert len(reticles) == len(thermal.stitch["reticles"])
    for terms in reticles.values():
        assert terms == pytest.approx({term: watts / len(reticles) for term, watts in power.items()})
    with pytest.raises(hotspot.StackError, match=r"thermal\.power\.static:clock:unknown: no wafer heat owner"):
        thermal.place({"static:clock:unknown": 1.0})

    source = Path(__file__).resolve().parents[1] / "examples/design/causal_attention.json"
    workload = ModelSource(str(source)).workload(None)
    # Wafer assessment uses the reduced model after the backend availability check.
    monkeypatch.setattr(hotspot, "available", lambda: True)
    incomplete_wafer = without_port_idle(shipped_wafer)
    gaps = network_standby_gaps(incomplete_wafer)
    assert gaps
    unchecked = json.loads(json.dumps(_constraints(evaluator.evaluate(incomplete_wafer, workload, mapper="analytic"))))
    assert unchecked["thermal"]["status"] == "unchecked"
    assert all(path in unchecked["thermal"]["reason"] for path in gaps)
    for exclusions in ((), ("thermal",)):
        report = evaluator.evaluate(wafer, workload, mapper="analytic", exclude_terms=exclusions)
        constraints = _constraints(report)
        detail = json.loads(json.dumps(constraints))["thermal"]
        if exclusions:
            assert detail["status"] == "counterfactual: thermal excluded"
        else:
            assert "reticle_temperature_upper_c" in detail
        status = logic_energy_status(wafer)
        assert status.startswith("not evaluated: the thermal result gives no block temperature for ")
        assert detail["logic_energy_status"] == status
        assert status in evaluator.format_report(report)
        console = StringIO()
        _print_thermal_constraints(constraints, file=console)
        assert status in console.getvalue()
        if not exclusions:
            basis = detail["logic_energy_basis"]
            # The wafer model places no block temperatures, so every dynamic component keeps its nominal energy.
            assert basis and set(basis.values()) == {NOMINAL_ENERGY_BASIS}
            assert not any(name.startswith("static:") for name in basis)
            line = f"{NOMINAL_ENERGY_BASIS} ({', '.join(basis)})"
            assert f"energy basis   {line}" in evaluator.format_report(report)
            assert f"Energy basis   {line}" in console.getvalue()


def test_measured_period_limits_the_selected_clock():
    def assess(_, factor):
        rows = clock_checks({"memory:sram": {"period_bound_s": 3e-9}}, {"memory:sram": 0.5 * factor})
        exceeded = rows["memory:sram"]["exceeded"]
        return {"status": "characterized clock limit" if exceeded else "within modeled junction limit",
                "board_limit_exceeded": False}

    factor, span, found = select_operating_point(lambda f: 1 / f, assess, 1, floor=None, policy="throttle")
    allowed = 1 / 3 / 0.5                                       # a 3 ns period on a 0.5 GHz clock
    assert allowed - 1 / 128 <= factor <= allowed and span == 1 / factor
    assert found["status"] == "within modeled junction limit"


def test_logic_energy_status_states_the_committed_nominal_qualification():
    record = json.loads(resource_path("data", "openroad", "nangate45_inverter_nominal.json").read_text())
    energy = record["nominal_qualification"]["metrics"]["internal_energy"]
    assert record["nominal_qualification"]["passed"] is True and energy["violations"] == 0
    assert f"{energy['samples']} of {energy['samples']} points within tolerance, 90% output-swing window" \
        in LOGIC_ENERGY_STATUS
    assert LOGIC_ENERGY_STATUS.startswith("not evaluated: ") and "outside tolerance" not in LOGIC_ENERGY_STATUS
    failing = json.loads(json.dumps(record))
    failing["nominal_qualification"]["passed"] = False
    failing["nominal_qualification"]["metrics"]["internal_energy"]["violations"] = 32
    assert "32 of 98 points outside tolerance" in nominal_energy_qualification(failing)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_only_unchanged_reviewed_routed_tables_are_trusted(characterized_package):
    table = characterized_package.with_name("block.json")
    digest = sha256(table.read_bytes()).hexdigest()
    manifest = table.with_name("trusted.json")
    manifest.write_text(json.dumps({"tables": [{"file": table.name, "sha256": digest}]}))
    assert trusted_routed_logic_digests(manifest) == {digest}
    table.write_text(json.dumps({**LOGIC, "source": "Test fixture with one changed field"}))
    assert trusted_routed_logic_digests(manifest) == frozenset()
    assert thermal_characterization.TRUSTED_ROUTED_LOGIC_TABLE_DIGESTS == trusted_routed_logic_digests()
    with pytest.raises(ValueError, match="requires a trusted table"):
        load_hw(characterized_package)


def test_units_without_a_split_keep_their_nominal_energy():
    power = {"compute:mxu": 1.0, "memory:sram": 2.0, "fifo:noc": 0.5, "clock_tree:compute:mxu": 0.3,
             "d2d:link": 0.2, "static:compute:mxu": 1.0}
    basis = logic_energy_basis(power)
    assert basis == dict.fromkeys(sorted(set(power) - {"static:compute:mxu"}), NOMINAL_ENERGY_BASIS)
    assert logic_energy_basis(power, split={"compute:mxu"})["compute:mxu"] != NOMINAL_ENERGY_BASIS



def test_internal_energy_sweep_scales_only_the_internal_part():
    sweep, curve = internal_energy_sweep()
    assert dict(curve)[sweep["reference_c"]] == 1.0
    assert [t for t, _ in curve] == [0, 25, 50, 75, 100, 125]
    assert all(later < earlier for (_, earlier), (_, later) in zip(curve, curve[1:]))
    assert curve == internal_energy_law()[0] and "flip-flops" in sweep["assumption"]

    hw = load_hw("fabric_hbm")
    mxu, vpu = hw.unit("mxu"), hw.unit("vpu")
    fraction = mxu.internal_energy_fraction["energy_pj_per_mac:int8"]
    # The mesh is assembled from the routed INT8 block; the wires joining blocks add only load switching.
    block, = (b for b in openroad.block_library()["blocks"] if b["format"] == "int8")
    assert fraction == pytest.approx(block["measured"]["real"]["internal_pj_per_mac"] / mxu.energy_pj_per_mac["int8"])
    assert 0.45 < fraction < 0.55
    assert 0.3 < vpu.internal_energy_fraction["energy_pj_per_flop"] < 0.5
    assert 0.7 < hw.meta["compute_powered_idle_internal_fraction"]["vpu"] < 0.8
    hot, ratios = logic_at_temperature(hw, {"logic:mxu": 112.5, "logic:vpu": 125}, curve)
    ratio = dict(curve)[100] + 0.5 * (dict(curve)[125] - dict(curve)[100])
    assert ratios["mxu"] == pytest.approx(ratio)
    assert hot.unit("mxu").energy_pj_per_mac["int8"] == pytest.approx(
        mxu.energy_pj_per_mac["int8"] * (1 - fraction + fraction * ratio))
    shift_pj = mxu.stationary_write_energy_pj["int8"]
    shift_internal = block["measured"]["real"]["weight_shift_internal_pj_per_write"]
    assert 0 < shift_internal < shift_pj
    shifted = shift_pj + shift_internal * (ratio - 1)
    assert hot.unit("mxu").stationary_write_energy_pj["int8"] == pytest.approx(shifted)
    assert hot.unit("mxu").weight_load_pj_per_pe["int8"] == pytest.approx(shifted)
    for unit, internal in hw.meta["compute_powered_idle_internal_fraction"].items():
        assert hot.meta["compute_powered_idle_w"][unit] == pytest.approx(
            hw.meta["compute_powered_idle_w"][unit] * (1 - internal + internal * ratios[unit]))
    with pytest.raises(ValueError, match="outside the internal energy sweep"):
        logic_at_temperature(hw, {"logic:mxu": 130}, curve)
    assert logic_energy_status(hw).endswith("block temperature for mxu, vpu")


def test_clocked_array_baseline_heats_both_slots_between_mapped_visits():
    from vlsr.evaluate import _board_static_power, _placed_clock_standby, _unit_clock_power
    from vlsr.fabric import compile_fabric
    from vlsr.thermal_transient import power_bins, scheduled_heat
    from test_floorplan import hardware

    raw = hardware()
    raw["floorplan"]["dies"]["logic"]["blocks"]["array/0"]["width_mm"] += 1
    hw = compile_fabric(raw)
    thermal = PackageThermal(hw)
    slots = [f"endpoint:logic:array/{slot}" for slot in range(2)]
    kernel = SimpleNamespace(name="projection", energy={"compute:mxu": 2.0}, thermal_array_work={"mxu": {1: 1}},
                             placed_energy_by_endpoint={}, thermal_dram_j={}, banked_memory_accesses={},
                             addressed_access={}, cache_rewritten_levels=())
    clocked = hw.meta["compute_powered_idle_w"]["mxu"]
    assert clocked > 0
    installed = clocked + 2.0
    unit = hw.unit("mxu")
    declared = replace(unit, clock_pj_per_cycle=installed * 1e3 / (unit.freq_ghz * unit.count))
    meta = dict(hw.meta)
    for key in ("compute_powered_idle_w", "compute_powered_idle_internal_fraction"):
        meta[key] = {name: value for name, value in meta[key].items() if name != unit.name}
    declared_hw = replace(hw, compute=[declared if other == unit else other for other in hw.compute], meta=meta)
    _, inventory, *_ = _board_static_power(declared_hw, None, False, [])
    assert "static:clock:mxu" not in inventory
    _placed_clock_standby(inventory, _unit_clock_power(declared_hw), 1.0)
    mean, (elapsed, visits, baseline) = scheduled_heat(
        thermal, (4.0, [1.0], (), (), [2.0]), [kernel], {"static:clock:mxu": inventory["static:clock:mxu"]},
        clock_for=lambda _: 1.0, energy_scale=lambda *_: 1.0, bank_energy=None)
    assert mean == pytest.approx({"static:clock:mxu": installed, slots[1]: 0.5})

    placed, remote = thermal.place(baseline)
    assert remote == {}
    first, second = (next(iter(thermal.targets[slot][0])) for slot in slots)
    assert {key: watts for key, watts in placed.items() if watts} == pytest.approx(
        {first: installed / 2, second: installed / 2})
    interval, bins = power_bins(elapsed, 4, thermal.place_visits(visits, active=1), placed)
    assert interval == 1.0
    slot_watts = installed / 2
    assert [row[first] for row in bins] == pytest.approx([slot_watts] * 4)
    assert [row[second] for row in bins] == pytest.approx([slot_watts, slot_watts, slot_watts + 2, slot_watts])
    temperatures = {first: 25.0, second: 50.0}
    assert thermal_characterization.logic_temperatures(hw, thermal.targets, temperatures, 1, clocks=True)[
        "compute:mxu"] == 37.5

    _, curve = internal_energy_sweep()
    hot, _ = logic_at_temperature(hw, {"logic:mxu": 100.0}, curve)
    hot_clocked = hot.meta["compute_powered_idle_w"]["mxu"]
    assert hot_clocked != clocked
    for active, expected in ((1, hot_clocked), (0, clocked)):
        placed, remote = PackageThermal(hot).place({"static:clock:mxu": hot_clocked}, active=active)
        assert remote == {}
        assert [placed[first], placed[second]] == pytest.approx([expected / 2] * 2)

    site_temperatures = {f"idle:mxu:site:1/0/1/{slot}": temperature
                         for slot, temperature in zip(slots, (25.0, 125.0))}
    hot, _ = logic_at_temperature(hw, site_temperatures, curve)
    fraction = hw.meta["compute_powered_idle_internal_fraction"]["mxu"]
    expected = [clocked / 2 * (1 - fraction + fraction * dict(curve)[temp]) for temp in (25, 125)]
    total = hot.meta["compute_powered_idle_w"]["mxu"]
    assert total == pytest.approx(sum(expected))
    placed, _ = PackageThermal(hot).place({"static:clock:mxu": total})
    assert [placed[first], placed[second]] == pytest.approx(expected)


def test_clock_heat_keeps_distinct_temperatures_on_replicated_ranks(monkeypatch):
    hw = load_hw("fabric_hbm_in_package")
    _, curve = internal_energy_sweep()
    temperatures = {f"idle:mxu:site:2/{rank}/1/compute:mxu": value for rank, value in enumerate((25.0, 125.0))}
    priced, _ = logic_at_temperature(hw, temperatures, curve)
    thermal = PackageThermal(priced, active_ranks=2)
    rated = hw.meta["compute_powered_idle_w"]["mxu"]
    fraction = hw.meta["compute_powered_idle_internal_fraction"]["mxu"]
    expected = [rated * (1 - fraction + fraction * dict(curve)[temp]) for temp in (25, 125)]
    watts = priced.meta["compute_powered_idle_w"]["mxu"]
    assert watts == pytest.approx(sum(expected) / 2)
    placed, remote = thermal.place({"static:clock:mxu": watts})
    assert remote == {}
    _, blocks, _ = thermal.geometry
    assert [sum(w for key, w in placed.items() if blocks[key]["rank"] == rank) for rank in (0, 1)] == pytest.approx(expected)

    def solve(power, **_):
        return {"power_on_stack_w": power, "block_temperature_c": dict.fromkeys(power, 50),
                "margin_c": 35, "tj_c": {}, "grid": [1, 1]}

    monkeypatch.setattr(thermal, "solve", solve)
    result = thermal.assess({"static:clock:mxu": watts})
    assert result["max_active_static_w"] == pytest.approx(max(expected))
    assert result["package_occupancy"][0]["mapped_w_per_package"] == pytest.approx(sum(expected))


def test_compiled_clock_power_follows_the_installed_bank_count_and_frequency():
    from vlsr.serving_transport import installed_idle_board_watts
    hw = load_hw("fabric_hbm")
    original = hw.unit("mxu")
    resized = load_hw({"extends": "fabric_hbm", "asserted": {"compute.mxu.count": {
        "value": original.count // 2, "source": "Half the installed matrix banks", "scope": "compute.mxu"}}})
    reclocked = load_hw({"extends": "fabric_hbm", "clock_domains": {"crossing": "four_phase_handshake", "domains": {
        "matrix": {"members": ["compute:mxu"], "clock_ghz": original.freq_ghz / 2}}}})
    watts = hw.meta["compute_powered_idle_w"]
    for variant in (resized, reclocked):
        assert variant.meta["compute_powered_idle_w"] == pytest.approx({**watts, "mxu": watts["mxu"] / 2})
        assert variant.meta["fabric"]["logic"]["powered_idle_w"] == variant.meta["compute_powered_idle_w"]

    from vlsr.evaluate import _board_static_power, _placed_clock_standby, _unit_clock_power

    declared = watts["mxu"] * 1000 / (original.count * original.freq_ghz)
    overridden = load_hw({"extends": "fabric_hbm", "asserted": {"compute.mxu.clock_pj_per_cycle": {
        "value": declared, "source": "Reference matrix clock energy", "scope": "compute.mxu"}}})
    assert overridden.unit("mxu").clock_pj_per_cycle == declared
    assert overridden.meta["compute_powered_idle_w"]["mxu"] == pytest.approx(watts["mxu"])
    assert "mxu" not in overridden.meta["compute_powered_idle_internal_fraction"]
    supplemental = _unit_clock_power(overridden)
    assert "compute:mxu" not in supplemental
    _, inventory, *_ = _board_static_power(overridden, None, False, [])
    _placed_clock_standby(inventory, supplemental, 1.0)
    assert {key.removeprefix("static:clock:"): value for key, value in inventory.items()
            if key.startswith("static:clock:")} == pytest.approx(watts)
    options = {"exclude_terms": ("static_power", "thermal")}
    expected_clock_w = sum(watts.values()) + sum(supplemental.values())
    inlet = installed_idle_board_watts(overridden, options)
    half_clock_inlet = installed_idle_board_watts(overridden, options, clock_factor=0.5)
    assert inlet == pytest.approx(expected_clock_w)
    assert half_clock_inlet == pytest.approx(expected_clock_w / 2)


@pytest.mark.parametrize("limit", ("board", "kernel", "density"))
@pytest.mark.parametrize("exclude_leakage", (False, True))
def test_installed_clock_power_scales_with_fixed_voltage_clock(limit, exclude_leakage):
    from vlsr.evaluate import evaluate
    from vlsr.ir import Op
    from test_evaluate_helpers import toy_hw, wl_of

    hw = toy_hw()
    unit = replace(hw.unit("vpu"), leakage_w=1.0)
    hw = replace(hw, compute=[hw.unit("mxu"), unit], meta={**hw.meta, "compute_powered_idle_w": {unit.name: 2.0}})
    wl = wl_of([Op("sum", "vector", "decode", 256, "fp32", vector_ops={"add": 256})])
    options = {"include_latency": False, "exclude_terms": ("static_power",) if exclude_leakage else ()}
    leakage = 0.0 if exclude_leakage else unit.leakage_w
    nominal = evaluate(hw, wl, **options)
    assert nominal.energy_by_component["clock:vpu"] == pytest.approx(2.0 * nominal.step_time_s)
    assert nominal.energy_by_component.get("static", 0.0) == pytest.approx(leakage * nominal.step_time_s)
    limit_w = leakage + (nominal.power_w - leakage) / 2
    if limit != "density":
        scope = "kernel" if limit == "kernel" else "step"
        hw = replace(hw, package=replace(hw.package, power_limit_w=limit_w, power_limit_scope=scope))
    else:
        hw = replace(hw, thermal=replace(hw.thermal, max_w_per_mm2=limit_w / hw.package.area_mm2))
    slowed = evaluate(hw, wl, **options)
    assert slowed.feasible is True
    assert slowed.throttle_factor == pytest.approx(0.5, rel=1e-5)
    assert slowed.power_w == pytest.approx(limit_w, rel=1e-5)
    assert slowed.energy_by_component["clock:vpu"] == pytest.approx(slowed.step_time_s, rel=1e-5)
    assert slowed.energy_by_component.get("static", 0.0) == pytest.approx(leakage * slowed.step_time_s)


def test_matrix_capture_rejects_an_inconsistent_mac_denominator():
    mesh = openroad._load()["meshes"][0]
    case = dict(mesh["activity"]["real"][0])
    case["dynamic_pj_per_mac"] *= 2
    with pytest.raises(ValueError, match="reconcile to the above-idle window and routed dimensions"):
        openroad.window_internal_energy(case, mesh["rows"] * mesh["columns"])
    case["idle"] = {**case["idle"], "period_ps": case["period_ps"] * 2}
    with pytest.raises(ValueError, match="same positive capture period"):
        openroad.window_internal_energy(case, mesh["rows"] * mesh["columns"])


def test_serving_installed_standby_includes_declared_unit_clocks():
    from vlsr.evaluate import evaluate
    from vlsr.ir import Op
    from vlsr.serving_transport import idle_board_watts, installed_idle_board_watts
    from test_evaluate_helpers import toy_hw, wl_of

    hw = toy_hw()
    unit = replace(hw.unit("vpu"), clock_pj_per_cycle=2.0, leakage_w=1.0)
    hw = replace(hw, compute=[hw.unit("mxu"), unit])
    workload = wl_of([Op("sum", "vector", "decode", 256, "fp32", vector_ops={"add": 256})])
    options = {"exclude_terms": ("thermal",)}
    report = evaluate(hw, workload, **options)
    expected = unit.leakage_w + unit.clock_pj_per_cycle * 1e-12 * unit.freq_ghz * 1e9 * unit.count
    assert idle_board_watts(report) == pytest.approx(expected)
    assert installed_idle_board_watts(hw, options) == pytest.approx(expected)


def test_declared_clock_heat_reaches_powered_spare_ranks():
    from vlsr.evaluate import _board_static_power, _placed_clock_standby, _unit_clock_power
    from vlsr.serving_transport import installed_idle_board_watts

    hw = load_hw("fabric_hbm_in_package")
    unit = replace(hw.unit("vpu"), clock_pj_per_cycle=2.0)
    meta = dict(hw.meta)
    for key in ("compute_powered_idle_w", "compute_powered_idle_internal_fraction"):
        meta[key] = {name: value for name, value in meta[key].items() if name != unit.name}
    hw = replace(hw, compute=[unit if other.name == unit.name else other for other in hw.compute], meta=meta)
    _, standby, *_ = _board_static_power(hw, None, False, [])
    key = f"static:clock:{unit.name}"
    assert key not in standby
    _placed_clock_standby(standby, _unit_clock_power(hw), 1.0)
    expected = unit.clock_pj_per_cycle * 1e-12 * unit.freq_ghz * 1e9 * unit.count
    assert standby[key] == pytest.approx(expected)
    clock_disabled = replace(hw, compute=[replace(other, clock_pj_per_cycle=0) if other == unit else other
                                          for other in hw.compute])
    options = {"exclude_terms": ("static_power", "thermal")}
    assert installed_idle_board_watts(hw, options) - installed_idle_board_watts(
        clock_disabled, options) == pytest.approx(expected)
    thermal = PackageThermal(hw, active_ranks=1)
    placements, _ = thermal.place({key: standby[key]}, active=1)
    _, blocks, ranks_per_package = thermal.geometry
    ranks = sorted({blocks[block]["rank"] for block in placements})
    assert len(ranks) == ranks_per_package > 1
    for rank in ranks:
        assert sum(watts for block, watts in placements.items() if blocks[block]["rank"] == rank) == pytest.approx(expected)


def test_growing_decode_envelope_bounds_clock_heat_from_ambient_at_each_slot():
    from vlsr.serving_thermal import _cold_power_envelope

    meta = {"compute_powered_idle_w": {"mxu": 10.0}, "compute_powered_idle_internal_fraction": {"mxu": 0.8}}
    model = SimpleNamespace(hw=SimpleNamespace(meta=meta), geometry=(SimpleNamespace(
        cooling=SimpleNamespace(ambient_c=25.0)),))
    slots = [f"static:clock:mxu:site:endpoint:logic:array/{slot}" for slot in range(2)]
    standby = dict.fromkeys(slots, 2.0)
    report = SimpleNamespace(throttle_factor=0.5, thermal_detail={"logic_energy": {"internal_energy_ratio": {"mxu": 0.9}}})
    assert _cold_power_envelope(model, [report], standby) == pytest.approx(1.0 / 0.9)
    assert standby == pytest.approx(dict.fromkeys(slots, 2.5))


def test_growing_decode_envelope_bounds_charged_clock_tree_and_handoff_heat():
    from vlsr.clock_domains import bridge_component
    from vlsr.derivations.clock_tree import charged_members
    from vlsr.serving_thermal import _cold_power_envelope

    hw = load_hw("fabric_hbm")
    pair, bridge = next((pair, bridge) for pair, bridge in hw.meta["_clock_bridges"].items()
                        if bridge.internal_fraction_idle)
    crossing = bridge_component(pair)
    member = "compute:mxu"
    _, curve = internal_energy_sweep()
    hot, ratios = logic_at_temperature(hw, {f"logic:{crossing}": 75.0, f"logic:clock_tree:{member}": 75.0}, curve)
    hot_bridge = hot.meta["_clock_bridges"][pair]

    def tree_watts(hardware):
        row = next(row for row in charged_members(hardware) if row["member"] == member)
        return row["dynamic_w"] + row["leakage_w"]

    standby = {f"static:{crossing}": hot_bridge.idle_clock_w + hot_bridge.leakage_w,
               f"static:clock_tree:{member}": tree_watts(hot)}
    model = SimpleNamespace(hw=hw, geometry=(SimpleNamespace(cooling=SimpleNamespace(ambient_c=25.0)),))
    report = SimpleNamespace(throttle_factor=1.0, thermal_detail={"logic_energy": {"internal_energy_ratio": ratios}})
    _cold_power_envelope(model, [report], standby)
    assert standby == pytest.approx({f"static:{crossing}": bridge.idle_clock_w + bridge.leakage_w,
                                    f"static:clock_tree:{member}": tree_watts(hw)})


def test_growing_decode_bounds_each_call_before_selecting_peak_power():
    from vlsr.serving_thermal import _ordered_load

    _, sweep = internal_energy_sweep()
    curve = dict(sweep)
    profiles = [SimpleNamespace(step_time_s=1.0, seq_len=seq_len,
                                thermal_detail={"logic_energy": {"internal_energy_ratio": {"array": curve[temp]}}})
                for seq_len, temp in ((1, 50.0), (2, 100.0))]
    traces = [(1.0, [(0.0, 1.0, {"compute:array": joules})], {}) for joules in (100.0, 50.0)]
    _, envelope, average, peak = _ordered_load(profiles, traces, 2.0, ratio_bound=curve[25.0])
    expected = max(100.0 / curve[50.0], 50.0 / curve[100.0]) * curve[25.0]
    assert envelope["compute:array"] == pytest.approx(expected)
    assert average == pytest.approx(expected)
    assert peak == pytest.approx(expected)


def test_internal_energy_fraction_names_a_split_energy():
    hw = load_hw("fabric_hbm")
    mxu = hw.unit("mxu")
    for key, message in (("energy_pj_per_mac:fp64", "has no entry fp64"), ("leakage_w", "name one of"),
                         ("energy_pj_per_mac", "has no single value")):
        bad = replace(hw, compute=[replace(mxu, internal_energy_fraction={key: 0.5}) if unit is mxu else unit
                                   for unit in hw.compute])
        with pytest.raises(ValueError, match=message):
            bad.validate()
    bad = replace(hw, compute=[replace(mxu, internal_energy_fraction={"energy_pj_per_mac:int8": 10.0}), hw.unit("vpu")])
    with pytest.raises(ValueError, match=r"dynamic energy fraction in \[0, 1\]"):
        bad.validate()


def test_internal_energy_law_covers_the_swept_cells_and_states_the_flop_assumption():
    record = json.loads(resource_path("data", "openroad", "nangate45_cell_internal_energy_temperature.json").read_text())
    curve, cells = internal_energy_law()
    assert cells == ["INV_X1", "INV_X4", "NAND2_X1"]
    assert dict(curve)[25.0] == 1.0
    for row in record["cells"].values():
        assert row["nominal_within_bound"] == {"fall": 49, "rise": 49}
        assert all(ratio >= point["internal_ratio"] for (_, ratio), point in zip(curve, row["rows"]))
    assert "flip-flops and other unswept cells are assumed" in SPLIT_ENERGY_BASIS
    failing = json.loads(json.dumps(record))
    failing["cells"]["NAND2_X1"]["nominal_within_bound"]["fall"] = 48
    with pytest.raises(ValueError, match="NAND2_X1 does not reproduce every reference internal-energy point"):
        internal_energy_law(failing)


def test_temperature_feedback_keeps_discovered_clock_sites_in_solver_order(monkeypatch):
    from vlsr import backends

    hw = load_hw("fabric_hbm")
    monkeypatch.setattr(backends, "physical_thermal", lambda _: True)
    site_temperatures = {
        "2/0/1/compute:mxu": 50.0,
        "2/1/1/compute:mxu": 75.0,
    }

    def price(hardware, options):
        return SimpleNamespace(clock_domains={}, feasible=True, thermal_detail={
            "logic_temperature_c": {"compute:mxu": 75.0, "compute:vpu": 75.0},
            "logic_clock_site_temperatures_c": {"compute:mxu": site_temperatures},
        })

    report = thermal_characterization.price_at_temperature(hw, {}, price)
    feedback = report.thermal_detail["component_service_feedback"]
    assert feedback["status"] == "converged"
    used = feedback["used_temperature_c"]
    assert [(name, value) for name, value in used.items() if name.startswith("idle:mxu:site:")] == [
        (f"idle:mxu:site:{site}", value) for site, value in site_temperatures.items()
    ]


def test_dynamic_energy_at_temperature_converges_in_the_power_temperature_loop(monkeypatch):
    from vlsr import backends
    from vlsr.thermal_characterization import price_at_temperature
    from vlsr.thermal_leakage import TEMPERATURE_TOL_C

    hw = load_hw("fabric_hbm")
    monkeypatch.setattr(backends, "physical_thermal", lambda _: True)
    nominal = hw.unit("mxu").energy_pj_per_mac["int8"]
    fraction = hw.unit("mxu").internal_energy_fraction["energy_pj_per_mac:int8"]
    calls = []

    def block_temperature(unit):
        # A lumped path: the block sits 60 K above 40 C at its declared energy.
        return 40 + 60 * unit.energy_pj_per_mac["int8"] / nominal

    def price(hardware, options):
        calls.append(hardware)
        logic = {"compute:mxu": 75.0, "compute:vpu": block_temperature(hardware.unit("mxu"))}
        basis = logic_energy_basis({"compute:mxu": 1, "compute:vpu": 1, "memory:sram": 1,
                                    "endpoint:logic:array/0": 1, "endpoint:logic:array/1": 1})
        return SimpleNamespace(clock_domains={}, thermal_detail={"logic_temperature_c": logic, "logic_energy_basis": basis,
                                               "logic_activity_temperature_c": {"compute:mxu": logic["compute:vpu"]},
                                               "logic_clock_temperature_c": {"compute:mxu": 50.0},
                                               "logic_activity_sources": {
                                                   "endpoint:logic:array/0": ["compute:mxu", "link:bus"],
                                                   "endpoint:logic:array/1": ["compute:mxu"]}},
                               feasible=True)

    report = price_at_temperature(hw, {}, price)
    feedback = report.thermal_detail["component_service_feedback"]
    assert feedback["status"] == "converged" and feedback["residual_c"] <= TEMPERATURE_TOL_C
    assert feedback["trials"] > 1
    used = feedback["used_temperature_c"]["logic:mxu"]
    _, curve = internal_energy_sweep()
    ratio = report.thermal_detail["logic_energy"]["internal_energy_ratio"]["mxu"]
    axis = [t for t, _ in curve]
    i = next(k for k in range(1, len(axis)) if axis[k] >= used)
    (t0, r0), (t1, r1) = curve[i - 1], curve[i]
    assert ratio == pytest.approx(r0 + (used - t0) / (t1 - t0) * (r1 - r0))
    # The charged energy and the solved temperature satisfy the same fixed point.
    assert used == pytest.approx(40 + 60 * (1 - fraction + fraction * ratio), abs=2 * TEMPERATURE_TOL_C)
    assert calls[-1].unit("mxu").energy_pj_per_mac["int8"] == pytest.approx(nominal * (1 - fraction + fraction * ratio))
    idle = hw.meta["compute_powered_idle_internal_fraction"]["mxu"]
    assert calls[-1].meta["compute_powered_idle_w"]["mxu"] == pytest.approx(
        hw.meta["compute_powered_idle_w"]["mxu"] * (1 - idle + idle * dict(curve)[50]))
    assert used < block_temperature(hw.unit("mxu"))
    assert report.thermal_detail["logic_energy_status"].startswith("internal energy of mxu, vpu")
    assert report.thermal_detail["logic_energy_basis"] == {
        "compute:mxu": SPLIT_ENERGY_BASIS, "compute:vpu": SPLIT_ENERGY_BASIS, "memory:sram": NOMINAL_ENERGY_BASIS,
        "endpoint:logic:array/0": MIXED_ENERGY_BASIS, "endpoint:logic:array/1": SPLIT_ENERGY_BASIS}


def test_logic_temperatures_are_area_weighted_over_active_ranks():
    from vlsr.thermal_characterization import logic_temperatures

    unit = SimpleNamespace(name="mxu", internal_energy_fraction={"energy_pj_per_mac:bf16": 0.4})
    plain = SimpleNamespace(name="vpu", internal_energy_fraction={})
    hw = SimpleNamespace(compute=[unit, plain], meta={})
    targets = {"compute:mxu": {0: {"a": 1.0, "b": 3.0}, 1: {"c": 1.0}}, "compute:vpu": {0: {"a": 1.0}}}
    temperatures = {"a": 40.0, "b": 80.0, "c": 200.0}
    assert logic_temperatures(hw, targets, temperatures, active=1) == {"compute:mxu": pytest.approx(70.0)}
    assert logic_temperatures(hw, targets, temperatures, active=2)["compute:mxu"] == pytest.approx(96.0)
    assert logic_temperatures(hw, {}, temperatures, active=1) == {}
    targets["endpoint:logic:array/1"] = {0: {"b": 3.0}, 1: {"c": 1.0}}
    activity = {"compute:mxu": {"endpoint:logic:array/1": 2.0}}
    assert logic_temperatures(hw, targets, temperatures, active=1, activity=activity) == {"compute:mxu": 80.0}


def test_each_repricing_trial_is_one_assessment_unless_the_caller_shares_a_budget(monkeypatch):
    from vlsr import backends
    from vlsr.backends.hotspot import SolverBudget
    from vlsr.thermal import _SOLVE_BUDGET_S
    from vlsr.thermal_characterization import MAX_SERVICE_TRIALS, price_at_temperature

    hw = load_hw("fabric_hbm")
    monkeypatch.setattr(backends, "physical_thermal", lambda _: True)
    nominal = hw.unit("mxu").energy_pj_per_mac["int8"]
    # One assessment charges most of its budget, so two trials never fit in one budget.
    per_assessment_s = 0.6 * _SOLVE_BUDGET_S

    def run(options):
        budgets = []

        def price(hardware, options):
            budget = options["_thermal_budget"]
            budget.charged_s += per_assessment_s
            budgets.append(budget)
            t = 40 + 60 * hardware.unit("mxu").energy_pj_per_mac["int8"] / nominal
            basis = logic_energy_basis({"compute:mxu": 1, "compute:vpu": 1, "memory:sram": 1})
            return SimpleNamespace(feasible=True, clock_domains={}, thermal_detail={
                "logic_temperature_c": {"compute:mxu": t, "compute:vpu": t}, "logic_energy_basis": basis})

        return price_at_temperature(hw, options, price), budgets

    report, budgets = run({})
    feedback = report.thermal_detail["component_service_feedback"]
    assert feedback["status"] == "converged"
    assert 2 < len(budgets) <= MAX_SERVICE_TRIALS + 1
    assert len({id(b) for b in budgets}) == len(budgets)
    assert all(b.seconds == _SOLVE_BUDGET_S and b.remaining_s > 0 for b in budgets)

    shared = SolverBudget(10 * _SOLVE_BUDGET_S)
    report, budgets = run({"_thermal_budget": shared})
    assert all(b is shared for b in budgets)
    assert shared.charged_s == pytest.approx(per_assessment_s * len(budgets))



@pytest.mark.parametrize("shared", (False, True))
def test_temperature_probes_defer_diagnostics_to_the_reported_point(monkeypatch, shared):
    from vlsr import backends
    from vlsr.backends.hotspot import SolverBudget
    from vlsr.thermal import _SOLVE_BUDGET_S
    from vlsr.thermal_characterization import price_at_temperature

    hw = load_hw("fabric_hbm")
    monkeypatch.setattr(backends, "physical_thermal", lambda _: True)
    nominal = hw.unit("mxu").energy_pj_per_mac["int8"]
    calls = []

    def price(hardware, options):
        calls.append({key: options.get(key, True) for key in ("_compute_defaults", "_compute_assertions")})
        t = 40 + 60 * hardware.unit("mxu").energy_pj_per_mac["int8"] / nominal
        basis = logic_energy_basis({"compute:mxu": 1, "compute:vpu": 1, "memory:sram": 1})
        return SimpleNamespace(feasible=True, clock_domains={}, thermal_detail={
            "logic_temperature_c": {"compute:mxu": t, "compute:vpu": t}, "logic_energy_basis": basis})

    options = {"_thermal_budget": SolverBudget(10 * _SOLVE_BUDGET_S)} if shared else {}
    report = price_at_temperature(hw, options, price)
    assert report.thermal_detail["component_service_feedback"]["status"] == "converged"
    probes, reported = calls[:-1], calls[-1]
    assert len(probes) > 1
    assert all(call == {"_compute_defaults": False, "_compute_assertions": False} for call in probes)
    assert reported == {"_compute_defaults": True, "_compute_assertions": True}

def test_routed_fifo_split_reproduces_the_charged_idle_capture():
    from vlsr.derivations import pulp_fifo

    fractions = pulp_fifo.internal_fractions()
    lane = json.loads(resource_path("data", "openroad", pulp_fifo.FILE).read_text())
    assert set(fractions) == {(row["write_period_ps"], row["read_period_ps"]) for row in lane["pairs"] if row["captures"]}
    assert all(0.75 < value < 0.85 for value in fractions.values())
    bridges = load_hw("fabric_hbm").meta["_clock_bridges"].values()
    assert all(0 < bridge.internal_fraction_word < 1 and 0 < bridge.internal_fraction_idle < 1 for bridge in bridges)


def test_handoff_and_clock_tree_internal_energy_scale_at_temperature():
    from vlsr.clock_domains import bridge_component
    from vlsr.derivations.clock_tree import charged_members, domain_distribution
    from vlsr.thermal_characterization import clock_tree_internal_pj, internal_ratio, logic_temperatures

    hw = load_hw("fabric_hbm")
    _, curve = internal_energy_sweep()
    pair, bridge = next(iter(hw.meta["_clock_bridges"].items()))
    key = bridge_component(pair)
    hot, ratios = logic_at_temperature(hw, {f"logic:{key}": 100.0}, curve)
    ratio = internal_ratio(curve, 100.0)
    assert ratios == {key: ratio}
    moved = hot.meta["_clock_bridges"][pair]
    word, idle = bridge.internal_fraction_word, bridge.internal_fraction_idle
    assert moved.send_pj == pytest.approx(bridge.send_pj * (1 - word + word * ratio))
    assert moved.idle_clock_w == pytest.approx(bridge.idle_clock_w * (1 - idle + idle * ratio))
    assert moved.leakage_w == bridge.leakage_w
    assert all(hot.meta["_clock_bridges"][other] is row for other, row in hw.meta["_clock_bridges"].items()
               if other != pair)
    # Handoffs take the area-weighted temperature of the die that hosts their registers.
    assert logic_temperatures(hw, {"host:logic": {0: {"a": 1.0, "b": 1.0}}}, {"a": 50.0, "b": 70.0}, 1)[key] == 60.0

    # Clock trees reprice only when charged, and only their buffer internal energy.
    assert not any(name.startswith("clock_tree:") for name in thermal_characterization.component_energy_targets(hw))
    charged = replace(hw, meta={**hw.meta, "clock_tree_internal_ratio": {}})
    internal = clock_tree_internal_pj(charged)
    hot, ratios = logic_at_temperature(charged, {"logic:clock_tree:memory:sram": 125.0}, curve)
    assert ratios == {"clock_tree:memory:sram": dict(curve)[125]}
    before = {row["member"]: row for row in charged_members(charged)}
    after = {row["member"]: row for row in charged_members(hot)}
    member, tree = before["memory:sram"], after["memory:sram"]
    assert tree["leakage_w"] == member["leakage_w"]
    assert tree["dynamic_w"] < member["dynamic_w"]
    domain = next(row for row in domain_distribution(charged)["domains"].values() if "memory:sram" in row["members"])
    assert member["dynamic_w"] - tree["dynamic_w"] == pytest.approx(
        domain["members"]["memory:sram"]["tiles"] * internal["memory:sram"] * (1 - dict(curve)[125])
        * 1e-12 * domain["clock_ghz"] * 1e9)
    assert after["compute:mxu"] == before["compute:mxu"]


def test_handoff_energy_converges_with_the_solved_host_temperature(monkeypatch):
    from vlsr import backends
    from vlsr.thermal_characterization import internal_ratio, price_at_temperature

    hw = load_hw("fabric_hbm")
    monkeypatch.setattr(backends, "physical_thermal", lambda _: True)
    keys = list(thermal_characterization.component_energy_targets(hw))
    calls = []

    def price(hardware, options):
        calls.append(hardware)
        logic = {name: 85.0 for name in ("compute:mxu", "compute:vpu", *keys)}
        return SimpleNamespace(clock_domains={}, thermal_detail={"logic_temperature_c": logic}, feasible=True)

    report = price_at_temperature(hw, {}, price)
    _, curve = internal_energy_sweep()
    ratios = report.thermal_detail["logic_energy"]["internal_energy_ratio"]
    assert report.thermal_detail["component_service_feedback"]["status"] == "converged"
    assert all(ratios[key] == pytest.approx(internal_ratio(curve, 85.0)) for key in keys)
    pair, bridge = next(iter(hw.meta["_clock_bridges"].items()))
    word = bridge.internal_fraction_word
    assert calls[-1].meta["_clock_bridges"][pair].send_pj == pytest.approx(
        bridge.send_pj * (1 - word + word * internal_ratio(curve, 85.0)))
    statements = report.thermal_detail["logic_energy"]["nominal_components"]
    assert set(statements) == {"sram", "links", "gpu"} and statements["sram"].startswith("nominal")


def test_link_drivers_are_load_dominated():
    from vlsr.thermal_characterization import link_driver_internal_fraction

    driver = link_driver_internal_fraction()
    assert driver["switching_fj_per_cycle"] == pytest.approx(driver["load_ff"] * 1.1 ** 2)
    assert 0 < driver["internal_fraction"] < 0.1


def test_handoffs_without_a_routed_split_name_why_they_stay_nominal():
    from vlsr.clock_domains import HANDSHAKE, bridge_component
    from vlsr.thermal_characterization import component_energy_targets, handoff_energy_reasons

    hw = load_hw("fabric_hbm")
    assert handoff_energy_reasons(hw) == {}
    (first, bridge), (second, other) = list(hw.meta["_clock_bridges"].items())[:2]
    bridges = {**hw.meta["_clock_bridges"],
               first: replace(bridge, style=HANDSHAKE, internal_fraction_word=None, internal_fraction_idle=None),
               second: replace(other, internal_fraction_word=None)}
    hw = replace(hw, meta={**hw.meta, "_clock_bridges": bridges})
    reasons = handoff_energy_reasons(hw)
    assert reasons == {
        bridge_component(first): f"nominal: the {HANDSHAKE} crossing has no routed internal/switching power split",
        bridge_component(second): "word energy nominal: the charged lane power is a busy capture, which has no "
                                  "recorded internal/switching split; the clock-gate idle power is repriced"}
    targets = component_energy_targets(hw)
    assert bridge_component(first) not in targets and bridge_component(second) in targets
    _, curve = internal_energy_sweep()
    hot, _ = logic_at_temperature(hw, {f"logic:{bridge_component(second)}": 100.0}, curve)
    assert hot.meta["_clock_bridges"][second].send_pj == other.send_pj
    assert hot.meta["_clock_bridges"][second].idle_clock_w < other.idle_clock_w
    assert thermal_characterization.nominal_component_statements(hw, curve)["handoffs"] == reasons


def _clock_search_case(monkeypatch, pinned_temperatures, pinned_receipt):
    """A design whose search rejects the nominal clock at the search's temperatures: price() returns the
    search's receipts unpinned, and ``pinned_temperatures`` / ``pinned_receipt`` for the pinned nominal trial."""
    monkeypatch.setattr(thermal_characterization, "sram_at_temperature", lambda hw, temperatures: hw)
    hw = SimpleNamespace(meta={"thermal_component_characterization": {"memory:sram": {"reference_c": 25.0}}},
                         thermal=SimpleNamespace(model="none", policy="throttle"))
    rejected = {"factor": 1.0, "status": "within modeled junction limit", "board_limit_exceeded": True}
    selected = {"factor": 0.5, "status": "within modeled junction limit", "board_limit_exceeded": False}
    calls = []

    def price(hardware, options):
        pin = options.get("_clock_trial")
        calls.append(pin)
        if pin is None:
            temperature, search, factor = 60.0, {"trials": [dict(rejected), dict(selected)]}, 0.5
        else:
            temperature, search = pinned_temperatures(len(calls)), {"trials": [dict(pinned_receipt)]}
            factor = pin["factor"]
        return SimpleNamespace(thermal_detail={
            "component_characterization": {"memory:sram": {"temperature_c": temperature}},
            "clock_search": search, "clock_domain": {"factor": factor}})

    report = thermal_characterization.price_at_temperature(hw, {"thermal_policy": "throttle"}, price)
    return report, calls, [rejected, selected]


def test_rejected_clock_trial_that_does_not_converge_keeps_the_selected_point(monkeypatch):
    # The pinned nominal trial's solved temperature alternates, so it never converges.
    report, calls, search = _clock_search_case(
        monkeypatch, lambda n: 60.0 + 20.0 * (n % 2),
        {"factor": 1.0, "status": "within modeled junction limit", "board_limit_exceeded": False})
    search_detail = report.thermal_detail["clock_search"]
    assert search_detail["rejected_trial_pricing"] == (
        f"the trial at clock factor 1 did not converge after {thermal_characterization.MAX_SERVICE_TRIALS} "
        "temperature trials: rejected trials priced at the selected point's temperatures")
    # The reported evaluation is the unpinned search with its own receipts, and the selected point's temperatures.
    assert calls[-1] is None and sum(pin is not None for pin in calls) == thermal_characterization.MAX_SERVICE_TRIALS
    assert search_detail["trials"] == search
    assert report.thermal_detail["clock_domain"] == {"factor": 0.5}
    assert report.thermal_detail["component_service_feedback"]["status"] == "converged"
    assert report.thermal_detail["component_service_feedback"]["used_temperature_c"] == {"memory:sram": 60.0}


def test_rejected_clock_trial_that_qualifies_at_its_own_temperatures_is_selected(monkeypatch):
    # At its own converged temperatures the nominal trial meets the board limit, so the search ends there.
    receipt = {"factor": 1.0, "status": "within modeled junction limit", "board_limit_exceeded": False}
    report, calls, _ = _clock_search_case(monkeypatch, lambda n: 45.0, receipt)
    search_detail = report.thermal_detail["clock_search"]
    assert search_detail["rejected_trial_pricing"] == "each rejected trial priced at its own converged temperatures"
    # The reported evaluation is pinned at the selected trial and assesses it itself: the selected trial is not
    # also carried as a rejected receipt, so the reported trials list it once.
    assert calls[-1] == {"factor": 1.0, "receipts": {}}
    assert search_detail["trials"] == [receipt]
    assert report.thermal_detail["clock_domain"] == {"factor": 1.0}
    feedback = report.thermal_detail["component_service_feedback"]
    assert feedback["status"] == "converged" and feedback["used_temperature_c"] == {"memory:sram": 45.0}


def test_routed_power_reconciles_at_report_precision():
    from physical.thermal.routed_temperature import parse_output

    report = """\
THERMAL_CLOCK core_clock 2.131605780775203e-9
THERMAL_MODEL INV_X1
THERMAL_DRIVER clk
Annotated 76039 pin activities.
THERMAL_ACTIVITY_BEGIN
unannotated 0
THERMAL_ACTIVITY_END
THERMAL_PARASITICS_BEGIN
Found 0 unannotated drivers.
THERMAL_PARASITICS_END
worst slack min 0.0607371405
THERMAL_POWER_BEGIN
Total 1.0280736722e-02 5.9641115367e-03 7.0229358971e-04 1.6947140917e-02
THERMAL_POWER_END
"""
    power = parse_output(report)
    assert tuple(power[name] for name in ("internal_w", "switching_w", "leakage_w", "total_w")) == (
        1.0280736722e-02, 5.9641115367e-03, 7.0229358971e-04, 1.6947140917e-02)
    with pytest.raises(ValueError, match="power components do not reconcile"):
        parse_output(report.replace("1.6947140917e-02", "1.6957140917e-02"))
