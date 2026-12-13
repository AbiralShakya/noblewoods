"""Named attachments and the leakage fixed point for characterized components."""

from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from noblewoods import thermal_characterization
from noblewoods._resources import resource_path
from noblewoods.run import load_hw
from noblewoods.thermal import PackageThermal, select_operating_point
from noblewoods.thermal_characterization import LOGIC_ENERGY_STATUS, clock_checks, point_at, sram_organization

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
    assert result["status"] == "within modeled junction limit"
    assert result["leakage_feedback"]["status"] == "converged"
    assert result["leakage_w_per_rank"] == pytest.approx({"static:compute:mxu": 2, "static:memory:sram": 2}, rel=2e-4)
    assert result["power_map_power_w_per_package"] == pytest.approx(5, rel=2e-4)
    sampled = result["component_characterization"]
    assert sampled["compute:mxu"]["temperature_c"] == pytest.approx(50, abs=0.02)
    assert sampled["compute:mxu"]["clock_period_s"] == pytest.approx(2e-9, rel=1e-4, abs=0)
    assert sampled["memory:sram"]["read_delay_ns"] == pytest.approx(2, rel=1e-4)
    assert sampled["memory:sram"]["write_pj"] == pytest.approx(6, rel=1e-4)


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


def test_declining_leakage_is_rejected_with_its_field(trusted_characterized_package):
    rows = [dict(row) for row in SRAM["points"]]
    rows[1]["leakage_w"] = 0.5
    trusted_characterized_package.with_name("macro.json").write_text(json.dumps({**SRAM, "points": rows}))
    with pytest.raises(ValueError, match=r"hardware\.thermal\.characterization\.memory:sram\.file: leakage must increase"):
        load_hw(trusted_characterized_package)


def test_routed_table_must_have_a_passing_nominal_comparison(characterized_package):
    characterized_package.with_name("block.json").write_text(json.dumps({**LOGIC, "qualification": {"passed": False}}))
    with pytest.raises(ValueError, match="passing nominal Liberty qualification"):
        load_hw(characterized_package)


@pytest.mark.parametrize(("change", "diagnostic"), [
    ({"top": "other_array"}, "matching installed routed implementation"),
    ({"inputs_sha256": {"netlist": "a" * 64, "vcd": "c" * 64}}, "activity_sha256"),
    ({"qualification": {**LOGIC["qualification"], "voltage": 0.7}}, "fixed nominal supply"),
])
def test_routed_table_must_match_the_installed_block(characterized_package, change, diagnostic):
    characterized_package.with_name("block.json").write_text(json.dumps({**LOGIC, **change}))
    with pytest.raises(ValueError, match=diagnostic):
        load_hw(characterized_package)


def test_sram_reprices_accesses_before_committing_the_schedule(trusted_characterized_package, monkeypatch):
    import noblewoods.evaluate as evaluator
    from noblewoods.backends import hotspot, openram
    from noblewoods.cli import _print_thermal_constraints
    from noblewoods.design import _constraints
    from noblewoods.run import ModelSource
    from noblewoods.thermal_wafer import WaferThermal

    hw = load_hw(trusted_characterized_package)
    baseline = next(level for level in hw.memory if level.name == "sram")
    macro = openram.macro(**sram_organization())
    invocations = []

    def price(hardware, _, **options):
        tier = next(level for level in hardware.memory if level.name == "sram")
        invocations.append((tier, hardware.unit("mxu")))
        return SimpleNamespace(feasible=True, warnings=[], thermal_detail={
            "component_characterization": {"memory:sram": {"temperature_c": 62.5}, "compute:mxu": {"temperature_c": 62.5}},
        })

    with monkeypatch.context() as patch:
        patch.setattr(evaluator, "_evaluate", price)
        result = evaluator.evaluate(hw, object())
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
    point = detail["component_characterization"]["compute:mxu"]
    assert "internal_w" not in point and "switching_w" not in point
    assert point["nominal_timing"]["errors"]["delay"]["max_absolute_error_s"] == pytest.approx(0.5e-12)
    assert clock_checks({"compute:mxu": point}, {"compute:mxu": 0.6})["compute:mxu"]["exceeded"]
    detail.update(limiting="logic", ambient_c=40, operating_clock_factor=1, default_assumptions={})
    console = StringIO()
    _print_thermal_constraints({"thermal": detail}, file=console)
    assert LOGIC_ENERGY_STATUS in console.getvalue()
    assert "delay 0.5 ps (2 points)" in console.getvalue()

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

    wafer = load_hw("fabric_wafer_sram")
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
    for exclusions in ((), ("thermal",)):
        report = evaluator.evaluate(wafer, workload, mapper="analytic", exclude_terms=exclusions)
        constraints = _constraints(report)
        detail = json.loads(json.dumps(constraints))["thermal"]
        if exclusions:
            assert detail["status"] == "counterfactual: thermal excluded"
        else:
            assert "reticle_temperature_upper_c" in detail
        assert detail["logic_energy_status"] == LOGIC_ENERGY_STATUS
        assert LOGIC_ENERGY_STATUS in evaluator.format_report(report)
        console = StringIO()
        _print_thermal_constraints(constraints, file=console)
        assert LOGIC_ENERGY_STATUS in console.getvalue()


def test_measured_period_limits_the_selected_clock():
    def assess(_, factor):
        rows = clock_checks({"memory:sram": {"period_bound_s": 3e-9}}, {"memory:sram": 0.5 * factor})
        exceeded = rows["memory:sram"]["exceeded"]
        return {"status": "characterized clock limit" if exceeded else "within modeled junction limit",
                "board_limit_exceeded": False}

    factor, span, found = select_operating_point(lambda f: 1 / f, assess, 1, floor=None, policy="throttle")
    assert (factor, span) == (0.5, 2)
    assert found["status"] == "within modeled junction limit"
