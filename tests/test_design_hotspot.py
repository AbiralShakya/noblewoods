"""Thermal package geometry, ledger, and operating-point checks."""
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest

from vlsr.backends import hotspot
from vlsr.cli import main
from vlsr.design import _hardware, _load_design_hardware, evaluate_config
from vlsr.spec import load_yaml
from vlsr.thermal import _MESH_SCREEN_C, PackageThermal
from vlsr.thermal_leakage import at_temperature, balance, normalized_upper_curve, sram_curve

pytestmark = pytest.mark.usefixtures("hotspot_default")


ROOT = Path(__file__).resolve().parents[1]
CAUSAL_ATTENTION = ROOT / "examples/design/causal_attention.yaml"


@pytest.fixture
def single_hbm_package_attention():
    config = load_yaml(CAUSAL_ATTENTION)
    config["workload"]["model"] = str(CAUSAL_ATTENTION.with_suffix(".json"))
    # The stock logic die, its two HBM stacks and the power-producing workload
    # fit on one package. Idle packages have separate occupancy witnesses.
    # The preset leaves HBM array energy and standby unresolved; the fixture asserts synthetic rails.
    config["hardware"] = _scoped({"extends": "fabric_hbm", "system": {"packages": 1, "between": None}})
    return config


@pytest.fixture
def hotspot_selected(monkeypatch):
    """Select the HotSpot default as an installed host does, for tests that stub or never reach the solver."""
    from vlsr import backends

    monkeypatch.setattr(backends, "hotspot_installed", lambda: True)


def _scoped(hardware, *, network=False):
    """``hardware`` with the scoped test inputs the fabric presets leave unresolved: synthetic HBM
    array rails and, for a design with a package network, 40GBASE-KR4 installed port standby."""
    from conftest import SYNTHETIC_LINK_STANDBY_W_PER_LANE
    from priced_inputs import priced

    hardware = priced(hardware)
    if network:
        hardware["asserted"]["links.fabric_between.leakage_w_per_lane"] = {
            "scope": "links.fabric_between", "value": SYNTHETIC_LINK_STANDBY_W_PER_LANE,
            "source": "Synthetic scale-out port standby for package heat tests."}
    return hardware


def _bonded_dram_inputs():
    """Synthetic bonded DRAM array circuit and standby for designs whose preset leaves them unresolved."""
    from conftest import SYNTHETIC_LINK_STANDBY_W_PER_LANE
    from test_dram_energy_paths import _reference_dram_circuit

    circuit = _reference_dram_circuit()
    circuit["rails_v"] = {"VDDC": 1.1, "VDDQ": 1.1, "VDDQL": 0.4, "VPP": 1.8}
    circuit["refresh"]["all_bank"]["rows_per_bank"] = 1
    asserted = {"memory.dram.dram_circuit": {
        "scope": "memory.dram", "value": circuit, "source": "Synthetic bonded array circuit fixture."}}
    for link in ("dram_attachment", "fabric_between"):
        asserted[f"links.{link}.leakage_w_per_lane"] = {
            "scope": f"links.{link}", "value": SYNTHETIC_LINK_STANDBY_W_PER_LANE,
            "source": "Synthetic link standby for package heat tests."}
    return asserted


def _package(ref):
    hw = _load_design_hardware(_hardware(ref, ROOT))
    return PackageThermal(hw, link_die_fraction=hw.meta["thermal_attribution"]["link_die_fraction"])


@pytest.mark.parametrize(("preset", "memory", "placement"), [
    ("fabric_edge", "lpddr", "board"),
    ("fabric_hbm", "hbm", "interposer"),
    ("fabric_direct_dram", "dram", "bonded"),
])
def test_compiled_placement_reaches_hotspot_junctions(preset, memory, placement):
    from vlsr.presets import HW_DIR
    from vlsr.thermal_stack import explicit_package_plates

    thermal = _package(preset)
    stack, blocks, ranks = thermal.geometry
    fabric = thermal.hw.meta["fabric"]
    logic, = (die for die in fabric["dies"] if die["role"] == "logic")
    assert ranks == 1
    assert sum(block["area_mm2"] for block in blocks.values()
               if block["die"] == logic["name"]) == pytest.approx(logic["area_mm2"])

    powered = [(index, region) for index, layer in enumerate(stack.layers)
               for region in layer.regions if region.power]
    logic_regions = [(index, region) for index, region in powered if blocks[region.power]["die"] == logic["name"]]
    logic_planes = {index for index, _ in logic_regions}
    side_m = math.sqrt(logic["area_mm2"]) / 1000
    # Lateral stacks land on the logic die's south and north shorelines at their declared
    # outline and route length, so the logic die starts above the southern stacks.
    tier_detail = fabric["memory"][memory]
    lateral = placement == "interposer"
    outline_w, outline_h = (mm / 1000 for mm in tier_detail["device_outline_mm"]) if lateral else (0, 0)
    route_m = tier_detail["route_mm"] / 1000 if lateral else 0
    y0 = route_m + outline_h if lateral else 0
    assert (min(region.x_m for _, region in logic_regions), min(region.y_m for _, region in logic_regions),
            max(region.x_m + region.w_m for _, region in logic_regions),
            max(region.y_m + region.h_m for _, region in logic_regions)) == pytest.approx((0, y0, side_m, y0 + side_m))
    memory_input = f"memory:{memory}"
    memory_blocks = {key for key, block in blocks.items()
                     if memory_input in block["inputs"] or f"base:{memory_input}" in block["inputs"]}
    if placement == "board":
        assert not memory_blocks
        assert stack.layers[0].name != "interposer"
        assert (stack.width_m, stack.height_m) == pytest.approx((side_m, side_m))
    elif placement == "interposer":
        assert stack.layers[0].name == "interposer"
        bases = [(index, region) for index, region in powered
                 if region.power in memory_blocks and blocks[region.power]["die"].endswith("/base")]
        assert {index for index, _ in bases} == logic_planes
        count = tier_detail["instances"]
        tier = next(tier for tier in thermal.hw.memory if tier.name == memory)
        assert outline_w * outline_h * count * 1e6 == pytest.approx(tier.area_mm2)
        clearance = fabric["layout_clearance_mm"] / 1000
        assert len(bases) == count
        # The first half of the stacks sit on the south shoreline and the rest on the north,
        # each row centered on the logic die with the package clearance between stacks.
        rows = {0: (count + 1) // 2, y0 + side_m + route_m: count // 2}
        for y, columns in rows.items():
            row = sorted((region for _, region in bases if region.y_m == pytest.approx(y)), key=lambda r: r.x_m)
            assert len(row) == columns
            span = columns * outline_w + (columns - 1) * clearance
            for ordinal, region in enumerate(row):
                assert (region.x_m, region.w_m, region.h_m) == pytest.approx(
                    ((side_m - span) / 2 + ordinal * (outline_w + clearance), outline_w, outline_h))
        assert (stack.width_m, stack.height_m) == pytest.approx((max(side_m, outline_w),
                                                               side_m + 2 * (route_m + outline_h)))
        assert max(index for index, region in powered if region.power in memory_blocks) > max(logic_planes)
    else:
        assert stack.layers[0].name != "interposer"
        assert memory_blocks
        assert (stack.width_m, stack.height_m) == pytest.approx((side_m, side_m))
        for index, region in powered:
            if region.power in memory_blocks:
                # One bonded device without a declared outline spans the host width from its origin.
                tier = next(tier for tier in thermal.hw.memory if tier.name == memory)
                assert index > max(logic_planes)
                assert (region.x_m, region.y_m, region.w_m, region.h_m) == pytest.approx(
                    (0, 0, side_m, tier.area_mm2 / 1e6 / side_m))

    # Unit input powers trace both placement destinations without depending on a workload's idle policy.
    on, off = thermal.place({"compute:mxu": 1.0, memory_input: 1.0})
    assert math.fsum(off.values()) == (1.0 if placement == "board" else 0.0)
    assert math.fsum(on.values()) + math.fsum(off.values()) == pytest.approx(2.0)
    if not hotspot.available():
        pytest.skip("HotSpot executable is required for the junction solve; the placement checks above ran")
    result = thermal.solve(on)
    plate_stack, _ = explicit_package_plates(stack)
    assert result["grid"] == result["source"]["grid"] == [plate_stack.grid_rows, plate_stack.grid_cols]
    assert result["grid"] == ([32, 32] if placement == "interposer" else [16, 16])
    assert result["tj_c"].keys() == result["tj_max_c"].keys() == {block["die"] for block in blocks.values()}
    stock_limit = load_yaml(HW_DIR.parent / "fabric" / "thermal.yaml")["defaults"]["tj_limit_c"]["value"]
    assert result["tj_max_c"] == dict.fromkeys(result["tj_c"], stock_limit)
    for die, temperature in result["tj_c"].items():
        assert result["ambient_c"] < temperature < result["tj_max_c"][die]
    assert result["margin_c"] == min(result["tj_max_c"][die] - temperature
                                     for die, temperature in result["tj_c"].items())


def test_separate_carrier_and_hbm_instances_conserve_power():
    thermal = _package("fabric_hbm_hybrid_cache")
    stack, blocks, ranks = thermal.geometry
    assert ranks == 1
    levels = thermal.hw.meta["fabric"]["memory"]
    hbm = next(row for row in levels if thermal.hw.meta["fabric"]["memory"][row]["instances"] == 2)
    # 2d16019c: an HBM stack uses its device count, 12 dice for hbm3_12high (JESD238A), not the 8-slice default.
    assert sum(f"memory:{hbm}" in row["inputs"] for row in blocks.values()) == 2 * 12
    carrier = next(die for die in thermal.hw.meta["fabric"]["dies"] if die["role"] == "io")
    assert sum(row["area_mm2"] for row in blocks.values() if row["die"] == carrier["name"]) == pytest.approx(carrier["area_mm2"])
    power = {f"memory:{hbm}": 8.0, "link:carrier_bond": 6.0, f"compute:{thermal.hw.compute[0].name}": 5.0}
    on, off = thermal.place(power)
    assert sum(on.values()) + sum(off.values()) == pytest.approx(sum(power.values()))
    rendered = hotspot.render_inputs(stack, on)["power.ptrace"].splitlines()[1]
    assert sum(map(float, rendered.split())) == pytest.approx(sum(on.values()), rel=1e-8)
    with pytest.raises(hotspot.StackError, match="no physical destination"):
        thermal.place({"unowned": 1.0})


def test_installed_idle_rank_still_heats_the_package():
    compiled = _package("fabric_hbm_in_package")
    thermal = PackageThermal(compiled.hw, active_ranks=1)
    unit = f"compute:{thermal.hw.compute[0].name}"
    on, off = thermal.place({unit: 5.0, f"static:{unit}": 2.0})
    _, blocks, _ = thermal.geometry
    watts = {rank: sum(on[key] for key, block in blocks.items() if block["rank"] == rank) for rank in (0, 1)}
    assert watts == pytest.approx({0: 7.0, 1: 2.0})
    assert not off


def test_zero_asserted_clock_energy_has_no_active_or_idle_heat():
    from vlsr.thermal_characterization import internal_energy_sweep, logic_at_temperature

    package = _package({"extends": "fabric_hbm_in_package", "asserted": {"compute.mxu.clock_pj_per_cycle": {
        "value": 0, "source": "Zero clock energy for the thermal boundary test", "scope": "compute.mxu"}}})
    _, curve = internal_energy_sweep()
    hw, _ = logic_at_temperature(package.hw, {"idle:vpu": 75.0}, curve)
    thermal = PackageThermal(hw, active_ranks=1)
    assert hw.meta["_compute_powered_idle_reference_w"]["mxu"] == 0
    component = "static:clock:mxu"
    on, off = thermal.place({component: 0.0})
    assert math.fsum(on.values()) == 0 and not off
    assert thermal.inactive_clock_power(component, 0.0) == 0


def test_untyped_vector_energy_bounds_routed_plain_arithmetic():
    from vlsr.backends.builtin import Roofline
    from vlsr.ir import Op
    from vlsr.thermal_characterization import internal_energy_sweep, logic_at_temperature

    hw = _package("fabric_direct_dram").hw
    _, curve = internal_energy_sweep()
    backend = Roofline()
    work = Op("arithmetic", "vector", "prefill", 32, "fp32", ())
    for temperature, _ in curve:
        priced, _ = logic_at_temperature(hw, {"logic:vpu": temperature}, curve)
        vector = priced.unit("vpu")
        untyped = backend.vector_op_cost(work, vector, priced, {}).energy_j
        assert untyped == pytest.approx(work.flops * vector.energy_pj_per_flop * 1e-12, rel=1e-12, abs=0)
        for instruction, flops in (("add", 1), ("mul", 1), ("reduce", 1), ("fma", 2)):
            typed = replace(work, vector_ops={instruction: work.flops / flops})
            energy = backend.vector_op_cost(typed, vector, priced, {}).energy_j
            expected = work.flops / flops * vector.energy_pj_per_vector_op[instruction] * 1e-12
            assert energy == pytest.approx(expected, rel=1e-12, abs=0)
            assert untyped >= energy * (1 - 1e-12)


def test_placed_logic_energy_weights_the_characterized_ratios(hotspot_selected):
    from types import SimpleNamespace

    from vlsr.thermal_characterization import internal_energy_sweep, logic_temperatures, price_at_temperature

    hw = _package("fabric_direct_dram").hw
    target = "compute:mxu"
    sites = {target: {0: {"near": 1.0, "far": 1.0}}}
    samples = {}
    temperatures = {"near": 25.0, "far": 75.0}
    activity = {target: {target: 1.0}}
    mean = logic_temperatures(hw, sites, temperatures, 1, activity=activity, samples_by_component=samples)
    assert mean[target] == 50.0
    _, curve = internal_energy_sweep()
    at_25, at_50, at_75 = (dict(curve)[t] for t in (25, 50, 75))
    expected = (at_25 + at_75) / 2
    assert expected > at_50
    nominal = hw.unit("mxu").energy_pj_per_mac["bf16"]
    internal = hw.unit("mxu").internal_energy_fraction["energy_pj_per_mac:bf16"] * nominal

    def price(hardware, _options):
        return SimpleNamespace(
            feasible=True, energy=hardware.unit("mxu").energy_pj_per_mac["bf16"], clock_domains={},
            thermal_detail={"logic_temperature_c": mean, "logic_activity_temperature_c": mean,
                            "logic_activity_temperature_samples": samples})

    report = price_at_temperature(hw, {}, price)
    assert report.thermal_detail["component_service_feedback"]["status"] == "converged"
    assert report.thermal_detail["logic_energy"]["internal_energy_ratio"]["mxu"] == pytest.approx(expected)
    assert report.energy == pytest.approx(nominal + internal * (expected - 1))


def test_growing_decode_bounds_fifo_heat_at_its_mixed_endpoint_rate():
    from types import SimpleNamespace

    from vlsr.clock_domains import bridge_component
    from vlsr.serving_thermal import _cold_power_envelope
    from vlsr.thermal_characterization import internal_energy_sweep, logic_at_temperature

    package = _package("fabric_direct_dram")
    pair, bridge = next((pair, bridge) for pair, bridge in package.hw.meta["_clock_bridges"].items()
                        if bridge.internal_fraction_idle)
    component = bridge_component(pair)
    _, curve = internal_energy_sweep()
    hot, ratios = logic_at_temperature(package.hw, {f"logic:{component}": 75.0}, curve)
    hot_bridge = hot.meta["_clock_bridges"][pair]
    # Half of the source edges and all of the equally rated receiver edges remain enabled.
    fraction = (0.5 + 1.0) / 2
    key = f"static:{component}"
    standby = {key: hot_bridge.leakage_w + fraction * hot_bridge.idle_clock_w}
    report = SimpleNamespace(throttle_factor=0.5, thermal_detail={"logic_energy": {"internal_energy_ratio": ratios}},
                             clock_domains={"crossings": [{"component": component, "enabled_clock_factor": fraction}]})
    geometry = (SimpleNamespace(cooling=SimpleNamespace(ambient_c=25.0)),)
    _cold_power_envelope(SimpleNamespace(hw=package.hw, geometry=geometry), [report], standby)
    assert standby[key] == pytest.approx(bridge.leakage_w + fraction * bridge.idle_clock_w)


def test_analytical_clock_tree_keeps_its_declared_energy_in_a_cold_envelope():
    from types import SimpleNamespace

    from vlsr.derivations.clock_tree import charged_members
    from vlsr.serving_thermal import _cold_power_envelope
    from vlsr.thermal_characterization import clock_tree_internal_pj, internal_energy_sweep

    source = _package("fabric_direct_dram").hw
    hw = replace(source, tech="45nm_legacy", meta={"_clock_domains": source.meta["_clock_domains"]})
    assert not clock_tree_internal_pj(hw)
    member = next(row for row in charged_members(hw) if row["member"] == "compute:mxu")
    standby = {f"static:clock_tree:{member['member']}": member["dynamic_w"] + member["leakage_w"]}
    _, curve = internal_energy_sweep()
    geometry = (SimpleNamespace(cooling=SimpleNamespace(ambient_c=curve[0][0] - 1)),)
    report = SimpleNamespace(throttle_factor=1.0, thermal_detail={})
    reference = dict(standby)
    assert _cold_power_envelope(SimpleNamespace(hw=hw, geometry=geometry), [report], standby) == 1.0
    assert standby == reference


@pytest.mark.parametrize(("selected_rate", "require_repricing"), [(0.5, False), (0.5, True), (0.25, True)],
                         ids=["nominal", "reprice-half", "reprice-quarter"])
def test_clock_search_rejects_a_point_with_an_uncharacterized_spatial_temperature(selected_rate, require_repricing):
    from types import SimpleNamespace

    from vlsr.thermal import select_operating_point
    from vlsr.thermal_characterization import check_spatial_energy_range, internal_energy_sweep, price_at_temperature

    hw = _package("fabric_direct_dram").hw
    hw = replace(hw, thermal=replace(hw.thermal, model="hotspot"))
    target = "compute:mxu"
    sweep, curve = internal_energy_sweep()
    low, high = curve[0][0], curve[-1][0]
    nominal_energy = hw.unit("mxu").energy_pj_per_mac["bf16"]
    internal = hw.unit("mxu").internal_energy_fraction["energy_pj_per_mac:bf16"] * nominal_energy
    at_high = nominal_energy + internal * (curve[-1][1] - 1)
    energy_limit = (nominal_energy + at_high) / 2
    tested = []

    def price(hardware, options):
        def assess(_, factor):
            repriced = hardware.unit("mxu").energy_pj_per_mac["bf16"] <= energy_limit
            candidate = selected_rate <= factor < 1 and require_repricing
            temperature = high if candidate else sweep["reference_c"]
            out_of_range = factor == 1 or (selected_rate == 0.25 and factor == 0.5 and repriced)
            per_block = (low, high + 1) if out_of_range else (temperature, temperature)
            over_cap = candidate and not repriced
            tested.append((factor, over_cap, out_of_range))
            return check_spatial_energy_range({
                "status": "within modeled junction limit", "board_limit_exceeded": over_cap,
                "logic_temperature_c": {target: math.fsum(per_block) / 2},
                "logic_activity_temperature_samples": {target: [[(0.5, t) for t in per_block]]},
            })

        _, _, detail = select_operating_point(lambda _: None, assess, None, floor=None, policy="throttle",
                                              pinned=options.get("_clock_trial"))
        return SimpleNamespace(feasible=detail["status"] == "within modeled junction limit",
                               thermal_detail=detail, clock_domains={})

    from vlsr import accuracy
    with accuracy.scope({"clock_search": "halving"}):           # the points of this test are the halvings; what it checks is how rejected ones are repriced
        report = price_at_temperature(hw, {}, price)
    assert report.feasible is True
    assert report.thermal_detail["component_service_feedback"]["status"] == "converged"
    assert report.thermal_detail["clock_domain"]["factor"] == selected_rate
    search = report.thermal_detail["clock_search"]
    assert search["rejected_trial_pricing"].startswith("spatial rejections retained")
    *rejected, selected = search["trials"]
    assert [row["factor"] for row in rejected] == ([1.0] if selected_rate == 0.5 else [1.0, 0.5])
    assert all(row["status"] == "outside component characterization" for row in rejected)
    assert all(row["spatial_energy_out_of_range"] is True for row in rejected)
    assert selected["status"] == "within modeled junction limit" and selected["board_limit_exceeded"] is False
    if require_repricing:
        assert (selected_rate, True, False) in tested and (selected_rate / 2, False, False) in tested


def test_floorplan_outline_and_device_positions_change_map():
    def plan(file):
        return _package({"extends": "fabric_hbm", "floorplan": f"examples/floorplans/{file}.yaml"})

    first, second = plan("hbm"), plan("hbm_poor")
    stack, _, _ = first.geometry
    assert stack.width_m * 1000 == pytest.approx(810 / 13)
    assert stack.height_m * 1000 == pytest.approx(26)
    assert hotspot.render_inputs(stack, dict.fromkeys(stack.power_keys(), 0.0)) != hotspot.render_inputs(
        second.geometry[0], dict.fromkeys(second.geometry[0].power_keys(), 0.0))


def test_fixed_point_uses_reference_once_and_distinguishes_domain_limits():
    curve, _ = sram_curve()
    reference = 50.0
    assert (curve[0][0], curve[-1][0]) == (25.0, 85.0)
    assert at_temperature(sram_curve(65.0)[0], 65.0) == 1.0
    point = next(watts for temperature, watts in curve if temperature == reference)

    calls = []

    def solve(power):
        calls.append(power)
        return {"power_on_stack_w": power, "block_temperature_c": {"memory": 30 + power["memory"]}}

    terms = [("static:memory:a", "memory", 2.0, reference, curve)]
    result, leakage, details = balance(solve, {"memory": 10.0}, terms)
    assert details["status"] == "converged"
    assert details["solve_evaluations"] == len(calls)
    assert details["solve_evaluations"] + details["bracket_reuses"] == 2 * details["iterations"]
    t = result["block_temperature_c"]["memory"]
    assert leakage["static:memory:a"] == pytest.approx(2 * at_temperature(curve, t) / point, rel=1e-4)
    assert at_temperature(curve, reference) == pytest.approx(point)
    _, _, outside = balance(solve, {"memory": curve[-1][0]}, terms)
    assert outside["status"] == "outside leakage characterization"


def test_normalized_sram_envelope_bounds_each_corner_at_and_between_samples():
    typical = ((25.0, 1.0), (50.0, 2.0), (85.0, 8.0))
    higher_static = ((25.0, 6.0), (50.0, 8.0), (85.0, 16.0))
    bound = normalized_upper_curve([typical, higher_static], 50.0)
    assert bound == ((25.0, 0.75), (50.0, 1.0), (85.0, 4.0))
    for temperature in (25.0, 44.0, 50.0, 67.0, 85.0):
        for corner in (typical, higher_static):
            assert at_temperature(bound, temperature) + 1e-12 >= at_temperature(corner, temperature) / at_temperature(corner, 50.0)
    with pytest.raises(ValueError, match="outside the characterized leakage range"):
        at_temperature(bound, 85.1)


def test_leakage_bracket_handles_an_interior_minimum():
    curve = ((25.0, 2.0), (50.0, 1.0), (85.0, 4.0))
    terms = [("sram", "junction", 2.0, 50.0, curve)]
    inputs = []

    def solve(power):
        inputs.append(power["junction"])
        return {"power_on_stack_w": power, "block_temperature_c": {"junction": 47 + power["junction"]}}

    result, watts, feedback = balance(solve, {"junction": 1.0}, terms)
    assert inputs[:2] == [3.0, 9.0]
    assert feedback["status"] == "converged"
    assert result["block_temperature_c"]["junction"] == pytest.approx(50.0, abs=0.001)
    assert watts["sram"] == pytest.approx(2.0, abs=0.001)


def test_feedback_distinguishes_stable_equilibrium_from_a_no_root_control():
    inlet, resistance, alpha = 25.0, 2.0, 0.07
    curve = ((inlet, 1.0), (60.0, math.exp(alpha * (60.0 - inlet))))
    terms = [("static", "junction", 1.0, inlet, curve)]

    def solve(power):
        return {"power_on_stack_w": power,
                "block_temperature_c": {"junction": inlet + resistance * power["junction"]}}

    def residual(t, fixed):
        return inlet + resistance * (fixed + math.exp(alpha * (t - inlet))) - t

    minimum_at = inlet + math.log(1 / (resistance * alpha)) / alpha
    state, _, stable = balance(solve, {"junction": 2.0}, terms)
    equilibrium = state["block_temperature_c"]["junction"]
    assert stable["status"] == "converged"
    assert abs(residual(equilibrium, 2.0)) < 0.001
    assert equilibrium < minimum_at  # The local feedback gain is below unity.

    assert residual(minimum_at, 10.0) > 0  # The global convex minimum has no root.
    _, _, unqualified = balance(solve, {"junction": 10.0}, terms)
    assert unqualified["status"] == "outside leakage characterization"


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_hotspot_default_reconciles_final_energy(single_hbm_package_attention):
    result = evaluate_config(single_hbm_package_attention)
    detail = result["constraints"]["thermal"]
    assert detail["model"] == "hotspot"
    assert detail["grid"] == [32, 32]
    assert detail["power_map_power_w_per_package"] == pytest.approx(detail["ledger_power_w_per_package"])
    ledger = detail["energy_balance"]
    assert ledger["report_j_per_rank"] == pytest.approx(sum(result["constraints"]["energy_j_per_rank"].values()))
    assert detail["leakage_feedback"]["status"] == "converged"
    assert ledger["report_j_installed"] == pytest.approx(ledger["report_j_per_rank"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_hotspot_default_leaves_low_junction_budget_unqualified(single_hbm_package_attention, tmp_path, capsys):
    # The routed Gemmini and FPnew logic power puts the 32x32 junction estimate at 39.7 C. A 40 C budget lies
    # within the mesh screen of that estimate, so the package is solved again on 64x64.
    single_hbm_package_attention["hardware"]["thermal"] = {"tj_max_c": {"*": 40}}
    design = tmp_path / "design.json"
    design.write_text(json.dumps(single_hbm_package_attention))
    output = tmp_path / "result.json"
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    console = capsys.readouterr()
    assert "Traceback" not in console.out + console.err
    limited = json.loads(output.read_text())
    assert limited["results"]["feasible"] is None
    assert limited["constraints"]["feasible"] is None
    assert not limited["constraints"]["infeasibility_reasons"]
    thermal = limited["constraints"]["thermal"]
    # The 64x64 package solve takes about 133 s of the 180 s assessment budget, so the leakage balance on the
    # refined mesh cannot finish; the design is left unqualified with the reason instead of a solver crash.
    assert thermal["status"] == "qualification budget exhausted", thermal.get("reason")
    # The time budget, not the solver's address-space limit, ends the assessment.
    # The budget is charged in projected solver seconds (deterministic), so the reason names the next solve
    # and the projected time left, never an elapsed-time deadline.
    assert re.fullmatch(r"HotSpot: qualification budget exhausted: the next [\d,]+-cell solve( of \d+ steps)? "
                        r"is projected at \S+ s and \S+ s of projected solver time remain", thermal["reason"]), thermal["reason"]
    assert "address space" not in thermal["reason"]
    first, = thermal["mesh_history"]
    assert first["grid"] == [32, 32] and abs(first["margin_c"]) <= _MESH_SCREEN_C
    assert "Throughput unverified | energy efficiency unverified" in console.out
    assert f"HotSpot thermal   {thermal['status']}" in console.out and thermal["reason"] in console.out

    from vlsr.cli import _print_design_result

    # Exercise the console with a separately established hard constraint failure.
    reason = "package network switch power limit exceeded"
    limited["results"]["feasible"] = limited["constraints"]["feasible"] = False
    limited["constraints"]["infeasibility_reasons"] = [reason]
    _print_design_result(limited)
    mixed = capsys.readouterr()
    assert "vlsr design: infeasible" in mixed.err
    assert reason in mixed.err and thermal["reason"] in mixed.err


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_hotspot_rejects_inlet_above_junction_budget_at_zero_load():
    thermal = _package("fabric_hbm")
    count = thermal.geometry[2]
    hw = thermal.hw
    cooler = PackageThermal(replace(hw, thermal=replace(hw.thermal, ambient_c=90.0)))
    state = cooler.assess({})
    assert state["status"] == "over junction limit"
    assert state["grid"] == [32, 32]
    assert state["margin_c"] == pytest.approx(-5.0, abs=0.02)
    assert state["package_ranks"] == count


def test_inline_null_legacy_density_and_physical_spec_share_the_default(hotspot_selected):
    from vlsr.backends import chosen_backend
    from vlsr.spec import ThermalSpec

    hw = _package("fabric_hbm").hw
    raw = load_yaml(ROOT / "vlsr/presets/hw/fabric_hbm.yaml")
    raw["thermal"]["model"] = None
    for candidate in (_package(raw).hw, _package({"extends": "fabric_hbm", "thermal": {"model": None}}).hw,
                      replace(hw, meta={}, thermal=ThermalSpec())):
        assert chosen_backend(candidate, "thermal", {"thermal": "w_per_mm2"}) == "hotspot"
    # A declared power-density model is the user's choice and selects that backend.
    declared = replace(hw, meta={}, thermal=ThermalSpec(model="w_per_mm2"))
    assert chosen_backend(declared, "thermal") == "w_per_mm2"

    from vlsr.evaluate import evaluate
    from vlsr.run import ModelSource

    workload = ModelSource(str(ROOT / "examples/design/causal_attention.json")).workload(None)
    direct = replace(hw, meta={}, thermal=ThermalSpec())
    result = evaluate(direct, workload, mapper="analytic", exclude_terms=("thermal",))
    assert result.thermal_detail["status"] == "counterfactual: thermal excluded"


def test_lateral_hbm_is_bonded_to_interposer_in_carrier_stack():
    package = _package("fabric_hbm_hybrid_cache")
    stack, blocks, _ = package.geometry
    # Probe the centre of the first HBM base die wherever the floorplan places it beside the logic die.
    base = next(r for layer in stack.layers for r in layer.regions
                if r.keys and blocks[r.keys[0]]["die"] == "hbm/0/base")
    x, y = base.x_m + base.w_m / 2, base.y_m + base.h_m / 2
    attach = stack.layers[1]
    assert attach.name == "interposer_attach"
    assert any(r.material == "oxide" and r.x_m <= x < r.x_m + r.w_m and r.y_m <= y < r.y_m + r.h_m
               for r in attach.regions)
    under_base_um = 0.0
    for layer in stack.layers:
        region = next((r for r in layer.regions if r.x_m <= x < r.x_m + r.w_m and r.y_m <= y < r.y_m + r.h_m), None)
        if region is not None and region.keys:
            assert blocks[region.keys[0]]["die"] == "hbm/0/base"
            assert under_base_um == pytest.approx(package.values["interposer_um"] + package.values["bond_um"]
                                                  + package.values["beol_um"])
            break
        under_base_um += layer.thickness_m * 1e6
    else:
        pytest.fail("HBM has no device plane above its interposer attach")


def test_hybrid_carrier_sits_on_logic_independent_of_lateral_hbm_height():
    package = _package("fabric_hbm_hybrid_cache")
    stack, blocks, _ = package.geometry
    values = package.values
    carrier_plane = (values["interposer_um"] + 2 * values["bond_um"]
                     + values["thinned_die_um"] + values["beol_um"])
    height = 0.0
    for layer in stack.layers:
        keys = {key for region in layer.regions for key in region.keys}
        if any(blocks[key]["die"] == "carrier" for key in keys):
            assert height == pytest.approx(carrier_plane)
            break
        height += layer.thickness_m * 1e6
    else:
        pytest.fail("The carrier has no junction plane")


def test_channel_group_heat_retains_asymmetric_instance_and_xy_placement():
    from vlsr.mappers.base import LevelTraffic
    from vlsr.thermal import memory_instance_shares

    package = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm.yaml"})
    level = next(m for m in package.hw.memory if m.name == "hbm")
    assert memory_instance_shares(level, LevelTraffic(read_bytes=level.channel_interleave_bytes)) == [1.0, 0.0]
    rated = replace(level, channel_interleave_bytes=None)
    org = rated.dram_timing["organization"]
    bytes_per_instance = org["burst_bytes"] * org["pseudochannels_per_instance"]
    access = LevelTraffic(read_bytes=bytes_per_instance, write_bytes=2 * bytes_per_instance)
    assert memory_instance_shares(rated, access) == [1.0, 0.0]
    assert memory_instance_shares(rated, access, read=False) == [0.5, 0.5]
    endpoint = package.endpoint("logic", "phy/hbm/0/channel_group/1")
    on, off = package.place({endpoint: 20.0, "memory:hbm/0": 8.0})
    assert not off
    stack, blocks, _ = package.geometry
    port, = package.targets[endpoint][0]
    assert on[port] == pytest.approx(20.0)
    assert all(on[k] == 0 for k, row in blocks.items() if row["die"].startswith("hbm/1/"))
    assert sum(on[k] for k, row in blocks.items() if row["die"].startswith("hbm/0/")) == pytest.approx(8.0)
    region = next(r for layer in stack.layers for r in layer.regions if port in r.keys)
    # The PHY region keeps the declared 1.35 mm floorplan depth (examples/floorplans/hbm.yaml), not 1.0 mm.
    assert (1000 * region.x_m, 1000 * region.w_m) == pytest.approx((15.0, 1.35))
    shifted = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm_poor.yaml"})
    shifted_port, = shifted.targets[shifted.endpoint("logic", "phy/hbm/0/channel_group/1")][0]
    shifted_region = next(r for layer in shifted.geometry[0].layers for r in layer.regions if shifted_port in r.keys)
    assert (shifted_region.x_m, shifted_region.y_m) != (region.x_m, region.y_m)


def test_hbm_rail_rows_keep_receiver_on_host_and_charge_base_standby():
    package = _package({"extends": "fabric_hbm", "tiers": [{"name": "hbm", "stack_dice": 4}]})
    _, blocks, _ = package.geometry
    standby, _ = package.place({"static:memory:hbm": 16.0})
    base = [key for key, row in blocks.items() if row["die"].endswith("/base")]
    reads, _ = package.place({"receiver:hbm_attachment/0": 4.0})
    writes, _ = package.place({"attachment:hbm_attachment/0": 4.0})
    assert sum(standby[key] for key in base) == pytest.approx(8.0)
    assert sum(reads[key] for key in base) == 0
    assert sum(writes[key] for key in base) == pytest.approx(2.0)
    assert all(sum(power.values()) == pytest.approx(total)
               for power, total in ((standby, 16.0), (reads, 4.0), (writes, 4.0)))
    assert sum(row["die"].startswith("hbm/0/die/") for row in blocks.values()) == 4


def test_hbm_geometry_requires_the_installed_die_count():
    package = _package("fabric_hbm")
    record = package.hw.meta["fabric"]["memory"]["hbm"]
    density = record["device_organization"]["components_per_instance"]
    _, blocks, _ = package.geometry
    assert sum(row["die"].startswith("hbm/0/die/") for row in blocks.values()) == density

    unresolved = _package("fabric_hbm")
    record = unresolved.hw.meta["fabric"]["memory"]["hbm"]
    record.pop("device_organization")
    with pytest.raises(hotspot.StackError, match=r"memory\.hbm: declare the HBM stack die count"):
        _ = unresolved.geometry


@pytest.mark.parametrize("example", ("interposer_25d", "microbump_3d", "hybrid_bond_3d", "chiplets_4x"))
def test_packaging_comparison_hotspot_geometry_uses_authored_hbm_population(example):
    from vlsr.packaging_compare import _design

    path = ROOT / "examples" / "design" / "packaging" / f"{example}.yaml"
    design = _design(path, "decode", "shared")
    hardware = design["hardware"]
    hardware["thermal"] = {**hardware["thermal"], "model": "hotspot"}
    hw = _load_design_hardware(_hardware(hardware, path.parent))
    package = PackageThermal(hw, link_die_fraction=hw.meta["thermal_attribution"]["link_die_fraction"])
    _, blocks, ranks = package.geometry
    installed_per_rank = hw.meta["fabric"]["memory"]["hbm"]["instances"]
    memory_dice = [row["die"] for row in blocks.values() if "/hbm/" in f"/{row['die']}" and
                   "/die/" in row["die"]]
    assert len(memory_dice) == 12 * installed_per_rank * ranks


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_named_cooler_changes_boundary_and_keeps_all_junctions_at_zero_watts(compact_package_mesh):
    package = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm.yaml",
                        "cooling": {"cooler": "air_hotspot_ref_lid80"},
                        "thermal": {"ambient_c": 46.0, "tj_max_c": {"logic": 100, "*": 45}}})
    stack, _, _ = package.geometry
    result = package.assess({})
    assert stack.cooling.name == "air_hotspot_ref_lid80"
    assert result["status"] == "over junction limit"
    assert result["margin_c"] == pytest.approx(-1.0, abs=0.01)
    assert set(result["tj_c"]) == set(result["tj_max_c"])


def test_assumed_boundary_graph_publishes_stage_rate(hotspot_selected):
    from types import SimpleNamespace
    from vlsr.serving import _finish

    hw = _package("fabric_hbm").hw
    pool = SimpleNamespace(hardware=hw, replicas=1)
    stage = {"name": "shared", "pool": "shared", "phase": "decode", "calls_per_request": 2,
             "service_seconds_per_request": 2.0, "energy_j_per_request": 3.0, "active_ranks": 1,
             "feasible": True, "infeasibility_reasons": [],
             "constraints": {"thermal": {"status": "counterfactual: thermal policy ignore"}}}
    result = _finish("sequential", [stage], [], 2, {"shared": pool}, {}, ())
    assert result["results"]["feasible"] is True
    assert result["results"]["tokens_per_s"] is not None
    assert result["results"]["tokens_per_s"] == 1
    assert result["thermal"]["status"] == "assumed package boundary"


def test_installed_heat_includes_partial_and_fully_idle_packages(monkeypatch):
    package = _package("fabric_hbm_in_package")
    package = PackageThermal(replace(package.hw, system=replace(package.hw.system, chips=6)), active_ranks=3)

    def assess(power, active):
        idle = (2 - active) * 2.0
        return {"status": "within modeled junction limit", "margin_c": 50.0 - active,
                "leakage_w_per_rank": {}, "max_active_static_w": 2.0,
                "power_map_power_w_per_package": 7.0 * active + idle,
                "installed_idle_peer_power_w": idle}

    monkeypatch.setattr(package, "_assess_package", assess)
    out = package.assess({})
    assert out["installed_idle_power_w"] == 6.0
    assert out["installed_mapped_power_w"] == 27.0
    assert [row["active_ranks_per_package"] for row in out["package_occupancy"]] == [2, 1, 0]


def test_shared_clock_search_handles_cold_and_outside_curve_as_distinct_points():
    from vlsr.thermal import select_operating_point

    def assess(_, factor):
        return {"status": "outside leakage characterization" if factor > 0.0625 else "within modeled junction limit",
                "board_limit_exceeded": False}

    f, schedule, result = select_operating_point(lambda x: ("schedule", x), assess, ("schedule", 1.0),
                                                floor=None, policy="throttle")
    assert f == 0.0625
    assert schedule == ("schedule", 0.0625)
    assert result["clock_domain"] == {"name": "shared", "factor": f, "binding": ["thermal limit"]}
    f, _, result = select_operating_point(lambda x: (x,), assess, (1.0,), floor=0.25, policy="throttle")
    assert f == 1
    assert result["clock_search_stop"] == "no qualified clock found within search budget"


@pytest.mark.parametrize("missing", [[], ["memory.dram.dram_circuit.standby"]], ids=["covered", "uncovered"])
def test_shared_clock_search_preserves_native_timeout_reason(missing):
    from types import SimpleNamespace

    from vlsr.dram_temperature import CLOCK_BUDGET_EXHAUSTED
    from vlsr.thermal import select_operating_point
    from vlsr.thermal_characterization import internal_energy_sweep, price_at_temperature

    hw = _package("fabric_direct_dram").hw
    sweep, _ = internal_energy_sweep()
    target = "compute:mxu"
    reason = "HotSpot did not finish within the remaining assessment time"

    def assess(_, factor):
        if factor == 1.0:
            return {"status": "within modeled junction limit", "board_limit_exceeded": True,
                    "logic_temperature_c": {target: sweep["reference_c"]},
                    "logic_activity_temperature_c": {target: sweep["reference_c"]}}
        return {"status": CLOCK_BUDGET_EXHAUSTED, "board_limit_exceeded": False,
                "reason": reason, "dram_energy_missing": missing}

    factor, _, result = select_operating_point(lambda x: x, assess, 1.0, floor=None, policy="ignore")
    assert factor == 1.0
    assert result["clock_search_stop"] == "qualification budget exhausted"
    assert result["clock_search"]["tested_factors"] == [1.0, 0.5]
    lower = result["clock_search"]["trials"][-1]
    assert lower["reason"] == reason
    assert "board_power_w_per_rank" not in lower
    assert lower.get("dram_energy_missing", []) == missing

    def price(_hardware, options):
        _, _, detail = select_operating_point(lambda x: x, assess, 1.0, floor=None, policy="ignore",
                                              pinned=options.get("_clock_trial"))
        # The evaluator leaves feasibility unresolved after a native clock search timeout.
        feasible = None if detail.get("clock_search_stop") == CLOCK_BUDGET_EXHAUSTED else True
        return SimpleNamespace(thermal_detail=detail, clock_domains={}, feasible=feasible)

    report = price_at_temperature(hw, {}, price)
    assert report.feasible is None
    repriced = report.thermal_detail
    assert repriced["clock_domain"]["factor"] == 1.0
    assert repriced["clock_search_stop"] == "qualification budget exhausted"
    assert repriced["clock_search"]["tested_factors"] == [1.0, 0.5]
    assert repriced["clock_search"]["trials"][-1] == lower


@pytest.mark.parametrize("missing_factor", [1.0, 0.5, None], ids=["nominal", "lower", "covered"])
def test_shared_clock_search_requires_hot_dram_rail_coverage(missing_factor):
    from vlsr.thermal import select_operating_point

    field = "memory.dram.dram_circuit.standby"
    status = "unqualified DRAM temperature"
    tested = []

    def assess(schedule, factor):
        assert schedule == ("schedule", factor)
        tested.append(factor)
        nominal = factor == 1.0
        return {
            "status": "over junction limit" if nominal else "within modeled junction limit",
            "reason": "junction model",
            "margin_c": -6 if nominal else 8,
            "board_power_w_per_rank": 200 if nominal else 100,
            "board_limit_exceeded": nominal,
            **({"dram_energy_missing": [field]} if factor == missing_factor else {}),
        }

    def run(factor):
        return ("schedule", factor)

    factor, schedule, result = select_operating_point(run, assess, run(1.0), floor=None, policy="throttle")
    assert tested[:2] == ([1.0] if missing_factor == 1.0 else [1.0, 0.5])
    assert result["clock_search"]["tested_factors"] == tested
    if missing_factor is None:                                  # every clock below the rated one passes: the search ends one step under it
        assert 1 - 1 / 128 <= factor < 1 and factor == max(tested[1:])
    else:
        assert len(tested) == 1 + (missing_factor == 0.5) and factor == 1.0
    assert schedule == run(factor)
    assert "clock_search_stop" not in result
    trials = result["clock_search"]["trials"]
    if missing_factor is None:
        assert result["clock_domain"]["binding"] == ["power limit", "thermal limit"]
        assert trials[-1]["margin_c"] == 8
    else:
        assert result["clock_domain"]["binding"] == []
        assert trials[-1] == {"factor": missing_factor, "status": status, "board_limit_exceeded": None,
                              "dram_energy_missing": [field]}
        if missing_factor == 0.5:
            assert trials[0]["board_limit_exceeded"] is True
            assert trials[0]["margin_c"] == -6
            pinned = {"factor": 1.0, "receipts": {}, "unavailable": trials[-1]}
            _, _, repriced = select_operating_point(run, assess, run(1.0), floor=None, policy="throttle",
                                                    pinned=pinned)
            assert repriced["clock_search"]["trials"] == trials
            assert "clock_search_stop" not in repriced


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_bonded_package_clock_search_scales_enabled_watts_and_idle_inventory(tmp_path, compact_package_mesh):
    from vlsr.clock_domains import COMPONENT_PREFIX
    from vlsr.fixed_plan import capture_product
    from vlsr.ir import Access, Op, Tensor, Workload
    from vlsr.run import save_workload
    from vlsr.thermal_characterization import internal_energy_sweep, internal_ratio

    # A compute-bound bf16 score matmul streams its key from the bonded DRAM.
    # The installed matrix and vector banks also draw power while clocked and idle.
    n = 1024
    query, key, scores = (Tensor(name, cls, n * n * 2, "bf16")
                          for name, cls in (("query", "activation"), ("key", "kv_cache"), ("scores", "activation")))
    op = Op("qk", "matmul", "prefill", 2 * n ** 3, "bf16",
            (Access(query, read_bytes=query.bytes), Access(key, read_bytes=key.bytes),
             Access(scores, write_bytes=scores.bytes)), m=n, n=n, k=n)
    model = tmp_path / "scores.json"
    save_workload(Workload("scores", "prefill", 1, n, n, [op]), model)
    # The preset leaves the bonded DRAM array and link standby unresolved; the fixture asserts them.
    config = {"hardware": {"extends": "fabric_direct_dram", "asserted": _bonded_dram_inputs()},
              "workload": {"model": str(model), "precision": dict.fromkeys(
                  ("weights", "activations", "kv_cache", "compute"), "bf16")},
              "placement": [{"class": "kv_cache", "level": "dram"}],
              "options": {"clock_distribution": "charged"}}

    reference = evaluate_config(config, detail=True)
    reference_thermal = reference["constraints"]["thermal"]
    unconstrained, = reference_thermal["clock_search"]["trials"]
    assert unconstrained["factor"] == 1.0 and unconstrained["board_limit_exceeded"] is False
    standby_w = reference_thermal["board_static_w_per_rank"]
    nominal_w = reference_thermal["board_power_w_per_rank"]
    nominal_step = reference["results"]["step_time_s"]
    # Keep the cap above nominal standby and below the draw with workload activity.
    assert 0 < standby_w < nominal_w
    limit_w = config["hardware"]["power_limit_w"] = (standby_w + nominal_w) / 2

    result, plan = capture_product(evaluate_config, config, detail=True)
    constraints = result["constraints"]
    thermal = constraints["thermal"]
    nominal, *rejected, selected = thermal["clock_search"]["trials"]
    assert nominal["factor"] == 1.0
    assert nominal["board_power_w_per_rank"] == pytest.approx(nominal_w)
    assert nominal["board_limit_exceeded"] is True
    # The rejected nominal trial is priced at its own converged temperatures, so apart from the
    # limit verdict its receipt is the unconstrained evaluation's own trial, exactly.
    assert nominal["temperature_status"] == "converged"
    assert {key: value for key, value in nominal.items()
            if key not in ("board_limit_exceeded", "residual_c", "temperature_status")} == {
        key: value for key, value in unconstrained.items() if key != "board_limit_exceeded"}
    assert thermal["clock_search"]["rejected_trial_pricing"] == (
        "each rejected trial priced at its own converged temperatures")
    # Crossings are installed hardware sized from the kernels at the nominal clock: the power limit's
    # clock reduction installs the same lanes as the unconstrained design.
    assert constraints["clock_domains"]["mapped_crossings"] == reference["constraints"]["clock_domains"]["mapped_crossings"]
    assert any("lanes" in row for row in constraints["clock_domains"]["mapped_crossings"].values())
    # The fastest clock under the cap, to 1/128: the ones just above it were assessed at their own temperatures and are over.
    assert all(row["board_limit_exceeded"] is True and row["temperature_status"] == "converged" and row["factor"] > selected["factor"] for row in rejected)
    assert 0.5 < selected["factor"] and rejected[-1]["factor"] - selected["factor"] <= 1 / 128 * (1 + 1e-6)
    assert selected["board_limit_exceeded"] is False
    assert selected["board_power_w_per_rank"] <= limit_w
    assert selected["board_static_w_per_rank"] < standby_w
    evaluation, = plan.evaluations
    assert evaluation.limits["package.power_limit_w"] == pytest.approx(limit_w - selected["board_power_w_per_rank"])
    assert result["results"]["feasible"] is True
    assert constraints["bytes_moved_by_tier"]["dram"] > 0

    step = result["results"]["step_time_s"]
    nominal_op, = reference["report"]["ops"]
    selected_op, = result["report"]["ops"]
    nominal_terms, selected_terms = nominal_op["terms_s"], selected_op["terms_s"]
    compute_terms = ("compute:mxu", "compute:vpu")
    # Array issue and vector accumulation serialize. The exposed command FIFO
    # fills count cycles on their unchanged receivers.
    fill_terms = (
        f"{COMPONENT_PREFIX}compute:mxu ↔ controller:sram (control)",
        f"{COMPONENT_PREFIX}compute:mxu ↔ link:logic_controller_to_bank (descriptor)",
        f"{COMPONENT_PREFIX}controller:dram ↔ link:logic_controller_to_bank (descriptor)",
    )
    for name in compute_terms:
        assert nominal_terms[name] > 0
        assert selected_terms[name] == pytest.approx(nominal_terms[name] / selected["factor"], rel=1e-9)
    for name in (*fill_terms, "memory:dram", "link:dram_attachment"):
        assert nominal_terms[name] > 0
        assert selected_terms[name] == pytest.approx(nominal_terms[name], rel=1e-9, abs=0)
    compute_s = math.fsum(nominal_terms[name] for name in compute_terms)
    fill_s = math.fsum(nominal_terms[name] for name in fill_terms)
    assert nominal_step == pytest.approx(compute_s + fill_s, rel=1e-9)
    assert step == pytest.approx(compute_s / selected["factor"] + fill_s, rel=1e-9)
    standby_terms = ("static", "clock:")
    _, curve = internal_energy_sweep()
    ratio_per_c = max(abs(right - left) / (hi - lo) for (lo, left), (hi, right) in zip(curve, curve[1:]))

    def checked_activity_ratio(heat, key, priced_name):
        ratio = heat["logic_energy"]["internal_energy_ratio"][priced_name]
        activity_samples = heat["logic_activity_temperature_samples"][key]
        solved_ratio = max(math.fsum(weight * internal_ratio(curve, t) for weight, t in group)
                           for group in activity_samples)
        tolerance_c = heat["component_service_feedback"]["tolerance_c"]
        assert ratio == pytest.approx(solved_ratio, rel=0, abs=ratio_per_c * tolerance_c)
        return ratio

    for report, factor in ((reference, unconstrained["factor"]), (result, selected["factor"])):
        logic = report["hardware"]["logic"]
        operating = report["constraints"]
        ledger = operating["energy_j_per_rank"]
        elapsed = report["results"]["step_time_s"]
        heat = operating["thermal"]
        feedback = heat["component_service_feedback"]
        assert feedback["status"] == "converged"
        temperatures = feedback["used_temperature_c"]
        bank_clocks = []
        for unit in ("mxu", "vpu"):
            rated_idle_w = logic["powered_idle_w"][unit]
            share = logic["powered_idle_internal_fraction"][unit]
            assert rated_idle_w > 0 and 0 < share < 1
            site_ratios = [internal_ratio(curve, value) for name, value in temperatures.items()
                           if name.startswith(f"idle:{unit}:site:")]
            assert site_ratios
            ratio = math.fsum(site_ratios) / len(site_ratios)
            clock_w = rated_idle_w * (1 - share + share * ratio) * factor
            clock_j = ledger[f"clock:{unit}"]
            assert clock_j == pytest.approx(clock_w * elapsed)
            bank_clocks.append(clock_j)
        standby_j = math.fsum(j for name, j in ledger.items() if name.startswith(standby_terms))
        activity_j = math.fsum(j for name, j in ledger.items() if not name.startswith(standby_terms))
        assert activity_j > 0
        # At nominal clock, workload activity alone is large relative to
        # standby with the measured bank clock energy removed.
        if factor == unconstrained["factor"]:
            assert activity_j > (standby_j - math.fsum(bank_clocks)) / 2
        # Every score accumulates n products. The routed energy per MAC
        # therefore bounds the active array joules before any weight movement.
        mesh = logic["matrix"]["meshes"]["bf16"]
        mac_ratio = checked_activity_ratio(heat, "compute:mxu", "mxu")
        mac_pj = mesh["energy_pj_per_mac"] + mesh["internal_pj_per_mac"] * (mac_ratio - 1)
        assert ledger["compute:mxu"] >= n ** 3 * mac_pj * 1e-12 * (1 - 1e-9)
        # Only the active package incurs work. The board cap checks that package
        # and the idle packages, whose clock power uses the routed reference.
        active_standby_w = heat["max_active_static_w"]
        idle_w = heat["max_idle_static_w"]
        idle_package, = (row for row in heat["package_occupancy"] if row["active_ranks_per_package"] == 0)
        idle_clock_w = idle_package["idle_bank_clock_w_per_package"]
        assert idle_clock_w == pytest.approx(factor * math.fsum(logic["powered_idle_w"].values()), rel=1e-9)
        assert 0 < idle_clock_w < idle_w
        assert standby_j == pytest.approx(active_standby_w * elapsed)
        assert heat["board_static_w_per_rank"] == pytest.approx(max(active_standby_w, idle_w))
        assert heat["board_power_w_per_rank"] == pytest.approx(max((standby_j + activity_j) / elapsed, idle_w))
    crossings = constraints["clock_domains"]["crossings"]
    fifo = [row for row in crossings if "enabled_dynamic_w" in row]
    assert fifo
    reference_fifo = [row for row in reference["constraints"]["clock_domains"]["crossings"] if "enabled_dynamic_w" in row]
    assert len(reference_fifo) == len(fifo)
    # The two standby clock gates scale with their combined endpoint edge rate.
    # Normalize the internal share to a common host temperature first.
    nominal_ghz, selected_ghz = (
        {name: member["effective_ghz"] for domain in report["constraints"]["clock_domains"]["domains"].values()
         for name, member in domain["members"].items()}
        for report in (reference, result)
    )
    assert selected_ghz["device:dram"] == nominal_ghz["device:dram"]
    assert selected_ghz["link:dram_attachment"] == nominal_ghz["link:dram_attachment"]
    for name in compute_terms:
        assert selected_ghz[name] == pytest.approx(nominal_ghz[name] * selected["factor"], rel=1e-9)

    def at_temperature(row, report):
        component = row.get("component") or COMPONENT_PREFIX + " ↔ ".join(row["endpoints"])
        heat = report["constraints"]["thermal"]
        feedback = heat["component_service_feedback"]
        assert feedback["status"] == "converged"
        ratio = checked_activity_ratio(heat, component, component)
        share = row["idle_clock_internal_fraction"]
        assert 0 < share < 1
        return 1 - share + share * ratio

    frequencies = [{member: clock["effective_ghz"] for domain in point["domains"].values()
                    for member, clock in domain["members"].items()}
                   for point in (constraints["clock_domains"], reference["constraints"]["clock_domains"])]
    for row, at_nominal in zip(fifo, reference_fifo, strict=True):
        assert row["endpoints"] == at_nominal["endpoints"]
        assert at_nominal["enabled_dynamic_w"] > 0
        assert row["idle_clock_internal_fraction"] == at_nominal["idle_clock_internal_fraction"]
        crossing_rate, nominal_rate = (sum(clock[port] for port in row["endpoints"]) for clock in frequencies)
        assert row["enabled_dynamic_w"] / at_temperature(row, result) == pytest.approx(
            at_nominal["enabled_dynamic_w"] / at_temperature(at_nominal, reference) * crossing_rate / nominal_rate)
        assert row["enabled_energy_j_per_rank"] == pytest.approx((row["enabled_dynamic_w"] + row["leakage_w"]) * step)
    occupancy = {row["active_ranks_per_package"]: row for row in thermal["package_occupancy"]}
    assert occupancy[1]["packages"] == 1
    assert occupancy[0]["packages"] == 3
    assert 0 < occupancy[0]["idle_w_per_package"] <= thermal["board_static_w_per_rank"]
    balance = thermal["energy_balance"]
    assert balance["installed_idle_j"] == pytest.approx(3 * occupancy[0]["idle_w_per_package"] * step)
    assert balance["report_j_installed"] == pytest.approx(balance["mapped_stage_j_installed"])

    replay = plan.replay(view="fixed_clock")
    replay_constraints = replay["constraints"]
    replay_thermal = replay_constraints["thermal"]
    assert replay_thermal["clock_search"]["tested_factors"] == [selected["factor"]]
    assert replay_thermal["board_limit_exceeded"] is False
    assert replay["results"]["feasible"] is True
    assert replay["results"]["step_time_s"] == pytest.approx(step)
    assert replay_thermal["board_power_w_per_rank"] == pytest.approx(selected["board_power_w_per_rank"])
    assert replay_thermal["board_static_w_per_rank"] == pytest.approx(selected["board_static_w_per_rank"])
    assert replay_thermal["package_occupancy"] == thermal["package_occupancy"]
    assert replay_thermal["energy_balance"] == pytest.approx(balance)
    replay_clocks = replay_constraints["clock_domains"]
    assert replay_clocks["crossings"] == crossings
    assert (replay_clocks["distribution"]["charged_energy"]
            == constraints["clock_domains"]["distribution"]["charged_energy"])

    from vlsr.thermal_stack import explicit_package_plates

    package = _package(config["hardware"])
    stack, blocks, _ = package.geometry
    plates, _ = explicit_package_plates(stack)
    dram_die = max((die for die in thermal["tj_c"] if die.startswith("dram/")),
                   key=lambda die: reference_thermal["tj_c"][die])

    def native_peak(power, rows, cols):
        direct = hotspot.steady_state(replace(plates, grid_rows=rows, grid_cols=cols), power, keep_grid=True)
        # Enumerate intersecting native grid cells independently of the reported junction reduction.
        dx, dy = plates.width_m / cols, plates.height_m / rows
        return max(temperature
                   for layer, grid in zip(plates.layers, direct["grid_c"])
                   for region in layer.regions if region.power and blocks[region.power]["die"] == dram_die
                   for i, row in enumerate(reversed(grid))
                   for j, temperature in enumerate(row)
                   if min((j + 1) * dx, region.x_m + region.w_m) - max(j * dx, region.x_m) > math.ulp(dx)
                   and min((i + 1) * dy, region.y_m + region.h_m) - max(i * dy, region.y_m) > math.ulp(dy))

    # Measure both operating points on the first refined mesh used near a junction limit.
    # Select a limit between those native results and remove the electrical cap.
    refined = (2 * plates.grid_rows, 2 * plates.grid_cols)
    hot = native_peak(reference_thermal["power_on_stack_w"], *refined)
    cool = native_peak(thermal["power_on_stack_w"], *refined)
    assert cool < hot, (cool, hot)
    junction_limit = (hot + cool) / 2
    config["hardware"] = {"extends": "fabric_direct_dram", "asserted": _bonded_dram_inputs(),
                          "thermal": {"policy": "throttle", "tj_max_c": {dram_die: junction_limit}}}
    junction_result = evaluate_config(config)
    thermal_cap = junction_result["constraints"]["thermal"]
    trials = thermal_cap["clock_search"]["trials"]
    assert "thermal limit" in thermal_cap["clock_domain"]["binding"], (hot, cool, trials)
    assert trials[0]["margin_c"] < 0
    assert junction_result["results"]["feasible"] is True, trials
    assert thermal_cap["status"] == "within modeled junction limit"
    assert thermal_cap["clock_domain"]["factor"] < 1.0
    assert thermal_cap["limiting"] == dram_die
    peak = native_peak(thermal_cap["power_on_stack_w"], *thermal_cap["grid"])
    assert peak == pytest.approx(thermal_cap["tj_c"][dram_die], abs=0.02)
    assert peak <= junction_limit + 0.02


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_cold_board_power_checks_actual_leakage_before_refusing(tmp_path, monkeypatch, capsys, compact_package_mesh):
    import json
    from vlsr.cli import main
    from vlsr.spec import load_yaml

    path = ROOT / "examples/design/causal_attention.yaml"
    config = load_yaml(path)
    config["workload"]["model"] = str(path.with_suffix(".json"))
    config["hardware"] = _scoped({"extends": "fabric_hbm", "thermal": {"ambient_c": 26.0}}, network=True)
    control = evaluate_config(config)["constraints"]["thermal"]["board_power_w_per_rank"]
    config["hardware"]["power_limit_w"] = control + 0.02
    result = evaluate_config(config)
    thermal = result["constraints"]["thermal"]
    assert result["results"]["feasible"] is True
    assert thermal["operating_clock_factor"] == 1.0
    assert thermal["board_power_w_per_rank"] == pytest.approx(control)

    monkeypatch.setattr("vlsr.thermal._MAX_CLOCK_TRIALS", 1)
    config["hardware"]["power_limit_w"] = thermal["board_static_w_per_rank"] - 0.02
    cfg, receipt = tmp_path / "design.json", tmp_path / "result.json"
    cfg.write_text(json.dumps(config))
    assert main(["design", str(cfg), "--offline", "--json-out", str(receipt)]) == 2
    err = capsys.readouterr().err
    assert "operating point unverified after clock search" in err
    assert "no qualified clock found within search budget | shared domain tested x1" in err
    # The cap sits below the temperature-adjusted static power, so static power alone refuses it.
    assert "temperature-adjusted static power is" in err
    assert "board limit at the tested shared clock x1" in err
    trial = json.loads(receipt.read_text())["constraints"]["thermal"]
    assert trial["operating_point_qualification"] == "unverified search"
    assert trial["board_static_w_per_rank"] >= config["hardware"]["power_limit_w"]


def test_zoned_wafer_conserves_edge_gateway_and_remote_heat():
    import io

    from vlsr.cli import _print_thermal_constraints
    from vlsr.thermal_wafer import WaferThermal, compile_zones

    hw = _package("fabric_wafer_sram").hw
    wafer = WaferThermal(hw, active_ranks=hw.system.chips, link_die_fraction=0.75)
    nodes = list(wafer.zones)
    left, right = nodes[:2]
    row = f"stitch:{left}:{right}"
    powers = {row: 6.0, "collective:between": 8.0}
    reticles, remote = wafer.place(powers)
    assert reticles[left][row] == reticles[right][row] == 3.0
    assert reticles[wafer.stitch["gateway"]]["collective:between"] == 6.0
    assert remote == {"collective:between": 2.0}
    wafer.zones = {node: {key: value for key, value in zone.items() if key != "source_tiles_per_reticle"}
                   for node, zone in wafer.zones.items()}
    result = wafer.assess(powers)
    assert result["reticle_temperature_upper_c"] == max(result["reticle_decoupled_temperature_c"].values())
    assert "junction_temperature_upper_c" not in result
    assert "margin_c" not in result
    assert "tj_c" not in result
    assert result["power_map_power_w_per_package"] == 14
    assert "wafer" in result["status"]
    console = io.StringIO()
    _print_thermal_constraints({"thermal": result}, file=console)
    assert "Reticle node upper envelope" in console.getvalue()
    assert "Margin" not in console.getvalue()
    with pytest.raises(ValueError, match="every installed reticle"):
        compile_zones([wafer.zones[left]], wafer.stitch)


def test_mesh_disagreement_cannot_approve_a_near_threshold():
    package = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm.yaml"})
    on, _ = package.place({package.endpoint("logic", "phy/hbm/0/channel_group/1"): 20.0})
    stack, _, _ = package.geometry

    def solve(power, *, stack_override=None):
        grid = (stack_override or stack).grid_rows
        peak = {stack.grid_rows: 48.0, 2 * stack.grid_rows: 51.0, 4 * stack.grid_rows: 54.0}[grid]
        result = {"grid": [grid, grid], "tj_c": {"logic": peak}, "tj_max_c": {"logic": 52.0},
                  "limiting": "logic", "margin_c": 52.0 - peak, "block_temperature_c": {}}
        return {**result, "power_on_stack_w": dict(power)}

    package.solve = solve
    detail = package.assess({package.endpoint("logic", "phy/hbm/0/channel_group/1"): 20.0})
    assert sum(on.values()) == 20.0
    assert detail["status"] == "mesh-sensitive junction limit"
    assert len(detail["mesh"]["history"]) == 3
    assert detail["margin_c"] == -2.0


def test_generated_solver_resolves_physical_plates_and_preserves_source_coordinates():
    from vlsr.thermal_stack import explicit_package_plates

    package = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm.yaml"})
    original, blocks, _ = package.geometry
    stack, (x_offset, y_offset) = explicit_package_plates(original)
    assert stack.width_m == stack.height_m == original.cooling.sink_side_m
    assert stack.layers[-2].thickness_m == original.cooling.spreader_thickness_m
    assert stack.layers[-1].thickness_m == original.cooling.sink_thickness_m
    assert stack.cooling.r_convec_k_per_w == original.cooling.r_convec_k_per_w
    assert stack.cooling.sink_thickness_m < stack.layers[-1].thickness_m
    for before, after in zip(original.layers, stack.layers):
        shifted = {key: r for r in after.regions for key in r.keys}
        for region in before.regions:
            for key in region.keys:
                assert shifted[key].x_m - x_offset == pytest.approx(region.x_m)
                assert shifted[key].y_m - y_offset == pytest.approx(region.y_m)
                assert shifted[key].area_m2 == region.area_m2
    assert set(stack.power_keys()) == set(blocks)


def test_hbm_rail_envelope_refines_even_when_nominal_margin_is_large():
    package = _package("fabric_hbm")
    stack, _, _ = package.geometry

    def solve(power, *, stack_override=None):
        grid = (stack_override or stack).grid_rows
        peak = 40.0 if sum(power.values()) < 20.0 else {1: 84.0, 2: 86.0, 4: 87.0}[grid / stack.grid_rows]
        result = {"grid": [grid, grid], "tj_c": {"logic": peak}, "tj_max_c": {"logic": 85.0},
                  "limiting": "logic", "margin_c": 85.0 - peak, "block_temperature_c": {}}
        return {**result, "power_on_stack_w": dict(power)}

    package.solve = solve
    detail = package.assess({"static:memory:hbm": 16.0})
    assert detail["power_map_power_w_per_package"] == pytest.approx(16.0)
    assert detail["margin_c"] == 45.0
    assert detail["hbm_rail_envelope"]["margin_c"] == -2.0
    assert detail["hbm_rail_envelope"]["grid"] == [4 * stack.grid_rows] * 2
    assert detail["status"] == "unqualified DRAM rail allocation"


def test_coupled_sensitivity_reports_each_declared_perturbation_and_budget():
    import io

    from vlsr.cli import _print_thermal_constraints

    package = _package("fabric_hbm")
    result = {"status": "within modeled junction limit", "margin_c": 40.0, "limiting": "logic", "ambient_c": 35.0,
              "operating_clock_factor": 1.0, "leakage_feedback": {"status": "converged"},
              "power_on_stack_w": {"logic": 4.0}, "power_off_stack_w": {}}
    air_k = 0.02623
    assert package.geometry[0].materials["fill"].k_w_per_mk == air_k

    def replay(model):
        if model.values["material.fill"] != air_k:
            stack = model.geometry[0]
            assert stack.materials["fill"].k_w_per_mk == pytest.approx(air_k * 1.1)
            assert any(layer.material == "fill" for layer in stack.layers)
        return {"status": "within modeled junction limit", "margin_change_c": 35.0 - model.values["ambient_c"],
                "rate_change_fraction": -0.1, "installed_stage_energy_j": 2e-9}

    assumptions = package.assumptions(result, replay=replay)
    fill = assumptions["thermal.material.fill"]
    assert fill["value"] == air_k
    assert "10.1063/1.555744" in fill["basis"]
    assert fill["sensitivity_cases"][0]["value"] == pytest.approx(air_k * 1.1)
    assert all(len(row["sensitivity_cases"]) == len(row["perturbation_values"]) for row in assumptions.values())
    console = io.StringIO()
    _print_thermal_constraints({"thermal": {**result, "default_assumptions": assumptions}}, file=console)
    assert "Replay 36 | within modeled junction limit | margin -1 C | throughput -10.00% | installed stage energy 2e-09 J" in console.getvalue()
    assert "thermal.material.fill 0.02623 (constant conductivity assumption)" in console.getvalue()
    assert "10.1063/1.555744" in console.getvalue()

    package.budget = hotspot.SolverBudget(0)
    exhausted = package.assumptions(result, replay=lambda model: pytest.fail("replay exceeded the budget"))
    assert all(case["status"] == "qualification budget exhausted"
               for row in exhausted.values() for case in row["sensitivity_cases"])
    assert package.assumptions(result, replay=replay, extended_budget=True) == assumptions


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_generated_air_fill_changes_solved_junction_margin(tmp_path, capsys):
    from vlsr.cli import _print_thermal_constraints, _write_design_json

    package = _package({"extends": "fabric_hbm", "system": {"packages": 1, "between": None}})
    air_k = 0.02623
    assert package.geometry[0].materials["fill"].k_w_per_mk == air_k

    # Excite the generated stack with the same unit heat sources in both solves.
    # The stock HBM preset lacks the device and PHY costs for a workload power map.
    heat = {"compute:mxu": 1.0, "memory:hbm": 1.0}
    on, off = package.place(heat)
    assert not off
    assert math.fsum(on.values()) == pytest.approx(math.fsum(heat.values()))

    def solve_unit_heat(model, power):
        # Seed the linear steady-state solver at ambient. Its native 1 kW
        # response probes retain precision below the 0.01 K grid print step
        # when the junction temperatures are reconstructed at one watt.
        partial_power = dict.fromkeys(power, 0.0)
        result = model.solve(partial_power)
        response, = model.responses.values()
        active = [key for key, watts in power.items() if watts]
        # The physical placement spreads heat over more regions than the
        # solver can build new response fields for in a single request.
        for start in range(0, len(active), response.max_missing):
            for key in active[start:start + response.max_missing]:
                partial_power[key] = power[key]
            result = model.solve(partial_power)
        inputs = result["source"]["superposition"]["unit_power_inputs_sha256"]
        assert inputs.keys() == set(active)
        return result, inputs

    baseline, baseline_inputs = solve_unit_heat(package, on)
    assert baseline["margin_c"] > 0

    def replay(model):
        if model.values["material.fill"] == air_k:
            return {"status": "outside air-fill perturbation test"}
        changed_on, changed_off = model.place(heat)
        assert changed_on == on and changed_off == off
        assert model.geometry[0].materials["fill"].k_w_per_mk == pytest.approx(air_k * 1.1)
        varied, varied_inputs = solve_unit_heat(model, changed_on)
        for key, inputs in baseline_inputs.items():
            assert varied_inputs[key]["power.ptrace"] == inputs["power.ptrace"]
            assert any(varied_inputs[key][name] != digest for name, digest in inputs.items()
                       if name.endswith(".flp"))
        assert varied["margin_c"] > 0
        return {"status": "within modeled junction limit", "margin_c": varied["margin_c"],
                "margin_change_c": varied["margin_c"] - baseline["margin_c"]}

    constraints = {"thermal": {
        **baseline, "status": "within modeled junction limit", "operating_clock_factor": 1.0,
        "leakage_feedback": {"status": "fixed heat input"}, "power_off_stack_w": off,
        "default_assumptions": package.assumptions(baseline, replay=replay),
    }}
    output = tmp_path / "result.json"
    _write_design_json(output, {"constraints": constraints})
    _print_thermal_constraints(constraints)
    thermal = json.loads(output.read_text())["constraints"]["thermal"]
    fill = thermal["default_assumptions"]["thermal.material.fill"]
    assert fill["value"] == air_k
    assert "10.1063/1.555744" in fill["basis"]
    case, = fill["sensitivity_cases"]
    assert case["status"] == "within modeled junction limit", case
    assert case["value"] == pytest.approx(fill["value"] * 1.1)
    change = case["margin_change_c"]
    assert case["margin_c"] == pytest.approx(thermal["margin_c"] + change)
    assert abs(change) > 1e-6
    with capsys.disabled():
        print(f"AIR_GAP_DELTA_C {change:+.9g}")

    console = capsys.readouterr().out.splitlines()
    heading = next(i for i, line in enumerate(console) if line.strip().startswith("thermal.material.fill "))
    assert console[heading].strip() == (
        f"thermal.material.fill {fill['value']:g} ({fill['status']}) {fill['basis']}"
    )
    assert console[heading + 1].strip() == (
        f"Replay {case['value']:g} | {case['status']} | margin {change:+.3g} C"
    )


def test_generic_sensitivity_reuses_the_thermal_budget_and_withholds_unqualified_slopes(monkeypatch):
    from types import SimpleNamespace

    from vlsr.evaluate import sensitivity

    hw = _package("fabric_hbm").hw
    base = SimpleNamespace(feasible=True, tokens_per_s=10.0, tokens_per_j=2.0,
                           summary=lambda: {"tokens_per_j": 2.0})
    budget = hotspot.SolverBudget(60)
    calls = []

    def replay(_, __, **options):
        calls.append(options["_thermal_budget"])
        return replace_status

    replace_status = SimpleNamespace(feasible=False, tokens_per_s=12.0, tokens_per_j=3.0)
    monkeypatch.setattr("vlsr.evaluate.evaluate", replay)
    parameter = "package.power_limit_w"
    result = sensitivity(hw, None, [parameter], _base_report=base, _budget=budget)
    assert calls == [budget, budget]
    assert result[parameter]["note"] == "a perturbed operating point is unqualified"
    assert "tokens_per_s" not in result[parameter]

    calls.clear()
    result = sensitivity(hw, None, [parameter], _base_report=base, _budget=hotspot.SolverBudget(0))
    assert result[parameter]["note"] == "thermal qualification budget exhausted"
    assert not calls



@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_assessment_diagnostics_never_spend_the_assessment_budget(monkeypatch):
    # A diagnostic replay that spends its whole budget leaves the assessment it describes untouched:
    # the assessment charges and reports the same with and without diagnostics.
    from vlsr.evaluate import evaluate
    from vlsr.run import ModelSource
    from vlsr.thermal import _SOLVE_BUDGET_S

    hw = _package("fabric_hbm").hw
    workload = ModelSource(str(ROOT / "examples/design/causal_attention.json")).workload(None)
    handed = []

    def diagnostic(_hw, _workload, params=None, rel=0.1, *, _budget=None, **_options):
        handed.append(_budget)
        _budget.charged_s = _budget.seconds
        return {path: {"note": "diagnostic replay budget spent"} for path in params or ()}

    monkeypatch.setattr("vlsr.evaluate.sensitivity", diagnostic)
    runs = {}
    for diagnostics in (True, False):
        budget = hotspot.SolverBudget(_SOLVE_BUDGET_S)
        report = evaluate(hw, workload, mapper="analytic", assumption_sensitivity=diagnostics,
                          _compute_defaults=diagnostics, _thermal_budget=budget)
        runs[diagnostics] = budget, report
    (budget, report), (alone, bare) = runs[True], runs[False]
    assert handed and all(spent is not None and spent not in (budget, alone) for spent in handed)
    assert len({id(spent) for spent in handed}) == len(handed)
    assert budget.solves == alone.solves > 0
    assert budget.charged_s == alone.charged_s < _SOLVE_BUDGET_S
    # Only the diagnostics differ: default assumptions (thermal ones replayed), the sensitivities and the
    # validation status that summarizes them.
    diagnostic = {"assumptions_used", "default_assumptions", "asserted", "validation_status"}

    def outcome(value):
        if isinstance(value, dict):
            return {key: outcome(item) for key, item in value.items() if key not in diagnostic}
        if isinstance(value, (list, tuple)):
            return [outcome(item) for item in value]
        return value

    for run in (report, bare):
        assert diagnostic & run.summary().keys()
    assert json.dumps(outcome(report.thermal_detail), sort_keys=True, default=str) == json.dumps(
        outcome(bare.thermal_detail), sort_keys=True, default=str)
    assert json.dumps(outcome(report.summary()), sort_keys=True, default=str) == json.dumps(
        outcome(bare.summary()), sort_keys=True, default=str)


def test_invalid_hotspot_install_is_rejected_and_relative_path_is_resolved(tmp_path, monkeypatch):
    import hashlib
    import json

    executable = tmp_path / "bin/hotspot"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\necho intentional failure >&2\nexit 67\n")
    executable.chmod(0o755)
    manifest = tmp_path / "hotspot.json"
    data = {"tool": "reviewer-dummy", "version": "7.0", "tag": "v7.0", "make_flags": "SUPERLU=0",
            "commit": "9f92256f7a45db6057c809e94fcd224ddad9157a",
            "packages": {}, "patches": [{"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                        for path in (ROOT / "third_party/hotspot/patches").glob("*.patch")],
            "binaries": {"hotspot": {"sha256": hashlib.sha256(executable.read_bytes()).hexdigest(), "patched": True}}}
    manifest.write_text(json.dumps(data))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VLSR_HOTSPOT", "bin/hotspot")
    with pytest.raises(hotspot.HotSpotNotInstalled, match="supported build"):
        hotspot.find_binary()
    manifest.write_text(json.dumps({**data, "tool": "HotSpot", "make_flags": "SUPERLU=1"}))
    assert hotspot.find_binary()[0] == executable
    with pytest.raises(hotspot.HotSpotRunError, match="exit 67.*intentional failure"):
        hotspot.run_hotspot({})


def test_guide_references_live_thermal_artifacts():
    guide = (ROOT / "docs/backends/HOTSPOT.md").read_text()
    assert "tier_convergence.json" not in guide
    assert "proposed spec additions" not in guide
    assert "options.exclude_terms" in guide
    assert (ROOT / "data/hotspot/convergence.json").is_file()


def test_unknown_limit_is_reported_before_any_solver_call(monkeypatch):
    package = _package({"extends": "fabric_hbm", "thermal": {"tj_max_c": {"unowned": 85}}})
    monkeypatch.setattr(hotspot, "steady_state", lambda *_args, **_kw: pytest.fail("solver must not run"))
    with pytest.raises(hotspot.StackError, match="thermal.tj_max_c: unknown.*unowned"):
        package.assess({})


def test_budget_exhaustion_has_its_own_unqualified_status(monkeypatch):
    package = _package("fabric_hbm")
    monkeypatch.setattr("vlsr.thermal._MAX_SOLVER_CELLS", 1)
    result = package.assess({})
    assert result["status"] == "qualification budget exhausted"
    assert result["grid_evaluations"] == 0


@pytest.mark.parametrize(("thermal", "durations"), (
    ({"status": "within modeled junction limit", "energy_balance": {"installed_idle_adapter_j": 2.0}}, (1.0,)),
    ({"installed_idle": {"adapter_power_w": 2.0}}, (1.0,)),
    ({"installed_idle": {"adapter_power_w": 2.0}}, (1.0, 2.0)),
))
def test_serving_adapter_heat_already_charged_to_idle_ranks_is_counted_once(thermal, durations):
    from types import SimpleNamespace
    from vlsr.serving import _finish

    hw = _package("fabric_hbm_in_package").hw
    hw = replace(hw, system=replace(hw.system, chips=2), meta={**hw.meta, "serving_adapter_idle_w": {"edge": 2.0}})
    pool = SimpleNamespace(hardware=hw, replicas=1)
    elapsed = sum(durations)
    adapter_j = 2.0 * hw.system.chips * elapsed
    stage = {"name": "call", "pool": "shared", "phase": "decode", "calls_per_request": len(durations),
             "seconds_per_call": durations[0], "service_seconds_per_request": elapsed,
             "energy_j_per_request": adapter_j, "active_ranks": 1,
             "feasible": True, "infeasibility_reasons": [],
             "constraints": {"energy_j_per_rank": {"static:serving_adapter:edge": 2.0}, "thermal": thermal}}
    out = _finish("sequential", [stage], [], 1, {"shared": pool}, {}, ())
    assert out["results"]["energy_j_per_request"] == adapter_j
    assert out["placed_adapter_idle"]["shared"]["in_stage_energy_j_per_request"] == adapter_j
    combined = _finish("sequential", [stage], [], 1, {"shared": pool}, {}, (),
                       adapter_idle_in_stages={"shared": 2.5})
    assert combined["results"]["energy_j_per_request"] == 2 * adapter_j - 2.5
    assert combined["placed_adapter_idle"]["shared"]["in_stage_energy_j_per_request"] == 2.5


def test_electrical_serving_charges_spare_clock_and_adapter_once():
    from types import SimpleNamespace

    from vlsr.evaluate import evaluate
    from vlsr.ir import Op
    from vlsr.serving import _finish
    from test_evaluate_helpers import toy_hw, wl_of

    hw = toy_hw()
    unit = replace(hw.unit("vpu"), clock_pj_per_cycle=2000.0, leakage_w=1.0)
    hw = replace(hw, system=replace(hw.system, chips=2), compute=[hw.unit("mxu"), unit])
    workload = wl_of([Op("sum", "vector", "decode", 256, "fp32", vector_ops={"add": 256})])
    options = {"exclude_terms": ("thermal",)}
    baseline = evaluate(hw, workload, **options)
    hw = replace(hw, meta={**hw.meta, "serving_adapter_idle_w": {"edge": 2.0}})
    report = evaluate(hw, workload, **options)
    seconds = report.step_time_s
    assert seconds == baseline.step_time_s
    spare = report.thermal_detail["installed_idle"]
    assert spare["idle_rank_slots"] == 1
    assert spare["power_w"] == pytest.approx(5.0)
    assert spare["energy_j"] == pytest.approx(5.0 * seconds, rel=1e-12, abs=0)
    stage = {"name": "call", "pool": "shared", "phase": "decode", "calls_per_request": 1.0,
             "service_seconds_per_request": seconds, "energy_j_per_request": report.system_energy_j,
             "active_ranks": report.chips, "feasible": True, "infeasibility_reasons": [],
             "constraints": {"energy_j_per_rank": report.energy_by_component, "thermal": report.thermal_detail}}
    out = _finish("sequential", [stage], [], 1, {"shared": SimpleNamespace(hardware=hw, replicas=1)}, {}, ())
    included = out["placed_adapter_idle"]["shared"]["in_stage_energy_j_per_request"]
    assert included == pytest.approx(4.0 * seconds, rel=1e-12, abs=0)
    assert out["results"]["energy_j_per_request"] == pytest.approx(
        baseline.system_energy_j + 4.0 * seconds, rel=1e-12, abs=0)


def test_reticle_envelope_bounds_a_conductively_coupled_two_node_case():
    from vlsr.thermal_wafer import WaferThermal

    hw = _package("fabric_wafer_sram").hw
    wafer = WaferThermal(hw, active_ranks=hw.system.chips, link_die_fraction=1.0)
    wafer.stitch = {**wafer.stitch, "reticles": wafer.stitch["reticles"][:2]}
    a, b = list(wafer.zones)[:2]
    area = wafer.stitch["area_mm2_per_region"]
    wafer.zones = {a: {"inlet_c": 30.0, "area_resistance_k_mm2_per_w": area, "name": "inlet",
                       "local_rise_bound_k_per_w": 0.5},
                   b: {"inlet_c": 32.0, "area_resistance_k_mm2_per_w": area, "name": "outlet",
                       "local_rise_bound_k_per_w": 0.5}}
    result = wafer.assess({"collective:between": 12.0})
    # With vertical conductances 1 W/K and lateral conductance 1 W/K,
    # the coupled matrix has diagonal 2 and off-diagonal -1.
    temperatures = ((2 * 42 + 32) / 3, (42 + 2 * 32) / 3)
    assert result["reticle_temperature_upper_c"] == 42.0
    assert result["reticle_temperature_upper_c"] >= max(temperatures)
    assert result["junction_temperature_upper_c"] == 48.0
    assert result["status"] == "within modeled junction limit"


def test_stock_wafer_bank_tile_bound_contains_two_coupled_columns():
    from vlsr.thermal_wafer import WaferThermal

    hw = _package("fabric_wafer_sram").hw
    wafer = WaferThermal(hw, active_ranks=1, link_die_fraction=1.0)
    gateway = wafer.stitch["gateway"]
    wafer.stitch = {**wafer.stitch, "compute_banks_per_region": 2,
                    "reticles": [row for row in wafer.stitch["reticles"]
                                 if f"wafer_region_{row['row']}_{row['column']}" == gateway]}
    area = wafer.stitch["area_mm2_per_region"]
    wafer.zones = {gateway: {**wafer.zones[gateway], "inlet_c": 30.0, "area_resistance_k_mm2_per_w": area}}
    result = wafer.assess({"collective:between": 12.0})
    # Temperature rises from inverting [[1.5, -1], [-1, 1.5]] against [12, 0] W.
    measured = (30.0 + 18 / 1.25, 30.0 + 12 / 1.25)
    assert result["reticle_temperature_upper_c"] == 42.0
    assert result["junction_temperature_upper_c"] == 54.0
    assert max(measured) < result["junction_temperature_upper_c"]
    assert result["junction_bound"]["tile_area_mm2"] == area / 2
    assert result["status"] == "within modeled junction limit"


def test_archived_fixture_budget_covers_unlisted_junction_at_zero_power():
    stack = hotspot.load_stack(ROOT / "physical/hotspot/stacks/tile45_3d_sram_on_top.yaml",
                               hotspot.with_cooler("air_hotspot_ref"))
    junctions = [layer.name for layer in stack.layers if layer.junction]
    override = junctions[0]
    stack = replace(stack, cooling=replace(stack.cooling, ambient_c=90.0))
    response = object.__new__(hotspot.LinearResponse)
    response.stack = stack
    response.fields = {}
    power = dict.fromkeys(stack.power_keys(), 0.0)
    assert response.max_power_scale(power, {override: 100.0, "*": 85.0}) == 0.0


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_partial_package_default_charges_installed_idle_to_delivered_efficiency():
    config = load_yaml(CAUSAL_ATTENTION)
    config["workload"]["model"] = str(CAUSAL_ATTENTION.with_suffix(".json"))
    # One interposer still has both active and idle rank placements. A second
    # interposer would exercise a separate, fully idle package boundary.
    config["hardware"] = _scoped({"extends": "fabric_hbm_in_package", "system": {"packages": 1, "between": None}})
    result = evaluate_config(config, detail=True)
    thermal = result["constraints"]["thermal"]
    ledger = thermal["energy_balance"]
    report = result["report"]
    # Two ranks with shoreline HBM landings make a near-square package; its explicit plates set the grid.
    from vlsr.thermal_stack import explicit_package_plates

    plates, _ = explicit_package_plates(_package(config["hardware"]).geometry[0])
    assert thermal["grid"] == [plates.grid_rows, plates.grid_cols]
    assert thermal["active_package_ranks"] == 1 and thermal["package_ranks"] == 2
    occupancy, = thermal["package_occupancy"]
    assert occupancy["packages"] == occupancy["active_ranks_per_package"] == 1
    assert 0 < occupancy["idle_w_per_package"] < occupancy["mapped_w_per_package"]
    assert ledger["installed_idle_j"] > 0
    assert ledger["report_j_installed"] == pytest.approx(ledger["report_j_per_rank"] + ledger["installed_idle_j"])
    assert report["system_energy_j"] == pytest.approx(ledger["report_j_installed"])
    assert "powered installed ranks" in result["comparison_scope"]["energy_boundary"]
    assert "scheduled shared clock" in report["model_status"]["power_limit"]["model"]
    assert report["tokens_per_j"] == pytest.approx(report["tokens_per_step"] / ledger["report_j_installed"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_growing_decode_heat_bound_on_production_mesh():
    from types import SimpleNamespace

    from vlsr.serving_thermal import qualify_growing_decode

    hw = _package("fabric_hbm").hw
    logic = f"compute:{hw.compute[0].name}"
    hbm = f"memory:{next(level.name for level in hw.memory if level.dram_timing)}"
    idle = {f"static:{logic}": 1.0, f"static:{hbm}": 8.0}
    # Separate from the mapper integration test, price two known call traces:
    # 2 W throughout the first call and a 3 W HBM burst during the second.
    traces = (
        (1e-6, [(0, 1e-6, {logic: 2e-6})], idle),
        (2e-6, [(0, 0.5e-6, {hbm: 1.5e-6})], idle),
    )
    reports = [
        SimpleNamespace(seq_len=context, step_time_s=trace[0], chips=1, feasible=True,
                        throttle_factor=1.0, thermal_policy="enforce", metric_coverage={}, options={}, thermal_detail={},
                        power_limit_w=hw.package.power_limit_w, _scheduled_heat=lambda trace=trace: trace)
        for context, trace in enumerate(traces, start=6)
    ]
    pool = SimpleNamespace(hardware=hw)
    result = qualify_growing_decode(pool, reports, 3e-6)
    assert result["status"] == "within modeled junction limit", result
    first, second = result["calls"]
    assert first["end_s"] == second["start_s"] == 1e-6
    assert second["end_s"] == pytest.approx(3e-6)
    assert result["dynamic_j_per_request"] == pytest.approx(3.5e-6)
    assert result["max_call_average_dynamic_w_per_active_rank"] == pytest.approx(2.0)
    assert result["peak_dynamic_w_per_active_rank"] == pytest.approx(3.0)
    assert "leakage over the repeated thermal cycle" in result["request_energy_unavailable_reason"]
    envelope = result["envelope"]
    rail = envelope["hbm_rail_envelope"]
    assert envelope["grid"] == rail["grid"] == [32, 32]
    assert 0 < rail["margin_c"] < envelope["margin_c"]
    assert rail["extra_bounding_w"] > 0
    assert envelope["leakage_temperature_domain_c"][f"static:{logic}"]
    active, standby = envelope["package_occupancy"]
    assert active["active_ranks_per_package"] == 1
    assert standby["active_ranks_per_package"] == 0 and standby["packages"] == 3
    assert standby["idle_w_per_package"] > sum(idle.values())
    assert envelope["installed_idle_power_w"] == pytest.approx(standby["packages"] * standby["idle_w_per_package"])

    step_board = result["board_power_upper_w_per_rank"]
    kernel_board = envelope["max_active_static_w"] + 3.0
    assert step_board < kernel_board
    limit = (step_board + kernel_board) / 2
    pool.hardware = replace(hw, package=replace(hw.package, power_limit_w=limit, power_limit_scope="kernel"))
    for report in reports:
        report.power_limit_w = limit
    refused = qualify_growing_decode(pool, reports, 3e-6)
    assert "board limit" in refused["scope"]
    assert refused["status"] == "unqualified joint schedule"
    assert refused["board_power_upper_w_per_rank"] == pytest.approx(kernel_board)

    del reports[0]._scheduled_heat
    missing = qualify_growing_decode(pool, reports, 3e-6)
    assert missing["status"] == "unqualified joint schedule" and "heat trace" in missing["scope"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_growing_decode_prices_leakage_at_the_request_mean_temperature():
    from types import SimpleNamespace

    from vlsr.serving_thermal import CYCLE_ENERGY_BASIS, qualify_growing_decode
    from vlsr.thermal import assessment_budget

    hw = _package("fabric_hbm").hw
    logic = f"compute:{hw.compute[0].name}"
    hbm = f"memory:{next(level.name for level in hw.memory if level.dram_timing)}"
    idle = {f"static:{logic}": 1.0, f"static:{hbm}": 8.0}
    solver = PackageThermal(hw, active_ranks=1, link_die_fraction=None)

    def solve(power):
        solver.budget = assessment_budget()
        result = solver.assess(power)
        assert result["status"] == "within modeled junction limit", result
        return result["installed_mapped_power_w"]

    def call(context, seconds, dynamic_w, off_map_j):
        # Each call's isolated ledger is its own steady solve plus energy drawn outside the placed map.
        steady = {**idle, **{name: watts for name, watts in dynamic_w.items()}}
        placed_w = solve(steady)
        trace = (seconds, [(0, seconds, {name: watts * seconds for name, watts in dynamic_w.items()})], idle)

        def scheduled():
            return trace

        scheduled.steady_power = lambda: dict(steady)
        return SimpleNamespace(
            seq_len=context, step_time_s=seconds, chips=1, feasible=True, throttle_factor=1.0,
            thermal_policy="enforce", metric_coverage={}, options={}, power_limit_w=hw.package.power_limit_w,
            system_energy_j=placed_w * seconds + off_map_j, _scheduled_heat=scheduled,
            thermal_detail={"installed_mapped_power_w": placed_w, "energy_balance": {"stage_interval_s": seconds}})

    pool = SimpleNamespace(hardware=hw)
    # Identical calls: the mean map is each call's map, so the cycle reproduces the isolated ledger.
    same = [call(6, 1e-6, {logic: 2.0}, 3e-7), call(7, 1e-6, {logic: 2.0}, 3e-7)]
    result = qualify_growing_decode(pool, same, 2e-6)
    assert result["status"] == "within modeled junction limit", result
    assert "request_energy_unavailable_reason" not in result
    energy = result["request_energy"]
    assert energy["basis"] == CYCLE_ENERGY_BASIS and energy["classification"] == "estimate"
    isolated = sum(report.system_energy_j for report in same)
    assert energy["isolated_energy_j"] == pytest.approx(isolated, rel=1e-12)
    assert energy["energy_j_per_request"] == pytest.approx(isolated, rel=1e-6)
    assert energy["leakage_change_j"] == pytest.approx(0.0, abs=1e-6 * isolated)
    assert energy["energy_j_per_request"] <= energy["upper_bound_j"]

    from vlsr.serving_thermal import cycle_request_energy

    unavailable, reason = cycle_request_energy(solver, same, 3e-6, {})
    assert unavailable is None and "request interval" in reason

    # Unequal calls: the off-map energy is kept, the placed heat is solved once at the mean map,
    # and the result lies between the hotter call's and the cooler call's steady leakage pricing.
    mixed = [call(6, 1e-6, {logic: 0.5}, 2e-7), call(7, 3e-6, {logic: 6.0, hbm: 2.0}, 5e-7)]
    result = qualify_growing_decode(pool, mixed, 4e-6)
    energy = result["request_energy"]
    mean = {**idle, logic: (0.5 * 1e-6 + 6.0 * 3e-6) / 4e-6, hbm: 2.0 * 3e-6 / 4e-6}
    cycle_w = solve(mean)
    placed_j = sum(report.thermal_detail["installed_mapped_power_w"] * report.step_time_s for report in mixed)
    assert energy["mean_map_installed_power_w"] == pytest.approx(cycle_w, rel=1e-9)
    assert energy["isolated_placed_heat_j"] == pytest.approx(placed_j, rel=1e-12)
    # These calls were solved on the same installation, so the re-solved isolated heat is the ledger's.
    assert energy["resolved_isolated_heat_j"] == pytest.approx(placed_j, rel=1e-9)
    assert energy["energy_j_per_request"] == pytest.approx(7e-7 + cycle_w * 4e-6, rel=1e-9)
    cool, hot = (solve({**idle, **dynamic}) - sum(dynamic.values())
                 for dynamic in ({logic: 0.5}, {logic: 6.0, hbm: 2.0}))
    standby_w = cycle_w - mean[logic] - mean[hbm]
    assert cool <= standby_w <= hot
    assert energy["energy_j_per_request"] <= energy["upper_bound_j"]

    # A call whose steady map was not retained keeps the request energy unavailable.
    del mixed[0]._scheduled_heat.steady_power
    missing = qualify_growing_decode(pool, mixed, 4e-6)
    assert "request_energy" not in missing
    assert "leakage over the repeated thermal cycle" in missing["request_energy_unavailable_reason"]
    assert "placed steady heat map" in missing["request_energy_unavailable_reason"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_affine_repricing_refuses_before_starting_hotspot(monkeypatch):
    from vlsr.evaluate import evaluate
    from vlsr.fixed_plan import EvaluationPlan, PlanUse, ReplayUnavailable
    from vlsr.run import ModelSource

    hw = _package("fabric_hbm").hw
    workload = ModelSource(str(ROOT / "examples/design/causal_attention.json")).workload(None)
    options = {"mapper": "analytic"}
    use = PlanUse(EvaluationPlan(hw, workload, options), "policy_resolved", True, pricing_only=True)
    monkeypatch.setattr(hotspot, "steady_state", lambda *_args, **_kw: pytest.fail("solver must not run"))
    with pytest.raises(ReplayUnavailable, match="affine rate replay cannot certify"):
        evaluate(hw, workload, **options, _fixed_plan=use)


def test_striped_wafer_bounds_whole_banks_and_preserves_gateway_heat():
    from vlsr.thermal_wafer import WaferThermal

    hw = _package("fabric_wafer_sram").hw
    wafer = WaferThermal(hw, active_ranks=1, link_die_fraction=1.0)
    gateway = wafer.stitch["gateway"]
    wafer.stitch = {**wafer.stitch, "compute_banks_per_region": 2,
                    "reticles": [row for row in wafer.stitch["reticles"]
                                 if f"wafer_region_{row['row']}_{row['column']}" == gateway]}
    wafer.zones = {gateway: {**wafer.zones[gateway], "inlet_c": 30.0,
                             "area_resistance_k_mm2_per_w": wafer.stitch["area_mm2_per_region"]}}
    hw.meta["fabric"]["memory"]["sram"]["banks_per_wafer_region"] = 3
    power = {"static:memory:sram": 1, "static:compute:mxu": 1, "collective:between": 2}
    result = wafer.assess(power)
    terms = result["reticle_power_w"][gateway]
    peak = terms["static:memory:sram"] * 2 / 3 + terms["static:compute:mxu"] / 2 + 2
    assert result["junction_temperature_upper_c"] == pytest.approx(30 + 2 * peak)
    wafer.zones[gateway]["source_tiles_per_reticle"] = "compute_banks"
    concentrated = wafer.assess(power)
    assert result["reticle_power_w"] == concentrated["reticle_power_w"]
    assert concentrated["junction_temperature_upper_c"] == pytest.approx(30 + 2 * sum(terms.values()))
