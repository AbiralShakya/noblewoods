"""Physical checks for schedule heat and the HotSpot RC time response."""
import math
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from noblewoods.backends import hotspot as hs
from noblewoods.thermal_transient import coupled, grid_inputs, material_means, power_bins, run, settings, with_conductivities

pytestmark = pytest.mark.usefixtures("hotspot_default")


def test_power_bins_conserve_joules_and_preserve_overlap_and_idle():
    step, bins = power_bins(4, 4, [(0.5, 1, {"array/0": 2}), (1, 2, {"sram/1": 8})], {"idle": 0.5})
    assert step == 1
    assert bins == [{"idle": 0.5, "array/0": 1}, {"idle": 0.5, "array/0": 1, "sram/1": 4},
                    {"idle": 0.5, "sram/1": 4}, {"idle": 0.5}]
    assert step * sum(sum(row.values()) for row in bins) == 12


def column():
    region = hs.Region("device", 0, 0, 0.01, 0.01, power="logic")
    material = hs.Material("test", 100, 1.5e6, "Analytical RC fixture")
    return hs.Stack("column", 0.01, 0.01, (hs.Layer("device", 1e-4, "test", (region,), True, True),),
                    hs.Cooling("boundary", 0.010001, 1e-4, "test", 0.010002, 1e-4, "test", 1, 25),
                    {"test": material}, 2, 2)


def test_picard_matches_a_hand_computable_nonlinear_column():
    stack = column()
    raw = settings({"samples": 2, "materials": {"test": {
        "vhc_j_per_m3k": 1.5e6, "source": "Analytical fixture", "k_by_c": [[25, 100], [75, 50]]}}})

    def solve(current):
        k = current.materials[current.layers[0].material].k_w_per_mk
        return {f"{name}/test": 25 + 900 / k for name in ("device", "spreader", "sink")}

    temperature, info = coupled(stack, raw["materials"], solve, lambda temperatures: temperatures)
    assert temperature["device/test"] == pytest.approx(35, abs=0.002)
    assert info["iterations"] > 1
    assert info["relative_residuals"][-1] <= info["relative_tolerance"]
    constant = info["constant_conductivity"]
    assert constant["material_temperature_c"]["device/test"] == pytest.approx(34)
    assert constant["temperature_change_c"]["device/test"] == pytest.approx(1, abs=0.002)


@pytest.mark.skipif(not hs.available(), reason="HotSpot executable is required")
def test_constant_hotspot_trace_reaches_steady_state_and_capacity_slows_heating():
    stack = column()
    power = {"logic": 10}
    materials = {"test": {"vhc_j_per_m3k": 1.5e6, "source": "Analytical RC fixture",
                          "k_by_c": [[25, 100], [75, 50]]}}
    steady, law = coupled(stack, materials, lambda current: hs.steady_state(
        current, power, keep_grid=True, render=lambda stack, watts: grid_inputs(stack, [watts])),
                          lambda result: material_means(stack, result["grid_c"]))
    effective = with_conductivities(stack, materials, law["conductivity_w_per_mk"])
    budget = hs.SolverBudget(60)
    transient, _ = run(effective, [power] * 8, 2.0, budget=budget)
    peak = lambda grid: max(value for row in grid[0] for value in row)
    assert 25 < peak(transient[0]) <= peak(transient[-1])
    assert peak(transient[-1]) == pytest.approx(peak(steady["grid_c"]), abs=0.02)

    slow = replace(stack, materials={"test": replace(stack.materials["test"], vhc_j_per_m3k=3e6)})
    cold, _ = run(slow, [power, {"logic": 0}], 0.01, budget=budget)
    hot, _ = run(stack, [power, {"logic": 0}], 0.01, budget=budget)
    assert 25 < peak(cold[0]) < peak(hot[0])
    assert 25 <= peak(hot[1]) < peak(hot[0])


@pytest.mark.parametrize("slot_resolved", (False, True))
def test_growing_decode_board_bound_includes_cold_bank_clocks(monkeypatch, slot_resolved):
    from types import SimpleNamespace

    from noblewoods import serving_thermal
    from noblewoods.thermal_characterization import internal_energy_sweep, internal_ratio

    _, curve = internal_energy_sweep()
    hot_ratio = internal_ratio(curve, 100)
    nominal_clock_w = 10.0
    internal_share = 0.8
    nominal_activity_w = 0.3
    clock = "static:clock:mxu"
    clock_terms = [f"{clock}:site:array/{i}" for i in (0, 1)] if slot_resolved else [clock]
    hot_clock_w = nominal_clock_w * (1 - internal_share + internal_share * hot_ratio)
    duration = 1e-6
    trace = (duration, [(0.0, duration, {"compute:mxu": nominal_activity_w * hot_ratio * duration})],
             {term: hot_clock_w / len(clock_terms) for term in clock_terms})
    limit_w = 9.5
    assert hot_clock_w + nominal_activity_w * hot_ratio < limit_w < nominal_clock_w + nominal_activity_w
    hw = SimpleNamespace(system=SimpleNamespace(chips=1),
                         package=SimpleNamespace(power_limit_w=limit_w, power_limit_scope="kernel"),
                         meta={"compute_powered_idle_w": {"mxu": nominal_clock_w},
                               "compute_powered_idle_internal_fraction": {"mxu": internal_share}})
    report = SimpleNamespace(feasible=True, chips=1, thermal_policy="reject", metric_coverage={}, options={},
                             power_limit_w=limit_w, seq_len=128, step_time_s=duration, throttle_factor=1.0,
                             thermal_detail={"logic_energy": {"internal_energy_ratio": {"mxu": hot_ratio}}},
                             _scheduled_heat=lambda: trace)

    class RoomTemperaturePackage:
        # The fixture states powered idle by unit and no per-cycle clock declarations.
        declared_clock_power = {}

        def __init__(self, hardware, **options):
            self.hw = hardware
            # (stack, blocks, ranks per package) of one single-rank package.
            self.geometry = (SimpleNamespace(cooling=SimpleNamespace(ambient_c=25)), {}, 1)

        def assess(self, power, *, bound_leakage):
            assert bound_leakage
            assert all(power[term] == pytest.approx(nominal_clock_w / len(clock_terms)) for term in clock_terms)
            return {"status": "within modeled junction limit",
                    "max_active_static_w": math.fsum(power[term] for term in clock_terms), "max_idle_static_w": 0.0}

    monkeypatch.setattr(serving_thermal, "PackageThermal", RoomTemperaturePackage)
    result = serving_thermal.qualify_growing_decode(SimpleNamespace(hardware=hw), [report], duration)
    assert result["status"] == "unqualified joint schedule"
    assert "board limit" in result["scope"]
    assert result["board_power_upper_w_per_rank"] == pytest.approx(nominal_clock_w + nominal_activity_w)


def test_bad_material_inputs_name_the_field():
    with pytest.raises(hs.StackError, match=r"thermal.transient.materials.silicon.vhc_j_per_m3k"):
        settings({"samples": 2, "materials": {"silicon": {
            "vhc_j_per_m3k": math.inf, "source": "Analytical fixture", "k_by_c": [[25, 100], [75, 50]]}}})


def test_pinned_operation_places_only_the_issued_array_and_bank_joules():
    from types import SimpleNamespace

    from noblewoods.thermal_transient import scheduled_heat

    for host, tier in (("logic", "local"), ("core", "scratch")):
        first, selected = (f"endpoint:{host}:array/{i}" for i in (0, 1))
        bank0, bank1 = (f"endpoint:{host}:sram/{tier}/0/{i}" for i in (0, 1))
        thermal = SimpleNamespace(targets=dict.fromkeys((first, selected, bank0, bank1)), hw=SimpleNamespace(meta={
            "fabric": {"dies": [{"name": host, "role": "logic"}], "memory": {tier: {"host": host}}}}))
        access = SimpleNamespace(bytes=64)
        kernel = SimpleNamespace(name="op", energy={"compute:matrix": 2, f"memory:{tier}": 3},
                                 thermal_array_work={"matrix": {1: 256}}, array_slot=1, placed_energy_by_endpoint={},
                                 thermal_dram_j={}, banked_memory_accesses={tier: (1, 2, ((({"input": access}, 1),),))},
                                 cache_rewritten_levels=(), addressed_access={})
        mean, (_, visits, _) = scheduled_heat(thermal, (4, [1], (), (), [2]), [kernel], {},
                                               clock_for=lambda _: 1, energy_scale=lambda *_: 1,
                                               bank_energy=lambda _, access: access.bytes)
        assert visits == [(2, 1, {selected: 2, bank1: 3})]
        assert mean == {selected: 0.5, bank1: 0.75}

        kernel.addressed_access = {tier: [{"input": access}, {}]}
        kernel.access = {tier: {"input": SimpleNamespace(bytes=64)}}
        mean, _ = scheduled_heat(thermal, (4, [1], (), (), [2]), [kernel], {},
                                 clock_for=lambda _: 1, energy_scale=lambda *_: 1,
                                 bank_energy=lambda _, access: access.bytes)
        assert mean == {selected: 0.5, bank0: 0.75}


def test_copper_rc_rerates_fixed_sizing(tmp_path):
    from shutil import copyfile

    import yaml

    from noblewoods.thermal_links import reprice
    from silicon.links import characterize_link
    from silicon.tech import PRESETS_DIR, calibration_path, load_tech, raw_tech_dict

    link = characterize_link("bus", "45nm", "wire_2d", length_mm=7, layer="M8", clock_ghz=0.5, lanes=32)
    cold, basis = reprice(link, 20)
    hot, receipt = reprice(link, 70)
    assert receipt["resistance_ohm"] / basis["resistance_ohm"] == pytest.approx(1 + 50 * 0.003947)
    assert hot.latency_ns > cold.latency_ns
    assert hot.energy_pj_per_bit > cold.energy_pj_per_bit
    assert hot.lanes == cold.lanes == 32
    assert hot.lane_area_um2 == cold.lane_area_um2

    # Represent the attachment's bulk copper resistivity as sheet resistance (rho / thickness).
    card = raw_tech_dict("45nm", with_calibration=False)
    rdl = card["interposer"]["rdl"]
    rdl["sheet_resistance_ohm"] = 1.678e-8 * 1e6 / rdl["thickness_um"]
    technology = tmp_path / "interposer.yaml"
    technology.write_text(yaml.safe_dump(card))
    preset = PRESETS_DIR / f"{load_tech('45nm').name}.yaml"
    copyfile(calibration_path(preset), calibration_path(technology))
    installed = characterize_link("hbm_attachment", str(technology), "interposer_25d", lanes=4 * 2048,
                                  length_mm=4, clock_ghz=8, esd={"model": "cdm", "target_v": 30, "cdm_die": "small"})
    reference_c = load_tech(str(technology)).corner(installed.derived_from["corner"]).temp_c
    nominal, receipt = reprice(installed, reference_c)
    hot, hot_receipt = reprice(installed, reference_c + 20)
    assert nominal.latency_ns == pytest.approx(installed.latency_ns)
    assert nominal.energy_pj_per_bit == pytest.approx(installed.energy_pj_per_bit)
    assert hot_receipt["resistance_ohm"] > receipt["reference_ohm"]
    assert hot.latency_ns > nominal.latency_ns
    assert hot.derived_from["esd"] == installed.derived_from["esd"]


@pytest.mark.skipif(not hs.available(), reason="HotSpot executable is required")
def test_first_short_hotspot_step_uses_the_physical_cell_heat_capacity():
    stack = column()
    stack = replace(stack, materials={"test": replace(stack.materials["test"], k_w_per_mk=1.0)})
    power = {"logic": 100}
    step_s = 0.00015
    budget = hs.SolverBudget(30)
    grids, _ = run(stack, [power] * 2, step_s, budget=budget)
    extended, _ = run(stack, [power] * 2 + [{"logic": 0}] * 20, step_s, budget=budget)
    assert grids == extended[:2]
    capacity_j_k = 1.5e6 * 1e-4 * 0.01**2
    adiabatic_rise_c = power["logic"] * step_s / capacity_j_k
    first_c = grids[0][0][0][0]
    # The hot node loses a small part of its heat to the passive nodes in this interval.
    assert first_c == pytest.approx(25 + adiabatic_rise_c, abs=0.1)


def test_transient_limit_checks_all_package_occupancies(monkeypatch):
    from types import SimpleNamespace

    from noblewoods.thermal import PackageThermal

    hw = SimpleNamespace(system=SimpleNamespace(chips=3),
                         thermal=SimpleNamespace(ambient_c=None, transient={"samples": 2}), meta={})
    thermal = PackageThermal(hw)
    thermal.geometry = None, {}, 2

    def assessed(_, active, *, trace):
        steady, transient = (10, 2) if active == 2 else (20, -1)
        status = "within modeled junction limit" if transient >= 0 else "over junction limit"
        power = 5 * active
        return {"status": status, "margin_c": steady, "leakage_w_per_rank": {},
                "power_map_power_w_per_package": power, "installed_idle_peer_power_w": 0,
                "max_active_static_w": 0, "tj_c": {"dram/0": 90 if active == 2 else 80},
                "transient": {"junction_margin_c": transient, "trace_energy_j": power * trace[0]}}

    monkeypatch.setattr(thermal, "_assess_package", assessed)
    result = thermal.assess({}, trace=(2, (), {}))
    assert result["status"] == "over junction limit"
    assert result["operating_junction_margin_c"] == -1
    assert result["transient_installed_energy_j"] == 30
    assert result["temperature_extrema_c_by_die"] == {"dram/0": [80, 90]}


@pytest.mark.parametrize("witness", ("grid_and_envelope", "read_window"))
def test_scheduled_grid_and_hbm_envelope_survive_copper_replay(monkeypatch, witness, characterized_test_fabric):
    from noblewoods import thermal_links, thermal_transient
    from noblewoods.design import _read_design, evaluate_config
    from noblewoods.fabric import read_window_paths
    from noblewoods.fixed_plan import capture_product
    from noblewoods.floorplan_traffic import physical_link
    from noblewoods.mappers.base import CapacityError, LevelTraffic, link_path
    from noblewoods.memory_completion import path_timing
    from noblewoods.thermal import PackageThermal

    examples = Path(__file__).resolve().parents[1] / "examples" / "design"
    config, _ = _read_design(examples / "hbm_transient.yaml")
    delivery, _ = _read_design(examples / "power_delivery.yaml")
    monkeypatch.chdir(examples)
    config["hardware"]["power_delivery"] = delivery["hardware"]["power_delivery"]
    # Keep the two contractions and the intervening vector operation as distinct visits.
    config["hardware"]["fusion_patterns"] = ["none"]
    config["hardware"]["thermal"].update(policy="reject", tj_max_c={"*": 80})
    monkeypatch.setattr(hs, "available", lambda: True)

    def field(stack, temperatures):
        return [[[temperature] * stack.grid_cols for _ in range(stack.grid_rows)] for temperature in temperatures]

    def steady(stack, power, **kwargs):
        return {"grid_c": field(stack, [40.0] * (len(stack.layers) + 2)), "source": {},
                "hotspot_by_layer": {}, "tmax_c_by_layer": {}, "tmean_c_by_layer": {}, "warnings": []}

    monkeypatch.setattr(hs, "steady_state", steady)
    watts_to_c = 1.0
    hbm_keys = set()

    def transient(stack, bins, interval, **kwargs):
        # Exercise the decision using a monotone spatial response without a native solve.
        grids = [field(stack, [30 + watts_to_c * math.fsum(
            power.get(region.power, 0.0) for region in layer.regions if region.power in hbm_keys)
            for layer in stack.layers] + [30, 30]) for power in bins]
        return grids, {}

    monkeypatch.setattr(thermal_transient, "run", transient)
    trace_inputs = {}
    solve_trace = PackageThermal.transient

    def capture_trace(model, span, stack, equilibrium, baseline, outside, visits, scheduled_grid):
        hbm_keys.update(key for key, block in model.geometry[1].items() if block["die"].endswith("/base"))
        result = solve_trace(model, span, stack, equilibrium, baseline, outside, visits, scheduled_grid)
        supplied = {rank: tuple(blocks) for rank, blocks in model.power_grid.weights.items()}
        trace_inputs[id(result["samples"])] = (span, visits, baseline, outside, supplied)
        return result

    monkeypatch.setattr(PackageThermal, "transient", capture_trace)

    priced_hardware = None
    price_copper = thermal_links._hardware_at

    def capture_copper(hw, routes, temperatures, **options):
        nonlocal priced_hardware
        priced, receipts = price_copper(hw, routes, temperatures, **options)
        priced_hardware = priced
        return priced, receipts

    monkeypatch.setattr(thermal_links, "_hardware_at", capture_copper)

    def pin_rate_window(hw):
        hbm, = (level for level in hw.memory if level.name == "hbm")
        burst = hbm.access_granularity_bytes
        access = {hbm.name: {"burst": LevelTraffic(read_bytes=burst)}}
        paths = tuple(read_window_paths(hw, hbm, access))
        last_beat = max(path_timing(path)[1] for path in paths)
        banks = range(hw.meta["fabric"]["logic"]["array_count"])
        longest_wire_ns = max(math.fsum(physical_link(hw, name, bank).latency_ns for name in link_path(hbm))
                              for bank in banks)
        assert last_beat > (hbm.latency_ns + 2 * longest_wire_ns) * 1e-9
        # This placed read is bounded by its last returned beat. Convert the
        # physical trip at the installed pins to whole transactions.
        return burst * math.ceil(last_beat * hbm.bandwidth_bytes_per_s / burst)

    def active_trace(thermal):
        row, = (row for row in thermal["transient_packages"] if row["active_ranks_per_package"])
        return row

    def supplied_phases(trace, rank=0):
        span, visits, baseline, _, supplied_by_rank = trace_inputs[id(trace["samples"])]
        supplied = supplied_by_rank[rank]
        standby = math.fsum(baseline[key] for key in supplied)
        pulses = [(start, min(span, start + duration), math.fsum(energy.get(key, 0.0) for key in supplied) / duration)
                  for start, duration, energy in visits if duration > 0]
        boundaries = sorted({0.0, span, *(value for start, stop, _ in pulses for value in (start, stop))})
        return [(begin, end, standby + math.fsum(watts for start, stop, watts in pulses if start <= begin < stop))
                for begin, end in zip(boundaries, boundaries[1:]) if end > begin]

    base, plan = capture_product(evaluate_config, config, detail=True)
    thermal = base["constraints"]["thermal"]

    if witness == "read_window":
        hw = plan.hardware[None]
        window = hw.meta["fabric"]["memory"]["hbm"]["read_window"]
        buffer = window["buffer_tier"]
        reserved = hw.meta["residency"]["controller_buffer_bytes"][buffer]
        assert reserved == 256 * 1024
        underprovisioned = dict(config)
        underprovisioned.pop("asserted")
        cold_bytes = pin_rate_window(hw)
        priced_hardware = None
        with pytest.raises(CapacityError) as fresh:
            evaluate_config(underprovisioned, detail=True)
        assert priced_hardware is not None
        hot_bytes = pin_rate_window(priced_hardware)
        assert cold_bytes < hot_bytes <= reserved
        assert str(fresh.value) == (f"memory.{buffer}.capacity_bytes: installed controller read windows need "
                                    f"{hot_bytes} B at pin rate; the installed reservation is {cold_bytes} B")
        residency = {**hw.meta["residency"], "controller_buffer_bytes": {buffer: cold_bytes}}
        undersized = replace(hw, meta={**hw.meta, "residency": residency})
        with pytest.raises(CapacityError) as replay:
            plan.replay(hardware={None: undersized})
        assert str(replay.value) == str(fresh.value)
        return

    failures = []

    @contextmanager
    def check(name):
        try:
            yield
        except Exception as error:
            error.add_note(name)
            failures.append(error)

    with check("scheduled DC drop"):
        grid = thermal["power_delivery"]
        groups = {group["active_ranks_per_package"]: group for group in grid["package_groups"]}
        drops = []
        for trace in thermal["transient_packages"]:
            active = trace["active_ranks_per_package"]
            assert groups[active]["rank_power"].keys() == trace_inputs[id(trace["samples"])][-1].keys()
            for rank, power in groups[active]["rank_power"].items():
                peak_load = max(load for _, _, load in supplied_phases(trace, rank))
                drops.append(grid["peak_drop_ohm"] * peak_load / grid["vdd_v"])
                assert power["grid_peak_drop_v"] == pytest.approx(drops[-1], rel=1e-10, abs=0)
        assert grid["dc_drop_check_v"] == pytest.approx(max(drops), rel=1e-10, abs=0)
        assert grid["dc_drop_status"] == "within budget"

    with check("scheduled grid loss"):
        grid = thermal["power_delivery"]
        trace = active_trace(thermal)
        phases = supplied_phases(trace)
        loads = [load for _, _, load in phases]
        assert max(loads) > min(loads) * (1 + 1e-6), "The supplied die must have distinct load phases"
        factor = grid["loop_resistance_ohm"] / grid["vdd_v"]**2
        span, visits, baseline, outside, _ = trace_inputs[id(trace["samples"])]
        expected_grid_j = factor * math.fsum((end - begin) * load**2 for begin, end, load in phases)
        mean_load = math.fsum((end - begin) * load for begin, end, load in phases) / span
        assert trace["grid_energy_j"] == pytest.approx(expected_grid_j, rel=1e-10, abs=0)
        assert trace["grid_energy_j"] > factor * mean_load**2 * span
        step = trace["interval_s"]
        standby_w = math.fsum((*baseline.values(), *outside.values()))
        for index, row in enumerate(trace["samples"]):
            begin, end = index * step, (index + 1) * step

            def overlap(start, stop):
                return max(0.0, min(end, stop) - max(begin, start))

            loss_j = factor * math.fsum(overlap(start, stop) * load**2 for start, stop, load in phases)
            dynamic_j = math.fsum(overlap(start, start + duration) / duration * math.fsum(energy.values())
                                  for start, duration, energy in visits if duration > 0)
            actual_j = step * math.fsum((*row["power_on_stack_w"].values(), *row["power_off_stack_w"].values()))
            assert actual_j == pytest.approx(step * standby_w + dynamic_j + loss_j, rel=1e-10, abs=0)

    with check("installed energy"):
        assert thermal["status"] == "within modeled junction limit"
        packages = thermal["transient_packages"]
        assert any(not row["active_ranks_per_package"] for row in packages)
        installed_j = math.fsum(row["packages"] * row["trace_energy_j"] for row in packages)
        assert thermal["transient_installed_energy_j"] == pytest.approx(installed_j, rel=1e-10, abs=0)
        assert thermal["energy_balance"]["report_j_installed"] == pytest.approx(installed_j, rel=1e-10, abs=0)
        assert base["constraints"]["energy_j_per_rank"] is not None

    with check("fresh equal hardware replay with sufficient installed capacity"):
        assert thermal["copper_links"]["routes"]
        assert plan.replay(hardware={None: replace(plan.hardware[None])}) == base

    with check("transient HBM envelope"):
        trace = active_trace(thermal)
        nominal_rise = max(row["junction_peak_c"][key] - 30 for row in trace["samples"]
                           for key in row["junction_peak_c"] if key.endswith("/base"))
        envelope_rise = max(value - 30 for key, value in trace["hbm_rail_envelope"]["junction_peak_c"].items()
                            if key.endswith("/base"))
        assert envelope_rise > nominal_rise
        watts_to_c = (80 - 30) / ((nominal_rise + envelope_rise) / 2)
        rejected = evaluate_config(config, detail=True)
        bounded = rejected["constraints"]["thermal"]
        bounded_trace = active_trace(bounded)
        assert bounded["hbm_rail_envelope"]["margin_c"] > 0
        assert bounded_trace["junction_margin_c"] > 0
        assert bounded_trace["hbm_rail_envelope"]["junction_margin_c"] < 0
        assert bounded["status"] == "unqualified DRAM rail allocation"
        assert bounded["power_delivery"]["status"] == "unqualified"
        assert rejected["constraints"]["energy_j_per_rank"] is None

    if failures:
        raise ExceptionGroup("Scheduled thermal qualification checks", failures)


@pytest.mark.skipif(not hs.available(), reason="HotSpot executable is required")
def test_hotspot_cell_capacity_is_invariant_to_partitioning_the_same_material():
    stack = column()
    solid = replace(stack.materials["test"], k_w_per_mk=1.0)
    background = hs.Material("background", 1.0, 1200, "Analytical RC fixture")
    layer = replace(stack.layers[0], material="background",
                    regions=(replace(stack.layers[0].regions[0], material="test"),))
    whole = replace(stack, layers=(layer,), materials={"test": solid, "background": background})
    regions = tuple(hs.Region(f"part{index}", index * 0.0025, 0, 0.0025, 0.01, "test", "logic")
                    for index in range(4))
    split = replace(whole, layers=(replace(layer, regions=regions),))
    budget = hs.SolverBudget(30)
    control, _ = run(whole, [{"logic": 100}], 0.00015, budget=budget)
    partitioned, _ = run(split, [{"logic": 100}], 0.00015, budget=budget)
    assert partitioned == control
    assert control[0][0][0][0] == pytest.approx(26.0, abs=0.02)


def test_bond_resistance_follows_its_conductor_material():
    from noblewoods.thermal_links import reprice
    from silicon.links import characterize_link

    bond = characterize_link("stack", "45nm", "hybrid_bond_3d", pitch_um=9, clock_ghz=2, lanes=64)
    cold, basis = reprice(bond, 20)
    hot, receipt = reprice(bond, 70)
    copper = 1 + 50 * 0.003947
    assert [row["material"] for row in receipt["lumped_resistance_ohm"]] == ["copper", "copper"]
    assert receipt["resistance_ohm"] / basis["resistance_ohm"] == pytest.approx(copper)
    assert hot.latency_ns >= cold.latency_ns

    bump = characterize_link("stack", "45nm", "microbump_3d", pitch_um=40, clock_ghz=2, lanes=64)
    with pytest.raises(hs.StackError, match="solder_resistance"):
        reprice(bump, 70)
    solder = {"tcr_per_k": 0.004, "reference_c": 20.0, "source": "Declared test coefficient"}
    _, low = reprice(bump, 20, solder=solder)
    _, high = reprice(bump, 70, solder=solder)
    ratios = {h["material"]: h["resistance_ohm"] / l["resistance_ohm"]
              for h, l in zip(high["lumped_resistance_ohm"], low["lumped_resistance_ohm"]) if l["resistance_ohm"]}
    assert ratios["solder"] == pytest.approx(1.2)
    assert ratios.get("copper", copper) == pytest.approx(copper)

    # Interposer end bumps keep their nominal resistance unless a solder coefficient is declared.
    rdl = characterize_link("hbm", "45nm", "interposer_25d", lanes=64, length_mm=4, clock_ghz=2)
    reference_c = high["reference_c"]
    _, nominal_bumps = reprice(rdl, reference_c + 50)
    _, priced = reprice(rdl, reference_c + 50, solder=solder)
    assert all(row["resistance_ohm"] == row["reference_ohm"] for row in nominal_bumps["lumped_resistance_ohm"])
    assert all(row["resistance_ohm"] > row["reference_ohm"] for row in priced["lumped_resistance_ohm"])
    with pytest.raises(hs.StackError, match="solder_resistance"):
        settings({"samples": 2, "materials": {}, "solder_resistance": {"tcr_per_k": 0.004}})


@pytest.mark.parametrize("policy", ("throttle", "reject", "ignore"))
def test_lane_rate_policy_at_the_solved_temperature(monkeypatch, policy):
    from types import SimpleNamespace

    from noblewoods import thermal_links
    from silicon.links import characterize_link

    wire = characterize_link("bus", "45nm", "wire_2d", length_mm=7, layer="M8", clock_ghz=0.5, lanes=32)
    # An installed rate above what the routed line sustains.
    installed = replace(wire, lane_rate_gbps=2 * wire.lane_rate_gbps)
    priced, receipt = thermal_links.reprice(installed, 70, policy=policy)
    assert not receipt["rate_held"]
    expected = installed.lane_rate_gbps if policy == "ignore" else receipt["sustainable_lane_rate_gbps"]
    assert priced.lane_rate_gbps == expected

    package = SimpleNamespace(geometry=[SimpleNamespace(cooling=SimpleNamespace(ambient_c=25))],
                              targets={"logic": {0: ["logic/0"]}})
    monkeypatch.setattr(thermal_links, "_routes", lambda hw, links: (
        package, [("bus", None, None, None, installed, ["logic"])]))
    hw = SimpleNamespace(links={"bus": installed}, meta={"range_read_windows": {}})
    monkeypatch.setattr(thermal_links, "_hardware_at", lambda hw, routes, temperatures, **options: (
        hw, [{"link": "bus", **thermal_links.reprice(installed, temperatures[0], **options)[1]}]))
    result = SimpleNamespace(warnings=[], feasible=True, infeasibility_reasons=[], thermal_detail={
        "block_temperature_c": {}, "active_block_temperature_upper_c": {"logic/0": 25}})
    monkeypatch.setattr("dataclasses.replace", lambda row, **changes: SimpleNamespace(**{**vars(row), **changes}))
    report = thermal_links.solve(hw, ["bus"], lambda priced: result, policy=policy)
    detail = report.thermal_detail["copper_links"]
    assert detail["links_below_installed_rate"] == ["bus"]
    assert report.feasible is (policy != "reject")
    assert bool(report.warnings) is (policy != "throttle")
    # A refused design names the link that cannot hold its rate.
    assert report.infeasibility_reasons == (report.warnings if policy == "reject" else [])
