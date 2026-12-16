"""Electrical dimensions and the package heat/energy boundary."""

from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

import pytest
import yaml

from noblewoods.backends import hotspot
from noblewoods.design import evaluate_config, inspect_config
from noblewoods.derivations.pdn_droop import first_droop
from noblewoods.power_delivery import PlacedGrid, compile_delivery, grid_loss_w
from noblewoods.thermal import PackageThermal

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "design" / "power_delivery.yaml"
NO_INDUCTANCE = "dynamic droop not evaluated: no package inductance given"


@pytest.fixture
def package_grid_config(monkeypatch):
    monkeypatch.setattr(hotspot, "available", lambda: True)

    # Monotone, thermal-resistance fixture. Keep the real placement, leakage
    # laws and energy reconciliation, replacing only the conduction solve.
    def solve(model, watts, *, stack_override=None):
        stack, blocks, _ = model.geometry
        temperatures = {name: 55 + watts[name] * 0.05 for name in blocks}
        model.grid_evaluations += 1
        return {
            "grid": [stack.grid_rows, stack.grid_cols], "margin_c": 20,
            "tj_c": {"logic": max(temperatures.values())},
            "limiting": "logic", "ambient_c": 25,
            "block_temperature_c": temperatures, "block_assignments": blocks, "power_on_stack_w": watts,
        }

    monkeypatch.setattr(PackageThermal, "solve", solve)

    config = yaml.safe_load(EXAMPLE.read_text())
    config["workload"]["model"] = str(EXAMPLE.with_name("causal_attention.json"))
    config["hardware"]["system"].update(packages=4, between={
        "attachment": "test_board_transport", "host": "logic", "lanes": 8,
        "lane_gbps": 45, "links_per_chip": 2, "topology": "ring",
        "source": "Test fixture for installed but idle packages.",
    })
    # The synthetic board transport declares no endpoint idle. Hold its
    # standby fixed so the grid and heat ledgers see every installed load.
    config["hardware"]["asserted"] = {"links.fabric_between.leakage_w_per_lane": {
        "value": 0.01, "source": "Synthetic standby for the idle-package fixture.", "scope": "links.fabric_between",
    }}
    return config


def test_package_grid_ledger(package_grid_config):
    static = deepcopy(package_grid_config)
    del static["asserted"]
    off = deepcopy(static)
    del off["hardware"]["power_delivery"]

    baseline = evaluate_config(off)
    steady = evaluate_config(static)
    assert "power_delivery" not in baseline["constraints"]["thermal"]
    grid = steady["constraints"]["thermal"]
    delivery = grid["power_delivery"]
    assert delivery["loop_resistance_ohm"] > 0
    assert grid["leakage_feedback"]["status"] == "converged"
    assert grid["leakage_feedback"]["iterations"] > 1

    # Compute the placed load independently from the solved map and block
    # ownership. Squaring the grid watts themselves would violate this check.
    grid_heat = delivery["grid_heat_w_by_block"]
    assert all("host:logic" in grid["block_assignments"][block]["inputs"] for block in grid_heat)
    load_w = sum(grid["power_on_stack_w"][block] - heat for block, heat in grid_heat.items())
    i_a = load_w / delivery["vdd_v"]
    loss_w = delivery["loop_resistance_ohm"] * i_a * i_a
    assert sum(grid_heat.values()) == pytest.approx(loss_w)
    assert grid_loss_w(delivery, 2 * load_w) == pytest.approx(4 * loss_w)
    assert delivery["rank_power"][0]["grid_peak_drop_v"] == pytest.approx(delivery["peak_drop_ohm"] * i_a)
    assert sum(grid["power_on_stack_w"].values()) + sum(grid["power_off_stack_w"].values()) == pytest.approx(
        grid["ledger_power_w_per_package"])
    assert delivery["installed_idle_grid_loss_w"] > 0
    assert delivery["dc_drop_check_v"] < delivery["max_dc_drop_v"]
    assert delivery["dc_drop_status"] == "within budget"
    assert steady["results"]["feasible"] is True
    assert grid["max_active_static_w"] - grid["max_active_pre_grid_static_w"] == pytest.approx(
        delivery["active_standby_grid_loss_w_per_rank"])
    die_mm2 = static["hardware"]["dies"][0]["area_mm2"]
    assert steady["results"]["power_density_w_mm2"] == pytest.approx((load_w + loss_w) / die_mm2)
    assert grid["density_prefilter"]["w_per_mm2"] == steady["results"]["power_density_w_mm2"]
    assert delivery["representative_package_active_ranks"] == 1
    assert sum(group["packages"] for group in delivery["package_groups"]) == 4
    assert sum(group["packages"] * sum(row["grid_loss_w"]
                                     for rank, row in group["rank_power"].items()
                                     if rank >= group["active_ranks_per_package"])
               for group in delivery["package_groups"]) == pytest.approx(delivery["installed_idle_grid_loss_w"])
    energy = steady["constraints"]["energy_j_per_rank"]
    balance = grid["energy_balance"]
    assert energy["grid_loss"] + energy["static:grid_loss"] == pytest.approx(loss_w * balance["stage_interval_s"])
    assert sum(energy.values()) == pytest.approx(balance["report_j_per_rank"])
    assert balance["report_j_installed"] == pytest.approx(
        balance["mapped_stage_j_installed"] + balance["pipeline_bubble_static_j_installed"])
    assert sum(baseline["constraints"]["energy_j_per_rank"].values()) < sum(energy.values())

    sparse = deepcopy(static)
    sparse["hardware"]["power_delivery"]["pad_spacing_sites"] = 64
    sparse["hardware"]["power_limit_w"] = 10_000
    sparse["hardware"]["thermal"]["policy"] = "ignore"
    rejected = evaluate_config(sparse)
    rejected_grid = rejected["constraints"]["thermal"]["power_delivery"]
    assert rejected_grid["dc_drop_check_v"] > rejected_grid["max_dc_drop_v"]
    assert rejected_grid["dc_drop_status"] == "over budget"
    assert rejected["results"]["feasible"] is False
    assert rejected["results"]["power_w"] is None
    assert rejected["results"]["terms"]["power_limit"] is False
    assert rejected["constraints"]["thermal"]["board_limit_exceeded"] is None

    excluded = deepcopy(static)
    excluded["hardware"]["power_limit_w"] = (grid["board_power_w_per_rank"] +
                                           baseline["constraints"]["thermal"]["board_power_w_per_rank"]) / 2
    excluded["options"] = {"exclude_terms": ["thermal"]}
    unchecked = evaluate_config(excluded)
    assert unchecked["results"]["feasible"] is None
    assert unchecked["results"]["power_w"] is None
    assert unchecked["results"]["step_time_s"] == steady["results"]["step_time_s"]
    assert unchecked["results"]["terms"]["power_limit"] is False
    assert unchecked["results"]["board_power_constraint"]["status"] == "unchecked"

    static_capped = deepcopy(static)
    static_capped["hardware"]["power_limit_w"] = (
        grid["max_active_static_w"] + grid["max_active_pre_grid_static_w"]) / 2
    capped = evaluate_config(static_capped)
    cap_w = static_capped["hardware"]["power_limit_w"]
    capped_grid = capped["constraints"]["thermal"]
    # Grid loss alone pushes nominal-clock static over the cap.
    nominal = capped_grid["clock_search"]["trials"][0]
    assert nominal["factor"] == 1.0 and nominal["board_limit_exceeded"] is True
    assert nominal["board_static_w_per_rank"] > cap_w > grid["max_active_pre_grid_static_w"]
    # A lower shared clock cools the die and its leakage; the grid loss stays in the static charge.
    assert capped_grid["operating_clock_factor"] < 1
    assert "power limit" in capped_grid["clock_domain"]["binding"]
    assert capped_grid["max_active_static_w"] - capped_grid["max_active_pre_grid_static_w"] == pytest.approx(
        capped_grid["power_delivery"]["active_standby_grid_loss_w_per_rank"])
    assert capped_grid["board_static_w_per_rank"] <= capped_grid["board_power_w_per_rank"] <= cap_w
    assert capped["results"]["step_time_s"] > steady["results"]["step_time_s"]


def test_grid_and_board_cap_verdicts_survive_sram_range_failure(package_grid_config, tmp_path):
    from test_thermal_characterization import SRAM

    config = package_grid_config
    del config["asserted"]
    config["options"] = {**config.get("options", {}), "estimate_range": False}
    hardware = config["hardware"]
    record = tmp_path / "memory.json"
    word = {**SRAM, "points": [dict(row, leakage_w=row["leakage_w"] * 1e-6) for row in SRAM["points"][:2]]}
    record.write_text(json.dumps(word))
    hardware["thermal"]["characterization"] = {"memory:sram": {"file": str(record)}}
    hardware["thermal"]["policy"] = "reject"
    hardware["power_delivery"]["max_dc_drop_fraction"] = 1e-6
    hardware["power_limit_w"] = 1

    result = evaluate_config(config)
    constraints, metrics = result["constraints"], result["results"]
    thermal = constraints["thermal"]
    assert metrics["feasible"] is False
    assert metrics["sram_temperature_failures"]
    assert thermal["board_limit_exceeded"] is True
    assert thermal["grid_limit_failure"] in constraints["infeasibility_reasons"]
    assert any(reason.startswith("temperature-adjusted") and "board limit" in reason
               for reason in constraints["infeasibility_reasons"])


def test_asserted_first_droop(package_grid_config, tmp_path, capsys):
    config = package_grid_config
    static = deepcopy(config)
    del static["asserted"]
    steady = evaluate_config(static)
    with_droop = evaluate_config(config)
    delivery = steady["constraints"]["thermal"]["power_delivery"]
    assert delivery["dynamic_droop_status"] == NO_INDUCTANCE
    assert "first_droop" not in delivery

    droop = with_droop["constraints"]["thermal"]["power_delivery"]["first_droop"]
    assert droop["inductance_ph"] == pytest.approx(100)
    assert droop["decap_nf"] == pytest.approx(10)
    # Nominal NMOS card: 3.9 * vacuum permittivity / 1.14 nm, in nF/mm².
    density = 3.9 * 8.854e-12 / 1.14e-9 * 1e3
    assert droop["decap_density_nf_per_mm2"] == pytest.approx(density, rel=1e-4)
    assert droop["decap_area_mm2"] == pytest.approx(10 / density, rel=1e-4)
    assert droop["first_peak_drop_v"] == pytest.approx(0.05)
    assert droop["first_peak_ns"] == pytest.approx(math.pi / 2)
    assert droop["resonance_ghz"] == pytest.approx(1 / math.tau)
    assert with_droop["constraints"]["energy_j_per_rank"] == steady["constraints"]["energy_j_per_rank"]

    bigger = deepcopy(config)
    bigger["asserted"]["package.inductance_ph"]["value"] = "200 pH"
    doubled = inspect_config(bigger)
    initial = inspect_config(config)
    area = droop["decap_area_mm2"]
    assert doubled["fabric"]["power_delivery"]["first_droop"]["decap_area_mm2"] == pytest.approx(2 * area)
    before = initial["fabric"]["dies"][0]["placement_budget"]
    after = doubled["fabric"]["dies"][0]["placement_budget"]
    unasserted = inspect_config(static)["fabric"]["dies"][0]["placement_budget"]
    assert "decap_mm2" not in unasserted
    assert before["die_used_mm2"] - unasserted["die_used_mm2"] == pytest.approx(area)
    assert after["die_used_mm2"] - before["die_used_mm2"] == pytest.approx(area)
    assert after["decap_mm2"] == pytest.approx(2 * area)

    dc_only = deepcopy(static)
    del dc_only["hardware"]["power_delivery"]["first_droop"]
    assert evaluate_config(dc_only) == steady

    invalid = deepcopy(config)
    invalid["asserted"]["package.inductance_ph"]["value"] = "100 pF"
    with pytest.raises(ValueError, match=r"asserted\.package\.inductance_ph\.value"):
        inspect_config(invalid)
    invalid["asserted"]["package.inductance_ph"]["value"] = "1 H"
    with pytest.raises(ValueError, match="decap needs"):
        inspect_config(invalid)

    # The user-facing console and JSON use the same compiled quantities.
    from noblewoods.cli import main

    path, output = tmp_path / "design.yaml", tmp_path / "result.json"
    path.write_text(yaml.safe_dump(config))
    assert main(["design", str(path), "--json-out", str(output)]) == 0
    assert json.loads(output.read_text())["constraints"]["thermal"]["power_delivery"]["first_droop"] == droop
    console = capsys.readouterr().out
    assert "On-die grid on logic" in console
    assert "100 pH asserted" in console and f"10 nF in {area:.6g} mm²" in console
    assert "DC drop check" in console
    path.write_text(yaml.safe_dump(static))
    assert main(["design", str(path), "--json-out", str(output)]) == 0
    assert json.loads(output.read_text())["constraints"]["thermal"]["power_delivery"]["dynamic_droop_status"] == (
        NO_INDUCTANCE)
    assert NO_INDUCTANCE in capsys.readouterr().out


def test_grid_pitch_temperature_and_geometry_validation():
    hardware = yaml.safe_load(EXAMPLE.read_text())["hardware"]
    dies = {die["name"]: die for die in hardware["dies"]}
    nominal = compile_delivery(hardware, dies, None)
    assert nominal["loop_resistance_ohm"] < nominal["peak_drop_ohm"]

    hardware["power_delivery"]["grid_temperature_c"] = 65
    hot = compile_delivery(hardware, dies, None)
    assert hot["loop_resistance_ohm"] > nominal["loop_resistance_ohm"]
    hardware["power_delivery"]["pad_pitch_um"] = 100
    wide = compile_delivery(hardware, dies, None)
    assert wide["loop_resistance_ohm"] > hot["loop_resistance_ohm"]
    assert wide["effective_cells"] == nominal["effective_cells"] / 4
    hardware["power_delivery"]["max_dc_drop_fraction"] = 0.66
    with pytest.raises(ValueError, match=r"hardware\.power_delivery\.max_dc_drop_fraction:.*at most"):
        compile_delivery(hardware, dies, None)
    hardware["power_delivery"]["max_dc_drop_fraction"] = nominal["max_dc_drop_fraction"]
    dies["logic"]["node"] = "asap7"
    with pytest.raises(ValueError, match=r"hardware\.power_delivery\.grid:.*45nm wiring"):
        compile_delivery(hardware, dies, None)
    dies["logic"]["node"] = "freepdk45"

    hardware["power_delivery"]["pad_pitch_um"] = 1e-157
    with pytest.raises(ValueError, match=r"hardware\.power_delivery\.pad_pitch_um:.*representable"):
        compile_delivery(hardware, dies, None)
    hardware["power_delivery"]["pad_pitch_um"] = 9_000
    dies["logic"]["area_mm2"] = 840
    hardware["floorplan"] = {"dies": {"logic": {"width_mm": 26, "height_mm": 840 / 26}}}
    with pytest.raises(ValueError, match=r"hardware\.power_delivery\.pad_pitch_um:.*both dimensions"):
        compile_delivery(hardware, dies, None)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not installed")
def test_example_grid_matches_ngspice_with_stripe_landing():
    from noblewoods.derivations.pdn import _ngspice
    from silicon.links import PDN_PAD_NODES

    hardware = yaml.safe_load(EXAMPLE.read_text())["hardware"]
    dies = {die["name"]: die for die in hardware["dies"]}
    grid = compile_delivery(hardware, dies, None)
    # Sheet conductances from the LEF and stripe dimensions in the Tcl.
    rx = 1 / (1.4 / (0.075 * 15) + 0.17 / (0.38 * 2.8))
    ry = 0.21 * 28 / 0.48
    diameter = grid["pad_pitch_um"] / 2
    side = grid["pad_pitch_um"] * grid["pad_spacing_sites"]
    nx = round(side / diameter * PDN_PAD_NODES)
    ny = round(side * math.sqrt(ry / rx) / diameter * PDN_PAD_NODES)
    dx, dy = side / nx, side / ny

    def node(a, b):
        a, b = a % nx, b % ny
        x, y = min(a, nx - a) * dx, min(b, ny - b) * dy
        in_pad = math.hypot(x, y) <= diameter / 2
        on_stripe = abs(math.remainder(y, 15)) <= max(1.4, dy) / 2
        return "0" if in_pad and on_stripe else f"n{a}_{b}"

    ampere_per_node = 1 / (nx * ny)
    netlist = ["* Periodic stripe-landed sheet with one ampere of uniform load"]
    for a in range(nx):
        for b in range(ny):
            here, right, up = node(a, b), node(a + 1, b), node(a, b + 1)
            if here != right:
                netlist.append(f"Rx{a}_{b} {here} {right} {rx * dx / dy}")
            if here != up:
                netlist.append(f"Ry{a}_{b} {here} {up} {ry * dy / dx}")
            if here != "0":
                netlist.append(f"I{a}_{b} {here} 0 {ampere_per_node}")
    netlist.extend([".control", "set filetype=ascii", "op", "write {raw}", ".endc", ".end"])
    voltages, _ = _ngspice("\n".join(netlist))
    drops = [-voltage for key, voltage in voltages.items() if key.startswith("v(n")]
    # The same two-net, parallel-cell scaling must apply to both the
    # dissipative resistance and the peak-drop coefficient.
    scale = 2 / grid["effective_cells"]
    assert grid["peak_drop_ohm"] == pytest.approx(max(drops) * scale, rel=1e-5)
    assert grid["loop_resistance_ohm"] == pytest.approx(math.fsum(drops) * ampere_per_node * scale, rel=1e-5)


def test_rank_skew_and_endpoint_boundary_precede_quadratic_loss():
    grid = PlacedGrid(
        {"vdd_v": 1.0, "loop_resistance_ohm": 0.01, "peak_drop_ohm": 0.02, "die": "logic"},
        {"host:logic": {0: {"logic0": 1, "adapter0": 1}, 1: {"logic1": 2}}})
    base = {"logic0": 9.0, "adapter0": 0.0, "logic1": 1.0, "remote": 0.0}
    assert sum(grid(base).values()) == pytest.approx(0.82)
    uniform = {**base, "logic0": 5.0, "logic1": 5.0}
    assert sum(grid(uniform).values()) == pytest.approx(0.50)
    local = {**base, "adapter0": 2.0}
    remote = {**base, "remote": 2.0}
    assert sum(grid(local).values()) == pytest.approx(1.22)
    assert grid(remote) == grid(base)
    assert set(grid(local)) == {"logic0", "adapter0", "logic1"}
    # A 10 W die and a 2 W endpoint are on opposite sides of
    # this cap depending on whether the endpoint shares the die supply.
    cap_w = 13.2
    assert 12 + grid_loss_w(grid.delivery, 10) < cap_w
    assert 12 + grid_loss_w(grid.delivery, 12) > cap_w


def test_unplaced_transport_bound_loads_every_rank_before_squaring():
    from noblewoods.power_delivery import ScheduledGrid

    delivery = {"vdd_v": 1.0, "loop_resistance_ohm": 0.01, "peak_drop_ohm": 0.02, "die": "logic"}
    targets = {"host:logic": {0: {"logic0": 1, "adapter0": 1}, 1: {"logic1": 2}}}
    placed = PlacedGrid(delivery, targets)
    bounded = PlacedGrid(delivery, targets, transport_w=2.0)
    base = {"logic0": 9.0, "adapter0": 0.0, "logic1": 1.0}
    # The bound joins each rank's placed load before the square: 0.01 x (11² + 3²) W.
    assert bounded.loads(base) == {0: 11.0, 1: 3.0}
    assert bounded.loads(base, transport=False) == placed.loads(base)
    assert sum(bounded(base).values()) == pytest.approx(1.30)
    assert sum(bounded(base).values()) > sum(placed(base).values())
    # Only the loss is placed, on the supplied blocks by area.
    assert set(bounded(base)) == {"logic0", "adapter0", "logic1"}
    heat = bounded(base)
    rows = bounded.summarize({block: base[block] + heat[block] for block in heat}, heat, base)
    assert rows[0]["pre_grid_load_w"] == pytest.approx(11.0)
    assert rows[0]["grid_loss_w"] == pytest.approx(1.21)
    # The bound is counted as load, not as placed standby.
    assert rows[0]["standby_grid_loss_w"] == pytest.approx(0.0)
    # Scheduled visits carry joules, so the watt bound joins only the standby the visits sit on.
    schedule = ScheduledGrid(bounded, 1.0, [(0.0, 0.5, {"logic0": 4.0})], 2)
    assert schedule.mean == {0: pytest.approx(4.0), 1: 0.0}
    (_, _, first), (_, _, second) = schedule.heat_visits({"logic0": 1.0})
    assert sum(first.values()) == pytest.approx(0.5 * 0.01 * ((1 + 2 + 8) ** 2 + 2 ** 2))
    assert sum(second.values()) == pytest.approx(0.5 * 0.01 * ((1 + 2) ** 2 + 2 ** 2))


def test_kernel_grid_bound_checks_rank_skew_when_stage_totals_balance(monkeypatch, tmp_path):
    monkeypatch.setattr(hotspot, "available", lambda: True)

    def solve(model, watts, *, stack_override=None):
        stack, blocks, _ = model.geometry
        model.grid_evaluations += 1
        return {"grid": [stack.grid_rows, stack.grid_cols], "margin_c": 20,
                "tj_c": {"compute": 55}, "limiting": "compute", "ambient_c": 25,
                "block_temperature_c": dict.fromkeys(blocks, 55),
                "block_assignments": blocks, "power_on_stack_w": watts}

    monkeypatch.setattr(PackageThermal, "solve", solve)
    hardware = yaml.safe_load((EXAMPLE.parents[1] / "systems" / "package_network_hardware.yaml").read_text())
    declaration = yaml.safe_load(EXAMPLE.read_text())["hardware"]["power_delivery"]
    hardware["power_delivery"] = {**declaration, "die": "compute"}
    hardware["system"]["packages"] = 4
    hardware["system"]["network_levels"] = hardware["system"]["network_levels"][:2]
    hardware["power_limit_scope"] = "kernel"
    table = json.loads(EXAMPLE.with_name("package_network_reduce.json").read_text())
    table["meta"]["parallelism"]["tp"] = 4
    exchange, = table["ops"]
    payload = exchange["collective_bytes"]
    table["ops"] = [{**exchange, "name": name, "collective": "all_to_all", "accesses": []}
                    for name in ("exchange_first", "exchange_second")]
    table["meta"]["collectives"] = {
        op["name"]: {"group_size": 2, "participants": [ranks], "payload_bytes": payload,
                     "traffic_bytes": [[0, payload], [payload, 0]]}
        for op, ranks in zip(table["ops"], ([0, 1], [2, 3]))
    }
    model = tmp_path / "complementary_exchanges.json"
    model.write_text(json.dumps(table))
    config = {"hardware": hardware, "workload": {"model": str(model)}}
    result = evaluate_config(config, detail=True)
    assert result["results"]["feasible"] is True
    thermal = result["constraints"]["thermal"]
    delivery = thermal["power_delivery"]
    ranks = thermal["package_network_power"]["network_dynamic_j_by_rank"]
    assert set(ranks) == set(range(4))
    rank_j = sum(ranks[0].values())
    assert rank_j > 0
    assert [sum(row.values()) for row in ranks.values()] == pytest.approx([rank_j] * 4)
    first, second = result["report"]["ops"]
    assert first["time_s"] == pytest.approx(second["time_s"])
    assert first["energy_j"] == pytest.approx(rank_j / 2)
    assert second["energy_j"] == pytest.approx(rank_j / 2)

    # Each rank pays its entire stage network demand in one of the two kernels.
    # The placed pre-grid static ledger already includes the always-clocked arrays.
    clock_w = sum(joules for term, joules in result["constraints"]["energy_j_per_rank"].items()
                  if term.startswith("clock:")) / result["results"]["step_time_s"]
    static_w = thermal["max_active_pre_grid_static_w"]
    assert 0 < clock_w <= static_w
    mean_w = static_w + first["energy_j"] / first["time_s"]
    peak_w = static_w + rank_j / first["time_s"]
    drop = delivery["peak_drop_ohm"] * peak_w / delivery["vdd_v"]
    board_w = peak_w + delivery["loop_resistance_ohm"] * (peak_w / delivery["vdd_v"]) ** 2
    assert delivery["dc_drop_check_v"] == pytest.approx(drop)
    assert thermal["board_power_w_per_rank"] == pytest.approx(board_w)
    mean_drop = delivery["peak_drop_ohm"] * mean_w / delivery["vdd_v"]
    dc_budget = (mean_drop + drop) / 2
    mean_board_w = mean_w + grid_loss_w(delivery, mean_w)
    cap_w = (mean_board_w + board_w) / 2

    step = deepcopy(config)
    step["hardware"]["power_limit_scope"] = "step"
    step_result = evaluate_config(step)
    assert step_result["constraints"]["energy_j_per_rank"] == result["constraints"]["energy_j_per_rank"]
    assert step_result["constraints"]["thermal"]["power_delivery"]["grid_heat_w_by_block"] == (
        delivery["grid_heat_w_by_block"])

    capped = deepcopy(config)
    capped["hardware"]["power_limit_w"] = cap_w
    capped_result = evaluate_config(capped, detail=True)
    capped_thermal = capped_result["constraints"]["thermal"]
    nominal = capped_thermal["clock_search"]["trials"][0]
    assert nominal["factor"] == 1.0 and nominal["board_limit_exceeded"] is True
    # A lower shared clock cools the die below the cap.
    assert capped_result["results"]["feasible"] is True
    assert capped_thermal["operating_clock_factor"] < 1
    assert "power limit" in capped_thermal["clock_domain"]["binding"]
    assert capped_thermal["board_limit_exceeded"] is False
    assert capped_thermal["board_power_w_per_rank"] <= cap_w
    # Both kernels are link-bound, so the throttled clock leaves their time unchanged.
    for slow, fast in zip(capped_result["report"]["ops"], (first, second)):
        assert slow["bound_by"] == fast["bound_by"] == "interconnect"
        assert slow["clock_factor"] == capped_thermal["operating_clock_factor"]
        assert slow["time_s"] == pytest.approx(fast["time_s"])
    assert capped_result["results"]["step_time_s"] == pytest.approx(result["results"]["step_time_s"])

    hardware["power_delivery"]["max_dc_drop_fraction"] = dc_budget / delivery["vdd_v"]
    rejected = evaluate_config(config)
    assert rejected["results"]["feasible"] is False
    assert rejected["results"]["power_w"] is None
    assert rejected["constraints"]["thermal"]["power_delivery"]["dc_drop_status"] == "over budget"


def test_routed_stage_withholds_grid_and_cap_with_unplaced_endpoint_loads(monkeypatch, tmp_path):
    from test_routed_pipeline import _tiny_dense_model

    monkeypatch.setattr(hotspot, "available", lambda: True)
    hardware = yaml.safe_load((EXAMPLE.parents[1] / "systems" / "package_network_hardware.yaml").read_text())
    declaration = yaml.safe_load(EXAMPLE.read_text())["hardware"]["power_delivery"]
    hardware["power_delivery"] = {**declaration, "die": "compute"}
    hardware["power_limit_w"] = 60
    config = {"hardware": hardware, "workload": {"model": str(_tiny_dense_model(tmp_path)), "context": 4,
              "parallelism": {"tp": 1, "pp": 3}}}
    result = evaluate_config(config)
    assert result["results"]["feasible"] is None
    assert result["constraints"]["energy_j_system"] is None
    for stage in result["constraints"]["stage_constraints"]:
        constraints = stage["constraints"]
        assert constraints["thermal"]["power_delivery"]["status"] == "unqualified"
        assert "joint endpoint load" in constraints["thermal"]["power_delivery"]["reason"]
        assert constraints["board_power_constraint"]["status"] == "unchecked"


def test_lossless_step_dimensions_and_scaling():
    base = first_droop(100, 0.5, 0.05, 30)
    step = first_droop(100, 1, 0.05, 30)
    assert step["decap_nf"] == pytest.approx(4 * base["decap_nf"])
    assert step["decap_area_mm2"] == pytest.approx(4 * base["decap_area_mm2"])
    assert step["first_peak_ns"] == pytest.approx(2 * base["first_peak_ns"])


def test_derived_pad_fields_heat_the_supplied_dies_once(monkeypatch):
    monkeypatch.setattr(hotspot, "available", lambda: True)

    def solve(model, watts, *, stack_override=None):
        stack, blocks, _ = model.geometry
        return {"grid": [stack.grid_rows, stack.grid_cols], "margin_c": 20, "tj_c": {"logic": 55},
                "limiting": "logic", "ambient_c": 25, "block_temperature_c": dict.fromkeys(blocks, 55),
                "block_assignments": blocks, "power_on_stack_w": watts}

    monkeypatch.setattr(PackageThermal, "solve", solve)
    config = yaml.safe_load((EXAMPLE.parent / "packaging" / "hybrid_bond_3d.yaml").read_text())
    config["workload"] = {"model": str(EXAMPLE.with_name("causal_attention.json"))}
    config.pop("options")
    config["hardware"].pop("power_limit_w")
    config["hardware"]["thermal"]["model"] = "hotspot"
    # The example leaves HBM standby uncharacterized. Hold it fixed so the
    # package ledger, and the grid heat under test, is complete.
    config["hardware"]["asserted"] = {
        "links.hbm_attachment.leakage_w_per_lane": {
            "value": 1e-4, "source": "Synthetic HBM endpoint standby for the pad-field fixture.",
            "scope": "links.hbm_attachment"},
        "memory.hbm.leakage_w": {
            "value": 1, "source": "Synthetic HBM device standby for the pad-field fixture.", "scope": "memory.hbm"},
    }
    active = evaluate_config(config)
    thermal = active["constraints"]["thermal"]
    assert set(thermal["pdn_grid_loss"]) == {"logic", "sram_die"}
    energy = active["constraints"]["energy_j_per_rank"]
    pdn = json.loads((EXAMPLE.parents[2] / "data" / "derivations" / "pdn.json").read_text())
    reference_density = pdn["reference_tile"]["design_w_per_mm2"]
    for die, delivery in thermal["pdn_grid_loss"].items():
        heat = delivery["grid_heat_w_by_block"]
        assert all(f"host:{die}" in thermal["block_assignments"][block]["inputs"] for block in heat)
        load = math.fsum(thermal["power_on_stack_w"][block] - watts for block, watts in heat.items())
        area = next(row["area_mm2"] for row in config["hardware"]["dies"] if row["name"] == die)
        option = next(row for row in pdn["options"] if row["option"] == delivery["option"])
        loss = option["loss_w_per_mm2"]["die_grid"] * area * (load / area / reference_density)**2
        assert loss > 0
        assert sum(heat.values()) == pytest.approx(loss)
        stage_s = thermal["energy_balance"]["stage_interval_s"]
        assert energy[f"grid_loss:{die}"] + energy[f"static:grid_loss:{die}"] == pytest.approx(loss * stage_s)
    assert thermal["ledger_power_w_per_package"] == pytest.approx(thermal["power_map_power_w_per_package"])

    declared = yaml.safe_load(EXAMPLE.read_text())["hardware"]["power_delivery"]
    del declared["first_droop"]
    config["hardware"]["power_delivery"] = declared
    explicit = evaluate_config(config)["constraints"]["thermal"]
    assert set(explicit["pdn_grid_loss"]) == {"sram_die"}
    assert explicit["power_delivery"]["die"] == "logic"


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot binary not installed")
def test_generated_package_grid_conserves_heat_at_production_mesh():
    result = evaluate_config(EXAMPLE)
    thermal = result["constraints"]["thermal"]
    delivery = thermal["power_delivery"]
    assert result["results"]["feasible"] is True
    assert thermal["model"] == "hotspot"
    assert thermal["grid_evaluations"] > 0
    assert delivery["dc_drop_status"] == "within budget"
    added = math.fsum(delivery["grid_heat_w_by_block"].values())
    assert added > 0
    assert delivery["rank_power"][0]["grid_loss_w"] == pytest.approx(added)
    assert thermal["ledger_power_w_per_package"] == pytest.approx(thermal["power_map_power_w_per_package"])
    energy = thermal["energy_balance"]
    assert energy["report_j_installed"] == pytest.approx(energy["mapped_stage_j_installed"], rel=1e-8)


def test_transport_grid_loss_disclosure(capsys):
    from noblewoods.cli import _print_thermal_constraints

    load = {"w_per_rank": 2.5, "classification": "upper bound", "basis": "Endpoint load on the supplied die."}
    for constraints in ({"thermal": {"grid_transport_bound": load}},
                        {"grid_transport_bounds": [{**load, "stage": 1}]}):
        _print_thermal_constraints(constraints)
        text = capsys.readouterr().out
        assert "Grid loss includes transport [upper bound] 2.5 W per rank" in text
        assert load["basis"] in text
