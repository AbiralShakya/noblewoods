"""Whole-chip analytical model: its stack agrees with the OpenROAD assembly, and each part behaves as derived."""

import gzip
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

from noblewoods import chip_model as cm
from silicon.tech import load_tech

REPO = Path(__file__).resolve().parents[1]
CHIP = REPO / "physical" / "openroad" / "chip"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, CHIP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_chip = _load("make_chip")


@pytest.fixture(scope="module")
def inspect():
    with gzip.open(REPO / "data" / "chip" / "hbm_floorplan_inspect.json.gz", "rt") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def tech():
    return load_tech("45nm")


def test_stack_matches_the_openroad_scripts():
    stack = cm.load_stack()
    pdn = (CHIP / "chip_pdn.tcl").read_text()
    for s in [stack["power_grid"]["straps"]] + stack["power_grid"]["core_straps"]:
        layer = "metal" + s["layer"][1:]
        found = re.search(r"-layer \{%s\} -width \{([\d.]+)\} -pitch \{([\d.]+)\} -offset \{([\d.]+)\}" % layer, pdn)
        assert found and [float(v) for v in found.groups()] == [s["width_um"], s["pitch_um"], s["offset_um"]]
    pins = stack["power_grid"]["block_pins"]
    assert (pins["width_um"], pins["pitch_um"], pins["offset_um"]) == (
        make_chip.POWER_WIDTH_UM, make_chip.POWER_PITCH_UM, make_chip.POWER_PITCH_UM / 2)
    lef = make_chip.lef({"b": {"name": "b", "x": 0, "y": 0, "w": 50.0, "h": 50.0, "pins": [], "clock": False}}, 0)
    assert re.findall(r"LAYER (metal\d+) ;\n      RECT 0 0", lef) == stack["routing"]["macro_obstructs"]


def test_assembly_encloses_edge_blocks_with_manufacturing_grid_bounds():
    die, core = make_chip.floorplan_bounds(32307.6923077, 26000)
    step = make_chip.MANUFACTURING_GRID_UM
    assert all(coordinate % step == 0 for coordinate in (*die, *core))
    assert die[0] == die[1] == 0
    assert die[0] < core[0] and die[1] < core[1]
    assert die[2] > core[2] and die[3] > core[3]
    assert core[2] - core[0] >= 32307.6923077
    assert core[3] - core[1] >= 26000


def test_bank_power_and_wires_match_the_assembly(inspect):
    plan, logic = inspect["fabric"]["floorplan"], inspect["fabric"]["logic"]
    _, _, blocks, nets, skipped, power, _ = make_chip.build(inspect)
    assert cm.bank_peak_power_w(logic) == pytest.approx(power, rel=1e-12)
    routes = cm.die_routes(plan, "logic")
    assert not skipped and len(routes) == len(nets)
    assert len(nets) == 272
    assert sum(r["wires"] for r in routes) == sum(n["wires"] for n in nets) == 4160
    assert cm.global_wiring(plan, "logic", cm.load_stack())["signal_wire_mm"] == pytest.approx(79775.2)
    verilog = make_chip.verilog(blocks, nets)
    instances = dict(re.findall(r" u_(\w+) \(([^\n]*)\);", verilog))
    for net in nets:
        row = plan["routes"][net["route"]]
        assert net["from"] == row.get("from_block", row["from"])
        assert net["to"] == row["to"]
        for bit, (source, sink) in enumerate(net["names"]):
            wire = f"n{net['route']}_{bit}"
            assert f".{source}({wire})" in instances[blocks[net["from"]]["name"]]
            assert f".{sink}({wire})" in instances[blocks[net["to"]]["name"]]
    for b in blocks.values():
        for side in "WESN":
            offsets = sorted(p[3] for p in b["pins"] if p[2] == side)
            assert all(high - low >= make_chip.PIN_SIZE_UM for low, high in zip(offsets, offsets[1:]))
            layer = "metal5" if side in "WE" else "metal6"
            origin = make_chip.track_origin(b, side, layer)
            for offset in offsets:
                index = (offset - origin) / make_chip.PIN_PITCH_UM[layer]
                assert index == pytest.approx(round(index), abs=1e-9)


def test_track_capacity_by_hand():
    stack = cm.load_stack()
    over = cm.track_capacity(stack, True)
    # metal7 (0.8 um, 25 % withheld, straps 2 x 1.4 um per 30 um) and metal9 (1.6 um)
    assert over["x"] == pytest.approx(0.75 / 0.8 * (1 - 2 * 1.4 / 30) + 0.75 / 1.6)
    # metal6 (block pins 2 x 2 um per 40 um), metal8, metal10
    assert over["y"] == pytest.approx(0.75 / 0.28 * (1 - 2 * 2 / 40) + 0.75 / 0.8 + 0.75 / 1.6)


def test_rudy_spreads_a_straight_bus_over_one_tile_row():
    stack = cm.load_stack()
    plan = {"dies": {"d": {"width_mm": 2.0, "height_mm": 1.0, "blocks": {}}},
            "routes": [{"host": "d", "family": "bus", "lane_count": 50, "from_mm": [0.0, 0.55], "to_mm": [2.0, 0.55]}]}
    w = cm.global_wiring(plan, "d", stack, tile_um=100.0)
    assert w["signal_wire_mm"] == pytest.approx(50 * 2.0)
    free = cm.track_capacity(stack, False)["x"]
    # 50 wires over a 100 um tall box: 0.5 tracks per um against the free capacity
    assert w["peak_demand_over_capacity"]["x"] == pytest.approx(0.5 / free)
    assert w["peak_demand_over_capacity"]["y"] == 0


def test_block_drop_is_linear_in_power_and_skips_unloaded_blocks(tech):
    stack, pads = cm.load_stack(), cm.pad_lattice()
    one = cm.block_drop(tech, stack, pads, 1.0, 10.0)
    two = cm.block_drop(tech, stack, pads, 2.0, 10.0)
    assert two["max_one_net_mv"] == pytest.approx(2 * one["max_one_net_mv"])
    assert two["vdd_loss_w"] == pytest.approx(4 * one["vdd_loss_w"])
    die = {"blocks": {"a": {"width_mm": 2, "height_mm": 5}, "b": {"width_mm": 1, "height_mm": 1}}}
    grid = cm.power_grid(die, {"a": 1.0, "b": 0.0}, tech, stack, pads)
    assert grid["loaded_blocks"] == 1 and grid["worst_block"] == "a"


def test_mesh_star_load_is_below_uniform_and_linear(tech):
    stack, pads = cm.load_stack(), cm.pad_lattice()
    uniform = cm.pad_cell_mesh(tech, stack, pads, 8e-8, pin_x0_um=20.0, load="uniform")
    star = cm.pad_cell_mesh(tech, stack, pads, 8e-8, pin_x0_um=20.0, load="star")
    double = cm.pad_cell_mesh(tech, stack, pads, 16e-8, pin_x0_um=20.0, load="star")
    assert 0 < star["max_v"] < uniform["max_v"]
    assert double["max_v"] == pytest.approx(2 * star["max_v"])
    assert star["base_v"] == pytest.approx(star["max_v"], rel=1e-3)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_mesh_solver_agrees_with_ngspice(tech):
    from noblewoods.derivations.pdn import _ngspice

    stack, pads = cm.load_stack(), cm.pad_lattice()
    for load in ("uniform", "star"):
        r = cm.pad_cell_mesh(tech, stack, pads, 8e-8, pin_x0_um=20.0, terminal_y0_um=7.0, load=load)
        v, _ = _ngspice(r["netlist"])
        assert max(-x for k, x in v.items() if k.startswith("v(n")) == pytest.approx(r["max_v"], rel=1e-6)


def test_whole_chip_reports_and_declines_other_technologies(inspect):
    plan, logic = inspect["fabric"]["floorplan"], inspect["fabric"]["logic"]
    clock = plan["chip_overheads"]["clock_tree"]
    chip = cm.whole_chip(plan, "logic", clock, logic, "45nm")
    assert chip["global_wiring"]["clock_wire_mm"] == clock["wire_mm"]
    assert chip["power_grid"]["loaded_blocks"] == 8
    assert chip["floorplan"]["blocks"] == 28
    assert "status" in cm.whole_chip(plan, "logic", clock, logic, "7nm")


def test_committed_prediction_regenerates():
    from noblewoods.derivations.chip_grid import JSON_PATH, derive

    committed = json.loads(Path(JSON_PATH).read_text())
    fresh = json.loads(json.dumps(derive(spice=False)["prediction"]))
    assert fresh.keys() == committed["prediction"].keys()
    for key, value in fresh.items():
        if isinstance(value, str):
            assert value == committed["prediction"][key]
        elif isinstance(value, dict):
            assert value == pytest.approx(committed["prediction"][key], rel=1e-9)
        else:
            assert value == pytest.approx(committed["prediction"][key], rel=1e-9)


def test_cugr_omits_overflow_columns_when_edges_fit():
    collect_chip = _load("collect_chip")
    report = "CUGR congestion report:\nTotal       -     348.00   48.00   13.00   61.00   17.53"
    assert collect_chip.cugr_overflow(report) == (0, 0, 0)
    assert collect_chip.cugr_overflow(report + " 0.20 0.30 0.50") == (0.2, 0.3, 0.5)


def test_planes_and_waypoints_preserve_installed_conductors():
    from noblewoods.chip_routes import installed_routes

    route = {"host": "d", "family": "bus", "lane_count": 7,
             "from_mm": [0, 0], "via_mm": [[0, 1], [2, 1]], "to_mm": [2, 0], "length_mm": 4,
             "planes": [{"layer": "M7", "lanes_per_direction": 3, "lane_count": 3,
                         "link_model": {"shared_directions": True}},
                        {"layer": "M8", "lanes_per_direction": 2, "lane_count": 4,
                         "link_model": {"shared_directions": False}}]}
    plan = {"dies": {"d": {"width_mm": 2, "height_mm": 1, "blocks": {}}}, "routes": [route]}
    _, _, _, directions = next(installed_routes(plan, "d"))
    assert directions == [("INOUT", "INOUT", 3), ("OUTPUT", "INPUT", 2), ("INPUT", "OUTPUT", 2)]
    wiring = cm.global_wiring(plan, "d", cm.load_stack())
    assert wiring["wires"] == 7 and wiring["signal_wire_mm"] == pytest.approx(28)
    assert wiring["peak_demand_over_capacity"]["y"] > 0


def test_rudy_counts_two_half_tile_macros_as_one_covered_tile():
    stack = cm.load_stack()
    blocks = {str(i): {"x_mm": i * .05, "y_mm": 0, "width_mm": .05, "height_mm": .1} for i in range(2)}
    route = {"host": "d", "family": "bus", "lane_count": 100, "from_mm": [0, .05], "to_mm": [.1, .05]}
    plan = {"dies": {"d": {"width_mm": .1, "height_mm": .1, "blocks": blocks}}, "routes": [route]}
    wiring = cm.global_wiring(plan, "d", stack)
    assert wiring["peak_demand_over_capacity"]["x"] == pytest.approx(1 / cm.track_capacity(stack, True)["x"])


def test_periodic_mesh_rejects_large_noncommensurate_grid(tech):
    with pytest.raises(ValueError, match="periodic mesh: .* estimated nodes exceeds"):
        cm.pad_cell_mesh(tech, cm.load_stack(), cm.pad_lattice(), 1e-8, segment_um=29.99)
