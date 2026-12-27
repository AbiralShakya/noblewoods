"""repro/split_by_node: the bus is sized on the die it is on, the timing pass adds up a path as a pencil does, and the page's tables are the stored runs."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro/split_by_node"))
import synth  # noqa: E402

_spec = importlib.util.spec_from_file_location("split_by_node_run", ROOT / "repro/split_by_node/run.py")       # by path: several studies have a run.py
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


@pytest.mark.parametrize("die, sides", [(201.64, 1), (400.0, 1), (840.0, 1), (201.64, 2), (840.0, 2)])
def test_the_bus_has_the_wires_of_half_its_own_die_side(die, sides):
    from vlsr import fabric_routes, node_scaling
    held = fabric_routes.controller_route, dict(fabric_routes.CROSS_SECTION_UM)
    with run.on_die(die, sides), node_scaling.use(7):
        _, wires = fabric_routes.controller_route("bus", 840.0, 32, 0.19, 1e14, 7.25)
    assert wires["lane_count"] == pytest.approx(sides * die ** 0.5 * 1e3 * 0.5 / 0.32, rel=1e-3)
    assert held == (fabric_routes.controller_route, dict(fabric_routes.CROSS_SECTION_UM))                 # nothing is left behind


def test_an_array_has_a_region_of_its_own_and_all_its_ports():
    o = run.design(arrays=24, ports=64)["overrides"]
    assert o["hardware.tiers.local.regions"] == 24 and o["hardware.tiers.local.active_banks_per_region"] == 64
    o = run.design(arrays=24, ports=64, regions=8)["overrides"]
    assert o["hardware.tiers.local.regions"] * o["hardware.tiers.local.active_banks_per_region"] == 24 * 64


LIB = """library (t) { time_unit : "1ps"; capacitive_load_unit (1, ff);
lu_table_template (g) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("10, 20"); index_2 ("1, 3"); }
cell (INV) { area : 1.0; pin (A) { direction : input; capacitance : 2.0; }
 pin (Y) { direction : output; timing () { related_pin : "A"; timing_sense : negative_unate; cell_rise (g) { values ("4, 8", "5, 9"); } rise_transition (g) { values ("10, 10", "10, 10"); }
 cell_fall (g) { values ("4, 8", "5, 9"); } fall_transition (g) { values ("10, 10", "10, 10"); } } } }
cell (DFF) { area : 5.0; pin (D) { direction : input; capacitance : 1.0; } pin (QN) { direction : output; } } }
"""


def test_two_inverters_take_what_the_table_says(tmp_path):
    lib = tmp_path / "t.lib"
    lib.write_text(LIB)
    net = {"modules": {"m": {"cells": {"a": {"type": "INV", "connections": {"A": [1], "Y": [2]}}, "b": {"type": "INV", "connections": {"A": [2], "Y": [3]}}, "r": {"type": "DFF", "connections": {"D": [3], "QN": [4]}}}}}}
    # first: 20 ps edge into 2 fF, half way from 5 to 9; second: 10 ps edge into 1 fF of register and 1 fF of load, half way from 4 to 8
    assert synth.slowest(net, [lib], "m", slew=20.0, load=1.0)[0] == pytest.approx(7.0 + 6.0)


def test_the_page_shows_the_stored_runs():
    page = (ROOT / "docs/results/split_by_node.md").read_text()
    for name, table in run.tables().items():
        assert re.search(rf"<!-- table:{name} -->\n\n(.*?)\n\n<!-- end -->", page, re.S)[1] == table, name
