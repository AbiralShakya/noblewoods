"""The bus's wires counted from the memory stacks, on the die as it is drawn (vlsr/bus_edge.py): against the routing bound of repro/two_sides, and that nothing moves without the option."""
import json
import math
from pathlib import Path

import pytest
import yaml

from vlsr import bus_edge, node_scaling
from vlsr import packaging_compare as pc
from vlsr.chipspec import ChipSpecError, compile_chip, runner
from vlsr.design import inspect_config

ROOT = Path(__file__).resolve().parents[1]
BOUND = json.loads((ROOT / "repro/two_sides/wires.json").read_text())


def spec(name="nw45_vlsr_realistic", stacks=2, outline=None, **accuracy):
    s = yaml.safe_load((ROOT / f"examples/chips/{name}.yaml").read_text())
    s["accuracy"] = {"use": "corrected", **accuracy}
    s["memory"]["hbm"]["stacks"] = stacks
    if outline:
        s["floorplan"]["outline_mm"] = outline
    return s


def compiled(s):
    """(die, bus) as the engine compiles them."""
    chip = compile_chip(s)
    e = chip.design_edits
    path = chip.base_path.with_name(f"{e.get('package_kind', chip.base_path.stem)}.yaml")
    with runner._design_scope(e), node_scaling.use(e.get("node_nm"), clock_basis=e.get("clock_basis")):
        d = pc._design(str(path), "decode", "shared", None, 1)
        runner._mutate(d, chip, str(ROOT / "data/models/qwen4_35b_a3b/config.json"))
        fabric = inspect_config(d, config_dir=path.parent)["fabric"]
    return fabric["dies"][0], fabric["controller_routes"]["logic"]


@pytest.mark.parametrize("name, width, stacks, node", [
    ("45 nm, 29.0 x 29.0 mm, one side", 29.0, 2, 45), ("45 nm, 32.3 x 26.0, one side", 32.3, 2, 45), ("45 nm, 26.0 x 32.3, two sides", 26.0, 2, 45), ("45 nm, 29.0 x 29.0, four stacks", 29.0, 4, 45),
    ("7 nm, 202, two sides", 14.2, 2, 7), ("7 nm, 400, two sides", 20.0, 2, 7), ("7 nm, 840, one side", 29.0, 2, 7), ("7 nm, 840, four stacks", 29.0, 4, 7)])
def test_the_count_is_the_routing_bounds(name, width, stacks, node):
    controllers, tracks = {45: (21.0, 1875.0), 7: (2.05, 3125.0)}[node]
    mm = bus_edge.along(width, stacks, bus_edge.stack_mm("hbm4_declared"), 0.5, stacks * controllers, bus_edge.policy()["phy_mm2"])
    assert 0.5 * tracks * sum(mm) == pytest.approx(BOUND[name.replace(" mm,", ",")]["wires"], rel=2e-3)


def test_stacks_that_do_not_fit_one_side_stand_on_two_and_never_on_three():
    count = lambda width, stacks: len(bus_edge.along(width, stacks, 12.8, 0.5, 40.0, 8.0))
    assert [count(w, 2) for w in (12.8, 26.0, 26.1, 33.0)] == [2, 2, 1, 1] and count(29.0, 3) == 2
    with pytest.raises(ValueError, match="does not fit a side"):
        count(12.7, 1)
    with pytest.raises(ValueError, match="two opposite sides at most"):
        count(20.0, 3)


def test_the_published_square_die_has_the_wires_it_had():
    (_, now), (_, new) = compiled(spec()), compiled(spec(bus_edge="stacks"))
    assert now["lane_count"] == new["lane_count"] == 27168 and now["area_mm2"] == new["area_mm2"] and "edge_mm" not in now
    assert new["edge_mm"] == pytest.approx([math.sqrt(840)])


def test_one_stack_brings_in_its_own_width_only():
    die, bus = compiled(spec(stacks=1, bus_edge="stacks"))
    deep = (8 + die["placement_budget"]["controller_core_mm2"]) / 12.8
    assert bus["lane_count"] == pytest.approx(937.5 * (12.8 + 2 * deep), abs=9) and bus["lane_count"] < 0.61 * compiled(spec(stacks=1))[1]["lane_count"]


def test_a_scaled_chip_has_the_bus_of_the_die_it_shrank_to():
    seven = {k: compiled(spec("nw7_vlsr_realistic", **a)) for k, a in (("now", {}), ("outline", {"bus_edge": "outline"}), ("stacks", {"bus_edge": "stacks"}))}
    side = math.sqrt(seven["now"][0]["area_mm2"])
    assert side == pytest.approx(14.2, abs=0.01) and all(d["area_mm2"] == seven["now"][0]["area_mm2"] for d, _ in seven.values())
    assert seven["now"][1]["lane_count"] == pytest.approx(math.sqrt(840) * 1562.5, rel=1e-3)             # the 45 nm die's side: the error
    assert seven["outline"][1]["lane_count"] == pytest.approx(side * 1562.5, rel=1e-3)
    assert seven["stacks"][1]["lane_count"] == pytest.approx(2 * side * 1562.5, rel=1e-3)


def test_a_filled_7_nm_die_settles_on_its_own_outline():
    s = spec("nw7_vlsr_realistic", bus_edge="stacks")
    s["compute"]["arrays"]["count"] = 16
    s["overrides"] = {"hardware.tiers.local.size": "4MiB", "hardware.tiers.local.regions": 16, "hardware.tiers.sram.size": "64MiB", "hardware.tiers.sram.regions": 16}
    die, bus = compiled(s)
    assert sum(bus["edge_mm"]) == pytest.approx(2 * min(math.sqrt(die["area_mm2"]), 12.8 + 2 * (8 + die["placement_budget"]["controller_core_mm2"] / 2) / 12.8), rel=1e-3)


@pytest.mark.parametrize("outline, wires", [([32.3, 26.0], 28700), ([26.0, 32.3], 32400)])
def test_the_printed_die_either_way_up(outline, wires):
    die, bus = compiled(spec(outline=outline, bus_edge="stacks"))
    assert die["area_mm2"] == pytest.approx(839.8) and bus["lane_count"] == pytest.approx(wires, rel=2e-3)
    sides = die["placement_budget"]["sides"]
    assert [len(sides[s]) for s in ("north", "south", "east", "west")] == ([2, 0, 0, 0] if outline[0] > 26.1 else [1, 1, 0, 0])
    assert compiled(spec(outline=outline))[1]["lane_count"] == pytest.approx(937.5 * outline[0], abs=9)      # without the option: one whole side of the die as stated


def test_a_7_nm_outline_is_the_dies_own_and_does_not_shrink():
    die, bus = compiled(spec("nw7_vlsr_realistic", outline=[20.0, 20.0], bus_edge="stacks"))
    assert die["area_mm2"] == 400.0 and die["node_scaling"]["limited_by"] == "outline_mm"
    assert bus["lane_count"] == pytest.approx(BOUND["7 nm, 400, two sides"]["wires"], rel=2e-3)
    with pytest.raises(ValueError, match="needs a side of 14.2"):
        compiled(spec("nw7_vlsr_realistic", outline=[14.0, 20.0]))


def test_what_is_refused():
    with pytest.raises(ChipSpecError, match="scanner's field of 26 x 33"):
        compile_chip(spec(outline=[29.0, 29.0]))
    with pytest.raises(ChipSpecError, match="width, height"):
        compile_chip(spec(outline=[29.0]))
    with pytest.raises(ValueError, match="needs accuracy.bus_cross_section"):
        compiled(spec(bus_edge="stacks", bus_cross_section=None))
    s = spec(outline=[26.0, 32.3])
    s["overrides"] = {"hardware.dies.logic.area_mm2": 700.0}
    with pytest.raises(ValueError, match="area_mm2 says 700"):
        compiled(s)
    assert compiled(spec(outline=[26.0, 33.0]))[0]["area_mm2"] == 858.0                                   # the field itself, over the round 850


def test_the_page_shows_the_stored_runs():
    import importlib.util
    import re
    found = importlib.util.spec_from_file_location("edge_wires_run", ROOT / "repro/edge_wires/run.py")           # by path: several studies have a run.py
    run = importlib.util.module_from_spec(found)
    found.loader.exec_module(run)
    text = (ROOT / "docs/results/edge_wires.md").read_text()
    for name, table in run.tables().items():
        assert re.search(rf"<!-- table:{name} -->\n\n(.*?)\n\n<!-- end -->", text, re.S)[1] == table, name


def test_corrected_leaves_it_out_and_says_so():
    from vlsr import accuracy
    assert all("bus_edge" not in accuracy.corrected(node) for node in (45, 7)) and "Not in corrected" in accuracy.OPTIONS["bus_edge"][1]
