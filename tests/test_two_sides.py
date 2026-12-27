"""repro/two_sides: the routing bound against sums done by hand, and the page against the stored runs."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy", reason="repro/two_sides finds how many wires fit with scipy's linprog; pip install -e '.[test]' brings it")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro/two_sides"))
import wires as w  # noqa: E402

_spec = importlib.util.spec_from_file_location("two_sides_run", ROOT / "repro/two_sides/run.py")       # by path: several studies have a run.py
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


def test_a_source_along_the_whole_side_gives_the_engines_count():
    r = w.solve(29.0, 29.0, [("bottom", 0)], w.slots(29.0, 29.0, (4, 4, 4), (2.0, 0.0)), step=2.0, spread=True, length=False)
    assert r["wires"] == pytest.approx(w.engine(29.0, 45), rel=1e-6)


@pytest.mark.parametrize("name, node", [("45 nm, 29.0 x 29.0, two sides", 45), ("45 nm, 26.0 x 32.3, two sides", 45), ("7 nm, 840, two sides", 7)])
def test_two_stacks_bring_in_their_width_and_the_ends_of_their_controllers(name, node):
    tech = w.NODES[node]
    by_hand = 2 * w.SHARE * (tech["up"] * w.STACK + 2 * tech["side"] * w.depth(node))
    assert w.solve(**w.cases()[name], step=2.0, length=False)["wires"] == pytest.approx(by_hand, rel=1e-3)


def test_the_middle_is_as_full_as_the_edge_and_no_fuller():
    r = w.solve(14.2, 14.2, [("bottom", 0), ("top", 0)], w.slots(14.2, 14.2, (4, 4), (1.0, 1.0)), node=7, step=2.0, spread=True)
    assert r["wires"] == pytest.approx(2 * w.engine(14.2, 7), rel=1e-6) and r["middle_share"] == pytest.approx(0.5, rel=0.02)


@pytest.mark.parametrize("layers, node", [("m8_m10", None), ("asap7_m9", 7)])
def test_the_engine_gets_the_wires_it_is_given_and_its_own_back(layers, node):
    from vlsr import fabric_routes, node_scaling
    before = fabric_routes.controller_route, dict(fabric_routes.CROSS_SECTION_UM)
    with run.bus(32496, layers), node_scaling.use(node):
        _, d = fabric_routes.controller_route("bus", 840.0, 11, 0.166, 1e14, 14.2)
    assert d["lane_count"] == pytest.approx(32496, abs=11)
    assert before == (fabric_routes.controller_route, dict(fabric_routes.CROSS_SECTION_UM))


def test_the_page_shows_the_stored_runs():
    text = (ROOT / "docs/results/two_sides.md").read_text()
    for name, table in run.tables().items():
        assert re.search(rf"<!-- table:{name} -->\n\n(.*?)\n\n<!-- end -->", text, re.S)[1] == table, name
