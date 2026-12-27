"""The wires of the controller-to-array bus counted where they start: under the memory stacks (accuracy.bus_edge, docs/results/edge_wires.md).

A stack's wires leave its interface and controllers, a block as wide as the stack: straight in through its width, and sideways through its two ends. Checked against a routing bound on a grid
(repro/two_sides/wires.py). Without the option the engine counts wires along one whole side of the die, at a scaled node of the die before it shrank."""
from __future__ import annotations

import math
import re
from contextlib import contextmanager
from contextvars import ContextVar

from vlsr.default_assumptions import use_default
from vlsr.link_endpoint import phy_profiles
from vlsr.presets import HW_DIR
from vlsr.spec import load_yaml

# What the pass before this one found: the die's outline after scaling and its controllers' area. A chip is compiled again until they stand still, since both follow from the bus.
_drawn: ContextVar = ContextVar("bus_edge_drawn", default=None)
PASSES, STILL = 8, 1e-4


def policy():
    return load_yaml(HW_DIR.parent / "fabric" / "routes.yaml")["controller"]["stack_edge"]


def field_mm():
    from vlsr.fabric import catalog
    return catalog()["layout"]["scanner_field"]


def checked_outline(outline, where, area_mm2=None):
    """(width, height) in mm of a stated outline that one exposure can print, either way up. The memory stacks stand on the sides of that width."""
    if not isinstance(outline, (list, tuple)) or len(outline) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x < math.inf for x in outline):
        raise ValueError(f"{where}: give [width, height] in mm")
    width, height = map(float, outline)
    short, long = field_mm()["mm"]
    if min(width, height) > short or max(width, height) > long:
        raise ValueError(f"{where}: {width:g} x {height:g} mm does not fit a scanner's field of {short:g} x {long:g} mm")
    if area_mm2 is not None and abs(width * height / area_mm2 - 1) > 5e-3:
        raise ValueError(f"{where}: {width:g} x {height:g} mm is {width * height:.1f} mm² and the die's area_mm2 says {area_mm2:g}")
    return width, height


def sides_of(die):
    """(width, height) of a die: as stated, else a square of its area."""
    return tuple(die["outline_mm"]) if die.get("outline_mm") else (math.sqrt(die["area_mm2"]),) * 2


def stack_mm(technology):
    """Width of a stack along the die, JEDEC's largest."""
    found = re.match(r"hbm(\d)", technology)
    row = phy_profiles()["hbm"].get(f"hbm{found[1]}") if found else None
    if row is None:
        raise ValueError(f"accuracy.bus_edge: no stack width for {technology!r}")
    return row["stack_max_width_mm"]


def beside(host, tiers):
    return [t for t in tiers if t["host"] == host["name"] and t.get("edge_mm_per_host")]


def stack_beside(host, tiers):
    """Width of the stacks beside a die, where the bus is counted from them; else None."""
    from vlsr.accuracy import choice
    found = beside(host, tiers) if choice("bus_edge") == "stacks" else ()
    return max(stack_mm(t["technology"]) for t in found) if found else None


def along(width, stacks, stack, gap, controllers_mm2, phy_mm2):
    """[mm of wires' start on each side that carries stacks]. As few sides as hold them; two at most, since a third would run on the metals the first two spread on."""
    fit = math.floor((width + gap) / (stack + gap) + 1e-9)
    if fit < 1:
        raise ValueError(f"accuracy.bus_edge: a stack {stack:g} mm wide does not fit a side of {width:.2f} mm")
    sides = math.ceil(stacks / fit)
    if sides > 2:
        raise ValueError(f"accuracy.bus_edge: {stacks} stacks need {sides} sides of {width:.2f} mm; wires are counted for two opposite sides at most")
    deep = (phy_mm2 + controllers_mm2 / stacks) / stack
    each = [stacks // sides + (i < stacks % sides) for i in range(sides)]
    return [min(width, k * stack + (k - 1) * gap + 2 * deep) for k in each]


def edge(host, tiers):
    """Keywords of ``controller_route`` for this die: its own outline, and the mm its bus starts along. None on the first pass."""
    from vlsr.accuracy import choice
    from vlsr.fabric import catalog
    drawn = _drawn.get()
    if not drawn:
        return {}
    width = drawn["width_mm"]
    if choice("bus_edge") == "outline":
        return {"area_mm2": drawn["area_mm2"], "edge_mm": (width,)}
    found = beside(host, tiers)
    if not found:
        raise ValueError("accuracy.bus_edge: stacks needs a memory stack beside the die")
    p, gap = policy(), catalog()["layout"]["interposer_device_clearance_mm"]
    phy = use_default("fabric.controller_route.stack_edge.phy_mm2", p["phy_mm2"], "mm²", p["source"])
    return {"area_mm2": drawn["area_mm2"], "edge_mm": tuple(along(width, sum(t["instances"] for t in found), stack_beside(host, tiers), gap, drawn["controllers_mm2"], phy))}


def settle(compile_once):
    """``compile_once()`` again until the die its bus was counted on is the die it gives."""
    from vlsr.accuracy import choice
    if not choice("bus_edge") or _drawn.get() is not None:
        return compile_once()
    if not choice("bus_cross_section"):
        raise ValueError("accuracy.bus_edge: needs accuracy.bus_cross_section, the metals the bus crosses the edge on")
    drawn = {}
    for _ in range(PASSES):
        with _using(drawn):
            hw = compile_once()
        die = next(d for d in hw.meta["fabric"]["dies"] if d["role"] == "logic")
        new = {"area_mm2": die["area_mm2"], "width_mm": sides_of(die)[0], "controllers_mm2": die["placement_budget"].get("controller_core_mm2", 0.0)}
        if drawn and all(abs(new[k] - drawn[k]) <= STILL * max(new[k], 1e-9) for k in new):
            return hw
        drawn = new
    raise ValueError("accuracy.bus_edge: the die's outline and its bus did not settle")


@contextmanager
def _using(drawn):
    token = _drawn.set(drawn)
    try:
        yield
    finally:
        _drawn.reset(token)
