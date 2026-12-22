"""Whole-chip overheads of a placed design, assembled analytically from its floorplan.

The compute banks are characterized blocks (meshes assembled from routed Gemmini blocks and routed
FPnew banks), whose own clock trees are already in their idle energy. The chip adds the clock
distribution that reaches every bank from the die's clock entry. The tree is the shared buffered
region-halving H-tree of vlsr.clock_htree, the same construction as each tile's tree: a trunk from the
clock entry to the centre of the bank pins' bounding region, branch points at the centres of the halved
regions, and leaf arms to the pins. Sinks off their half's centre get longer leaf arms, which is the tree's
skew. CLKBUF_X3 stages, and the BUF_X1-X32 repeaters that repair the trunk and the bank-pin arms, are timed from the Nangate45 Liberty view on the setRC clock layer; energy, leakage and
area come from the same cells and wires. The means-and-medians tree (Jackson,
Srinivasan and Kuh, DAC 1990) remains for the geometric edge list.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from vlsr.clock_htree import clock_cell, clock_tree


def _centre(points):
    if not points:
        raise ValueError("clock tree: give at least one sink")
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


@dataclass(frozen=True, eq=False)
class ClockNode:
    position: tuple
    children: tuple = ()


def _clock_tree(points):
    here = _centre(points)
    if len(points) == 1:
        return ClockNode(here)
    spread = [max(p[i] for p in points) - min(p[i] for p in points) for i in (0, 1)]
    axis = 0 if spread[0] >= spread[1] else 1
    ordered = sorted(points, key=lambda p: (p[axis], p[1 - axis]))
    cut = len(ordered) // 2
    return ClockNode(here, (_clock_tree(ordered[:cut]), _clock_tree(ordered[cut:])))


def mmm_tree(points):
    """Geometric edges (parent, child) of a clock tree, rooted at the mean."""
    root = _clock_tree(list(points))
    edges = []

    def append_edges(node):
        for child in node.children:
            append_edges(child)
            edges.append((node.position, child.position))

    append_edges(root)
    return root.position, edges


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def clock_distribution(sinks, entry, clock_ghz, macros=()):
    """Price a clock tree from ``entry`` (mm) to every sink (mm) at ``clock_ghz`` around the placed ``macros``
    (x0, y0, x1, y1 mm); arrivals are rising edges."""
    if not sinks:
        raise ValueError("hardware.floorplan: no placed compute bank receives the chip clock")
    if isinstance(clock_ghz, bool) or not isinstance(clock_ghz, (int, float)) or not 0 < clock_ghz < math.inf:
        raise ValueError(f"clock tree: give a positive finite clock in GHz, got {clock_ghz!r}")
    cell = clock_cell()
    tree = clock_tree([(x * 1e3, y * 1e3, cell.input_ff) for x, y in sinks], (entry[0] * 1e3, entry[1] * 1e3),
                      blockages=[tuple(v * 1e3 for v in box) for box in macros], tritoncts=True)
    rise = tree["arrivals_rise_ps"]
    pj = tree["energy_pj_per_cycle"]
    return {
        "sinks": len(sinks), "wire_mm": tree["wire_um"] * 1e-3, "segments": tree["arms"],
        "clock_buffers": tree["buffers"], "buffer_cells": tree["buffer_cells"],
        "repair_buffers": tree["repair_buffers"],
        "repair_w": tree["repair_energy_pj_per_cycle"] * 1e-12 * clock_ghz * 1e9 + tree["repair_leakage_w"],
        "pj_per_cycle": pj, "dynamic_w": pj * 1e-12 * clock_ghz * 1e9,
        "leakage_w": tree["leakage_w"], "repeater_area_mm2": tree["buffer_area_mm2"],
        "insertion_delay_ns": max(rise) * 1e-3, "skew_ns": (max(rise) - min(rise)) * 1e-3,
        "arrivals_ns": [a * 1e-3 for a in rise], "clock_ghz": clock_ghz, "layer": cell.layer,
        "method": tree["method"],
    }


def chip_overheads(plan, compute_die, clock_ghz):
    """Overheads the chip adds on top of its characterized blocks, from the accepted floorplan."""
    die = plan["dies"][compute_die]
    # The chip assembly puts each bank's clock pin at the centre of its north edge.
    sinks = [(b["x_mm"] + b["width_mm"] / 2, b["y_mm"] + b["height_mm"])
             for key, b in die["blocks"].items() if key.startswith("array/")]
    entry = (die["width_mm"] / 2, die["height_mm"] / 2)
    macros = [(b["x_mm"], b["y_mm"], b["x_mm"] + b["width_mm"], b["y_mm"] + b["height_mm"])
              for b in die["blocks"].values()]
    clock = clock_distribution(sinks, entry, clock_ghz, macros)
    return {
        "clock_tree": clock,
        "power_grid": {"ir_drop_mv": None, "status": "not modelled: no power-grid model is attached; placeholder"},
        "charged": False,
        "scope": "Reported beside the block-sum ledger; not yet charged to step energy.",
    }
