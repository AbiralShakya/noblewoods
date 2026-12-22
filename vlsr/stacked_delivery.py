"""Controller-to-bank route length for memory stacked on the logic die (compact, unplaced floorplans).

A 2.5D memory enters the logic die at its edge, so the compact model routes every bank from the edge over
half the die side (``fabric_routes.controller_route``: 14.49 mm on an 840 mm^2 die). A stack bonded on top of
the logic die (``microbump_3d`` or ``hybrid_bond_3d`` attachment) delivers vertically into the logic under its
footprint instead. This module measures each bank's path from the geometry and returns the traffic-weighted
mean route length, which the existing wire-and-repeater model (``controller_route``) then prices for energy,
latency and track-limited bandwidth.

Geometry (every input is a stated design assumption, recorded in the route's assumptions):

1. **Die.** Square, side sqrt(area) (the compact model's convention).
2. **Banks.** ``banks`` equal rectangular cells tiling the die in the most-square rows x columns grid
   (8 banks: 2 rows x 4 columns). Each bank's port is its centre.
3. **Stacks.** ``instances`` footprints of ``device_outline_mm`` packed from the die origin in rows with
   the layout clearance between them: the same first-fit rule the thermal stack uses
   (``thermal_stack._bonded_device``), so the thermal and electrical models see one placement.
4. **Bump field.** The stack's signal bumps cover its whole footprint, and a bank's channels land at the
   footprint point nearest that bank (the controller assigns channels to banks by position).
5. **Path of one (bank, stack) pair.** Vertical through the bump (priced by the attachment, not here), then
   on the logic die: the Manhattan distance from the bank centre to the nearest footprint point (zero for a
   bank under the footprint) plus a local spread of half the bank cell's square-equivalent side,
   sqrt(area / banks) / 2, which is the compact model's half-side convention applied to one bank.
6. **Traffic.** ``mapping = "interleaved"`` (default, as the address map stripes across every stack's
   pseudochannels): each bank reads every stack equally. ``mapping = "nearest"``: each bank's data is placed
   in the stack nearest it (a data-placement policy: weights and KV are sharded per bank).

The route energy of a repeated wire is affine in length (a fixed boundary-flop term plus a per-mm term),
so pricing the mean length gives the mean energy exactly up to repeater rounding; the lane rate is checked
at the longest pair by the caller's test.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

MAPPINGS = ("interleaved", "nearest")

Rect = Tuple[float, float, float, float]   # x, y, width, height (mm)


def bank_grid(side_mm: float, banks: int) -> List[Rect]:
    """Most-square rows x columns tiling of a square die into ``banks`` cells (rows <= columns)."""
    if type(banks) is not int or banks < 1:
        raise ValueError("banks must be a positive integer")
    rows = max(r for r in range(1, int(math.isqrt(banks)) + 1) if banks % r == 0)
    cols = banks // rows
    w, h = side_mm / cols, side_mm / rows
    return [(c * w, r * h, w, h) for r in range(rows) for c in range(cols)]


def pack_stacks(side_mm: float, outline_mm: Sequence[float], count: int, gap_mm: float) -> List[Rect]:
    """First-fit packing of ``count`` footprints on the die, same rule as thermal_stack._bonded_device."""
    width, height = float(outline_mm[0]), float(outline_mm[1])
    placed: List[Rect] = []
    for _ in range(count):
        xs = sorted({0.0, *(x + w + gap_mm for x, _, w, _ in placed)})
        ys = sorted({0.0, *(y + h + gap_mm for _, y, _, h in placed)})
        spot = None
        for y in ys:
            for x in xs:
                if x + width > side_mm + 1e-9 or y + height > side_mm + 1e-9:
                    continue
                if all(_clearance((x, y, width, height), other) >= gap_mm - 1e-6 for other in placed):
                    spot = (x, y, width, height)
                    break
            if spot:
                break
        if spot is None:
            raise ValueError(f"{count} stacked footprints of {width:g} x {height:g} mm do not fit a {side_mm:g} mm die")
        placed.append(spot)
    return placed


def _clearance(a: Rect, b: Rect) -> float:
    dx = max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]), 0.0)
    dy = max(b[1] - (a[1] + a[3]), a[1] - (b[1] + b[3]), 0.0)
    if dx == 0.0 and dy == 0.0:
        overlap_x = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
        overlap_y = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
        return -1.0 if overlap_x > 0 and overlap_y > 0 else 0.0
    return max(dx, dy)


def lateral_mm(point: Tuple[float, float], rect: Rect) -> float:
    """Manhattan distance from a point to the nearest point of a rectangle (0 inside)."""
    x, y = point
    dx = max(rect[0] - x, 0.0, x - (rect[0] + rect[2]))
    dy = max(rect[1] - y, 0.0, y - (rect[1] + rect[3]))
    return dx + dy


def stacked_route(area_mm2: float, banks: int, outline_mm: Sequence[float], instances: int, gap_mm: float,
                  mapping: str = "interleaved") -> Dict[str, object]:
    """Per-bank stacked-memory paths and their traffic-weighted mean route length."""
    if mapping not in MAPPINGS:
        raise ValueError(f"stacked delivery mapping must be one of {MAPPINGS}")
    side = math.sqrt(area_mm2)
    cells = bank_grid(side, banks)
    stacks = pack_stacks(side, outline_mm, instances, gap_mm)
    local = math.sqrt(area_mm2 / banks) / 2
    rows = []
    for x, y, w, h in cells:
        centre = (x + w / 2, y + h / 2)
        lateral = [lateral_mm(centre, s) for s in stacks]
        if mapping == "interleaved":
            lengths = [local + d for d in lateral]
        else:
            lengths = [local + min(lateral)]
        rows.append({"centre_mm": centre, "under_stack": min(lateral) == 0.0, "lateral_mm": lateral,
                     "mean_route_mm": sum(lengths) / len(lengths), "max_route_mm": max(lengths)})
    mean = sum(r["mean_route_mm"] for r in rows) / len(rows)
    return {"route_length_mm": mean, "max_route_mm": max(r["max_route_mm"] for r in rows),
            "local_spread_mm": local, "banks": rows, "stacks_mm": stacks, "mapping": mapping,
            "edge_route_mm": side / 2,
            "assumptions": {
                "stacked_delivery": (
                    f"Stacked memory delivers into the logic die under its footprint: {instances} footprints of "
                    f"{outline_mm[0]:g} x {outline_mm[1]:g} mm packed first-fit with {gap_mm:g} mm clearance on the "
                    f"{side:.2f} mm die; {banks} banks on the most-square grid, port at each bank centre; a bank's "
                    "channels land at the footprint point nearest it; route = Manhattan lateral distance + half the "
                    f"bank's square-equivalent side ({local:.2f} mm); traffic '{mapping}'. Replace with a placed "
                    "floorplan (pin access, PHY bump map) when one exists."),
            }}
