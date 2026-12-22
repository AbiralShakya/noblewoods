"""Buffered clock trees over placed clock pins, used at both chip and tile scale.

Geometry follows the reference CTS (TritonCTS). Sinks are first gathered into leaf groups by median partition
(branch points at the bounding-box centres) while a group's passive pin and wire load stays within the CTS
leaf-group load of ten buffer inputs; a lone distant pin is its own group. The region-halving H-tree then runs
over the group centres. A trunk runs from the root to the centre of the groups' bounding region. Each region is then halved along its longer side, with a branch point at
the centre of each half, until a half holds one group, and a leaf arm runs from the last branch point to that
group centre. Every wire is on the clock routing layer with that layer's RC from the platform setRC
(set_wire_rc -clock).

Placed macros are blockages, as in the reference CTS, which reads them as placement blockages. A branch point
or multi-pin group centre that falls inside a macro moves to the nearest point outside every macro, and each arm runs
the shortest rectilinear path between its ends that keeps out of macro interiors (the Manhattan distance when a
monotone path is free, otherwise the detour around the macros); only an arm's end pin may lie on its own macro.
Repeater sites split that path, so no buffer sits on a macro.

Buffers are the library clock buffer (Nangate45 CLKBUF_X3). Each multi-pin leaf group has its leaf buffer at
the group centre, driving the group's wire and pins passively. Above the groups, buffers may sit at every
branch point, group centre and pin, at the start of every arm, and at the points that split each arm into
pieces no longer than the cell's least-delay repeater pitch on that layer. A bottom-up van Ginneken pass
chooses which of these sites to use. It works on pruned (load, delay) candidates with Elmore wires and the
Liberty delay. The chosen sites minimise the latest sink arrival while every stage stays within the library's
max_capacitance and max_transition. The root buffer drives the trunk.

The reference flow builds this tree from CLKBUF_X3 and then repairs the nets it leaves unbuffered (TritonCTS
-repair_clock_nets): the trunk from the clock entry and each arm that ends on a lone sink pin. Tile trees keep
every site CLKBUF_X3, the cell the SPICE benches check. A caller may give repair cells: then every repeater site
below a repair arm's start may hold any of them, the sites split the arm at the least-delay repeater pitch of the
smallest-pitch cell, and the same van Ginneken pass chooses each repair site's use and size.

The chip assembly's die tree (``tritoncts``) follows the reference flow's own rules instead
(data/openroad/openroad_clock_rules.json, from the OpenROAD source of the pinned image). TritonCTS ends its last
H-tree level at the centre of each one-sink region and buffers every H-tree arm with CLKBUF_X3 at its
characterized segment-slew spacing. The trunk and each wire from a region centre to its pin take the resizer's
repeaters from BUF_X1 to BUF_X32: placed from the load end every max wire length less its margin, each chosen by
target load, and moved off macros.

The tree is then timed one stage at a time from the Liberty cell_rise, cell_fall and transition
tables, using each stage's lumped load. Rise and fall input slews are carried between stages. Each wire path
adds its distributed Elmore delay (ln 2 RC) and its ln(7/3) RC slew. Energy per cycle is the switched wire,
buffer input and pin capacitance times Vdd² plus each buffer's Liberty internal energy at its slew and load,
with each buffer's own input capacitance. Leakage and area are the Liberty cell values for each buffer.
"""
from __future__ import annotations

import bisect
import dataclasses
import heapq
import json
from pathlib import Path
import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import count
from typing import Any, Dict, Iterable, List, Optional, Tuple

from vlsr._resources import resource_path
from vlsr.techpack import data_file

LN2 = math.log(2.0)
MAX_SPAN_UM = 150e3      # numerical: half a 300 mm wafer, along each axis
# TritonCTS reserves leaf groups at an electrical effort of ten before building the trunk.
# https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD/93e80ffb10/openroad/cts/src/SinkClustering.h#L117
CTS_CLUSTER_EFFORT = 10
METHOD = ("TritonCTS-style leaf groups (effort ten) with a leaf CLKBUF_X3 each and a region-halving H-tree "
          "over their centres; further CLKBUF_X3 sites chosen bottom-up for least latest arrival within the "
          "Liberty max_capacitance and max_transition; stages timed from the Nangate45 Liberty rise and "
          "fall tables with carried slew and distributed Elmore wire on the setRC clock layer; energy from the "
          "switched capacitance and Liberty internal energy, leakage and area from the cell.")
REPAIR_METHOD = METHOD.replace("max_transition; ", "max_transition; the trunk and lone-pin arms repaired with "
                               "Liberty repeaters sized and placed by the same pass; ")
TRITONCTS_METHOD = ("TritonCTS-style leaf groups (effort ten) with a leaf CLKBUF_X3 each and a region-halving H-tree "
                    "over their centres ending at each one-sink region centre; H-tree arms buffered with CLKBUF_X3 "
                    "at the TritonCTS segment-slew spacing; trunk and pin wires take the resizer's max-wire-length "
                    "BUF_X1-X32 repeaters, sized by target load and moved off macros "
                    "(data/openroad/openroad_clock_rules.json); stages timed from the Nangate45 Liberty rise and "
                    "fall tables with carried slew and distributed Elmore wire on the setRC clock layer; energy from "
                    "the switched capacitance and Liberty internal energy, leakage and area from the cell.")


@dataclass(frozen=True)
class ClockCell:
    """Liberty view of the clock buffer (ps, fF, nW, µm²) and the clock layer's wire RC (Ω/µm, fF/µm)."""

    name: str
    vdd: float
    input_ff: float
    max_load_ff: float
    max_transition_ps: float
    leakage_nw: float
    leakage_by_state_nw: Dict[str, float] = field(hash=False)
    area_um2: float
    slew_ps: Tuple[float, ...]
    load_ff: Tuple[float, ...]
    tables: Dict[str, Tuple[Tuple[float, ...], ...]] = field(hash=False)
    layer: str
    r_ohm_per_um: float
    c_ff_per_um: float
    slew_rc: float

    def lookup(self, name: str, slew_ps: float, load_ff: float) -> float:
        """Bilinear NLDM lookup, extrapolated linearly at the table edges like OpenSTA."""
        def bracket(axis, value):
            i = min(max(bisect.bisect_left(axis, value) - 1, 0), len(axis) - 2)
            return i, (value - axis[i]) / (axis[i + 1] - axis[i])

        i, u = bracket(self.slew_ps, slew_ps)
        j, w = bracket(self.load_ff, load_ff)
        t = self.tables[name]
        return ((1 - u) * (1 - w) * t[i][j] + u * (1 - w) * t[i + 1][j]
                + (1 - u) * w * t[i][j + 1] + u * w * t[i + 1][j + 1])

    def delay(self, slew_ps: float, load_ff: float) -> float:
        return (self.lookup("cell_rise", slew_ps, load_ff) + self.lookup("cell_fall", slew_ps, load_ff)) / 2

    def transition(self, slew_ps: float, load_ff: float) -> float:
        return max(self.lookup("rise_transition", slew_ps, load_ff), self.lookup("fall_transition", slew_ps, load_ff))

    def drives(self, slew_ps: float, load_ff: float, tau_ps: float) -> bool:
        """A stage fits the library when its load and its slowest far-end transition are within the limits."""
        return (load_ff <= self.max_load_ff
                and math.hypot(self.transition(slew_ps, load_ff), self.slew_rc * tau_ps) <= self.max_transition_ps)


def _view(d, wire) -> ClockCell:
    """A Liberty cell view ``d`` on the clock layer RC of ``wire``."""
    lo, hi = wire["slew_thresholds_pct"]
    ps = lambda rows: tuple(tuple(v * 1e3 for v in row) for row in rows)
    tables = {k: ps(d[f"{k}_ns"]) for k in ("cell_rise", "cell_fall", "rise_transition", "fall_transition")}
    tables["internal"] = tuple(tuple(row) for row in d["internal_fj_per_cycle"])
    return ClockCell(name=d["cell"], vdd=d["nom_voltage_v"], input_ff=d["input_capacitance_ff"],
                     max_load_ff=d["max_capacitance_ff"], max_transition_ps=d["default_max_transition_ns"] * 1e3,
                     leakage_nw=d["cell_leakage_nw"],
                     leakage_by_state_nw=dict(d["leakage_nw_by_state"]), area_um2=d["area_um2"],
                     slew_ps=tuple(v * 1e3 for v in d["index_slew_ns"]), load_ff=tuple(d["index_load_ff"]),
                     tables=tables, layer=wire["clock_layer"], r_ohm_per_um=wire["wire_r_kohm_per_um"] * 1e3,
                     c_ff_per_um=wire["wire_c_ff_per_um"], slew_rc=math.log((1 - lo / 100) / (1 - hi / 100)))


def _clkbuf(path_str=None):
    return json.loads(Path(path_str or data_file("openroad.clkbuf_x3")).read_text())


def clock_cell() -> ClockCell:
    """The CTS buffer (CLKBUF_X3) of the active process pack."""
    return _clock_cell(str(data_file("openroad.clkbuf_x3")))


@lru_cache(maxsize=4)
def _clock_cell(path_str) -> ClockCell:
    d = _clkbuf(path_str)
    return _view(d, d)


def repair_cells() -> Tuple[ClockCell, ...]:
    """The Liberty buffers BUF_X1..BUF_X32 that repair the nets the CTS leaves unbuffered, smallest first."""
    return _repair_cells(str(data_file("openroad.buffers")), str(data_file("openroad.clkbuf_x3")))


@lru_cache(maxsize=4)
def _repair_cells(buffers, clkbuf) -> Tuple[ClockCell, ...]:
    lib = json.loads(Path(buffers).read_text())
    shared = {"nom_voltage_v": lib["nom_voltage_v"], "default_max_transition_ns": lib["default_max_transition_ns"]}
    return tuple(_view({**d, **shared, "cell": name}, _clkbuf(clkbuf)) for name, d in lib["cells"].items())


@dataclass(eq=False)
class Edge:
    """A wire from a buffer site at its top to its children (or one sink pin) at its bottom."""

    length_um: float
    children: List["Edge"] = field(default_factory=list)
    sink: Optional[int] = None
    pin_ff: float = 0.0
    arm: bool = False
    group: bool = False         # wire inside a leaf group, driven passively by the group's leaf buffer
    leaf: bool = False          # the top of a leaf group, where its leaf buffer sits
    repair: bool = False        # a repeater site on a repair arm, which may hold any repair buffer
    fixed: bool = False         # a TritonCTS H-tree segment or resizer repeater site, always buffered
    cell: Optional["ClockCell"] = None   # the resizer's cell at a fixed repair site


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _inside(point, box):
    return box[0] < point[0] < box[2] and box[1] < point[1] < box[3]


def _clear(point, blocks):
    """``point``, or the nearest point outside every blockage when it falls inside one."""
    if not any(_inside(point, b) for b in blocks):
        return point
    xs = sorted({point[0]} | {v for b in blocks for v in (b[0], b[2])})
    ys = sorted({point[1]} | {v for b in blocks for v in (b[1], b[3])})
    free = [(x, point[1]) for x in xs] + [(point[0], y) for y in ys]
    free = [q for q in free if not any(_inside(q, b) for b in blocks)]
    if not free:
        free = [(x, y) for x in xs for y in ys if not any(_inside((x, y), b) for b in blocks)]
    return min(free, key=lambda q: (_manhattan(point, q), q))


def _blocked(a, b, box):
    """Whether the axis-parallel segment a-b passes through the interior of ``box``."""
    if a[1] == b[1]:
        lo, hi = sorted((a[0], b[0]))
        return box[1] < a[1] < box[3] and max(lo, box[0]) < min(hi, box[2])
    lo, hi = sorted((a[1], b[1]))
    return box[0] < a[0] < box[2] and max(lo, box[1]) < min(hi, box[3])


@lru_cache(maxsize=None)
def _route(a, b, blocks) -> float:
    """Shortest rectilinear length from ``a`` to ``b`` that keeps out of the blockage interiors (Hanan grid)."""
    blocks = tuple(k for k in blocks if not (_inside(a, k) or _inside(b, k)))     # a pin on its own macro
    if not blocks:
        return _manhattan(a, b)
    for corner in ((b[0], a[1]), (a[0], b[1])):
        if not any(_blocked(a, corner, k) or _blocked(corner, b, k) for k in blocks):
            return _manhattan(a, b)
    xs = sorted({a[0], b[0]} | {v for k in blocks for v in (k[0], k[2])})
    ys = sorted({a[1], b[1]} | {v for k in blocks for v in (k[1], k[3])})
    start, goal = (xs.index(a[0]), ys.index(a[1])), (xs.index(b[0]), ys.index(b[1]))
    best, heap = {start: 0.0}, [(0.0, start)]
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if (i, j) == goal:
            return d
        if d > best[(i, j)]:
            continue
        here = (xs[i], ys[j])
        for ni, nj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if not (0 <= ni < len(xs) and 0 <= nj < len(ys)):
                continue
            there = (xs[ni], ys[nj])
            if any(_blocked(here, there, k) or _inside(there, k) for k in blocks):
                continue
            step = d + _manhattan(here, there)
            if step < best.get((ni, nj), math.inf):
                best[(ni, nj)] = step
                heapq.heappush(heap, (step, (ni, nj)))
    raise ValueError("clock tree: macros enclose a clock pin or branch point; no route reaches it")


def _stage(cell: ClockCell, length_um: float, slew_ps: float) -> Tuple[float, float]:
    """Delay and output slew of one repeater driving ``length_um`` of wire into the next repeater's input."""
    load = cell.c_ff_per_um * length_um + cell.input_ff
    tau = cell.r_ohm_per_um * length_um * (cell.c_ff_per_um * length_um / 2 + cell.input_ff) * 1e-3
    return cell.delay(slew_ps, load) + LN2 * tau, math.hypot(cell.transition(slew_ps, load), cell.slew_rc * tau)


@lru_cache(maxsize=None)
def repeater_pitch_um(cell: ClockCell) -> float:
    """Least delay per length of a repeated clock line, each stage at the slew the chain itself settles to."""
    def per_um(length):
        slew = cell.slew_ps[0]
        while True:
            delay, out = _stage(cell, length, slew)
            if out > cell.max_transition_ps:
                return math.inf
            if abs(out - slew) <= 1e-9 * cell.max_transition_ps:
                return delay / length
            slew = out

    a, b = 0.0, (cell.max_load_ff - cell.input_ff) / cell.c_ff_per_um
    g = (math.sqrt(5) - 1) / 2
    while b - a > 1e-9 * b:
        c, d = b - g * (b - a), a + g * (b - a)
        if per_um(c) <= per_um(d):
            b = d
        else:
            a = c
    return (a + b) / 2


def _rules():
    return _rules_from(str(data_file("openroad.clock_rules")))


@lru_cache(maxsize=4)
def _rules_from(path_str):
    return json.loads(Path(path_str).read_text())


def _bisect(f, hi: float) -> float:
    """The root of an increasing ``f`` with f(0) < 0, to 1e-9 relative."""
    lo = 0.0
    while f(hi) < 0:
        lo, hi = hi, 2 * hi
    while hi - lo > 1e-9 * hi:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return lo


@lru_cache(maxsize=1)
def resizer_repair() -> Tuple[float, Dict[str, float], float]:
    """The resizer's clock-net repair over the repair cells (data/openroad/openroad_clock_rules.json): max wire
    length (µm), each cell's target load (fF) and the target slew (ps)."""
    d, cells = _rules()["resizer"], repair_cells()
    edges = ("rise_transition", "fall_transition")

    def settled(c, table):
        load = d["target_slew_load_cap_factor"] * c.input_ff
        return c.lookup(table, c.lookup(table, 0.0, load), load)

    slews = {t: math.fsum(settled(c, t) for c in cells) / len(cells) for t in edges}
    loads = {c.name: math.fsum(_bisect(lambda x: c.lookup(t, slews[t], x) - slews[t], c.max_load_ff)
                               for t in edges) / len(edges) for c in cells}
    slew = math.fsum(slews.values()) / len(edges)

    def split(c):
        wire = dataclasses.replace(c, r_ohm_per_um=d["signal_r_ohm_per_um"], c_ff_per_um=d["signal_c_ff_per_um"])
        return _bisect(lambda x: _stage(wire, x, slew)[0] - 2 * _stage(wire, x / 2, slew)[0],
                       c.max_load_ff / wire.c_ff_per_um)

    return min(map(split, cells)), loads, slew


def _target_cell(start: ClockCell, load_ff: float) -> ClockCell:
    """The resizer's buffer for ``load_ff`` from ``start``: a closer target load within 10% of the delay, or a
    faster cell within 10% of the distance."""
    _, loads, slew = resizer_repair()
    window = 1 + _rules()["resizer"]["target_cell_window"]
    best, dist, delay = start, abs(load_ff - loads[start.name]), start.delay(slew, load_ff)
    for c in repair_cells():
        d, t = abs(load_ff - loads[c.name]), c.delay(slew, load_ff)
        if (t < delay and d < window * dist) or (d < dist and t < window * delay):
            best, dist, delay = c, d, t
    return best


def _repair_plan(length_um: float, ref_ff: float) -> Tuple[List[Tuple[float, ClockCell]], float]:
    """Resizer repeaters on a clock net of ``length_um`` ending on ``ref_ff``: (wire below, cell) from the load end,
    and the wire left at the driver."""
    max_um, _, _ = resizer_repair()
    cells, step = repair_cells(), max_um * (1 - _rules()["resizer"]["length_margin"])
    c, plan = cells[0].c_ff_per_um, []
    while length_um > max_um:
        x = _target_cell(_target_cell(cells[0], ref_ff + length_um * c), ref_ff + step * c)
        plan.append((step, x))
        length_um, ref_ff = length_um - step, x.input_ff
    return plan, length_um


@lru_cache(maxsize=None)
def tritoncts_pitch_um(cell: ClockCell) -> float:
    """Buffer spacing of a TritonCTS H-tree arm (data/openroad/openroad_clock_rules.json). The arm is walked in
    characterized segments of ``char_wirelength_iterations`` units of ten cell heights. A buffered segment leaves
    the slew its buffer drives into the segment and the next buffer's input, in steps of the Liberty
    max_transition over ``slew_steps``; each pure-wire segment adds at least one step, and a buffer is required
    once the slew reaches ``max_slew_steps``."""
    d = _rules()["tritoncts"]
    if d["buffer"] != cell.name:
        raise ValueError(f"clock tree: TritonCTS segment rules are characterized for {d['buffer']}, not {cell.name}")
    segment = d["buffer_height_um"] * d["char_unit_cell_heights"] * d["char_wirelength_iterations"]
    step = cell.max_transition_ps / d["slew_steps"]
    start = max(1, round(_stage(cell, segment, d["max_slew_steps"] * step)[1] / step))
    return (d["max_slew_steps"] - start + 1) * segment


def _arm(start, end, below: Edge, pitch: float, group: bool = False, blocks=(), repair: Optional[float] = None,
         cts: Optional[float] = None, rsz: Optional[float] = None) -> Edge:
    """An arm from ``start`` to ``end`` ending on ``below``, routed around the blockages and split into buffer
    sites at the repeater pitch; inside a leaf group it is one passive wire. A repair arm is split at the repair
    pitch ``repair`` and its sites below the arm's start are repair sites. With a TritonCTS spacing ``cts`` any
    other arm is split at that spacing and every site is buffered, and a repair arm carries the resizer's
    repeaters (``rsz`` is the input capacitance of a branch below it)."""
    length = _route(tuple(start), tuple(end), blocks)
    if length <= 0:
        return below
    if group:
        return Edge(length, [below], group=True, arm=True)
    if repair is not None and rsz is not None:
        plan, _ = _repair_plan(length, below.pin_ff if below.sink is not None else rsz)
        # The resizer puts each repeater on the line from the load back to the driver at its planned distance;
        # placement moves a repeater that lands on a macro to the nearest point outside it.
        points, run = [tuple(end)], 0.0
        for piece, _ in plan:
            run += piece
            f = run / length
            points.append(_clear((end[0] + f * (start[0] - end[0]), end[1] + f * (start[1] - end[1])), blocks))
        points.append(tuple(start))
        lengths = [_route(points[i + 1], points[i], blocks) for i in range(len(points) - 1)]
        if below.leaf:
            edge = Edge(lengths[0], [below])
        else:
            below.length_um, edge = lengths[0], below
        made = [edge]
        for piece in lengths[1:]:
            edge = Edge(piece, [edge])
            made.append(edge)
        for piece, (_, x) in zip(made, plan):
            piece.repair = piece.fixed = True
            piece.cell = x
        edge.arm = True
        return edge
    fixed = repair is None and cts is not None
    pieces = math.ceil(length / (repair if repair is not None else cts if fixed else pitch))
    if below.leaf:
        edge, above, made = below, pieces, []   # the leaf buffer stays at the group centre; the pieces sit above it
    else:
        below.length_um = length / pieces
        edge, above, made = below, pieces - 1, [below]
    for _ in range(above):
        edge = Edge(length / pieces, [edge])
        made.append(edge)
    if repair is not None:
        for piece in made[:-1]:
            piece.repair = True
    for piece in made if fixed else ():
        piece.fixed = True
    edge.arm = True
    return edge


def _box(points):
    return (min(p[1][0] for p in points), min(p[1][1] for p in points),
            max(p[1][0] for p in points), max(p[1][1] for p in points))


def _centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _median_halves(points):
    box = _box(points)
    axis = int(box[3] - box[1] > box[2] - box[0])
    ordered = sorted(points, key=lambda p: (p[1][axis], p[1][1 - axis], p[0]))
    cut = len(ordered) // 2
    return ordered[:cut], ordered[cut:]


def _group(points, pitch) -> Tuple[Edge, float]:
    """A leaf group: median partition with branch points at the bounding-box centres, and its wire in µm."""
    if len(points) == 1:
        index, _, pin = points[0]
        return Edge(0.0, sink=index, pin_ff=pin), 0.0
    centre = _centre(_box(points))
    arms, wire = [], 0.0
    for half in _median_halves(points):
        below, inner = _group(half, pitch)
        point = _centre(_box(half)) if len(half) > 1 else half[0][1]
        arms.append(_arm(centre, point, below, pitch, group=True))
        wire += inner + _manhattan(centre, point)
    return Edge(0.0, arms), wire


def _passive(edge: Edge, cell: ClockCell) -> Tuple[float, float]:
    """Load and largest Elmore time constant (ps) seen at the top of an unbuffered subtree."""
    if edge.sink is not None:
        below, tau = edge.pin_ff, 0.0
    else:
        rows = [_passive(child, cell) for child in edge.children]
        below, tau = math.fsum(row[0] for row in rows), max(row[1] for row in rows)
    wire = cell.c_ff_per_um * edge.length_um
    return below + wire, tau + cell.r_ohm_per_um * edge.length_um * (wire / 2 + below) * 1e-3


def _clusters(points, pitch, cell):
    """Leaf groups as (index, centre, edge). A group whose passive pin and wire load fits the reference CTS
    leaf-group load, and which one buffer drives within the library limits, gets its leaf buffer at its centre;
    a lone pin is its own group."""
    if len(points) == 1:
        index, point, pin = points[0]
        return [(index, point, Edge(0.0, sink=index, pin_ff=pin))]
    edge, _ = _group(points, pitch)
    load, tau = _passive(edge, cell)
    if load <= CTS_CLUSTER_EFFORT * cell.input_ff and cell.drives(cell.max_transition_ps, load, tau):
        edge.leaf = True
        return [(points[0][0], _centre(_box(points)), edge)]
    return [group for half in _median_halves(points) for group in _clusters(half, pitch, cell)]


def _branches(groups, box, position, pitch, blocks=(), repair=None, cts=None, rsz=None) -> List[Edge]:
    """Arms below the branch point ``position`` for the leaf groups (index, (x, y), edge) inside ``box``."""
    x0, y0, x1, y1 = box
    axis = 0 if x1 - x0 >= y1 - y0 else 1
    mid = (box[axis] + box[axis + 2]) / 2
    halves = [(box[:axis + 2] + (mid,) + box[axis + 3:], [p for p in groups if p[1][axis] <= mid]),
              (box[:axis] + (mid,) + box[axis + 1:], [p for p in groups if p[1][axis] > mid])]
    if not halves[0][1] or not halves[1][1]:
        # Groups share a coordinate on the split axis: halve the list in order instead.
        ordered = sorted(groups, key=lambda p: (p[1][axis], p[1][1 - axis]))
        cut = len(ordered) // 2
        halves = [(box, ordered[:cut]), (box, ordered[cut:])]
    arms = []
    for half, members in halves:
        if len(members) == 1:
            _, point, below = members[0]
            if cts is not None and below.sink is not None and half is not box:
                # TritonCTS ends its last level at the centre of the one-sink region; the pin wire starts there.
                centre = _clear(_centre(half), blocks)
                below = Edge(0.0, [_arm(centre, point, below, pitch, blocks=blocks, repair=repair, rsz=rsz)])
                point = centre
            arms.append(_arm(position, point, below, pitch, blocks=blocks,
                             repair=repair if below.sink is not None else None, cts=cts, rsz=rsz))
            continue
        bound = half if half is not box else _box(members)
        centre = _clear(_centre(bound), blocks)
        arms.append(_arm(position, centre, Edge(0.0, _branches(members, bound, centre, pitch, blocks, repair, cts, rsz)),
                         pitch, blocks=blocks, cts=cts))
    return arms


def _geometry(sinks, root, cell, blocks=(), repair_cells_=(), tritoncts=False) -> Edge:
    """Leaf groups first, then the region-halving H-tree over the group centres, as the reference CTS builds;
    the trunk and the lone-pin arms are repair arms. ``tritoncts`` buffers the H-tree arms at the TritonCTS
    segment spacing."""
    pitch = repeater_pitch_um(cell)
    cts = tritoncts_pitch_um(cell) if tritoncts else None
    rsz = cell.input_ff if tritoncts and repair_cells_ else None
    repair = min(map(repeater_pitch_um, repair_cells_)) if repair_cells_ else None
    groups = [(i, point if edge.sink is not None else _clear(point, blocks), edge) for i, point, edge in
              _clusters([(i, (x, y), pin) for i, (x, y, pin) in enumerate(sinks)], pitch, cell)]
    root = _clear(root, blocks)
    if len(groups) == 1:
        _, point, below = groups[0]
        top = _arm(root, point, below, pitch, blocks=blocks, repair=repair, rsz=rsz)
        return top if top.leaf else Edge(0.0, [top])     # a leaf group at the root is driven by the root buffer
    box = _box(groups)
    centre = _clear(_centre(box), blocks)
    return Edge(0.0, [_arm(root, centre, Edge(0.0, _branches(groups, box, centre, pitch, blocks, repair, cts, rsz)), pitch,
                           blocks=blocks, repair=repair, rsz=rsz)])


def _prune(candidates):
    """Keep the candidates (load, delay, tau, plan) that no lighter candidate matches or beats on delay."""
    kept = []
    for cand in sorted(candidates, key=lambda c: (c[0], c[1], c[2])):
        if not kept or cand[1] < kept[-1][1]:
            kept.append(cand)
    return kept


def _merge(a, b):
    """Pareto merge of two pruned fronts (load rising, delay falling): only the slower side's next candidate helps."""
    out, i, j = [], 0, 0
    while True:
        x, y = a[i], b[j]
        out.append((x[0] + y[0], max(x[1], y[1]), max(x[2], y[2]), ("+", x[3], y[3])))
        if x[1] >= y[1] and i + 1 < len(a):
            i += 1
        elif x[1] <= y[1] and j + 1 < len(b):
            j += 1
        else:
            return out


def _choose(root: Edge, cell: ClockCell, slew_ps: float, repair: Tuple[ClockCell, ...] = ()) -> Dict[Edge, ClockCell]:
    """Buffer sites and their cells for the least latest arrival with every stage within its cell's library
    limits, at buffer input ``slew_ps``. Leaf-group buffers and the root buffer are always placed; wire inside a
    leaf group is never buffered. Repair sites hold one of the ``repair`` cells, every other site ``cell``."""
    r, c = cell.r_ohm_per_um, cell.c_ff_per_um
    library = (cell,) + tuple(repair)

    def front(edge, forced=False):
        if edge.sink is not None:
            below = [(edge.pin_ff, 0.0, 0.0, None)]
        else:
            below = front(edge.children[0])
            for child in edge.children[1:]:
                below = _merge(below, front(child))
        passive = []
        for load, delay, tau, plan in below:
            wire = c * edge.length_um
            step = r * edge.length_um * (wire / 2 + load) * 1e-3
            # A resizer repeater keeps its cell after placement moves it, whatever the moved wire asks of it.
            if edge.cell is not None or any(x.drives(slew_ps, load + wire, tau + step) for x in library):
                passive.append((load + wire, delay + LN2 * step, tau + step, plan))
        if edge.group:
            out = passive
        else:
            buffered = []
            for x in ((edge.cell,) if edge.cell else repair if edge.repair else (cell,)):
                fits = [(x.input_ff, delay + x.delay(slew_ps, load), 0.0, ("b", edge, x, plan))
                        for load, delay, tau, plan in passive if edge.cell is not None or x.drives(slew_ps, load, tau)]
                if fits:
                    buffered.append(min(fits, key=lambda f: f[1]))
            out = [min(buffered, key=lambda x: x[1])] if buffered else []
            if not (forced or edge.leaf or edge.fixed):
                out = _prune(passive + buffered)
        if not out:
            raise ValueError("clock tree: a sink or branch load exceeds the library buffer's drive limits")
        return out

    plan = front(root, forced=True)[0][3]
    sites, stack = {}, [plan]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        if node[0] == "b":
            sites[node[1]] = node[2]
            stack.append(node[3])
        else:
            stack.extend(node[1:])
    return sites


def _time(root: Edge, sites: Dict[Edge, ClockCell], cell: ClockCell, input_slew_ps: float,
          n_sinks: int) -> Dict[str, Any]:
    r, c = cell.r_ohm_per_um, cell.c_ff_per_um
    below_ff: Dict[Edge, float] = {}

    def load_below(edge):
        if edge not in below_ff:
            below_ff[edge] = edge.pin_ff if edge.sink is not None else math.fsum(
                sites[child].input_ff if child in sites else c * child.length_um + load_below(child)
                for child in edge.children)
        return below_ff[edge]

    rise, fall = [0.0] * n_sinks, [0.0] * n_sinks
    paths_um = [0.0] * n_sinks
    stages, levels, receiver_slews, buffer_slews, internal_fj, taus = [], {}, [], [], [], []
    repair_ff = repair_fj = 0.0
    pending = [(root, 0.0, 0.0, input_slew_ps, input_slew_ps, 1, 0.0)]
    while pending:
        driver, t_rise, t_fall, s_rise, s_fall, level, path_um = pending.pop()
        receiver_slews.extend((s_rise, s_fall))
        buffer_slews.extend((s_rise, s_fall))
        load = c * driver.length_um + load_below(driver)
        x = sites[driver]
        d_rise, d_fall = x.lookup("cell_rise", s_rise, load), x.lookup("cell_fall", s_fall, load)
        o_rise, o_fall = x.lookup("rise_transition", s_rise, load), x.lookup("fall_transition", s_fall, load)
        internal_fj.append(x.lookup("internal", (s_rise + s_fall) / 2, load))
        if driver.repair:
            repair_ff, repair_fj = repair_ff + load, repair_fj + internal_fj[-1]
        row = levels.setdefault(level, {"level": level, "buffers": 0, "max_load_ff": 0.0,
                                        "max_output_transition_ps": 0.0})
        row["buffers"] += 1
        row["max_load_ff"] = max(row["max_load_ff"], load)
        row["max_output_transition_ps"] = max(row["max_output_transition_ps"], o_rise, o_fall)
        sinks = 0
        walk = [(driver, 0.0, path_um)]
        while walk:
            edge, tau, um = walk.pop()
            tau += r * edge.length_um * (c * edge.length_um / 2 + load_below(edge)) * 1e-3
            um += edge.length_um
            taus.append(tau)
            arrive = (t_rise + d_rise + LN2 * tau, t_fall + d_fall + LN2 * tau)
            slews = (math.hypot(o_rise, cell.slew_rc * tau), math.hypot(o_fall, cell.slew_rc * tau))
            if edge.sink is not None:
                rise[edge.sink], fall[edge.sink] = arrive
                paths_um[edge.sink] = um
                receiver_slews.extend(slews)
                sinks += 1
            for child in edge.children:
                if child in sites:
                    pending.append((child, *arrive, *slews, level + 1, um))
                else:
                    walk.append((child, tau, um))
        stages.append(sinks)
    return {"rise": rise, "fall": fall, "paths_um": paths_um, "levels": levels, "leaf_fanout": Counter(
        n for n in stages if n), "receiver_slews": receiver_slews, "buffer_slews": buffer_slews, "internal_fj": internal_fj, "taus": taus,
        "repair_ff": repair_ff, "repair_fj": repair_fj}


def _edges(root: Edge) -> List[Edge]:
    out, stack = [], [root]
    while stack:
        edge = stack.pop()
        out.append(edge)
        stack.extend(edge.children)
    return out


def build(sinks: Iterable[Tuple[float, float, float]], root_um: Tuple[float, float], *,
          input_slew_ps: Optional[float] = None, cell: Optional[ClockCell] = None,
          blockages: Iterable[Tuple[float, float, float, float]] = (),
          repair: Optional[Tuple[ClockCell, ...]] = None, tritoncts: bool = False):
    """The tree, its buffer sites and its timing summary, for sinks (x µm, y µm, pin fF), a root point (µm) and
    macro blockages (x0, y0, x1, y1 µm)."""
    cell = cell or clock_cell()
    repair = (repair_cells() if tritoncts else ()) if repair is None else tuple(repair)
    sinks = tuple(sinks)
    if not sinks or not all(math.isfinite(x) and math.isfinite(y) and math.isfinite(pin) and pin > 0
                            for x, y, pin in sinks):
        raise ValueError("clock tree: provide finite sink coordinates and positive pin capacitances")
    if len(root_um) != 2 or not all(math.isfinite(v) for v in root_um):
        raise ValueError("clock tree: provide two finite root coordinates")
    slew = cell.slew_ps[0] if input_slew_ps is None else input_slew_ps
    if not 0 <= slew <= cell.max_transition_ps:
        raise ValueError("clock tree: root transition must fit the library slew range")
    blocks = tuple(sorted(tuple(float(v) for v in b) for b in blockages))
    if not all(len(b) == 4 and all(math.isfinite(v) for v in b) and b[0] < b[2] and b[1] < b[3] for b in blocks):
        raise ValueError("clock tree: give each blockage as finite (x0, y0, x1, y1) with x0 < x1 and y0 < y1")
    # The buffer search walks every repeater of a root-to-sink path in turn, so the span it can take is finite. A
    # 300 mm wafer is within it; coordinates in the wrong unit are not.
    span = max(abs(a - b) for i in (0, 1) for a in [root_um[i]] for b in (s[i] for s in sinks))
    if span > MAX_SPAN_UM:
        raise ValueError(f"clock tree: a sink is {span / 1e3:g} mm from the clock root; the tree spans at most "
                         f"{MAX_SPAN_UM / 1e3:g} mm")
    root = _geometry(sinks, tuple(root_um), cell, blocks, repair, tritoncts)
    # Site choice uses the slowest buffer input slew of the previous choice until the choice repeats; a choice
    # that no longer fits the limits at its slower reference keeps the one before it.
    sites = _choose(root, cell, slew, repair)
    seen = set()
    while frozenset(sites.items()) not in seen:
        seen.add(frozenset(sites.items()))
        timing = _time(root, sites, cell, slew, len(sinks))
        try:
            sites = _choose(root, cell, max(timing["buffer_slews"][2:] or [slew]), repair)
        except ValueError:
            break
    timing = _time(root, sites, cell, slew, len(sinks))
    edges = _edges(root)
    mean = [(a + b) / 2 for a, b in zip(timing["rise"], timing["fall"])]
    wire_um = math.fsum(e.length_um for e in edges)
    sink_ff = math.fsum(pin for _, _, pin in sinks)
    cells = list(sites.values())
    wire_ff, buffer_ff = wire_um * cell.c_ff_per_um, math.fsum(x.input_ff for x in cells)
    internal_pj = math.fsum(timing["internal_fj"]) * 1e-3
    switched = wire_ff + sink_ff + buffer_ff
    levels = timing["levels"]
    summary = {
        "vdd": cell.vdd, "buffer_cell": cell.name, "layer": cell.layer, "levels": max(levels), "leaves": len(sinks),
        "arms": sum(e.arm for e in edges), "root_to_leaf_um": max(timing["paths_um"]), "wire_um": wire_um,
        "buffers": len(sites), "buffer_cells": dict(sorted(Counter(x.name for x in cells).items())),
        "repair_buffers": sum(edge.repair for edge in sites),
        # Repair buffers with the nets they drive, the boundary of the reference's per-cell clock power.
        "repair_energy_pj_per_cycle": (timing["repair_ff"] * cell.vdd**2 + timing["repair_fj"]) * 1e-3,
        "repair_leakage_w": math.fsum(x.leakage_nw for e, x in sites.items() if e.repair) * 1e-9, "leaf_buffers": sum(timing["leaf_fanout"].values()),
        "leaf_fanout": dict(sorted(timing["leaf_fanout"].items())), "root_input_ff": cell.input_ff,
        "switched_ff": {"wire": wire_ff, "leaves": sink_ff, "buffers": buffer_ff, "total": switched},
        "internal_pj_per_cycle": internal_pj, "energy_pj_per_cycle": switched * cell.vdd**2 * 1e-3 + internal_pj,
        "insertion_delay_ps": max(mean), "earliest_delay_ps": min(mean),
        "rise_insertion_delay_ps": max(timing["rise"]), "rise_earliest_delay_ps": min(timing["rise"]),
        "fall_insertion_delay_ps": max(timing["fall"]),
        "arrivals_rise_ps": timing["rise"], "arrivals_fall_ps": timing["fall"],
        "max_transition_ps": max(timing["receiver_slews"]), "max_stage_tau_ps": max(timing["taus"]),
        "leakage_w": math.fsum(x.leakage_nw for x in cells) * 1e-9,
        "buffer_area_mm2": math.fsum(x.area_um2 for x in cells) * 1e-6,
        "stages": [levels[k] for k in sorted(levels)],
        "method": TRITONCTS_METHOD if tritoncts else REPAIR_METHOD if repair else METHOD,
    }
    return summary, root, frozenset(sites)


def clock_tree(sinks: Iterable[Tuple[float, float, float]], root_um: Tuple[float, float], *,
               input_slew_ps: Optional[float] = None,
               blockages: Iterable[Tuple[float, float, float, float]] = (), tritoncts: bool = False) -> Dict[str, Any]:
    """Buffered H-tree from ``root_um`` to sinks (x µm, y µm, pin fF) around macro ``blockages``; see the module
    docstring."""
    return build(sinks, root_um, input_slew_ps=input_slew_ps, blockages=blockages, tritoncts=tritoncts)[0]


def walk_network(root: Edge, sites: frozenset, visit) -> None:
    """Call ``visit(edge, buffered, parent_node)`` top-down; ``visit`` returns the node its children hang from."""
    serial = count()
    stack = [(root, "root_in")]
    while stack:
        edge, node = stack.pop()
        node = visit(edge, edge in sites, node, next(serial))
        stack.extend((child, node) for child in reversed(edge.children))
