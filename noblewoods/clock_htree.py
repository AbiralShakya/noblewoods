"""Buffered clock trees over placed clock pins, used at both chip and tile scale.

Geometry follows the reference CTS (TritonCTS). Sinks are first gathered into leaf groups by median partition
(branch points at the bounding-box centres) while a group's passive pin and wire load stays within the CTS
leaf-group load of ten buffer inputs; a lone distant pin is its own group. The region-halving H-tree then runs
over the group centres. A trunk runs from the root to the centre of the groups' bounding region. Each region is then halved along its longer side, with a branch point at
the centre of each half, until a half holds one group, and a leaf arm runs from the last branch point to that
group centre. Every wire is on the clock routing layer with that layer's RC from the platform setRC
(set_wire_rc -clock).

Buffers are the library clock buffer (Nangate45 CLKBUF_X3). Each multi-pin leaf group has its leaf buffer at
the group centre, driving the group's wire and pins passively. Above the groups, buffers may sit at every
branch point, group centre and pin, at the start of every arm, and at the points that split each arm into
pieces no longer than the cell's least-delay repeater pitch on that layer. A bottom-up van Ginneken pass
chooses which of these sites to use. It works on pruned (load, delay) candidates with Elmore wires and the
Liberty delay. The chosen sites minimise the latest sink arrival while every stage stays within the library's
max_capacitance and max_transition. The root buffer drives the trunk.

The tree is then timed one stage at a time from the Liberty cell_rise, cell_fall and transition
tables, using each stage's lumped load. Rise and fall input slews are carried between stages. Each wire path
adds its distributed Elmore delay (ln 2 RC) and its ln(7/3) RC slew. Energy per cycle is the switched wire,
buffer input and pin capacitance times Vdd² plus each buffer's Liberty internal energy at its slew and load.
Leakage and area are the Liberty cell values for each buffer.
"""
from __future__ import annotations

import bisect
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import count
from typing import Any, Dict, Iterable, List, Optional, Tuple

from noblewoods._resources import resource_path

LN2 = math.log(2.0)
# TritonCTS reserves leaf groups at an electrical effort of ten before building the trunk.
# https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD/93e80ffb10/openroad/cts/src/SinkClustering.h#L117
CTS_CLUSTER_EFFORT = 10
METHOD = ("TritonCTS-style leaf groups (effort ten) with a leaf CLKBUF_X3 each and a region-halving H-tree "
          "over their centres; further CLKBUF_X3 sites chosen bottom-up for least latest arrival within the "
          "Liberty max_capacitance and max_transition; stages timed from the Nangate45 Liberty rise and "
          "fall tables with carried slew and distributed Elmore wire on the setRC clock layer; energy from the "
          "switched capacitance and Liberty internal energy, leakage and area from the cell.")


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


@lru_cache(maxsize=1)
def clock_cell() -> ClockCell:
    d = json.loads(resource_path("data", "openroad", "nangate45_clkbuf_x3.json").read_text())
    lo, hi = d["slew_thresholds_pct"]
    ps = lambda rows: tuple(tuple(v * 1e3 for v in row) for row in rows)
    tables = {k: ps(d[f"{k}_ns"]) for k in ("cell_rise", "cell_fall", "rise_transition", "fall_transition")}
    tables["internal"] = tuple(tuple(row) for row in d["internal_fj_per_cycle"])
    return ClockCell(name=d["cell"], vdd=d["nom_voltage_v"], input_ff=d["input_capacitance_ff"],
                     max_load_ff=d["max_capacitance_ff"], max_transition_ps=d["default_max_transition_ns"] * 1e3,
                     leakage_nw=d["cell_leakage_nw"],
                     leakage_by_state_nw=dict(d["leakage_nw_by_state"]), area_um2=d["area_um2"],
                     slew_ps=tuple(v * 1e3 for v in d["index_slew_ns"]), load_ff=tuple(d["index_load_ff"]),
                     tables=tables, layer=d["clock_layer"], r_ohm_per_um=d["wire_r_kohm_per_um"] * 1e3,
                     c_ff_per_um=d["wire_c_ff_per_um"], slew_rc=math.log((1 - lo / 100) / (1 - hi / 100)))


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


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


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


def _arm(start, end, below: Edge, pitch: float, group: bool = False) -> Edge:
    """An arm from ``start`` to ``end`` ending on ``below``, split into buffer sites at the repeater pitch; inside
    a leaf group it is one passive wire."""
    length = _manhattan(start, end)
    if length <= 0:
        return below
    if group:
        return Edge(length, [below], group=True, arm=True)
    pieces = math.ceil(length / pitch)
    if below.leaf:
        edge, above = below, pieces         # the leaf buffer stays at the group centre; the pieces sit above it
    else:
        below.length_um = length / pieces
        edge, above = below, pieces - 1
    for _ in range(above):
        edge = Edge(length / pieces, [edge])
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


def _branches(groups, box, position, pitch) -> List[Edge]:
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
            arms.append(_arm(position, point, below, pitch))
            continue
        bound = half if half is not box else _box(members)
        centre = _centre(bound)
        arms.append(_arm(position, centre, Edge(0.0, _branches(members, bound, centre, pitch)), pitch))
    return arms


def _geometry(sinks, root, cell) -> Edge:
    """Leaf groups first, then the region-halving H-tree over the group centres, as the reference CTS builds."""
    pitch = repeater_pitch_um(cell)
    groups = _clusters([(i, (x, y), pin) for i, (x, y, pin) in enumerate(sinks)], pitch, cell)
    if len(groups) == 1:
        _, point, below = groups[0]
        top = _arm(root, point, below, pitch)
        return top if top.leaf else Edge(0.0, [top])     # a leaf group at the root is driven by the root buffer
    box = _box(groups)
    centre = _centre(box)
    return Edge(0.0, [_arm(root, centre, Edge(0.0, _branches(groups, box, centre, pitch)), pitch)])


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


def _choose(root: Edge, cell: ClockCell, slew_ps: float) -> frozenset:
    """Buffer sites for the least latest arrival with every stage within the library limits, at buffer input
    ``slew_ps``. Leaf-group buffers and the root buffer are always placed; wire inside a leaf group is never
    buffered."""
    r, c = cell.r_ohm_per_um, cell.c_ff_per_um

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
            if cell.drives(slew_ps, load + wire, tau + step):
                passive.append((load + wire, delay + LN2 * step, tau + step, plan))
        if edge.group:
            out = passive
        else:
            buffered = [(cell.input_ff, delay + cell.delay(slew_ps, load), 0.0, ("b", edge, plan))
                        for load, delay, tau, plan in passive]
            out = [min(buffered, key=lambda x: x[1])] if buffered else []
            if not (forced or edge.leaf):
                out = _prune(passive + out)
        if not out:
            raise ValueError("clock tree: a sink or branch load exceeds the library buffer's drive limits")
        return out

    plan = front(root, forced=True)[0][3]
    sites, stack = set(), [plan]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        if node[0] == "b":
            sites.add(node[1])
            stack.append(node[2])
        else:
            stack.extend(node[1:])
    return frozenset(sites)


def _time(root: Edge, sites: frozenset, cell: ClockCell, input_slew_ps: float, n_sinks: int) -> Dict[str, Any]:
    r, c = cell.r_ohm_per_um, cell.c_ff_per_um
    below_ff: Dict[Edge, float] = {}

    def load_below(edge):
        if edge not in below_ff:
            below_ff[edge] = edge.pin_ff if edge.sink is not None else math.fsum(
                cell.input_ff if child in sites else c * child.length_um + load_below(child)
                for child in edge.children)
        return below_ff[edge]

    rise, fall = [0.0] * n_sinks, [0.0] * n_sinks
    paths_um = [0.0] * n_sinks
    stages, levels, receiver_slews, buffer_slews, internal_fj, taus = [], {}, [], [], [], []
    pending = [(root, 0.0, 0.0, input_slew_ps, input_slew_ps, 1, 0.0)]
    while pending:
        driver, t_rise, t_fall, s_rise, s_fall, level, path_um = pending.pop()
        receiver_slews.extend((s_rise, s_fall))
        buffer_slews.extend((s_rise, s_fall))
        load = c * driver.length_um + load_below(driver)
        d_rise, d_fall = cell.lookup("cell_rise", s_rise, load), cell.lookup("cell_fall", s_fall, load)
        o_rise, o_fall = cell.lookup("rise_transition", s_rise, load), cell.lookup("fall_transition", s_fall, load)
        internal_fj.append(cell.lookup("internal", (s_rise + s_fall) / 2, load))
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
        n for n in stages if n), "receiver_slews": receiver_slews, "buffer_slews": buffer_slews, "internal_fj": internal_fj, "taus": taus}


def _edges(root: Edge) -> List[Edge]:
    out, stack = [], [root]
    while stack:
        edge = stack.pop()
        out.append(edge)
        stack.extend(edge.children)
    return out


def build(sinks: Iterable[Tuple[float, float, float]], root_um: Tuple[float, float], *,
          input_slew_ps: Optional[float] = None, cell: Optional[ClockCell] = None):
    """The tree, its buffer sites and its timing summary, for sinks (x µm, y µm, pin fF) and a root point (µm)."""
    cell = cell or clock_cell()
    sinks = tuple(sinks)
    if not sinks or not all(math.isfinite(x) and math.isfinite(y) and math.isfinite(pin) and pin > 0
                            for x, y, pin in sinks):
        raise ValueError("clock tree: provide finite sink coordinates and positive pin capacitances")
    if len(root_um) != 2 or not all(math.isfinite(v) for v in root_um):
        raise ValueError("clock tree: provide two finite root coordinates")
    slew = cell.slew_ps[0] if input_slew_ps is None else input_slew_ps
    if not 0 <= slew <= cell.max_transition_ps:
        raise ValueError("clock tree: root transition must fit the library slew range")
    root = _geometry(sinks, tuple(root_um), cell)
    # Site choice uses the slowest buffer input slew of the previous choice until the choice repeats; a choice
    # that no longer fits the limits at its slower reference keeps the one before it.
    sites = _choose(root, cell, slew)
    seen = set()
    while sites not in seen:
        seen.add(sites)
        timing = _time(root, sites, cell, slew, len(sinks))
        try:
            sites = _choose(root, cell, max(timing["buffer_slews"][2:] or [slew]))
        except ValueError:
            break
    timing = _time(root, sites, cell, slew, len(sinks))
    edges = _edges(root)
    mean = [(a + b) / 2 for a, b in zip(timing["rise"], timing["fall"])]
    wire_um = math.fsum(e.length_um for e in edges)
    sink_ff = math.fsum(pin for _, _, pin in sinks)
    wire_ff, buffer_ff = wire_um * cell.c_ff_per_um, len(sites) * cell.input_ff
    internal_pj = math.fsum(timing["internal_fj"]) * 1e-3
    switched = wire_ff + sink_ff + buffer_ff
    levels = timing["levels"]
    summary = {
        "vdd": cell.vdd, "buffer_cell": cell.name, "layer": cell.layer, "levels": max(levels), "leaves": len(sinks),
        "arms": sum(e.arm for e in edges), "root_to_leaf_um": max(timing["paths_um"]), "wire_um": wire_um,
        "buffers": len(sites), "leaf_buffers": sum(timing["leaf_fanout"].values()),
        "leaf_fanout": dict(sorted(timing["leaf_fanout"].items())), "root_input_ff": cell.input_ff,
        "switched_ff": {"wire": wire_ff, "leaves": sink_ff, "buffers": buffer_ff, "total": switched},
        "internal_pj_per_cycle": internal_pj, "energy_pj_per_cycle": switched * cell.vdd**2 * 1e-3 + internal_pj,
        "insertion_delay_ps": max(mean), "earliest_delay_ps": min(mean),
        "rise_insertion_delay_ps": max(timing["rise"]), "rise_earliest_delay_ps": min(timing["rise"]),
        "fall_insertion_delay_ps": max(timing["fall"]),
        "arrivals_rise_ps": timing["rise"], "arrivals_fall_ps": timing["fall"],
        "max_transition_ps": max(timing["receiver_slews"]), "max_stage_tau_ps": max(timing["taus"]),
        "leakage_w": len(sites) * cell.leakage_nw * 1e-9, "buffer_area_mm2": len(sites) * cell.area_um2 * 1e-6,
        "stages": [levels[k] for k in sorted(levels)], "method": METHOD,
    }
    return summary, root, sites


def clock_tree(sinks: Iterable[Tuple[float, float, float]], root_um: Tuple[float, float], *,
               input_slew_ps: Optional[float] = None) -> Dict[str, Any]:
    """Buffered H-tree from ``root_um`` to sinks (x µm, y µm, pin fF); see the module docstring."""
    return build(sinks, root_um, input_slew_ps=input_slew_ps)[0]


def walk_network(root: Edge, sites: frozenset, visit) -> None:
    """Call ``visit(edge, buffered, parent_node)`` top-down; ``visit`` returns the node its children hang from."""
    serial = count()
    stack = [(root, "root_in")]
    while stack:
        edge, node = stack.pop()
        node = visit(edge, edge in sites, node, next(serial))
        stack.extend((child, node) for child in reversed(edge.children))
