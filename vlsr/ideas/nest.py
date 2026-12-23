"""A loop nest as data: which memory holds what, which loops run there, what is spread in space, and over which wires.

    nest = [{"level": "hbm",    "for": [["K", "rest"], ["N", "rest"]]},
            {"level": "buffer", "for": [["M", "rest"]], "keep": ["A", "C"], "spread": [["K", 64, "y"], ["N", 64, "x"]], "via": "mesh"},
            {"level": "pe",     "keep": ["B"]}]

Levels go from the outside in. ``for`` are the loops over what the level holds, outermost first; ``spread`` are loops laid out in space below it;
``via`` names the network of that fan-out (a spread along the axis ``"units"`` goes to whole copies of the unit: each has the network to itself and reads what it needs, shared or not); ``keep`` are the tensors the level holds (all, if left out). ``"remote": True`` is the same memory in the
other copies: a mesh whose cores own all the storage reads A from other cores (remote, over ``via``) and B from its own. A size is a whole number, ``"rest"`` (what is
left of the dimension), an expression over the dimensions such as ``"min(N, 360)"``, where ``lanes`` is what one copy of the unit multiplies a clock in
the operation's number format, or ``"fit"`` (searched: powers of two; of those within 1% of the least time, the least energy in the memories).

A product is C[M,N] = sum over K of A[M,K] B[K,N], ``G`` times. Any other operation states its own ``dims`` and ``tensors``; a coordinate may be a sum of
dimensions with strides, so a convolution's input is ``"4*E + R"``.

``analyse`` counts bytes, checks the nest and works out its time. It never looks at a machine's name or kind. The equations: docs/results/ideas_machine.md.
"""
from __future__ import annotations

import ast
import itertools
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

OUTPUT = "C"
REMOTE = " (remote)"
UNITS = "units"
SEARCH_LIMIT = 4096                         # nests tried for the "fit" sizes of one operation


class NestError(ValueError):
    """The nest does not describe this operation on this machine."""


# ---- what is computed ----------------------------------------------------------------

@dataclass(frozen=True)
class Tensor:
    """``index``: one coordinate per entry, each a tuple of (dimension, stride). ``sum_bytes``: an element while it is still a partial sum."""
    name: str
    index: Tuple[Tuple[Tuple[str, int], ...], ...]
    element_bytes: float
    output: bool = False
    sum_bytes: float = 0.0

    @property
    def dims(self):
        return {d for coordinate in self.index for d, _ in coordinate}


@dataclass(frozen=True)
class Problem:
    dims: Mapping[str, int]
    tensors: Mapping[str, Tensor]           # role -> tensor

    @property
    def macs(self) -> int:
        return math.prod(self.dims.values())


def index(text: str) -> Tuple[Tuple[Tuple[str, int], ...], ...]:
    """``"M, 4*E + R"`` -> ((("M", 1),), (("E", 4), ("R", 1)))."""
    out = []
    for coordinate in text.split(","):
        terms = []
        for term in coordinate.split("+"):
            m = re.fullmatch(r"\s*(?:(\d+)\s*\*\s*)?([A-Za-z_]\w*)\s*", term)
            if not m:
                raise NestError(f"tensor index {text!r}: expected dimensions such as 'M, 4*E + R'")
            terms.append((m.group(2), int(m.group(1) or 1)))
        out.append(tuple(terms))
    return tuple(out)


# ---- what it runs on -----------------------------------------------------------------

@dataclass(frozen=True)
class Level:
    """One memory, instance by instance. ``bytes_per_cycle`` is one instance's port, reads and writes together. ``overlap``: how the tiles it receives
    overlap the work on the tile before ("stream": words cut through, "tile": double buffer, "none": one after the other), one word or one per tensor."""
    name: str
    capacity_bytes: float
    bytes_per_cycle: float
    instances: int = 1
    overlap: Any = "tile"
    read_bytes_per_cycle: Optional[float] = None
    write_bytes_per_cycle: Optional[float] = None
    through: Tuple[str, ...] = ()           # the memories between this one and the units
    off_die: bool = False
    pj_per_byte: float = 1.0                # only to rank "fit" sizes that take the same time
    keeps: Optional[Tuple[str, ...]] = None # the tensors its hardware can hold, if not all


@dataclass(frozen=True)
class Network:
    """A fan-out's wires. ``shape``: stops along each axis. ``width``: bytes a clock into one lane, one number or one per tensor.
    ``bus``: one lane, every stop hears it. ``line``: one lane per row or column, a hop a stop."""
    name: str
    kind: str = "bus"
    shape: Mapping[str, int] = field(default_factory=dict)
    width: Any = math.inf
    hop: float = 1.0                        # clocks to pass one stop of a line
    ramp: float = 0.0                       # clocks between a stop's router and its unit
    add: float = 1.0                        # clocks one addition takes on the way
    multicast: bool = True
    reduce: str = "chain"                   # chain | two_phase | none (partial sums all travel to the parent)
    latency: float = 0.0                    # clocks before the first word, whatever the distance
    through: bool = False                   # sums leave at the far end, past the stops that are not used, as in a systolic array
    enter: Optional[str] = None             # the axis along which bytes that differ at every stop come in (default: the shorter one)
    level: Optional[str] = None             # the memory row that carries its bytes times hops

    def lane(self, role: str) -> float:
        if isinstance(self.width, Mapping):
            if role not in self.width:
                raise NestError(f"network {self.name!r} states no width for tensor {role!r}; it has {sorted(self.width)}")
            return float(self.width[role])
        return float(self.width)


@dataclass(frozen=True)
class Machine:
    levels: Mapping[str, Level]
    networks: Mapping[str, Network] = field(default_factory=dict)
    slots: int = 1                          # multiplications the units can start a clock, all copies together
    lanes: int = 1                          # and one copy alone
    interval: float = 1.0                   # clocks between two starts of one multiplier
    turnaround: float = 2.0                 # clocks to write a finished sum and read it again


# ---- the nest ------------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    level: str
    loops: Tuple[Tuple[str, int], ...] = ()
    spread: Tuple[Tuple[str, int, str], ...] = ()
    keep: Optional[Tuple[str, ...]] = None
    via: Optional[str] = None
    overlap: Any = None
    remote: bool = False                    # the same memory in the other copies, reached over ``via``
    start: float = 0.0                      # clocks a turn of these loops costs before its work: a call, a vector instruction's first result
    sums: int = 1                           # separate partial sums for one output block, added at the end


OVERLAPS = ("stream", "tile", "none")
FIELDS = {"level", "for", "spread", "keep", "via", "overlap", "remote", "start", "sums"}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_CALLS = {"min": min, "max": max, "ceil": math.ceil, "floor": math.floor, "round": round, "sqrt": math.sqrt}


def evaluate_size(text: str, names: Mapping[str, float], where: str) -> int:
    """A whole number from an expression over dimensions. Only arithmetic, min, max, ceil, floor, round and sqrt."""
    def value(node):
        if isinstance(node, ast.Expression):
            return value(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise NestError(f"{where}: {text!r} names {node.id!r}; it may use {', '.join(sorted(names))}")
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CALLS and not node.keywords:
            return _CALLS[node.func.id](*map(value, node.args))
        raise NestError(f"{where}: {text!r} is not an arithmetic expression over the dimensions")
    try:
        got = value(ast.parse(text, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError) as error:
        raise NestError(f"{where}: {text!r}: {error}") from None
    if not math.isfinite(got) or got <= 0:                     # a part of a tile takes a whole turn
        raise NestError(f"{where}: {text!r} is {got}, expected more than 0")
    return math.ceil(got)


def _axes(entry, where):
    rows = []
    for row in entry or ():
        if not isinstance(row, (list, tuple)) or len(row) not in (2, 3) or not all(isinstance(row[i], str) for i in (0, *range(2, len(row)))):
            raise NestError(f"{where}: give [dimension, size] or [dimension, size, axis], got {row!r}")
        rows.append((row[0], row[1], row[2] if len(row) == 3 else "x"))
    return rows


def resolve(nest: Sequence[Mapping[str, Any]], dims: Mapping[str, int], *, fit: Sequence[int] = (), lanes: int = 1) -> Tuple[Tuple[Step, ...], int]:
    """The nest with whole numbers in it, and how many ``"fit"`` sizes it asks for (each taken from ``fit``, in order)."""
    if not isinstance(nest, (list, tuple)) or not nest:
        raise NestError("a nest is a list of levels, outermost first")
    parsed, unknown = [], 0
    done = dict.fromkeys(dims, 1)                              # what the loops written so far cover, and what is asked of each dimension
    for i, entry in enumerate(nest):
        where = f"nest[{i}]"
        if not isinstance(entry, Mapping) or not isinstance(entry.get("level"), str):
            raise NestError(f"{where}: expected a mapping with a level")
        if extra := set(entry) - FIELDS:
            raise NestError(f"{where}: unknown {', '.join(sorted(map(str, extra)))}; a level has {', '.join(sorted(FIELDS))}")
        parsed.append((entry, _axes(entry.get("for"), f"{where}.for"), _axes(entry.get("spread"), f"{where}.spread")))
        for d, size, _ in parsed[-1][1] + parsed[-1][2]:
            if d not in dims:
                raise NestError(f"{where}: no dimension {d!r}; the operation has {', '.join(f'{k}={v}' for k, v in dims.items())}")
    sizes: Dict[Tuple[int, str, int], int] = {}
    rest = []
    for i, (_, loops, spread) in enumerate(parsed):
        for kind, rows in (("for", loops), ("spread", spread)):
            for j, (d, size, _) in enumerate(rows):
                where = f"nest[{i}].{kind}[{j}]"
                if size == "rest":
                    rest.append(((i, kind, j), d, where))
                    continue
                if size == "fit":
                    unknown += 1
                    got = min(fit[unknown - 1], dims[d]) if unknown <= len(fit) else 1
                elif isinstance(size, str):
                    got = evaluate_size(size, {**dims, "lanes": lanes}, where)
                elif type(size) is int and size >= 1:
                    got = size
                else:
                    raise NestError(f"{where}: {size!r}: give a positive whole number, 'rest', 'fit' or an expression over the dimensions")
                sizes[i, kind, j] = got
                done[d] *= got
    seen = set()
    for key, d, where in rest:
        if d in seen:
            raise NestError(f"{where}: {d} already has a 'rest'")
        seen.add(d)
        sizes[key] = max(1, math.ceil(dims[d] / done[d]))
    steps = []
    for i, (entry, loops, spread) in enumerate(parsed):
        keep = entry.get("keep")
        if keep is not None and (isinstance(keep, str) or not all(isinstance(t, str) for t in keep)):
            raise NestError(f"nest[{i}].keep: give a list of tensors")
        overlap = entry.get("overlap")
        if any(o not in OVERLAPS for o in (overlap.values() if isinstance(overlap, Mapping) else () if overlap is None else (overlap,))):
            raise NestError(f"nest[{i}].overlap: stream, tile or none, or one of them for each tensor, not {overlap!r}")
        if type(entry.get("remote", False)) is not bool or (entry.get("remote") and (keep is None or not entry.get("via"))):
            raise NestError(f"nest[{i}].remote: true or false; a remote level names the tensors it keeps and the network it is reached over")
        start = entry.get("start", 0.0)
        if isinstance(start, bool) or not isinstance(start, (int, float)) or not 0 <= start < math.inf:
            raise NestError(f"nest[{i}].start: expected a number of clocks, not {start!r}")
        sums = entry.get("sums", 1)
        if type(sums) is not int or sums < 1:
            raise NestError(f"nest[{i}].sums: expected a positive whole number")
        steps.append(Step(entry["level"], tuple((d, sizes[i, "for", j]) for j, (d, _, _) in enumerate(loops)),
                          tuple((d, sizes[i, "spread", j], a) for j, (d, _, a) in enumerate(spread)), None if keep is None else tuple(keep),
                          entry.get("via"), overlap, bool(entry.get("remote")), float(start), sums))
    return tuple(steps), unknown


# ---- counting ------------------------------------------------------------------------

@dataclass
class Traffic:
    read_bytes: float = 0.0
    write_bytes: float = 0.0

    def add(self, read=0.0, write=0.0):
        self.read_bytes += read
        self.write_bytes += write


@dataclass
class Analysis:
    steps: Tuple[Step, ...]
    cycles: float                                              # the whole operation
    compute_cycles: float                                      # with every transfer free
    steady_cycles: float
    latency_cycles: float
    traffic: Dict[str, Dict[str, Traffic]]                     # level -> role -> bytes, all instances
    hops: Dict[str, Dict[str, float]]                          # network -> role -> bytes times hops
    crossing: List[Dict[str, Any]]                             # one row a tensor and boundary
    held: Dict[str, Dict[str, float]]                          # level -> role -> bytes in one instance
    used: Dict[str, int]                                       # level -> instances with work
    slots_used: int
    utilization: float
    lost: Dict[str, float]                                     # share of the multiplier-clocks lost, by cause; with utilization adds up to 1
    limits: Dict[str, float]                                   # resource -> clocks it is busy

    def nest(self) -> List[Dict[str, Any]]:
        """The nest again as data, with its sizes."""
        out = []
        for s in self.steps:
            row: Dict[str, Any] = {"level": s.level}
            if s.loops:
                row["for"] = [[d, n] for d, n in s.loops]
            if s.spread:
                row["spread"] = [[d, n, a] for d, n, a in s.spread]
            for key in ("via", "overlap", "remote"):
                if getattr(s, key):
                    row[key] = dict(getattr(s, key)) if isinstance(getattr(s, key), Mapping) else getattr(s, key)
            if s.keep is not None:
                row["keep"] = list(s.keep)
            if s.start:
                row["start"] = s.start
            if s.sums != 1:
                row["sums"] = s.sums
            out.append(row)
        return out


@dataclass(frozen=True)
class _Box:
    """What one instance holds, or one parent's instances together: mean elements of each dimension. For a coordinate that adds dimensions (a window),
    the exact rows of one instance and the offsets of the others."""
    extent: Mapping[str, float]
    rows: Mapping[int, Tuple[frozenset, frozenset]]

    def _all(self, i: int) -> int:
        one, offsets = self.rows[i]
        return len(one) if len(offsets) == 1 else len({x + f for f in offsets for x in one})

    def volume(self, tensor: Tensor) -> float:
        return math.prod(float(self._all(i)) if i in self.rows else self.extent[c[0][0]] for i, c in enumerate(tensor.index))

    def kept(self, tensor: Tensor, shift: Mapping[str, float]) -> float:
        """Elements nobody has to be sent when the box moves: every instance that needs them had them. Tiles of one dimension never overlap; windows do."""
        out = 1.0
        for i, coordinate in enumerate(tensor.index):
            move = sum(k * shift.get(d, 0) for d, k in coordinate)
            if i in self.rows:
                one, offsets = self.rows[i]
                new = {x for x in one if x + move not in one} if move else ()
                out *= self._all(i) - (len(new) if len(offsets) == 1 else len({x + f for f in offsets for x in new}))
            elif move:
                return 0.0
            else:
                out *= self.extent[coordinate[0][0]]
        return out


def _moved(tensor: Tensor, box: _Box, loops: Sequence[Tuple[str, int, int, float]]) -> float:
    """Elements that enter ``box`` while the temporal ``loops`` (dimension, size, elements one turn advances, real turns), outermost first, walk it over
    the tensor."""
    volume = box.volume(tensor)
    total, outside = volume, 1.0
    for i, (d, size, step, real) in enumerate(loops):
        turns = size if d in tensor.dims else real
        if turns > 1 and volume:
            shift = {d: step}
            for e, n, s, _ in loops[i + 1:]:
                shift[e] = shift.get(e, 0) - s * (n - 1)
            total += (turns - 1) * outside * (volume - box.kept(tensor, shift))
        outside *= turns
    return total


def _overlap(step: Step, level: Level, role: str) -> str:
    said = level.overlap if step.overlap is None else step.overlap
    if isinstance(said, Mapping):
        said = said.get(role, "tile")
    if said not in OVERLAPS:
        raise NestError(f"level {step.level!r}: overlap is stream, tile or none, not {said!r}")
    return said


def _clocks(size: int, loops: Sequence[Tuple[int, bool]]) -> int:
    """Turns one dimension takes, with its last tile as short as it really is. ``loops``: (size, in space), outermost first."""
    if not loops:
        return 1
    inner = math.prod(n for n, _ in loops[1:])
    n, space = loops[0]
    if space:
        return _clocks(min(size, inner), loops[1:])
    full, left = divmod(size, inner)
    full = min(full, n)
    return full * _clocks(inner, loops[1:]) + (_clocks(left, loops[1:]) if left and full < n else 0)


def _line(net: Network, role: str, child: float, along: Mapping[str, int], varies: Mapping[str, bool], output: bool, together: float) -> Tuple[float, float, float]:
    """(clocks a lane is busy, clocks until the last stop has the first word, bytes times hops) to deliver ``child`` bytes to every stop, or collect them. ``together``: the
    different bytes all stops get, less than their sum when stops share some."""
    stops, width = math.prod(along.values()), net.lane(role)
    if net.kind == "bus":
        shared = net.multicast if not output else net.reduce != "none"
        sent = together if shared else child * stops
        return sent / width, net.latency, sent if stops > 1 else 0.0
    if net.kind != "line":
        raise NestError(f"network {net.name!r}: kind is bus or line, not {net.kind!r}")
    axes = {a: along.get(a, 1) for a in net.shape}             # an axis nobody is spread along is still a way in
    same = [n for a, n in axes.items() if not varies.get(a, False)]
    if not same or math.prod(same) > 1 and (net.reduce == "none" if output else not net.multicast):
        # Every stop has its own bytes. They enter along one axis, one lane a stop of the other, the farthest first, so the travel hides behind the queue.
        short = axes[net.enter] if axes.get(net.enter, 1) > 1 else min((n for n in axes.values() if n > 1), default=1)
        # Unless a stop's bytes leave faster than they pass one: then the farthest stop is the last to be served.
        travel = max(net.hop, net.hop * short - child / width * (short - 1))
        return child * short / width, net.latency + travel + 2 * net.ramp, child * short * (short + 1) / 2 * (stops / short)
    far = sum(n for n in same if n > 1)
    if not output:
        return child / width, net.latency + net.hop * far + 2 * net.ramp, child * stops
    depth, busy = 0.0, child / width
    for a, n in axes.items():
        if varies.get(a, False) or n <= 1:
            continue
        p = net.shape[a] if net.through else n
        if net.reduce == "two_phase":
            words = child / width
            root = math.sqrt(p)
            # Lemma 5.4 less the vector's own length, which is the busy time.
            depth += (2 * root - 2) * (2 * net.ramp + net.add) + max(2 * words, 2 * words - 2 * words / root + net.hop * p) - words
        elif net.reduce == "chain":
            depth += (p - 1) * (2 * net.ramp + net.hop * bool(net.ramp or not net.through) + net.add)          # in an array the adder is the hop
        else:
            raise NestError(f"network {net.name!r}: reduce is chain, two_phase or none, not {net.reduce!r}")
    return busy, net.latency + depth, child * stops


def analyse(steps: Sequence[Step], problem: Problem, machine: Machine, *, homes: Optional[Mapping[str, str]] = None,
            carried: Sequence[str] = ()) -> Analysis:
    """Count, check and time a nest. ``homes``: role -> the level its tensor lives in (default: the outermost that keeps it). ``carried``: inputs an earlier
    operation left at their innermost level."""
    dims, tensors = problem.dims, problem.tensors
    names = [s.level + REMOTE * s.remote for s in steps]
    physical = lambda name: machine.levels[name.removesuffix(REMOTE)]
    for i, s in enumerate(steps):
        if s.level not in machine.levels:
            raise NestError(f"nest[{i}]: no level {s.level!r}; the machine has {', '.join(machine.levels)}")
        if names[i] in names[:i]:
            raise NestError(f"nest[{i}]: level {s.level!r} appears twice")
        for t in s.keep or ():
            if t not in tensors:
                raise NestError(f"nest[{i}].keep: no tensor {t!r}; the operation has {', '.join(tensors)}")
        if s.via is not None and s.via not in machine.networks:
            raise NestError(f"nest[{i}].via: no network {s.via!r}; the machine has {', '.join(machine.networks) or 'none'}")
        axes: Dict[str, int] = {}
        for d, n, a in s.spread:
            axes[a] = axes.get(a, 1) * n
        for a, n in axes.items():
            room = machine.networks[s.via].shape if s.via else {}
            if a == UNITS:
                continue
            if s.via and a not in room:
                raise NestError(f"nest[{i}].spread: network {s.via!r} has no axis {a!r}; it has {dict(room)}")
            if a in room and n > room[a]:
                raise NestError(f"nest[{i}].spread: {n} stops along {a!r} of {s.via!r}, which has {room[a]}")

    # Coverage. Every loop in order; a dimension's loops must reach its size.
    order: List[Tuple[int, str, int, bool, str]] = []
    for i, s in enumerate(steps):
        order += [(i, d, n, False, "") for d, n in s.loops] + [(i, d, n, True, a) for d, n, a in s.spread]
    for d, size in dims.items():
        if (got := math.prod(n for _, e, n, _, _ in order if e == d)) < size:
            raise NestError(f"the loops over {d} cover {got} of {size}")

    space = [math.prod(n for _, n, _ in s.spread) for s in steps]
    instances = [math.prod(space[:i]) for i in range(len(steps) + 1)]
    for i, s in enumerate(steps):
        if instances[i] > machine.levels[s.level].instances:
            raise NestError(f"nest[{i}]: {instances[i]} copies of {s.level!r} are asked for; the machine has {machine.levels[s.level].instances}")
    if instances[-1] > machine.slots:
        raise NestError(f"the nest multiplies {instances[-1]} pairs at once; the unit can take {machine.slots}")

    # Mean extents: an uneven last tile is counted at its real size, because the mean times the number of tiles is the dimension.
    advance = []
    left = {d: math.prod(n for _, e, n, _, _ in order if e == d) for d in dims}
    for _, d, n, _, _ in order:
        left[d] //= n
        advance.append(left[d])

    def box(t: Tensor, after: int, spread_from: Optional[int] = None) -> _Box:
        """What one instance below step ``after`` holds; with ``spread_from``, what the instances below one copy of that step's units hold together."""
        inside = [(d, n, step) for (i, d, n, sp, axis), step in zip(order, advance) if i >= after or (sp and axis != UNITS and spread_from is not None and i >= spread_from)]
        extent = {d: dims[d] / math.prod(n for (i, e, n, sp, _) in order if e == d) * math.prod(n for e, n, _ in inside if e == d) for d in dims}
        rows = {}
        for c, coordinate in enumerate(t.index):
            if len(coordinate) > 1:
                one, offsets = {0}, {0}
                for d, stride in coordinate:
                    at, far = {0}, {0}
                    for (i, e, n, _, _), step in zip(order, advance):
                        if e == d and i >= after:
                            at = {x + v * step for x in at for v in range(n)}
                    for (i, e, n, sp, axis), step in zip(order, advance):
                        if e == d and i < after and sp and axis != UNITS and spread_from is not None and i >= spread_from:
                            far = {x + v * step for x in far for v in range(n)}
                    one = {x + stride * v for x in one for v in at if v < dims[d]}
                    offsets = {x + stride * v for x in offsets for v in far if v < dims[d]}
                rows[c] = frozenset(one), frozenset(offsets)
        return _Box(extent, rows)

    # A loop that repeats a tensor runs as often as its dimension needs, not as often as its whole-numbered size says.
    real_turns: Dict[int, float] = {}
    for d, size in dims.items():
        mine = [j for j, row in enumerate(order) if row[1] == d]
        first = next((j for j in mine if not order[j][3] and order[j][2] > 1), None)
        if first is not None:
            share = size / math.prod(order[j][2] for j in mine if order[j][3] and j < first)
            inner = math.prod(order[j][2] for j in mine if order[j][3] and j > first)
            others = math.prod(order[j][2] for j in mine if not order[j][3] and j != first)
            real_turns[first] = max(1.0, (share if inner == 1 else math.ceil(share / inner - 1e-9)) / others)

    def outside(after: int) -> List[Tuple[str, int, int, float]]:
        """The temporal loops outside step ``after``: dimension, size, the elements one turn advances, and the turns it really takes."""
        return [(d, n, advance[j], real_turns.get(j, float(n))) for j, (i, d, n, sp, _) in enumerate(order) if i < after and not sp]

    turns = [math.prod(n for d, n in s.loops) for s in steps]
    total_turns = math.prod(turns)
    exact = math.prod(_clocks(size, [(n, sp) for _, e, n, sp, _ in order if e == d]) for d, size in dims.items())
    interval = machine.interval

    traffic: Dict[str, Dict[str, Traffic]] = {name: {} for name in names}
    hops: Dict[str, Dict[str, float]] = {}
    crossing: List[Dict[str, Any]] = []
    held: Dict[str, Dict[str, float]] = {name: {} for name in names}
    # Per step: busy clocks of each resource for tiles coming in and going out, over the whole operation, and one-time latency.
    inward: List[Dict[Tuple[str, str], float]] = [{} for _ in steps]           # (resource, how it overlaps) -> clocks
    outward: List[Dict[Tuple[str, str], float]] = [{} for _ in steps]
    first_in: List[Dict[str, float]] = [{} for _ in steps]     # the first tile in and the last one out, clocks of each resource
    last_out: List[Dict[str, float]] = [{} for _ in steps]
    at_end: List[List[Tuple[Tuple[str, str], float, float, float]]] = [[] for _ in steps]      # outputs that leave after many turns: resource, clocks in all, of one tile, turns
    far = [0.0] * len(steps)
    port: Dict[str, float] = {}
    revisit: Dict[int, float] = {}                             # step -> least clocks between two of its turns, so that a sum is written before it is read back

    def rate(level: Level, read: float, write: float) -> float:
        busy = (read + write) / level.bytes_per_cycle if level.bytes_per_cycle else (math.inf if read + write else 0.0)
        if level.read_bytes_per_cycle:
            busy = max(busy, read / level.read_bytes_per_cycle)
        if level.write_bytes_per_cycle:
            busy = max(busy, write / level.write_bytes_per_cycle)
        return busy

    for role, t in tensors.items():
        keepers = [i for i, s in enumerate(steps) if s.keep is None or role in s.keep]
        home = (homes or {}).get(role)
        if home is not None and home.removesuffix(REMOTE) not in machine.levels:
            raise NestError(f"tensor {role!r} lives in {home!r}, which the machine does not have")
        if home is not None and home + REMOTE in names and role in steps[names.index(home + REMOTE)].keep:
            home += REMOTE
        if home is not None and home in names:
            keepers = [i for i in keepers if i > names.index(home)]
            keepers = [names.index(home)] + keepers
            outer_home = None
        else:
            outer_home = home                                  # lives outside the nest: each tile of the outermost keeper comes from there
            if home is not None:                               # and has no business in a memory reached through its home, or off the die when its home is on it
                keepers = [i for i in keepers if home not in machine.levels[steps[i].level].through and
                           not (machine.levels[steps[i].level].off_die and not machine.levels[home].off_die)]
        if not keepers and outer_home is None:
            raise NestError(f"no level keeps tensor {role!r}")
        element, partial = t.element_bytes, t.sum_bytes or t.element_bytes
        chain: List[Any] = ([None] if outer_home is not None else []) + keepers + ["unit"]
        for p, c in zip(chain, chain[1:]):
            parent = outer_home if p is None else names[p]
            top = 0 if p is None else p                        # the first step whose fan-out lies between the two
            below = len(steps) if c == "unit" else c
            loops = outside(below)
            mine, ours = box(t, below), box(t, below, top)
            child, union = _moved(t, mine, loops), _moved(t, ours, loops)
            kids, parents = instances[below], instances[top]
            if c == "unit":
                # No storage in the multiplier: it takes its operands anew at every turn.
                every = math.prod(n if d in t.dims else real for d, n, _, real in loops)
                child, union = mine.volume(t) * every, ours.volume(t) * every
            fan = [(i, steps[i]) for i in range(top, below) if space[i] > 1]
            nets = [(i, s, machine.networks[s.via]) for i, s in fan if s.via]
            combined = all(n.reduce != "none" if t.output else n.multicast for _, _, n in nets) if nets else True
            up = union * math.prod(n for _, s in fan for _, n, axis in s.spread if axis == UNITS) if combined else child * kids / parents
            every_one = box(t, 0).volume(t) / max(1, math.prod(n for i, d, n, sp, _ in order if sp and i < top and d in t.dims))
            first_up = min(every_one, up)                          # elements of the parent that are written for the first time
            if c != "unit":
                held[names[c]][role] = mine.volume(t) * (partial if t.output else element)
            if role in carried and not t.output and c != "unit":
                child = union = up = 0.0
            if not t.output:
                read_p, write_p = up * element * parents, 0.0
                read_c, write_c = 0.0, child * element * kids
                down_bytes, up_bytes = child * element, 0.0
            else:
                again_p = max(0.0, up - first_up)
                final_p = first_up if p is None or p == chain[0] else 0.0
                # What reaches the home for the last time is finished; everything else is a partial sum.
                write_p = (final_p * element + (up - final_p) * partial) * parents
                read_p = again_p * partial * parents
                read_c = child * partial * kids
                write_c = read_p if c != "unit" else 0.0       # of several copies that add to one sum, one takes the old value
                # An old sum goes to one of the copies that add to it; without adders on the way it stays with the parent.
                sharers = math.prod(n for _, s in fan for d, n, axis in s.spread if d not in t.dims and axis != UNITS) if combined else 1
                down_bytes, up_bytes = again_p * partial * parents * sharers / kids if combined or c != "unit" else 0.0, child * partial
            traffic.setdefault(parent, {}).setdefault(role, Traffic()).add(read_p, write_p)
            if c != "unit":
                traffic[names[c]].setdefault(role, Traffic()).add(read_c, write_c)
            crossing.append({"tensor": role, "from": parent, "to": "unit" if c == "unit" else names[c], "bytes_out_of_parent": read_p, "bytes_into_parent": write_p,
                             "copies": kids // max(parents, 1)})

            # Time, seen from one busy instance on each side.
            at = below - 1
            tiles = math.prod(turns[:below])
            parent_level = physical(parent)
            ports = instances[top + 1] if parent.endswith(REMOTE) else parents            # a remote level is all its copies at once
            sides = {f"port:{parent.removesuffix(REMOTE)}": (rate(parent_level, read_p / ports, 0.0), rate(parent_level, 0.0, write_p / ports))}
            if c != "unit":
                level_c = physical(names[c])
                key = f"port:{names[c].removesuffix(REMOTE)}"
                old = sides.get(key, (0.0, 0.0))
                sides[key] = (old[0] + rate(level_c, 0.0, write_c / kids), old[1] + rate(level_c, read_c / kids, 0.0))
            reach_in = reach_out = 0.0
            for i, s, net in nets:
                along: Dict[str, int] = {}
                varies: Dict[str, bool] = {}
                whole = 1                                      # copies of the unit, each with this network to itself
                for d, n, a in s.spread:
                    if a == UNITS:
                        whole *= n
                        continue
                    along[a] = along.get(a, 1) * n
                    varies[a] = varies.get(a, False) or (d in t.dims and n > 1)
                deeper = [(d, n) for q, x in fan if q > i for d, n, _ in x.spread]
                inner = math.prod(n for d, n in deeper if d in t.dims or not combined)          # what one stop passes on to the levels below it
                into, out = down_bytes * inner, up_bytes * inner
                road = "" if net.kind == "bus" else "/" + ("".join(sorted(a for a in net.shape if not varies.get(a, False) and along.get(a, 1) > 1)) or net.enter or "x")
                one_stop = _moved(t, box(t, below, i + 1), loops) if c != "unit" else box(t, below, i + 1).volume(t)
                every_stop = _moved(t, box(t, below, i), loops) if c != "unit" else box(t, below, i).volume(t)
                shared = every_stop / one_stop if one_stop else 0.0
                lane = hop_in = hop_out = lane_out = 0.0
                if into:
                    lane, reach, hop_in = _line(net, role, into, along, varies, False, into * shared)
                    reach_in += reach
                if out:
                    lane_out, reach, hop_out = _line(net, role, out, along, varies, True, out * shared)
                    reach_out += reach
                old = sides.get(f"net:{net.name}{road}", (0.0, 0.0))          # what travels along x and what travels along y use different wires
                sides[f"net:{net.name}{road}"] = (old[0] + lane, old[1] + lane_out)
                hops.setdefault(net.name, {})
                hops[net.name][role] = hops[net.name].get(role, 0.0) + (hop_in + hop_out) * instances[i] * whole
            mode = "stream" if c == "unit" else _overlap(steps[c], physical(names[c]), role)
            for key, (a, b) in sides.items():
                if key.startswith("port:"):
                    port[key] = port.get(key, 0.0) + a + b
                where = (f"{key}/{role}" if key.startswith("net:") and isinstance(machine.networks[key[4:].split("/")[0]].width, Mapping) else key), mode
                inward[at][where] = inward[at].get(where, 0.0) + a
                outward[at][where] = outward[at].get(where, 0.0) + b
                stays = tiles * mine.volume(t) / child if t.output and child and c != "unit" else 1.0       # turns that add to one output tile before it leaves
                if t.output and mode != "none" and stays > 1 + 1e-9:
                    at_end[at].append((where, b, b * mine.volume(t) / child, stays))
                elif t.output:
                    last_out[at][where] = last_out[at].get(where, 0.0) + b / tiles
                elif child:
                    first_in[at][where] = first_in[at].get(where, 0.0) + a * mine.volume(t) / child
            if t.output:
                if c == "unit":
                    # A sum can be read again only once it has come out of the adders and been written.
                    back = next(((i, j) for i in range(len(steps) - 1, -1, -1) for j in range(len(steps[i].loops) - 1, -1, -1)
                                 if steps[i].loops[j][0] not in t.dims and steps[i].loops[j][1] > 1), None)
                    if back is not None:
                        at_step, j = back
                        between = math.prod(n for _, n in steps[at_step].loops[j + 1:]) * steps[p if isinstance(p, int) else 0].sums
                        wait = reach_out + nets[0][2].add + machine.turnaround if nets else 1.0
                        revisit[at_step] = max(revisit.get(at_step, 0.0), wait / between)
            far[at] += (max(reach_in, reach_out) if t.output else reach_in) if nets else 0.0       # an old sum rides the same adders as the new one

    for i, s in enumerate(steps):
        level = machine.levels[s.level]
        mine = {} if s.remote else {r: b for r, b in held[names[i]].items() if (homes or {}).get(r) != s.level}
        if level.keeps is not None and (wrong := set(mine) - set(level.keeps)):
            raise NestError(f"nest[{i}]: {s.level!r} cannot hold {', '.join(sorted(wrong))}; it is built for {', '.join(level.keeps)}")
        # A double buffer is for a tile that changes; one that stays for the whole operation is held once.
        twice = {r for r in mine if _overlap(s, level, r) == "tile" and any(n > 1 and d in tensors[r].dims for q in steps[:i] for d, n in q.loops)}
        need = sum(b * (1 + (r in twice)) + (s.sums - 1) * b * tensors[r].output for r, b in mine.items())
        if need > level.capacity_bytes * (1 + 1e-9):
            parts = [f"{r} {b:,.0f}{' twice, for the next tile' if r in twice else ''}{f' in {s.sums} sums' if tensors[r].output and s.sums > 1 else ''}" for r, b in mine.items()]
            raise NestError(f"nest[{i}]: {s.level!r} must hold {need:,.0f} B a copy ({', '.join(parts)}) and has {level.capacity_bytes:,.0f} B")

    pace = interval * exact / total_turns
    steady, late = pace, 0.0
    ideal = pace
    for i in range(len(steps) - 1, -1, -1):
        s, n = steps[i], turns[i]
        before = math.prod(turns[:i + 1])
        barrier = i + 1 < len(steps) and (steps[i + 1].overlap if steps[i + 1].overlap is not None else machine.levels[steps[i + 1].level].overlap) == "none"

        def most(rows, modes, turns_=before):
            """The busiest resource, over the transfers that overlap this way. A port is shared by both directions; a network has lanes each way."""
            total: Dict[Any, float] = {}
            for way, row in enumerate(rows):
                for (key, mode), v in row.items():
                    if mode in modes:
                        key = (key, way) if key.startswith("net:") else key
                        total[key] = total.get(key, 0.0) + v
            return max(total.values(), default=0.0) / turns_

        beside = ("stream", "tile")
        series = most([inward[i]], ("none",)) + most([outward[i]], ("none",))
        if barrier:                                            # nothing of the next tile starts before this one has left
            steady, late = n * (s.start + max(series + steady + late + far[i], revisit.get(i, 0.0))), 0.0
        else:
            pitch = max(steady, most([inward[i], outward[i]], beside))
            first, last = most([first_in[i]], ("tile",), 1), most([last_out[i]], ("tile",), 1)
            each = most([inward[i]], ("tile",))
            used = steady * min(n, max(1.0, first / each if each else 1.0))              # the work on one tile, which may serve several turns
            late += first + used + last - max(first, used, last) + far[i]
            if at_end[i]:
                # The last tile leaves when all work is done, or word by word during the last turn, and nothing else hides it but what the pitch already set aside for tiles leaving.
                rest = dict(outward[i])
                for where, whole, _, _ in at_end[i]:
                    rest[where] -= whole
                saved = pitch - max(steady, most([inward[i], rest], beside))
                late += max(max(0.0, one - stays * saved - (pitch if where[1] == "stream" else 0.0)) for where, _, one, stays in at_end[i])
            steady = n * (s.start + max(pitch + series, revisit.get(i, 0.0)))
        ideal *= n
    limits = dict(port)
    for way, side in ((" in", inward), (" out", outward)):
        for row in side:
            for (key, _), v in row.items():
                if key.startswith("net:"):
                    limits[key + way] = limits.get(key + way, 0.0) + v
    floor = max(limits.values(), default=0.0)
    steady = max(steady, floor)
    cycles = steady + late
    use = problem.macs / (cycles * machine.slots / interval) if cycles else 0.0
    # Where the multiplier-clocks went, each cause measured with the ones before it already taken out.
    placed = instances[-1] / machine.slots
    filled = problem.macs / (instances[-1] * exact) if exact else 0.0
    lost = {"no work placed": 1 - placed, "tiles not full": placed * (1 - filled)}
    busy = placed * filled
    lost["waiting: sums, ports, networks"] = busy * (1 - ideal / steady) if steady else 0.0
    lost["filling and draining"] = busy * ideal / steady - use if steady else 0.0
    return Analysis(tuple(steps), cycles, ideal, steady, late, traffic, hops, crossing, held, {name: instances[i] for i, name in enumerate(names)},
                    instances[-1], use, lost, limits)


def plan(nest: Sequence[Mapping[str, Any]], problem: Problem, machine: Machine, **options: Any) -> Analysis:
    """The nest on the machine; its ``"fit"`` sizes are searched."""
    steps, unknown = resolve(nest, problem.dims, lanes=machine.lanes)
    if not unknown:
        return analyse(steps, problem, machine, **options)
    asked = [d for entry in nest for d, size, *_ in (*(entry.get("for") or ()), *(entry.get("spread") or ())) if size == "fit"]
    grids = [sorted({min(2 ** e, problem.dims[d]) for e in range(math.ceil(math.log2(max(problem.dims[d], 1))) + 1)}) for d in asked]
    if (count := math.prod(map(len, grids))) > SEARCH_LIMIT:
        raise NestError(f"{unknown} 'fit' sizes give {count} nests to try; state some of them (at most {SEARCH_LIMIT})")
    works, why = [], None
    for guess in itertools.product(*grids):
        try:
            found = analyse(resolve(nest, problem.dims, fit=guess, lanes=machine.lanes)[0], problem, machine, **options)
        except NestError as error:
            why = why or error
            continue
        works.append((found.cycles, sum((t.read_bytes + t.write_bytes) * machine.levels[level.removesuffix(REMOTE)].pj_per_byte for level, per in found.traffic.items() for t in per.values()), found))
    if not works:
        raise NestError(f"no 'fit' size works; the first refusal: {why}")
    fastest = min(works, key=lambda w: w[0])[0]
    return min((w for w in works if w[0] <= 1.01 * fastest), key=lambda w: w[1])[2]


def product(m: int, n: int, k: int, g: int = 1, *, a: float = 1.0, b: float = 1.0, c: float = 1.0, sums: float = 4.0, shared: Sequence[str] = ()) -> Problem:
    """C[M,N] += A[M,K] B[K,N], ``g`` times. ``a, b, c, sums``: bytes an element; ``shared``: tensors that are the same in all ``g``."""
    text = {"A": "M, K", "B": "K, N", "C": "M, N"}
    size = {"A": a, "B": b, "C": c}
    return Problem({"G": g, "M": m, "N": n, "K": k},
                   {r: Tensor(r, index(text[r] if r in shared else "G, " + text[r]), size[r], r == OUTPUT, sums if r == OUTPUT else 0.0) for r in "ABC"})
