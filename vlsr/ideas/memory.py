"""Where tensors live, which levels they skip, and the loop nest of an operation.

    mine = dataflow(chip, "mlp.*", unit="mxu", nest=[{"level": "hbm", "for": [["N", "rest"], ["K", "rest"]]}, ...])
    mine = place(mine, "kv_cache", "sram")
    mine = bypass(mine, "mlp.*", "buffer", "B")
    print(chosen(result))            # the nest or tile of every operation, the engine's own choices included

Verbs take the chip as a dict and return the edited one, so an ``Idea(chip=...)`` is a line. A nest (``vlsr.ideas.nest``) is checked against the
operation and the machine when the step runs. The engine then prices what it counts: bytes at every level, clocks on the unit.
"""
from __future__ import annotations

import copy
import difflib
import math
import re
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from vlsr.ideas import nest as nests
from vlsr.ideas.nest import Level, Machine, NestError, Network, Problem, Tensor, index
from vlsr.ir import FORMAT_BITS, Op, Workload

RULE = {"ops", "unit", "nest", "carried", "dims", "tensors", "kind"}
PE, ARRAY = "pe", "array"                   # a systolic unit's own registers and wires, when the chip file has no row for them
_HOLDS = {"A": ("input",), "B": ("weight",), "C": ("psum", "output")}
CLASSES = ("weight", "embedding_table", "kv_cache", "recurrent_state", "activation", "gradient", "optimizer_state", "master_weight")


# ---- verbs ---------------------------------------------------------------------------

def hardware(chip: Mapping[str, Any]) -> Dict[str, Any]:
    """The part of a chip dict that lists units and memories, a preset opened first. A chip spec (``chip:`` and ``base:``) has none."""
    from pathlib import Path

    from vlsr.design import _hardware
    if "chip" in chip and "base" in chip:
        raise NestError("a chip spec (chip:, base:) states no list of memories; give a machine or a preset, or use resize on its own fields")
    inner = chip.get("hardware", chip)
    inner = {"extends": inner} if isinstance(inner, str) else inner
    return _hardware(copy.deepcopy(dict(inner)), Path.cwd()) if "extends" in inner else copy.deepcopy(dict(inner))


def with_hardware(chip: Mapping[str, Any], edited: Mapping[str, Any]) -> Dict[str, Any]:
    return {**copy.deepcopy(dict(chip)), "hardware": dict(edited)} if "hardware" in chip else dict(edited)


def row(rows: Sequence[Mapping[str, Any]], name: str, what: str) -> Mapping[str, Any]:
    for r in rows or ():
        if r["name"] == name:
            return r
    raise NestError(f"no {what} {name!r}; the machine has {', '.join(r['name'] for r in rows or ()) or 'none'}")


def dataflow(chip, ops: str, nest: Sequence[Mapping[str, Any]], *, unit: Optional[str] = None, kind: str = "matmul",
             carried: Union[str, Sequence[str]] = (), dims: Optional[Mapping[str, Any]] = None, tensors: Optional[Mapping[str, str]] = None):
    """Run the operations whose name matches ``ops`` (a regular expression, with or without the ``L3.``) by ``nest``. The last rule given that matches wins.
    ``chip`` is a machine or a preset, or a step: a chip spec (``chip:``, ``base:``) has no list of memories to edit, so its nests travel with the step.
    ``carried``: inputs an earlier operation left in place, or ``"auto"``. ``dims`` and ``tensors`` replace C[M,N] = A[M,K] B[K,N], as for a convolution."""
    rule = {"ops": ops, "nest": [dict(e) for e in nest], "kind": kind, **({"unit": unit} if unit else {}), **({"carried": carried if carried == "auto" else list(carried)} if carried else {}),
            **({"dims": dict(dims)} if dims else {}), **({"tensors": dict(tensors)} if tensors else {})}
    if isinstance(chip, Workload):
        return replace(chip, meta={**chip.meta, "nests": [rule, *chip.meta.get("nests", ())]})
    hw = hardware(chip)
    names = {m["name"] for m in hw.get("memory", ())} | {PE}
    for entry in nest:
        if entry.get("level") not in names:
            raise NestError(f"no memory {entry.get('level')!r}; the machine has {', '.join(sorted(names - {PE}))}, and {PE!r} inside a systolic unit")
    if unit is not None:
        row(hw.get("compute"), unit, "unit")
    book = hw.setdefault("meta", {}).setdefault("nests", {})
    book["rules"] = [rule, *book.get("rules", ())]
    return with_hardware(chip, hw)


def bypass(chip: Mapping[str, Any], ops: str, level: str, *tensors: str) -> Dict[str, Any]:
    """The nests that match ``ops`` no longer hold ``tensors`` at ``level``: the level inside asks the level outside for them."""
    hw = hardware(chip)
    touched = 0
    for rule in hw.get("meta", {}).get("nests", {}).get("rules", ()):
        if not re.fullmatch(ops, rule["ops"]) and rule["ops"] != ops:
            continue
        for entry in rule["nest"]:
            if entry["level"] == level:
                have = entry.get("keep") or [*(rule.get("tensors") or "ABC")]
                if missing := set(tensors) - set(have):
                    raise NestError(f"{level!r} does not keep {', '.join(sorted(missing))} in the nest of {rule['ops']!r}; it keeps {', '.join(have)}")
                entry["keep"] = [t for t in have if t not in tensors]
                touched += 1
    if not touched:
        raise NestError(f"no nest for {ops!r} holds anything at {level!r}")
    return with_hardware(chip, hw)


def place(chip: Mapping[str, Any], what: str, level: str) -> Dict[str, Any]:
    """Tensors of class ``what`` (``weight``, ``kv_cache``, ...) live at ``level`` and nowhere else. The planner still checks that they fit."""
    hw = hardware(chip)
    row(hw.get("memory"), level, "memory")
    if what not in CLASSES:
        raise NestError(f"no tensor class {what!r}; choose from {', '.join(CLASSES)}")
    allowed = hw.setdefault("meta", {}).setdefault("residency", {}).setdefault("allowed_classes", {})
    for m in hw["memory"]:
        held = set(allowed.get(m["name"], CLASSES))
        allowed[m["name"]] = sorted(held | {what} if m["name"] == level else held - {what})
    return with_hardware(chip, hw)


def split(step: Workload, ops: str, along: str, share: Mapping[str, float], *, granule: int = 1) -> Workload:
    """Run each matching product in parts at the same time. ``share``: suffix -> fraction of dimension ``along`` (``M`` or ``N``). FLOPs, the bytes that
    depend on ``along`` and the output add up to the original; the other input is read by every part. Name the unit of each part in a dataflow."""
    if along not in ("M", "N"):
        raise NestError("split a product along M (rows) or N (columns); parts of K would each hold a partial sum")
    if len(share) < 2 or abs(sum(share.values()) - 1) > 1e-9 or min(share.values()) <= 0:
        raise NestError(f"the shares are positive and add up to 1, got {dict(share)}")
    out, hit = [], 0
    for op in step.ops:
        if op.kind != "matmul" or not _matches(ops, op.name):
            out.append(op)
            continue
        hit += 1
        size = getattr(op, along.lower())
        cuts, used = [], 0
        for i, (suffix, part) in enumerate(share.items()):
            n = size - used if i == len(share) - 1 else min(size - used, max(1, round(size * part / granule)) * granule)
            cuts.append((suffix, n))
            used += n
        if min(n for _, n in cuts) < 1:
            raise NestError(f"{op.name}: {along}={size} is too small for {len(share)} parts of {granule}")
        roles, _ = problem_of(op)
        moves = {role for role in ("A", "B", "C") if along in {"A": "MK", "B": "KN", "C": "MN"}[role]}
        for i, (suffix, n) in enumerate(cuts):
            f = n / size
            accesses = tuple(replace(a, read_bytes=a.read_bytes * f, write_bytes=a.write_bytes * f, operand_bytes=None if a.operand_bytes is None else a.operand_bytes * f)
                             if roles.get(j) in moves else a if roles.get(j) or not i else replace(a, read_bytes=0.0, write_bytes=0.0) for j, a in enumerate(op.accesses))
            out.append(replace(op, name=f"{op.name}.{suffix}", flops=op.flops * f, accesses=accesses, ordered_spans=(), fusion_group=op.name + ".split",
                               fusion_kind="split", stack_kind=None, **{along.lower(): n}))
    if not hit:
        raise NestError(f"no product matches {ops!r}")
    return replace(step, ops=out)


# ---- an operation as a problem -------------------------------------------------------

def _matches(pattern: str, name: str) -> bool:
    return bool(re.fullmatch(pattern, name) or re.fullmatch(pattern, re.sub(r"^L\d+\.", "", name)))


def _consumed(a) -> float:
    return a.read_bytes if a.operand_bytes is None else float(a.operand_bytes)


def problem_of(op: Op, rule: Optional[Mapping[str, Any]] = None, sums: Optional[str] = None) -> Tuple[Dict[int, str], Problem]:
    """(which access plays which tensor, the loop problem). An element's bytes are what the operation declares over the elements it has."""
    if rule and (rule.get("dims") or rule.get("tensors")):
        if not (rule.get("dims") and rule.get("tensors")) or set(rule["tensors"]) != {"A", "B", "C"}:
            raise NestError(f"{op.name}: give dims and tensors A, B and C together")
        dims = {d: nests.evaluate_size(str(n), {"M": op.m, "N": op.n, "K": op.k, "G": op.count}, f"{op.name}: dims.{d}") for d, n in rule["dims"].items()}
        text = dict(rule["tensors"])
        if math.prod(dims.values()) != round(op.flops / 2):
            raise NestError(f"{op.name}: the dims make {math.prod(dims.values()):,} products and the operation has {op.flops / 2:,.0f}")
    elif op.kind == "matmul":
        if not (op.m and op.n and op.k):
            raise NestError(f"{op.name} states no shape (m, n, k), so it has no loops")
        dims = {"G": max(op.count, 1), "M": op.m, "N": op.n, "K": op.k}
        text = {"A": "M, K", "B": "K, N", "C": "M, N"}
    else:
        return _elementwise(op)
    if unknown := {d for t in text.values() for c in index(t) for d, _ in c} - set(dims):
        raise NestError(f"{op.name}: tensors use {', '.join(sorted(unknown))}, which dims does not give")
    size = lambda role, g: math.prod(_length(c, dims) for c in index(text[role])) * (dims.get("G", 1) if g else 1)
    bits = lambda a: FORMAT_BITS.get(a.tensor.fmt, 8.0) / 8
    roles: Dict[int, str] = {}
    tensors: Dict[str, Tensor] = {}

    def give(role, j, amount):
        a = op.accesses[j] if j is not None else None
        grouped = "G" in dims and dims["G"] > 1 and "G" not in text[role] and (a is None or not amount or
                                                                              abs(math.log(amount / (size(role, True) * bits(a)))) <= abs(math.log(amount / (size(role, False) * bits(a)))))
        where = ("G, " if grouped else "") + text[role]
        each = amount / size(role, grouped)
        partial = FORMAT_BITS[sums] / 8 if sums else each
        tensors[role] = Tensor(a.tensor.name if a else f"{op.name}:{role}", index(where), each, role == "C", partial if role == "C" else 0.0)
        if j is not None:
            roles[j] = role

    reads = [j for j, a in enumerate(op.accesses) if _consumed(a) > 0]
    off = lambda j, role: min(abs(math.log(_consumed(op.accesses[j]) / (size(role, g) * bits(op.accesses[j])))) for g in (False, True))
    stay = lambda j: op.accesses[j].tensor.cls in ("weight", "embedding_table", "kv_cache", "master_weight")
    if len(reads) >= 2:
        pairs = [(off(i, "A") + off(j, "B") + (0.0 if stay(j) or not stay(i) else 1e-3), i, j) for i in reads for j in reads if i != j]
        _, i, j = min(pairs)
        give("A", i, _consumed(op.accesses[i]))
        give("B", j, _consumed(op.accesses[j]))
    else:
        only = reads[0] if reads else None
        role = "B" if only is not None and off(only, "B") < off(only, "A") else "A"
        for r in "AB":
            give(r, only if r == role else None, _consumed(op.accesses[only]) if r == role and only is not None else 0.0)
    writes = [j for j, a in enumerate(op.accesses) if a.write_bytes > 0]
    out = max(writes, key=lambda j: op.accesses[j].write_bytes, default=None)
    give("C", out, op.accesses[out].write_bytes if out is not None else 0.0)
    return roles, Problem(dims, tensors)


def _length(coordinate, dims) -> int:
    return dims[coordinate[0][0]] if len(coordinate) == 1 else sum(k * (dims[d] - 1) for d, k in coordinate) + 1


def _elementwise(op: Op) -> Tuple[Dict[int, str], Problem]:
    """A vector operation: rows M of length N. A row reduction adds a sum ``S`` that goes to every copy again (``T``)."""
    dims = {"M": max(op.m, 1) * max(op.count, 1), "N": max(op.n, 1)}
    shapes = {"M, N": dims["M"] * dims["N"], "N": dims["N"], "M": dims["M"]}
    roles, tensors = {}, {}
    for j, a in enumerate(op.accesses):
        amount = a.read_bytes + a.write_bytes
        if not amount:
            continue
        each = FORMAT_BITS.get(a.tensor.fmt, 8.0) / 8
        shape = min(shapes, key=lambda s: abs(math.log(amount / (shapes[s] * each))))
        role = f"X{j}"
        roles[j] = role
        tensors[role] = Tensor(a.tensor.name, index(shape), amount / shapes[shape], a.write_bytes > 0, amount / shapes[shape] if a.write_bytes else 0.0)
    if op.vector_ops.get("reduce"):
        words = 4.0 * max(1, round(op.vector_ops["reduce"] / (dims["M"] * dims["N"])))
        tensors["S"] = Tensor(f"{op.name}:sum", index("M"), words, True, words)
        tensors["T"] = Tensor(f"{op.name}:sum", index("M"), words)
    return roles, Problem(dims, tensors)


_STATIONARY = {"weight_stationary": "B", "native": "B", "output_stationary": "C", "input_stationary": "A"}


# ---- the machine as the nest sees it -------------------------------------------------

def networks_of(hw) -> Dict[str, Network]:
    out = {}
    for name, fields in (hw.meta.get("nests", {}).get("networks") or {}).items():
        try:
            out[name] = Network(name, **fields)
        except TypeError as error:
            raise NestError(f"network {name!r}: {str(error).split('() ')[-1]}") from None
        if out[name].level is not None and out[name].level not in {m.name for m in hw.memory}:
            raise NestError(f"network {name!r}: no memory row {out[name].level!r} to carry its bytes")
    return out


def _rate(hw, level, clock: float, memory_backend=None) -> Tuple[float, float, float]:
    """Bytes a clock this level and the links on its way deliver to the chip, as the engine itself prices them: a mix, reads, writes."""
    from vlsr.mappers.base import LevelTraffic, transfer_times
    probe = float(2 ** 30)
    out = []
    for read, write in ((probe / 2, probe / 2), (probe, 0.0), (0.0, probe)):
        seconds = max(transfer_times(hw, {level.name: {"probe": LevelTraffic(read_bytes=read, write_bytes=write)}}, 1.0, memory_backend).values(), default=0.0)
        out.append(probe / seconds / clock if seconds else math.inf)
    return tuple(out)


def machine_of(hw, unit, op: Op, problem: Problem, *, names: Sequence[str] = (), used: Optional[Mapping[str, float]] = None) -> Machine:
    from vlsr.mappers.base import issue_rate, level_capacity, vector_cycles
    book = hw.meta.get("nests", {})
    clock = unit.freq_ghz * 1e9
    levels: Dict[str, Level] = {}
    for m in hw.memory:
        if names and m.name not in names:
            continue
        said = (book.get("levels") or {}).get(m.name, {})
        copies = said.get("instances") or (hw.unit(m.owner).count if m.owner else unit.count) if m.scope == "per_unit" or said.get("instances") else 1
        both, read, write = _rate(hw, m, clock)
        free = said.get("workspace_bytes")
        roles = tuple(r for r, holds in _HOLDS.items() if m.holds and set(holds) & set(m.holds)) or None
        room = max(0.0, level_capacity(hw, m) - (used or {}).get(m.name, 0.0)) if free is None else free * copies      # tiles share it with the tensors that live there
        levels[m.name] = Level(m.name, room / copies, both / copies, int(copies), said.get("overlap", "tile"), read / copies, write / copies, through=tuple(m.staged_through or ()), off_die=m.location != "on_die", pj_per_byte=8 * (m.energy_pj_per_bit or 1.0), keeps=roles)
    nets = networks_of(hw)
    fmt = op.compute_fmt
    interval, turnaround = 1.0, 2.0
    if unit.kind == "systolic":
        per_cell = unit.macs_per_pe_per_cycle.get(fmt)
        if per_cell is None:
            raise NestError(f"{unit.name!r} does not multiply {fmt}; it has {', '.join(unit.macs_per_pe_per_cycle)}")
        rows, columns = unit.shape[0], unit.physical_columns(fmt)
        wide = max(1, round(columns * per_cell)) if per_cell > 1 else columns
        slots, interval = unit.count * rows * wide, 1 / min(1.0, per_cell)
        each = {r: t.element_bytes or 1.0 for r, t in problem.tensors.items()}
        partial = problem.tensors["C"].sum_bytes if "C" in problem.tensors else 4.0
        buffered = 1 if unit.fold_pipelining == "none" else 2
        cell = {_STATIONARY[d]: 0 for d in (unit.dataflows or (unit.dataflow,))}
        cell = {r: partial if r == "C" else each.get(r, 0.0) for r in cell}
        levels.setdefault(PE, Level(PE, buffered * max(cell.values()), math.inf, unit.count * rows * wide, "tile" if buffered == 2 else "none", keeps=tuple(cell)))
        nets.setdefault(ARRAY, Network(ARRAY, "line", {"y": rows, "x": wide}, enter="y", through=True, hop=1.0, add=float(unit.wave_row_cycles_by_format.get(fmt, 1)),
                                       width={"A": each.get("A", 1.0), "B": (unit.weight_load_rows_per_cycle or 1) * each.get("B", 1.0), "C": partial}))
    elif unit.kind == "tensor_core":
        slots = max(1, round(unit.count * unit.shape[0] * unit.macs_per_pe_per_cycle[fmt]))
    elif unit.direct_rate:
        raise NestError(f"{unit.name!r} states a rate and no clock or width, so nothing can be laid out on it")
    else:
        lanes = issue_rate(unit, "fma", fmt)
        if not lanes:
            raise NestError(f"{unit.name!r} states no fma rate, so a nest cannot tell how many lanes it has")
        slots, interval = unit.count * max(1, math.floor(lanes)), 1 / min(1.0, lanes)
        if op.kind != "matmul":
            interval = vector_cycles(op, unit)[0] * slots / problem.macs
    return Machine(levels, nets, slots, slots // unit.count, interval, float(book.get("turnaround", turnaround)))


# ---- the mapper ----------------------------------------------------------------------

def schedule(hw, step: Workload) -> Dict[str, Dict[str, Any]]:
    """Operation name -> its rule. A rule that matches nothing, or claims an input is in place when it is not, is an error."""
    book = hw.meta.get("nests") or {}
    if unknown := set(book) - {"rules", "levels", "networks", "turnaround", "at"}:
        raise NestError(f"meta.nests: unknown {', '.join(sorted(unknown))}")
    rules = [*step.meta.get("nests", ()), *(book.get("rules") or [])]
    for i, rule in enumerate(rules):
        if extra := set(rule) - RULE:
            raise NestError(f"meta.nests.rules[{i}]: unknown {', '.join(sorted(extra))}")
    used, out = [0] * len(rules), {}
    present: Dict[str, Tuple] = {}
    for op in step.ops:
        rule = None
        for i, candidate in enumerate(rules):                  # the last one given comes first; an older one it covers completely is replaced, not idle
            if op.kind == candidate.get("kind", "matmul") and _matches(candidate["ops"], op.name) and (op.m or op.n):
                used[i] += 1
                rule = rule or candidate
        if rule is not None:
            out[op.name] = {**rule, "id": next(i for i, r in enumerate(rules) if r is rule), "carried": _in_place(op, rule, present)}
        written = {a.tensor.name for a in op.accesses if a.write_bytes > 0}
        for name in written:
            present.pop(name, None)
        if op.name in out:
            roles, problem = problem_of(op, out[op.name])
            steps, _ = nests.resolve(rule["nest"], problem.dims, lanes=1 << 20)
            for j, role in roles.items():
                if not problem.tensors[role].output:
                    present[op.accesses[j].tensor.name] = _placing(steps, problem, role)
    if idle := [rules[i]["ops"] for i, n in enumerate(used) if not n]:
        bare = sorted({re.sub(r"^L\d+\.", "", op.name) for op in step.ops if op.kind == "matmul"})
        near = difflib.get_close_matches(idle[0], bare, 3, 0.4)
        raise NestError(f"no operation takes the nest for {idle[0]!r}" + (f"; did you mean {', '.join(near)}?" if near else f"; the products are {', '.join(bare[:12])}"))
    return out


def _placing(steps, problem: Problem, role: str) -> Tuple:
    """Which part of the tensor sits where, at the innermost level that keeps it."""
    keepers = [i for i, s in enumerate(steps) if s.keep is None or role in s.keep]
    if len(keepers) < 2:
        return ()
    t = problem.tensors[role]
    coordinate = {d: c for c, terms in enumerate(t.index) for d, _ in terms}
    turns = tuple((coordinate[d], n) for s in steps[:keepers[-1]] for d, n in s.loops if n > 1 and d in coordinate)
    return (steps[keepers[-1]].level, tuple((coordinate.get(d), n, a) for s in steps[:keepers[-1]] for d, n, a in s.spread if n > 1), turns)


def _in_place(op: Op, rule, present) -> Tuple[str, ...]:
    claimed = rule.get("carried") or ()
    if not claimed:
        return ()
    roles, problem = problem_of(op, rule)
    steps, _ = nests.resolve(rule["nest"], problem.dims, lanes=1 << 20)
    where = {role: op.accesses[j].tensor.name for j, role in roles.items() if not problem.tensors[role].output}
    ready = tuple(role for role, name in where.items() if present.get(name) and present[name] == _placing(steps, problem, role) and not present[name][2])
    if claimed == "auto":
        return ready
    if missing := set(claimed) - set(ready):
        raise NestError(f"{op.name}: {', '.join(sorted(missing))} is said to be in place, but no earlier operation left all of it there in the same layout")
    return tuple(claimed)


class NestMapper:
    """Runs the operations that have a nest. The engine asks it for counts and prices them."""
    name = "nest"
    handles_vector = True

    def __init__(self, hw, rules: Mapping[str, Mapping[str, Any]], memory_backend=None):
        self.hw, self.rules, self.decisions, self.memo, self.used = hw, rules, {}, {}, {}

    def __bool__(self) -> bool:
        return bool(self.rules)

    def __contains__(self, name: str) -> bool:
        return name in self.rules

    def unit(self, name: str) -> Optional[str]:
        return self.rules[name].get("unit") if name in self.rules else None

    def _wires(self, found, unit: str, homes):
        """Interfaces a boundary crosses. A memory is on the logic die unless it, or the part it is said to sit at, is staged through wires."""
        rows = {m.name: m for m in self.hw.memory}
        at = (self.hw.meta.get("nests") or {}).get("at") or {}
        carried = {name for name, m in rows.items() if m.staging_access == "fill"}
        named = {s.level for s in found.steps} | {n.via for n in found.steps if n.via}

        def far(name):
            name = name.removesuffix(nests.REMOTE)
            place = at.get(name, name)
            return place if place in rows and any(w in carried for w in rows[place].staged_through or ()) else None

        for crossing in found.crossing:
            a, b = far(crossing["from"]), far(unit if crossing["to"] == "unit" else crossing["to"])
            if a == b:
                continue
            for place in (a, b):
                for wire in (rows[place].staged_through or ()) if place else ():
                    if wire in carried and wire not in named:
                        yield wire, crossing["tensor"], crossing["bytes_out_of_parent"] + crossing["bytes_into_parent"]

    def map(self, op: Op, unit, hw, home_levels):
        from vlsr.mappers.base import EvaluationError
        try:
            return self._map(op, unit, hw, home_levels)
        except NestError as error:
            raise EvaluationError(f"{op.name} on {unit.name}: {error}") from error

    def _map(self, op, unit, hw, home_levels):
        from vlsr.mappers.base import UNVALIDATED, LevelTraffic, MappingResult, weight_load_pj
        rule = self.rules[op.name]
        roles, problem = problem_of(op, rule, unit.accumulator_fmt.get(op.compute_fmt) if op.kind == "matmul" else None)
        homes = {role: home_levels[op.accesses[j].tensor.name].name for j, role in roles.items()}
        for role in problem.tensors:                           # an operand another member of a fused kernel hands over comes from the outermost level that keeps it
            homes.setdefault(role, None)
        outermost = lambda role: next((e["level"] + (nests.REMOTE if e.get("remote") else "") for e in rule["nest"] if e.get("keep") is None or role in e["keep"]), rule["nest"][0]["level"])
        homes = {role: where or outermost(role) for role, where in homes.items()}
        key = (rule["id"], rule["carried"], unit.name, op.compute_fmt, op.kind, tuple(sorted(op.vector_ops.items())), tuple(problem.dims.items()),
               tuple((r, t.index, t.element_bytes, t.sum_bytes, homes[r]) for r, t in problem.tensors.items()))
        if key not in self.memo:
            wanted = {e["level"] for e in rule["nest"]} | {h for h in homes.values() if h}
            machine = machine_of(hw, unit, op, problem, used=self.used, names=wanted | {n.level for n in networks_of(hw).values() if n.level})
            self.memo[key] = nests.plan(rule["nest"], problem, machine, homes=homes, carried=rule["carried"]), machine
        found, machine = self.memo[key]
        rows = {m.name for m in hw.memory}
        accesses: Dict[str, Dict[str, LevelTraffic]] = {}
        notes, extra, missing, loads = [], 0.0, [], 0.0
        if op.kind == "matmul" and op.compute_fmt in ("int8", "int4") and op.compute_fmt not in unit.accumulator_fmt:
            notes.append(f"{unit.name} states no accumulator_fmt for {op.compute_fmt}: a partial sum is counted at the size of the finished value")
        for where, per in found.traffic.items():
            for role, t in per.items():
                if not (t.read_bytes or t.write_bytes):
                    continue
                level = where.removesuffix(nests.REMOTE)
                if level not in rows:
                    if role == "B" and t.write_bytes:
                        loads = t.write_bytes / problem.tensors["B"].element_bytes / math.prod(unit.shape[:2])
                    continue
                slot = accesses.setdefault(level, {}).setdefault(problem.tensors[role].name, LevelTraffic())
                slot.read_bytes += t.read_bytes
                slot.write_bytes += t.write_bytes
        for name, role, amount in self._wires(found, unit.name, homes):
            slot = accesses.setdefault(name, {}).setdefault(problem.tensors[role].name, LevelTraffic())
            slot.read_bytes += amount
        for name, per in found.hops.items():
            wire = machine.networks[name].level
            if wire is None:
                if name != ARRAY:
                    notes.append(f"network {name}: no memory row carries its bytes, so its energy is not charged")
                continue
            for role, amount in per.items():
                accesses.setdefault(wire, {}).setdefault(problem.tensors[role].name, LevelTraffic()).read_bytes += amount
        for j, a in enumerate(op.accesses):                    # tables, masks and other small reads the loops do not name
            if j not in roles and (a.read_bytes or a.write_bytes):
                slot = accesses.setdefault(home_levels[a.tensor.name].name, {}).setdefault(a.tensor.name, LevelTraffic())
                slot.read_bytes += a.read_bytes
                slot.write_bytes += a.write_bytes
        if unit.kind == "systolic" and loads:
            extra = weight_load_pj(unit, op.compute_fmt, loads, notes, missing)
        self.decisions[op.name] = {"decision": "nest", "units": [unit.name], "nest": found.nest(), "utilization": found.utilization, "lost": found.lost,
                                   "cycles": found.cycles, "steady_cycles": found.steady_cycles, "crossing": found.crossing, "held_bytes": {k: v for k, v in found.held.items() if v}, "copies_used": found.used,
                                   "at_home": {level: [r for r, h in homes.items() if h == level] for level in set(homes.values()) if level}}
        return MappingResult(cycles=found.cycles, compute_cycles=found.compute_cycles, stall_cycles=found.cycles - found.compute_cycles, utilization=found.utilization, accesses=accesses,
                             notes=notes, includes_memory_time=True, includes_staging=True, validation=UNVALIDATED, model="loop nest given by the user", extra_energy_pj=extra,
                             missing_energy=tuple(missing), mapper_name=self.name)


def as_nest(plan: Mapping[str, Any], op: Op, unit, homes: Mapping[str, str]) -> List[Dict[str, Any]]:
    """The engine's own plan for a weight-stationary product, as a nest to read, change and give back. ``plan``: an entry of an operation's ``tile_plans``;
    ``homes``: tensor -> the level it lives in."""
    if plan.get("attention_schedule") or set(plan["tile"]) != {"m", "n", "k"} or (plan.get("dataflow") or "weight_stationary") != "weight_stationary":
        raise NestError(f"{op.name}: only a plain weight-stationary tile reads as a nest; this plan is {plan.get('dataflow') or 'attention'}")
    rows, columns = unit.shape[0], unit.physical_columns(op.compute_fmt)
    tile, banks = plan["tile"], plan["active_banks"]
    sums = next((r["level"] for r in plan["lifetimes"] if r["operand"] == "Z"), homes[plan["operands"]["A"]])
    turns = sum(r["bytes_per_bank"] for r in plan["lifetimes"] if r["operand"].startswith("Z.turns")) / max(1, sum(r["bytes_per_bank"] for r in plan["lifetimes"] if r["operand"] == "Z"))
    weights, near = homes[plan["operands"]["B"]], homes[plan["operands"]["A"]]
    copies = ["N", min(banks, math.ceil(op.n / tile["n"])), "units"]
    inner = {"level": sums, "for": [["N", max(1, math.ceil(tile["n"] / columns))], ["M", tile["m"]]], "spread": [copies, ["K", min(op.k, rows), "y"], ["N", min(op.n, columns), "x"]], "via": ARRAY, "sums": 1 + round(turns)}
    outer = {"level": weights, "for": [["G", "rest"], ["M", "rest"], ["N", "rest"], ["K", "rest"]], "keep": ["A", "B", "C"]}
    cell = {"level": PE, "keep": ["B"]}
    if sums == near:                                           # inputs and sums share the level: the tiles below it are the array's
        return [outer, {**inner, "keep": ["A", "C"]}, cell]
    return [outer, {**inner, "keep": ["C"]}, cell]


def chosen(result: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """How the engine ran each operation it mapped: a nest for those that had one, and its own tile, loop order and banks for the others."""
    return ((result.get("constraints") or {}).get("mapping") or {}).get("decisions") or {}
