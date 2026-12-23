"""What a memory architect asks of a step, as tables: ``vlsr.tables(...)``, ``Comparison.tables()`` and ``vlsr roofline --data DIR`` carry them.

traffic      bytes one operation reads and writes of one tensor at one level. ``passing`` bytes only go through on their way between two others.
occupancy    bytes held at every level while each operation runs: tensors that stay, activations between their first and last use, a nest's tiles.
working_set  bytes a memory would exchange with the next level if it had ``capacity_bytes`` and kept whole tensors, least recently used out first.
             ``first_touch_bytes`` is the part no capacity removes. One row for a capacity and phase.
mapping      how each product ran: unit, loop nest or tile, utilization, and what the rest of the multiplier-clocks waited for.

``product_curve`` is the same question inside one product: the least traffic any tiling reaches at a capacity.
"""
from __future__ import annotations

import bisect
import json
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

STAY = ("weight", "embedding_table", "kv_cache", "recurrent_state", "optimizer_state", "master_weight")


def _step(result: Mapping[str, Any]):
    return (result.get("traffic_log") or {}).get("step")


def traffic(result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    log = result.get("traffic_log") or {}
    if not log.get("kernels"):
        return []
    step = log["step"]
    cls = {a.tensor.name: a.tensor.cls for op in step.ops for a in op.accesses}
    layer = {op.name: op.layer for op in step.ops}
    phase = {op.name: op.phase for op in step.ops}
    out = []
    for name, kernel in log["kernels"].items():
        first = kernel["ops"][0] if kernel["ops"] else name
        for level, per in kernel["access"].items():
            for tensor, (read, write, passing) in per.items():
                if read or write:
                    bare = tensor.split("@")[0]
                    out.append({"operation": name, "layer": layer.get(first), "phase": phase.get(first), "level": level, "tensor": bare, "class": cls.get(bare, "sum"),
                                "read_bytes": read, "write_bytes": write, "passing": passing})
    return out


def occupancy(result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    step, report = _step(result), result.get("report") or {}
    if step is None:
        return []
    home = {r["tensor"]: (r["level"], r["bytes"], r["cls"]) for r in report.get("residency", ())}
    first: Dict[str, int] = {}
    last: Dict[str, int] = {}
    for i, op in enumerate(step.ops):
        for a in op.accesses:
            if a.read_bytes or a.write_bytes:
                first.setdefault(a.tensor.name, i)
                last[a.tensor.name] = i
    kept = set(step.meta.get("retained_activations", ()))
    levels = report.get("levels", ())
    change: Dict[str, List[float]] = {l["name"]: [0.0] * (len(step.ops) + 1) for l in levels}
    stay = {l["name"]: 0.0 for l in levels}
    for name, (level, size, cls) in home.items():
        if level not in stay:
            continue
        if cls in STAY or name not in first or name in kept:
            stay[level] += size
        else:
            change[level][first[name]] += size
            change[level][last[name] + 1] -= size
    decisions = ((result.get("constraints") or {}).get("mapping") or {}).get("decisions") or {}
    out = []
    live = dict.fromkeys(stay, 0.0)
    for i, op in enumerate(step.ops):
        tiles: Dict[str, float] = {}
        plan = decisions.get(op.name) or {}
        for level, held in (plan.get("held_bytes") or {}).items():
            if not level.endswith("(remote)"):
                tiles[level] = sum(b for role, b in held.items() if role not in (plan.get("at_home") or {}).get(level, ())) * plan["copies_used"][level]
        for l in levels:
            name = l["name"]
            live[name] += change[name][i]
            held = stay[name] + live[name] + tiles.get(name, 0.0)
            if held or l["bytes_moved"]:
                out.append({"operation": op.name, "layer": op.layer, "phase": op.phase, "level": name, "stay_bytes": stay[name], "live_bytes": live[name], "tile_bytes": tiles.get(name, 0.0),
                            "capacity_bytes": l["capacity_bytes"], "share": held / l["capacity_bytes"] if l["capacity_bytes"] else None})
    return out


class _Stack:
    """Bytes of the different tensors touched since a tensor was last touched (its LRU stack distance), by a Fenwick tree over the accesses."""

    def __init__(self, n: int):
        self.tree, self.at = [0.0] * (n + 1), {}

    def _add(self, i, x):
        i += 1
        while i < len(self.tree):
            self.tree[i] += x
            i += i & -i

    def _sum(self, i):
        out = 0.0
        while i > 0:
            out += self.tree[i]
            i -= i & -i
        return out

    def touch(self, name: str, size: float, now: int) -> Optional[float]:
        before = self.at.get(name)
        distance = None
        if before is not None:
            distance = self._sum(now) - self._sum(before[0] + 1) + size
            self._add(before[0], -before[1])
        self._add(now, size)
        self.at[name] = (now, size)
        return distance


def working_set(step, capacities: Optional[Sequence[float]] = None, classes: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Traffic to the next level against capacity, for a step's tensors in the order it touches them. A tensor larger than the memory goes by every time."""
    if step is None:
        return []
    keep = set(classes) if classes is not None else None
    events = [(op.phase, a) for op in step.ops for a in op.accesses if (a.read_bytes or a.write_bytes) and (keep is None or a.tensor.cls in keep)]
    stack = _Stack(len(events))
    need: Dict[str, List[Tuple[float, float]]] = {}            # phase -> (bytes the memory must have to avoid it, bytes)
    must: Dict[str, float] = {}
    dirty: Dict[str, Tuple[str, float]] = {}
    for now, (phase, a) in enumerate(events):
        name, size = a.tensor.name, a.tensor.bytes
        distance = stack.touch(name, size, now)
        rows = need.setdefault(phase, [])
        must.setdefault(phase, 0.0)
        if a.read_bytes:
            if distance is None:
                must[phase] += min(a.read_bytes, size) if a.tensor.cls in STAY or name not in dirty else 0.0
                rows.append((size, max(0.0, a.read_bytes - size)))
            else:
                rows.append((distance, min(a.read_bytes, size)))
                rows.append((size, max(0.0, a.read_bytes - size)))
                if name in dirty:                              # it was written here and had to leave before it was read again
                    where, amount = dirty.pop(name)
                    need[where].append((distance, amount))
        if a.write_bytes:
            if name in dirty and a.tensor.cls in STAY:
                where, amount = dirty.pop(name)
                need[where].append((distance or size, amount))
            dirty[name] = (phase, a.write_bytes)
    for name, (phase, amount) in dirty.items():                # what a later step reads leaves the memory once
        cls = next(a.tensor.cls for _, a in events if a.tensor.name == name)
        if cls in STAY or cls == "gradient":
            must[phase] += amount
    if capacities is None:
        top = max((d for rows in need.values() for d, _ in rows), default=1.0)
        capacities = [2.0 ** e for e in range(12, max(13, math.ceil(math.log2(max(top, 2))) + 1))]
    out = []
    for phase, rows in need.items():
        rows = sorted(rows)
        reach = [d for d, _ in rows]
        after = [0.0]
        for _, b in reversed(rows):
            after.append(after[-1] + b)
        for c in capacities:
            i = bisect.bisect_right(reach, c)
            out.append({"phase": phase, "capacity_bytes": c, "traffic_bytes": must[phase] + after[len(rows) - i], "first_touch_bytes": must[phase]})
    return out


def product_curve(m: int, n: int, k: int, capacities: Sequence[float], *, a: float = 1.0, b: float = 1.0, c: float = 1.0) -> List[Dict[str, Any]]:
    """Least traffic of C[m,n] += A[m,k] B[k,n] with one memory of each capacity, over every power-of-two tile and loop order. ``bound_bytes`` is what no
    schedule can beat: 2 m n k / sqrt(S) - 2 S elements (Smith et al., arXiv:1702.02017), for elements of one size, and never less than touching all three."""
    import numpy as np
    grid = [sorted({min(2 ** e, d) for e in range(math.ceil(math.log2(max(d, 1))) + 1)}) for d in (m, n, k)]
    tm, tn, tk = (g.reshape(-1).astype(float) for g in np.meshgrid(*grid, indexing="ij"))
    room = tm * tk * a + tk * tn * b + tm * tn * c
    nm, nn, nk = np.ceil(m / tm), np.ceil(n / tn), np.ceil(k / tk)
    best = np.full(room.shape, np.inf)
    turns = {"M": nm, "N": nn, "K": nk}
    for order in (("M", "N", "K"), ("M", "K", "N"), ("N", "M", "K"), ("N", "K", "M"), ("K", "M", "N"), ("K", "N", "M")):
        def visits(own):                                       # turns of the loops outside, less the innermost run of loops the tensor does not depend on
            count, still = np.ones(room.shape), np.ones(room.shape, bool)
            for d in reversed(order):
                if d in own:
                    still = still & (turns[d] == 1)
                    count = count * 1
                else:
                    count = np.where(still, count, count * turns[d])
            return count
        sums = visits("MN")
        best = np.minimum(best, m * k * a * visits("MK") + k * n * b * visits("KN") + m * n * c * (2 * sums - 1))
    tile = [[int(x) for x in t] for t in zip(tm, tn, tk)]
    out = []
    for size in capacities:
        fits = room <= size
        if not fits.any():
            out.append({"capacity_bytes": size, "traffic_bytes": None, "bound_bytes": None, "tile": None})
            continue
        i = int(np.argmin(np.where(fits, best, np.inf)))
        each = (a + b + c) / 3
        s = size / each
        bound = max(m * k * a + k * n * b + m * n * c, (2.0 * m * n * k / math.sqrt(s) - 2 * s) * each if a == b == c else 0.0)
        out.append({"capacity_bytes": size, "traffic_bytes": float(best[i]), "bound_bytes": bound, "tile": dict(zip(("M", "N", "K"), tile[i]))})
    return out


def mapping(result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    ops = {op["name"]: op for op in ((result.get("report") or {}).get("ops") or ())}
    owner = {member: name for name, k in ((result.get("traffic_log") or {}).get("kernels") or {}).items() for member in k["ops"]}
    decisions = ((result.get("constraints") or {}).get("mapping") or {}).get("decisions") or {}
    out = []
    step = _step(result)
    for op in step.ops if step is not None else ():
        if op.kind != "matmul":
            continue
        kernel = ops.get(owner.get(op.name, op.name)) or {}
        plan = decisions.get(op.name) or {}
        lost = plan.get("lost") or {}
        blocked = max(lost, key=lost.get) if lost else None
        text = plan.get("nest") or {k: plan[k] for k in ("dataflow", "tile", "loop_order", "active_banks", "waves", "algorithm") if plan.get(k)}
        out.append({"operation": op.name, "layer": op.layer, "phase": op.phase, "unit": ", ".join(plan.get("units") or kernel.get("units") or ()), "chosen_by": {"nest": "user", None: "analytic model"}.get(plan.get("decision"), "search"),
                    "products": op.flops / 2, "utilization": plan.get("utilization", kernel.get("utilization")), "bound_by": kernel.get("bound_by"), "blocked_by": blocked, **{f"lost_{re_name(k)}": v for k, v in lost.items()},
                    "schedule": json.dumps(text, default=str) if text else None})
    keys = list(dict.fromkeys(k for row in out for k in row))
    return [{k: row.get(k) for k in keys} for row in out]


def re_name(text: str) -> str:
    return "_".join(text.replace(",", "").replace(":", "").split())


def views(result: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    return {"traffic": traffic(result), "occupancy": occupancy(result), "working_set": working_set(_step(result)), "mapping": mapping(result)}
