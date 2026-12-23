"""What a memory architect asks of a step, as tables: ``vlsr.tables(...)``, ``Comparison.tables()`` and ``vlsr roofline --data DIR`` carry them.

traffic      bytes one operation reads and writes of one tensor at one level. ``passing`` bytes only go through on their way between two others.
occupancy    bytes held at every level while each operation runs: tensors that stay, activations between their first and last use, a nest's tiles.
working_set  bytes a memory would exchange with the next level if it had ``capacity_bytes`` and kept whole tensors, least recently used out first.
             ``first_touch_bytes`` is the part no capacity removes. One row for a capacity and phase.
mapping      how each product ran: unit, loop nest or tile, utilization, and what the rest of the multiplier-clocks waited for.

``product_curve`` is the same question inside one product: the least traffic any tiling reaches at a capacity.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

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
    home = {r["tensor"]: (r["level"], r["bytes"], r["cls"]) for r in report.get("residency", ()) if not r["is_transient"]}      # a transient streams through, tile by tile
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
    kernels = {op["name"]: op for op in report.get("ops", ())}
    owner = {member: name for name, k in (result["traffic_log"].get("kernels") or {}).items() for member in k["ops"]}
    out = []
    live = dict.fromkeys(stay, 0.0)
    for i, op in enumerate(step.ops):
        tiles: Dict[str, float] = {}
        plan = decisions.get(op.name) or {}
        for level, held in (plan.get("held_bytes") or {}).items():
            if not level.endswith("(remote)"):
                tiles[level] = sum(b for role, b in held.items() if role not in (plan.get("at_home") or {}).get(level, ())) * plan["copies_used"][level]
        if not plan.get("held_bytes"):                         # the engine's own plan states what it reserves
            for tile in ((kernels.get(owner.get(op.name, op.name)) or {}).get("tile_plans") or {}).values():
                for level, size in (tile.get("reserved_bytes") or {}).items():
                    tiles[level] = tiles.get(level, 0.0) + size
        for l in levels:
            name = l["name"]
            live[name] += change[name][i]
            held = stay[name] + live[name] + tiles.get(name, 0.0)
            if held or l["bytes_moved"]:
                out.append({"operation": op.name, "layer": op.layer, "phase": op.phase, "level": name, "stay_bytes": stay[name], "live_bytes": live[name], "tile_bytes": tiles.get(name, 0.0),
                            "capacity_bytes": l["capacity_bytes"], "share": held / l["capacity_bytes"] if l["capacity_bytes"] else None})
    return out


def working_set(step, capacities: Optional[Sequence[float]] = None, classes: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Traffic to the next level against capacity, for a step's tensors in the order it touches them: a memory that keeps whole tensors, throws out the one
    not used for longest, writes back what a later operation or the next step reads, and lets a tensor larger than itself go by."""
    if step is None:
        return []
    keep = set(classes) if classes is not None else None
    events = [(op.phase, a.tensor.name, a.tensor.bytes, a.read_bytes, a.write_bytes, a.tensor.cls in STAY or a.tensor.cls == "gradient")
              for op in step.ops for a in op.accesses if (a.read_bytes or a.write_bytes) and (keep is None or a.tensor.cls in keep)]
    later: List[bool] = []                                     # is the tensor read again after this access
    ahead = set()
    for _, name, _, read, _, _ in reversed(events):
        later.append(name in ahead)
        if read:
            ahead.add(name)
    later.reverse()
    if capacities is None:
        top = sum({name: size for _, name, size, _, _, _ in events}.values())
        capacities = [2.0 ** e for e in range(12, max(13, math.ceil(math.log2(max(top, 2))) + 1))]
    out = []
    for room in capacities:
        inside: Dict[str, float] = {}                          # name -> bytes, oldest first
        dirty: Dict[str, float] = {}
        full, seen = 0.0, set()
        moved: Dict[str, float] = {}
        first: Dict[str, float] = {}
        wanted: Dict[str, bool] = {}
        for now, (phase, name, size, read, write, stays) in enumerate(events):
            moved.setdefault(phase, 0.0)
            first.setdefault(phase, 0.0)
            wanted[name] = later[now] or stays
            here = inside.pop(name, None)
            if here is not None:
                full -= here
            if read:
                if here is None:
                    moved[phase] += read if size > room else min(read, size)
                if name not in seen and stays:
                    first[phase] += min(read, size)
            seen.add(name)
            if size > room:
                moved[phase] += write
                continue
            if write:
                dirty[name] = min(size, dirty.get(name, 0.0) + write)
            inside[name] = size
            full += size
            while full > room:
                gone = next(iter(inside))
                full -= inside.pop(gone)
                if gone in dirty and wanted[gone]:
                    moved[phase] += dirty[gone]
                dirty.pop(gone, None)
        for name, amount in dirty.items():                     # what the next step reads leaves once
            if wanted[name]:
                moved[events[-1][0]] += amount
        out += [{"phase": phase, "capacity_bytes": room, "traffic_bytes": moved[phase], "first_touch_bytes": first[phase]} for phase in moved]
    phases = list(dict.fromkeys(e[0] for e in events))
    return sorted(out, key=lambda r: (phases.index(r["phase"]), r["capacity_bytes"]))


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
        tiles = kernel.get("tile_plans") or {}
        tile = tiles.get(op.name) or next(iter(tiles.values()), None)     # a fused kernel has one plan for all its members
        text = plan.get("nest") or {k: (tile or plan)[k] for k in ("dataflow", "tile", "grid", "loop_order", "active_banks", "waves", "reserved_bytes") if (tile or plan).get(k)}
        out.append({"operation": op.name, "layer": op.layer, "phase": op.phase, "unit": ", ".join(plan.get("units") or kernel.get("units") or ()), "chosen_by": "user" if plan.get("decision") == "nest" else "search" if tile or plan else "analytic model",
                    "products": op.flops / 2, "utilization": plan.get("utilization", kernel.get("utilization")), "bound_by": kernel.get("bound_by"), "blocked_by": blocked, **{f"lost_{re_name(k)}": v for k, v in lost.items()},
                    "schedule": json.dumps(text, default=str) if text else None})
    keys = list(dict.fromkeys(k for row in out for k in row))
    return [{k: row.get(k) for k in keys} for row in out]


def re_name(text: str) -> str:
    return "_".join(text.replace(",", "").replace(":", "").split())


def views(result: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    return {"traffic": traffic(result), "occupancy": occupancy(result), "working_set": working_set(_step(result)), "mapping": mapping(result)}
