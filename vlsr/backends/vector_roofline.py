"""Default vector-op backend: a per-class roofline.

Slot: ``vector_op_cost(op, unit, hw, home_levels) -> dict(time_s, energy_j, bound, source, ...)``.
Validation: docs/backends/LLMCOMPASS.md (A100 only, against LLMCompass's shipped measurements).

Contract followed (vlsr/spec.py, vlsr/ir.py):

* ``op.vector_ops`` are element-op TOTALS for the whole op, by ``VectorClass``; an FMA is one
  element-op. ``op.m`` = rows and ``op.n`` = row length (not used here).
* ``ComputeUnit.vector_rates`` are element-ops per cycle per unit instance, keyed ``"class:fmt"``
  or ``"class"`` (looked up in that order with ``fmt = op.compute_fmt``). A class that no unit
  lists is an error; there is no fallback to ``flops_per_cycle``.
* A class the given unit does not list (exp on a GPU's SFU) is routed to the one other
  vector-capable unit in ``hw`` that lists it; if several do, the ones named in
  ``concurrent_with`` are preferred, and anything still ambiguous raises.
* Units that ran part of the op overlap when ``concurrent_with`` links them (either direction,
  transitively); otherwise their times add. Classes on one unit add.
* ``ComputeUnit.efficiency`` scales a unit's rate per class (key = the VectorClass) or for all of
  its vector work (key ``"vector"``); the class key wins. Values must be in (0, 1]. A class whose
  unit states neither runs at its stated per-class rate, the roofline bound (its compute time is
  a lower bound; weak model 6 in docs/ASSUMPTIONS.md); the result lists such classes under
  ``peak_rate_classes``.
* Every accessed byte is charged at its tensor's home level (``home_levels``: tensor name ->
  level name, index or MemoryLevel) and again at each level in that level's ``staged_through``,
  at ``bandwidth x stream_efficiency`` (required for every level that carries traffic), with
  ``per_unit`` levels' per-instance bandwidth multiplied by the given unit's ``count``, and capped
  by the slowest link on the level's ``link`` path that states lanes and a lane rate. Levels
  stream concurrently (pipelined staging): memory time is the slowest level's.
* Compute and memory overlap (time = max) or not (time = compute + memory) as
  ``FusionSpec.overlap[pattern]`` says, never assumed; ``overlap=`` overrides it. The pattern is
  the declared fusion kind when eligible (or when no fusion policy is supplied), otherwise its
  structural kind ("softmax": exp with a compare; "norm": rsqrt; "activation": exp without a
  compare; "elementwise": otherwise).
* The given unit's ``ComputeUnit.launch_overhead_us`` is added once for an op that is its own
  kernel; ``launch_overhead_us=`` overrides it. An op inside a fusion group the hardware fuses is
  one kernel with the group, so the evaluator charges that group's launch once and this
  function leaves it out (listed under ``excludes``), as it does when no value is stated.
* Energy = element-ops x ``energy_pj_per_vector_op`` (same key lookup) of the unit that ran each class, or None
  (with ``energy_missing_classes``) if any is missing. Data movement is not priced here: the
  evaluator prices ``bytes_by_level`` with its level and link energies.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from vlsr.ir import Op
from vlsr.spec import ComputeUnit, HardwareSpec, MemoryLevel

SOURCE = "vlsr.backends.vector_roofline"

HomeLevels = Mapping[str, Union[str, int, MemoryLevel]]


# ======================================================================================
# Shared helpers (also used by vlsr/backends/llmcompass.py)
# ======================================================================================

def runs_vector(u: ComputeUnit) -> bool:
    return ("vector" in u.executes) if u.executes else u.kind in ("vector", "scalar")


def level(hw: HardwareSpec, ref: Union[str, int, MemoryLevel]) -> Tuple[int, MemoryLevel]:
    if isinstance(ref, MemoryLevel):
        for i, m in enumerate(hw.memory):
            if m is ref or m == ref:
                return i, m
        raise KeyError(f"memory level {ref.name!r} is not in hardware {hw.name!r}")
    if isinstance(ref, int):
        return ref, hw.memory[ref]
    for i, m in enumerate(hw.memory):
        if m.name == ref:
            return i, m
    raise KeyError(f"hardware {hw.name!r} has no memory level {ref!r}; have {[m.name for m in hw.memory]}")


def streaming_bandwidth(hw: HardwareSpec, m: MemoryLevel, instances: int) -> Tuple[float, str]:
    """``bandwidth x stream_efficiency`` (required: no silent 100 %), times ``instances`` (the
    computing unit's count, required) for a ``per_unit`` level, capped by the slowest
    rate-stating link on the level's link path."""
    if m.bandwidth_bytes_per_s <= 0:
        raise ValueError(f"memory level {m.name!r} has no bandwidth")
    if m.stream_efficiency is None:
        raise ValueError(f"memory level {m.name!r} carries traffic but has no stream_efficiency "
                         f"(measured streaming bandwidth / peak)")
    if not 0.0 < m.stream_efficiency <= 1.0:
        raise ValueError(f"memory level {m.name!r}: stream_efficiency must be in (0, 1]")
    per = instances if m.scope == "per_unit" else 1
    bw = m.bandwidth_bytes_per_s * m.stream_efficiency * per
    by = f"memory {m.name}" + (f" x {per} instances" if per != 1 else "")
    path = (m.link,) if isinstance(m.link, str) else tuple(m.link or ())
    for ln in path:
        lb = hw.link(ln).bandwidth_bytes_per_s
        if 0.0 < lb < bw:
            bw, by = lb, f"link {ln}"
    return bw, by


def bytes_by_level(op: Op, hw: HardwareSpec, home_levels: HomeLevels, staged: bool = True) -> Dict[str, float]:
    """Bytes each level carries: at the tensor's home level and (``staged``) every level it is
    staged through on the way to compute (``MemoryLevel.staged_through``), in the directions
    that pass each staging level (``MemoryLevel.staging_directions``)."""
    out: Dict[str, float] = {}
    for a in op.accesses:
        if a.tensor.name not in home_levels:
            raise KeyError(f"op {op.name!r}: tensor {a.tensor.name!r} has no home level")
        _, m = level(hw, home_levels[a.tensor.name])
        out[m.name] = out.get(m.name, 0.0) + a.read_bytes + a.write_bytes
        for name in (tuple(m.staged_through or ()) if staged else ()):
            out[name] = out.get(name, 0.0) + m.staged_payload(name, a.read_bytes, a.write_bytes)
    return out


def check_vector_op(op: Op, unit: ComputeUnit) -> None:
    if op.kind != "vector":
        raise ValueError(f"op {op.name!r} is kind {op.kind!r}, not 'vector'")
    if not op.vector_ops:
        raise ValueError(f"vector op {op.name!r} has no vector_ops class counts")
    if not runs_vector(unit):
        raise ValueError(f"compute unit {unit.name!r} does not execute vector ops")
    if unit.freq_ghz <= 0 or unit.count <= 0:
        raise ValueError(f"compute unit {unit.name!r} needs freq_ghz and count")


def _concurrent(a: ComputeUnit, b: ComputeUnit) -> bool:
    return b.name in a.concurrent_with or a.name in b.concurrent_with


def rate_key(u: ComputeUnit, cls: str, fmt: Optional[str]) -> Optional[str]:
    """The ``vector_rates`` key that applies: ``"class:fmt"``, then ``"class"``, then the class it falls back to
    (``ir.CLASS_FALLBACK``: a reciprocal runs as a divide); None if none."""
    from vlsr.ir import CLASS_FALLBACK
    if fmt and f"{cls}:{fmt}" in u.vector_rates:
        return f"{cls}:{fmt}"
    if cls in u.vector_rates:
        return cls
    return rate_key(u, CLASS_FALLBACK[cls], fmt) if cls in CLASS_FALLBACK else None


def route_class(cls: str, unit: ComputeUnit, hw: HardwareSpec, fmt: Optional[str] = None) -> ComputeUnit:
    """The unit that executes element-op class ``cls`` (at ``fmt``) for an op given to ``unit``."""
    if rate_key(unit, cls, fmt) is not None:
        return unit
    cands = [u for u in hw.compute
             if u.name != unit.name and runs_vector(u) and rate_key(u, cls, fmt) is not None]
    if len(cands) > 1:
        near = [u for u in cands if _concurrent(unit, u)]
        cands = near if near else cands
    if not cands:
        raise KeyError(f"no vector unit of hardware {hw.name!r} lists a rate for element-op class {cls!r}"
                       f"{' at ' + fmt if fmt else ''} (given unit {unit.name!r} has {sorted(unit.vector_rates)})")
    if len(cands) > 1:
        raise ValueError(f"class {cls!r} is listed by several units {[u.name for u in cands]}; "
                         f"state which one runs it next to {unit.name!r} with concurrent_with")
    if cands[0].freq_ghz <= 0 or cands[0].count <= 0:
        raise ValueError(f"compute unit {cands[0].name!r} needs freq_ghz and count")
    return cands[0]


def structural_kind(op: Op) -> str:
    cls = {c for c, n in op.vector_ops.items() if n}
    if "exp" in cls and "compare" in cls:
        return "softmax"
    if "rsqrt" in cls:
        return "norm"
    if "exp" in cls:
        return "activation"
    return "elementwise"


def resolve_overlap(rule, op: Op) -> bool:
    """A FusionSpec.overlap value is a bool, or row-length rules ((max_n | None, bool), ...)
    checked in order against op.n (the row length); the last rule must be a (None, bool)
    catch-all. Never truthiness of the rule list itself."""
    if isinstance(rule, bool):
        return rule
    n = op.n
    for max_n, ov in rule:
        if max_n is None or n <= max_n:
            return bool(ov)
    raise ValueError(f"op {op.name!r}: overlap rules {rule!r} have no catch-all for n={n}")


def overlap_pattern(op: Op) -> str:
    return op.fusion_kind or structural_kind(op)


def _efficiency(u: ComputeUnit, cls: str) -> Tuple[Optional[float], Optional[str]]:
    """The unit's stated efficiency for ``cls`` and its key, or (None, None) when it states none:
    the class then runs at its stated per-class rate (the roofline bound, weak model 6 in
    docs/ASSUMPTIONS.md), and vector_op_cost lists it under ``peak_rate_classes``."""
    for key in (cls, "vector"):
        if key in u.efficiency:
            e = u.efficiency[key]
            if not 0.0 < e <= 1.0:
                raise ValueError(f"unit {u.name!r}: efficiency[{key!r}] must be in (0, 1]")
            return e, key
    return None, None


# ======================================================================================
# The backend
# ======================================================================================

def vector_op_cost(op: Op, unit: ComputeUnit, hw: HardwareSpec, home_levels: HomeLevels, *,
                   overlap: Optional[bool] = None,
                   launch_overhead_us: Optional[float] = None) -> Dict[str, Any]:
    """Roofline time (and element-op energy) of one vector op given to ``unit``.

    ``overlap`` and ``launch_overhead_us`` override ``FusionSpec.overlap`` and
    ``ComputeUnit.launch_overhead_us`` (for sweeps and validation); the result records which
    was used.
    """
    if unit.vector_instructions:
        raise ValueError("the standalone vector roofline cannot schedule routed instruction banks; use design")
    check_vector_op(op, unit)

    # ---- compute: route every class, add classes per unit, combine units by concurrency
    t_cls: Dict[str, float] = {}
    unit_of: Dict[str, str] = {}             # class -> "unit.vector_rates['key']" (for the report)
    ran_on: Dict[str, ComputeUnit] = {}
    eff_used: Dict[str, str] = {}
    at_peak: List[str] = []                  # classes whose unit states no efficiency: run at the stated rate
    t_unit: Dict[str, float] = {}
    units: Dict[str, ComputeUnit] = {}
    for c, n in op.vector_ops.items():
        if not n:
            continue
        if n < 0:
            raise ValueError(f"op {op.name!r}: negative count for class {c!r}")
        u = route_class(c, unit, hw, op.compute_fmt)
        key = rate_key(u, c, op.compute_fmt)
        rate = u.vector_rates[key]
        if rate <= 0:
            raise ValueError(f"unit {u.name!r}: vector rate for {key!r} must be > 0")
        e, ekey = _efficiency(u, c)
        if ekey is not None:
            eff_used[c] = f"{u.name}.efficiency[{ekey!r}] = {e}"
        else:
            at_peak.append(c)
        t = n / ((rate if e is None else rate * e) * u.count * u.freq_ghz * 1e9)
        t_cls[c] = t
        unit_of[c] = f"{u.name}.vector_rates[{key!r}]"
        ran_on[c] = u
        units[u.name] = u
        t_unit[u.name] = t_unit.get(u.name, 0.0) + t
    groups: List[List[str]] = []
    for name in t_unit:                      # connected components of the concurrency relation
        joined = [g for g in groups if any(_concurrent(units[name], units[o]) for o in g)]
        merged = [name] + [o for g in joined for o in g]
        groups = [g for g in groups if g not in joined] + [merged]
    t_compute = sum(max(t_unit[n] for n in g) for g in groups)

    # ---- memory
    b_lvl = bytes_by_level(op, hw, home_levels)
    t_lvl: Dict[str, float] = {}
    cap_by: Dict[str, str] = {}
    for name, b in b_lvl.items():
        bw, by = streaming_bandwidth(hw, level(hw, name)[1], instances=unit.count)
        t_lvl[name] = b / bw
        cap_by[name] = by
    t_mem = max(t_lvl.values()) if t_lvl else 0.0
    mem_level = max(t_lvl, key=t_lvl.get) if t_lvl else None

    # ---- overlap (never assumed)
    patterns = hw.fusion.patterns
    fused = bool(patterns and "none" not in patterns and op.fusion_kind in patterns)
    pattern = overlap_pattern(op) if fused or patterns is None else structural_kind(op)
    if overlap is not None:
        ov, ov_from = bool(overlap), "argument"
    else:
        table = hw.fusion.overlap or {}
        if pattern not in table:
            raise ValueError(f"op {op.name!r}: FusionSpec.overlap of hardware {hw.name!r} does not say whether "
                             f"pattern {pattern!r} overlaps compute with memory (pass overlap= or state it)")
        ov, ov_from = resolve_overlap(table[pattern], op), f"FusionSpec.overlap[{pattern!r}]"
    time_s = max(t_compute, t_mem) if ov else t_compute + t_mem
    bound = "compute" if t_compute >= t_mem else f"memory:{mem_level}"

    # ---- launch overhead
    excludes: List[str] = []
    if launch_overhead_us is not None:
        lo_us, lo_from = launch_overhead_us, "argument"
    else:
        lo_us, lo_from = unit.launch_overhead_us, f"{unit.name}.launch_overhead_us"
    if fused:
        excludes.append(f"kernel launch overhead (op is in fused group {op.fusion_group!r}: charged once per "
                        f"group by the evaluator)")
        lo_us, lo_s = None, None
    elif lo_us is None:
        excludes.append(f"kernel launch overhead ({unit.name}.launch_overhead_us not stated)")
        lo_s = None
    else:
        if lo_us < 0:
            raise ValueError("launch_overhead_us must be >= 0")
        lo_s = lo_us * 1e-6
        time_s += lo_s

    # ---- energy (element-ops only)
    def ekey(u: ComputeUnit, c: str) -> Optional[str]:
        fk = f"{c}:{op.compute_fmt}"
        return fk if fk in u.energy_pj_per_vector_op else (c if c in u.energy_pj_per_vector_op else None)
    missing_e = [c for c in t_cls if ekey(ran_on[c], c) is None]
    energy_j = None if missing_e else sum(
        op.vector_ops[c] * ran_on[c].energy_pj_per_vector_op[ekey(ran_on[c], c)] * 1e-12 for c in t_cls)

    return {
        "time_s": time_s,
        "energy_j": energy_j,
        "bound": bound,
        "source": SOURCE,
        "compute_s": t_compute,
        "compute_s_by_unit": t_unit,
        "compute_s_by_class": t_cls,
        "unit_by_class": unit_of,
        "concurrent_groups": groups,
        "efficiency_applied": eff_used,
        "peak_rate_classes": at_peak,
        "memory_s": t_mem,
        "memory_s_by_level": t_lvl,
        "memory_cap_by_level": cap_by,
        "bytes_by_level": b_lvl,
        "overlap": ov,
        "overlap_from": ov_from,
        "overlap_pattern": pattern,
        "launch_overhead_s": lo_s,
        "launch_overhead_from": lo_from if lo_us is not None else None,
        "energy_missing_classes": missing_e,
        "energy_scope": "vector element-ops only; bytes_by_level is priced by the evaluator",
        "excludes": excludes,
    }
