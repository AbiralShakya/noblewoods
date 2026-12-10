"""Default backends: alpha_beta (collectives), roofline (vector ops), fields (memory access),
w_per_mm2 (thermal), all first-order and unvalidated against measurement; and the thermal
slot ``hotspot`` over noblewoods/backends/hotspot.py (HotSpot 7.0, when installed)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

from typing import Any, Dict, List, Mapping, Optional, Tuple

from noblewoods._resources import resource_path

from noblewoods.backends import VectorCost, register_backend
from noblewoods.mappers.base import UNVALIDATED, EvaluationError, class_value, vector_cycles, vector_energy_j
from noblewoods.spec import HardwareSpec, MemoryLevel

PJ = 1e-12            # J per pJ
US = 1e-6             # s per us
HZ_PER_GHZ = 1e9


# Routes, as the links they cross (structural): a direct link, or NPU -> switch -> NPU.
DIRECT_ROUTE = ("npu->npu",)
SWITCH_ROUTE = ("npu->switch", "switch->npu")
# Torus/mesh dimensions; ring, switch and fully_connected are one-dimensional.
_MULTI_DIM = {"torus2d": 2, "torus3d": 3, "mesh2d": 2}
_TOPOLOGIES = ("ring", "switch", "fully_connected") + tuple(_MULTI_DIM)


def _ndims(topology: str) -> int:
    return _MULTI_DIM.get(topology, len(DIRECT_ROUTE))


def default_dims(npus: int, topology: str) -> Tuple[int, ...]:
    """Torus/mesh shape when the spec gives none (or its dims do not multiply to the group):
    the factorisation into ndims factors >= 2 with the smallest largest factor, then the
    largest smallest factor, ascending (same rule as backends/astrasim.default_dims)."""
    nd = _ndims(topology)
    if topology not in _MULTI_DIM:
        return (int(npus),)
    best: Optional[Tuple[int, ...]] = None

    def rec(rem: int, k: int, lo: int, acc: Tuple[int, ...]) -> None:
        nonlocal best
        if k == 1:
            if rem >= lo:
                cand = acc + (rem,)
                if best is None or (max(cand), -min(cand)) < (max(best), -min(best)):
                    best = cand
            return
        f = lo
        while f * f <= rem:
            if rem % f == 0:
                rec(rem // f, k - 1, f, acc + (f,))
            f += 1

    rec(int(npus), nd, 2, ())
    if best is None:                      # a prime group on a torus: one ring over all of it
        return (int(npus),) + (1,) * (nd - 1)
    return best


def _ring_dist_sum(k: int) -> int:
    """Sum over the k-1 other nodes of the shortest bidirectional-ring distance (= floor(k^2/4))."""
    return sum(min(d, k - d) for d in range(1, k))


def ring_sent_bytes(kind: str, n: float, p: int) -> float:
    """Bytes each rank injects for buffer size n (nccl-tests convention, Op.collective_bytes):
    all_reduce 2(p-1)/p n; all_gather / reduce_scatter / all_to_all (p-1)/p n; p2p n."""
    if p <= 1:
        return 0.0
    if kind == "all_reduce":
        return 2.0 * (p - 1) / p * n
    if kind in ("all_gather", "reduce_scatter", "all_to_all"):
        return (p - 1) / p * n
    if kind == "p2p":
        return float(n)
    raise EvaluationError(f"unknown collective {kind!r}")


def alpha_beta(kind: str, n: float, p: int, ic: Any) -> Dict[str, Any]:
    """Alpha-beta time and wire traffic for one collective, the formulas of
    backends/astrasim.alpha_beta_time (one-way rings):

    ring          AR 2(p-1)/p n/B + 2(p-1)a;  RS, AG (p-1)/p n/B + (p-1)a
    switch        ring algorithm through the switch, 2 links per step (latency 2a); B = the chip's
                  links into the fabric used together (links_per_chip x link_bandwidth)
    fully_conn.   direct: AR 2a + 2(n/p)/B;  RS, AG, A2A a + (n/p)/B
    torus/mesh    one ring per dimension k_i, data shrinking per dimension (RS then AG for AR);
                  a mesh line has no wraparound, so each ring step crosses 2 links
    all_to_all    ring/torus: diameter x a + max(busiest link n floor(k^2/4)/(2k), injection
                  (p-1)/p n/(2 d)) / B;  switch 2a + (p-1)/p n/B
    p2p           a + n/B (switch 2a)

    n = Op.collective_bytes (nccl-tests size), B = link_bandwidth_bytes_per_s (per link, per
    direction), a = latency_us per link. ``wire`` = bytes per chip x mean links crossed (for energy).
    """
    if p <= 1 or n <= 0:
        return {"time_s": float(), "wire": float(), "dims": [p]}
    topo, B, a = ic.topology, float(ic.link_bandwidth_bytes_per_s), float(ic.latency_us) * US
    if B <= 0 or a < 0:
        raise EvaluationError("interconnect link_bandwidth must be > 0 and latency_us >= 0")
    if topo not in _TOPOLOGIES:
        raise EvaluationError(f"unknown interconnect topology {topo!r}")
    dims = tuple(ic.dims) if ic.dims and math.prod(ic.dims) == p else default_dims(p, topo)
    dims = tuple(k for k in dims if k > 1) or (p,)
    sent = ring_sent_bytes(kind, n, p)
    if topo == "switch":
        B = B * float(ic.links_per_chip)
    route = len(SWITCH_ROUTE) if topo == "switch" else len(DIRECT_ROUTE)
    if kind == "p2p":
        return {"time_s": route * a + n / B, "wire": n * route, "dims": list(dims)}
    if kind == "all_to_all":
        if topo == "fully_connected":
            t, hops = a + (n / p) / B, float(len(DIRECT_ROUTE))
        elif topo == "switch":
            t, hops = route * a + (p - 1) / p * n / B, float(route)
        else:
            link_load = max(n * _ring_dist_sum(k) / (2 * k) for k in dims)
            inject = (p - 1) / p * n / (2 * len(dims))
            t = sum(k // 2 for k in dims) * a + max(link_load, inject) / B
            hops = sum((p // k) * _ring_dist_sum(k) for k in dims) / (p - 1)
        return {"time_s": t, "wire": sent * hops, "dims": list(dims)}
    if topo == "fully_connected":
        steps = 2 if kind == "all_reduce" else 1
        return {"time_s": steps * a + steps * (n / p) / B, "wire": sent, "dims": list(dims)}
    # a mesh line has no wraparound: a ring step there also crosses two links
    hop = len(SWITCH_ROUTE) if topo in ("switch", "mesh2d") else len(DIRECT_ROUTE)
    lat = bw = 0.0
    if kind in ("reduce_scatter", "all_reduce"):
        size = n
        for k in dims:
            bw += (k - 1) / k * size / B
            lat += (k - 1) * hop * a
            size /= k
    if kind in ("all_gather", "all_reduce"):
        size = n / p
        for k in reversed(dims):
            size *= k
            bw += (k - 1) / k * size / B
            lat += (k - 1) * hop * a
    return {"time_s": lat + bw, "wire": sent * route, "dims": list(dims)}


def _astrasim():
    from noblewoods.backends import astrasim

    return astrasim


def measured_stack(name: Optional[str]) -> Optional[Dict[str, Any]]:
    """A measured collective stack (backends/astrasim_data/measured_stacks.json) by name."""
    if not name:
        return None
    stacks = _astrasim().load_stacks()
    if name not in stacks:
        raise EvaluationError(f"no measured collective stack {name!r}; have {sorted(stacks)}")
    return stacks[name]


def _group_dims(ic: Any, npus: int) -> Optional[Tuple[int, ...]]:
    if ic.topology in ("switch", "fully_connected", "ring") or npus <= 1:
        return None
    return tuple(ic.dims) if ic.dims and math.prod(ic.dims) == npus else default_dims(npus, ic.topology)


def realistic_collective(kind: str, n: float, p: int, ic: Any, chips: Optional[int],
                         stack: Optional[Mapping[str, Any]] = None, live: bool = False) -> Dict[str, Any]:
    """One collective as real systems run it (backends/astrasim): rings, tori and meshes in both
    directions on every axis at once, all-to-all on a switch by its uplink, fully connected
    links bundled per pair (links_per_chip / (chips - 1)); ``live``: ASTRA-sim where
    astrasim.pick_model says it is faithful (live run when installed, else its committed sweep).
    A ring or torus whose chips lack the links for both directions (links_per_chip below the
    model's) runs one way: the one-way formulas of :func:`alpha_beta` with every link used.
    ``stack`` (a measured software stack) scales the links by its efficiency and adds its
    per-call floor, which already holds the link latency. Returns time_s, wire, source."""
    a = _astrasim()
    if p <= 1 or n <= 0:
        return {"time_s": float(), "wire": float(), "source": "none"}
    dims = _group_dims(ic, p)
    topo, why = ic.topology, ""
    if dims is not None and any(k < 2 for k in dims):
        # A group that cannot be shaped with every dimension >= 2 (2 or 3 chips, any prime) lies
        # along one axis: a torus axis is a ring of p chips over the torus's own links; a mesh
        # axis has no wraparound, so its line runs the one-way formulas with two-link wrap steps.
        if topo == "mesh2d":
            one_way = alpha_beta(kind, n, p, ic)
            return {**one_way, "source": f"alpha-beta:mesh_line ({p} chips on one mesh axis, no wraparound)"}
        topo, dims, why = "ring", None, f" (ring: {p} chips on one {ic.topology} axis)"
    try:
        # per-link figures from the whole interconnect; the group's own shape is passed as dims
        whole = dataclasses.replace(ic, dims=None) if dataclasses.is_dataclass(ic) and ic.dims else ic
        args = a.interconnect_args(whole, p, chips=chips)
    except ValueError as e:
        if ic.topology in ("ring", "torus2d", "torus3d", "mesh2d") and "split evenly" in str(e) and stack is None:
            one_way = alpha_beta(kind, n, p, ic)
            return {**one_way, "source": "alpha-beta:one_way (links_per_chip below the bidirectional model's)"}
        raise EvaluationError(f"collective {kind} over {p} chips: {e}") from None
    args["topology"], args["dims"] = topo, dims
    if stack is not None:
        args["link_latency_s"] = float()           # the measured floor contains the link latency
    res = a.collective_time(kind, n, p, run=live, backend="auto" if live else "alpha-beta", stack=stack, **args)
    wire = a.wire_bytes(kind, n, p, args["topology"], dims) * a.hops(kind, p, args["topology"], dims)
    return {"time_s": float(res["time_s"]), "wire": float(wire), "source": res.get("source", "") + why}


class AlphaBeta:
    """Collectives in closed form as real systems run them (backends/astrasim.realistic_alpha_beta_time
    and its all-to-all / fully-connected forms), optionally with a measured software stack."""
    name = "alpha_beta"
    validation = UNVALIDATED
    model = ("alpha-beta as real systems run each topology (astrasim.realistic_alpha_beta_time: both "
             "directions on every ring/torus axis; uplink-bound switch all-to-all; per-pair bundled links when "
             "fully connected); one-way rings where chips lack the links for both directions")
    live = False

    def __init__(self, **_: Any) -> None:
        self.last_source = ""

    def _run(self, op, nccl_bytes, npus, interconnect, system=None, stack=None) -> Dict[str, Any]:
        chips = getattr(system, "chips", None)
        res = realistic_collective(op.collective, float(nccl_bytes), int(npus), interconnect, chips,
                                   measured_stack(stack), live=self.live)
        self.last_source = res["source"]
        return res

    def collective_time(self, op, nccl_bytes, npus, interconnect, system=None, stack=None) -> float:
        return self._run(op, nccl_bytes, npus, interconnect, system, stack)["time_s"]

    def wire_bytes(self, op, nccl_bytes, npus, interconnect, system=None, stack=None) -> float:
        return self._run(op, nccl_bytes, npus, interconnect, system, stack)["wire"]


class AstraSimCollective(AlphaBeta):
    """ASTRA-sim 2.0 where astrasim.pick_model says it is faithful (switch and fully connected
    collectives, ring all-to-all): a live run when the pinned install is present, else its
    committed sweep interpolated; closed forms elsewhere. Every call's source is recorded."""
    name = "astrasim"
    model = ("ASTRA-sim 2.0 analytical network per astrasim.pick_model (live run when installed, else the committed "
             "sweep, labelled per call), realistic closed forms where ASTRA-sim is not faithful")
    live = True


class Roofline:
    """Vector ops: sum over element-op classes of count / (class rate x units x clock);
    energy = sum of count x pJ per class (fallback energy_pj_per_flop)."""
    name = "roofline"
    validation = UNVALIDATED
    model = "vector roofline: sum over element-op classes of count / per-class rate; count x pJ per class"

    def __init__(self, **_: Any) -> None:
        pass

    def vector_op_cost(self, op, unit, hw, home_levels) -> VectorCost:
        cyc, by_class = vector_cycles(op, unit)
        if op.kind == "matmul":
            classes = {"fma": op.flops / 2.0}
        else:
            classes = dict(op.vector_ops) if op.vector_ops else ({"flop": op.flops} if op.flops else {})
        notes: List[str] = []
        missing: set = set()
        energy = vector_energy_j(unit, classes, op.compute_fmt, missing)
        notes += [f"no energy for {m}" for m in sorted(missing)]
        bound = max(by_class, key=lambda c: by_class[c]) if by_class else ""
        return VectorCost(time_s=cyc / (unit.freq_ghz * HZ_PER_GHZ), energy_j=energy, bound=bound, notes=notes)


def _fraction(level: MemoryLevel, field_name: str, v: float) -> float:
    if not 0 < v <= 1:
        raise EvaluationError(f"memory level {level.name!r}: {field_name} must be in (0, 1], got {v}")
    return v


class Fields:
    """Memory access efficiency and energy straight from the MemoryLevel fields."""
    name = "fields"
    validation = UNVALIDATED
    model = ("timed DRAM uses device command, bank, refresh and DQ constraints; other tiers use their "
             "streaming and random service fractions; device energy is separate")

    def __init__(self, **_: Any) -> None:
        pass

    def access_efficiency(self, level: MemoryLevel, pattern: str, *, read_fraction: Optional[float] = None,
                          row_bytes: Optional[float] = None) -> Tuple[float, float]:
        if level.dram_timing:
            from noblewoods.dram_timing import dram_bandwidth

            if pattern == "random" and row_bytes is None:
                row_bytes = level.access_granularity_bytes or level.dram_timing["organization"]["burst_bytes"]
            if read_fraction is None:
                # A gather or an unqualified access uses a read timing in this API.
                read_fraction = float(True)
            return (dram_bandwidth(level, pattern, read_fraction=read_fraction, row_bytes=row_bytes)[
                        "wire_fraction_of_rated"],
                    level.energy_pj_per_bit)
        # the level's own fields: one fraction per pattern (read_fraction / row_bytes are for
        # backends that price the access pattern, e.g. ramulator)
        if pattern == "stream":
            if level.stream_efficiency is None:
                raise EvaluationError(f"memory level {level.name!r} carries traffic but does not state "
                                      f"stream_efficiency (measured streaming bandwidth / bandwidth)")
            return _fraction(level, "stream_efficiency", level.stream_efficiency), level.energy_pj_per_bit
        if pattern == "random":
            if level.random_access_efficiency is None:
                raise EvaluationError(f"memory level {level.name!r} has scattered traffic but does not state "
                                      f"random_access_efficiency")
            return (_fraction(level, "random_access_efficiency", level.random_access_efficiency),
                    level.energy_pj_per_bit)
        raise EvaluationError(f"unknown access pattern {pattern!r}")

    def stream_efficiency_rw(self, level: MemoryLevel) -> Optional[Tuple[float, float]]:
        """(read, write) streaming fractions where the level states both, else None."""
        if level.dram_timing:
            return None
        r, w = level.stream_efficiency_read, level.stream_efficiency_write
        if r is None or w is None:
            return None
        return _fraction(level, "stream_efficiency_read", r), _fraction(level, "stream_efficiency_write", w)


class WPerMm2:
    """Allowed power scale = thermal.max_w_per_mm2 x package.area_mm2 / on-die power.

    A first-order rule: one average power density for the whole footprint, blind to the stack,
    cooler and power distribution. Use ``hotspot`` for stack-aware thermal calculations."""
    name = "w_per_mm2"
    validation = UNVALIDATED
    model = "first-order rule: average power density over package.area_mm2 against thermal.max_w_per_mm2"
    power_scope = "die"          # power_by_unit = power dissipated on the compute die (link_die_fraction applied)

    def __init__(self, **_: Any) -> None:
        pass

    def unchecked_reason(self, hw: HardwareSpec) -> Optional[str]:
        """None when this rule applies to ``hw``; else why the report says 'thermal unchecked'."""
        why = [w for w, missing in (("package.area_mm2 not stated", hw.package.area_mm2 <= 0),
                                    ("thermal.max_w_per_mm2 not stated", hw.thermal.max_w_per_mm2 is None))
               if missing]
        if why and hw.thermal.model == self.name:
            raise EvaluationError(f"{hw.name!r} states thermal.model w_per_mm2 but {' and '.join(why)}")
        return "; ".join(why) or None

    def limit(self, hw: HardwareSpec, power_by_unit: Mapping[str, float]) -> float:
        area, cap = hw.package.area_mm2, hw.thermal.max_w_per_mm2
        if area <= 0 or cap is None:          # no die area or no limit stated: thermal unchecked
            return math.inf
        if cap <= 0:
            raise EvaluationError(f"thermal.max_w_per_mm2 must be > 0 on {hw.name!r} (omit it to state no limit)")
        tot = sum(power_by_unit.values())
        return math.inf if tot <= 0 else cap * area / tot

    def details(self, hw: HardwareSpec, power_by_unit: Mapping[str, float]) -> Dict[str, Any]:
        area, tot = hw.package.area_mm2, sum(power_by_unit.values())
        return {"model": self.name, "area_mm2": area, "w_per_mm2": tot / area if area > 0 else None,
                "max_w_per_mm2": hw.thermal.max_w_per_mm2}


# ---- thermal: HotSpot 7.0 (noblewoods/backends/hotspot.py, used unchanged) ------------------

OFF_STACK = "off_stack"                # power_keys target: dissipated outside package.thermal_stack
PACKAGE_STATIC = "package_static"      # evaluator power key for package.static_power_w (no location)
STACK_DIR = resource_path("physical", "hotspot", "stacks")


def _hotspot_module():
    from noblewoods.backends import hotspot

    return hotspot


def _hotspot_available() -> bool:
    try:
        return bool(_hotspot_module().available())
    except ImportError:
        return False


def resolve_stack_path(ref: str) -> Path:
    """``package.thermal_stack``: a path (absolute, or relative to the working directory or the
    repository root) or the name of a stack in ``physical/hotspot/stacks/``."""
    p = Path(ref)
    cands = (p,) if p.is_absolute() else (p, resource_path(ref), STACK_DIR / p, STACK_DIR / f"{ref}.yaml")
    for c in cands:
        if c.is_file():
            return c.resolve()
    raise EvaluationError(f"package.thermal_stack {ref!r}: no such stack file (give a path or a name in {STACK_DIR})")


def stack_spec_digest(hw: HardwareSpec) -> str:
    """Hash of the spec fields hotspot.stack_from_hardware draws a stack from."""
    rel = {"package": [hw.package.kind, hw.package.area_mm2],
           "compute": [[u.name, getattr(u, "area_mm2", None)] for u in hw.compute],
           "memory": [[m.name, m.location, getattr(m, "area_mm2", None), m.technology] for m in hw.memory]}
    return hashlib.sha256(json.dumps(rel, sort_keys=True, default=str).encode()).hexdigest()


def _power_rules(hw: HardwareSpec) -> Dict[str, Any]:
    return dict((hw.meta.get("thermal_attribution") or {}).get("power_keys") or {})


def _parts(name: str, rule: Any) -> Dict[str, float]:
    """A power_keys rule (a stack key, 'off_stack', or {key: fraction}) as {key: fraction}."""
    if isinstance(rule, str):
        rule = {rule: True}                  # a bare key takes the whole of the unit's power
    parts = {str(k): float(v) for k, v in dict(rule).items()}
    if any(v < 0 for v in parts.values()) or not math.isclose(sum(parts.values()), 1.0):
        raise EvaluationError(f"meta.thermal_attribution.power_keys.{name}: fractions must be >= 0 and sum to 1, "
                              f"got {parts}")
    return parts


def check_power_keys(hw: HardwareSpec, stack: Any) -> None:
    """Every rule names a unit, level, link, 'interconnect' or 'package_static' of ``hw`` and a key
    of the stack (or off_stack); every stack power key receives some unit's power."""
    keys = set(stack.power_keys())
    rules = _power_rules(hw)
    names = [u.name for u in hw.compute] + [m.name for m in hw.memory] + list(hw.links)
    unknown = sorted(set(rules) - set(names) - {"interconnect", PACKAGE_STATIC})
    if unknown:
        raise EvaluationError(f"meta.thermal_attribution.power_keys lists {unknown}: not a compute unit, memory level "
                              f"or link of {hw.name!r}")
    targets = {n for n in names if n in keys and n not in rules}
    for name, rule in rules.items():
        bad = sorted(set(_parts(name, rule)) - keys - {OFF_STACK})
        if bad:
            raise EvaluationError(f"meta.thermal_attribution.power_keys.{name}: {bad} not power keys of stack "
                                  f"{stack.name!r} ({sorted(keys)}) or {OFF_STACK!r}")
        targets |= set(_parts(name, rule))
    idle = sorted(keys - targets)
    if idle:
        raise EvaluationError(f"stack {stack.name!r} power keys {idle} receive no unit's power on {hw.name!r}: map the "
                              f"units that sit there in meta.thermal_attribution.power_keys")


def place_power(hw: HardwareSpec, stack: Any, power_by_name: Mapping[str, float]) -> Tuple[Dict[str, float],
                                                                                         Dict[str, float]]:
    """Evaluator power (W by unit / level / link name, ``interconnect``, ``package_static``) ->
    (W per stack power key, W dissipated off the stack by name).

    A name goes where ``meta.thermal_attribution.power_keys[name]`` says: a stack power key,
    ``off_stack``, or ``{key: fraction}`` (fractions sum to 1). An unlisted name that is itself
    a stack power key goes there; memory levels located ``off_package`` and names the stack
    lists in ``off_stack_power`` go off the stack (as hotspot.limit does). Anything else raises:
    no power is dropped or relocated silently."""
    keys = set(stack.power_keys())
    rules = _power_rules(hw)
    off_pkg = {m.name for m in hw.memory if m.location == "off_package"}
    on = {k: float() for k in sorted(keys)}
    off: Dict[str, float] = {}
    unplaced = []
    for name, w in power_by_name.items():
        rule = rules.get(name)
        if rule is None:
            if name in keys:
                rule = name
            elif name in stack.off_stack_power or name in off_pkg:
                rule = OFF_STACK
            else:
                unplaced.append(name)
                continue
        for k, f in _parts(name, rule).items():
            if k == OFF_STACK:
                off[name] = off.get(name, float()) + w * f
            elif k in keys:
                on[k] += w * f
            else:
                raise EvaluationError(f"meta.thermal_attribution.power_keys.{name}: {k!r} is not a power key of stack "
                                      f"{stack.name!r} ({sorted(keys)}) or {OFF_STACK!r}")
    if unplaced:
        raise EvaluationError(f"power of {sorted(unplaced)} on {hw.name!r} has no place in stack {stack.name!r} (power "
                              f"keys {sorted(keys)}): map each in meta.thermal_attribution.power_keys to a stack key, "
                              f"{{key: fraction}} or {OFF_STACK!r}")
    return on, off


class HotSpotThermal:
    """Thermal slot over HotSpot 7.0 (``noblewoods/backends/hotspot.py``, unchanged).

    The layer stack is drawn live from the spec by ``hotspot.stack_from_hardware(hw,
    package.cooler)`` (dies, floorplan and power keys from areas, locations and technologies;
    every other value one of its declared assumptions), or read from ``package.thermal_stack``
    when the spec names a stack file. ``package.cooler`` is a name in
    ``physical/hotspot/cooling.yaml``; ``thermal.tj_max_c`` limits by tier, layer, layer/region
    or power key; ``thermal.ambient_c`` overrides the cooler's ambient. Power arrives per unit /
    level / link (``power_scope = "stack"``: whole power, not an on-die share); unit and level
    names are the drawn stack's power keys, and ``meta.thermal_attribution.power_keys`` places
    the rest (links).
    Temperatures come from ``hotspot.LinearResponse``: one HotSpot run per stack power key,
    kept for the process (a sweep reuses it), then exact superposition for every power map
    (the model is linear in power). The allowed power scale is LinearResponse.max_power_scale.
    """
    name = "hotspot"
    validation = UNVALIDATED
    model = ("HotSpot 7.0 steady-state grid model of package.thermal_stack under package.cooler against "
             "thermal.tj_max_c, per-key fields superposed (solver checked against exact solutions in "
             "stack inputs carry their model assumptions)")
    power_scope = "stack"
    _responses: Dict[str, Any] = {}      # stack digest -> LinearResponse, shared by every instance

    def __init__(self, workdir: Optional[str] = None, **_: Any) -> None:
        self.workdir = workdir
        self._memo: Dict[Tuple[Any, ...], Tuple[Any, Any]] = {}

    def unchecked_reason(self, hw: HardwareSpec) -> Optional[str]:
        missing = [f for f, v in (("package.cooler", hw.package.cooler), ("thermal.tj_max_c", hw.thermal.tj_max_c))
                   if not v]
        if missing and hw.thermal.model == self.name:
            raise EvaluationError(f"{hw.name!r} states thermal.model hotspot but not {', '.join(missing)}")
        return f"{', '.join(missing)} not stated (thermal model hotspot)" if missing else None

    def stack(self, hw: HardwareSpec) -> Tuple[Any, Any]:
        """(Stack, LinearResponse) for ``hw``; HotSpot runs only the first time a stack is seen."""
        memo_key = (hw.package.thermal_stack, hw.package.cooler, hw.thermal.ambient_c, stack_spec_digest(hw))
        if memo_key in self._memo:
            check_power_keys(hw, self._memo[memo_key][0])
            return self._memo[memo_key]
        hs = _hotspot_module()
        if hw.package.thermal_stack:
            stack = hs.load_stack(resolve_stack_path(hw.package.thermal_stack), hs.with_cooler(hw.package.cooler))
        else:
            stack = hs.stack_from_hardware(hw, hw.package.cooler)
        if hw.thermal.ambient_c is not None:
            stack = dataclasses.replace(stack, cooling=dataclasses.replace(stack.cooling,
                                                                           ambient_c=float(hw.thermal.ambient_c)))
        check_power_keys(hw, stack)
        digest = hashlib.sha256(json.dumps(hs.describe_stack(stack), sort_keys=True, default=str).encode()).hexdigest()
        resp = self._responses.get(digest)
        if resp is None:
            resp = HotSpotThermal._responses[digest] = hs.LinearResponse(stack, self.workdir)
        self._memo[memo_key] = (stack, resp)
        return stack, resp

    def limit(self, hw: HardwareSpec, power_by_unit: Mapping[str, float]) -> float:
        stack, resp = self.stack(hw)
        on, _off = place_power(hw, stack, power_by_unit)
        if not any(v > 0 for v in on.values()):
            return math.inf                   # nothing dissipates on the stack: no limit binds
        return float(resp.max_power_scale(on, dict(hw.thermal.tj_max_c)))

    def details(self, hw: HardwareSpec, power_by_unit: Mapping[str, float]) -> Dict[str, Any]:
        """Hottest junction per limit key at this power, the limiting key and its margin."""
        hs = _hotspot_module()
        stack, resp = self.stack(hw)
        on, off = place_power(hw, stack, power_by_unit)
        grid = resp.grid_c(on)
        lims = {k: float(v) for k, v in hw.thermal.tj_max_c.items()}
        tj: Dict[str, float] = {}
        for label, li, cells, _lim in hs._limit_masks(stack, lims):
            t = max(grid[li][i][j] for i, j in hs._mask_cells(stack, cells))
            tj[label] = max(tj.get(label, -math.inf), t)
        limiting = min(tj, key=lambda k: lims[k] - tj[k]) if tj else None
        return {"model": self.name, "stack": stack.name,
                "stack_file": (str(resolve_stack_path(hw.package.thermal_stack)) if hw.package.thermal_stack
                               else "drawn from the spec (hotspot.stack_from_hardware)"),
                "cooler": stack.cooling.name, "ambient_c": stack.cooling.ambient_c, "tj_c": tj, "tj_max_c": lims,
                "limiting": limiting, "margin_c": (lims[limiting] - tj[limiting]) if limiting else None,
                "power_on_stack_w": on, "power_off_stack_w": off, "method": resp.source.get("method"),
                "hotspot_runs": len(resp.source.get("runs", {})), "stack_sources": resp.source.get("sources"),
                "stack_assumptions": resp.source.get("assumptions")}


register_backend("collective", "alpha_beta", AlphaBeta)
register_backend("collective", "astrasim", AstraSimCollective)
register_backend("vector", "roofline", Roofline)
register_backend("memory", "fields", Fields)


def _ramulator_memory(**kw: Any) -> Any:
    from noblewoods.backends.ramulator import RamulatorMemory   # its tables load on first use

    return RamulatorMemory(**kw)


_ramulator_memory.name = "ramulator"   # type: ignore[attr-defined]
register_backend("memory", "ramulator", _ramulator_memory)
register_backend("thermal", "w_per_mm2", WPerMm2)
register_backend("thermal", "hotspot", HotSpotThermal, available=_hotspot_available,
                 hint="configure a compatible HotSpot executable ($NOBLEWOODS_HOTSPOT "
                      "if PREFIX is not the default), or choose the first-order rule with --backend "
                      "thermal=w_per_mm2, or leave the thermal check out with --exclude-terms thermal")
