"""Default backends: alpha_beta (collectives), roofline (vector ops), fields (memory access),
w_per_mm2 (thermal), all first-order and unvalidated against measurement; and the thermal
slot ``hotspot`` over vlsr/backends/hotspot.py (HotSpot 7.0, when installed)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from typing import Any, Dict, Mapping, Optional, Tuple

from vlsr._resources import resource_path

from vlsr.backends import DiePowerSource, StackPower, VectorCost, fixture_thermal, register_backend
from vlsr.marginal_trace import preserve
from vlsr.mappers.base import UNVALIDATED, EvaluationError, class_value, vector_cycles, vector_energy_j
from vlsr.spec import HardwareSpec, MemoryLevel
from vlsr.unpublished import unavailable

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


def alpha_beta(kind: str, n: float, p: int, ic: Any, *, ports_per_peer: int = 1) -> Dict[str, Any]:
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
    topo, B, a = ic.topology, preserve(ic.link_bandwidth_bytes_per_s), float(ic.latency_us) * US
    if B <= 0 or a < 0:
        raise EvaluationError("interconnect link_bandwidth must be > 0 and latency_us >= 0")
    if topo not in _TOPOLOGIES:
        raise EvaluationError(f"unknown interconnect topology {topo!r}")
    dims = tuple(ic.dims) if ic.dims and math.prod(ic.dims) == p else default_dims(p, topo)
    dims = tuple(k for k in dims if k > 1) or (p,)
    sent = ring_sent_bytes(kind, n, p)
    if topo == "switch":
        B = B * float(ic.links_per_chip)
    from vlsr.ethernet import serialization_seconds

    mode = getattr(ic, "ethernet", None)
    ports = ic.links_per_chip if topo == "switch" else ports_per_peer
    rate = getattr(ic, "endpoint_bytes_per_s", None)

    def serialize(amount):
        return serialization_seconds(amount, B, mode, ports=ports,
                                     endpoint_rate=None if rate is None else ports * rate)

    route = len(SWITCH_ROUTE) if topo == "switch" else len(DIRECT_ROUTE)
    if kind == "p2p":
        return {"time_s": route * a + serialize(n), "wire": n * route, "dims": list(dims)}
    if kind == "all_to_all":
        if topo == "fully_connected":
            t, hops = a + serialize(n / p), float(len(DIRECT_ROUTE))
        elif topo == "switch":
            t, hops = route * a + serialize((p - 1) / p * n), float(route)
        else:
            link_load = max(n * _ring_dist_sum(k) / (2 * k) for k in dims)
            inject = (p - 1) / p * n / (2 * len(dims))
            t = sum(k // 2 for k in dims) * a + serialize(max(link_load, inject))
            hops = sum((p // k) * _ring_dist_sum(k) for k in dims) / (p - 1)
        return {"time_s": t, "wire": sent * hops, "dims": list(dims)}
    if topo == "fully_connected":
        steps = 2 if kind == "all_reduce" else 1
        return {"time_s": steps * a + steps * serialize(n / p), "wire": sent, "dims": list(dims)}
    # a mesh line has no wraparound: a ring step there also crosses two links
    hop = len(SWITCH_ROUTE) if topo in ("switch", "mesh2d") else len(DIRECT_ROUTE)
    lat = bw = 0.0
    if kind in ("reduce_scatter", "all_reduce"):
        size = n
        for k in dims:
            bw += (k - 1) * serialize(size / k)
            lat += (k - 1) * hop * a
            size /= k
    if kind in ("all_gather", "all_reduce"):
        size = n / p
        for k in reversed(dims):
            size *= k
            bw += (k - 1) * serialize(size / k)
            lat += (k - 1) * hop * a
    return {"time_s": lat + bw, "wire": sent * route, "dims": list(dims)}


def _astrasim():
    from vlsr.backends import astrasim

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
    if mode := getattr(ic, "ethernet", None):
        from vlsr.ethernet import serialization_seconds

        rate = getattr(ic, "endpoint_bytes_per_s", None)
        ports = ic.links_per_chip // a.modelled_links_per_chip(ic.topology, chips or p)
        if stack is not None:
            raise EvaluationError(f"{mode}: no measured collective stack is qualified for the selected PHY")

        def serialize(amount):
            return serialization_seconds(amount, args["link_bandwidth_bytes_per_s"], mode, ports=ports,
                                         endpoint_rate=None if rate is None else ports * rate)

        result = a.realistic_alpha_beta_time(kind, n, p, serialize=serialize, **args)
        wire = a.wire_bytes(kind, n, p, args["topology"], dims) * a.hops(kind, p, args["topology"], dims)
        return {**result, "wire": wire, "source": f"{result['source']} ({mode} frame service)"}
    if stack is None:
        stack = stated_collective_stack(ic, kind, p)
    if stack is not None:
        args["link_latency_s"] = float()           # the measured floor contains the link latency
    res = a.collective_time(kind, n, p, run=live, backend="auto" if live else "alpha-beta", stack=stack, **args)
    wire = a.wire_bytes(kind, n, p, args["topology"], dims) * a.hops(kind, p, args["topology"], dims)
    return {"time_s": preserve(res["time_s"]), "wire": float(wire), "source": res.get("source", "") + why}


def stated_collective_stack(ic: Any, kind: str, p: int) -> Optional[Dict[str, Any]]:
    """The interconnect's measured collective terms (spec.Interconnect.collective_terms) for ``kind`` over ``p``
    chips, as a one-entry software stack (backends/astrasim.stack_terms): latency latency_us +
    latency_per_peer_us x (p - 1), which replaces the per-link latency, and the links at bandwidth_efficiency.
    None where the interconnect states none for this collective."""
    terms = (getattr(ic, "collective_terms", None) or {}).get(kind)
    if not terms:
        return None
    fixed = (float(terms["latency_us"]) + float(terms["latency_per_peer_us"]) * (int(p) - 1)) * US
    return {"name": f"interconnect.collective_terms.{kind}", "source": terms["source"],
            "bandwidth_efficiency": {kind: {str(int(p)): float(terms["bandwidth_efficiency"])}},
            "fixed_latency_s": {kind: {str(int(p)): fixed}}}


class AlphaBeta:
    """Collectives in closed form as real systems run them (backends/astrasim.realistic_alpha_beta_time
    and its all-to-all / fully-connected forms)."""
    name = "alpha_beta"
    validation = UNVALIDATED
    model = ("alpha-beta as real systems run each topology (astrasim.realistic_alpha_beta_time: both "
             "directions on every ring/torus axis; uplink-bound switch all-to-all; per-pair bundled links when "
             "fully connected); one-way rings where chips lack the links for both directions")
    live = False

    def __init__(self, **_: Any) -> None:
        self.last_source = ""

    def _run(self, op, nccl_bytes, npus, interconnect, system=None, stack=None) -> Dict[str, Any]:
        if stack is not None:
            raise EvaluationError("collective stack: archived measurements are comparison data; "
                                  "declare or assert the interconnect's effective bandwidth and latency")
        chips = getattr(system, "chips", None)
        res = realistic_collective(op.collective, float(nccl_bytes), int(npus), interconnect, chips, live=self.live)
        self.last_source = res["source"]
        return res

    def startup_traversals(self, op, payload, ranks, interconnect, system):
        # Isolate the coefficient of per-link latency on the analytical path
        # with zero and unit startup, leaving all bandwidth arguments intact.
        times = [realistic_collective(op.collective, payload, ranks,
                                     dataclasses.replace(interconnect, latency_us=latency),
                                     system.chips)["time_s"] for latency in (0, 1)]
        return round((times[1] - times[0]) / US)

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
        if unit.vector_instructions:
            from vlsr.vector import service

            cycles, by_class, energy = service(op, unit)
            bound = max(by_class, key=by_class.get) if by_class else ""
            return VectorCost(time_s=cycles / (unit.freq_ghz * HZ_PER_GHZ), energy_j=energy, bound=bound)
        cyc, by_class = vector_cycles(op, unit)
        if op.kind == "matmul":
            classes = {"fma": op.flops / 2.0}
        else:
            classes = dict(op.vector_ops) if op.vector_ops else ({"flop": op.flops} if op.flops else {})
        missing: set = set()
        energy = vector_energy_j(unit, classes, op.compute_fmt, missing)
        bound = max(by_class, key=lambda c: by_class[c]) if by_class else ""
        return VectorCost(time_s=cyc / unit.timing_units_per_s, energy_j=energy, bound=bound, missing_energy=tuple(sorted(missing)))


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
            from vlsr.dram_timing import _bandwidth_readout

            if pattern == "random" and row_bytes is None:
                row_bytes = level.access_granularity_bytes or level.dram_timing["organization"]["burst_bytes"]
            if read_fraction is None:
                # A gather or an unqualified access uses a read timing in this API.
                read_fraction = float(True)
            return (_bandwidth_readout(level, pattern, row_bytes, None, read_fraction)[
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
            efficiency = level.indexed_efficiency(row_bytes)
            if efficiency is None:
                raise EvaluationError(f"memory level {level.name!r} has scattered traffic but does not state "
                                      f"random_access_efficiency for row width {row_bytes!r}")
            return _fraction(level, "random_access_efficiency", efficiency), level.energy_pj_per_bit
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
        missing = [field for field, absent in (("package.area_mm2", hw.package.area_mm2 is None or hw.package.area_mm2 <= 0),
                                               ("thermal.max_w_per_mm2", hw.thermal.max_w_per_mm2 is None))
                   if absent]
        disclosed = unavailable(hw)
        unstated = [f"{field} not stated" for field in missing if field not in disclosed]
        if unstated and hw.thermal.model == self.name:
            raise EvaluationError(f"{hw.name!r} states thermal.model w_per_mm2 but {' and '.join(unstated)}")
        return "; ".join(f"{field} not stated" for field in missing) or None

    def limit(self, hw: HardwareSpec, power_by_unit: Mapping[str, float]) -> float:
        area, cap = hw.package.area_mm2, hw.thermal.max_w_per_mm2
        if area is None or area <= 0 or cap is None:          # no die area or no limit stated: thermal unchecked
            return math.inf
        if cap <= 0:
            raise EvaluationError(f"thermal.max_w_per_mm2 must be > 0 on {hw.name!r} (omit it to state no limit)")
        tot = sum(power_by_unit.values())
        return math.inf if tot <= 0 else cap * area / tot

    def details(self, hw: HardwareSpec, power_by_unit: Mapping[str, float]) -> Dict[str, Any]:
        area, tot = hw.package.area_mm2, sum(power_by_unit.values())
        return {"model": self.name, "area_mm2": area, "w_per_mm2": tot / area if area is not None and area > 0 else None,
                "max_w_per_mm2": hw.thermal.max_w_per_mm2}


# ---- thermal: HotSpot 7.0 (vlsr/backends/hotspot.py, used unchanged) ------------------

OFF_STACK = "off_stack"                # power_keys target: dissipated outside package.thermal_stack
PACKAGE_STATIC = "package_static"      # evaluator power key for package.static_power_w (no location)
STACK_DIR = resource_path("physical", "hotspot", "stacks")


def _hotspot_module():
    from vlsr.backends import hotspot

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
    network = hw.meta.get("package_network", hw.meta.get("fabric", {}))
    rel["network_hosts"] = sorted({row["host"] for row in network.get("network_levels", {}).values()})
    return hashlib.sha256(json.dumps(rel, sort_keys=True, default=str).encode()).hexdigest()


def _parts(path: str, rule: Any) -> Dict[str, float]:
    """Read a destination key or a fractional split."""
    try:
        parts = {rule: float(True)} if isinstance(rule, str) else {str(k): float(v) for k, v in rule.items()}
    except (AttributeError, TypeError, ValueError) as exc:
        raise EvaluationError(f"{path}: give a stack power key or a mapping from keys to fractions") from exc
    if any(v < 0 for v in parts.values()) or not math.isclose(sum(parts.values()), 1.0):
        raise EvaluationError(f"{path}: fractions must be >= 0 and sum to 1, got {parts}")
    return parts


def package_static_residual_parts(hw: HardwareSpec) -> Dict[str, float]:
    from vlsr.hardware_coverage import PACKAGE_STATIC_RESIDUAL_PATH

    residual = (hw.meta.get("thermal_attribution") or {}).get("package_static_residual") or {}
    source = residual.get("source")
    if not isinstance(source, str) or not source.strip():
        raise EvaluationError(f"{PACKAGE_STATIC_RESIDUAL_PATH}.source: state the basis for residual idle placement")
    return _parts(f"{PACKAGE_STATIC_RESIDUAL_PATH}.destinations", residual.get("destinations"))


class _PowerPlacement:
    """Resolve the same component and physical die sources for coverage and deposition."""

    def __init__(self, hw: HardwareSpec, stack: Any) -> None:
        self.hw, self.stack = hw, stack
        self.keys = set(stack.power_keys())
        self.regions = stack._power_parts_raw()
        self.logic_keys = {u.name for u in hw.compute} | {m.name for m in hw.memory if m.location == "on_die"}
        self.memory_elsewhere = {m.name for m in hw.memory if m.location != "on_die"}
        self.off_pkg = {m.name for m in hw.memory if m.location == "off_package"}
        self.components = {u.name for u in hw.compute} | {m.name for m in hw.memory} | hw.links.keys()
        self.serving_ports = {f"serving/{name}" for name in hw.meta.get("serving_adapter_idle_w", ())}
        self.component_names = self.components | self.serving_ports | {"interconnect", PACKAGE_STATIC}
        self.fabric_dies = {row["name"] for row in hw.meta.get("fabric", {}).get("dies", ())}
        inventory = hw.meta.get("package_network", hw.meta.get("fabric", {}))
        self.hosts = {row["host"] for row in inventory.get("network_levels", {}).values()}
        attribution = hw.meta.get("thermal_attribution") or {}
        self.rules = self._rules(attribution, "power_keys")
        self.die_rules = self._rules(attribution, "die_power_keys")

    @staticmethod
    def _rules(attribution: Mapping[str, Any], field: str) -> Mapping[str, Any]:
        rules = attribution.get(field, {})
        if rules is None:
            return {}
        if not isinstance(rules, Mapping) or any(not isinstance(name, str) for name in rules):
            raise EvaluationError(f"meta.thermal_attribution.{field}: give a mapping from source names to destinations")
        return rules

    def _on_host(self, key: str, host: str) -> bool:
        for li, region, _ in self.regions.get(key, ()):
            if region.die or not self.hw.package.thermal_stack:
                if region.die != host:
                    return False
                continue
            group = self.stack.layers[li].group
            if self.memory_elsewhere.intersection(region.keys) or group in self.fabric_dies - {host}:
                return False
            if group != host and not any(k in self.logic_keys and (region.name == k or len(self.regions[k]) == 1)
                                         for k in region.keys):
                return False
        return key in self.regions

    def _destination(self, key: str) -> Dict[str, float]:
        if key in self.keys:
            return {key: float(True)}
        return self.stack.power_aliases.get(key, {})

    def resolve(self, source: str | DiePowerSource) -> Dict[str | None, float]:
        """Resolve physical keys, using None for power dissipated outside the stack."""
        is_die = isinstance(source, DiePowerSource)
        name = source.name if is_die else source
        path = f"meta.thermal_attribution.power_keys.{name}"
        target = name
        rule = self.rules.get(name)
        if is_die:
            path = f"meta.thermal_attribution.die_power_keys.{name}"
            if name not in self.hosts:
                raise EvaluationError(f"{path}: {name!r} is not a declared network logic host")
            rule = self.die_rules.get(name)
            if name not in self.component_names and name in self.rules and name not in self.die_rules:
                rule = self.rules[name]
                path = f"meta.thermal_attribution.power_keys.{name}"
            if rule is None:
                if not self.hw.package.thermal_stack:
                    target = self.hw.compute[0].name
                elif name in self.component_names:
                    raise EvaluationError(f"{path}: network host {name!r} shares a component name; "
                                          "give a die-specific stack key or fractional split")
        if rule is None:
            parts: Dict[str | None, float] = dict(self._destination(target))
            if not parts and not is_die and (name in self.stack.off_stack_power or name in self.off_pkg):
                parts[None] = 1.0
        else:
            parts = {}
            for key, share in _parts(path, rule).items():
                if key == OFF_STACK:
                    parts[None] = parts.get(None, 0.0) + share
                    continue
                destinations = self._destination(key)
                if not destinations:
                    raise EvaluationError(f"{path}: {key!r} is not a stack power key, power alias or {OFF_STACK!r}")
                for destination, fraction in destinations.items():
                    parts[destination] = parts.get(destination, 0.0) + share * fraction
        if is_die and (not parts or any(fraction and (key is None or not self._on_host(key, name))
                                        for key, fraction in parts.items())):
            labels = sorted(OFF_STACK if key is None else key for key in parts)
            raise EvaluationError(f"{path}: power of network host {name!r} must go to stack regions on its logic die; "
                                  f"got {labels}. Use stack region die labels with the host name "
                                  "and a stack key or fractional split on that die")
        return parts

    def check(self) -> None:
        unknown = sorted(self.rules.keys() - self.component_names - self.hosts)
        if unknown:
            raise EvaluationError(f"meta.thermal_attribution.power_keys lists {unknown}: "
                                  "not a compute unit, memory level, link or network logic host")
        unknown_dies = sorted(self.die_rules.keys() - self.hosts)
        if unknown_dies:
            raise EvaluationError(f"meta.thermal_attribution.die_power_keys lists {unknown_dies}: "
                                  "name a declared network logic host")
        sources = self.components | (self.rules.keys() & self.component_names)
        if self.hw.package.static_power_w is not None:
            sources.add(PACKAGE_STATIC)
        sources.update(port for port in self.serving_ports if self._destination(port))
        if self.hw.system.chips > 1 and self._destination("interconnect"):
            sources.add("interconnect")
        emitting_hosts = {}
        if self.hosts:
            from vlsr.network_collectives import network_host_standby, network_idle

            levels = self.hw.system.collective_hierarchy.get("levels", ())
            idle, _, _ = network_idle(levels, self.hw.links)
            emitting_hosts = network_host_standby(self.hw, idle)
        targets = {key for name in sources for key, share in self.resolve(name).items() if key is not None and share}
        for host in self.hosts:
            if host in emitting_hosts or host in self.die_rules or (host in self.rules and host not in sources):
                parts = self.resolve(DiePowerSource(host))
                if host in emitting_hosts:
                    targets.update(key for key, share in parts.items() if key is not None and share)
        idle = sorted(self.keys - targets)
        if idle:
            raise EvaluationError(f"stack {self.stack.name!r} power keys {idle} receive no unit's power on "
                                  f"{self.hw.name!r}: map the units that sit there in meta.thermal_attribution.power_keys")


def check_power_keys(hw: HardwareSpec, stack: Any) -> None:
    """Validate placement and require a potential producer for every stack power key."""
    _PowerPlacement(hw, stack).check()


def place_power(hw: HardwareSpec, stack: Any, power_by_name: StackPower) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Resolve evaluator watts to stack keys and to off-stack power by component."""
    placement = _PowerPlacement(hw, stack)
    on = {key: float() for key in sorted(placement.keys)}
    off: Dict[str, float] = {}
    unplaced = []
    for source, watts in power_by_name.items():
        parts = placement.resolve(source)
        if not parts:
            unplaced.append(source)
        for key, fraction in parts.items():
            if key is None:
                if isinstance(source, str) and fraction:
                    off[source] = off.get(source, float()) + watts * fraction
            else:
                on[key] += watts * fraction
    if unplaced:
        raise EvaluationError(f"power of {sorted(source.name if isinstance(source, DiePowerSource) else source for source in unplaced)} on {hw.name!r} has no place in stack {stack.name!r} "
                              f"(power keys {sorted(placement.keys)}): map each in meta.thermal_attribution.power_keys "
                              f"to a stack key, {{key: fraction}} or {OFF_STACK!r}")
    return on, off


class HotSpotThermal:
    """Thermal slot over HotSpot 7.0 (``vlsr/backends/hotspot.py``, unchanged).

    The layer stack is drawn live from the spec by ``hotspot.stack_from_hardware(hw,
    package.cooler)`` (dies, floorplan and power keys from areas, locations and technologies;
    every other value one of its declared assumptions), or read from ``package.thermal_stack``
    when the spec names a stack file. ``package.cooler`` is a name in
    ``physical/hotspot/cooling.yaml``; ``thermal.tj_max_c`` limits by tier, layer, layer/region
    or power key; ``thermal.ambient_c`` overrides the cooler's ambient. Power arrives per unit /
    level / link (``power_scope = "stack"``: whole power, not an on-die share); unit and level
    names are the drawn stack's power keys, and ``meta.thermal_attribution.power_keys`` places
    the rest (links). ``meta.thermal_attribution.die_power_keys`` maps a declared network host
    to keys or fractions on its logic die. Generated stacks default to the primary compute
    region. Explicit stacks accept an unambiguous host key or native alias. An explicit
    region can declare its physical owner with ``die``.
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
    die_power_source = DiePowerSource
    _responses: Dict[str, Any] = {}      # stack digest -> LinearResponse, shared by every instance

    def __init__(self, workdir: Optional[str] = None, **_: Any) -> None:
        self.workdir = workdir

    @staticmethod
    def generated_for(hw: HardwareSpec) -> bool:
        return ("timing" not in hw.meta and not fixture_thermal(hw)
                and hw.package.kind in ("2d", "2.5d", "3d") and bool(hw.package.area_mm2))

    def unchecked_reason(self, hw: HardwareSpec) -> Optional[str]:
        if self.generated_for(hw):
            return None
        missing = [f for f, v in (("package.cooler", hw.package.cooler), ("thermal.tj_max_c", hw.thermal.tj_max_c))
                   if not v]
        disclosed = unavailable(hw)
        unstated = [field for field in missing if not any(path.startswith(field + ".") for path in disclosed)]
        if unstated and hw.thermal.model == self.name:
            raise EvaluationError(f"{hw.name!r} states thermal.model hotspot but not {', '.join(unstated)}")
        return f"{', '.join(missing)} not stated (thermal model hotspot)" if missing else None

    def _declared_stack(self, hw: HardwareSpec):
        hs = _hotspot_module()
        if hw.package.thermal_stack:
            stack = hs.load_stack(resolve_stack_path(hw.package.thermal_stack), hs.with_cooler(hw.package.cooler))
        else:
            stack = hs.stack_from_hardware(hw, hw.package.cooler)
        if hw.thermal.ambient_c is not None:
            stack = dataclasses.replace(stack, cooling=dataclasses.replace(stack.cooling,
                                                                           ambient_c=float(hw.thermal.ambient_c)))
        check_power_keys(hw, stack)
        limits = self._limits(hw)
        hs._limit_masks(stack, limits)
        return stack, limits

    def validate_stack(self, hw: HardwareSpec) -> Tuple[Any, Mapping[str, float]]:
        """Build the physical boundary and validate junction limits without invoking HotSpot."""
        if not self.generated_for(hw):
            if reason := self.unchecked_reason(hw):
                raise EvaluationError(reason)
            return self._declared_stack(hw)
        if hw.meta.get("fabric", {}).get("wafer_stitch"):
            from vlsr.thermal_wafer import WaferThermal

            model = WaferThermal(hw, active_ranks=1, link_die_fraction=None)
            if not model.zones:
                raise EvaluationError("hardware.cooling.wafer_zones: no physical cooling zones stated")
            return model.zones, model.junction_limits()
        from vlsr.thermal import PackageThermal

        model = PackageThermal(hw)
        return model.geometry[0], model.junction_limits()

    def stack(self, hw: HardwareSpec) -> Tuple[Any, Any]:
        """Build the affine response for a declared stack; generated models solve separately."""
        hs = _hotspot_module()
        stack, _ = self._declared_stack(hw)
        digest = hs.response_digest(stack)
        resp = self._responses.get(digest)
        if resp is None:
            resp = HotSpotThermal._responses[digest] = hs.LinearResponse(stack, self.workdir)
        return stack, resp

    @staticmethod
    def _limits(hw):
        from vlsr.thermal_stack import DEFAULTS

        return {"*": DEFAULTS["tj_limit_c"][0], **hw.thermal.tj_max_c}

    def limit(self, hw: HardwareSpec, power_by_unit: StackPower) -> float:
        stack, resp = self.stack(hw)
        on, _off = place_power(hw, stack, power_by_unit)
        if not any(watts > 0 for watts in on.values()):
            return math.inf
        return float(resp.max_power_scale(on, self._limits(hw)))

    def details(self, hw: HardwareSpec, power_by_unit: StackPower) -> Dict[str, Any]:
        """Hottest junction per limit key at this power, the limiting key and its margin."""
        stack, resp = self.stack(hw)
        on, off = place_power(hw, stack, power_by_unit)
        return self._details(hw, stack, resp, on, off)

    def details_placed(self, hw, on, off):
        """Evaluate an already attributed stack power map."""
        stack, resp = self.stack(hw)
        return self._details(hw, stack, resp, on, off)

    def _details(self, hw, stack, resp, on, off):
        hs = _hotspot_module()
        grid = resp.grid_c(on)
        lims = self._limits(hw)
        tj: Dict[str, float] = {}
        checked_limits = {}
        for label, li, cells, limit in hs._limit_masks(stack, lims):
            checked_limits[label] = limit
            t = max(grid[li][i][j] for i, j in hs._mask_cells(stack, cells))
            tj[label] = max(tj.get(label, -math.inf), t)
        limiting = min(tj, key=lambda k: checked_limits[k] - tj[k]) if tj else None
        return {"model": self.name, "stack": stack.name,
                "stack_file": (str(resolve_stack_path(hw.package.thermal_stack)) if hw.package.thermal_stack
                               else "drawn from the spec (hotspot.stack_from_hardware)"),
                "cooler": stack.cooling.name, "ambient_c": stack.cooling.ambient_c, "tj_c": tj, "tj_max_c": checked_limits,
                "limiting": limiting, "margin_c": (checked_limits[limiting] - tj[limiting]) if limiting else None,
                "power_on_stack_w": on, "power_off_stack_w": off, "method": resp.source.get("method"),
                "hotspot_runs": len(resp.source.get("runs", {})), "stack_sources": resp.source.get("sources"),
                "stack_assumptions": resp.source.get("assumptions")}


register_backend("collective", "alpha_beta", AlphaBeta)
register_backend("collective", "astrasim", AstraSimCollective)
register_backend("vector", "roofline", Roofline)
register_backend("memory", "fields", Fields)


def _ramulator_memory(**kw: Any) -> Any:
    raise EvaluationError("memory backend 'ramulator': archived tables are comparison data; select 'fields' "
                          "with a declared DRAM organization or assert device service in the memory tier")


_ramulator_memory.name = "ramulator"   # type: ignore[attr-defined]
register_backend("memory", "ramulator", _ramulator_memory)
register_backend("thermal", "w_per_mm2", WPerMm2)
register_backend("thermal", "hotspot", HotSpotThermal, available=_hotspot_available,
                 hint="install the pinned HotSpot build with third_party/hotspot/install.sh or set VLSR_HOTSPOT. For a diagnostic design run, "
                      "set options.exclude_terms: [thermal] in the YAML")
