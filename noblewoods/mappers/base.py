"""Mapper interface: how one op runs on one compute unit.

Mappers *count*, Noble Woods *prices*. A mapper receives the op, the unit chosen for it,
the hardware, and ``home_levels`` (tensor name -> the MemoryLevel the residency planner
placed it in) and returns cycles at the unit's clock, stall cycles, utilization and the
bytes it moves at every memory level for every tensor (:class:`MappingResult`). It may
add traffic at levels nearer than a tensor's home (reuse/staging inside SRAM, register
files, ...) but must not move a tensor's home: compulsory traffic belongs at
``home_levels[t]``. The evaluator then charges every access the level's array energy plus
the energy of the link the level is reached through, and turns bytes into time with the
level/link bandwidths.

Register a mapper with ``register_mapper(name, factory, available=callable)``;
``factory(**options)`` returns an object with ``name`` and ``map(op, unit, hw, home_levels)``.
Choice per unit: the evaluator's ``mapper=`` option (CLI ``--mapper``), else
``ComputeUnit.mapper``, else ``hw.meta['mapper']``, else ``DEFAULT_PREFERENCE[op.kind]``:
``analytic`` is the low-level fallback. The design command selects AccelForge by
default. Timeloop is available for independent mapper comparisons.

A mapper can expose ``plan_candidates(op, unit, hw, homes, budgets)`` to return
tile plans under the evaluator's bank-local workspace budgets. The evaluator
ranks the candidates using the kernel timing and energy ledger, reserves the
selected lifetimes, and reports an analytic fallback when the mapper declines.

Ops on vector/scalar units go to the vector cost backend (:mod:`noblewoods.backends`,
default ``roofline``) unless the mapper sets ``handles_vector = True`` (``calibrated`` does).

Built-ins (``noblewoods.mappers.builtin``): ``ideal``, ``analytic``, ``calibrated``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

from noblewoods.marginal_cache import active_cache, numeric, traffic_key
from noblewoods.marginal_trace import Number, maximum
from noblewoods.ir import Op
from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

MATRIX_KINDS = ("systolic", "tensor_core", "matrix")
_PJ = 1e-12                                   # J per pJ
VECTOR_KINDS = ("vector", "scalar")

# Validation status every modelling choice carries into the Report.
VALIDATED = "validated"                       # checked against measurement within a stated error
CALIBRATED = "calibrated"                     # parameters fitted to a measurement (noblewoods calibrate)
UNVALIDATED = "first-order-unvalidated"       # analytical model, not yet compared with measurement


class EvaluationError(ValueError):
    """The workload cannot be evaluated on this hardware as specified."""


class CapacityError(EvaluationError):
    """Required resident data or live workspace exceeds physical storage."""

    def __init__(self, message, *, tensor=None, required_resident_bytes=None, eligible_tiers=()):
        super().__init__(message)
        self.tensor = tensor
        self.required_resident_bytes = required_resident_bytes
        self.eligible_tiers = eligible_tiers


# ======================================================================================
# Mapper interface
# ======================================================================================

def _share_immutable(self, memo):
    """Copies share a record whose fields are all immutable."""
    return self


@dataclass
class LevelTraffic:
    """Bytes one op moves at one memory level for one tensor."""
    read_bytes: float = 0.0
    write_bytes: float = 0.0
    random: bool = False          # scattered access: priced at bandwidth * random_access_efficiency
    staged: bool = False          # traffic added because the data passes through this level (staged_through)
    row_bytes: Optional[float] = None   # gathered row size of random traffic (memory backends that price it)
    gather_reads: tuple[tuple[float, float], ...] = ()  # Each timed gather's row size and useful extent.
    staging_source: tuple[str, str] | None = None  # Tensor and home tier of an explicit staging leg.
    # Each DRAM extent carries PC, PC-local byte address and directional lengths.
    dram_extents: tuple[tuple[int, int, float, float], ...] = ()
    # Direction, byte start and length within the resident tensor.
    address_ranges: tuple[tuple[str, int, float], ...] = ()
    independent_lines: tuple[tuple[int, float, float], ...] = ()  # Aligned line bytes, read count, write count.

    def __deepcopy__(self, memo):
        # Every field holds immutable values, so a field copy is a complete copy.
        result = object.__new__(type(self))
        result.__dict__.update(self.__dict__)
        memo[id(self)] = result
        return result

    @property
    def bytes(self) -> float:
        return self.read_bytes + self.write_bytes


def stages_tensor(copy_name, copy, tensor, home):
    """Match one mapped buffer visit to the backing tensor it stages."""
    if not copy.staged or not copy.bytes:
        return False
    if copy.staging_source is not None:
        return copy.staging_source == (tensor, home)
    return copy_name == tensor or copy_name == f"{tensor}@{home}"


@dataclass(frozen=True)
class WorkspaceBudget:
    __deepcopy__ = _share_immutable
    """Workspace that can be assigned uniformly to a compute unit's bank slots."""
    bytes_per_bank: int
    bank_slots: int
    granule_bytes: int


@dataclass(frozen=True)
class BufferLifetime:
    __deepcopy__ = _share_immutable
    level: str
    operand: str
    bytes_per_bank: int
    scope: str


@dataclass(frozen=True)
class NativeAction:
    __deepcopy__ = _share_immutable
    component: str
    storage: str
    operand: Optional[str]
    action: str
    count: float
    unit: str
    stage: Optional[str] = None


@dataclass(frozen=True)
class OnlineKeyTile:
    __deepcopy__ = _share_immutable
    """One running reduction step for the indicated query rows and key interval."""

    query_start: int
    query_stop: int
    key_start: int
    key_stop: int
    continues: bool
    finishes: bool
    previous_slot: Optional[int]
    state_slot: int


ONLINE_STATE_SLOTS = len(("previous", "current"))


@dataclass(frozen=True)
class OnlineKeyRun:
    __deepcopy__ = _share_immutable
    """Equal-width tiles starting at first_tile, alternating between two state slots."""

    first_tile: OnlineKeyTile
    repetitions: int
    cache_tensor: Optional[str] = None
    state_slot_period: int = ONLINE_STATE_SLOTS


@dataclass(frozen=True)
class OnlineStateBinding:
    __deepcopy__ = _share_immutable
    """Bind native state roles to two reusable slots for each query and head."""

    incoming_operand: str
    outgoing_operand: str


@dataclass(frozen=True)
class QueryBlock:
    __deepcopy__ = _share_immutable
    query_start: int
    query_stop: int
    key_stop: int
    key_tiles: int
    key_start: int = 0
    online_tiles: Tuple[OnlineKeyTile, ...] = ()
    online_key_runs: Tuple[OnlineKeyRun, ...] = ()


@dataclass(frozen=True)
class AttentionSchedule:
    """Each bank works on one query block for all query heads sharing a KV head.

    Blocks issue in query order, then KV group order. Local key indices span
    [key_start, key_stop). Adding key_offset recovers the absolute index.
    Within a group, matrix row (q * query_heads_per_kv + h) uses query q's
    mask for every head h. Scores outside the mask are set to minus infinity
    before the row maximum and sum.
    """
    heads: int
    queries: int
    keys: int
    mask: str
    query_offset: int
    blocks: Tuple[QueryBlock, ...]
    compulsory_bytes_by_level: Dict[str, float]
    query_heads_per_kv: int = 1
    key_offset: int = 0
    window: Optional[int] = None
    algorithm: str = "full_row"
    online_state_bindings: Tuple[OnlineStateBinding, ...] = ()
    cache_row_bytes: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Panel:
    """A run of identical independent output panels in issue order."""
    rows: int
    columns: int
    repetitions: int
    array_cycles: float
    ingress_bytes: float
    operand_traffic_by_level: Dict[str, Dict[str, LevelTraffic]]
    resident_reads: Dict[str, float] = field(default_factory=dict)
    # Owner index in the original ordered logical group, then tier and
    # native operand role. This preserves distinct views of a packed tensor.
    boundary_by_member: Optional[Dict[int, Dict[str, Dict[str, LevelTraffic]]]] = None
    entry_roles: Tuple[str, ...] = ()
    issued_macs: float = field(default_factory=float)
    post_array_member: Optional[int] = None
    post_array_ops: Dict[str, float] = field(default_factory=dict)
    arithmetic_entry_roles: Tuple[str, ...] = ()
    array_input_roles: Tuple[str, ...] = ()
    terminal_input_roles: Tuple[str, ...] = ()


def wave_peak_sum(demands: Iterable[Tuple[float, int]], banks: int) -> float:
    """Sum the largest per-bank demand in each wave of independent panels."""
    total, occupied, peak = 0.0, 0, 0.0
    for demand, repetitions in demands:
        if not repetitions:
            continue
        if occupied:
            added = min(banks - occupied, repetitions)
            peak = max(peak, demand)
            occupied += added
            repetitions -= added
            if occupied == banks:
                total += peak
                occupied = 0
        whole, tail = divmod(repetitions, banks)
        total += whole * demand
        if tail:
            occupied, peak = tail, demand
    return total + peak if occupied else total


def shared_region_wave_sum(demands: Iterable[Tuple[float, int]], banks: int, regions: int) -> float:
    """Sum the busiest SRAM-region service in each wave, placing banks round-robin."""
    if banks <= regions:
        return wave_peak_sum(demands, banks)
    total, slot = float(), int()
    region_service = [float()] * regions
    busiest_full_wave = math.ceil(banks / regions)
    for demand, repetitions in demands:
        if slot:
            added = min(banks - slot, repetitions)
            for bank in range(slot, slot + added):
                region_service[bank % regions] += demand
            repetitions -= added
            slot += added
            if slot == banks:
                total += max(region_service)
                region_service = [float()] * regions
                slot = 0
        whole, tail = divmod(repetitions, banks)
        total += whole * busiest_full_wave * demand
        if tail:
            for bank in range(tail):
                region_service[bank % regions] += demand
            slot = tail
    return total + max(region_service)


@dataclass(frozen=True)
class TilePlan:
    """A mapper's tile, unpriced action counts and bank-local live buffers."""
    tile: Dict[str, int]
    grid: Dict[str, int]
    operands: Dict[str, str]
    native_actions: Tuple[NativeAction, ...]
    lifetimes: Tuple[BufferLifetime, ...]
    reserved_bytes: Dict[str, int]
    active_banks: int
    waves: int
    ingress_bytes: float
    ingress_wave_bytes: float
    stationary_loads: int
    native_stationary_values: float = field(default_factory=float)
    panels: Tuple[Panel, ...] = ()
    attention_schedule: Optional[AttentionSchedule] = None
    derived_actions: Tuple[NativeAction, ...] = ()
    # A dependency barrier between phases starts a new wave even when
    # the previous phase left some banks idle.
    panel_phases: Tuple[Tuple[Panel, ...], ...] = ()
    # These backing roles use the same input slice throughout each bank wave.
    shared_input_roles: Tuple[str, ...] = ()
    bank_local_input_roles: Tuple[str, ...] = ()
    sampling_exchange: Optional[str] = None
    exchange_operands: Tuple[str, ...] = ()
    exchange_tier: Optional[str] = None
    exchange_scans: Tuple[Tuple[str, ...], ...] = ()
    dataflow: Optional[str] = None
    loop_order: Tuple[str, ...] = ()
    array_slot: Optional[int] = None

    @property
    def mailbox_tier(self) -> Optional[str]:
        return self.exchange_tier or self.sampling_exchange


@dataclass
class MappingResult:
    """What a mapper reports for one op on one unit. Cycles are at the unit's clock."""
    cycles: float
    utilization: float            # useful MACs / (cycles x peak MACs per cycle); required, no default
    stall_cycles: float = 0.0
    # level name -> tensor name -> traffic
    accesses: Dict[str, Dict[str, LevelTraffic]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    # Vector ops: cycles spent per element-op class (for "exp-bound" attribution).
    cycles_by_class: Dict[str, float] = field(default_factory=dict)
    # True when ``cycles`` already covers memory time (calibrated mapper): the
    # evaluator then takes max(compute, memory) even with overlap=False.
    includes_memory_time: bool = False
    # With includes_memory_time: the cycles the unit would take with unlimited memory bandwidth
    # (fill/drain and tile padding included). The evaluator uses it only to say what bounds the
    # kernel (compute vs a memory level); None = not reported (the bound is then "compute").
    compute_cycles: Optional[float] = None
    # True when ``accesses`` already include the staging levels of each home level
    # (MemoryLevel.staged_through); otherwise the evaluator adds that traffic.
    includes_staging: bool = False
    # VALIDATED / CALIBRATED / UNVALIDATED, and a one-line description of the model used.
    validation: str = UNVALIDATED
    model: str = ""
    # Energy the mapper counted beyond MACs and traffic (pJ), charged to the unit: stationary
    # tile loads (ComputeUnit.weight_load_pj_per_pe x PEs x shifts per tile x tiles).
    extra_energy_pj: float = field(default_factory=float)
    missing_energy: Tuple[str, ...] = ()
    plan: Optional[TilePlan] = None
    mapper_name: Optional[str] = None
    issued_macs: Optional[float] = None
    compute_fmt: Optional[str] = None
    issued_vector_ops: Optional[Dict[str, float]] = None
    # A joined algebraic lowering can change useful work, such as where normalization occurs.
    floor_vector_ops: Optional[Dict[str, float]] = None
    bank_work: Optional[float] = None  # sum of longest-bank work in each wave / total work
    bank_work_by_class: Dict[str, float] = field(default_factory=dict)
    fallback_reason: Optional[str] = None
    candidate_rejections: Optional[str] = None
    phase_vector_ops: Tuple[Dict[str, float], ...] = ()  # scheduled bank-local work by dependency phase
    array_cycles: Optional[float] = None  # analytical cycles before the operand intake bound
    # Optional ordered affine requests after local operand reuse and DMA.
    cache_stream: tuple = ()
    pipeline_edges: Optional[Tuple[float, float, str]] = None  # cycles, realized edge groups, evidence


# Whether the native attention search prices split-KV schedules.
ATTENTION_SPLIT_CHOICES = ("auto", "disabled")


@dataclass(frozen=True)
class GroupMapping:
    """A joint tile plan with one unpriced mapping result per workload op."""
    plan: TilePlan
    members: Tuple[MappingResult, ...]
    # Synthetic operand roles in allocation order and their naming members.
    generated_operands: Tuple[Tuple[str, int], ...] = ()
    cache_stream: tuple = ()
    member_schedules: Tuple[dict, ...] = ()


class Mapper(Protocol):
    name: str

    def map(self, op: Op, unit: ComputeUnit, hw: HardwareSpec,
            home_levels: Dict[str, MemoryLevel]) -> MappingResult:
        ...


_MAPPERS: Dict[str, Callable[..., Mapper]] = {}
_AVAILABLE: Dict[str, Callable[[], bool]] = {}

# Low-level mapper defaults when neither the caller nor the spec names a mapper.
DEFAULT_PREFERENCE: Dict[str, Tuple[str, ...]] = {
    "matmul": ("analytic",),
    "vector": ("analytic",),
    "gather": ("analytic",),
}
# What to do when a default mapper's tool is missing (no silent fallback to another mapper).
MISSING_DEFAULT_HINT: Dict[str, str] = {
    "timeloop": ("set $NOBLEWOODS_TIMELOOP_BIN to your Timeloop mapper executable, or opt out "
                 "explicitly with --mapper analytic (evaluate(..., mapper='analytic'))"),
}


def register_mapper(name: str, factory: Callable[..., Mapper],
                    available: Optional[Callable[[], bool]] = None) -> None:
    """Register ``factory(**options) -> Mapper`` under ``name``. ``available()`` says whether
    its backend (e.g. the timeloop binary) is installed; default: always available."""
    _MAPPERS[name] = factory
    if available is not None:
        _AVAILABLE[name] = available
    else:
        _AVAILABLE.pop(name, None)


def available_mappers() -> List[str]:
    return sorted(n for n in _MAPPERS if is_available(n))


def registered_mappers() -> List[str]:
    return sorted(_MAPPERS)


def is_available(name: str) -> bool:
    if name not in _MAPPERS:
        return False
    try:
        return bool(_AVAILABLE.get(name, lambda: True)())
    except Exception:
        return False


def default_mapper_name(op_kind: str) -> str:
    """The default mapper for ``op_kind``; raises if its tool is not installed (never falls back)."""
    prefs = DEFAULT_PREFERENCE.get(op_kind, ("analytic",))
    for n in prefs:
        if is_available(n):
            return n
    hint = "; ".join(MISSING_DEFAULT_HINT.get(n, f"install {n!r}") for n in prefs)
    raise EvaluationError(f"the default {op_kind} mapper {prefs[0]!r} is not installed here: {hint}")


def selected_mapper_name(selection, hw, unit, op_kind):
    if isinstance(selection, Mapping):
        name = selection.get(unit.name) or selection.get("*")
    elif isinstance(selection, str):
        name = selection
    else:
        name = getattr(selection, "name", None)
    return name or unit.mapper or hw.meta.get("mapper") or default_mapper_name(op_kind)


def make_mapper(name: str, **options: Any) -> Mapper:
    try:
        factory = _MAPPERS[name]
    except KeyError:
        raise EvaluationError(f"unknown mapper {name!r}; registered: {registered_mappers()}") from None
    if not is_available(name):
        raise EvaluationError(f"mapper {name!r} is registered but its backend is not available here")
    return factory(**options)


# ---- helpers shared by mappers -------------------------------------------------------

def operand_bytes(a) -> float:
    """Bytes of access ``a``'s operand the compute consumes: ``Access.operand_bytes`` when stated (a gather
    moved them and holds the traffic), else its ``read_bytes``. For operand roles and re-streaming only."""
    return a.read_bytes if a.operand_bytes is None else float(a.operand_bytes)


def operand_ingress_cycles(op: Op, unit: ComputeUnit, notes: List[str]) -> float:
    """Compulsory GEMM input port time after reuse inside the matrix unit, in unit cycles."""
    ingress = unit.operand_ingress_bytes_per_s
    if ingress is None:
        return 0.0
    nbytes = sum(operand_bytes(a) for a in op.accesses)
    notes.append(f"matrix input port: {nbytes:g} compulsory operand B at {ingress / 1e12:g} TB/s")
    return (nbytes / ingress if unit.direct_rate else nbytes * unit.freq_ghz * 1e9 / ingress)


def declared_traffic(op: Op, home_levels: Mapping[str, MemoryLevel]) -> Dict[str, Dict[str, LevelTraffic]]:
    """The op's declared accesses, each at its tensor's home level.

    Gathers (``gather_rows`` > 0) pay whole access granules of the home level on
    their reads and are flagged ``random`` (priced at ``random_access_efficiency``), unless
    their rows exceed the level's ``random_row_max_bytes``: such rows stream.
    """
    out: Dict[str, Dict[str, LevelTraffic]] = {}
    gather = op.kind == "gather" and op.gather_rows > 0 and op.gather_row_bytes > 0
    for a in op.accesses:
        lvl = home_levels[a.tensor.name]
        r, rnd = a.read_bytes, False
        long_rows = lvl.random_row_max_bytes is not None and op.gather_row_bytes > lvl.random_row_max_bytes
        if gather and r > 0 and not long_rows:      # rows beyond random_row_max_bytes stream
            if lvl.dram_timing:
                from noblewoods.dram_timing import gather_extent

                r, _ = gather_extent(lvl, op.gather_row_bytes, r)
            else:
                g = lvl.access_granularity_bytes
                if g is None or lvl.random_access_efficiency is None:
                    raise EvaluationError(
                        f"gather {op.name!r} reads {a.tensor.name!r} from {lvl.name!r}, which does not state "
                        f"access_granularity_bytes and random_access_efficiency")
                if g > 0:
                    r = r * (math.ceil(op.gather_row_bytes / g) * g) / op.gather_row_bytes
            rnd = True
        slot = out.setdefault(lvl.name, {}).setdefault(
            a.tensor.name, LevelTraffic(random=rnd, row_bytes=float(op.gather_row_bytes) if rnd else None))
        slot.read_bytes += r
        if rnd and lvl.dram_timing:
            slot.gather_reads += ((op.gather_row_bytes, a.read_bytes),)
        slot.write_bytes += a.write_bytes
        slot.random = slot.random or rnd
    return out


def macs_of(op: Op) -> float:
    return op.flops / 2.0


def _matrix_rate_per_cycle(unit: ComputeUnit, fmt: str) -> float:
    """MACs per cycle per unit instance (same convention as ComputeUnit.peak_macs_per_s)."""
    per_pe = unit.macs_per_pe_per_cycle.get(fmt)
    if per_pe is None:
        raise EvaluationError(
            f"compute unit {unit.name!r} has no rate for format {fmt!r}; it supports "
            f"{sorted(unit.macs_per_pe_per_cycle)} (use fmt_fallback={{'{fmt}': ...}} to map it explicitly)")
    pes = 1
    for d in (unit.shape[:2] if unit.kind == "systolic" else unit.shape[:1]):
        pes *= d
    return pes * per_pe


def class_value(table: Mapping[str, float], cls: str, fmt: Optional[str]) -> Optional[float]:
    """Per-class rate or energy: ``"class:fmt"`` first, then ``"class"``; None if neither is given."""
    if fmt and f"{cls}:{fmt}" in table:
        return table[f"{cls}:{fmt}"]
    return table.get(cls)


def issue_rate(unit, cls, fmt):
    if unit.direct_rate:
        return unit.flops_per_s if cls == "flop" else class_value(unit.vector_ops_per_s, cls, fmt)
    return unit.flops_per_cycle if cls == "flop" else class_value(unit.vector_rates, cls, fmt)


# FLOPs per element-op for the classes that are plain arithmetic (an FMA is 2 FLOPs, the IR's
# convention); only these may be priced from energy_pj_per_flop when no per-class energy is given.
FLOPS_PER_ELEMENT_OP = {"fma": len(("mul", "add")), "add": len(("add",)), "mul": len(("mul",)),
                        "reduce": len(("add",)), "flop": len(("flop",))}


def vector_energy_j(unit: ComputeUnit, classes: Mapping[str, float], fmt: Optional[str],
                    missing: Optional[set] = None) -> float:
    """Energy of element-ops on a unit: ``energy_pj_per_vector_op`` ("class:fmt", then "class");
    plain arithmetic classes may fall back to ``energy_pj_per_flop`` x FLOPs per element-op;
    any other class (exp, rsqrt, div, compare, convert, rotate) is never priced from the FLOP
    energy: without its own energy it is added to ``missing`` (counted as 0 J and reported by
    the evaluator), or raises when no ``missing`` set is given."""
    total = 0.0
    for c, n in classes.items():
        if n <= 0:
            continue
        pj = class_value(unit.energy_pj_per_vector_op, c, fmt)
        if pj is None:
            if c not in FLOPS_PER_ELEMENT_OP:
                if missing is not None:
                    missing.add(f"compute.{unit.name}.energy_pj_per_vector_op.{c}")
                    continue
                raise EvaluationError(f"unit {unit.name!r} states no energy_pj_per_vector_op[{c!r}] and {c!r} has no "
                                      f"FLOP equivalent to price it from energy_pj_per_flop")
            if unit.energy_pj_per_flop is None:
                if missing is not None:
                    missing.add(f"compute.{unit.name}.energy_pj_per_vector_op.{c}")
                continue
            pj = unit.energy_pj_per_flop * FLOPS_PER_ELEMENT_OP[c]
        total += n * pj * _PJ
    return total


def vector_cycles(op: Op, unit: ComputeUnit) -> Tuple[float, Dict[str, float]]:
    """Cycles for element-wise work: sum over classes of count / (rate * units)."""
    if op.kind == "matmul":
        classes = {"fma": macs_of(op)}
    else:
        classes = dict(op.vector_ops) if op.vector_ops else ({"flop": op.flops} if op.flops else {})
    by_class: Dict[str, float] = {}
    for c, n in classes.items():
        if n <= 0:
            continue
        rate = issue_rate(unit, c, op.compute_fmt)
        if not rate:
            raise EvaluationError(
                f"op {op.name!r} needs {c!r} {'flops' if c == 'flop' else 'element-ops'} but unit {unit.name!r} "
                f"states no {'flops_per_cycle' if c == 'flop' else f'vector_rates[{c!r}] (or [{c}:{op.compute_fmt}])'}"
                f"; route the class to a unit that lists it or state the rate")
        by_class[c] = n / (rate * unit.count)
    return sum(by_class.values()), by_class


def weight_load_writes(unit: ComputeUnit) -> Tuple[int, str]:
    """PE register writes per stationary tile load of an R x C array, and the mode
    (ComputeUnit.weight_load_mode): a shift chain moves the whole column once per row loaded, so
    every PE is written R times (R x C x R); a row-addressed broadcast writes each weight once
    into its own PE (R x C)."""
    rows, cols = int(unit.shape[0]), int(unit.shape[1])
    weights = rows * cols
    if unit.weight_load_mode == "broadcast":
        return weights, "broadcast"
    return weights * rows, "shift_chain" + ("" if unit.weight_load_mode else " (weight_load_mode not stated)")


def weight_load_pj(unit: ComputeUnit, fmt: str, tile_loads: float, notes: List[str],
                   missing: Optional[list] = None) -> float:
    """Energy of loading ``tile_loads`` stationary tiles, at ``weight_load_pj_per_pe[fmt]`` per PE
    register write (``weight_load_writes``: R per PE for a shift chain, one for a broadcast)."""
    if tile_loads <= 0 or len(unit.shape) < 2:
        return float()
    pj = unit.weight_load_pj_per_pe.get(fmt)
    if pj is None:
        if missing is not None:
            missing.append(f"compute.{unit.name}.weight_load_pj_per_pe.{fmt}")
        notes.append(f"stationary tile loads not charged: {unit.name}.weight_load_pj_per_pe[{fmt!r}] not stated")
        return float()
    writes, mode = weight_load_writes(unit)
    notes.append(f"stationary tile loads: {tile_loads:g} x {writes} PE register writes per {unit.shape[0]}x"
                 f"{unit.shape[1]} tile, {mode}")
    return tile_loads * writes * float(pj)


def ideal_matrix_cycles(op: Op, unit: ComputeUnit) -> float:
    if unit.direct_rate:
        return macs_of(op) / unit.peak_macs_per_s(op.compute_fmt)
    return macs_of(op) / (unit.count * _matrix_rate_per_cycle(unit, op.compute_fmt))


def ideal_cycles(op: Op, unit: ComputeUnit) -> Tuple[float, Dict[str, float]]:
    if op.kind == "matmul" and unit.kind in MATRIX_KINDS:
        return ideal_matrix_cycles(op, unit), {}
    return vector_cycles(op, unit)


def computed_fraction(op: Op) -> Optional[float]:
    """Fraction of its m x n x k (x count) shape a GEMM computes, from the work it declares
    (Op.flops): below 1 for a masked GEMM whose shape is the full tile range, e.g. causal attention
    stated as q_len x kv_len with the triangle's FLOPs (FlashAttention and cuDNN skip the fully
    masked tiles). Mappers that price the shape (fold or tile counts, Timeloop's problem) scale
    their cycles, tile loads and traffic by it; mappers that price Op.flops already count only the
    computed work. None = the whole shape (within _shape_note's rounding tolerance)."""
    if op.kind != "matmul" or not (op.m and op.n and op.k) or op.flops <= 0 or _shape_note(op) is None:
        return None
    frac = op.flops / (2.0 * op.m * op.n * op.k * max(op.count, 1))
    return frac if frac < 1 else None


def _shape_note(op: Op) -> Optional[str]:
    if op.m and op.n and op.k:
        mnk = 2.0 * op.m * op.n * op.k * max(op.count, 1)
        if op.flops > 0 and abs(mnk - op.flops) / op.flops > 0.01:   # consistency note only (1%)
            if op.kind == "matmul" and op.flops < mnk:
                return (f"GEMM shape {op.count}x({op.m}x{op.n}x{op.k}) gives {mnk:.3e} FLOPs but op declares "
                        f"{op.flops:.3e}: it computes {op.flops / mnk:.4f} of its shape (masked tiles skipped, e.g. "
                        f"causal attention); shape-based cycles, tile loads and traffic scaled by it")
            return (f"GEMM shape {op.count}x({op.m}x{op.n}x{op.k}) gives {mnk:.3e} FLOPs but op declares "
                    f"{op.flops:.3e}; utilization from the shape, MACs from flops")
    return None


# ======================================================================================
# Hardware helpers
# ======================================================================================

def _scope_multiplier(hw: HardwareSpec, lvl: MemoryLevel) -> float:
    if lvl.scope == "per_unit":
        if lvl.owner:
            return float(hw.unit(lvl.owner).count)
        counts = {u.count for u in hw.compute}
        if len(counts) != 1:
            raise EvaluationError(
                f"hardware.memory.{lvl.name}.owner: per-unit memory on {hw.name!r} has ambiguous ownership with "
                f"unit counts {sorted((u.name, u.count) for u in hw.compute)}. "
                "Name the owner or provide the aggregate as per_chip.")
        return float(next(iter(counts)))
    if lvl.scope == "per_package":
        if "chips_per_package" not in hw.meta:
            raise EvaluationError(f"hardware.meta.chips_per_package: state how many chips share per-package "
                                  f"memory tier {lvl.name!r} in {hw.name!r}")
        return 1.0 / float(hw.meta["chips_per_package"])
    return 1.0


def link_path(lvl: MemoryLevel) -> Tuple[str, ...]:
    """The links between this level and the compute unit, in order (MemoryLevel.link)."""
    if lvl.link is None:
        return ()
    return (lvl.link,) if isinstance(lvl.link, str) else tuple(lvl.link)


def reservation_bytes(hw, level, value):
    """Round a reservation to its tier's installed bank stripe or access granule."""
    stripes = hw.meta.get("residency", {}).get("bank_stripe_bytes", {})
    stripe = stripes.get(level.name, level.access_granularity_bytes or 1)
    return math.ceil(value / stripe) * stripe


def level_capacity(hw: HardwareSpec, lvl: MemoryLevel) -> float:
    """Per-chip capacity in bytes (per_unit levels: per instance x the unit count, which must be
    unambiguous; per_package levels are divided by meta.chips_per_package)."""
    return lvl.capacity_bytes * _scope_multiplier(hw, lvl)


def level_bandwidth(hw: HardwareSpec, lvl: MemoryLevel) -> float:
    return lvl.bandwidth_bytes_per_s * _scope_multiplier(hw, lvl)


def level_by_name(hw: HardwareSpec, name: str) -> MemoryLevel:
    for m in hw.memory:
        if m.name == name:
            return m
    raise EvaluationError(f"hardware {hw.name!r} has no memory level {name!r}; have {[m.name for m in hw.memory]}")


def pattern_kwargs(tr: LevelTraffic, read_fraction: Optional[float]) -> Dict[str, Any]:
    """Keyword arguments of memory_backend.access_efficiency for one traffic record: the gathered
    row size of random traffic, the level's streamed read fraction otherwise."""
    if tr.random:
        return {"row_bytes": tr.row_bytes} if tr.row_bytes is not None else {}
    return {"read_fraction": read_fraction} if read_fraction is not None else {}


def access_efficiency(backend: Any, level: MemoryLevel, tr: LevelTraffic,
                      read_fraction: Optional[float]) -> Tuple[float, Optional[float]]:
    """backend.access_efficiency for one traffic record, with the access-pattern keywords only for
    backends whose signature takes them (older backends: (level, pattern))."""
    import inspect

    pattern = "random" if tr.random else "stream"
    try:
        params = inspect.signature(backend.access_efficiency).parameters
    except (TypeError, ValueError):
        params = {}
    takes = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw = {k: v for k, v in pattern_kwargs(tr, read_fraction).items() if takes or k in params}
    return backend.access_efficiency(level, pattern, **kw)


def port_service(hw, level, traffic):
    ceilings = {"read port ceiling": level.read_ceiling_bytes_per_s,
                "write port ceiling": level.write_ceiling_bytes_per_s,
                "shared port ceiling": level.shared_ceiling_bytes_per_s}
    if not any(ceilings.values()):
        return 0.0, None
    if level.dram_timing:
        from noblewoods.dram_timing import memory_access_directions

        counts = [wire for _, wire in memory_access_directions(level, traffic)]
    else:
        counts = traffic
    read = sum(row.read_bytes for row in counts)
    write = sum(row.write_bytes for row in counts)
    scope = _scope_multiplier(hw, level)
    return max((amount / (rate * scope), name)
               for amount, (name, rate) in zip((read, write, read + write), ceilings.items()) if rate)


def serial_payload(hw, traffic):
    """A staging copy uses the array port. Its serial links belong to the origin's route."""
    return [row for row in traffic if not (hw.capabilities.directional_serial_links and row.staged)]


def staged_sector_bytes(hw, level, tier, useful):
    """Round each tensor and direction at an addressed staging port."""
    from math import ceil
    from noblewoods.dram_timing import DirectionBytes, host_request_links

    sector = tier.access_granularity_bytes
    if sector and hw.capabilities.directional_serial_links and level.dram_timing and host_request_links(level):
        return DirectionBytes(*(ceil(size / sector) * sector for size in useful))
    return useful


def serial_sector_bytes(hw, level, hop, useful):
    """Use the sectors of the staging array attached to this route segment."""
    for name in reversed(level.staged_through or ()):
        tier = next(tier for tier in hw.memory if tier.name == name)
        if hop in link_path(tier):
            return staged_sector_bytes(hw, level, tier, useful)
    return useful


def serial_link_traffic(hw, level, traffic):
    """Per-link payload in each direction, with DRAM bursts only at the device's DQ boundary."""
    from noblewoods.dram_timing import (
        host_request_bytes, host_request_links, is_dram_attachment, memory_access_directions,
    )

    links = link_path(level)
    if links:
        directions = memory_access_directions(level, serial_payload(hw, traffic))
        for index, name in enumerate(links):
            selected = (dq if is_dram_attachment(level, index) else serial_sector_bytes(hw, level, name, useful)
                        for useful, dq in directions)
            counts = LevelTraffic()
            for part in selected:
                counts.read_bytes += part.read_bytes
                counts.write_bytes += part.write_bytes
            if counts.bytes:
                yield name, counts
        if requests := host_request_links(level):
            read = host_request_bytes(level, sum(dq.read_bytes for _, dq in directions))
            write = host_request_bytes(level, sum(dq.write_bytes for _, dq in directions))
            if read or write:
                for name in requests:
                    yield name, LevelTraffic(write_bytes=read + write)


def transfer_times(hw: HardwareSpec, acc: Mapping[str, Mapping[str, LevelTraffic]], f: float,
                   memory_backend: Any = None, f_off: Optional[float] = None) -> Dict[str, float]:
    """Seconds per transfer channel ('memory:<lvl>' and 'link:<name>') at throttle factor f.

    ``memory_backend.access_efficiency(level, pattern)`` gives the bandwidth fraction per
    access pattern; None = the level's own fields (stream_efficiency / random_access_efficiency,
    both required when the level carries that kind of traffic). ``f_off`` (a clock change of
    the compute units only, e.g. a power limit): per_unit levels scale with ``f``, every other
    level and every link with ``f_off``. Streamed traffic on a level with per-direction
    fractions (``memory_backend.stream_efficiency_rw(level)``, or the level's
    stream_efficiency_read / _write without a backend) takes reads and writes at their own rates."""
    cache = active_cache()
    if cache is not None and cache.supports_memory(memory_backend):
        components = tuple(cache.memory(hw, level) for level in acc)
        key = ("transfers", tuple((name, traffic_key(traffic.values()))
                                 for name, traffic in acc.items()),
               tuple(component for component, _ in components), numeric(f), numeric(f_off))
        varying = any(flag for _, flag in components) or any(isinstance(clock, Number) for clock in (f, f_off))
        return cache.get(key, lambda: _price_transfers(hw, acc, f, memory_backend, f_off), varying=varying).copy()
    from noblewoods.fixed_plan import fixed_memory_replay

    active = fixed_memory_replay()
    if active is None or getattr(memory_backend, "name", None) != "fields":
        return _price_transfers(hw, acc, f, memory_backend, f_off)
    key = (f, f_off, tuple((tier, tuple((tr.read_bytes, tr.write_bytes, tr.random, tr.row_bytes, tr.gather_reads)
                                       for tr in traffic.values())) for tier, traffic in acc.items()))
    cache = active[0].plan.transfer_service
    if key not in cache:
        cache[key] = _price_transfers(hw, acc, f, memory_backend, f_off)
    # Bank-local service can raise a resource's aggregate bound.
    return cache[key].copy()


def _price_transfers(hw, acc, f, memory_backend, f_off):
    from noblewoods.clock_domains import clock_side

    out: Dict[str, float] = {}
    link_bytes: Dict[str, LevelTraffic] = {}
    def add_link_traffic(level, per_t):
        ranks = hw.meta["chips_per_package"] if level.kind == "cache" and level.scope == "per_package" else 1
        for name, part in serial_link_traffic(hw, level, per_t.values()):
            counts = link_bytes.setdefault(name, LevelTraffic())
            if not hw.capabilities.directional_serial_links:
                counts.read_bytes += part.bytes * ranks
            else:
                counts.read_bytes += part.read_bytes * ranks
                counts.write_bytes += part.write_bytes * ranks

    for lname, per_t in acc.items():
        lvl = level_by_name(hw, lname)
        bw = level_bandwidth(hw, lvl)
        domain = clock_side(hw, f"memory:{lname}", "logic" if lvl.scope == "per_unit" else "memory")
        f_lvl = f if f_off is None or domain == "logic" else f_off
        if lvl.dram_timing:
            from noblewoods.dram_timing import dram_traffic_service
            from noblewoods.fixed_plan import dram_service_multiplier

            raw = sum(tr.bytes for tr in per_t.values())
            if raw:
                if bw <= 0:
                    raise EvaluationError(f"memory level {lname!r} has no bandwidth")
                service, _ = dram_traffic_service(lvl, per_t.values(), effective_rated_bytes_per_s=bw)
                seconds = (service / f_lvl) / dram_service_multiplier(hw, lname)
                if hw.capabilities.checks_metric_coverage:
                    seconds = maximum(seconds, port_service(hw, lvl, per_t.values())[0] / f_lvl)
                out[f"memory:{lname}"] = seconds
                add_link_traffic(lvl, per_t)
            continue
        tb = 0.0
        raw = 0.0
        # the access pattern a memory backend may price: the read share of the level's streamed traffic
        # and each gather's row size
        streamed = [tr for tr in per_t.values() if not tr.random]
        s_bytes = sum(tr.bytes for tr in streamed)
        rf = sum(tr.read_bytes for tr in streamed) / s_bytes if s_bytes > 0 else None
        if memory_backend is not None:
            rw_fn = getattr(memory_backend, "stream_efficiency_rw", None)
            rw = rw_fn(lvl) if rw_fn is not None else None
        else:
            rw = ((lvl.stream_efficiency_read, lvl.stream_efficiency_write)
                  if lvl.stream_efficiency_read is not None and lvl.stream_efficiency_write is not None else None)
        for tr in per_t.values():
            if rw is not None and not tr.random:
                tb += tr.read_bytes / rw[0] + tr.write_bytes / rw[1]
                raw += tr.bytes
                continue
            if memory_backend is not None:
                eff = access_efficiency(memory_backend, lvl, tr, rf)[0]
            else:
                eff = lvl.random_access_efficiency if tr.random else lvl.stream_efficiency
                if eff is None:
                    raise EvaluationError(
                        f"memory level {lname!r} carries {'scattered' if tr.random else 'streaming'} traffic but "
                        f"does not state {'random_access_efficiency' if tr.random else 'stream_efficiency'}")
            if not 0 < eff <= 1:
                raise EvaluationError(f"memory level {lname!r}: access efficiency must be in (0, 1], got {eff}")
            tb += tr.bytes / eff
            raw += tr.bytes
        if raw <= 0:
            continue
        if bw <= 0:
            raise EvaluationError(f"memory level {lname!r} has no bandwidth")
        out[f"memory:{lname}"] = maximum(tb / (bw * f_lvl), port_service(hw, lvl, per_t.values())[0] / f_lvl)
        add_link_traffic(lvl, per_t)
    for name, counts in link_bytes.items():
        link = hw.link(name)
        bw = link.bandwidth_bytes_per_s
        if bw > 0:
            amount = counts.bytes if link.shared_directions else max(counts.read_bytes, counts.write_bytes)
            clock = f if f_off is None or clock_side(hw, f"link:{name}", "memory") == "logic" else f_off
            out[f"link:{name}"] = amount / (bw * clock)
    return out


