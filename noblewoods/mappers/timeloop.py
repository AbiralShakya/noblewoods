"""Map work to hardware with Timeloop. Evaluate costs from the resulting access counts.

For a matmul ``Z[g,m,n] += A[g,m,k] B[g,k,n]`` (``g`` = ``Op.count``) on a systolic or
tensor-core unit this adapter

1. translates the :class:`HardwareSpec` and the op into Timeloop's native input
   (architecture, problem, mapspace constraints, mapper), see :func:`build_timeloop_inputs`;
2. runs ``timeloop-mapper`` (deterministic: fixed thread count, no inter-thread sync,
   count-based termination; a wall-clock limit is only a host hang guard that raises);
3. parses cycles and per-level, per-dataspace reads/fills/updates from
   ``timeloop-mapper.stats.txt`` and the fold count from ``timeloop-mapper.map.txt``;
4. turns them into a :class:`MappingResult`: accesses in bytes per *Noble Woods* memory level
   per *tensor*, using each tensor's own format; the evaluator prices them.

What is translated (every number comes from the spec, the op, a documented convention, or an
explicit option of :class:`TimeloopOptions` / the budget file ``timeloop_search.yaml``):

* **Home levels.** The outermost Timeloop level ``home`` is a virtual backing store: every
  dataspace lives there at its tensor's home level, with that level's streaming bandwidth (through
  ``per_dataspace_bandwidth_consumption_scale``), and the counts at ``home`` are reported at
  each tensor's ``home_levels`` entry, never at a hard-coded "DRAM".
* **Staging levels** are the spec's memory levels nearer than the farthest home. A tensor may be
  kept only in levels nearer than its own home, and must be kept in every level its home lists in
  ``MemoryLevel.staged_through`` (the hardware path). Capacity = ``level_capacity`` minus the
  bytes of the op's own (non-transient) tensors homed there; bandwidth = level bandwidth x
  the tier's streaming service bound, capped by its links and shared between reads and writes.
  ``per_unit`` levels are replicated per unit instance.
* **Compute unit.** Systolic ``[R, C]``: ``count`` arrays of ``R x C_eff`` PEs, ``C_eff =
  C * macs_per_pe_per_cycle[fmt]`` (as the analytic mapper). Each PE holds one word of the
  stationary operand (that is what weight/output/input-stationary means); nothing else is
  assumed inside the array, so partial sums and streamed operands go to the nearest declared
  level. Tensor core ``[m, n, k]``: ``count`` units, each a spatial ``m x n x (rate/(m n))`` MAC
  array (``rate = m * macs_per_pe_per_cycle[fmt]``) with one native ``m x n`` accumulator tile.
* **Dataflow** (``mapspace="dataflow"``, default): weight-stationary = K on rows, N on
  columns, M streamed under a stationary weight; output-stationary = M on rows, N on columns,
  K streamed; input-stationary = K on rows, M on columns, N streamed. A fold streams its whole
  extent; folds spread over several arrays as in the analytic mapper (never splitting K). The
  compiler-side tiling above the array (loop order, tile sizes and staging choices) is
  searched. ``mapspace="search"`` frees the in-array spatial mapping and bypass too.
* **Operand placement** (``MemoryLevel.holds``): a staging level keeps only the operands its
  roles admit (A = "input", B = "weight", Z = "psum": inside Timeloop Z at a staging level is
  partial sums); a level a home is ``staged_through`` that excludes the operand is a spec error.
  Partial sums are ``ComputeUnit.accumulator_fmt[compute_fmt]`` wide (required).
* **Tensor cores on a GPU-style SM** (per_unit levels: one that holds inputs and weights, e.g.
  shared memory, and one that holds partial sums, e.g. the register file): the GEMM is tiled
  as a CUTLASS kernel runs it, ``M_cta x N_cta`` output tiles over the units in waves, K tiles
  of ``K_t`` at home, operand tiles in the shared-memory level, the tile's accumulators in the
  unit's registers (capacity of the partial-sum level), the MMA sweeping N with each row
  holding its A fragment (wgmma's operand reuse). :func:`tensor_core_tiles` screens tilings
  with a first-order roofline and Timeloop evaluates the best few (``tensor_core_tilings`` of
  the budget); the fastest is kept. Without such levels Timeloop searches freely.
* **Search budget**: a free search that ends with no valid mapping is retried with the larger
  ``escalate_search_timeout`` values of the budget; the value used is in the result's notes.

Not modelled by Timeloop (they stay with the evaluator's own models, and this mapper
delegates them to ``analytic``): vector ops, gathers, collectives, fusion across ops.
Timeloop is a throughput model: it has no systolic pipeline fill/drain. The adapter adds it from
the fold count of Timeloop's chosen mapping, following ``ComputeUnit.fold_pipelining`` exactly as
the analytic mapper does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from noblewoods.ir import FORMAT_BITS, Op
from noblewoods.mappers.base import (MATRIX_KINDS, UNVALIDATED, EvaluationError, LevelTraffic, MappingResult,
                                     _shape_note, computed_fraction, ideal_matrix_cycles, level_bandwidth,
                                     level_capacity, link_path,
                                     make_mapper, operand_bytes, operand_ingress_cycles, register_mapper,
                                     weight_load_pj)
from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

ADAPTER_VERSION = "2"
# Timeloop build used for this adapter's interface.
TIMELOOP_PIN = "NVlabs/timeloop@32370826fdf1aa3c8deb0c93e6b2a2fc7cf053aa"
DEFAULT_PREFIXES = ("/opt/timeloop",)
DS = ("A", "B", "Z")      # A[g,m,k] (streamed input), B[g,k,n] (weight side), Z[g,m,n] (output)
SYSTOLIC_DATAFLOWS = ("weight_stationary", "output_stationary", "input_stationary")
HOME = "home"

# Classes that are the weight-side operand when present (no name sniffing: class only).
_WEIGHT_CLASSES = ("weight", "master_weight", "embedding_table")


# ======================================================================================
# Options
# ======================================================================================

SEARCH_BUDGET_FILE = Path(__file__).with_name("timeloop_search.yaml")
_BUDGET_FIELDS = ("algorithm", "threads", "victory_condition", "search_timeout", "max_permutations_per_if_visit",
                  "filter_revisits", "wall_timeout_s", "escalate_search_timeout", "tensor_core_tilings")


def load_search_budget(path: Optional[Path] = None) -> Dict[str, Any]:
    """The default search budget: ``noblewoods/mappers/timeloop_search.yaml`` (with its ``source:``)."""
    import yaml

    d = yaml.safe_load(Path(path or SEARCH_BUDGET_FILE).read_text()) or {}
    missing = [k for k in _BUDGET_FIELDS if k not in d]
    if missing or not str(d.get("source", "")).strip():
        raise EvaluationError(f"{path or SEARCH_BUDGET_FILE}: search budget needs {list(_BUDGET_FIELDS)} and a "
                              f"source (missing {missing})")
    d["escalate_search_timeout"] = tuple(int(t) for t in d["escalate_search_timeout"])
    return d


@dataclass(frozen=True)
class TimeloopOptions:
    """Every choice the translation makes that is not in the spec or the op.

    Mapper options reach the factory through ``evaluate(..., mapper_options=...)`` prefixed
    ``timeloop_`` (other keys belong to other mappers and are ignored). How folds of a systolic
    array follow each other is not an option: it is ``ComputeUnit.fold_pipelining`` in the spec.
    The search budget has no Python default: it is a required input, taken from
    ``timeloop_search.yaml`` (which records the convergence check behind it) unless the caller
    passes ``timeloop_<field>``.
    """
    # Search budget (required). Termination is count-based, so a result is reproducible for a
    # fixed thread count: victory = consecutive non-improving valid mappings per thread,
    # timeout = consecutive invalid mappings per thread.
    algorithm: str
    threads: int
    victory_condition: int
    search_timeout: int
    max_permutations_per_if_visit: int
    # Never revisit an index factorization (hybrid search). Required for termination: without it a
    # thread whose split of the mapspace holds only unmappable factorizations samples forever.
    filter_revisits: bool
    # Host hang guard (s). Hitting it stops the search and raises TimeloopHostTimeout: the best
    # mapping so far depends on host speed, so it is never used, cached or published.
    wall_timeout_s: float
    # Larger search_timeout values tried, in order, when a free search finds no valid mapping
    # (a mapspace whose first mappings are all invalid); the one used is recorded in notes.
    escalate_search_timeout: Tuple[int, ...]
    # CTA tilings of a tensor-core GEMM that Timeloop evaluates (the best ranked by the
    # first-order screen in tensor_core_tiles); the fastest Timeloop result is kept.
    tensor_core_tilings: int
    # "dataflow": the array runs the unit's declared dataflow (the chip as built); "search": the
    # dataflow is freed (each of weight/output/input-stationary is mapped; the fastest is kept).
    mapspace: str = "dataflow"
    # How a stationary tile enters the array: "shift" = through the column edge, one row per
    # cycle (R cycles per fold, the analytic convention); "free" = no load-bandwidth limit.
    stationary_load: str = "shift"
    # Format of partial sums that leave the array between K folds (read-modify-written in a
    # memory level); the final output keeps the output tensor's format. None = the unit's
    # ComputeUnit.accumulator_fmt[compute_fmt] (required then); "output" = the output tensor's
    # format; a format name = that format (sensitivity runs).
    partial_sum_fmt: Optional[str] = None
    # Timeloop has one word width per storage level; when an op's operands have different
    # formats, capacity is counted in words of the "widest" (never overbooks) or "narrowest".
    capacity_word: str = "widest"
    # Mapper objective, lexicographic (Timeloop names). Energies are Noble Woods' own.
    metrics: Tuple[str, ...] = ("delay", "energy")
    # Performance only: express the R x C fan-out in exact steps (identical counts, ~1000x faster).
    stepped_fanout: bool = True
    cache_dir: str = "~/.cache/noblewoods/timeloop"
    cache: bool = True
    keep_workdir: bool = False

    @classmethod
    def from_mapper_options(cls, **options: Any) -> "TimeloopOptions":
        names = {f.name for f in dataclasses.fields(cls)}
        kw: Dict[str, Any] = {}
        budget_file = options.get("timeloop_search_budget_file")
        for k, v in options.items():
            if k == "timeloop_search_budget_file":
                continue
            elif k.startswith("timeloop_"):
                key = k[len("timeloop_"):]
                if key not in names:
                    raise EvaluationError(f"unknown Timeloop mapper option {k!r}; known: "
                                          f"{sorted('timeloop_' + n for n in names)}")
                kw[key] = tuple(v) if key in ("metrics", "escalate_search_timeout") else v
        if any(f not in kw for f in _BUDGET_FIELDS):
            budget = load_search_budget(Path(budget_file) if budget_file else None)
            for f in _BUDGET_FIELDS:
                kw.setdefault(f, budget[f])
        o = cls(**kw)
        o.validate()
        return o

    def validate(self) -> None:
        checks = [("mapspace", ("dataflow", "search")),
                  ("stationary_load", ("shift", "free")), ("capacity_word", ("widest", "narrowest")),
                  ("algorithm", ("hybrid", "random", "linear_pruned", "random_pruned"))]
        for name, allowed in checks:
            if getattr(self, name) not in allowed:
                raise EvaluationError(f"timeloop option {name}={getattr(self, name)!r}; allowed {allowed}")
        for name in ("threads", "victory_condition", "search_timeout", "max_permutations_per_if_visit",
                     "tensor_core_tilings"):
            if int(getattr(self, name)) < 1:
                raise EvaluationError(f"timeloop option {name} must be a positive integer")
        if any(int(t) < 1 for t in self.escalate_search_timeout):
            raise EvaluationError("timeloop escalate_search_timeout values must be positive integers")
        if self.partial_sum_fmt not in (None, "output"):
            _bits(self.partial_sum_fmt)

    def search_key(self) -> Dict[str, Any]:
        """Options that change what Timeloop is asked (part of the cache key)."""
        return {k: getattr(self, k) for k in ("stationary_load", "capacity_word", "partial_sum_fmt",
                                              "algorithm", "threads", "victory_condition", "search_timeout",
                                              "max_permutations_per_if_visit", "filter_revisits", "metrics",
                                              "stepped_fanout")}


# ======================================================================================
# Locating the binary
# ======================================================================================

def find_timeloop(name: str = "timeloop-mapper") -> Optional[Path]:
    """``$NOBLEWOODS_TIMELOOP_BIN`` (a directory or the binary), then ``$PATH``, then /opt/timeloop/bin."""
    env = os.environ.get("NOBLEWOODS_TIMELOOP_BIN")
    cands: List[Path] = []
    if env:
        p = Path(env).expanduser()
        cands.append(p / name if p.is_dir() else p.parent / name)
    w = shutil.which(name)
    if w:
        cands.append(Path(w))
    cands += [Path(pre) / "bin" / name for pre in DEFAULT_PREFIXES]
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def timeloop_available() -> bool:
    return find_timeloop() is not None


def timeloop_version() -> str:
    """Contents of ``<prefix>/VERSION`` (first line)."""
    b = find_timeloop()
    if b is None:
        return "not installed"
    v = b.parent.parent / "VERSION"
    if v.is_file():
        return v.read_text().splitlines()[0].strip()
    return f"unknown build at {b}"


# ======================================================================================
# Operand binding: which declared tensor is A, B, Z
# ======================================================================================

def _bits(fmt: str) -> float:
    try:
        return FORMAT_BITS[fmt]
    except KeyError:
        raise EvaluationError(f"no bit width for format {fmt!r}") from None


def partial_sum_bits(unit: ComputeUnit, fmt: str, out_bits: float, option: Optional[str]) -> float:
    """Width of partial sums: ``ComputeUnit.accumulator_fmt[fmt]`` (option None, required: Timeloop
    may keep partial sums in any staging level), the output format ("output"), or a named format."""
    if option == "output":
        return out_bits
    if option is not None:
        return _bits(option)
    acc = unit.accumulator_fmt.get(fmt)
    if acc is None:
        raise EvaluationError(f"{unit.name!r} states no accumulator_fmt for {fmt!r} (e.g. {{bf16: fp32, int8: int32}}): "
                              f"Timeloop counts partial-sum traffic at that width; state it in the hardware YAML")
    return _bits(acc)


# Operand roles of the GEMM dataspaces for MemoryLevel.holds ("weight" / "input" / "output" / "psum").
# Z at a staging level is partial sums (the final output is only written at its home).
HOLDS_ROLE = {"A": "input", "B": "weight", "Z": "psum"}
ROLE_DIRECTION = {"A": "read", "B": "read", "Z": "write"}


def may_hold(level: MemoryLevel, d: str) -> bool:
    """Whether ``level`` may keep dataspace ``d`` (MemoryLevel.holds; empty = anything)."""
    return level.kind != "cache" and (not level.holds or HOLDS_ROLE[d] in level.holds)


@dataclass
class _Binding:
    roles: Dict[str, List[Tuple[str, float]]]          # ds -> [(tensor name, declared bytes)]
    bits: Dict[str, float]                             # ds -> element bits
    fmts: Dict[str, str]
    passthrough: List[str]                             # tensors not bound to a dataspace
    notes: List[str]
    # declared reads of output tensors (C += A B on an existing C): the initial read of C, which
    # Timeloop does not count (its first update starts from zero); kept at the tensor's home
    z_initial_reads: Dict[str, float] = field(default_factory=dict)
    # operand bytes another op (a gather) moved and holds (Access.operand_bytes - read_bytes): the compulsory
    # home read Timeloop counts for them is that op's, not this one's
    moved_elsewhere: Dict[str, float] = field(default_factory=dict)


def _role_elems(op: Op) -> Dict[str, float]:
    g = max(op.count, 1)
    return {"A": g * op.m * op.k, "B": g * op.k * op.n, "Z": g * op.m * op.n}


def bind_operands(op: Op) -> _Binding:
    """Bind the op's declared accesses to A/B/Z using only access direction, tensor class and size.

    Written tensors -> Z. Read tensors of a weight class -> B. Remaining reads are assigned to
    whichever of the unfilled roles their declared bytes match best (log-ratio to the GEMM
    operand size in the tensor's own format). Extra tensors are passed through at their home.
    """
    elems = _role_elems(op)
    roles: Dict[str, List[Tuple[str, float]]] = {d: [] for d in DS}
    fmts: Dict[str, str] = {}
    passthrough: List[str] = []
    notes: List[str] = []
    reads = []
    written = {a.tensor.name for a in op.accesses if a.write_bytes > 0}
    z_init: Dict[str, float] = {}
    moved: Dict[str, float] = {}
    for a in op.accesses:
        t = a.tensor
        if a.write_bytes > 0:
            roles["Z"].append((t.name, a.write_bytes))
            fmts.setdefault("Z", t.fmt)
        if t.name in written:
            if a.read_bytes > 0:
                z_init[t.name] = z_init.get(t.name, 0.0) + a.read_bytes
        elif operand_bytes(a) > 0:                      # operands by the bytes the compute consumes
            reads.append(a)
            if operand_bytes(a) > a.read_bytes:
                moved[t.name] = moved.get(t.name, 0.0) + operand_bytes(a) - a.read_bytes
    if z_init:
        notes.append(f"output tensor(s) {sorted(z_init)} are also read (C += A B on an existing C): that initial "
                     f"read is kept at the home level as declared")
    for a in list(reads):
        if a.tensor.cls in _WEIGHT_CLASSES and not roles["B"]:
            roles["B"].append((a.tensor.name, operand_bytes(a)))
            fmts["B"] = a.tensor.fmt
            reads.remove(a)

    def err(a, ds):
        exp = elems[ds] * _bits(a.tensor.fmt) / 8.0
        return abs(math.log(max(operand_bytes(a), 1e-30) / max(exp, 1e-30)))

    free = [d for d in ("A", "B") if not roles[d]]
    if len(reads) >= 2 and len(free) == 2:
        best = None
        for i, x in enumerate(reads):
            for j, y in enumerate(reads):
                if i != j:
                    e = err(x, "A") + err(y, "B")
                    if best is None or e < best[0]:
                        best = (e, x, y)
        _, x, y = best
        roles["A"].append((x.tensor.name, operand_bytes(x))); fmts["A"] = x.tensor.fmt
        roles["B"].append((y.tensor.name, operand_bytes(y))); fmts["B"] = y.tensor.fmt
        reads = [r for r in reads if r is not x and r is not y]
    elif reads and free:
        for d in list(free):
            if not reads:
                break
            x = min(reads, key=lambda a: err(a, d))
            if len(free) == 2 and len(reads) == 1:
                d = min(free, key=lambda dd: err(x, dd))
            roles[d].append((x.tensor.name, operand_bytes(x))); fmts[d] = x.tensor.fmt
            reads.remove(x)
            free.remove(d)
    for a in reads:
        passthrough.append(a.tensor.name)
        notes.append(f"tensor {a.tensor.name!r} is not one of the GEMM operands Timeloop models; "
                     f"its declared traffic is kept at its home level")
    for d in DS:
        if not roles[d]:
            fmts[d] = op.compute_fmt
            notes.append(f"GEMM operand {d} has no declared tensor; Timeloop counts it in {op.compute_fmt} "
                         f"but its traffic is not reported")
    bits = {d: _bits(fmts[d]) for d in DS}
    if moved:
        notes.append(f"operand(s) {sorted(moved)} were moved by another op (a gather), which holds their compulsory "
                     f"read: only re-reads are counted here")
    return _Binding(roles=roles, bits=bits, fmts=fmts, passthrough=passthrough, notes=notes, z_initial_reads=z_init,
                    moved_elsewhere=moved)


# ======================================================================================
# Translation
# ======================================================================================

@dataclass
class _Level:
    name: str                        # Timeloop level name
    nw_level: Optional[str]          # Noble Woods MemoryLevel name (None for inner/virtual)
    instances: int
    mesh_x: int
    attrs: Dict[str, Any]
    keep: Tuple[str, ...] = ()       # dataspaces it may keep ("dataflow" mode forces keep/bypass)
    bypass: Tuple[str, ...] = ()
    force: bool = False              # keep/bypass are hard constraints even in "search" mode


@dataclass
class TimeloopSpec:
    """Everything sent to Timeloop plus what is needed to read its answer back."""
    text: str                        # YAML input for timeloop-mapper
    key: Dict[str, Any]              # human-readable cache-key components
    levels: List[_Level]
    word_bits: int
    bits: Dict[str, float]
    home_of: Dict[str, Optional[str]]  # ds -> NW home level name
    pe_level: Optional[str]          # Timeloop name of the PE stationary register (systolic)
    stationary: Optional[str]        # dataspace held in the PE register
    array: Tuple[int, int]           # (rows, cols_eff) of one array (systolic) or (m, n) (tensor core)
    notes: List[str]
    psum_bits: float                 # partial-sum width
    out_bits: float                  # output tensor width
    pad_scale: Dict[str, float] = field(default_factory=dict)   # real / padded elements per dataspace
    pipelining: str = ""             # ComputeUnit.fold_pipelining in effect
    native: Tuple[int, int, int] = ()          # tensor core: MACs per cycle as (M, N, K) per unit
    cta: Optional[Tuple[int, int, int, int, int, int]] = None   # CTA tiling evaluated (tensor cores)
    active_array_count: Optional[int] = None   # disjoint-output systolic mapping can leave arrays idle
    output_only: Tuple[str, ...] = ()          # staged levels that pass final outputs but hold no partial sums


def _ds_bits_word(bits: Mapping[str, float], policy: str) -> int:
    vals = [bits[d] for d in DS]
    return int(math.ceil(max(vals) if policy == "widest" else min(vals)))


def _eff_bandwidth(hw: HardwareSpec, lvl: MemoryLevel) -> float:
    """Streaming bandwidth Timeloop may use, capped by the links on its path."""
    if lvl.dram_timing:
        from noblewoods.dram_timing import dram_bandwidth

        eff = dram_bandwidth(lvl)["fraction_of_rated"]
    else:
        eff = lvl.stream_efficiency
        if eff is None:
            raise EvaluationError(f"memory level {lvl.name!r} does not state stream_efficiency, "
                                  "which the Timeloop mapper needs for its bandwidth model")
    bw = level_bandwidth(hw, lvl) * eff
    for ln in link_path(lvl):
        lbw = hw.link(ln).bandwidth_bytes_per_s
        if lbw > 0:
            bw = min(bw, lbw)
    return bw


# Timeloop objectives that rank mappings by access energy.
_ENERGY_METRICS = ("energy", "edp")


def _energy_inputs(hw: HardwareSpec, lvl: MemoryLevel) -> List[Tuple[str, Optional[float]]]:
    """The level's array energy and each link energy on its path, by input path."""
    parts = [(f"memory.{lvl.name}.energy_pj_per_bit", lvl.energy_pj_per_bit)]
    return parts + [(f"links.{ln}.energy_pj_per_bit", hw.link(ln).energy_pj_per_bit) for ln in link_path(lvl)]


def _energy_pj_per_bit(hw: HardwareSpec, lvl: MemoryLevel) -> Optional[float]:
    """Array energy plus every link on the level's path (what the evaluator charges per bit);
    None when any of them is not stated."""
    parts = _energy_inputs(hw, lvl)
    return None if any(v is None for _, v in parts) else sum(v for _, v in parts)


def _search_metrics(levels: Sequence["_Level"], metrics: Sequence[str], missing: Sequence[str],
                    notes: List[str]) -> Tuple[str, ...]:
    """Timeloop's objective given which access energies are known.

    With an unknown access energy on any level an energy ranking would treat that level's traffic as
    free, so the search ranks by the remaining objectives and every level's access energy is sent as 0.
    The mapping's energy is charged afterwards by the evaluator, which reports the unknown inputs."""
    if not missing:
        return tuple(metrics)
    for lv in levels:
        if "vector_access_energy" in lv.attrs:
            lv.attrs["vector_access_energy"] = 0.0
    kept = tuple(m for m in metrics if m not in _ENERGY_METRICS)
    if not kept:
        raise EvaluationError(f"Timeloop objective {list(metrics)} ranks mappings by energy, but the access "
                              f"energy of {sorted(missing)} is not stated")
    dropped = [m for m in metrics if m in _ENERGY_METRICS]
    if dropped:
        notes.append(f"Timeloop search ranks mappings by {list(kept)} only: access energy of {sorted(missing)} "
                     f"is not stated, so {dropped} cannot rank them")
    return kept


def _yaml_scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(float(f"{v:.12g}"))
    return str(v)


def _emit_attrs(attrs: Mapping[str, Any], indent: str) -> List[str]:
    out = []
    for k, v in attrs.items():
        if isinstance(v, dict):
            out.append(f"{indent}{k}:")
            out += [f"{indent}  {kk}: {_yaml_scalar(vv)}" for kk, vv in v.items()]
        else:
            out.append(f"{indent}{k}: {_yaml_scalar(v)}")
    return out


def _split_extent(e: int) -> Tuple[int, int]:
    """Exact factorization e = outer * inner with inner the largest divisor <= sqrt(e)."""
    inner = 1
    for d in range(1, int(math.isqrt(e)) + 1):
        if e % d == 0:
            inner = d
    return e // inner, inner


def _spatial_plan(dim: int, fans: Sequence[int]) -> Tuple[int, List[int]]:
    """Spatial factors for ``dim`` over nested fan-outs ``fans`` (outer -> inner) and the padded size.

    A dimension at least as large as the whole fan-out is padded to a multiple of it (every tile full,
    the last one partly idle, as on the hardware). A smaller one uses as few PEs as possible with the
    least padding. Timeloop is then given a perfectly factorized problem; the padding never changes
    cycles (padded positions are idle PEs) and is removed from the access counts afterwards.
    """
    total = 1
    for f in fans:
        total *= f
    if dim >= total:
        return math.ceil(dim / total) * total, list(fans)
    if len(fans) == 1:
        return dim, [dim]
    outer_fan, inner_fan = fans
    best = None
    for inner in range(1, min(dim, inner_fan) + 1):
        outer = math.ceil(dim / inner)
        if outer <= outer_fan and (best is None or outer * inner <= best[0]):
            best = (outer * inner, [outer, inner])
    return best


def _factors(d: Mapping[str, int]) -> str:
    return " ".join(f"{k}={v}" for k, v in d.items())


def sm_local_roles(levels: Sequence["_Level"], hw: HardwareSpec, U: int) -> Optional[Tuple["_Level", "_Level"]]:
    """(operand-tile level, partial-sum level) among a tensor-core unit's per_unit staging levels:
    the outermost that may hold inputs and weights, and the innermost that may hold partial sums
    (MemoryLevel.holds), the first not inside the second. None when the spec has no such pair."""
    by_name = {m.name: m for m in hw.memory}
    pu = [lv for lv in levels if lv.nw_level and lv.instances == U and by_name[lv.nw_level].scope == "per_unit"]
    olev = next((lv for lv in pu if may_hold(by_name[lv.nw_level], "A") and may_hold(by_name[lv.nw_level], "B")),
                None)
    zlev = next((lv for lv in reversed(pu) if may_hold(by_name[lv.nw_level], "Z")), None)
    if olev is None or zlev is None or pu.index(olev) > pu.index(zlev):
        return None
    return olev, zlev


def build_timeloop_inputs(op: Op, unit: ComputeUnit, hw: HardwareSpec, home_levels: Mapping[str, MemoryLevel],
                          opts: TimeloopOptions, binding: Optional[_Binding] = None,
                          cta: Optional[Tuple[int, int, int, int, int, int]] = None) -> TimeloopSpec:
    """HardwareSpec + Op + homes -> Timeloop native YAML (architecture, problem, constraints, mapper).

    ``cta = (S_G, S_M, S_N, M_cta, N_cta, K_t)`` (tensor cores with an SM-local hierarchy, see
    :func:`tensor_core_tiles`) fixes the tiling as a GPU GEMM kernel runs it: S_G x S_M x S_N
    output tiles of M_cta x N_cta in flight on the units, waves of them and K tiles of K_t
    iterated at home (K innermost), the operand tiles A[M_cta x K_t] and B[K_t x N_cta] in the
    outermost per_unit level that holds inputs and weights, the M_cta x N_cta partial sums in the
    innermost per_unit level that holds psum, and the native MMA tile reducing K_t in the
    accumulator registers. Timeloop then evaluates that mapping (loop order, bypass and counts).
    """
    if unit.kind not in MATRIX_KINDS:
        raise EvaluationError(f"Timeloop mapper models systolic/tensor_core units, not {unit.kind!r}")
    b = binding or bind_operands(op)
    notes: List[str] = list(b.notes)
    fmt = op.compute_fmt
    per_pe = unit.macs_per_pe_per_cycle.get(fmt)
    if per_pe is None:
        raise EvaluationError(f"compute unit {unit.name!r} has no rate for format {fmt!r}")
    f_hz = unit.freq_ghz * 1e9
    if f_hz <= 0:
        raise EvaluationError(f"compute unit {unit.name!r} has no clock")
    # Fold pipelining (spec): how consecutive folds of a systolic array overlap. Tensor cores issue
    # MMAs back to back, which is "pipelined" (the analytic mapper's convention for them).
    pipelining = unit.fold_pipelining if unit.kind == "systolic" else (unit.fold_pipelining or "pipelined")
    if pipelining is None:
        raise EvaluationError(f"systolic unit {unit.name!r} does not state fold_pipelining "
                              f"(none | double_buffered | pipelined); the Timeloop mapper needs it")
    # A next fold can only load while the current one computes if the staging levels hold two tiles.
    buffers = 1 + int(pipelining != "none")
    # Inside Timeloop the output dataspace carries partial sums, so it is sized at the wider of the
    # output format and the partial-sum format; the final write is reported in the output format.
    psum_bits = partial_sum_bits(unit, fmt, b.bits["Z"], opts.partial_sum_fmt)
    tl_bits = dict(b.bits)
    tl_bits["Z"] = max(b.bits["Z"], psum_bits)
    wb = _ds_bits_word(tl_bits, opts.capacity_word)
    if len({tl_bits[d] for d in DS}) > 1:
        notes.append(f"operand widths {dict(tl_bits)} differ: Timeloop capacity counted in {wb}-bit words "
                     f"(capacity_word={opts.capacity_word}); bandwidth scaled per operand")
    order = [m.name for m in hw.memory]
    index = {n: i for i, n in enumerate(order)}
    by_name = {m.name: m for m in hw.memory}

    # ---- homes ----------------------------------------------------------------------------
    home_of: Dict[str, Optional[str]] = {}
    for d in DS:
        names = [t for t, _ in b.roles[d]]
        hs = {home_levels[t].name for t in names}
        if len(hs) > 1:
            far = max(hs, key=lambda n: index[n])
            notes.append(f"operand {d} tensors are homed in {sorted(hs)}; Timeloop uses the farthest, {far}")
            hs = {far}
        home_of[d] = next(iter(hs)) if hs else None
    nearest = order[0]
    for d in DS:
        if home_of[d] is None:  # unbound operand: lives at the nearest level, not reported
            home_of[d] = nearest
    far_home = max(home_of.values(), key=lambda n: index[n])
    far_lvl = hw.memory[index[far_home]]

    # ---- capacity used by the op's own resident tensors, per level -------------------------
    # (transients of a fused group take no capacity, as in the evaluator's residency plan)
    resident: Dict[str, float] = {}
    tensors = {a.tensor.name: a.tensor for a in op.accesses}
    for tname, lvl in home_levels.items():
        if tname in tensors and not tensors[tname].transient:
            resident[lvl.name] = resident.get(lvl.name, 0.0) + tensors[tname].bytes

    def words_per_cycle(bytes_per_s: float) -> float:
        return bytes_per_s / f_hz * 8.0 / wb

    missing_energy: List[str] = []

    def access_energy(lvl: MemoryLevel) -> Optional[float]:
        """Energy per Timeloop word at ``lvl``; None (and the unknown inputs recorded) when not stated."""
        pj = _energy_pj_per_bit(hw, lvl)
        if pj is None:
            missing_energy.extend(path for path, v in _energy_inputs(hw, lvl)
                                  if v is None and path not in missing_energy)
            return None
        return pj * wb

    levels: List[_Level] = []
    # HOME: virtual backing store; each operand consumes its own home's bandwidth.
    ref_bw = _eff_bandwidth(hw, far_lvl)
    scale = {}
    for d in DS:
        hl = hw.memory[index[home_of[d]]]
        scale[d] = (tl_bits[d] / wb) * (ref_bw / _eff_bandwidth(hw, hl))
    levels.append(_Level(
        name=HOME, nw_level=None, instances=1, mesh_x=1,
        attrs={"datawidth": wb, "width": wb, "block_size": 1, "shared_bandwidth": words_per_cycle(ref_bw),
               "per_dataspace_bandwidth_consumption_scale": {d: scale[d] for d in DS},
               "vector_access_energy": access_energy(far_lvl)},
        keep=DS, force=True))
    if len(set(home_of.values())) > 1:
        notes.append("operands homed in different levels share Timeloop's one backing level: their home "
                     "transfer times add (conservative when both are near their bandwidth)")

    # Staging: spec levels strictly nearer than the farthest home.
    output_only: List[str] = []
    U = max(int(unit.count), 1)
    staging = [m for m in hw.memory if index[m.name] < index[far_home]]
    per_chip = [m for m in staging if m.scope != "per_unit"]
    per_unit = [m for m in staging if m.scope == "per_unit"]
    for group, inst in ((per_chip, 1), (per_unit, U)):
        for m in sorted(group, key=lambda m: -index[m.name]):      # outer -> inner
            cap_total = level_capacity(hw, m) - resident.get(m.name, 0.0)
            cap = cap_total / inst
            depth = int(math.floor(cap * 8.0 / wb / buffers) * buffers)
            # an operand may be kept here only if its home is farther and MemoryLevel.holds admits its
            # role; it must be kept here if its home level declares this level in staged_through
            # (the hardware path passes through it)
            nearer = tuple(d for d in DS if index[m.name] < index[home_of[d]])
            # Inputs reach compute in the read direction and outputs return in the write direction.
            # A staging level that the role's direction does not pass (MemoryLevel.staging_directions)
            # is bypassed by that role.
            around = tuple(d for d in nearer if m.name in (by_name[home_of[d]].staged_through or ())
                           and m.name not in by_name[home_of[d]].stages(ROLE_DIRECTION[d]))
            allowed = tuple(d for d in nearer if may_hold(m, d) and d not in around)
            byp = tuple(d for d in DS if d not in allowed)
            must = tuple(d for d in nearer if m.name in by_name[home_of[d]].stages(ROLE_DIRECTION[d]))
            # A level on the outputs' path that holds outputs but not partial sums passes the final
            # outputs; the readback check rejects any mapping that keeps partial sums there.
            passes = tuple(d for d in must if d == "Z" and d not in allowed and m.kind != "cache"
                           and "output" in m.holds)
            bad = [d for d in must if d not in allowed and d not in passes]
            byp = tuple(d for d in byp if d not in passes)
            if bad:
                raise EvaluationError(f"{sorted({home_of[d] for d in bad})} is staged_through {m.name!r}, but "
                                      f"{m.name}.holds {list(m.holds)} excludes {[HOLDS_ROLE[d] for d in bad]}")
            if around:
                notes.append(f"{sorted(around)} bypass {m.name!r}: their direction does not pass it "
                             "(staging_directions)")
            if set(nearer) - set(allowed) - set(passes) - set(around):
                notes.append(f"{m.name!r} holds {list(m.holds)}: "
                             f"{sorted(set(nearer) - set(allowed) - set(passes) - set(around))} "
                             "bypass it" + (" (outputs pass through it, partial sums never stay)"
                                            if "output" in m.holds and "Z" not in allowed else ""))
            if passes:
                output_only.append(m.name)
                notes.append(f"final outputs pass through {m.name!r}; it holds no partial sums")
            if not allowed and not passes:
                continue
            if depth < 1:
                if must:
                    raise EvaluationError(
                        f"{', '.join(must)} must be staged through {m.name!r} (staged_through of "
                        f"{sorted({home_of[d] for d in must})}) but this op's own resident tensors fill it")
                notes.append(f"level {m.name!r} is full with this op's resident tensors; not used for staging")
                continue
            attrs: Dict[str, Any] = {"depth": depth, "datawidth": wb, "width": wb, "block_size": 1,
                                     "shared_bandwidth": words_per_cycle(_eff_bandwidth(hw, m) / inst),
                                     "per_dataspace_bandwidth_consumption_scale": {d: tl_bits[d] / wb for d in DS},
                                     "multiple_buffering": buffers,
                                     "vector_access_energy": access_energy(m)}
            if inst > 1:
                attrs["meshX"] = inst
            levels.append(_Level(name=m.name, nw_level=m.name, instances=inst, mesh_x=inst, attrs=attrs,
                                 keep=must, bypass=byp, force=True))
            if resident.get(m.name):
                notes.append(f"staging capacity of {m.name!r} excludes {resident[m.name]:.4g} B of this op's "
                             f"tensors resident there")

    # ---- compute unit -----------------------------------------------------------------------
    constraints: List[str] = []
    dims = {"G": max(op.count, 1), "M": op.m, "N": op.n, "K": op.k}
    dims_pad = dict(dims)
    spread = {d: 1 for d in "GMNK"}           # spatial split of each dimension across unit instances
    stream = ""
    df = unit.dataflow
    if unit.kind == "systolic":
        if len(unit.shape) < 2:
            raise EvaluationError(f"systolic unit {unit.name!r} needs shape [rows, cols]")
        R, C = int(unit.shape[0]), int(unit.shape[1])
        c_eff = max(1, int(round(C * per_pe)))
        if abs(C * per_pe - c_eff) > 1e-9:
            raise EvaluationError(f"{unit.name!r}: {C} columns x {per_pe} MAC/PE/cycle for {fmt} is not an "
                                  f"integer number of MAC columns")
        if df == "native":
            df = "weight_stationary"
            notes.append(f"unit {unit.name!r} dataflow 'native' mapped as weight_stationary")
        rows_dim, cols_dim, stream, stat = {
            "weight_stationary": ("K", "N", "M", "B"),
            "output_stationary": ("M", "N", "K", "Z"),
            "input_stationary": ("K", "M", "N", "A"),
        }[df]
        n_ = unit.name
        dummy = {"depth": 1, "datawidth": wb, "width": wb, "block_size": 1, "vector_access_energy": 0.0}
        # The R x C_eff fan-out is expressed in four exact steps (rows = ro x ri, cols = co x ci, each
        # an exact factorization of the hardware extent). Timeloop's spatial analysis is quadratic in the
        # fan-out of one level; the stepped fan-out gives identical counts (tests/test_mapper_timeloop.py)
        # and makes one evaluation of a 256 x 256 array ~0.01 s instead of minutes.
        # (level name, instances, meshX, meshY, dim distributed to the level below, fan-out, inner fan-out)
        if opts.stepped_fanout:
            ro, ri = _split_extent(R)
            co, ci = _split_extent(c_eff)
            fan = [(f"{n_}_array", U, U, 1, rows_dim, ro, ri),
                   (f"{n_}_rows", U * ro, U, ro, rows_dim, ri, 1),
                   (f"{n_}_row", U * R, U, R, cols_dim, co, ci),
                   (f"{n_}_cols", U * R * co, U * co, R, cols_dim, ci, 1)]
        else:
            fan = [(f"{n_}_array", U, U, 1, rows_dim, R, 1),
                   (f"{n_}_row", U * R, U, R, cols_dim, c_eff, 1)]
        steps = {d: [f for (_n, _i, _x, _y, dd, f, _in) in fan if dd == d] for d in (rows_dim, cols_dim)}
        plan = {d: _spatial_plan(dims[d], steps[d]) for d in (rows_dim, cols_dim)}
        for d in (rows_dim, cols_dim):
            dims_pad[d] = plan[d][0]
        if U > 1:
            # Spread independent GEMMs (G) first, then column tiles, then output-stationary row
            # tiles or streamed rows (WS/IS). Without split reduction, WS/IS also avoid replication
            # of stationary operands by assigning disjoint output tiles to the arrays.
            def n_tiles(d: str) -> int:
                if d == cols_dim:
                    return math.ceil(dims_pad[d] / c_eff)
                if d == rows_dim:
                    return math.ceil(dims_pad[d] / R)
                return dims_pad[d]               # G and the streamed dimension spread element-wise

            third = rows_dim if stat == "Z" else stream
            array_dims = ("G", cols_dim, third)
            if unit.split_reduction is False and stat != "Z":
                array_dims = ("G", cols_dim)
            left = U
            for d in array_dims:
                if left <= 1:
                    break
                tiles = n_tiles(d)
                if tiles <= 1:
                    continue
                per_tile = dims_pad[d] // tiles
                split = min(tiles, left)
                if tiles >= left:
                    dims_pad[d] = math.ceil(tiles / split) * split * per_tile
                spread[d] = split
                left //= split
        for nm, inst, mx, my, _d, _f, _inner in fan:
            levels.append(_Level(name=nm, nw_level=None, instances=inst, mesh_x=mx,
                                 attrs={**dummy, "meshX": mx, "meshY": my}, bypass=DS, force=True))
        pe_name, mac_name = f"{n_}_pe", f"{n_}_mac"
        n_pe = U * R * c_eff
        pe_attrs: Dict[str, Any] = {"depth": 1, "datawidth": wb, "width": wb, "block_size": 1,
                                    "meshX": U * c_eff, "meshY": R, "vector_access_energy": 0.0}
        if opts.stationary_load == "shift" and pipelining != "none" and stat != "Z":
            # The stationary tile enters through the C column inputs, weight_load_rows_per_cycle rows per
            # cycle (not stated: one, the shift chain): ceil(R / rows) cycles per fold, i.e. rows/R word
            # per cycle into each PE (the analytic mapper's load). Overlapped with compute here; with
            # fold_pipelining "none" it is serialized in post-processing instead.
            pe_attrs["write_bandwidth"] = (unit.weight_load_rows_per_cycle or True) / R
        levels.append(_Level(name=pe_name, nw_level=None, instances=n_pe, mesh_x=U * c_eff, attrs=pe_attrs,
                             keep=(stat,), bypass=tuple(d for d in DS if d != stat),
                             force=True))
        mac = {"name": mac_name, "instances": n_pe, "meshX": U * c_eff, "meshY": R, "datawidth": wb}
        # rows_dim across the R rows, cols_dim across the C_eff columns, each filled as far as the
        # problem allows (a partial last tile is padding: idle PEs, removed from the counts);
        # nothing else is spatial inside the array.
        step_i = {rows_dim: 0, cols_dim: 0}
        for nm, inst, mx, my, d, f, inner in fan:
            fac = plan[d][1][step_i[d]]
            step_i[d] += 1
            others = [o for o in "GMNK" if o != d]
            split = 0 if d == rows_dim else 4      # rows fan out along Y, columns along X
            constraints.append(f"  - target: {nm}\n    type: spatial\n    factors: "
                               f"{_factors({**{o: 1 for o in others}, d: fac})}"
                               f"\n    permutation: {d}{''.join(others)}\n    split: {split}")
        # under one stationary tile only the streamed dimension iterates
        constraints.append(f"  - target: {pe_name}\n    type: temporal\n    factors: "
                           f"{_factors({d: 1 for d in ('G', 'M', 'N', 'K') if d != stream})}"
                           f"\n    permutation: {stream}{''.join(d for d in 'GMNK' if d != stream)}")
        # nothing iterates temporally in the fan-out dummies
        for nm, *_ in fan:
            constraints.append(f"  - target: {nm}\n    type: temporal\n    factors: G=1 M=1 N=1 K=1"
                               f"\n    permutation: GMNK")
        array = (R, c_eff)
        native: Tuple[int, ...] = ()
        pe_level, stationary = pe_name, stat
        tc_desc = f"systolic {U} x [{R} x {c_eff}] ({df})"
    else:
        if len(unit.shape) < 3:
            raise EvaluationError(f"tensor_core unit {unit.name!r} needs shape [m, n, k]")
        m_, n_, k_ = (int(x) for x in unit.shape[:3])
        rate = m_ * per_pe
        if abs(rate - round(rate)) > 1e-9:
            raise EvaluationError(f"{unit.name!r}: rate {rate} MAC/cycle is not an integer")
        rate = int(round(rate))
        if rate % (m_ * n_) == 0:
            sm, sn, sk = m_, n_, rate // (m_ * n_)
        elif rate % m_ == 0 and n_ % (rate // m_) == 0:
            sm, sn, sk = m_, rate // m_, 1
        else:
            raise EvaluationError(f"{unit.name!r}: {rate} MAC/cycle does not tile the native {m_}x{n_} output")
        if not per_unit:
            notes.append(f"{unit.name!r} has no per_unit memory level declared (e.g. shared memory): operands are "
                         f"re-read from the nearest level for every native {m_}x{n_} output tile")
        acc_name, row_name, mac_name = (f"{unit.name}_{s}" for s in ("acc", "row", "mac"))
        for d, e in (("M", sm), ("N", sn), ("K", sk)):
            dims_pad[d] = _spatial_plan(dims[d], [e])[0]
        if cta is not None:
            s_g, s_m, s_n, m_cta, n_cta, k_t = cta
            if m_cta % sm or n_cta % sn or k_t % sk:
                raise EvaluationError(f"CTA tile {m_cta}x{n_cta}x{k_t} is not a multiple of the native {sm}x{sn}x{sk}")
            # waves of output tiles on the units (partial last wave = padding) and whole K tiles
            for d, e in (("G", s_g), ("M", s_m * m_cta), ("N", s_n * n_cta), ("K", k_t)):
                dims_pad[d] = math.ceil(dims[d] / e) * e
        # one native m x n accumulator tile per unit (the MMA's C/D operand lives in registers)
        # Under a CTA tiling the accumulators of the whole M_cta x N_cta tile stay in the unit's
        # registers for the whole K loop (one m-row slab per warpgroup), the MMA sweeps N with each
        # row holding its A fragment (k elements), as wgmma reuses A across its N columns; the
        # register capacity is checked against the per_unit level that holds partial sums.
        # Otherwise: one native m x n accumulator tile and nothing held in the rows.
        acc_depth = cta[3] * cta[4] if cta is not None else m_ * n_
        levels.append(_Level(name=acc_name, nw_level=None, instances=U, mesh_x=U,
                             attrs={"depth": acc_depth, "datawidth": wb, "width": wb, "block_size": 1, "meshX": U,
                                    "vector_access_energy": 0.0},
                             keep=("Z",), bypass=("A", "B"), force=True))
        levels.append(_Level(name=row_name, nw_level=None, instances=U * sm, mesh_x=U,
                             attrs={"depth": sk if cta is not None else 1, "datawidth": wb, "width": wb,
                                    "block_size": 1, "meshX": U, "meshY": sm, "vector_access_energy": 0.0},
                             keep=("A",) if cta is not None else (), bypass=("B", "Z") if cta is not None else DS,
                             force=True))
        n_mac = U * rate
        mac = {"name": mac_name, "instances": n_mac, "meshX": U * sn * sk, "meshY": sm, "datawidth": wb}
        constraints.append(f"  - target: {acc_name}\n    type: spatial\n    factors: G=1 N=1 K=1 "
                           f"M={min(dims_pad['M'], sm)}\n    permutation: MGNK\n    split: 0")
        constraints.append(f"  - target: {row_name}\n    type: spatial\n    factors: G=1 M=1 "
                           f"N={min(dims_pad['N'], sn)} K={min(dims_pad['K'], sk)}\n    permutation: NKGM\n    split: 4")
        # the accumulator tile stays while K is reduced into it (under a CTA tile: K_t of it, the
        # instruction sweeping its N columns innermost)
        if cta is None:
            constraints.append(f"  - target: {acc_name}\n    type: temporal\n    factors: G=1 M=1 N=1"
                               f"\n    permutation: KGMN")
        else:
            constraints.append(f"  - target: {acc_name}\n    type: temporal\n    factors: G=1 "
                               f"M={cta[3] // sm} N={cta[4] // sn} K={cta[5] // sk}\n    permutation: NMKG")
        constraints.append(f"  - target: {row_name}\n    type: temporal\n    factors: G=1 M=1 N=1 K=1"
                           f"\n    permutation: GMNK")
        array = (m_, n_)
        native = (sm, sn, sk)
        pe_level, stationary = None, None
        tc_desc = f"tensor_core {U} x [{sm} x {sn} x {sk}] MACs/cycle (native {m_}x{n_}x{k_})"

    # Across unit instances (several arrays / SMs) the reduction dimension K is not split: no
    # cross-unit adder is declared, so K-splitting would need a separate reduction op.
    parent = next((lv.name for lv in reversed(levels) if lv.instances == 1), HOME)
    roles = sm_local_roles(levels, hw, U) if unit.kind == "tensor_core" else None
    if cta is not None:
        if roles is None or U <= 1:
            raise EvaluationError(f"a CTA tiling needs a tensor-core unit with count > 1 and per_unit levels that hold "
                                  f"inputs, weights and partial sums ({unit.name!r} on {hw.name!r} has none)")
        s_g, s_m, s_n, m_cta, n_cta, k_t = cta
        olev, zlev = roles
        constraints.insert(0, f"  - target: {parent}\n    type: spatial\n    factors: G={s_g} M={s_m} N={s_n} K=1"
                              f"\n    permutation: NMGK\n    split: 4")
        waves = {"G": dims_pad["G"] // s_g, "M": dims_pad["M"] // (s_m * m_cta), "N": dims_pad["N"] // (s_n * n_cta),
                 "K": dims_pad["K"] // k_t}
        constraints.append(f"  - target: {HOME}\n    type: temporal\n    factors: {_factors(waves)}"
                           f"\n    permutation: KNMG")
        for lv in levels:
            if lv.nw_level:
                constraints.append(f"  - target: {lv.name}\n    type: temporal\n    factors: G=1 M=1 N=1 K=1")
        # the MMA reads its operands from SM-local storage, never from a shared level
        olev.keep = tuple(d for d in DS if d in ("A", "B") and d not in olev.bypass)
        notes.append(f"CTA tiling {m_cta}x{n_cta}x{k_t} on {s_g}x{s_m}x{s_n} of {U} units: operand tiles in "
                     f"{olev.nw_level!r}, the tile's partial sums in the unit's accumulator registers (capacity of "
                     f"{zlev.nw_level!r}), K tiles and waves at home")
    elif U > 1:
        if unit.kind == "systolic":
            constraints.insert(0, f"  - target: {parent}\n    type: spatial\n    factors: "
                                  f"{_factors({d: spread[d] for d in 'GMNK'})}")
        else:
            constraints.insert(0, f"  - target: {parent}\n    type: spatial\n    factors: K=1")
    if unit.kind == "systolic":
        # one fold streams its whole (per-array) extent of the streamed dimension under one stationary
        # tile: the stream is never re-tiled above the array (that would only add folds)
        for lv in levels:
            if lv.name == HOME or lv.nw_level:
                constraints.append(f"  - target: {lv.name}\n    type: temporal\n    factors: {stream}=1")

    # Mapspace constraints (bypass) ------------------------------------------------------------
    for lv in levels:
        if lv.name == HOME:
            continue
        if lv.force:
            parts = [f"  - target: {lv.name}", "    type: bypass"]
            if lv.keep:
                parts.append(f"    keep: [{', '.join(lv.keep)}]")
            if lv.bypass:
                parts.append(f"    bypass: [{', '.join(lv.bypass)}]")
            if lv.keep or lv.bypass:
                constraints.append("\n".join(parts))
    # ---- emit YAML -------------------------------------------------------------------------
    metrics = _search_metrics(levels, opts.metrics, missing_energy, notes)
    y: List[str] = ["architecture:", "  version: 0.4", "  subtree:", "    - name: system",
                    "      attributes:", f"        technology: {hw.tech or 'unspecified'!r}",
                    "      local:"]
    for lv in levels:
        cls = "DRAM" if lv.name == HOME else ("SRAM" if lv.nw_level else "regfile")
        inst = f"[1..{lv.instances}]" if lv.instances > 1 else ""
        y += [f"        - name: {lv.name}{inst}", f"          class: {cls}", "          attributes:"]
        y += _emit_attrs(lv.attrs, "            ")
    inst = f"[1..{mac['instances']}]" if mac["instances"] > 1 else ""
    y += [f"        - name: {mac['name']}{inst}", "          class: intmac", "          attributes:",
          f"            datawidth: {wb}", f"            meshX: {mac['meshX']}", f"            meshY: {mac['meshY']}",
          "            energy: 0"]
    y += ["problem:", "  version: 0.4", "  shape:", "    name: GEMM", "    dimensions: [G, M, N, K]",
          "    data_spaces:",
          "      - name: A", "        projection: [[[G]], [[M]], [[K]]]",
          "      - name: B", "        projection: [[[G]], [[K]], [[N]]]",
          "      - name: Z", "        projection: [[[G]], [[M]], [[N]]]", "        read_write: true",
          "  instance:"] + [f"    {d}: {dims_pad[d]}" for d in "GMNK"]
    y += ["mapspace:", "  version: 0.4", "  template: uber"]
    y += (["  targets:"] + constraints) if constraints else ["  targets: []"]
    y += ["mapper:", "  version: 0.4", f"  algorithm: {opts.algorithm}", f"  num_threads: {opts.threads}",
          f"  optimization_metrics: [{', '.join(metrics)}]",
          f"  victory_condition: {opts.victory_condition}", f"  timeout: {opts.search_timeout}",
          f"  max_permutations_per_if_visit: {opts.max_permutations_per_if_visit}",
          f"  filter_revisits: {'true' if opts.filter_revisits else 'false'}",
          "  sync_interval: 0", "  log_interval: 0", "  live_status: false", "  diagnostics: false"]
    text = "\n".join(y) + "\n"
    key = {
        "adapter": ADAPTER_VERSION, "timeloop": timeloop_version(),
        "hardware": {"name": hw.name, "unit": dataclasses.asdict(unit),
                     "levels": [dataclasses.asdict(m) for m in hw.memory],
                     "links": {n: dataclasses.asdict(l) for n, l in hw.links.items()}},
        "shape": dims, "padded_shape": dims_pad, "formats": dict(b.fmts), "compute_fmt": fmt,
        "dataflow": df if unit.kind == "systolic" else "native", "homes": dict(home_of),
        "resident_bytes": resident, "options": opts.search_key(), "search_metrics": list(metrics),
    }
    proj = {"A": "GMK", "B": "GKN", "Z": "GMN"}
    pad_scale = {d: math.prod(dims[x] / dims_pad[x] for x in proj[d]) for d in DS}
    if dims_pad != dims:
        notes.append(f"Timeloop problem padded to whole array tiles {dims_pad} (shape {dims}); padding removed "
                     f"from the counts")
    notes.append(f"timeloop: {tc_desc}; levels {[lv.name for lv in levels]}; homes {home_of}")
    return TimeloopSpec(text=text, key=key, levels=levels, word_bits=wb, bits=dict(tl_bits), home_of=home_of,
                        pipelining=pipelining, psum_bits=psum_bits, out_bits=b.bits["Z"],
                        pe_level=pe_level, stationary=stationary, array=array, notes=notes, pad_scale=pad_scale,
                        native=native, cta=cta, output_only=tuple(output_only),
                        active_array_count=math.prod(spread.values()) if unit.split_reduction is False else None)


def _doublings(start: int, extent: int) -> List[int]:
    """start, 2 start, 4 start, ... up to the first value that covers ``extent``."""
    out, v = [start], start
    while v < extent:
        v *= 2
        out.append(v)
    return out


def tensor_core_tiles(op: Op, unit: ComputeUnit, hw: HardwareSpec, probe: TimeloopSpec,
                      top: int) -> List[Tuple[int, int, int, int, int, int]]:
    """CTA tilings ``(S_G, S_M, S_N, M_cta, N_cta, K_t)`` worth giving Timeloop, best first.

    Tiles are the native MMA tile times powers of two (up to the problem size), K tiles likewise;
    each is spread over the units with the fewest padded MACs (wave quantization), kept only if
    its operand tiles, partial sums and per-wave panels fit the levels that must hold them
    (capacity after multiple buffering, in Timeloop words), and ranked by a first-order roofline
    per K tile: MMA cycles vs operand/partial-sum words over each level's bandwidth (the probe
    spec's own numbers). The ``top`` best go to Timeloop, which decides. Empty when the spec has
    no SM-local operand and partial-sum levels (then Timeloop searches freely).
    """
    U = max(int(unit.count), 1)
    roles = sm_local_roles(probe.levels, hw, U)
    if roles is None or U <= 1 or not probe.native:
        return []
    olev, zlev = roles
    sm, sn, sk = probe.native
    M, N, K, G = op.m, op.n, op.k, max(op.count, 1)
    by = {lv.name: lv for lv in probe.levels}
    home = by[HOME]

    def cap(lv: "_Level") -> float:          # staging levels: capacity after multiple buffering
        return lv.attrs["depth"] / lv.attrs["multiple_buffering"]

    def bw(lv: "_Level") -> float:
        return lv.attrs["shared_bandwidth"]

    def sc(lv: "_Level", d: str) -> float:
        return lv.attrs["per_dataspace_bandwidth_consumption_scale"][d]

    chip = [lv for lv in probe.levels if lv.nw_level and lv.instances == 1]
    a_in_z = "A" in zlev.keep           # A staged in the partial-sum level only where the path forces it
    out = []
    for m_cta in _doublings(sm, M):
        for n_cta in _doublings(sn, N):
            if m_cta * n_cta > cap(zlev):
                break
            best_sp = None
            t_m, t_n = math.ceil(M / m_cta), math.ceil(N / n_cta)
            for s_g in range(1, min(G, U) + 1):
                for s_m in range(1, min(t_m, U // s_g) + 1):
                    s_n = min(t_n, U // (s_g * s_m))
                    waves = math.ceil(G / s_g) * math.ceil(t_m / s_m) * math.ceil(t_n / s_n)
                    padded = waves * s_g * s_m * s_n
                    key = (waves, padded, abs(s_m * m_cta - s_n * n_cta))
                    if best_sp is None or key < best_sp[0]:
                        best_sp = (key, (s_g, s_m, s_n))
            s_g, s_m, s_n = best_sp[1]
            for k_t in _doublings(sk, K):
                fa, fb, fz = m_cta * k_t, k_t * n_cta, m_cta * n_cta
                o_words = fa + fb + (fz if olev is zlev else 0)
                z_words = fz + (fa if a_in_z and zlev is not olev else 0)
                if o_words > cap(olev) or (zlev is not olev and z_words > cap(zlev)):
                    continue
                wave = {"A": s_g * s_m * fa, "B": s_g * s_n * fb, "Z": s_g * s_m * s_n * fz}
                if any(sum(wave[d] for d in lv.keep) > cap(lv) for lv in chip if lv.keep):
                    continue
                steps = (math.ceil(G / s_g) * math.ceil(M / (s_m * m_cta)) * math.ceil(N / (s_n * n_cta))
                         * math.ceil(K / k_t))
                comp = fa * n_cta / (sm * sn * sk)
                # per K tile: A and B fill the operand level, A is read once per row slab (held in the
                # MMA rows across N), B once per row slab, partial sums read and written once
                o_t = (2 * fa * sc(olev, "A") + fb * (1 + m_cta // sm) * sc(olev, "B")) / bw(olev)
                z_t = (2 * fa * sc(zlev, "A") if a_in_z else 0.0) / bw(zlev)
                panel = wave["A"] * sc(home, "A") + wave["B"] * sc(home, "B")
                c_t = max([panel / bw(home)] + [(wave["A"] * sc(lv, "A") + wave["B"] * sc(lv, "B")) / bw(lv)
                                                for lv in chip])
                t = steps * max(comp, o_t, z_t if zlev is not olev else 0.0, c_t)
                out.append((t, -fz, -k_t, (s_g, s_m, s_n, m_cta, n_cta, k_t)))
    out.sort()
    return [c for *_, c in out[:top]]


# ======================================================================================
# Running and parsing
# ======================================================================================

_LEVEL_RE = re.compile(r"^=== (\S+) ===\s*$")
_KV_RE = re.compile(r"^(\s+)([^:]+?)\s*:\s*([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)")


def parse_stats(text: str) -> Dict[str, Any]:
    """Parse ``timeloop-mapper.stats.txt``.

    Returns ``{"summary": {"Cycles", "Utilization", "Energy", ...}, "levels": {name: {"level": {...},
    "ds": {"A"|"B"|"Z": {"Scalar reads (per-instance)": ..., ...}}}}}``. Levels Timeloop hides as
    inconsequential (everything bypassed) are absent and count as zero traffic.
    """
    out: Dict[str, Any] = {"levels": {}, "summary": {}}
    level: Optional[str] = None
    ds: Optional[str] = None
    section = ""
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if line.startswith(("Networks", "Operational Intensity Stats")):
            level, section = None, "skip"
            continue
        if line.startswith("Summary Stats"):
            level, section = None, "summary"
            continue
        if section == "summary":
            m = re.match(r"^(Cycles|Utilization|Energy|Computes|GFLOPs \(@1GHz\)):\s*([-+0-9.eE]+)", line)
            if m:
                out["summary"][m.group(1)] = float(m.group(2))
            continue
        if line.startswith("Buffer and Arithmetic Levels"):
            section = "levels"
            continue
        if section != "levels" and section not in ("SPECS", "STATS"):
            continue
        m = _LEVEL_RE.match(line)
        if m:
            level, ds, section = m.group(1), None, "levels"
            out["levels"][level] = {"level": {}, "ds": {}}
            continue
        if level is None:
            continue
        if s in ("SPECS", "STATS"):
            section, ds = s, None
            continue
        m = re.match(r"^    ([A-Za-z_][A-Za-z0-9_]*):\s*$", line)
        if m and section == "STATS":
            ds = m.group(1)
            out["levels"][level]["ds"][ds] = {}
            continue
        m = _KV_RE.match(line)
        if not m:
            continue
        indent, k, v = len(m.group(1)), m.group(2).strip(), float(m.group(3))
        if section == "STATS" and ds is not None and indent >= 8:
            out["levels"][level]["ds"][ds].setdefault(k, v)
        elif indent <= 4 and section == "STATS":
            ds = None
            out["levels"][level]["level"].setdefault(f"stats:{k}", v)
        elif section == "SPECS":
            out["levels"][level]["level"].setdefault(f"specs:{k}", v)
    return out


class TimeloopNoMapping(EvaluationError):
    """timeloop-mapper ended without a valid mapping (the search budget or the mapspace)."""


class TimeloopHostTimeout(TimeoutError):
    """The host hang guard stopped timeloop-mapper. Deliberately not an EvaluationError: no result."""


def _run_timeloop(text: str, opts: TimeloopOptions) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    binary = find_timeloop()
    if binary is None:
        raise EvaluationError("timeloop-mapper not found: set "
                              "NOBLEWOODS_TIMELOOP_BIN")
    work = Path(tempfile.mkdtemp(prefix="nw-timeloop-"))
    keep = opts.keep_workdir
    try:
        (work / "input.yaml").write_text(text)
        env = dict(os.environ, TIMELOOP_HIDE_INCONSEQUENTIAL_STATS="0")
        t0 = time.monotonic()
        proc = subprocess.Popen([str(binary), "input.yaml"], cwd=work, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        # same process group as the caller: a timeout/Ctrl-C that kills the group kills the search too
        try:
            log, _ = proc.communicate(timeout=opts.wall_timeout_s)
        except subprocess.TimeoutExpired as err:
            # Host hang guard. Timeloop's best mapping so far depends on host speed, so none is used.
            proc.send_signal(signal.SIGINT)
            try:
                proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
            raise TimeloopHostTimeout(
                f"Timeloop was stopped by the host hang guard after {opts.wall_timeout_s:g} seconds before its "
                "victory_condition or search_timeout ended the search. A host this slow cannot give a "
                "reproducible mapping, so none is published") from err
        wall = time.monotonic() - t0
        log_s = log.decode(errors="replace") if log else ""
        stats_p = work / "timeloop-mapper.stats.txt"
        if not stats_p.is_file() or "Summary Stats" not in stats_p.read_text():
            keep = True
            (work / "timeloop-mapper.log").write_text(log_s)
            tail = "\n".join(log_s.splitlines()[-12:])
            raise TimeloopNoMapping(f"Timeloop found no valid mapping (exit {proc.returncode}, {wall:.1f} s); input and "
                                    f"log kept in {work}; last output:\n{tail}")
        stats = parse_stats(stats_p.read_text())
        map_p = work / "timeloop-mapper.map.txt"
        stats["mapping"] = map_p.read_text() if map_p.is_file() else ""
        meta = {"wall_s": wall, "timed_out": False, "returncode": proc.returncode}
        if keep:
            meta["workdir"] = str(work)
        return stats, meta
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


# ======================================================================================
# The mapper
# ======================================================================================

@dataclass
class TimeloopMappingResult(MappingResult):
    """MappingResult plus what Timeloop said (raw counts at inner levels, the mapping)."""
    timeloop: Dict[str, Any] = field(default_factory=dict)


class _Cache:
    def __init__(self) -> None:
        self.mem: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        self.lock = threading.Lock()
        self.stats = {"memory_hits": 0, "disk_hits": 0, "runs": 0}


_CACHE = _Cache()


def cache_key(spec: TimeloopSpec) -> str:
    cache_data = json.dumps({"key": spec.key, "input": spec.text}, sort_keys=True, default=str)
    return hashlib.sha256(cache_data.encode()).hexdigest()


def run_cached(spec: TimeloopSpec, opts: TimeloopOptions) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Timeloop stats for ``spec``: memory cache, then disk cache, then a run. Returns (stats, meta, source)."""
    h = cache_key(spec)
    with _CACHE.lock:
        if opts.cache and h in _CACHE.mem:
            _CACHE.stats["memory_hits"] += 1
            s, m = _CACHE.mem[h]
            return s, m, "memory"
    d = Path(opts.cache_dir).expanduser()
    p = d / h[:2] / f"{h}.json"
    if opts.cache and p.is_file():
        try:
            entry = json.loads(p.read_text())
            if entry.get("input") == spec.text:
                with _CACHE.lock:
                    _CACHE.mem[h] = (entry["stats"], entry["meta"])
                    _CACHE.stats["disk_hits"] += 1
                return entry["stats"], entry["meta"], "disk"
        except (OSError, ValueError, KeyError):
            pass
    stats, meta = _run_timeloop(spec.text, opts)
    with _CACHE.lock:
        _CACHE.stats["runs"] += 1
        if opts.cache:
            _CACHE.mem[h] = (stats, meta)
    if opts.cache and not meta.get("timed_out"):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps({"key": spec.key, "input": spec.text, "stats": stats, "meta": meta},
                                      default=str))
            tmp.replace(p)
        except OSError:
            pass
    return stats, meta, "run"


def clear_memory_cache() -> None:
    with _CACHE.lock:
        _CACHE.mem.clear()


_LOOP_RE = re.compile(r"for (?P<dim>\w+) in \[0:(?P<bound>\d+)(?:,\d+)?\)(?P<rest>.*)$")


def folds_from_mapping(mapping: str, pe_level: str) -> int:
    """Temporal loop iterations above ``pe_level`` in a ``timeloop-mapper.map.txt`` (per array)."""
    bounds: List[int] = []
    for line in mapping.splitlines():
        if line.startswith(f"{pe_level} "):
            break
        m = _LOOP_RE.search(line)
        if m and "Spatial" not in m.group("rest"):
            bounds.append(int(m.group("bound")))
    return math.prod(bounds)


def _ds_counts(stats: Mapping[str, Any], level: str, ds: str) -> Dict[str, float]:
    lv = stats["levels"].get(level, {}).get("ds", {}).get(ds, {})
    inst = lv.get("Utilized instances (max)", 1.0) or 1.0

    def g(*names):
        for n in names:
            if n in lv:
                return lv[n]
        return 0.0
    reads = g("Scalar reads (per-instance)")
    fills = g("Scalar fills (per-instance)")
    updates = g("Scalar updates (per-instance)")
    return {"reads": reads * inst, "fills": fills * inst, "updates": updates * inst,
            "per_instance_fills": fills, "per_instance_reads": reads, "instances": inst}


class TimeloopMapper:
    """``timeloop`` mapper (see module docstring). Non-matmul ops go to ``analytic``."""
    name = "timeloop"

    def __init__(self, **options: Any) -> None:
        self.opts = TimeloopOptions.from_mapper_options(**options)
        passthrough = {k: v for k, v in options.items() if not k.startswith("timeloop_")}
        self._fallback = make_mapper("analytic", **passthrough)

    # -- public -------------------------------------------------------------------------
    def map(self, op: Op, unit: ComputeUnit, hw: HardwareSpec,
            home_levels: Dict[str, MemoryLevel]) -> MappingResult:
        if op.kind != "matmul" or unit.kind not in MATRIX_KINDS:
            return self._fallback.map(op, unit, hw, home_levels)
        if not (op.m and op.n and op.k):
            res = self._fallback.map(op, unit, hw, home_levels)
            res.notes.append("matmul has no GEMM shape (m,n,k): Timeloop not run, analytic used")
            return res
        b = bind_operands(op)
        if self.opts.mapspace == "search" and unit.kind == "systolic":
            # free the dataflow: map under each of the three and keep the fastest (then least traffic)
            best = None
            for df in SYSTOLIC_DATAFLOWS:
                u = dataclasses.replace(unit, dataflow=df)
                spec = build_timeloop_inputs(op, u, hw, home_levels, self.opts, b)
                stats, meta, source = run_cached(spec, self.opts)
                res = self._result(op, u, hw, home_levels, b, spec, stats, meta, source)
                rank = (res.cycles, sum(t.bytes for per in res.accesses.values() for t in per.values()))
                if best is None or rank < best[0]:
                    best = (rank, df, res)
            _, df, res = best
            res.notes.append(f"mapspace=search: best of {list(SYSTOLIC_DATAFLOWS)} is {df} "
                             f"(the unit declares {unit.dataflow})")
            return res
        spec = build_timeloop_inputs(op, unit, hw, home_levels, self.opts, b)
        if unit.kind == "tensor_core":
            tiles = tensor_core_tiles(op, unit, hw, spec, int(self.opts.tensor_core_tilings))
            if tiles:
                return self._best_tiling(op, unit, hw, home_levels, b, tiles)
        return self._free_search(op, unit, hw, home_levels, b, spec)

    # -- internals ----------------------------------------------------------------------
    def _best_tiling(self, op, unit, hw, home_levels, b: _Binding, tiles):
        """Timeloop on each screened CTA tiling; the fastest (then least traffic) is kept."""
        best, tried = None, []
        for cta in tiles:
            spec = build_timeloop_inputs(op, unit, hw, home_levels, self.opts, b, cta=cta)
            try:
                stats, meta, source = run_cached(spec, self.opts)
            except TimeloopNoMapping:
                tried.append(f"{cta}: no valid mapping")
                continue
            res = self._result(op, unit, hw, home_levels, b, spec, stats, meta, source)
            rank = (res.cycles, sum(t.bytes for per in res.accesses.values() for t in per.values()))
            tried.append(f"{cta}: {res.cycles:.6g} cycles")
            if best is None or rank < best[0]:
                best = (rank, cta, res)
        if best is None:
            raise EvaluationError(f"Timeloop found no valid mapping for any of the {len(tiles)} CTA tilings of "
                                  f"{op.name!r} on {unit.name!r}: {tried}")
        _, cta, res = best
        res.notes.append(f"CTA tilings tried (S_G, S_M, S_N, M, N, K): {'; '.join(tried)}; kept {cta}")
        res.timeloop["cta"] = cta
        return res

    def _free_search(self, op, unit, hw, home_levels, b: _Binding, spec: TimeloopSpec):
        """Timeloop's own search; a search that finds no valid mapping is retried with the larger
        invalid-mapping timeouts of the budget (escalate_search_timeout), in order."""
        opts = self.opts
        larger = tuple(int(t) for t in self.opts.escalate_search_timeout if int(t) > int(self.opts.search_timeout))
        for timeout in (None,) + larger:
            if timeout is not None:
                opts = dataclasses.replace(self.opts, search_timeout=timeout)
                spec = build_timeloop_inputs(op, unit, hw, home_levels, opts, b)
            try:
                stats, meta, source = run_cached(spec, opts)
            except TimeloopNoMapping:
                if timeout == (larger or (None,))[-1]:
                    raise
                continue
            res = self._result(op, unit, hw, home_levels, b, spec, stats, meta, source)
            if timeout is not None:
                res.notes.append(f"no valid mapping at search_timeout {self.opts.search_timeout}: escalated to "
                                 f"{timeout} (budget escalate_search_timeout)")
                res.timeloop["search_timeout"] = timeout
            return res
        raise TimeloopNoMapping(f"Timeloop found no valid mapping for {op.name!r} on {unit.name!r}")
    def _result(self, op, unit, hw, home_levels, b: _Binding, spec: TimeloopSpec, stats, meta, source):
        notes = list(spec.notes)
        n = _shape_note(op)
        if n:
            notes.append(n)
        levels = stats["levels"]
        tl_cycles = float(stats["summary"].get("Cycles", 0.0))
        if tl_cycles <= 0:
            raise EvaluationError(f"Timeloop returned no cycles for {op.name!r}")
        mac_level = next((ln for ln in levels if ln.endswith("_mac")), None)
        stream_cycles = levels.get(mac_level, {}).get("level", {}).get("stats:Cycles", tl_cycles)
        # The array's own time, as if every memory level and link were infinitely fast: the slowest
        # level inside the unit (MACs, the PE level's weight intake, the fan-out steps), before the
        # fill/drain post-processing. The evaluator compares it with its per-level transfer terms to
        # say what bounds the kernel (MappingResult.compute_cycles).
        nw = {lv.name for lv in spec.levels if lv.nw_level} | {HOME}
        tl_compute = max([stream_cycles] + [lv["level"].get("stats:Cycles", 0.0) for ln, lv in levels.items()
                                            if ln not in nw])
        folds = 0.0

        def post(tl: float) -> float:
            """Timeloop's throughput cycles plus what it does not model (fill/drain, serialized loads)."""
            if not (unit.kind == "systolic" and spec.pe_level):
                return tl
            R = spec.array[0]
            fill = unit.fill_drain_cycles(op.compute_fmt)
            rows_pc = unit.weight_load_rows_per_cycle
            # stationary load (WS/IS: ceil(R / rows per cycle)) or output drain (OS: R) per fold
            load = math.ceil(R / rows_pc) if (rows_pc and spec.stationary != "Z") else R
            if spec.pipelining == "none":       # per fold: stream + fill/drain + load, serialized
                return max(tl, stream_cycles + folds * (fill + load))
            if spec.pipelining == "double_buffered":   # per fold: stream + fill/drain, load hidden
                return max(tl, stream_cycles + folds * fill)
            drain = folds * load if spec.stationary == "Z" else 0.0   # WS/IS load is inside Timeloop
            return max(tl, drain) + fill        # pipelined: per fold max(stream, load), one fill/drain

        if unit.kind == "systolic" and spec.pe_level:
            # Folds per array = temporal iterations above the PE level in Timeloop's mapping (exact:
            # the problem is perfectly factorized). Each fold places a new stationary tile.
            folds = float(folds_from_mapping(stats.get("mapping", ""), spec.pe_level))
        ideal = ideal_matrix_cycles(op, unit)
        # A masked GEMM (causal attention stated as its full tile range) computes only computed_fraction
        # of the problem Timeloop maps: the skipped tiles take no cycles and load no stationary tile.
        share = computed_fraction(op) or 1.0
        ingress_cycles = operand_ingress_cycles(op, unit, notes)
        cycles = max(post(tl_cycles) * share, ideal, ingress_cycles)
        compute_cycles = min(max(post(tl_compute) * share, ideal, ingress_cycles), cycles)
        # stationary tile loads (WS/IS): one per fold per array, at weight_load_pj_per_pe per PE per shift
        active_arrays = spec.active_array_count or max(int(unit.count), 1)
        missing_energy = []
        load_pj = (weight_load_pj(unit, op.compute_fmt, folds * active_arrays * share, notes, missing_energy)
                   if unit.kind == "systolic" and spec.stationary in ("A", "B") else float())

        # which Timeloop level set the cycle count
        bound, worst = "compute", stream_cycles
        for lname, lv in levels.items():
            lc = lv["level"].get("stats:Cycles", 0.0)
            if lname != mac_level and lc > worst * (1 + 1e-9):
                worst, bound = lc, lname
        if bound == HOME:
            slow = {d: _ds_counts(stats, HOME, d) for d in DS}
            bound = f"home ({', '.join(sorted({spec.home_of[d] for d in DS if slow[d]['reads'] + slow[d]['updates']}))})"

        # accesses in bytes at Noble Woods levels
        acc: Dict[str, Dict[str, LevelTraffic]] = {}
        shape_bytes = {d: e * b.bits[d] / 8.0 for d, e in _role_elems(op).items()}
        # A masked GEMM: the skipped tiles move no data either. An operand stated at its full size
        # (s above the mask: causal Q, K, V) keeps its compulsory bytes at home and loses the masked
        # share of its re-reads; one stated at the mask's size (the triangle of scores) is already
        # scaled by s. sqrt(mask) separates the two (between mask and 1).
        mask = computed_fraction(op)
        raw_levels: Dict[str, Dict[str, Dict[str, float]]] = {}
        for lv in spec.levels + [_Level(name=mac_level or "", nw_level=None, instances=0, mesh_x=0, attrs={})]:
            for d in DS:
                c = _ds_counts(stats, lv.name, d)
                if c["reads"] or c["fills"] or c["updates"]:
                    raw_levels.setdefault(lv.name, {})[d] = {k: c[k] for k in ("reads", "fills", "updates")}
                if lv.name == HOME:
                    target = spec.home_of[d]
                elif lv.nw_level:
                    target = lv.nw_level
                else:
                    continue
                if not b.roles[d]:
                    continue
                ps = spec.pad_scale.get(d, 1.0)
                if d == "Z" and lv.name in spec.output_only:
                    # only final outputs may pass: each element written once, read once toward home
                    elems = _role_elems(op)["Z"]
                    moved = (c["fills"] + c["updates"]) * ps
                    if c["fills"] or moved > elems + 1e-9 or c["reads"] * ps > elems + 1e-9:
                        raise EvaluationError(f"{op.name!r}: Timeloop placed partial sums at {target!r}, "
                                              "which excludes 'psum' in MemoryLevel.holds")
                    rd = c["reads"] * ps * spec.out_bits / 8.0
                    wr = moved * spec.out_bits / 8.0
                elif d == "Z":
                    # partial sums move at psum width; at home the last update of each element is
                    # the final output, written in the output tensor's format
                    final = min(c["updates"] * ps, _role_elems(op)["Z"]) if lv.name == HOME else 0.0
                    partial_writes = (c["fills"] + c["updates"]) * ps - final
                    if lv.name == HOME and (c["reads"] or partial_writes > 1e-9):
                        home = next(m for m in hw.memory if m.name == target)
                        if home.holds and "psum" not in home.holds:
                            raise EvaluationError(f"{op.name!r}: Timeloop placed partial sums at {target!r}, "
                                                  "which excludes 'psum' in MemoryLevel.holds")
                    rd = c["reads"] * ps * spec.psum_bits / 8.0
                    wr = (final * spec.out_bits + partial_writes * spec.psum_bits) / 8.0
                else:
                    rd = c["reads"] * ps * b.bits[d] / 8.0
                    wr = (c["fills"] + c["updates"]) * ps * b.bits[d] / 8.0
                if rd == 0 and wr == 0:
                    continue
                total_decl = sum(x for _, x in b.roles[d])
                s = (total_decl / shape_bytes[d]) if shape_bytes[d] > 0 else 1.0
                full_size = mask is not None and s > math.sqrt(mask)
                for tname, decl in b.roles[d]:
                    share = decl / total_decl if total_decl > 0 else 1.0 / len(b.roles[d])
                    slot = acc.setdefault(target, {}).setdefault(tname, LevelTraffic())
                    # traffic at a level the tensor's home is staged through (hardware path)
                    slot.staged = slot.staged or (lv.name != HOME and target in
                                                  (home_levels[tname].staged_through or ()))
                    rb, wb = rd * s * share, wr * s * share
                    if full_size and lv.name == HOME:          # compulsory bytes stay, re-reads shrink
                        rb = min(rb, decl) + max(rb - decl, float()) * mask
                        wb = min(wb, decl) + max(wb - decl, float()) * mask
                    elif full_size:
                        rb, wb = rb * mask, wb * mask
                    if lv.name == HOME and tname in b.moved_elsewhere:   # the gather holds the compulsory read
                        rb = max(rb - b.moved_elsewhere[tname], float())
                    slot.read_bytes += rb
                    slot.write_bytes += wb
        for d in DS:
            if b.roles[d] and shape_bytes[d] > 0:
                s = sum(x for _, x in b.roles[d]) / shape_bytes[d]
                if abs(s - 1.0) > 0.01:
                    notes.append(f"operand {d}: declared bytes are {s:.4g}x the GEMM-shape size; Timeloop counts "
                                 f"scaled by that factor")
        for a in op.accesses:
            if a.tensor.name in b.passthrough:
                lvl = home_levels[a.tensor.name].name
                slot = acc.setdefault(lvl, {}).setdefault(a.tensor.name, LevelTraffic())
                slot.read_bytes += a.read_bytes
                slot.write_bytes += a.write_bytes
        for tname, rb in b.z_initial_reads.items():
            slot = acc.setdefault(home_levels[tname].name, {}).setdefault(tname, LevelTraffic())
            slot.read_bytes += rb
        util = ideal / cycles if cycles else 0.0
        notes.append(f"timeloop: {tl_cycles:.6g} cycles, bound by {bound}; {stream_cycles:.6g} compute cycles; "
                     f"{folds:.6g} folds per array, fold_pipelining={spec.pipelining}; from {source}")
        tl_util = stats["summary"].get("Utilization")
        edges = None
        if unit.kind == "systolic" and spec.pe_level:
            count = (1 if spec.pipelining == "pipelined" else folds) * share
            edges = (count * unit.fill_drain_cycles(op.compute_fmt), count, unit.array_edge_basis)
        return TimeloopMappingResult(
            pipeline_edges=edges,
            cycles=cycles, stall_cycles=max(0.0, cycles - ideal), utilization=util, accesses=acc, notes=notes,
            includes_memory_time=True, extra_energy_pj=load_pj, compute_cycles=compute_cycles,
            missing_energy=tuple(missing_energy),
            # Timeloop counted every staging level (MemoryLevel.staged_through is a forced keep there)
            includes_staging=True,
            validation=UNVALIDATED,
            model=(f"Timeloop {timeloop_version()} on the translated spec; "
                   f"{unit.dataflow if unit.kind == 'systolic' else 'native'} dataflow, "
                   f"fold_pipelining={spec.pipelining}; checked against the analytic fold formula, "
                   f"not against measurement"),
            timeloop={"cycles": tl_cycles, "compute_cycles": stream_cycles, "bound": bound,
                      "folds_per_array": folds, "fold_pipelining": spec.pipelining,
                      "timeloop_utilization": None if tl_util is None else tl_util / 100.0,
                      "levels": raw_levels, "mapping": stats.get("mapping", ""), "source": source,
                      "wall_s": meta.get("wall_s"), "timed_out": meta.get("timed_out", False),
                      "version": timeloop_version(), "options": self.opts.search_key()})


register_mapper("timeloop", TimeloopMapper, available=timeloop_available)
