"""Evaluate a Workload on a HardwareSpec: residency -> mapping -> pricing -> schedule -> thermal -> Report.

Evaluation contract:

* Meaning comes only from ``Tensor.cls``, ``Tensor.transient``, ``Op.kind``, ``Op.phase``,
  ``Op.fusion_kind`` and ``Op.deps``. Op and model names are never inspected.
* Every number used comes from the ``HardwareSpec`` (and so from a preset YAML with
  ``source:``). The only Python defaults are evaluator *policies*, all exposed as
  keyword options and recorded in ``Report.options``.
* Nothing falls back silently: a tensor that fits no level, an op no unit can run,
  or a format a unit has no rate for raises ``EvaluationError``; softer gaps
  (missing energy, inferred collective group size) are listed in ``Report.warnings``.

Pipeline
--------
1. **Residency.** Each tensor is placed in the nearest memory level with remaining
   per-chip capacity, in priority order (default: recurrent_state, kv_cache,
   activation, then everything else by traffic per resident byte). Transient tensors
   that live entirely inside a fused group take no capacity and are charged at the
   nearest level.
2. **Mapping** (pluggable, see :class:`Mapper`). A mapper turns one op on one compute
   unit into cycles, stall cycles, utilization and *access counts per level per
   tensor*. Mappers count; the evaluator prices. Built in: ``ideal`` (peak rate),
   ``analytic`` (systolic tile quantization + fill/drain + weight load per dataflow;
   tensor-core MMA-tile and wave quantization), ``calibrated`` (fraction of the
   ideal roofline fitted by :mod:`vlsr.calibrate`). Register more with
   :func:`register_mapper` (e.g. SCALE-Sim, Timeloop).
3. **Pricing.** Each access is charged to the level it is counted at (array
   energy) plus the link that level is reached through (link energy). Kernel time is
   ``max(compute, each level's bytes/bandwidth, each link's bytes/bandwidth)``
   (``overlap=False``: compute + the sum of transfers). Collectives use
   ``system.interconnect`` with alpha-beta formulas per topology.
4. **Fusion.** Ops sharing ``fusion_group`` whose declared kind is in ``hw.fusion.patterns``
   are costed as one kernel (summed compute per unit, shared memory traffic).
5. **Schedule.** Kernels are list-scheduled in dependency order (``Op.deps`` or list
   order) on their units; units listed in each other's ``concurrent_with`` overlap,
   others serialize. Step time is the makespan.
6. **Energy and thermal.** Compute + memory + links + interconnect + leakage x time.
   The thermal backend is ``thermal.model`` (or ``backends={'thermal': ...}``):
   ``hotspot`` = HotSpot 7.0 junction temperatures of ``package.thermal_stack`` under
   ``package.cooler`` against ``thermal.tj_max_c``, with every unit's whole power placed
   on the stack by ``meta.thermal_attribution.power_keys``; ``w_per_mm2`` (the default
   when no model is stated) = the first-order rule: power density from compute, on-die
   and 3D-stacked memory and ``link_die_fraction`` of link/interconnect energy against
   ``package.area_mm2`` and ``thermal.max_w_per_mm2``. Policy ``throttle`` scales clock
   and every bandwidth by one factor until the limit is met; ``reject`` marks the report
   infeasible; ``ignore`` reports only. ``Report.thermal_detail`` has the backend's account.

Conventions the builders must follow (documented here because the IR leaves them open):

* ``Workload`` is the per-chip program (workloads.builders): its ops are one chip's share,
  ``Workload.batch`` is one data-parallel replica's batch, and ``Workload.tokens_per_step``
  is SYSTEM-wide (summed over the dp replicas, ir.py), so tokens/s = tokens_per_step /
  step time with no further x dp. (A pre-contract builder's
  ``wl.meta['tokens_per_step_system']`` wins, with a warning, when it differs.) Chips
  running the program: ``wl.meta['chips']`` or the
  parallelism in ``wl.meta['parallelism']`` / ``wl.meta['scenario']['parallelism']``
  (tp*pp*dp, ir.Parallelism.chips: ep shards experts over the tp x dp devices, not an extra axis),
  default 1. System energy = chips x per-chip energy.
* ``Op.collective_bytes`` is the per-participant buffer size in nccl-tests' convention (ir.py):
  all_reduce = the buffer, all_gather = the output (gathered) buffer, reduce_scatter = the input
  buffer, all_to_all = the send buffer, p2p = the message. The collective backend turns it into
  time and bytes on the wire for the system's topology (on a ring, an all_reduce participant
  sends 2(p-1)/p of the buffer). The group size comes from ``wl.meta['collectives'][op.name]['group_size']`` (its
  ``payload_bytes`` is cross-checked against collective_bytes), else it is inferred from the
  parallelism with a warning.
* ``Op.vector_ops`` are per-step totals by class, like ``flops``.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import deepcopy
from types import SimpleNamespace
from weakref import ref
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, cast

from vlsr import physical_placement
from vlsr.clock_domains import (ASYNC_FIFO, FIFOFlow, fifo_stream_times, installed_crossing, power_basis, service_basis,
                                      pipelined_stream_charge, record_nominal_terms, record_series_consumer,
                                      COMPONENT_PREFIX, bridge_clock_factor, bridge_component, charges as clock_charges,
                                      clock_side, clocked_memory_port, compute_handoff, handoffs as memory_handoffs,
                                      isolate_mapped_reports, kernel_handoffs, memory_handoff_service, report_domain_crossings, report_domains,
                                      stitch_fifo_times, vector_handoffs)
from vlsr.fixed_plan import (UNCHANGED_RATE, EvaluationPlan, OperatingPoint, PlanUse, ReplayUnavailable, array_service_multiplier,
                                  check_capacity, check_layout,
                                  check_read_windows, fixed_evaluation, isolated_diagnostic, product_repricing)
from vlsr.marginal_cache import active_cache, kernel_signature, numeric, varies
from vlsr.marginal_kernels import collective_only, reprice_kernels, reusable, reuse_kernels
from vlsr.marginal_trace import continuous_gt, kernel_label, labelled, maximum, preserve, total, tracing, unsupported
from vlsr.ir import FORMAT_BITS, Op, Parallelism, Tensor, Workload
from vlsr.vector import has_scaled_cast
from vlsr.cache_traffic import CacheWindow
from vlsr.hardware_coverage import (
    board_cap_basis_line, has_component_leakage, power_coverage_lines, reserves_scratch, unchecked_board_cap,
)
from vlsr.mapped_timing import DependencyPhase, boundary_timing, compile_boundaries
from vlsr.memory_completion import MemoryPath, completion, completion_sides, memory_paths, record_sides
from vlsr.memory_pricing import memory_pricing_scope, prepare_compiled_routes
from vlsr.analytical_attention import TilePhase, query_tile, tile_phase, tile_timing
from vlsr.dram_energy import partial_refresh_w
from vlsr.dram_timing import (
    DirectionBytes, addressed_pages, controller_energy_pj, gather_extent, gather_read_allocations,
    independent_wire_bytes, is_dram_attachment, logical_access_bytes, memory_access_directions,
    packet_header_bytes, request_packet_energy_gaps, request_packet_gaps, request_link_bytes, request_route_links,
    stream_activation_count,
)
from vlsr.mappers.base import (TilePlan, WorkspaceBudget, computed_fraction, indexed_read_issue_seconds,
                                    indexed_read_transactions, issue_rate, selected_mapper_name,
                                    shared_region_wave_sum, wave_peak_sum, weight_load_writes)
from vlsr.mappers.native_plan_cache import native_plans
from vlsr.mappers.base import hop_payload, serial_link_traffic, staged_sector_bytes, transfer_pricing_scope
from vlsr.mappers.base import access_efficiency as _access_eff  # noqa: E402
from vlsr.mappers import (MATRIX_KINDS, VECTOR_KINDS, CapacityError, EvaluationError, LevelTraffic, Mapper,
                                FLOPS_PER_ELEMENT_OP, class_value, link_path, transfer_times, vector_cycles, vector_energy_j,
                                MappingResult, available_mappers, declared_traffic, ideal_cycles,
                                level_bandwidth, level_by_name as _level, level_capacity, macs_of, make_mapper,
                                register_mapper, transfer_times as _transfer_times)
from vlsr.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, parse_bandwidth, parse_bytes
from vlsr.backends import (DiePowerSource, SLOTS, VectorCost, declares_hotspot, describe as _describe, physical_thermal,
                           resolve_backends)
from vlsr.backends.builtin import (
    PACKAGE_STATIC, Fields, Roofline, alpha_beta, default_dims, ring_sent_bytes,  # noqa: F401
)
from vlsr.stacks import (StackProfile, calls_of, for_op as _stack_for_op, load_stack, op_keys,  # noqa: E402,F401
                               qualified_keys, scaled as _stack_scaled)

from vlsr.mappers import CALIBRATED, UNVALIDATED, VALIDATED  # noqa: E402

if TYPE_CHECKING:
    from vlsr.cache_traffic import CacheWindow
    from vlsr.wafer import MappedStitchPhase, StitchPacket, StitchTransfer

# Residency policy (a policy, not a measured constant): per-sequence state first (recurrent state,
# KV cache, activations), then everything else by traffic per resident byte. Stated in every
# report (model_status.residency); override with priority=(classes...).
DEFAULT_PRIORITY: Tuple[str, ...] = ("recurrent_state", "kv_cache", "activation")
DEFAULT_INCLUDE_LATENCY = True

# Unit conversions (exact).
PJ = 1e-12            # J per pJ
NS = 1e-9             # s per ns
US = 1e-6             # s per us
HZ_PER_GHZ = 1e9
GBS = 1e9              # B/s per GB/s
BITS_PER_BYTE = 8

# Numerical-method parameters (not hardware or workload constants).
_REL_TOL = 1e-9       # float slack when comparing bytes with capacity and density with the cap
_DEFAULT_SENSITIVITY_REL = 0.5  # Symmetric half-value perturbation for declared defaults.
_BISECT_ITERS = 80    # throttle-factor bisection: resolution 2**-80

ON_DIE_LOCATIONS = ("on_die", "stacked_3d")
ON_STACK_LINK_KINDS = ("wire_2d", "hybrid_bond_3d", "microbump_3d", "noc")   # both ends on the compute die stack
INTERCONNECT = "interconnect"



# ======================================================================================
# Unit selection
# ======================================================================================

def _executes(u: ComputeUnit) -> Tuple[str, ...]:
    if u.executes:
        return tuple(u.executes)
    if u.kind in MATRIX_KINDS:
        return ("matmul",)
    return ("vector", "gather")


def _indexed_read(op: Op) -> bool:
    return op.kind == "gather" and not (op.flops or op.vector_ops)


def _unit_accepts(unit: ComputeUnit, op: Op) -> bool:
    roles = _executes(unit)
    return _indexed_read(op) or op.kind in roles or (op.kind == "gather" and "vector" in roles)


def _multiplies_in(unit: ComputeUnit, fmt: str) -> bool:
    """Whether a unit that takes matmuls runs them in ``fmt``. A vector unit that states no MAC rate takes any format."""
    rates = {*unit.macs_per_pe_per_cycle, *unit.macs_per_s}
    return fmt in rates or (unit.kind not in MATRIX_KINDS and not rates)


_VECTOR_LOWERABLE_FMTS = frozenset({"fp32", "bf16", "fp16"})


def _lower_padded_matmul_to_vector(
    hw: HardwareSpec,
    op: Op,
    matrix_unit: ComputeUnit,
    res: MappingResult,
    home_levels: Mapping[str, MemoryLevel],
    *,
    memory_backend: Any = None,
    staging: bool = True,
) -> Optional[Tuple[ComputeUnit, MappingResult]]:
    """Lower a severely tile-padded matmul to a vector/SIMT unit when that speeds up end-to-end time.

    Mirrors cuBLAS/XLA/ROCm lowering of tiny or skinny GEMMs (e.g. 1x3 attention residuals, small
    routers, SSM state updates) to vector FMA lanes instead of paying 100x-40,000x MMA/MXU tile
    padding. Only triggers when:
      1. The matrix unit is heavily padded (utilization < 0.25) on an analytic/non-pinned mapping.
      2. A clocked vector unit on the chip natively executes FMA in ``op.compute_fmt`` (explicitly
         listed for non-FP16/BF16/FP32 formats) and preserves energy pricing.
      3. End-to-end op time ``max(compute, memory)`` improves by at least 5% — so memory-bound
         decode GEMVs stay on the lower-energy matrix unit.
    """
    if (op.kind != "matmul" or matrix_unit.kind not in MATRIX_KINDS
            or not (op.m and op.n and op.k) or len(matrix_unit.shape) < 2
            or res.plan is not None or res.includes_memory_time
            or res.utilization >= 0.1 or res.cycles <= 0):
        return None
    tile_m, tile_n = int(matrix_unit.shape[0]), int(matrix_unit.shape[1])
    # Only lower sub-tile matmuls that underfill BOTH output dimensions of one MMA/MXU tile
    # (e.g. 1x3 attention residuals, tiny routers, SSM state updates), not normal m=1 decode GEMVs.
    if op.m >= tile_m or op.n >= tile_n or (op.m * op.n) >= 0.1 * tile_m * tile_n:
        return None
    fmt = op.compute_fmt
    matrix_priced = matrix_unit.energy_pj_per_mac.get(fmt) is not None
    t_matrix = res.cycles / matrix_unit.timing_units_per_s
    base_acc = declared_traffic(op, home_levels, hw)
    staged_acc = with_staging(hw, base_acc) if staging else base_acc
    try:
        t_mem = max(transfer_times(hw, staged_acc, 1.0, memory_backend=memory_backend).values(), default=0.0)
    except EvaluationError:
        t_mem = 0.0
    t_matrix_eff = max(t_matrix, t_mem)
    best: Optional[Tuple[float, ComputeUnit, float, Dict[str, float]]] = None
    for v in hw.compute:
        if v.kind != "vector" or v.direct_rate or v.vector_instructions:
            continue
        if fmt in _VECTOR_LOWERABLE_FMTS:
            rate = issue_rate(v, "fma", fmt)
        elif f"fma:{fmt}" in v.vector_rates or fmt in v.macs_per_pe_per_cycle:
            rate = issue_rate(v, "fma", fmt)
        else:
            rate = None
        if not rate or rate <= 0:
            continue
        if matrix_priced and (class_value(v.energy_pj_per_vector_op, "fma", fmt) is None and v.energy_pj_per_flop is None):
            continue
        vec_cyc, vec_by_class = vector_cycles(op, v)
        t_vec = vec_cyc / v.timing_units_per_s
        t_vec_eff = max(t_vec, t_mem)
        if t_vec < t_matrix and t_vec_eff < 0.5 * t_matrix_eff:
            if best is None or t_vec < best[0]:
                best = (t_vec, v, vec_cyc, vec_by_class)
    if best is None:
        return None
    _, vec_unit, vec_cyc, vec_by_class = best
    pad = 1.0 / max(res.utilization, 1e-12)
    note = (f"lowered skinny {op.m}x{op.n}x{op.k} {fmt} matmul from {matrix_unit.name} "
            f"({pad:.1f}x tile padding) to {vec_unit.name} FMA lanes")
    lowered = MappingResult(
        cycles=vec_cyc,
        utilization=1.0,
        accesses=base_acc,
        cycles_by_class=vec_by_class,
        notes=[*res.notes, note],
        validation=res.validation,
        model=f"vector FMA fallback (avoided {pad:.0f}x {matrix_unit.name} tile padding)",
    )
    return vec_unit, lowered


def _concurrent(hw: HardwareSpec, a: str, b: str) -> bool:
    if a == b:
        return False
    ua = next((u for u in hw.compute if u.name == a), None)
    ub = next((u for u in hw.compute if u.name == b), None)
    return bool((ua and b in ua.concurrent_with) or (ub and a in ub.concurrent_with))


def _directional_casts(op: Op, unit: ComputeUnit) -> Optional[Dict[str, float]]:
    """Measured cast opcodes per conversion on a class-rate bank without a generic convert rate.

    The complete recipe, including the FP32 multiply of a scaled conversion, must be
    characterized on the bank. Otherwise the bank has no directional lowering.
    """
    from vlsr.vector import directional_cast_work, has_directional_cast_rates

    if (issue_rate(unit, "convert", op.compute_fmt) or 0) > 0 or not has_directional_cast_rates(unit):
        return None
    recipe = directional_cast_work(op, unit)
    if all((issue_rate(unit, opcode, op.compute_fmt) or 0) > 0 for opcode in recipe):
        return recipe
    return None


def _vector_class_mix(op: Op, unit: ComputeUnit, kind: str) -> Dict[str, float]:
    if kind == "convert" and not unit.vector_instructions and (casts := _directional_casts(op, unit)):
        return casts
    if kind != "convert" or not has_scaled_cast(op):
        return {kind: 1.0}
    from vlsr.vector import instructions

    # A class-rate bank prices each cast and multiply in a scaled conversion.
    mix: Dict[str, float] = {}
    for opcode, count in instructions(op, unit, kind).items():
        cls = "mul" if opcode == "mul" else "convert"
        mix[cls] = mix.get(cls, 0.0) + count
    return mix


def _vector_class_work(op: Op, unit: ComputeUnit) -> Dict[str, float]:
    counts: Dict[str, float] = {}
    for kind, count in op.vector_ops.items():
        for cls, multiplier in _vector_class_mix(op, unit, kind).items():
            counts[cls] = counts.get(cls, 0.0) + count * multiplier
    return counts


def select_unit(hw: HardwareSpec, op: Op, fmt_fallback: Mapping[str, str],
                unit_for: Mapping[str, str], home_levels: Optional[Mapping[str, MemoryLevel]] = None,
                *, staging: bool = True) -> Tuple[Optional[ComputeUnit], Op, List[str]]:
    """Pick the unit for ``op``; returns (unit, op with effective compute_fmt, notes)."""
    notes: List[str] = []
    units = [hw.unit(unit_for[op.kind])] if op.kind in unit_for else hw.compute
    cands = [u for u in units if _unit_accepts(u, op)]
    if op.kind == "gather" and home_levels is not None:
        owned = {}
        for access in op.accesses:
            if not (access.read_bytes or access.write_bytes):
                continue
            home = home_levels[access.tensor.name]
            for tier in (home, *(_level(hw, name) for name in (home.staged_through or ()) if staging)):
                if tier.owner is not None:
                    owned[tier.name] = tier.owner
        if owned and cands:
            reachable = [u for u in cands if all(owner == u.name for owner in owned.values())]
            if not reachable:
                routes = ", ".join(f"hardware.memory.{name}.owner={owner!r}" for name, owner in owned.items())
                raise EvaluationError(f"gather {op.name!r}: no declared delivery route from {routes} "
                                      f"to candidate compute units {[u.name for u in cands]}")
            cands = reachable
    if op.kind == "gather":
        # Existing descriptions can identify a preferred reader for shared memory.
        cands.sort(key=lambda u: "gather" not in _executes(u))
    if not cands:
        raise EvaluationError(
            f"no compute unit on {hw.name!r} executes {op.kind!r} ops (needed by op {op.name!r}); "
            f"units: {[(u.name, u.kind, list(_executes(u))) for u in hw.compute]}")
    if op.kind != "matmul":
        scaled_cast = has_scaled_cast(op)
        if op.vector_dependency or scaled_cast:
            cands = [unit for unit in cands if not unit.direct_rate]
            if not cands:
                raise EvaluationError(f"operation {op.name!r}: dependent issue latency needs a clocked compute unit")
        if op.flops and not op.vector_ops:
            capable = [unit for unit in cands if unit.flops_per_s or unit.flops_per_cycle]
            if not capable:
                raise EvaluationError(f"op {op.name!r} needs untyped FLOPs; state flops_per_s or flops_per_cycle "
                                      f"on a unit that executes {op.kind!r}")
            return capable[0], op, notes
        if scaled_cast or (op.vector_ops and any(unit.exact_vector_instructions for unit in cands)):
            from vlsr.vector import dependency_cycles, expand

            failures = []
            class_rate_units = []
            for unit in cands:
                if unit.vector_instructions:
                    try:
                        expand(op, unit)
                        dependency_cycles(op, unit, op.vector_dependency)
                    except EvaluationError as exc:
                        failures.append(exc)
                        continue
                    return unit, op, notes
                if scaled_cast:
                    missing = next((kind for kind in _vector_class_mix(op, unit, "convert")
                                    if not (issue_rate(unit, kind, op.compute_fmt) or 0) > 0), None)
                    if missing is not None:
                        failures.append(EvaluationError(
                            f"op {op.name!r} needs {missing!r} element-ops at {op.compute_fmt}. "
                            f"The scaled conversion needs one clocked bank for its complete recipe, "
                            f"but unit {unit.name!r} has no positive {missing!r} rate at {op.compute_fmt}"))
                        continue
                if all((issue_rate(unit, kind, op.compute_fmt) or 0) > 0
                       for kind, count in _vector_class_work(op, unit).items() if count > 0):
                    return unit, op, notes
                class_rate_units.append(unit)
            if class_rate_units:
                return class_rate_units[0], op, notes
            raise failures[0]
        return cands[0], op, notes
    fmt = op.compute_fmt
    for u in cands:
        if _multiplies_in(u, fmt):
            return u, op, notes
    for u in cands:                       # a matrix unit that emulates the format (ComputeUnit.emulates)
        em = (u.emulates or {}).get(fmt) if u.kind in MATRIX_KINDS else None
        if em:
            notes.append(f"compute format {fmt} emulated on {u.name} as {em['passes']} x {em['via']} passes"
                         + (f" plus {dict(em['vector_ops_per_mac'])} element-ops per MAC"
                            if em.get("vector_ops_per_mac") else ""))
            return u, dataclasses.replace(op, compute_fmt=em["via"], flops=op.flops * em["passes"]), notes
    if fmt in fmt_fallback:
        new = fmt_fallback[fmt]
        for u in cands:
            if _multiplies_in(u, new):
                notes.append(f"compute format {fmt} run as {new} (fmt_fallback)")
                return u, dataclasses.replace(op, compute_fmt=new), notes
    if hw.capabilities.installation:
        formats = sorted({f for u in cands for f in (*u.macs_per_pe_per_cycle, *u.emulates)})
        raise EvaluationError(f"operation {op.name!r} requires {fmt!r} matrix compute but the logic supports "
                              f"{formats}; choose compatible workload.precision or hardware.logic.formats")
    raise EvaluationError(
        f"op {op.name!r} computes in {fmt!r} but no matmul unit supports it: "
        f"{[(u.name, sorted(u.macs_per_pe_per_cycle)) for u in cands]} and none emulates it (ComputeUnit.emulates); "
        f"state a format it multiplies for the whole step (--format, format=, or workload.format), or for this one fmt_fallback={{'{fmt}': '<fmt>'}}")


# ======================================================================================
# Workload helpers
# ======================================================================================

def _parallelism(wl: Workload) -> Dict[str, int]:
    par = wl.meta.get("parallelism")
    if par is None and isinstance(wl.meta.get("scenario"), dict):
        par = wl.meta["scenario"].get("parallelism")
    if par is None:
        return {}
    if dataclasses.is_dataclass(par):
        par = dataclasses.asdict(par)
    return {k: int(v) for k, v in dict(par).items() if k in ("tp", "pp", "ep", "dp", "microbatches")}


_PAR = Parallelism()      # the IR's defaults for a workload that does not state its parallelism


def workload_chips(wl: Workload) -> int:
    """Chips running the per-chip program: wl.meta['chips'], else tp x pp x dp (expert
    parallelism shards experts over devices drawn from tp x dp: not an extra axis)."""
    if "chips" in wl.meta:
        return int(wl.meta["chips"])
    par = _parallelism(wl)
    return par.get("tp", _PAR.tp) * par.get("pp", _PAR.pp) * par.get("dp", _PAR.dp)


def structural_kind(op: Op) -> str:
    """Pattern of a vector op outside any fusion group, from its element-op classes (the rule of
    backends/vector_roofline.structural_kind): softmax = exp with a compare; norm = rsqrt;
    activation = exp without a compare; elementwise otherwise."""
    cls = {c for c, n in op.vector_ops.items() if n}
    if "exp" in cls and "compare" in cls:
        return "softmax"
    if "rsqrt" in cls:
        return "norm"
    if "exp" in cls:
        return "activation"
    return "elementwise"


def overlap_rule(hw: HardwareSpec, pattern: str, row_length: Optional[int]) -> Optional[bool]:
    """FusionSpec.overlap[pattern] as a bool: a bool, or row-length rules ((max_n | None, bool), ...)
    checked in order. None when the hardware does not state the pattern."""
    v = (hw.fusion.overlap or {}).get(pattern)
    if v == TILED:
        return True
    if v is None or isinstance(v, bool):
        return v
    for max_n, ov in v:
        if max_n is None:
            return bool(ov)
        if row_length is None:
            raise EvaluationError(f"fusion.overlap.{pattern} on {hw.name!r} depends on the row length, but the op "
                                  f"states none (Op.n)")
        if row_length <= max_n:
            return bool(ov)
    raise EvaluationError(f"fusion.overlap.{pattern} on {hw.name!r} has no catch-all rule")


def _vector_result(res: Any, unit: ComputeUnit, op: Optional[Op] = None) -> VectorCost:
    """Accept a backend's VectorCost, or a dict like backends/vector_roofline.vector_op_cost's:
    only compute time and element-op energy are taken from it; memory, staging and launch
    overhead are the evaluator's. A dict whose energy is None (a class it has no pJ for) is
    priced with the evaluator's own rule, ``vector_energy_j`` (per-class pJ, else FLOP energy x
    FLOPs per element-op for fma/add/mul/reduce, else an error), so swapping the vector backend
    does not change how energy is accounted."""
    if isinstance(res, VectorCost):
        return res
    by_unit = res.get("compute_s_by_unit") or {unit.name: res.get("compute_s", res.get("time_s"))}
    by_cls = res.get("compute_s_by_class") or {}
    lacking: set = set()
    if res.get("energy_j") is not None:
        energy = float(res["energy_j"])
    elif op is not None and op.vector_ops:
        energy = vector_energy_j(unit, op.vector_ops, op.compute_fmt, lacking)
    else:
        energy = float()
        lacking = {f"compute.{unit.name}.energy_pj_per_vector_op.{c}" for c in res.get("energy_missing_classes", [])}
    return VectorCost(time_s=preserve(by_unit.get(unit.name, sum(by_unit.values()))), energy_j=energy,
                      bound=max(by_cls, key=by_cls.get) if by_cls else "", missing_energy=tuple(sorted(lacking)))


def _volts(curve: Sequence[Tuple[float, float]], f_ghz: float) -> float:
    """Piecewise-linear V(f) on a unit's vf_curve; flat outside its points."""
    pts = sorted(curve)
    if f_ghz <= pts[0][0]:
        return pts[0][1]
    for (f0, v0), (f1, v1) in zip(pts, pts[1:]):
        if f_ghz <= f1:
            return v0 + (v1 - v0) * (f_ghz - f0) / (f1 - f0)
    return pts[-1][1]


def vf_energy_scale(u: ComputeUnit, f: float) -> float:
    """Dynamic energy per op at clock factor f relative to the nominal clock: (V(f)/V(nominal))^2
    on the unit's vf_curve; 1 when the curve is not stated."""
    return (1.0 if not u.vf_curve or f >= 1.0 else
            (_volts(u.vf_curve, u.freq_ghz * f) / _volts(u.vf_curve, u.freq_ghz)) ** 2)


def scenario_phase(wl: Workload) -> str:
    """The phase the caller asked for: ``meta["scenario"]["phase"]`` when the builder recorded it
    (a full training step is Workload.phase "train", or "train_fwd" from builders before that
    phase existed, with scenario phase "train"), else
    ``Workload.phase``."""
    sc = wl.meta.get("scenario")
    return str(sc["phase"]) if isinstance(sc, dict) and sc.get("phase") else wl.phase


def resolved_interconnect(hw: HardwareSpec, *, include_latency: bool = True) -> Any:
    """``system.interconnect`` with its named ``link`` folded in. When ``interconnect.link``
    names a LinkModel in ``links:`` (typed, or ``derive:``d by the silicon layer, e.g. a SerDes
    or interposer_25d link), the per-link values come from it:

    * link_bandwidth (one link, one direction) = lanes x lane_rate_gbps / wires_per_bit;
    * energy_pj_per_bit = fixed_pj_per_bit + activity x switching_pj_per_toggle where the link
      splits its energy, else its energy_pj_per_bit (both at the link's characterized activity);
    * latency_us = latency_ns / 1000.

    Only links_per_chip, topology and dims stay stated on the interconnect. A per-link value
    stated on both the interconnect and the link must agree (to float slack, _REL_TOL), else
    EvaluationError. A value the link does not give (no lanes, no latency) is taken from the
    interconnect if stated there, else stays None (collectives then raise "not stated").
    A bandwidth-only evaluation sets the stated traversal latency to zero."""
    ic = hw.system.interconnect
    if not ic.link:
        return dataclasses.replace(ic, latency_us=float()) if not include_latency and ic.latency_us is not None else ic
    if ic.link not in hw.links:
        raise EvaluationError(f"system.interconnect.link {ic.link!r} names no link of {hw.name!r} "
                              f"(links: {sorted(hw.links)})")
    lk = hw.links[ic.link]
    split = lk.fixed_pj_per_bit is not None and lk.switching_pj_per_toggle is not None and lk.activity is not None
    from_link = {
        "link_bandwidth_bytes_per_s": lk.bandwidth_bytes_per_s if lk.bandwidth_bytes_per_s > 0 else None,
        "energy_pj_per_bit": (lk.fixed_pj_per_bit + lk.activity * lk.switching_pj_per_toggle) if split
        else lk.energy_pj_per_bit,
        "latency_us": lk.latency_ns * NS / US if lk.latency_ns is not None else None,
    }
    link_field = {"link_bandwidth_bytes_per_s": "lanes x lane_rate_gbps / wires_per_bit",
                  "energy_pj_per_bit": ("fixed_pj_per_bit + activity x switching_pj_per_toggle" if split
                                        else "energy_pj_per_bit"),
                  "latency_us": "latency_ns"}
    out = {}
    for f, v_link in from_link.items():
        v_ic = getattr(ic, f)
        if v_link is not None and v_ic is not None and not math.isclose(v_ic, v_link, rel_tol=_REL_TOL):
            raise EvaluationError(
                f"system.interconnect.{f} = {v_ic:.6g} disagrees with links.{ic.link} ({link_field[f]} = "
                f"{v_link:.6g}) on {hw.name!r}: state it on the link only, or drop interconnect.link")
        out[f] = v_link if v_link is not None else v_ic
    if not include_latency and out["latency_us"] is not None:
        out["latency_us"] = float()
    return dataclasses.replace(ic, ethernet=lk.ethernet, endpoint_bytes_per_s=lk.endpoint_bytes_per_s, **out)


def _rated_idle_sources(hw):
    rated = hw.meta["rate_inputs"]
    compute = {row["name"] for row in rated["compute"] if has_component_leakage(hw, "compute", row)}
    memory = {row["name"] for row in rated["memory"] if has_component_leakage(hw, "memory", row)}
    return compute, memory


def _term_coverage(hw: HardwareSpec, terms: Mapping[str, bool], use_static: bool, static_w: Optional[float],
                   kernels: Sequence["_Kernel"], stated_launch: Mapping[str, float], min_us: Mapping[str, float],
                   skip_terms: Iterable[str]) -> Dict[str, Tuple[str, ...]]:
    """Report.term_coverage: what each cost term covers, by category."""
    def share(names: Sequence[str], stated: Iterable[str]) -> str:
        names, st = list(names), set(stated)
        n = sum(1 for x in names if x in st)
        return "none" if not names or n == 0 else "all" if n == len(names) else "some"

    used_units = sorted({u for k in kernels for u in k.units})
    cov: Dict[str, Tuple[str, ...]] = {}
    if not use_static:
        cov["static_power"] = ("excluded",)
    elif static_w is not None:
        cov["static_power"] = ("package",)
    else:
        links_on_path = [ln for ln in hw.links if any(ln in link_path(m) for m in hw.memory)]
        rated = hw.meta.get("rate_inputs")
        if rated is not None:
            compute, memory = _rated_idle_sources(hw)
        else:
            compute = [unit.name for unit in hw.compute if unit.leakage_w]
            memory = [level.name for level in hw.memory if level.leakage_w]
        cov["static_power"] = (
            "compute:" + share([u.name for u in hw.compute], compute),
            "memory:" + share([m.name for m in hw.memory], memory),
            "links:" + share(links_on_path, [ln for ln in links_on_path if hw.links[ln].leakage_w_per_lane is not None
                                             and (hw.links[ln].lanes or hw.links[ln].leakage_w_per_lane == 0)]))
    cov["launch"] = (("excluded",) if "launch" in skip_terms else ("units:" + share(used_units, stated_launch),))
    cov["min_kernel"] = (("excluded",) if "min_kernel" in skip_terms else ("units:" + share(used_units, min_us),))
    for t, on in terms.items():
        cov.setdefault(t, ("on",) if on else ("off",))
    return cov


def _hottest_tj(detail: Mapping[str, Any]) -> Optional[float]:
    """The hottest junction temperature a thermal backend reported (details()['tj_c']), else None."""
    tj = detail.get("tj_c") if detail else None
    if isinstance(tj, Mapping):
        vals = [float(v) for v in tj.values() if v is not None]
        return max(vals) if vals else None
    return float(tj) if isinstance(tj, (int, float)) else None


def _controller_standby_w(hw):
    return {level.name: level.controller_pipeline["standby_w"] for level in hw.memory
            if (level.controller_pipeline or {}).get("standby_w")}


def _unit_clock_power(hw):
    installed = hw.meta.get("compute_powered_idle_w", {})
    overrides = {row["field"] for row in hw.meta.get("asserted_inputs", {}).values()}
    return {f"compute:{unit.name}": _unit_clock_power_w(unit) for unit in hw.compute
            if unit.clock_pj_per_cycle and (unit.name not in installed
                                           or f"compute.{unit.name}.clock_pj_per_cycle" not in overrides)}


def _placed_clock_standby(standby, clock_power, factor):
    """Place supplemental unit clock power alongside the routed clock inventory."""
    for component, watts in clock_power.items():
        key = f"static:clock:{component.partition(':')[2]}"
        standby[key] = standby.get(key, 0.0) + watts * factor


def _board_static_power(hw, wafer, use_static, excludes, coll_be=None, controller_standby=None, memory_leakage=None,
                        clock_tree=()):
    """Resolve the installed per-rank static terms, independent of workload mapping."""
    if memory_leakage is None:
        memory_leakage = lambda level: level.leakage_w
    if controller_standby is None:
        controller_standby = _controller_standby_w(hw)
    static_w = hw.package.static_power_w
    powered_idle = hw.meta.get("compute_powered_idle_w", {})
    leak_total = sum(u.leakage_w for u in hw.compute) + sum(memory_leakage(m) for m in hw.memory)
    leak_total += sum((controller_standby or {}).values())
    if static_w is not None and (leak_total or any(powered_idle.values())):
        raise EvaluationError(f"{hw.name!r} states package.static_power_w and per-component leakage_w: state one "
                              f"(static power would be counted twice)")
    pk = hw.package
    if static_w is not None and pk.static_power_w_per_c and use_static:
        if pk.die_temp_c is not None:           # static power at the die temperature (the slope's line)
            static_w = static_w + pk.static_power_w_per_c * (pk.die_temp_c - pk.static_power_ref_c)
        else:
            excludes.append(f"static power's temperature slope ({pk.static_power_w_per_c:g} W/degC): no die "
                            f"temperature (package.die_temp_c, or a thermal model that reports junction "
                            f"temperatures); reference idle is {pk.static_power_w:g} W at {pk.static_power_ref_c:g} C")
    if static_w is not None and use_static:
        if not math.isfinite(static_w) or static_w < 0:
            raise EvaluationError("hardware.package.static_power_w: effective idle power must be finite "
                                  "and nonnegative at package.die_temp_c")
        die_fraction = pk.static_on_die_fraction if pk.static_on_die_fraction is not None else 1
        static_die = {"static:package": float(static_w) * die_fraction}
        static_total = float(static_w)
        static_missing: List[str] = []
    elif use_static:
        static_die = {f"static:{u.name}": u.leakage_w for u in hw.compute if u.leakage_w}
        static_die.update({f"static:{m.name}": memory_leakage(m) for m in hw.memory
                           if memory_leakage(m) and m.location in ON_DIE_LOCATIONS})
        static_die.update({f"static:memory_controller:{name}": power
                           for name, power in (controller_standby or {}).items()
                           if _level(hw, name).location in ON_DIE_LOCATIONS})
        static_total = leak_total
        if wafer:
            static_die[f"static:link:{wafer.name}"] = wafer.idle_w
            static_total += wafer.idle_w
        fabric = hw.meta.get("fabric", {})
        carrier = fabric.get("carrier_link", {})
        carrier_inputs = fabric.get("link_circuits", {}).get("carrier_bond", {}).get("characterized_inputs", {})
        # Sourced carrier standby is per installed endpoint. Older derived
        # lane leakage already describes the link as a whole.
        for ln, lk in hw.links.items():
            if lk.leakage_w_per_lane is not None and any(ln in link_path(m) for m in hw.memory):
                if not lk.lanes:
                    excludes.append(f"lane leakage of link {ln} (lanes not stated)")
                    continue
                endpoints = 1
                if ln == "carrier_bond" and carrier and "leakage_w_per_lane" in carrier_inputs:
                    endpoints = len({carrier["from"], carrier["to"]})
                watts = lk.leakage_w_per_lane * lk.lanes * endpoints
                static_die[f"static:link:{ln}"] = watts
                static_total += watts
        for link, power in hw.meta.get("controller_clock_power_w", {}).items():
            key = f"static:link:{link}"
            static_die[key] = static_die.get(key, 0) + power
            static_total += power
        if hw.meta.get("fabric", {}).get("floorplan"):
            for name, net in hw.meta["fabric"]["networks"].items():
                idle = net["endpoint_idle_w_per_rank"]
                static_die[f"static:collective:{name}"] = idle
                static_total += idle
        # the chip-to-chip links' lane circuits, on a multi-chip system (per chip: lanes of one link
        # x links_per_chip)
        from vlsr.hardware_coverage import installed_network_ports

        ports = getattr(coll_be, "physical_network_links", None)
        if ports is None:
            ports = {} if hw.system.collective_hierarchy.get("levels") else installed_network_ports(hw)
        for name, n_links in ports.items() if hw.system.chips > 1 else ():
            lk = hw.links[name]
            circuit = hw.meta.get("fabric", {}).get("link_circuits", {}).get(name, {})
            idle_per_lane = lk.leakage_w_per_lane
            if idle_per_lane is None:
                idle_per_lane = circuit.get("known_analog_idle_w_per_lane")
            if lk.leakage_w_per_lane is None and idle_per_lane is not None:
                excludes.append(f"remaining PHY standby of the interconnect link {name}")
            if idle_per_lane is None or (idle_per_lane and (not lk.lanes or not n_links)):
                excludes.append(f"lane leakage of the interconnect link {name} (leakage_w_per_lane, lanes or "
                                f"links_per_chip not stated)")
            else:
                # In a homogeneous full-duplex network each local port owns one TX and one RX.
                w_ic = idle_per_lane * (lk.lanes or 0) * (n_links or 0)
                static_die["static:interconnect"] = static_die.get("static:interconnect", float()) + w_ic
                static_total += w_ic
        ic = hw.system.interconnect
        if hw.system.chips > 1 and ic.topology and not ic.link and not hw.system.collective_hierarchy.get("levels"):
            if ic.idle_w_per_port is None:
                excludes.append("standby of the inline interconnect (system.interconnect.idle_w_per_port not stated)")
            elif ic.idle_w_per_port and not ic.links_per_chip:
                excludes.append("standby of the inline interconnect (system.interconnect.links_per_chip not stated)")
            else:
                watts = ic.idle_w_per_port * (ic.links_per_chip or 0)
                static_die["static:interconnect"] = watts
                static_total += watts
        if hw.meta.get("expert_exchange_scoped") and "within" in hw.system.collective_hierarchy:
            within = hw.system.collective_hierarchy["within"]
            if within["link"] not in ports:
                port = hw.links[within["link"]]
                standby = port.leakage_w_per_lane * port.lanes * within["links_per_chip"]
                static_die["static:interconnect:within"] = standby
                static_total += standby
        static_missing = [u.name for u in hw.compute if not u.leakage_w] + [m.name for m in hw.memory
                                                                           if not m.leakage_w]
        if hw.capabilities.checks_metric_coverage:
            compute, memory = _rated_idle_sources(hw)
            static_missing = ([unit.name for unit in hw.compute if unit.name not in compute]
                              + [level.name for level in hw.memory if level.name not in memory])
    else:
        static_die, static_total, static_missing = {}, 0.0, []
        excludes.append("static power (excluded by the caller: exclude_terms)")
    # The installed banks switch on every clock, including analyses that omit leakage and standby circuits.
    static_die.update({f"static:clock:{unit}": watts for unit, watts in powered_idle.items()})
    static_total += math.fsum(powered_idle.values())
    if use_static:
        for pair, bridge in hw.meta.get("_clock_bridges", {}).items():
            standby = bridge.leakage_w + bridge.idle_clock_w
            if bridge.on_logic_die:
                static_die[f"static:{bridge_component(pair)}"] = standby
            static_total += standby
        # The charged in-domain clock trees switch every domain cycle for the whole step.
        for row in clock_tree:
            watts = row["dynamic_w"] + row["leakage_w"]
            if row["on_logic_die"]:
                static_die[f"static:clock_tree:{row['member']}"] = watts
    # Payload switching is charged to each graph transfer separately.
    adapter_idle = hw.meta.get("serving_adapter_idle_w", {}) if use_static else {}
    for name, watts in adapter_idle.items():
        static_die[f"static:serving_adapter:{name}"] = watts
        static_total += watts
    return static_w, static_die, static_total, static_missing, leak_total, adapter_idle



def _array_modes(hw, energy, kernels, durs, all_terms, span, static_die):
    """Opt-in array clock gating (vlsr.array_clock_gating) and, on top of it, power gating or DVFS of idle
    arrays (vlsr.array_power_modes). Rewrites the energy dict in place; returns the summary or None."""
    from vlsr import array_clock_gating as _acg
    from vlsr import array_power_modes as _apm
    logic = hw.meta.get("fabric", {}).get("logic", {})
    from vlsr import memory_power_states as _mps
    mcfg = _mps.parse(logic.get("memory_power_states"))
    mps_summary = None
    if mcfg is not None:
        lvl = next((m for m in hw.memory if m.name == mcfg.get("level", "hbm")), None)
        if lvl is not None:
            mps_summary = _mps.apply(energy, durs, all_terms, span, float(lvl.leakage_w or 0.0), mcfg)
    vcfg = _acg.parse(logic.get("vector_clock_gating"))
    vector_summary = None
    if vcfg is not None:
        vpu = next(u.name for u in hw.compute if u.kind == "vector")
        vector_summary = _acg.apply(energy, all_terms, span, vpu, vcfg)
    cfg = _acg.parse(logic.get("array_clock_gating"))
    if cfg is None:
        extra = {k: v for k, v in (("memory_power_states", mps_summary), ("vector", vector_summary)) if v}
        return extra or None
    mxu = next(u.name for u in hw.compute if u.kind != "vector")
    summary = _acg.apply(energy, all_terms, span, mxu, cfg)
    if vector_summary:
        summary["vector"] = vector_summary
    if mps_summary:
        summary["memory_power_states"] = mps_summary
    pm = _apm.parse(logic.get("array_power_modes"))
    if pm is not None:
        unit = next(u for u in hw.compute if u.name == mxu)
        leak = static_die.get(f"static:{mxu}", unit.leakage_w or 0.0)
        summary["power_modes"] = _apm.apply(
            energy, [k.energy for k in kernels], durs, all_terms, span, mxu, leak,
            summary["clock_j_ungated"] / span, summary["ratio_gated"], summary["gateable_fraction"], unit.count, pm)
    return summary

def _static_power_at_tj(hw: HardwareSpec, wl: Workload, tj: float, opts: Mapping[str, Any]) -> "Report":
    """Re-evaluate with package.die_temp_c at the thermal model's hottest junction until static
    power (static_power_w_per_c) and junction temperature agree to the thermal model's resolution."""
    from vlsr.backends.hotspot import _PRINT_K     # HotSpot prints temperatures to 0.01 K

    t, prev, it = tj, None, 0
    r: Optional[Report] = None
    while it < _BISECT_ITERS and (prev is None or abs(t - prev) > _PRINT_K):
        it += 1
        r = evaluate(set_path(hw, "package.die_temp_c", t), wl, **opts)
        prev, t = t, _hottest_tj(r.thermal_detail) or t
    assert r is not None
    if abs(t - prev) > _PRINT_K:
        raise EvaluationError("hardware.package.die_temp_c: thermal and idle power iteration did not converge")
    r.warnings.append(f"static power at the thermal model's hottest junction {prev:.2f} C ("
                      f"{hw.package.static_power_w:g} W at {hw.package.static_power_ref_c:g} C + "
                      f"{hw.package.static_power_w_per_c:g} W/C): fixed point after {it} evaluation(s)")
    r.options["static_power_temperature_c"] = prev
    return r


def _thermal_unchecked_reason(th_be: Any, hw: HardwareSpec) -> Optional[str]:
    """None when the thermal backend applies a limit to ``hw``, else why the report says
    'thermal unchecked'. Backends without ``unchecked_reason`` are probed (inf = no limit)."""
    fn = getattr(th_be, "unchecked_reason", None)
    if fn is not None:
        return fn(hw)
    if hw.package.area_mm2 is None or hw.package.area_mm2 <= 0:
        return "package.area_mm2 not stated"
    return f"{th_be.name} applies no limit" if math.isinf(th_be.limit(hw, {"probe": hw.package.area_mm2})) else None


TILED = "tiled"      # FusionSpec.overlap value: tiles load while earlier tiles compute


def _stack_fusion(hw, profile):
    if profile is None or profile.fusion_patterns is None:
        return hw
    return dataclasses.replace(hw, fusion=dataclasses.replace(
        hw.fusion, patterns=tuple(profile.fusion_patterns),
        overlap={**dict(profile.fusion_overlap), **dict(hw.fusion.overlap or {})}))


LIBRARY_GEMM = "library_gemm"


def _check_format_recipe(hw: HardwareSpec, wl: Workload) -> None:
    """A recipe on a GPU whose matrix units lack one of its formats is refused, as the library refuses it."""
    name, tensor = wl.meta.get("format_recipe"), next((u for u in hw.compute if u.kind == "tensor_core"), None)
    if name and tensor is not None:
        from workloads import format_recipes
        if reason := format_recipes.missing(format_recipes.get(name), tensor.macs_per_pe_per_cycle):
            raise EvaluationError(f"format {name}: {reason}")


def fused_groups(hw: HardwareSpec, wl: Workload) -> Dict[str, List[int]]:
    """Fusion groups the hardware fuses: group name -> op indices."""
    kinds = wl.fusion_group_kinds()
    if hw.fusion.patterns is None:
        if kinds:
            raise EvaluationError(
                f"workload {wl.name!r} has fusion groups but hardware {hw.name!r} does not state fusion.patterns "
                f"(e.g. [attention, gemm_epilogue, norm], or [none] for unfused)")
        return {}
    # A library's matrix kernel that widens its weights in registers is one kernel on any GPU (workloads/format_recipes.py).
    pats = ({LIBRARY_GEMM} if "none" in hw.fusion.patterns else {*hw.fusion.patterns, LIBRARY_GEMM})
    out = {group: [] for group, kind in kinds.items() if kind in pats}
    for i, op in enumerate(wl.ops):
        if op.fusion_group in out:
            out[op.fusion_group].append(i)
    return {group: indices for group, indices in out.items() if len(indices) > 1
            and all(wl.ops[i].kind != "collective" for i in indices)}


def classify_transients(wl: Workload, groups: Mapping[str, Sequence[int]]) -> Dict[Tuple[int, int], bool]:
    """For every access (op index, access index) to a transient tensor: True when it stays
    inside one fused-group occurrence, False when the value must be materialized. Also True for a
    fused kernel's second read of an outside tile it already holds (``_repeated_tile_reads``).

    Decided per *value* (a write and the reads that follow it until the next write), not per
    tensor across the workload, so buffers reused by every layer (``buf.attn_scores``) are
    internal to each layer's fused group. A value is internal when it is written inside a
    fused group and read only inside that same group; a read with no preceding write in the
    step (a value from outside) is materialized."""
    ok: Dict[int, bool] = {}
    touched: Dict[Tuple[int, int], List[int]] = {}
    open_val: Dict[str, Tuple[int, Optional[str]]] = {}
    retained = wl.retained_activations()
    live_out = set()
    for i, op in enumerate(wl.ops):
        g = op.fusion_group if op.fusion_group in groups else None
        for j, a in enumerate(op.accesses):
            if a.tensor.transient and a.tensor.name in retained:
                live_out.add(a.tensor.name)
            if a.tensor.transient and a.read_bytes > 0:
                cur = open_val.get(a.tensor.name)
                if cur is None:
                    vid = len(ok)
                    ok[vid] = False
                else:
                    vid, vg = cur
                    if g is None or g != vg:
                        ok[vid] = False
                touched.setdefault((i, j), []).append(vid)
        for j, a in enumerate(op.accesses):
            if a.tensor.transient and a.write_bytes > 0:
                vid = len(ok)
                ok[vid] = g is not None
                open_val[a.tensor.name] = (vid, g)
                touched.setdefault((i, j), []).append(vid)
    # The stage boundary is a consumer of each retained tensor's last value.
    # Partial writes preserve the untouched part of the prior value. An in-place
    # read/write also needs one materialized home for both directions. Only a
    # complete write with no read kills the previous value in its entirety.
    for i in range(len(wl.ops) - 1, -1, -1):
        if not live_out:
            break
        reads, overwrites = set(), set()
        for j, a in enumerate(wl.ops[i].accesses):
            name = a.tensor.name
            if not a.tensor.transient or name not in live_out:
                continue
            if a.read_bytes or a.operand_bytes:
                reads.add(name)
            if a.write_bytes > 0 and a.write_bytes == a.tensor.bytes:
                overwrites.add(name)
            for vid in touched.get((i, j), ()):
                ok[vid] = False
            if (i, j) not in touched:
                # A placement-only tensor can have no producing operation.
                # Its declared external storage still survives the boundary.
                vid = len(ok)
                ok[vid] = False
                touched[i, j] = [vid]
        live_out.difference_update(overwrites - reads)
    internal = {ij: all(ok[v] for v in vids) for ij, vids in touched.items()}
    internal.update(dict.fromkeys(_repeated_tile_reads(wl, groups), True))
    return internal


# Kernels whose operations share one loaded tile of each input. FlashAttention's backward loads a q, k, v and output-
# gradient tile once and computes the scores and all four products from it.
SHARED_TILE_KINDS = ("attention_bwd",)


def _repeated_tile_reads(wl: Workload, groups: Mapping[str, Sequence[int]]) -> List[Tuple[int, int]]:
    """Reads of an outside tensor that an earlier operation of the same fused kernel has already loaded in full."""
    repeated = []
    for indices in groups.values():
        if wl.ops[indices[0]].fusion_kind not in SHARED_TILE_KINDS:
            continue
        loaded: Dict[str, float] = {}
        for i in indices:
            for j, a in enumerate(wl.ops[i].accesses):
                if a.tensor.transient or a.read_bytes <= 0:
                    continue
                if not a.write_bytes and a.read_bytes <= loaded.get(a.tensor.name, 0.0):
                    repeated.append((i, j))
                loaded[a.tensor.name] = max(loaded.get(a.tensor.name, 0.0), a.read_bytes)
    return repeated


TRANSIENT_ROLES = ("input", "output")     # a fused transient is written by one op and read by the next


def local_level(hw: HardwareSpec) -> MemoryLevel:
    """Where fused transients live: the nearest per_unit level (registers / scratch next to the
    unit, which the fused kernel uses), else the nearest level; only levels whose
    ``MemoryLevel.holds`` admits both inputs and outputs (empty = any), so an accumulator that
    holds partial sums and outputs only is skipped."""
    ok = [m for m in hw.memory if m.kind != "cache"
          and (not m.holds or all(r in m.holds for r in TRANSIENT_ROLES))]
    if not ok:
        raise EvaluationError(f"no memory level of {hw.name!r} may hold fused transients (MemoryLevel.holds must "
                              f"admit {list(TRANSIENT_ROLES)} somewhere)")
    return next((m for m in ok if m.scope == "per_unit"), ok[0])


def _buffer_reservations(hw: HardwareSpec, wl: Workload, groups: Mapping[str, Sequence[int]],
                         internal_acc: Mapping[Tuple[int, int], bool], local: MemoryLevel,
                         analytical_tiles=None,
                         ) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Per-rank staging storage and peak live fused tiles, allocated before tensor placement.

    Fabric kernels use one tensor tile per compute bank. Concurrent launches share neither
    scratch nor streaming buffers; the scheduled fabric banks are serial unless explicitly
    marked concurrent. Independent staging paths reserve all their declared storage.
    """
    bank_stripes = (hw.meta.get("residency") or {}).get("bank_stripe_bytes") or {}

    def rounded(n: float, level: MemoryLevel) -> float:
        stripe = bank_stripes.get(level.name, level.access_granularity_bytes or 1)
        return math.ceil(n / stripe) * stripe

    stage_bytes: Dict[str, float] = {}
    scratch_bytes: Dict[str, float] = {}
    endpoint = hw.system.collective_hierarchy.get("endpoint")
    def reserve_network():
        if endpoint is None:
            return
        from vlsr.network_levels import endpoint_storage

        tier = endpoint_storage(hw, endpoint)
        amount = rounded(endpoint.buffer_bytes, tier)
        if amount + stage_bytes.get(tier.name, float()) > level_capacity(hw, tier):
            raise CapacityError(f"hardware.system.network_endpoint.buffer_bytes: {amount:g} B plus staging "
                                f"exceeds {tier.name!r} capacity ({level_capacity(hw, tier):g} B)")
        scratch_bytes[tier.name] = scratch_bytes.get(tier.name, float()) + amount
    for source in hw.memory:
        for name, size in source.staging_buffer_bytes.items():
            target = _level(hw, name)
            amount = rounded(size, target)
            # Two bank stripes let an incoming burst overlap reading the previous
            # burst, as assumed by the pipelined staging schedule.
            ping_pong = 2 * rounded(1, target)
            if amount < ping_pong:
                raise CapacityError(f"staging {source.name!r} through {name!r} reserves {amount:g} B; "
                                    f"double buffering needs two bank stripes ({ping_pong:g} B per rank)")
            stage_bytes[name] = stage_bytes.get(name, 0.0) + amount
    if not reserves_scratch(hw):
        reserve_network()
        return stage_bytes, scratch_bytes
    if any(internal_acc.values()) and (local.location != "on_die" or local.technology != "sram"):
        raise EvaluationError("fused fabric kernels need a compute-local on-die SRAM tier for scratch capacity")
    tile_elements = max((u.count * math.prod(u.shape[:2]) for u in hw.compute if u.kind in MATRIX_KINDS),
                        default=int())
    if internal_acc and not tile_elements:
        raise EvaluationError("fabric fused scratch needs a matrix-array tile shape and count")
    concurrent_groups = any(u.concurrent_with for u in hw.compute)
    for indices in groups.values():
        tile = (analytical_tiles or {}).get(indices[0])
        sizes: Dict[str, float] = {}
        first: Dict[str, int] = {}
        last: Dict[str, int] = {}
        for i in indices:
            for j, access in enumerate(wl.ops[i].accesses):
                if not internal_acc.get((i, j)):
                    continue
                tensor = access.tensor
                size = min(tensor.bytes, tile_elements * FORMAT_BITS[tensor.fmt] / BITS_PER_BYTE)
                if tile is not None:
                    size = max(size, tensor.bytes / tile.rows)
                sizes[tensor.name] = rounded(size, local)
                first.setdefault(tensor.name, i)
                last[tensor.name] = i
        peak = max((sum(size for name, size in sizes.items() if first[name] <= i <= last[name])
                    for i in indices), default=float())
        if peak:
            prior = scratch_bytes.get(local.name, 0.0)
            scratch_bytes[local.name] = prior + peak if concurrent_groups else max(prior, peak)
    controller = hw.meta.get("residency", {}).get("controller_buffer_bytes", {})
    for name, size in controller.items():
        from vlsr.mappers.base import reservation_bytes

        scratch_bytes[name] = scratch_bytes.get(name, float()) + reservation_bytes(hw, _level(hw, name), size)
    reserve_network()
    return stage_bytes, scratch_bytes


def with_staging(hw: HardwareSpec, acc: Mapping[str, Mapping[str, LevelTraffic]]) -> Dict[str, Dict[str, LevelTraffic]]:
    """Add the traffic of every staging level (MemoryLevel.staged_through): data read from a far
    level is written into each staging level and read from it (and the reverse for writes). A
    staging level carries only the directions MemoryLevel.staging_directions passes through it."""
    out: Dict[str, Dict[str, LevelTraffic]] = {l: {t: dataclasses.replace(tr) for t, tr in per.items()}
                                              for l, per in acc.items()}
    for lname, per in acc.items():
        home = _level(hw, lname)
        for st in (home.staged_through or ()):
            stage = _level(hw, st)
            for t, tr in per.items():
                if tr.bytes <= 0:
                    continue
                passed = staged_sector_bytes(hw, home, stage, logical_access_bytes(home, tr))
                payload = home.staged_payload(st, passed.read_bytes, passed.write_bytes)
                if payload <= 0:
                    continue
                label = f"{t}@{lname}"
                tier = out.setdefault(st, {})
                source = (t, lname)
                while label in tier and tier[label].staging_source != source:
                    label += "@"
                slot = tier.setdefault(label, LevelTraffic(staged=True, staging_source=source))
                slot.read_bytes += payload
                if stage.technology != "wires":            # a boundary without storage carries the byte once
                    slot.write_bytes += payload
    return out


def _level_access_energy_pj(backend: Any, level: MemoryLevel, traffic: LevelTraffic,
                            read_fraction: Optional[float], *, dq_bytes: DirectionBytes) -> Optional[float]:
    """Memory energy, using explicit scope when provided by the device."""
    if not dq_bytes.bytes:
        return 0.0
    if level.dram_energy_timing and not level.dram_timing:
        level = dataclasses.replace(level, dram_timing=level.dram_energy_timing)
    per_page = level.activation_energy_pj_per_page
    write = level.write_energy_pj_per_bit
    if (level.dram_timing or {}).get("array_energy_requires_act_pre") and per_page is None:
        return None
    if per_page is None and write is None and level.indexed_read_issue_ns is None:
        _, per_bit = _access_eff(backend, level, traffic, read_fraction)
        return None if per_bit is None else per_bit * dq_bytes.bytes * BITS_PER_BYTE

    read = level.energy_pj_per_bit
    if write is None and not (level.dram_timing or {}).get("array_energy_requires_act_pre"):
        write = read
    if (dq_bytes.read_bytes and read is None) or (dq_bytes.write_bytes and write is None):
        return None
    read, write = read or 0.0, write or 0.0
    total = (read * dq_bytes.read_bytes + write * dq_bytes.write_bytes) * BITS_PER_BYTE
    if per_page is None:
        return total
    page = level.activation_page_bytes
    assert page is not None
    if traffic.dram_extents:
        return total + per_page * sum(addressed_pages(traffic, page))
    if level.dram_timing and traffic.independent_lines:
        pages = sum((reads + writes) * stream_activation_count(level, size, page)
                    for size, reads, writes in traffic.independent_lines)
        ordinary = dataclasses.replace(
            traffic, independent_lines=(),
            read_bytes=traffic.read_bytes - sum(size * reads for size, reads, _ in traffic.independent_lines),
            write_bytes=traffic.write_bytes - sum(size * writes for size, _, writes in traffic.independent_lines),
        )
        wires = independent_wire_bytes(level, traffic.independent_lines)
        energy = (read * wires.read_bytes + write * wires.write_bytes) * BITS_PER_BYTE + per_page * pages
        if ordinary.bytes:
            (_, wire), = memory_access_directions(level, (ordinary,))
            energy += _level_access_energy_pj(backend, level, ordinary, read_fraction, dq_bytes=wire)
        return energy
    if traffic.random and traffic.read_bytes:
        if level.dram_timing:
            gathers = gather_read_allocations(level, traffic)
            read_pages = sum(part.activations for part in gathers)
            if traffic.gather_reads:
                stream = max(0, traffic.read_bytes - sum(part.wire_bytes for part in gathers))
                read_pages += stream_activation_count(level, stream, page)
        else:
            if not traffic.row_bytes:
                raise EvaluationError(f"memory level {level.name!r} needs gathered row size for activation energy")
            granule = level.access_granularity_bytes or traffic.row_bytes
            billed_row = math.ceil(traffic.row_bytes / granule) * granule
            stripe = level.channel_interleave_bytes or billed_row
            chunks, tail = divmod(billed_row, stripe)
            pages_per_row = chunks * math.ceil(stripe / page) + math.ceil(tail / page)
            read_pages = traffic.read_bytes / billed_row * pages_per_row
    elif level.dram_timing:
        read_pages = stream_activation_count(level, traffic.read_bytes, page)
    else:
        read_pages = math.ceil(traffic.read_bytes / page)
    write_pages = (stream_activation_count(level, traffic.write_bytes, page) if level.dram_timing else
                   math.ceil(traffic.write_bytes / page))
    return total + per_page * (read_pages + write_pages)


def _miller_for(link, given) -> Optional[float]:
    """The workload's energy Miller factor for ``link`` (a number, or by the link's lane arrangement), or None when
    none is given or the link does not state its coupling energy."""
    if given is None or link.coupling_pj_per_toggle is None or link.miller is None:
        return None
    if isinstance(given, Mapping):
        given = given.get(link.coupling_topology)
    return None if given is None else float(given)


def _link_access_energy_pj(link, level, position, useful, dq, *, activity=None, miller=None, allow_full_read=False):
    timing = level.dram_timing or level.dram_energy_timing or {}
    model = timing.get("dq_energy")
    attachment = is_dram_attachment(level, position) or (
        level.dram_timing is None and model and not position and level.location != "on_die")
    carried = dq if attachment else useful
    if not carried.bytes:
        return 0.0, ()
    if attachment and (missing_dq := timing.get("dq_energy_missing")):
        return None, (missing_dq,)
    if attachment and (coefficient := timing.get("dq_attachment_pj_per_bit")) is not None:
        return carried.bytes * BITS_PER_BYTE * coefficient, ()
    if attachment and model:
        total = 0.0
        for direction, size in (("read", carried.read_bytes), ("write", carried.write_bytes)):
            case = model[direction]
            # A steady binary trace has one rise per fall.
            rises = case["rise_fraction"] if activity is None else float(activity) / 2
            coefficient = case["fixed_pj_per_bit"] + rises * case["pj_per_rise"]
            total += size * BITS_PER_BYTE * coefficient
        return total, ()
    read = carried.read_bytes
    missing = []
    if not position and level.drives_link and read:
        share = read_host_share(link)
        if share is not None:
            read *= share
        elif not allow_full_read:
            missing.append("read_host_share")
    if not missing and not (read or carried.write_bytes):
        return 0.0, ()
    if link.energy_pj_per_bit is None:
        missing.append("energy_pj_per_bit")
    if missing:
        return None, tuple(f"links.{link.name}.{field}" for field in missing)
    split = link.fixed_pj_per_bit is not None and link.switching_pj_per_toggle is not None
    if split:
        alpha = link.activity if activity is None else float(activity)
        switching = link.switching_pj_per_toggle
        if miller is not None and link.coupling_pj_per_toggle is not None and link.miller is not None:
            switching += (miller - link.miller) * link.coupling_pj_per_toggle
        coefficient = link.fixed_pj_per_bit + alpha * switching
    else:
        coefficient = link.energy_pj_per_bit
    return (read + carried.write_bytes) * BITS_PER_BYTE * coefficient, ()


# ======================================================================================
# Residency
# ======================================================================================

def _operation_dependencies(wl: Workload, comm_overlap: bool):
    """Ordering and read/write hazards shared by kernel scheduling and scratch allocation."""
    name_to_idx: Dict[str, int] = {}
    for i, op in enumerate(wl.ops):
        if op.name in name_to_idx:
            raise EvaluationError(f"duplicate op name {op.name!r}")
        name_to_idx[op.name] = i
    # A collective that declares no accesses works in place on what the op before it wrote.
    last_writer: Dict[str, int] = {}
    readers: Dict[str, set] = {}
    prev_noncoll: Optional[int] = None
    prev_any: Optional[int] = None
    prev_written: Tuple[str, ...] = ()
    for i, op in enumerate(wl.ops):
        if op.kind == "collective" and not op.accesses:
            rd, wr = prev_written, prev_written
        else:
            rd = tuple(a.tensor.name for a in op.accesses if a.read_bytes > 0)
            wr = tuple(a.tensor.name for a in op.accesses if a.write_bytes > 0)
        dep_ops = set()
        from vlsr import kernel_concurrency as _kc
        _dataflow = _kc.dataflow() and (rd or wr)
        if _dataflow and op.kind == "gather" and rd and not wr:
            # Nothing names what this fetch brings in, so the products that use it would be free to start, and end, before it.
            raise EvaluationError(f"logic.kernel_concurrency.dependencies: dataflow cannot order {op.name!r}: it fetches {', '.join(rd)} and names no "
                                  "output, so what uses the bytes could run before they arrive. Use program_order, or stream the weights "
                                  "(chip file accuracy: {expert_weights: streamed})")
        if op.deps:
            for d in op.deps:
                if d not in name_to_idx:
                    raise EvaluationError(f"op {op.name!r} depends on unknown op {d!r}")
                dep_ops.add(name_to_idx[d])
        elif not _dataflow:
            prev = prev_noncoll if (comm_overlap and op.kind != "collective") else prev_any
            if prev is not None:
                dep_ops.add(prev)
        for t in rd:                                   # read after write
            if t in last_writer:
                dep_ops.add(last_writer[t])
        for t in wr:                                   # write after read / write after write
            dep_ops |= readers.get(t, set())
            if t in last_writer:
                dep_ops.add(last_writer[t])
        yield dep_ops, rd, wr
        for t in rd:
            readers.setdefault(t, set()).add(i)
        for t in wr:
            last_writer[t] = i
            readers[t] = set()
        prev_any = i
        if op.kind != "collective":
            prev_noncoll = i
            prev_written = wr


class _ScratchSlots:
    """Assign explicitly temporary tensors to fixed slots within each physical tier."""

    def __init__(self, hw, wl, names, comm_overlap, groups):
        self.values = {}
        self.before = {}
        self.slots = {}
        if not names:
            return
        # A fused kernel occupies a single interval. Use strict dependency order,
        # independent of unit assignment, durations, throttling or launch timing.
        groups = fused_groups(hw, wl) if groups is None else groups
        kernel = [groups[op.fusion_group][0] if op.fusion_group in groups else i for i, op in enumerate(wl.ops)]
        deps = {k: set() for k in kernel}
        spans = {name: [] for name in names}
        event_bits = {}
        external = set()
        for i, (parents, reads, writes) in enumerate(_operation_dependencies(wl, comm_overlap)):
            k = kernel[i]
            deps[k].update(kernel[d] for d in parents if kernel[d] != k)
            op = wl.ops[i]
            touched = names.intersection(reads) | names.intersection(writes)
            # Placement-only descriptors and implicit operands without a traffic
            # dependency cannot prove a lifetime in this kernel graph.
            external.update(a.tensor.name for a in op.accesses if not a.read_bytes and not a.write_bytes)
            if touched and k not in event_bits:
                event_bits[k] = 1 << len(event_bits)
            complete = {a.tensor.name for a in op.accesses if a.tensor.name in names
                        and a.write_bytes == a.tensor.bytes}
            complete.difference_update(a.tensor.name for a in op.accesses if a.operand_bytes)
            for name in touched:
                values = spans[name]
                if name in complete and name not in reads:
                    values.append((k, 0))
                if not values:
                    external.add(name)
                    continue
                first, uses = values[-1]
                values[-1] = first, uses | event_bits[k]
        for k, parents in deps.items():
            if any(p >= k for p in parents):
                raise EvaluationError(f"kernel containing {wl.ops[k].name!r} depends on a later op; order ops topologically")
            prior = 0
            for p in parents:
                prior |= self.before[p] | event_bits.get(p, 0)
            self.before[k] = prior
        self.values = {n: values for n, values in spans.items() if values and n not in external}
        self.before = {k: self.before[k] for values in self.values.values() for k, _ in values}

    def _compatible(self, left, right):
        # Every use of one complete value must finish before the other's
        # defining write can launch. Equal kernel indices overlap.
        return all(not (a_uses & ~self.before[b_first]) or not (b_uses & ~self.before[a_first])
                   for a_first, a_uses in self.values[left] for b_first, b_uses in self.values[right])

    def fit(self, level, name, size):
        """Return incremental bytes and the slot to occupy if placement succeeds."""
        if name not in self.values:
            return size, None
        choices = [(max(0, size - extent), i) for i, (extent, members) in enumerate(self.slots.get(level, ()))
                   if all(self._compatible(name, member) for member in members)]
        return min(choices, default=(size, len(self.slots.get(level, ()))))

    def occupy(self, level, name, size, index):
        if index is None:
            return None
        slots = self.slots.setdefault(level, [])
        if index == len(slots):
            slots.append((size, [name]))
        else:
            extent, members = slots[index]
            members.append(name)
            slots[index] = max(size, extent), members
        return f"{level}/{index}"


@dataclass
class ResidencyRecord:
    tensor: str
    cls: str
    fmt: str
    bytes: float
    level: str
    traffic_bytes: float          # per step, declared
    reason: str
    is_transient: bool = False
    logical_bytes: Optional[float] = None    # unpadded tensor size when a physical allocation rounds it up
    storage_slot: Optional[str] = None       # physical allocation shared by ordered workspace values
    allocated_bytes: Optional[float] = None  # additional storage charged to the tier for this tensor
    retained: bool = False                   # stage boundary requires this activation to remain materialized
    region_bytes: Optional[Tuple[float, ...]] = None  # per-reticle allocation when a wafer layout is uneven
    kv_page_range: tuple[int, int] | None = None
    expert_shard: tuple[str, int] | None = None
    rotary_position_range: tuple[int, int] | None = None
    read_bytes: float = float()             # per step, declared at the residency boundary

    @property
    def charged_bytes(self) -> float:
        return self.bytes if self.allocated_bytes is None else self.allocated_bytes



def _pinned_level(pin, tensor, bank_aliases, logical_names):
    name = tensor.name
    return (pin.get(name) or pin.get(bank_aliases.get(name)) or pin.get(logical_names.get(name))
            or pin.get(f"cls:{tensor.cls}"))


def _allocation_extent(size, region_stripe):
    return math.ceil(size / region_stripe) * region_stripe if region_stripe else size


def _residency_class_limits(hw, allowed_classes):
    from vlsr.hardware_coverage import reserves_scratch

    constraints = (hw.meta.get("residency") or {}).get("allowed_classes", {}) or {}
    if allowed_classes is None:
        return constraints
    if reserves_scratch(hw):
        # A placement policy may narrow a fabric tier's physical eligibility.
        return {**allowed_classes, **{
            name: set(classes).intersection(allowed_classes.get(name, classes))
            for name, classes in constraints.items()
        }}
    return allowed_classes


def plan_residency(hw: HardwareSpec, wl: Workload, priority: Optional[Sequence[str]] = None,
                   pin: Optional[Mapping[str, str]] = None,
                   allowed_classes: Optional[Mapping[str, Sequence[str]]] = None,
                   skip: Iterable[str] = (), *,
                   preferred: Optional[Mapping[str, Sequence[str]]] = None,
                   aliases: Optional[Mapping[str, str]] = None,
                   reserved_bytes: Optional[Mapping[str, float]] = None,
                   comm_overlap: Optional[bool] = None,
                   resident_copies: Optional[Mapping[str, int]] = None,
                   scratch_groups: Optional[Mapping[str, Sequence[int]]] = None,
                   working_room: Optional[Mapping[str, float]] = None,
                   ) -> Tuple[Dict[str, str], List[ResidencyRecord], Dict[str, float]]:
    """Place tensors nearest-first under real per-chip capacity.

    ``pin`` maps a tensor name or ``"cls:<class>"`` to a level name.
    ``allowed_classes`` maps a level name to the tensor classes it may hold (default
    from ``hw.meta['residency']['allowed_classes']``; unlisted levels hold anything).
    ``working_room`` places working buffers before state and caches, and leaves these bytes of a level free of state for a
    mapper's sums and tiles, unless no other level takes the tensor (vlsr/working_room.py).
    ``preferred`` is the tensor's explicit list of legal levels, fitted by traffic per resident byte after pins.
    Explicit private inference workspace may share a physical slot only when each complete
    value has finished before the other starts. Record bytes give the addressable extent.
    Summing charged_bytes includes the extent of each physical slot once.
    Returns (tensor -> level, records, level -> bytes used).
    """
    if not hw.memory:
        raise EvaluationError(f"hardware {hw.name!r} has no memory levels")
    priority = tuple(DEFAULT_PRIORITY if priority is None else priority)
    pin = dict(pin or {})
    preferred = dict(preferred or {})
    aliases = dict(aliases or {})
    policy = hw.meta.get("residency") or {}
    auto_classes = policy.get("auto_classes", {}) or {}
    allowed_classes = _residency_class_limits(hw, allowed_classes)
    cache_names = {level.name for level in hw.memory if level.kind == "cache"}
    for lname in list(allowed_classes) + list(pin.values()) + [name for levels in preferred.values() for name in levels]:
        _level(hw, lname)
    for lname in list(pin.values()) + [name for levels in preferred.values() for name in levels]:
        if lname in cache_names:
            raise CapacityError(f"placement.level: {lname!r} is hardware-managed and cannot hold allocated tensors")
    excluded = set(skip)
    tensors = {k: v for k, v in wl.tensors().items() if k not in excluded}
    retained = wl.retained_activations()
    scratch_names = ({name for name, t in tensors.items() if t.scratch and name not in retained}
                     if wl.phase in ("decode", "prefill") else set())
    overlap = wl.meta.get("comm_overlap", False) if comm_overlap is None else comm_overlap
    slots = _ScratchSlots(hw, wl, scratch_names, overlap, scratch_groups)
    region_stripe = hw.capabilities.installation.get("wafer_stitch", {}).get("region_stripe_bytes")
    copies = resident_copies or {}

    def allocation(name: str) -> float:
        extent = _allocation_extent(tensors[name].bytes, region_stripe)
        return extent * copies[name] if name in copies else extent

    traffic: Dict[str, float] = {k: 0.0 for k in tensors}
    reads = dict.fromkeys(tensors, float())
    for op in wl.ops:
        for a in op.accesses:
            if a.tensor.name in traffic:
                reads[a.tensor.name] += a.read_bytes
                traffic[a.tensor.name] += a.read_bytes + a.write_bytes

    placement_reads = wl.meta.get("expert_placement_reads", {})
    step_reads = wl.meta.get("expert_step_reads", placement_reads)

    def density(name: str) -> float:
        b = tensors[name].bytes
        return (traffic[name] + placement_reads.get(name, float())) / b if b > 0 else float("inf")

    ordered: List[str] = []
    seen = set()
    room = dict(working_room or {})
    if room:
        priority = ("activation", *(cls for cls in priority if cls != "activation"))
    for cls in priority:
        group = sorted((n for n, t in tensors.items() if t.cls == cls), key=lambda n: (-density(n), n))
        ordered += group
        seen.update(group)
    ordered += sorted((n for n in tensors if n not in seen), key=lambda n: (-density(n), n))

    reserved_bytes = reserved_bytes or {}
    free = {}
    for m in hw.memory:
        capacity = level_capacity(hw, m) if m.kind != "cache" else 0.0
        reserved = reserved_bytes.get(m.name, 0.0)
        if reserved > capacity + _REL_TOL:
            raise CapacityError(f"{m.name!r} needs {reserved:.4g} B per rank for staging and scratch "
                                f"but has only {capacity:.4g} B")
        free[m.name] = capacity - reserved
    used = {m.name: 0.0 for m in hw.memory}
    home: Dict[str, str] = {}
    records: List[ResidencyRecord] = []

    def eligible(name: str, lvl: str) -> bool:
        allowed = allowed_classes.get(lvl)
        return lvl not in cache_names and (allowed is None or tensors[name].cls in allowed)

    def put(name: str, lname: str, reason: str) -> None:
        t = tensors[name]
        amount = allocation(name)
        charge, index = slots.fit(lname, name, amount)
        slot = slots.occupy(lname, name, amount, index)
        free[lname] -= charge
        used[lname] += charge
        home[name] = lname
        expert_reads = step_reads.get(name, float())
        records.append(ResidencyRecord(name, t.cls, t.fmt, amount, lname, traffic[name] + expert_reads, reason,
                                       logical_bytes=t.bytes if amount != t.bytes else None,
                                       storage_slot=slot, allocated_bytes=charge if slot is not None else None,
                                       retained=name in retained, kv_page_range=t.kv_page_range,
                                       expert_shard=t.expert_shard, rotary_position_range=t.rotary_position_range,
                                       read_bytes=reads[name] + expert_reads))

    for name in ordered:
        t = tensors[name]
        levels = preferred.get(name, ())
        target = _pinned_level(pin, t, aliases, wl.meta.get("placement_aliases", {}))
        reason = "pinned"
        if target is None and len(levels) == 1:
            target, reason = levels[0], "explicit placement rule"
        if target:
            if not eligible(name, target):
                raise CapacityError(f"tensor {name!r} has class {t.cls!r}, which tier {target!r} excludes; "
                                    f"choose an eligible tier or amend its classes", tensor=name)
            needed, _ = slots.fit(target, name, allocation(name))
            if needed > free[target] + _REL_TOL:
                raise CapacityError(
                    f"tensor {name!r} ({needed:.4g} B reserved) "
                    f"is pinned to {target!r} with only {free[target]:.4g} B free"
                    + (f" after reserving {reserved_bytes[target]:.4g} B" if reserved_bytes.get(target) else ""),
                    tensor=name, eligible_tiers=(target,))
            put(name, target, reason)
    candidates = sorted((n for n in ordered if n in preferred and n not in home), key=lambda n: (-density(n), n))
    for name in candidates:
        levels = preferred[name]
        for lvl in levels:
            if eligible(name, lvl) and slots.fit(lvl, name, allocation(name))[0] <= free[lvl] + _REL_TOL:
                reason = "reuse-ranked placement" if lvl == levels[0] else f"spill from {levels[0]} by capacity or class"
                put(name, lvl, reason)
                break
        else:
            room = ", ".join(f"{lvl}: {free[lvl]:.4g} B free" if eligible(name, lvl) else
                             f"{lvl}: excludes {tensors[name].cls}" for lvl in levels)
            raise CapacityError(f"tensor {name!r} ({tensors[name].bytes:.4g} B) fits in no placement level ({room})",
                                tensor=name, eligible_tiers=tuple(lvl for lvl in levels if eligible(name, lvl)))
    for name in ordered:
        if name in home:
            continue
        t = tensors[name]
        kept_back = room if t.cls in ("recurrent_state", "kv_cache") else {}
        for m, spare in [(m, kept_back) for m in hw.memory] + [(m, {}) for m in hw.memory if kept_back]:
            if not eligible(name, m.name) or (m.name in auto_classes and t.cls not in auto_classes[m.name]):
                continue
            if slots.fit(m.name, name, allocation(name))[0] <= free[m.name] - spare.get(m.name, 0.0) + _REL_TOL:
                put(name, m.name, "nearest level with room" if m is hw.memory[0] else
                    "nearer levels full or disallowed")
                break
        else:
            caps = ", ".join(f"{m.name}: {free[m.name]:.4g}/{level_capacity(hw, m):.4g} B free" for m in hw.memory)
            total = sum(allocation(name) for name in tensors)
            extent = (f"the workload names {total:.4g} B of tensor extents per rank" if slots.values else
                      f"the workload needs {total:.4g} B resident per rank")
            raise CapacityError(
                f"tensor {name!r} ({t.cls}, {t.bytes:.4g} B) fits in no memory level of {hw.name!r} ({caps}); "
                f"{extent}. Adjust workload.parallelism, placement, tensor precision, or the tier capacities.",
                tensor=name, required_resident_bytes=None if slots.values else total,
                eligible_tiers=tuple(m.name for m in hw.memory if eligible(name, m.name)
                                     and (m.name not in auto_classes or t.cls in auto_classes[m.name])))
    return home, records, used


# ======================================================================================
# Collectives
# ======================================================================================

def _library_efficiency(hw: HardwareSpec, wl: Workload, kernels) -> None:
    """The sustained share of a matrix unit's peak that its GEMM library reaches (ComputeUnit.efficiency, key
    ``matmul.<format>`` or ``matmul``), on the unit's own time only: bytes still stream at the memory rate and energy still
    counts operations. The calibrated mapper already divides by it, on the whole kernel. A kernel of attention products is
    another library (FlashAttention) and is left out, as in _gemm_stream_floor; that floor is built on the datasheet peak,
    so a weight-streaming decode GEMM is not charged twice. Limit: on a unit that states both an efficiency and an input port
    (operand_ingress_bytes_per_s), port-bound time is divided too, which is too slow. No shipped chip states both.

    Opt-in: hardware meta ``library_efficiency: true``. Without it the stated efficiency stays with the calibrated mapper."""
    if hw.meta.get("library_efficiency") is not True:
        return
    from vlsr.mappers.builtin import CalibratedMapper
    units = {u.name: u for u in hw.compute if u.kind in MATRIX_KINDS and u.efficiency}
    for k in kernels:
        products = [wl.ops[i] for i in k.ops if wl.ops[i].kind == "matmul"]
        named = [name for name in k.units if name in units]
        if not products or not named or "calibrated" in k.mappers or any(
                str(op.stack_kind or op.fusion_kind or "").startswith("attention") for op in products):
            continue
        for name in named:
            key = CalibratedMapper.efficiency_key(products[0], units[name])
            if key is None or key == "default":
                continue
            eta = float(units[name].efficiency[key])
            if not 0 < eta <= 1:
                raise EvaluationError(f"compute.{name}.efficiency[{key!r}]: a share of the unit's peak, in (0, 1]")
            k.library_eff[name] = eta
            k.notes.append(f"library efficiency {key} = {eta:g} on {name}: its tensor time / {eta:g}")


def _kernel_loops(hw: HardwareSpec, wl: Workload, kernels) -> None:
    """GPU kernels timed by their own loops (vlsr/gpu_kernel_loops.py): FlashAttention, whose loop is the kernel's whole compute time (hardware
    meta attention_loops), and the whole-tile waves of a GEMM, a floor (gemm_tiles; its tiles run at the unit's stated efficiency)."""
    from vlsr import gpu_kernel_loops as loops
    entries, tiles = hw.meta.get("attention_loops"), hw.meta.get("gemm_tiles")
    tensor = next((u for u in hw.compute if u.kind == "tensor_core"), None)
    if not (entries or tiles) or tensor is None:
        return
    specs = loops.attention_specs(entries or ())
    if tiles:
        loops.check("gemm_tiles", tiles, loops.GEMM_FIELDS)
    hz = tensor.freq_ghz * 1e9
    for k in kernels:
        products = [wl.ops[i] for i in k.ops if wl.ops[i].kind == "matmul"]
        if not products or tensor.name not in k.units or "attention_schedule" in k.floor_s:
            continue
        first, family = products[0], {str(kind) for op in products for kind in (op.stack_kind, op.fusion_kind) if kind}
        way = "backward" if "attention_bwd" in family else "forward" if "attention" in family and first.phase == "train_fwd" else None
        if specs and way:
            spec = specs.get((way, int(first.k or 0)))
            if spec is None or not (first.m and first.n):
                k.notes.append(f"attention_loops has no {way} kernel for heads of {first.k}: not applied to this kernel")
                continue
            # Rows are a query group's heads times the length. The IR gives the mean key count: the length, or under a causal mask (L + 1) / 2
            # rounded up. A window mask fits neither.
            rows, keys = int(first.m), int(first.n)
            causal = rows % keys != 0
            length = 2 * keys - 2 if causal else keys
            if length <= 0 or rows % length:
                k.notes.append("attention_loops: neither a full nor a causal mask: not applied to this kernel")
                continue
            heads = round(first.count * first.m / length)
            seconds = loops.attention_makespan(heads, length, spec["block_m"], spec["block_n"], spec["loop_cycles"], spec["block_cycles"], spec["sms"],
                                               causal, way == "forward", spec["blocks_per_sm"], spec["causal_block_cycles"]) / hz
            k.floor_s["attention_blocks"] = seconds
            # The published speeds hold the softmax too: units that sum to more than the loop are scaled to it.
            busy = sum(k.comp_cycles_s.values())
            if busy > seconds and not k.includes_memory_time:
                k.library_eff.update(dict.fromkeys(k.comp_cycles_s, busy / seconds))
            k.notes.append(f"{way} attention: {heads} heads of {first.k}, {spec['block_m']} x {spec['block_n']} blocks on {spec['sms']} SMs: "
                           f"{seconds * 1e6:.1f} us")
        elif (tiles and len(products) == 1 and not any(f.startswith("attention") for f in family) and first.compute_fmt in ("bf16", "fp16")
              and "calibrated" not in k.mappers and first.n and first.k and max(first.count, 1) == 1 and (first.m or 0) >= loops.SMALLEST_ROWS):
            # One product at a time: the sweeps and the blind runs hold no batched one, and the batched ones here (a recurrence's 64-token
            # chunks) run flash-linear-attention's own kernels, not cuBLAS.
            cycles = loops.gemm_cycles(1, first.m, first.n, first.k, float(tiles["wave_cycles"]), int(tiles["sms"]),
                                       float(tiles["macs_per_sm_cycle"])) / k.library_eff.get(tensor.name, 1.0)
            k.floor_s["gemm_tiles"] = cycles / hz


def _attention_schedule(hw: HardwareSpec, wl: Workload, kernels) -> None:
    """Attention over whole prompts, forward and backward, timed by its published tile loop with the units overlapping as that kernel lets them (hardware meta
    attention_schedule; vlsr/gpu_attention_schedule.py). Each unit's term becomes its busy time in that loop. Bytes and energy do not change. Absent field: no change."""
    spec = hw.meta.get("attention_schedule")
    tensor = next((u for u in hw.compute if u.kind == "tensor_core"), None)
    if not spec or tensor is None:
        return
    from vlsr import gpu_attention_schedule as schedule
    schedule.check(spec)
    hz = tensor.freq_ghz * 1e9
    for k in kernels:
        first = next((wl.ops[i] for i in k.ops if wl.ops[i].kind == "matmul"), None)
        if first is None or tensor.name not in k.units or not (first.m and first.n and first.k):
            continue
        family = {str(kind) for i in k.ops for kind in (wl.ops[i].stack_kind, wl.ops[i].fusion_kind) if kind}
        way = "backward" if "attention_bwd" in family else "forward" if "attention" in family and first.phase in ("prefill", "train_fwd") else None
        if way is None:
            continue
        # The mean number of keys a row scores, from the exact FLOPs (the IR rounds it): the length, or (length + 1) / 2 under a causal mask.
        rows, keys = int(first.m), first.flops / (2.0 * max(first.count, 1) * first.m * first.k)
        length = round(2 * keys - 1)
        causal = length > 0 and abs(2 * keys - 1 - length) < 1e-6 and rows % length == 0
        length = length if causal else round(keys)
        loop = schedule.kernel(spec, way, int(first.k), causal)
        if loop is None or length <= 0 or rows % length or first.compute_fmt not in ("bf16", "fp16", "fp8_e4m3", "fp8_e5m2"):
            k.notes.append(f"attention_schedule: no {way} kernel for heads of {first.k}, {rows} rows of {keys:g} keys, {first.compute_fmt}: not applied")
            continue
        heads = round(first.count * rows / length)
        out = schedule.attention_cycles(spec, loop, heads, length, causal, str(first.compute_fmt).startswith("fp8"))
        k.floor_s["attention_schedule"] = out["cycles"] / hz
        busy = {u: c / hz for u, c in out["busy"].items()}
        for u in hw.compute:
            if u.name in k.comp_cycles_s:
                rates = u.vector_rates or {}
                own = busy["tensor"] if u.name == tensor.name else max(busy["exponential"] if "exp" in rates else 0.0, busy["fp32"] if "fma" in rates else 0.0)
                if own:
                    k.library_eff[u.name] = k.comp_cycles_s[u.name] / own
        k.overlap_units = True
        k.scheduled_levels = frozenset(m.name for m in hw.memory if m.scope == "per_unit")          # the loop holds the processor's own copies
        k.memory_paths = tuple(path for path in k.memory_paths if path.tier not in k.scheduled_levels)
        k.notes.append(f"{way} attention schedule: {heads} heads of {first.k}, {length} tokens, {loop['loop']}, {loop['block_m']} x {loop['block_n']} blocks: "
                       f"{out['cycles'] / hz * 1e6:.1f} us; busy " + ", ".join(f"{u} {s / (out['cycles'] / hz):.0%}" for u, s in busy.items()))


CHUNK_LOOP_FIELDS = ("chunk_us", "chunk_tokens", "source")


def _recurrent_chunk_loop(hw: HardwareSpec, wl: Workload, kernels) -> None:
    """The depth of a chunked Gated DeltaNet prefill (hardware meta recurrent_chunk_loop {chunk_us, chunk_tokens, source}; docs/results/recurrent_prefill_depth.md).

    The released state kernel walks a sequence's chunks in order, each reading the state the last one left, so however many processors are idle it takes chunks x chunk_us. The IR has
    that kernel as two operations, the read of the state at k (chunk_state_k) and its update (chunk_state_update); the update carries what the loop takes beyond the read. Absent field: no change."""
    spec = hw.meta.get("recurrent_chunk_loop")
    if not spec:
        return
    if set(spec) != set(CHUNK_LOOP_FIELDS) or not (float(spec["chunk_us"]) > 0 and int(spec["chunk_tokens"]) > 0):
        raise EvaluationError(f"hardware.meta.recurrent_chunk_loop: give exactly {', '.join(CHUNK_LOOP_FIELDS)}, both numbers positive")
    tokens = int((wl.meta.get("scenario") or {}).get("seq_len") or 0)
    single = {wl.ops[k.ops[0]].name: k for k in kernels if len(k.ops) == 1}
    for name, k in single.items():
        op = wl.ops[k.ops[0]]
        read = single.get(name.removesuffix("update") + "k")
        if not name.endswith(".chunk_state_update") or op.phase not in ("prefill", "train_fwd") or read is None or op.k != int(spec["chunk_tokens"]):
            continue
        loop = math.ceil(tokens / int(spec["chunk_tokens"])) * float(spec["chunk_us"]) * US
        k.floor_s["chunk_depth"] = max(0.0, loop - sum(read.comp_cycles_s.values()) - read.fixed_s - k.fixed_s)
        k.notes.append(f"state loop: {tokens} tokens in chunks of {spec['chunk_tokens']}, one after another at {spec['chunk_us']} us: {loop * 1e6:.1f} us with chunk_state_k")


def _optimizer_launches(hw: HardwareSpec, wl: Workload, kernels) -> None:
    """A fused optimizer launches a few kernels over all parameters, not one a tensor (hardware meta optimizer_launch): each AdamW op keeps
    its bytes and arithmetic and carries only the launches that begin at it."""
    spec = hw.meta.get("optimizer_launch")
    if not spec:
        return
    from vlsr import gpu_kernel_loops as loops
    loops.check("optimizer_launch", spec, loops.OPTIMIZER_FIELDS)
    steps = [k for k in kernels if len(k.ops) == 1 and wl.ops[k.ops[0]].phase == "optimizer" and wl.ops[k.ops[0]].name.endswith((".adamw", ".sgdm", ".lion"))]
    elements = [float((wl.ops[k.ops[0]].m or 1) * (wl.ops[k.ops[0]].n or 1)) for k in steps]
    for k, begun in zip(steps, loops.optimizer_launches(elements, int(spec["chunk_elements"]), int(spec["tensors"]), int(spec["chunks"]))):
        k.extra_kernels = begun - 1.0


GEMM_STREAM_FIELDS = ("eta_stream", "beta_tensor", "level", "source")


def _gemm_stream_floor(hw: HardwareSpec, wl: Workload, kernels) -> None:
    """Weight-streaming GEMMs as a GPU's library runs them (hardware meta gemm_stream {eta_stream, beta_tensor,
    level, source}; docs/predictions/a100_gemm_stream.md): a single-matmul kernel on a tensor_core unit that reads a
    weight tensor from ``level`` takes at least H / eta_stream + beta_tensor x C, H = its bytes at that level at the
    level's stream rate, C = its flops at the datasheet tensor peak of its format. Absent field: no change."""
    spec = hw.meta.get("gemm_stream")
    if not spec:
        return
    if set(spec) != set(GEMM_STREAM_FIELDS):
        raise EvaluationError(f"hardware.meta.gemm_stream: give exactly {sorted(GEMM_STREAM_FIELDS)}")
    eta, beta = float(spec["eta_stream"]), float(spec["beta_tensor"])
    if not (0 < eta <= 1 and beta >= 0):
        raise EvaluationError("hardware.meta.gemm_stream: eta_stream in (0, 1], beta_tensor >= 0")
    level = next((lv for lv in hw.memory if lv.name == spec["level"]), None)
    if level is None or not level.bandwidth_bytes_per_s:
        raise EvaluationError(f"hardware.meta.gemm_stream.level: no memory level {spec['level']!r} with a bandwidth")
    rate = level.bandwidth_bytes_per_s * (level.stream_efficiency or 1.0)
    tensor = {u.name for u in hw.compute if u.kind == "tensor_core"}
    peaks = {(row["fmt"], unit): float(row["value"]) * 1e12 for row in hw.meta.get("datasheet_peaks", ())
             for unit in row.get("units", ()) if str(row.get("unit", "")).upper().endswith("FLOPS")}
    for k in kernels:
        if len(k.ops) != 1 or not tensor & set(k.units):
            continue
        op = wl.ops[k.ops[0]]
        if op.kind != "matmul" or (op.stack_kind or op.fusion_kind) == "attention":
            continue
        if not any(a.tensor.cls in ("weight", "embedding_table") and a.read_bytes for a in op.accesses):
            continue
        traffic = k.access.get(spec["level"], {})
        h = sum(tr.read_bytes + tr.write_bytes for tr in traffic.values()) / rate
        unit = next(u for u in k.units if u in tensor)
        peak = peaks.get((op.compute_fmt, unit))
        if not h or peak is None:
            continue
        k.floor_s["gemm_stream"] = h / eta + beta * op.flops / peak
        k.notes.append(f"gemm_stream: weights at {eta:g} of the {spec['level']} stream rate, {beta:g} of the "
                       f"tensor time exposed: floor {k.floor_s['gemm_stream'] * 1e6:.2f} us")


def _decode_attention_waves(hw: HardwareSpec, wl: Workload, kernels, skip_terms) -> None:
    """Under-filled last wave of a GPU's FlashAttention decode kernel (hardware meta decode_attention_tiling;
    vlsr/gpu_decode_attention.py): added to the kernel holding each layer's QK^T, as kernel_fixed time."""
    spec = hw.meta.get("decode_attention_tiling")
    if not spec or "kernel_fixed" in skip_terms:
        return
    from vlsr import gpu_decode_attention as gda

    gda.check(spec)
    tensor = next((u for u in hw.compute if u.kind == "tensor_core"), None)
    level = next((lv for lv in hw.memory if lv.name == spec["kv_level"]), None)
    if tensor is None or level is None or not level.bandwidth_bytes_per_s:
        raise EvaluationError("hardware.meta.decode_attention_tiling needs a tensor_core unit and its kv_level")
    sms, smem = int(spec["sms"]), float(spec["smem_per_sm_bytes"])
    rate = level.bandwidth_bytes_per_s * (level.stream_efficiency or 1.0)
    layer_kv: Dict[str, float] = {}
    for op in wl.ops:
        if op.kind == "matmul" and op.phase == "decode" and (op.stack_kind or op.fusion_kind) == "attention":
            layer = op.name.rsplit(".", 1)[0]
            layer_kv[layer] = layer_kv.get(layer, 0.0) + sum(a.read_bytes for a in op.accesses
                                                             if a.tensor.cls == "kv_cache")
    seen = set()
    for k in kernels:
        # A prompt (opt-in, `prompt: true` in the same entry): every block of the causal triangle costs the kernel's loop time on its SM.
        first = None if spec.get("prompt") is not True else next((wl.ops[i] for i in k.ops if wl.ops[i].kind == "matmul" and wl.ops[i].phase == "prefill"
                      and (wl.ops[i].stack_kind or wl.ops[i].fusion_kind) == "attention"), None)
        if first is not None and tensor.name in k.units and first.m and first.n and first.k:
            blocks = gda.prompt_blocks(rows=first.count, q_rows=first.m, keys=first.n, head_dim=first.k, flops=first.flops,
                                       block_m=int(spec["block_m"]), block_n=int(spec["block_n"]))
            k.floor_s["attention_blocks"] = blocks * float(spec["block_loop_cycles"]) / (sms * tensor.freq_ghz * 1e9)
            k.notes.append(f"prompt attention: {blocks:,.0f} blocks x {spec['block_loop_cycles']:g} cycles over {sms} SMs: "
                           f"floor {k.floor_s['attention_blocks'] * 1e6:.1f} us")
        for i in k.ops:
            op = wl.ops[i]
            layer = op.name.rsplit(".", 1)[0]
            if (op.kind != "matmul" or op.phase != "decode" or (op.stack_kind or op.fusion_kind) != "attention"
                    or layer in seen or not layer_kv.get(layer)):
                continue
            seen.add(layer)          # the layer's first attention matmul is QK^T: m = q rows, n = keys, k = head dim
            elem = layer_kv[layer] / (2.0 * op.count * op.n * op.k)
            res = gda.last_wave_extra_s(spec, rows=int(op.count), q_rows=int(op.m), seqlen_k=int(op.n),
                                        head_dim=int(op.k), elem_bytes=elem, kv_bytes=layer_kv[layer], sms=sms,
                                        smem_per_sm=smem, clock_hz=tensor.freq_ghz * 1e9, level_rate=rate)
            if res and res["extra_s"] > 0:
                k.fixed_s += res["extra_s"]
                k.notes.append(f"decode attention last wave: {res['last_wave_ctas']} of {res['ctas']} CTAs "
                               f"({res['splits']} splits, {res['ctas_per_sm']} per SM) at "
                               f"{res['cta_rate'] / 1e9:.1f} GB/s each: +{res['extra_s'] * 1e6:.1f} us")


def _collective_info(wl: Workload) -> Dict[str, Dict[str, Any]]:
    return wl.meta.get("collectives") or {}


def _collective_group(op: Op, wl: Workload, chips: int, warnings: List[str]) -> int:
    info = _collective_info(wl).get(op.name) or {}
    if info.get("group_size"):
        return int(info["group_size"])
    par = _parallelism(wl)
    if op.collective == "all_to_all" and par.get("ep", 1) > 1:
        g = par["ep"]
    elif op.collective == "p2p":
        g = 2
    elif par.get("tp", 1) > 1:
        g = par["tp"]
    elif par.get("dp", 1) > 1:
        g = par["dp"]
    else:
        g = chips
    msg = (f"collective group size for {op.collective} inferred as {g} from the parallelism "
           f"(no wl.meta['collectives'][op].group_size)")
    if msg not in warnings:
        warnings.append(msg)
    return g


def _validate_fabric_collective(hw: HardwareSpec, ic: Any, group: int) -> None:
    """Require a physical group the current collective model can embed."""
    hierarchy = hw.system.collective_hierarchy
    topology, installed = ic.topology, hw.system.chips
    if hierarchy:
        local = hierarchy["ranks_per_package"]
        if group <= local:
            topology, installed = hierarchy["within"]["topology"], local
        elif group % local == 0:
            group, installed = group // local, installed // local
        else:
            raise EvaluationError(f"collective group of {group} ranks cannot fill {local}-rank packages; "
                                  "adjust workload.parallelism or system.chips_per_package")
    if topology == "mesh2d":
        raise EvaluationError("mesh collectives need an explicit hop and routing model; choose a ring, "
                              "switch or fully connected system for throughput evaluation")
    if (topology in ("torus2d", "torus3d") and group < installed) or (topology == "ring" and 2 < group < installed):
        raise EvaluationError(f"{group} collective ranks on a {topology} with {installed} installed ranks lack "
                              "a specified physical route; use the full group or change the network topology")


# ======================================================================================
# Report
# ======================================================================================

@dataclass
class OpRecord:
    name: str                       # op name, or fusion group name for a fused kernel
    kind: str                       # op kind, or "fused"
    phase: str
    layer: Optional[int]
    units: List[str]
    compute_fmt: str
    flops: float
    time_s: float                   # duration of this kernel (at the final throttle factor)
    start_s: float
    energy_j: float
    bound_by: str                   # "compute:<unit>[:<class>]", "memory:<lvl>", "link:<name>", "interconnect", "latency"
    utilization: float              # useful / peak compute over the kernel duration
    terms_s: Dict[str, float]       # every time term (compute, memory, link, interconnect)
    bytes_by_level: Dict[str, float]
    energy_by_component: Dict[str, float]
    ops: List[str] = field(default_factory=list)   # member ops of a fused kernel
    notes: List[str] = field(default_factory=list)
    # Every modelling choice behind this kernel's numbers: aspect -> {model, status}, with
    # status validated / calibrated / first-order-unvalidated.
    models: Dict[str, Dict[str, str]] = field(default_factory=dict)
    mapper: str = ""                                   # mapper(s) that produced the compute cycles
    backends: Dict[str, str] = field(default_factory=dict)   # cost-backend slot -> backend used here
    clock_factor: Optional[float] = None   # compute clock / nominal this kernel ran at (power limit, throttle)
    # Non-overlapped kernels: staging level -> the home level whose stream its staging copy pipelined
    # with (max instead of sum; energy unchanged). Empty when nothing was staged or the kernel overlaps.
    pipelined_staging: Dict[str, str] = field(default_factory=dict)
    missing_energy: Tuple[str, ...] = ()
    bytes_by_link: Dict[str, Dict[str, float]] = field(default_factory=dict)
    collective_by_link: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    physical_floor: Optional[Dict[str, Any]] = None
    tile_plans: Dict[str, TilePlan] = field(default_factory=dict)
    native_gemms: List[str] = field(default_factory=list)
    operand_ingress: Dict[str, Dict[str, float]] = field(default_factory=dict)
    mapping_fallbacks: Dict[str, str] = field(default_factory=dict)
    vector_mapping_fallbacks: Dict[str, str] = field(default_factory=dict)
    vector_search_members: Tuple[str, ...] = ()
    mapped_traffic: Dict[str, Dict[str, LevelTraffic]] = field(default_factory=dict)
    addressed_request_order: Dict[str, tuple] = field(default_factory=dict)
    stationary_register_loads: Dict[str, Dict[str, Union[float, str, None]]] = field(default_factory=dict)
    memory_completion: Optional[Dict[str, Any]] = None
    path_costs: Dict[str, Any] = field(default_factory=dict)
    indexed_read_service: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class LevelUsage:
    name: str
    location: str
    capacity_bytes: float
    used_bytes: float
    n_tensors: int
    bytes_moved: float
    energy_j: Optional[float]
    reserved_staging_bytes: float = field(default_factory=float)
    reserved_scratch_bytes: float = field(default_factory=float)
    # A stitched wafer binds on its fullest reticle: own and co-resident bytes there plus an even share of buffers.
    busiest_reticle_bytes: Optional[float] = None
    reticle_capacity_bytes: Optional[float] = None


def _sampler_line(report) -> Optional[str]:
    """One line when the default sampler, not the model, sets a GPU's decode step (vlsr/gpu_sampler.py)."""
    from vlsr.gpu_sampler import short

    return short(report.ops, report.time_by_component)


@dataclass
class Report:
    hardware: str
    workload: str
    phase: str
    batch: int                      # PER REPLICA: sequences one data-parallel replica runs (Workload.batch)
    seq_len: int
    tokens_per_step: int            # SYSTEM-wide tokens per step (all replicas)
    chips: int
    step_time_s: float
    chip_energy_j: Optional[float]  # mean active-chip energy, one step
    system_energy_j: Optional[float]  # active chips and any modeled external resources, one step
    tokens_per_s: Optional[float]
    tokens_per_j: Optional[float]
    j_per_token: Optional[float]
    power_w: Optional[float]        # one chip
    system_power_w: Optional[float]
    power_on_die_w: float
    power_density_w_mm2: Optional[float]
    throttle_factor: float
    thermal_policy: str
    feasible: Optional[bool]
    time_by_component: Dict[str, float]
    energy_by_component: Optional[Dict[str, float]]  # one chip, one step
    unit_busy_s: Dict[str, float]
    ops: List[OpRecord]
    residency: List[ResidencyRecord]
    levels: List[LevelUsage]
    warnings: List[str]
    provenance: Dict[str, Any]
    options: Dict[str, Any]
    # Step-level modelling choices (residency, schedule, thermal, ...): aspect -> {model, status}.
    model_status: Dict[str, Dict[str, str]] = field(default_factory=dict)
    # Every stated assumption (spec `assumptions:`) on a record this run used, with its
    # elasticities: {path, value, justification, d_log_tokj, d_log_toks, exercised}.
    assumptions_used: List[Dict[str, Any]] = field(default_factory=list)
    default_assumptions: List[Dict[str, Any]] = field(default_factory=list)
    asserted: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    unpublished_inputs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Overall status: share of kernel time by weakest model status, assumption count, one line.
    validation_status: Dict[str, Any] = field(default_factory=dict)
    # What the numbers leave out because the hardware does not state it (static power, launch, ...).
    excludes: List[str] = field(default_factory=list)
    thermal_checked: bool = False
    launch_overhead_s: float = field(default_factory=float)   # step time added by kernel launches
    # Pipeline parallelism: stage time, bubble factor applied to step time, per-token latency.
    pipeline: Dict[str, Any] = field(default_factory=dict)
    # Which cost terms these numbers include (static_power, launch, latency, staging, thermal):
    # records may only be compared when their terms match (run.pareto_front enforces it).
    terms: Dict[str, bool] = field(default_factory=dict)
    # What each cost term covers, by category, comparable across hardware: static power per
    # compute / memory / links ("all" | "some" | "none", or "package" for a package figure), launch
    # and minimum kernel time per unit, the other terms on / off. Sweeps and Pareto fronts refuse
    # records whose coverage differs (run.term_signature).
    term_coverage: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    batch_system: int = field(default_factory=int)              # SYSTEM batch: all dp replicas together
    dp_replicas: int = field(default_factory=int)               # data-parallel replicas (batch_system / batch)
    # The thermal backend's account at the final operating point (w_per_mm2: density and cap;
    # hotspot: hottest junction per limit key, limiting key and margin, power on/off the stack).
    thermal_detail: Dict[str, Any] = field(default_factory=dict)
    # Clock each compute unit ran at (nominal x throttle_factor) and what lowered it
    # ("power limit", "thermal limit"); the board power limit applied (None = not modelled).
    # compute clock per unit, weighted by the time its kernels ran (per-kernel power limits clock
    # kernels differently), and the lowest clock any of its kernels ran at
    effective_clock_ghz: Dict[str, float] = field(default_factory=dict)
    min_clock_ghz: Dict[str, float] = field(default_factory=dict)
    clock_limited_by: List[str] = field(default_factory=list)
    clock_domains: Dict[str, Any] = field(default_factory=dict)
    _off_core_clock_factor: float | None = None
    clock_bandwidth_paths: Dict[str, Any] = field(default_factory=dict)
    power_limit_w: Optional[float] = None
    # Host vs device: host time issuing kernels (eager: launch cost x kernels; graph: one
    # launch), share of the step some kernel is running, and GPU kernels launched per step.
    host_issue_s: float = field(default_factory=float)
    gpu_busy_fraction: float = field(default_factory=float)
    kernels_per_step: float = field(default_factory=int)   # non-integer when a stack states expected launches
    host_syncs: int = field(default_factory=int)   # host waits for the GPU per step (stack entries' `sync`)
    stack: Optional[str] = None             # software-stack profile applied (None = compulsory bytes)
    # Idle (leakage) power of memory levels the step does not use, W by level: charged (the
    # hardware is present) and shown apart (energy_by_component "static:unused_levels").
    idle_unused_levels_w: Dict[str, float] = field(default_factory=dict)
    infeasibility_reasons: List[str] = field(default_factory=list)
    # Device service diagnostics from actual, final per-kernel DRAM access patterns.
    dram_timing: Dict[str, Any] = field(default_factory=dict)
    path_costs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    physical_floor: Optional[Dict[str, Any]] = None
    memory_completion: Optional[Dict[str, Any]] = None
    hardware_cache: Dict[str, Any] = field(default_factory=dict)
    fixed_operation_time: Optional[Dict[str, Any]] = None
    software_control: Optional[Dict[str, Any]] = None

    metric_coverage: Dict[str, List[str]] = field(default_factory=dict)
    board_power_constraint: Optional[Dict[str, Any]] = None
    thermal_constraint: Optional[Dict[str, Any]] = None

    missing_energy: Tuple[str, ...] = ()
    expert_routing: Optional[Dict[str, Any]] = None
    expert_residency_by_lane: Tuple[Tuple[ResidencyRecord, ...], ...] = ()
    pipeline_idle_w: Dict[str, float] = field(default_factory=dict)
    _compact_memory_trace: bool = field(default=False, repr=False)
    _dynamic_energy_j: Optional[float] = field(default=None, repr=False)

    def expert_status(self) -> Dict[str, Any]:
        if self.expert_routing is None:
            return {}
        return {key: self.expert_routing[key] for key in ("feasibility_status", "unverified_reasons",
                                                        "precision_status", "precision_reasons",
                                                        "expected_step_standard_error_s", "step_time_upper_bound_s",
                                                        "step_time_lower_bound_s", "mean_step_time_interval_s",
                                                        "slo_service_margin_s")}

    def with_sram_temperature_status(self):
        failures = self.thermal_detail.get("sram_temperature_failures")
        if not failures:
            return self
        reasons = list(dict.fromkeys(row["reason"] for row in failures))
        if self.feasible is not False:
            self.feasible = None
            self.thermal_detail.update(status="unqualified SRAM temperature",
                                       reason="The thermal map describes a diagnostic operating point.")
        if basis := self.thermal_detail.get("logic_energy", {}).get("nominal_components"):
            basis["sram"] = "SRAM access at the modeled temperature is outside the qualified measurement range."
        if feedback := self.thermal_detail.get("component_service_feedback"):
            feedback["status"] = "unqualified SRAM temperature"
        self.thermal_detail["power_scope"] = "Diagnostic power map at the attempted operating point."
        self.tokens_per_s = self.tokens_per_j = self.j_per_token = None
        self.thermal_checked = self.terms["thermal"] = self.terms["static_power"] = False
        self.term_coverage["thermal"] = ("off",)
        self.model_status["thermal"]["model"] = "Unqualified SRAM temperature; diagnostic thermal map"
        for metric in ("step_energy", "board_power", "die_power", "power_density"):
            self.metric_coverage[metric] = list(dict.fromkeys((*self.metric_coverage.get(metric, ()), *reasons)))
        if self.expert_routing is not None:
            self.expert_routing["nominal_feasible"] = False
            if self.feasible is None:
                self.expert_routing["feasibility_status"] = "unverified"
            self.expert_routing["unverified_reasons"] = list(dict.fromkeys(
                (*self.expert_routing["unverified_reasons"], *reasons)))
        return self

    def to_dict(self) -> Dict[str, Any]:
        from vlsr.hardware_coverage import report_metrics

        data = dataclasses.asdict(self, dict_factory=_report_fields)
        if data.pop("_compact_memory_trace"):
            for op in data["ops"]:
                for event in (op["memory_completion"] or {}).get("paths", ()):
                    for key in ("first_beat_service_s", "tail_after_release_s"):
                        event.pop(key, None)
                    for stage in event["stages"]:
                        for key in ("clock_domain", "beat_service_s", "clock_ghz", "basis"):
                            stage.pop(key, None)
        data.pop("metric_coverage")
        if not self.hardware_cache:
            data.pop("hardware_cache")
        data.pop("expert_residency_by_lane")
        data.pop("clock_bandwidth_paths")
        data.pop("_off_core_clock_factor")
        if not self.clock_domains:
            data.pop("clock_domains")
        for record in data["residency"]:
            for optional in ("kv_page_range", "expert_shard", "rotary_position_range"):
                if record[optional] is None:
                    record.pop(optional)
        data.pop("pipeline_idle_w")
        data.pop("_dynamic_energy_j")
        for op in data["ops"]:
            if not op["path_costs"]:
                op.pop("path_costs")
        if self.expert_routing is None:
            data.pop("expert_routing")
            data.pop("missing_energy")
        else:
            data.update(self.expert_status())
        from vlsr.thermal import sram_temperature_status

        data.update(sram_temperature_status((self.thermal_detail,)))
        if not self.default_assumptions:
            data.pop("default_assumptions")
        if not self.asserted:
            data.pop("asserted")
        data.update(self.vendor_coverage())
        if not self.unpublished_inputs:
            data.pop("unpublished_inputs")
        for field_name in ("board_power_constraint", "thermal_constraint"):
            if data[field_name] is None:
                data.pop(field_name)
        return report_metrics(data, self.metric_coverage)

    def vendor_coverage(self):
        from vlsr.unpublished import STATIC_POWER

        if not self.unpublished_inputs:
            return {}
        data = {"unpublished_inputs": self.unpublished_inputs}
        active = {path for path, row in self.unpublished_inputs.items() if row["status"] == "unavailable"}
        missing = self.metric_coverage.get("dynamic_energy", [])
        if STATIC_POWER in active or active.intersection(self.metric_coverage.get("step_energy", ())):
            subtotal = self._dynamic_energy_j
            data["dynamic_energy"] = {
                "scope": "partial dynamic" if missing else "dynamic-only",
                "chip_energy_j": subtotal if not missing or subtotal else None,
                "missing": missing,
            }
        return data

    def unchecked_constraints(self):
        return {key: getattr(self, key) for key in ("board_power_constraint", "thermal_constraint")
                if getattr(self, key) is not None}

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), default=_json_default, **kw)

    def summary(self) -> Dict[str, Any]:
        """Headline numbers only (what sweeps store per point)."""
        from vlsr.hardware_coverage import report_metrics
        from vlsr.thermal import sram_temperature_status

        return report_metrics({
            "hardware": self.hardware, "workload": self.workload, "phase": self.phase, "batch": self.batch,
            "batch_per_replica": self.batch, "batch_system": self.batch_system, "dp_replicas": self.dp_replicas,
            "tokens_per_step_system": self.tokens_per_step,
            "seq_len": self.seq_len, "chips": self.chips, "tokens_per_s": self.tokens_per_s,
            "tokens_per_j": self.tokens_per_j, "j_per_token": self.j_per_token, "step_time_s": self.step_time_s,
            "power_w": self.power_w, "power_on_die_w": self.power_on_die_w,
            "power_density_w_mm2": self.power_density_w_mm2,
            "throttle_factor": self.throttle_factor, "feasible": self.feasible,
            "energy_by_component": self.energy_by_component, "time_by_component": self.time_by_component,
            "residency_by_level": {lv.name: lv.used_bytes for lv in self.levels},
            "reservations_by_level": {lv.name: {"staging_bytes": lv.reserved_staging_bytes,
                                                "scratch_bytes": lv.reserved_scratch_bytes}
                                      for lv in self.levels},
            "terms": self.terms, "term_coverage": self.term_coverage, "pipeline": self.pipeline,
            "model_status": self.model_status, "mapping_status": mapping_status_summary(self),
            "validation_status": self.validation_status, "assumptions_used": self.assumptions_used,
            **({"default_assumptions": self.default_assumptions} if self.default_assumptions else {}),
            **({"asserted": self.asserted} if self.asserted else {}),
            **self.vendor_coverage(),
            "excludes": self.excludes, "thermal_checked": self.thermal_checked,
            "thermal_detail": {k: v for k, v in self.thermal_detail.items()
                               if k not in ("stack_sources", "stack_assumptions")},
            "effective_clock_ghz": self.effective_clock_ghz, "min_clock_ghz": self.min_clock_ghz,
            "clock_limited_by": self.clock_limited_by,
            **({"clock_domains": self.clock_domains} if self.clock_domains else {}),
            **self.unchecked_constraints(),
            "host_issue_s": self.host_issue_s, "gpu_busy_fraction": self.gpu_busy_fraction,
            "kernels_per_step": self.kernels_per_step, "host_syncs": self.host_syncs, "stack": self.stack,
            "idle_unused_levels_w": self.idle_unused_levels_w,
            "infeasibility_reasons": self.infeasibility_reasons,
            "dram_timing": self.dram_timing,
            "memory_completion": self.memory_completion,
            **({"hardware_cache": self.hardware_cache} if self.hardware_cache else {}),
            "warnings": self.warnings,
            **({"lookup_tables": self.provenance["lookup_tables"]} if "lookup_tables" in self.provenance else {}),
            **({"sampler_note": line} if self.phase == "decode" and (line := _sampler_line(self)) else {}),
            **self.expert_status(),
            **sram_temperature_status((self.thermal_detail,)),
            **({"expert_routing": self.expert_routing} if self.expert_routing is not None else {}),
        }, self.metric_coverage)

    def format(self, top: int = 10) -> str:
        return format_report(self, top=top)


def mapping_status_summary(r: "Report") -> Dict[str, float]:
    """Share of step kernel-time by validation status of the models behind each kernel
    (a kernel counts at its weakest status)."""
    order = [UNVALIDATED, CALIBRATED, VALIDATED]
    out: Dict[str, float] = {}
    tot = sum(o.time_s for o in r.ops) or 1.0
    for o in r.ops:
        sts = [m["status"] for m in o.models.values()] or [UNVALIDATED]
        worst = min(sts, key=lambda x: order.index(x) if x in order else -1)
        out[worst] = out.get(worst, 0.0) + o.time_s / tot
    return out


_OPTIONAL_REPORT_FIELDS = ("independent_lines", "addressed_request_order", "clock_pj_per_cycle",
                           "vector_instructions", "vector_resources", "vector_resource_width",
                           "indexed_read_service")


def _report_fields(items):
    """Keep optional addressed traffic and unused compute-unit terms out of reports that do not use them."""
    return {key: value for key, value in items if key not in _OPTIONAL_REPORT_FIELDS or value}


def _json_default(o: Any) -> Any:
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o, dict_factory=_report_fields)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


# ======================================================================================
# Provenance
# ======================================================================================

def hardware_sources(hw: HardwareSpec) -> Dict[str, str]:
    """Every ``source`` string in the spec, keyed by dotted path."""
    from vlsr.hardware_coverage import PACKAGE_STATIC_RESIDUAL_PATH

    out: Dict[str, str] = {}
    for u in hw.compute:
        if u.source:
            out[f"compute.{u.name}"] = u.source
    for m in hw.memory:
        if m.source:
            out[f"memory.{m.name}"] = m.source
    for k, l in hw.links.items():
        if l.source:
            out[f"links.{k}"] = l.source
        if l.derived_from:
            out[f"links.{k}.derived_from"] = json.dumps(l.derived_from, default=str, sort_keys=True)
    for key, obj in (("package", hw.package), ("thermal", hw.thermal), ("fusion", hw.fusion),
                     ("system", hw.system), ("system.interconnect", hw.system.interconnect)):
        if getattr(obj, "source", ""):
            out[key] = obj.source
    ta = hw.meta.get("thermal_attribution") or {}
    if ta.get("source"):
        out["meta.thermal_attribution"] = ta["source"]
    residual = ta.get("package_static_residual") or {}
    if residual.get("source"):
        out[PACKAGE_STATIC_RESIDUAL_PATH] = residual["source"]
    return out


_GIT_ANSWER_S = 10
_GIT_OVERLOAD_WAIT_S = 60


def _git(repo, *args):
    """One git answer. A call that times out on an overloaded host (one-minute load above its usable
    cores) is asked again until ``_GIT_OVERLOAD_WAIT_S``; on a host with spare cores a silent git is a hang."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    start = time.monotonic()
    while True:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                                  timeout=_GIT_ANSWER_S).stdout.strip()
        except subprocess.TimeoutExpired:
            load = os.getloadavg()[0]
            if load <= cores or time.monotonic() - start >= _GIT_OVERLOAD_WAIT_S:
                raise TimeoutError(f"git {args[0]} did not answer within the {_GIT_ANSWER_S} s host hang guard "
                                   f"(one-minute load {load:.0f} on {cores} cores); no result is published") from None


def git_info(repo: Optional[Path] = None) -> Dict[str, Any]:
    repo = repo or Path(__file__).resolve().parents[1]
    try:
        sha = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
        return {"sha": sha or None, "dirty": dirty}
    except TimeoutError:  # a stalled git would publish no commit
        raise
    except Exception as e:  # pragma: no cover - git missing
        return {"sha": None, "dirty": None, "error": str(e)}


_GIT_CACHE: Dict[str, Any] = {}


def tool_versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "yaml"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    return out


# ======================================================================================
# The evaluator
# ======================================================================================

@dataclass
class _Kernel:
    name: str
    ops: List[int]
    units: Tuple[str, ...]
    fused: bool
    deps: set = field(default_factory=set)
    comp_cycles_s: Dict[str, float] = field(default_factory=dict)    # unit -> seconds at f=1
    pipeline_edges: list = field(default_factory=list)
    pipeline_missing: set = field(default_factory=set)
    vector_classes: Dict[str, set] = field(default_factory=dict)
    vector_calls: Dict[str, list] = field(default_factory=dict)
    mapped_vector_units: set = field(default_factory=set)
    vector_dependency_s: float = field(default_factory=float)  # a dependent chain at nominal logic clocks
    # unit -> compute-only seconds at f=1 when a mapper's cycles include memory stalls (bound label only)
    comp_only_s: Dict[str, float] = field(default_factory=dict)
    comp_class: Dict[str, Tuple[str, float]] = field(default_factory=dict)   # unit -> (dominant class, s)
    operand_ingress: Dict[str, Dict[str, float]] = field(default_factory=dict)
    banked_link_payloads: Dict[str, Tuple[float, int, tuple]] = field(default_factory=dict)
    placed_panels: tuple = ()
    array_slot: Optional[int] = None
    thermal_array_work: Dict[str, Dict[int, float]] = field(default_factory=dict)
    placed_wave_latency: bool = False
    placed_energy_by_endpoint: Dict[tuple, float] = field(default_factory=dict)
    thermal_dram_j: Dict[tuple, float] = field(default_factory=dict)
    banked_memory_accesses: Dict[str, Tuple[int, int, tuple]] = field(default_factory=dict)
    addressed_access: Dict[str, List[Dict[str, LevelTraffic]]] = field(default_factory=dict)
    region_workspace: Dict[Tuple[str, int], float] = field(default_factory=dict)
    rank_execution: Any = None
    rank_copy_stats: Dict[str, float] = field(default_factory=dict)
    rank_copy_service: tuple = ()
    addressed_request_order: Dict[str, list] = field(default_factory=dict)
    ordered_memory: Tuple[_Kernel, ...] = ()
    cache_port_s: Dict[str, float] = field(default_factory=dict)
    cache_trial_window: Optional["CacheWindow"] = None
    cache_rewritten_levels: set[str] = field(default_factory=set)
    cache_group_stream: tuple = ()
    cache_backing_paths: Dict[str, list] = field(default_factory=dict)
    cache_region_service_s: Dict[str, float] = field(default_factory=dict)
    mapped_boundaries: Tuple[DependencyPhase, ...] = ()
    # accuracy.fused_stages: each member's (is it on the matrix unit, unit -> seconds, traffic), in program order.
    stages: list = field(default_factory=list)
    attention_phases: Tuple[TilePhase, ...] = ()
    boundary_input: tuple | None = None
    mapped_vector_phases_s: Dict[int, float] = field(default_factory=dict)
    mapped_post_array_s: Dict[Tuple[int, int], float] = field(default_factory=dict)
    stationary_register_loads: Dict[str, Dict[str, Union[float, str, None]]] = field(default_factory=dict)
    tile_plans: Dict[str, TilePlan] = field(default_factory=dict)
    mapping_fallbacks: Dict[str, str] = field(default_factory=dict)
    vector_mapping_fallbacks: Dict[str, str] = field(default_factory=dict)
    vector_search_members: List[str] = field(default_factory=list)
    access: Dict[str, Dict[str, LevelTraffic]] = field(default_factory=dict)
    compute_handoffs: Dict[Tuple[str, str], int] = field(default_factory=dict)
    clock_owner: Optional[str] = None
    clock_memory_routed: bool = False
    clock_work: Dict[Tuple[str, str], Tuple[int, int]] | None = None
    direct_clock_flows: List[FIFOFlow] = field(default_factory=list)
    clock_fifo_flows: Tuple[FIFOFlow, ...] | None = None
    clock_collectives: List[Tuple[str, float, int, int, float | tuple | None]] = field(default_factory=list)
    clock_network_terms: Dict[str, float] = field(default_factory=dict)
    clock_member_accesses: List[Tuple[int | None, str, Dict[str, Dict[str, LevelTraffic]]]] = field(default_factory=list)
    clock_phase_accesses: Dict[int, Dict[str, Dict[str, LevelTraffic]]] = field(default_factory=dict)
    uses_network: bool = False
    unpublished_collective_latency: str | None = None
    net_s: float = 0                      # collective backend time at f=1 (scaled 1/f under throttle)
    memory_paths: Tuple[MemoryPath, ...] = ()
    entry_read_tiers: frozenset[str] = frozenset()
    includes_memory_time: bool = False
    overlap: Optional[bool] = None        # hw.fusion.overlap[pattern] when stated; None = evaluator option
    tiled: bool = False                   # fusion.overlap[pattern] is "tiled": see FusionSpec.overlap
    pattern: Optional[str] = None         # declared fusion kind, or a single vector op's structural kind
    launch_s: float = 0.0                 # launch cost of this kernel (max over its units' launch_overhead_us)
    extra_kernels: float = field(default_factory=int)   # GPU kernels beyond one the stack launches (may be expected)
    min_kernel_s: float = field(default_factory=float)  # floor of its GPU time: n_kernels x min_kernel_us
    fixed_s: float = field(default_factory=float)       # added GPU time: n_kernels x the stack entry's kernel_us
    bw_fraction: Optional[float] = None   # stack entry: share of the stream rates these kernels reach
    floor_s: Dict[str, float] = field(default_factory=dict)   # stack time floors: "rows", "serial_index"
    stack_host_s: Optional[float] = None  # stack entry's host dispatch time per GPU kernel (replaces launch_s)
    serial_service: bool = False  # ordered compute, intake and transfer service
    # AccelForge joined kernels (serial_service): "pipelined" when two waves' workspace fits, "staged" when only the
    # matrix unit's stationary operand is double-buffered, "" for plain serial service (joined_service_time).
    joined_service: str = ""
    joined_waves: int = 0
    joined_workspace: str = ""
    joined_matrix: str = ""
    overlap_units: bool = field(default_factory=bool)   # stack entry: its units run concurrently in-kernel
    home_levels: set = field(default_factory=set)        # home levels of the kernel's tensors (bandwidth_fraction)
    # serial kernels: staging level -> the home level whose stream it pipelines with (time rule)
    pipelined_staging: Dict[str, str] = field(default_factory=dict)
    collective_by_link: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    wafer_s: float = field(default_factory=float)
    wafer_transfers: List[StitchTransfer] = field(default_factory=list)
    wafer_input_packets: Dict[int, Tuple[StitchPacket, ...]] = field(default_factory=dict)
    wafer_backing_reads: Dict[Tuple[str, str], float] = field(default_factory=dict)
    wafer_phase_s: Dict[int, float] = field(default_factory=dict)
    wafer_stitch_phases: Dict[int, MappedStitchPhase] = field(default_factory=dict)
    syncs: int = field(default_factory=int)   # host waits for the GPU after this kernel (stack entry `sync`)
    compute_eff: Optional[float] = None   # stack entry: share of the compute units' rates
    scheduled_levels: frozenset = frozenset()   # on-processor levels whose traffic a kernel's own schedule holds (_attention_schedule)
    library_eff: Dict[str, float] = field(default_factory=dict)   # unit -> its stated matmul efficiency (_library_efficiency)
    stack_key: Optional[str] = None       # stack-profile entry that priced it
    useful_s: float = 0.0                 # ideal compute seconds at f=1 (for utilization)
    energy: Dict[str, float] = field(default_factory=dict)
    missing_energy: set[str] = field(default_factory=set)
    notes: List[str] = field(default_factory=list)
    models: Dict[str, Dict[str, str]] = field(default_factory=dict)
    mappers: set = field(default_factory=set)
    backend_used: Dict[str, str] = field(default_factory=dict)

    @property
    def n_kernels(self) -> float:
        """GPU kernels the software stack launches for this IR kernel (stack profile); non-integer
        when the stack states an expected count."""
        return 1 + self.extra_kernels

    @property
    def coarse_fused_completion(self) -> bool:
        return self.fused and bool(self.memory_paths) and not (
            self.tiled or self.ordered_memory or self.mapped_boundaries or self.attention_phases
            or self.includes_memory_time or self.tile_plans)

    @property
    def serial_rank_completion(self) -> bool:
        """A rewritten cache path without native wave boundaries is served at the rank boundary with no overlap.

        Every operand path completes before compute starts and every output path drains after compute ends, so
        the kernel time is at least the sum of each path's unloaded last beat and the compute time, and at least
        compute plus each tier's shared charged service, counted once for both directions. The sum does not
        depend on the order of the paths, so it bounds any schedule of the same modeled unloaded traffic from
        above. Contention from traffic outside the kernel is not part of the bound.
        """
        return self.serial_service and bool(self.cache_rewritten_levels and self.memory_paths) and not (
            self.ordered_memory or self.mapped_boundaries or self.attention_phases or self.includes_memory_time)


def unordered_completion_gaps(k: _Kernel, paths) -> set[str]:
    """Beat dependencies the kernel's timing does not order for ``paths``.

    Coarse fused bodies, serial rank completions, mapped wave boundaries and analytical query tiles each order
    operand arrival and output release. Any other fused, stalled or tile-planned body leaves them unknown.
    """
    if (k.coarse_fused_completion or k.tiled or k.serial_rank_completion or k.mapped_boundaries or k.attention_phases
            or not (k.fused or k.includes_memory_time or k.tile_plans)):
        return set()
    if k.includes_memory_time:
        owner = "mapper with aggregate memory stalls"
    elif k.tile_plans:
        owner = "mapper without ordered panel boundaries"
    else:
        owner = f"analytical {k.pattern} fusion without a tile schedule"
    gaps = set()
    for path in paths:
        if path.direction == "write":
            gaps.add(f"{owner}: output beat release")
        elif k.includes_memory_time or k.tile_plans or path.tier not in k.entry_read_tiers:
            gaps.add(f"{owner}: operand beat readiness")
    return gaps


def _rescale_staged(acc: Dict[str, Dict[str, LevelTraffic]], hw: HardwareSpec, home: str, tensor: str,
                    ratio: float) -> None:
    """Scale the staging copies when the home read is adjusted by ``ratio``."""
    for st in (_level(hw, home).staged_through or ()):
        for tr in acc.get(st, {}).values():
            if tr.staging_source == (tensor, home):
                tr.read_bytes *= ratio
                tr.write_bytes *= ratio


def _label(k: "_Kernel", aspect: str, model: str, status: str) -> None:
    cur = k.models.get(aspect)
    if cur is None:
        k.models[aspect] = {"model": model, "status": status}
    elif model not in cur["model"]:
        k.models[aspect] = {"model": cur["model"] + "; " + model,
                            "status": cur["status"] if cur["status"] == status else UNVALIDATED}


def _add_access(dst: Dict[str, Dict[str, LevelTraffic]], src: Mapping[str, Mapping[str, LevelTraffic]]) -> None:
    for lname, per_t in src.items():
        d = dst.setdefault(lname, {})
        for t, tr in per_t.items():
            x = d.setdefault(t, LevelTraffic(random=tr.random, staged=tr.staged, row_bytes=tr.row_bytes,
                                             staging_source=tr.staging_source))
            x.read_bytes += tr.read_bytes
            x.write_bytes += tr.write_bytes
            x.gather_reads += tr.gather_reads
            x.address_ranges += tr.address_ranges
            x.independent_lines += tr.independent_lines
            x.random = x.random or tr.random
            x.staged = x.staged or tr.staged


def _clock_member_phases(kernel):
    """Join visits to the mapper's phases only when both traffic ledgers reconcile."""
    members = {member: (owner, access) for member, owner, access in kernel.clock_member_accesses}
    if None in members or len(members) != len(kernel.clock_member_accesses) or kernel.wafer_backing_reads:
        return ()
    visits = []
    by_member = defaultdict(dict)
    for phase_index, phase in enumerate(kernel.ordered_memory):
        combined = {}
        for member, access in phase.clock_phase_accesses.items():
            if member not in members:
                return ()
            _add_access(combined, access)
            _add_access(by_member[member], access)
            visits.append(((phase_index, member), members[member][0], access))
        if combined != phase.access:
            return ()
    if any(by_member[member] != access for member, (_, access) in members.items()):
        return ()
    return tuple(visits)


def _projection_gemv_activity(hw, workload, records):
    """Measure native projection GEMVs against installed and occupied array capacity."""
    matrix = {unit.name: unit for unit in hw.compute if unit.kind == "systolic" and unit.dataflow == "weight_stationary"}
    ops = {op.name: op for op in workload.ops if op.kind == "matmul"}
    kernels = single_wave = column_tiled = 0
    issued = array_seconds = installed_capacity = occupied_capacity = float()
    for record in records:
        plans = tuple(record.tile_plans.values())
        if not plans or any(plan.attention_schedule is not None for plan in plans):
            continue
        units = [matrix[name] for name in record.units if name in matrix]
        gemms = [ops[name] for name in record.native_gemms]
        formats = {op.compute_fmt for op in gemms}
        if len(units) != 1 or len(formats) != 1 or any(op.m != 1 for op in gemms):
            continue
        unit, = units
        fmt, = formats
        peak = unit.peak_macs_per_s(fmt)
        seconds = record.terms_s.get(f"compute:{unit.name}", float())
        if not peak or not seconds:
            continue
        kernels += 1
        array_waves = sum(
            math.ceil(sum(panel.repetitions for panel in phase if panel.array_cycles) / unit.count)
            for plan in plans for phase in plan.panel_phases or (plan.panels,)
        )
        single_wave += int(array_waves == 1)
        column_tiled += int(any(plan.grid["n"] > 1 for plan in plans))
        issued += sum(action.count for plan in plans for action in plan.native_actions
                      if action.component == "Mac" and action.action == "compute")
        array_seconds += seconds
        installed_capacity += peak * record.clock_factor * seconds
        bank_cycles = sum(panel.repetitions * panel.array_cycles for plan in plans for panel in plan.panels)
        occupied_capacity += bank_cycles * peak / (unit.count * unit.freq_ghz * HZ_PER_GHZ)
    if not occupied_capacity or not installed_capacity:
        return {}
    return {"kernels": kernels, "single_wave_kernels": single_wave, "column_tiled_kernels": column_tiled,
            "issued_macs_per_rank": issued, "array_seconds_per_rank": array_seconds,
            "installed_utilization": issued / installed_capacity,
            "occupied_bank_utilization": issued / occupied_capacity}


def _stack_stream_scale(hw: HardwareSpec, k: _Kernel) -> Dict[str, float]:
    """Stream-time multipliers of the charged resources a stack's bandwidth fraction slows."""
    if not k.bw_fraction:
        return {}
    untimed = [_level(hw, n) for n in k.home_levels if not _level(hw, n).dram_timing]
    timed_links = {ln for n in k.access if _level(hw, n).dram_timing for ln in link_path(_level(hw, n))}
    homes = {f"memory:{m.name}" for m in untimed}
    homes |= {f"link:{ln}" for m in untimed for ln in link_path(m) if ln not in timed_links}
    return {home: 1 / k.bw_fraction for home in homes}


def _record_clock_collective(hw, kernel, cost, stripes=1):
    placed = cost.clock_carriers if hw.meta.get("_clock_bridges") else ()
    if placed:
        kernel.clock_collectives.extend((cost.physical_link, *phase) for phase in placed)
    else:
        kernel.clock_collectives.extend((cost.physical_link, size, rounds, stripes, None)
                                        for size, rounds in cost.clock_messages)


class _ClockTerms(dict):
    """Kernel attribution with directed FIFO reservations and occupied carrier time."""

    def __init__(self, terms, reservations, transfer_service):
        super().__init__(terms)
        self.clock_reservations = reservations
        self.transfer_service = transfer_service


def joined_service_time(mode: str, busy: Mapping[str, float], *, workspace: str, matrix: str,
                        waves: int) -> float:
    """Service time of an AccelForge joined kernel from its per-resource busy times (seconds).

    ``busy`` maps each resource (``compute:<unit>``, ``logic_ingress:<unit>``, ``memory:<level>``, ``link:<name>``)
    to the time it is busy over the whole kernel; accesses that share one port are already summed in that port's
    entry. ``pipelined`` (two waves of workspace fit): wave i+1's input stream overlaps wave i's compute, so the
    kernel takes the first wave's stream (prologue) + the busiest resource + the last wave's compute (epilogue).
    ``staged`` (one wave fits, the matrix unit double-buffers its stationary operand): within a wave the input
    stream overlaps the array and the vector lanes stream with the workspace port, but the matrix stage and the
    vector stage are in series: max over the stream-and-array resources + max over the vector resources (vector
    compute units and the workspace port). Anything else: serial (the sum)."""
    if mode == "pipelined":
        stream = max((v for x, v in busy.items() if not x.startswith("compute:") and x != workspace), default=0.0)
        work = max((v for x, v in busy.items() if x.startswith("compute:")), default=0.0)
        return stream / waves + max(busy.values(), default=0.0) + work / waves
    if mode == "staged":
        vector = [v for x, v in busy.items() if x == workspace or (x.startswith("compute:") and x != matrix)]
        array = [v for x, v in busy.items() if not (x == workspace or (x.startswith("compute:") and x != matrix))]
        return max(array, default=0.0) + max(vector, default=0.0)
    return sum(busy.values())


def _kernel_terms(hw: HardwareSpec, k: _Kernel, f: float, overlap: bool,
                  mem_backend: Any = None, f_off: Optional[float] = None, *, diagnostics=True,
                  clock_service=None, placed_memo=None) -> Tuple[float, Dict[str, float], str]:
    """Kernel time and its terms at clock factor ``f`` (``f_off``: factor of everything outside
    the compute units' clock domain, e.g. 1 under a power limit; None = f, a uniform throttle).

    ``placed_memo`` is a dict owned by a caller that reprices unchanged kernels on unchanged
    hardware. Placed branch service is computed from byte traffic before the memory clock
    divides it, so it is computed once per kernel and access record there."""
    terms: Dict[str, float] = {}
    bridges = hw.meta.get("_clock_bridges", {})
    flow_mode = bridges and installed_crossing(hw) == ASYNC_FIFO
    work, flows = k.clock_work, k.clock_fifo_flows
    if bridges and (work is None or (flow_mode and flows is None)):
        flows = list(k.direct_clock_flows) if flow_mode else None
        work = kernel_handoffs(hw, k, flows=flows)
    ceff = k.compute_eff or 1.0
    f_mem = f if f_off is None else f_off         # the memory system's clock (f_off under a compute-only limit)
    for u, s in k.comp_cycles_s.items():
        if s > 0:
            if k.includes_memory_time and u in k.comp_only_s:
                # the mapper's cycles hold memory stalls: only its compute part follows the compute
                # clock and the stack's compute efficiency; the stalls follow the memory system
                terms[f"compute:{u}"] = max(k.comp_only_s[u] / f / ceff / k.library_eff.get(u, 1.0), s / f_mem)
            else:
                terms[f"compute:{u}"] = s / f / ceff / k.library_eff.get(u, 1.0)
    for unit, ingress in k.operand_ingress.items():
        if ingress["seconds"] > 0:
            terms[f"logic_ingress:{unit}"] = ingress["seconds"] / f
    terms = {name: labelled(value, name) for name, value in terms.items()}
    def transfer_terms(access, occupied):
        terms = _transfer_times(hw, access, f, mem_backend, f_off)
        for level, regions in k.addressed_access.items():
            key = f"memory:{level}"
            if key in terms:
                region_service = max((_transfer_times(hw, {level: traffic}, f, mem_backend, f_off).get(key, 0.0)
                                      for traffic in regions), default=float())
                terms[key] = max(terms[key], len(regions) * region_service)
        for level, seconds in k.cache_port_s.items():
            key = f"memory:{level}"
            if key in terms:
                terms[key] += seconds / f_mem
        for level, paths in k.cache_backing_paths.items():
            key = f"memory:{level}"
            if key in terms:
                blocking_s = total(count * completion(route, logic=f, memory=f_mem, serial=True)[0]
                                   for count, route in paths)
                terms[key] = maximum(terms[key], blocking_s)
        for level, seconds in k.cache_region_service_s.items():
            key = f"memory:{level}"
            if key in terms:
                terms[key] = maximum(terms[key], seconds / f_mem)
        for level, (banks, regions, phases) in k.banked_memory_accesses.items():
            if level in k.cache_rewritten_levels:
                continue
            key = f"memory:{level}"
            if key not in terms:
                continue
            names = access[level]
            region_service = float()
            for panels in phases:
                demands = []
                for traffic, repetitions in panels:
                    subset = {name: item for name, item in traffic.items() if name in names}
                    service = _transfer_times(hw, {level: subset}, f, mem_backend, f_off)
                    # Convert aggregate service to one physical SRAM region.
                    demands.append((regions * service.get(key, 0.0), repetitions))
                region_service += shared_region_wave_sum(demands, banks, regions)
            terms[key] = maximum(terms[key], region_service)
        for name, (lane_rate, banks, phases) in k.banked_link_payloads.items():
            if name in terms:
                per_wave = sum(wave_peak_sum(
                    ((sum(volumes.get((level, tensor), 0.0) for level, tensors in access.items()
                          if level not in k.cache_rewritten_levels for tensor in tensors),
                      repetitions) for volumes, repetitions in panels), banks
                ) for panels in phases)
                terms[name] = maximum(terms[name], per_wave / (lane_rate * f_mem))
        if hw.meta.get("floorplan_branches"):
            from vlsr.floorplan_traffic import bank_specific, placed_link_service

            waves = [] if k.placed_panels and bank_specific(hw) else None
            serialization = {} if occupied is not None and k.placed_wave_latency else None
            inputs = (hw, k, access, k.placed_panels, k.cache_rewritten_levels)
            flags = (k.placed_wave_latency, k.array_slot, waves is not None, serialization is not None)
            key = (*map(id, inputs), *flags)
            # Only the kernel's own access record is reused; per-level probes build fresh records.
            # A traced pricing records its own comparisons, so it always runs the service.
            memo = placed_memo if access is k.access and not tracing() else None
            known = memo.get(key) if memo is not None else None
            if known is not None and all(a is b for a, b in zip(known[0], inputs)):
                placed, saved_waves, saved_serialization = known[1]
                if waves is not None:
                    waves.extend(saved_waves)
                if serialization is not None:
                    serialization.update(saved_serialization)
            else:
                placed, _ = placed_link_service(hw, access, k.placed_panels, latency=k.placed_wave_latency,
                                                aggregate_tiers=k.cache_rewritten_levels,
                                                wave_floor=waves, array_slot=k.array_slot, serialization=serialization)
                if memo is not None:
                    # The entry holds its inputs, so their identities stay unique while it lives.
                    memo[key] = (inputs, (dict(placed), list(waves or ()), dict(serialization or {})))
            terms.update({f"link:{name}": seconds / f_mem for name, seconds in placed.items()})
            if serialization is not None:
                occupied.update({f"link:{name}": serialization.get(name, 0.0) / f_mem for name in placed})
            if waves and sum(waves) > max(placed.values(), default=float()):
                terms["placed_bank_waves"] = sum(waves) / f_mem
        return {name: labelled(value, name) for name, value in terms.items()}

    occupied = {} if flow_mode else None
    transfers = transfer_terms(k.access, occupied)
    if k.scheduled_levels:                # its floor already holds these levels' traffic (_attention_schedule)
        transfers = {x: v for x, v in transfers.items() if x.removeprefix("memory:") not in k.scheduled_levels}
    stream_scale = _stack_stream_scale(hw, k)
    if stream_scale:                      # the stack's fraction of the home levels' stream rates (and their links)
        transfers = {x: v * stream_scale[x] if x in stream_scale else v for x, v in transfers.items()}
    transfer_service = {name: labelled(occupied[name] * stream_scale.get(name, 1.0), name)
                        if name in occupied else seconds
                        for name, seconds in transfers.items() if name != "placed_bank_waves"} if flow_mode else {}
    terms.update(transfers)
    if k.net_s:
        network_clock = (1 if k.models.get("collective", {}).get("schedule") else f if f_off is None else f_off)
        terms[INTERCONNECT] = labelled(k.net_s / network_clock, INTERCONNECT)
    combine = total if k.serial_service else maximum
    compute = {unit: combine((terms.get(f"compute:{unit}", 0.0), terms.get(f"logic_ingress:{unit}", 0.0)))
               for unit in dict.fromkeys((*k.comp_cycles_s, *k.operand_ingress))
               if k.comp_cycles_s.get(unit, 0.0) > 0 or unit in k.operand_ingress}
    units = list(compute)
    all_conc = not k.serial_service and (
        k.overlap_units or all(_concurrent(hw, a, b) for i, a in enumerate(units) for b in units[i + 1:])
    )
    comp = (maximum if all_conc else total)(compute.values()) if compute else 0.0
    others = {x: v for x, v in terms.items() if not x.startswith(("compute:", "logic_ingress:"))}
    if k.vector_dependency_s:
        terms["vector_dependency"] = k.vector_dependency_s / f
        comp = maximum(comp, terms["vector_dependency"])
    in_series = 0.0
    if k.stages and k.coarse_fused_completion and not (k.ordered_memory or k.serial_service):
        in_series = _stages_in_series(k, terms, transfer_terms)
    if k.overlap is not None:
        overlap = k.overlap
    if k.serial_service:
        overlap = False
    opaque = k.includes_memory_time or bool(k.tile_plans)
    tiled = k.tiled and not opaque
    entry = k.entry_read_tiers if k.fused and not (opaque or tiled) else None
    materialized = bool(k.memory_paths) and (not (k.fused or opaque) or tiled or k.serial_rank_completion)
    # The consumer starts on the first crossing word unless it waits for complete data: ordered
    # memory phases, serial service, or a kernel whose compute and memory do not overlap.
    pipelined_consumer = (bool(overlap) or k.includes_memory_time) and not (
        k.ordered_memory or k.serial_service or k.coarse_fused_completion)
    if bridges and not pipelined_consumer:
        record_series_consumer(k.name)
    direct_streams = {} if pipelined_consumer else None
    phase_floors = []
    fifo_extra, direct_clock = {}, {}
    carrier_routes, carrier_elapsed = {}, {}
    phase_carriers = defaultdict(float)
    fifo_reservations = {(bridge_component(leg.pair), leg.reverse) for flow in (flows or ()) for leg in flow.legs}
    if flows:
        # Collective and local memory carriers use separate service ledgers.
        carrier_times = {}
        memory_carriers = {flow.carrier for flow in flows if flow.carrier and flow.carrier.startswith("memory:")}
        for carrier in memory_carriers:
            tier = _level(hw, carrier.removeprefix("memory:"))
            route = (carrier, *(f"link:{name}" for name in link_path(tier)))
            carrier_routes[carrier] = route
            carrier_times[carrier] = maximum(transfer_service.get(resource, 0.0) for resource in route)
            carrier_elapsed[carrier] = maximum(transfers.get(resource, 0.0) for resource in route)
        if k.net_s:
            for index, (name, payload, rounds, stripes, occupied_s) in enumerate(k.clock_collectives):
                if isinstance(occupied_s, tuple):
                    elapsed, directed = occupied_s
                    factor = rounds / network_clock
                    carrier_times[f"link:{name}", index] = (elapsed * factor, tuple(
                        (route_elapsed * factor, own_service * factor, wire_elapsed * factor)
                        for route_elapsed, own_service, wire_elapsed in directed))
                    continue
                if occupied_s is None:
                    rate = hw.link(name).bandwidth_bytes_per_s
                    occupied_s = payload * stripes / rate if rate else 0.0
                carrier_times[f"link:{name}", index] = occupied_s * rounds / network_clock
        fifo_extra, direct_clock = fifo_stream_times(hw, flows, carrier_times, f, f_mem, scale=clock_service,
                                                     streams=direct_streams)
    def add_clock_detail(row):
        for name, seconds in row.items():
            terms[name] = terms.get(name, 0.0) + seconds
        return sum(row.values())

    network_delta = sum(add_clock_detail(row) for name, row in fifo_extra.items()
                        if name.startswith("link:") and name != "link:wafer_stitch")
    network_time = others.get(INTERCONNECT, 0.0) + network_delta
    if k.ordered_memory:
        phased_terms: Dict[str, float] = {}
        memory_s = float()
        k.pipelined_staging = {}
        for phase_index, phase in enumerate(k.ordered_memory):
            seconds, detail, _ = _kernel_terms(hw, phase, f, False, mem_backend, f_off, diagnostics=diagnostics,
                                                clock_service=clock_service)
            phase_floors.append(seconds)
            fifo_reservations.update(getattr(detail, "clock_reservations", ()))
            memory_s += seconds
            k.pipelined_staging.update(phase.pipelined_staging)
            for carrier, route in carrier_routes.items():
                if carrier.removeprefix("memory:") in phase.access:
                    phase_service = getattr(detail, "transfer_service", {})
                    phase_carriers[carrier, phase_index] = maximum(
                        phase_service.get(resource, 0.0) for resource in route)
            for key, value in detail.items():
                phased_terms[key] = phased_terms.get(key, float()) + value
        terms.update(phased_terms)
        t = comp + memory_s + network_time
    elif k.joined_service and not k.ordered_memory:
        # AccelForge joined kernel with overlapped service (joined_service_time): resources by their busy time.
        busy = {}
        for unit in compute:
            busy[f"compute:{unit}"] = terms.get(f"compute:{unit}", 0.0)
            if terms.get(f"logic_ingress:{unit}"):
                busy[f"logic_ingress:{unit}"] = terms[f"logic_ingress:{unit}"]
        busy.update({name: seconds for name, seconds in transfers.items() if name != "placed_bank_waves"})
        if k.stages and k.joined_service == "staged":
            busy = _own_port_time(k, busy)
        t = joined_service_time(k.joined_service, busy, workspace=f"memory:{k.joined_workspace}",
                                matrix=f"compute:{k.joined_matrix}", waves=k.joined_waves)
        t = maximum(t, transfers.get("placed_bank_waves", float()))
        causal, _ = completion(k.memory_paths, logic=f, memory=f_mem, compute_s=comp,
                               materialized=materialized, entry_tiers=entry, stream_scale=stream_scale,
                               coarse_fused=k.coarse_fused_completion)
        if continuous_gt(causal, t):
            terms["memory_completion"] = causal - t
            t = causal
        t += network_time
    elif overlap or k.includes_memory_time:
        streamed = {name: (carrier_elapsed[name] + add_clock_detail(fifo_extra[name]) if name in fifo_extra else seconds)
                    for name, seconds in others.items() if name != INTERCONNECT}
        t = maximum([comp, network_time, *streamed.values()])
        if in_series:
            # The first operand must arrive before the first stage, and the last result drains after the last one.
            t = maximum(t, in_series)
            causal, _ = completion(k.memory_paths, logic=f, memory=f_mem, compute_s=in_series, materialized=True, stream_scale=stream_scale)
        else:
            causal, _ = completion(k.memory_paths, logic=f, memory=f_mem, compute_s=comp,
                                   materialized=materialized, entry_tiers=entry, stream_scale=stream_scale,
                                   coarse_fused=k.coarse_fused_completion)
        if continuous_gt(causal, t):
            terms["memory_completion"] = causal - t
            t = causal
    else:
        # serial: compute, then the memory streams one after another, then network. Each level's
        # own stream (limited by its link if slower) adds; a staging copy of a tensor (traffic at a
        # level its home's staged_through declares, LevelTraffic.staged) pipelines with the home
        # level's stream it stages (max), not after it. Energy is unaffected (both accesses priced).
        def level_time(lname: str, per_t: Mapping[str, LevelTraffic]) -> float:
            lvl = _level(hw, lname)
            frac_l = (k.bw_fraction or 1.0) if lname in k.home_levels and not lvl.dram_timing else 1.0
            placed_service = {} if flow_mode else None
            elapsed = transfer_terms({lname: per_t}, placed_service)
            service = maximum(elapsed.values(), default=float()) / frac_l
            carrier = f"memory:{lname}"
            if carrier in fifo_extra:
                visits = tuple(flow for flow in flows if flow.carrier == carrier)
                occupied_s = maximum((placed_service.get(name, elapsed.get(name, 0.0))
                                      for name in carrier_routes[carrier]), default=float()) / frac_l
                prices, _ = fifo_stream_times(hw, visits, {carrier: occupied_s}, f, f_mem, scale=clock_service)
                service += add_clock_detail(prices[carrier])
            return service

        # Native mappers that price staging directly use the same tensor identity
        # for both the staging leg and the resident access.
        home_of = {t: lname for lname, per_t in k.access.items() for t, tr in per_t.items() if not tr.staged}

        own: Dict[str, Dict[str, LevelTraffic]] = {}
        staged_for: Dict[str, Dict[str, Dict[str, LevelTraffic]]] = {}     # home -> staging level -> traffic
        for lname, per_t in k.access.items():
            for t_, tr in per_t.items():
                h_ = (tr.staging_source[1] if tr.staging_source else home_of.get(t_)) if tr.staged else None
                if h_ and h_ != lname and lname in (_level(hw, h_).staged_through or ()):
                    staged_for.setdefault(h_, {}).setdefault(lname, {})[t_] = tr
                else:
                    own.setdefault(lname, {})[t_] = tr
        mem, added = 0.0, 0.0
        k.pipelined_staging = {}
        for lname, per_t in own.items():
            group = level_time(lname, per_t)
            for st_lvl, sub in staged_for.get(lname, {}).items():
                group = maximum(group, level_time(st_lvl, sub))
                k.pipelined_staging[st_lvl] = lname
            paths = tuple(path for path in k.memory_paths if path.tier == lname)
            causal, _ = completion(paths, logic=f, memory=f_mem, stream_scale=stream_scale,
                                   coarse_fused=k.coarse_fused_completion)
            added += maximum(0.0, causal - group)
            mem += maximum(group, causal)
        shared_links = maximum((seconds for key, seconds in transfers.items() if key.startswith("link:")), default=float())
        service = comp + (maximum(mem, shared_links) if hw.capabilities.directional_serial_links else mem)
        causal, _ = completion(k.memory_paths, logic=f, memory=f_mem, compute_s=comp,
                               materialized=materialized, serial=True, entry_tiers=entry, stream_scale=stream_scale,
                               coarse_fused=k.coarse_fused_completion)
        added += maximum(0.0, causal - service)
        t = maximum(service, causal, transfers.get("placed_bank_waves", float())) + network_time
        if added:
            terms["memory_completion"] = added
    if k.mapped_boundaries:
        vector_floors = [k.mapped_vector_phases_s.get(i, float()) for i in range(len(k.mapped_boundaries))]
        native, _ = boundary_timing(k.mapped_boundaries, logic=f, memory=f_mem, memory_floors=phase_floors,
                                    vector_floors=vector_floors, post_array_floors=k.mapped_post_array_s,
                                    stream_scale=stream_scale)
        if continuous_gt(native, t):
            terms["memory_completion"] = terms.get("memory_completion", float()) + native - t
            t = native
    if k.attention_phases:
        tile_s, _ = tile_timing(k.attention_phases, logic=f, memory=f_mem,
                                kernel_issue_s=max(k.comp_cycles_s.values()), stream_scale=stream_scale)
        if continuous_gt(tile_s, t):
            terms["memory_completion"] = terms.get("memory_completion", float()) + tile_s - t
            t = tile_s
    if work:
        if flow_mode:
            if k.ordered_memory and carrier_routes:
                member_routes = defaultdict(list)
                for flow in flows:
                    if flow.carrier in carrier_routes:
                        member_routes[flow.carrier].append(flow)
                for carrier, visits in member_routes.items():
                    bound = [visit for visit in visits if visit.round_key is not None]
                    unbound = [visit for visit in visits if visit.round_key is None]
                    if len(visits) == 1 and unbound and unbound[0].continuous_carrier:
                        # One continuous parent stream can use all occupied time on its carrier.
                        credit = {carrier: sum(seconds for (name, _), seconds in phase_carriers.items()
                                               if name == carrier)}
                        priced, _ = fifo_stream_times(hw, unbound, credit, f, f_mem, scale=clock_service)
                        t += sum(add_clock_detail(row) for row in priced.values())
                        continue
                    priced, _ = fifo_stream_times(hw, bound, phase_carriers, f, f_mem, scale=clock_service)
                    t += sum(add_clock_detail(row) for row in priced.values())
                    # Distinct visits without a phase binding cannot claim carrier credit or share a fill.
                    for visit in unbound:
                        priced, _ = fifo_stream_times(hw, (visit,), {}, f, f_mem, scale=clock_service)
                        t += sum(add_clock_detail(row) for row in priced.values())
            kernel_s = t
            t += add_clock_detail(direct_clock)
            if direct_streams:
                t += add_clock_detail(pipelined_stream_charge(direct_streams, kernel_s))
            work = {pair: demand for pair, demand in work.items() if bridges[pair].style != ASYNC_FIFO}
        for component, (seconds, _) in clock_charges(hw, work, f, f_mem, scale=clock_service).items():
            terms[component] = terms.get(component, 0.0) + seconds
            t += seconds
    if k.wafer_s:
        # The transferred input must reach its bank groups before the local operation.
        terms["link:wafer_stitch"] = labelled(k.wafer_s / f_mem, "link:wafer_stitch")
        t += terms["link:wafer_stitch"]
        if flow_mode:
            wafer_fifo, wafer_reservations = stitch_fifo_times(hw, k.wafer_transfers, f, f_mem, scale=clock_service)
            fifo_reservations.update(wafer_reservations)
            t += add_clock_detail(wafer_fifo)
    for level in hw.memory:                               # accuracy.hbm_refresh_gap; no record carries it otherwise
        gap = (level.dram_timing or {}).get("refresh_gap") if level.name in k.access else None
        if gap and any(u.kind == "systolic" and u.name in k.comp_cycles_s for u in hw.compute):
            from vlsr.hbm_accuracy import refresh_wait_s
            wait = refresh_wait_s(gap, sum(tr.read_bytes for tr in k.access[level.name].values()), float(t), float(terms.get(f"memory:{level.name}", 0.0)))
            if wait:
                terms["hbm_refresh"] = wait
                t += wait
    # The kernel-side fixed times (stack floors, the minimum kernel time, the stack's fixed time per
    # kernel) slow with a uniform throttle (f_off None: the whole chip's clock drops); a compute-only
    # limit (f_off set) leaves them, as it leaves the memory system.
    f_fix = f if f_off is None else 1.0
    for name_, v in k.floor_s.items():    # the stack's per-row / per-index floors
        if name_ == "gemm_stream":        # a core time: the kernel's own memory completion still follows it
            v += terms.get("memory_completion", 0.0) * f_fix
        if continuous_gt(v / f_fix, t):
            terms[name_] = v / f_fix
            t = v / f_fix
    if continuous_gt(k.min_kernel_s / f_fix, t):        # the GPU-side floor of its kernels (ComputeUnit.min_kernel_us)
        terms["min_kernel"] = k.min_kernel_s / f_fix
        t = k.min_kernel_s / f_fix
    if k.fixed_s:                         # fixed time per kernel of the software stack, added
        terms["kernel_fixed"] = k.fixed_s / f_fix
        t += k.fixed_s / f_fix
    asserted_issue = hw.meta.get("execution", {}).get("dependent_issue_s")
    if k.deps and comp and asserted_issue:
        terms["hardware_issue"] = asserted_issue / f
        t += terms["hardware_issue"]
    if k.deps and comp and (issue := hw.meta.get("range_operation_issue")):
        # An unfilled issue register precedes the dependent operation's work.
        period = max(NS / unit.freq_ghz for unit in hw.compute if unit.name in k.comp_cycles_s)
        additional_issue = issue[1] * period / f
        terms["hardware_issue"] = terms.get("hardware_issue", float()) + additional_issue
        t += additional_issue
    if k.rank_execution is not None:
        execution = k.rank_execution
        repeats = len(execution.sources)
        terms = {name: seconds * repeats for name, seconds in terms.items()}
        endpoint_service = float()
        copies = len(execution.copied_sources)
        for access, paths, placed, handoffs, copy_flows in k.rank_copy_service:
            fifo_reservations.update((bridge_component(leg.pair), leg.reverse)
                                     for flow in copy_flows for leg in flow.legs)
            visits = _transfer_times(hw, access, f, mem_backend, f_off)
            for name, seconds in placed.items():
                visits[f"link:{name}"] = max(visits.get(f"link:{name}", float()), seconds / f_mem)
            priced = clock_charges(hw, handoffs, f, f_mem, scale=clock_service, timing_only=True)
            memory_handoff_service(hw, access, handoffs, copy_flows, priced, visits, logic=f, memory=f_mem,
                                   scale=clock_service)
            causal, _ = completion(paths, logic=f, memory=f_mem, serial=True)
            carrier_s = maximum((seconds for name, seconds in visits.items() if not name.startswith(COMPONENT_PREFIX)),
                                default=0.0)
            endpoint_service += maximum(carrier_s, causal) + sum(
                seconds for name, seconds in visits.items() if name.startswith(COMPONENT_PREFIX))
            for name, seconds in visits.items():
                terms[name] = terms.get(name, float()) + seconds * copies
        network_bridge_service = float()
        for component, seconds in execution.clock_seconds.items():
            delay = seconds / f_mem
            terms[component] = terms.get(component, float()) + delay
            network_bridge_service += delay
        terms["rank_endpoint_service"] = endpoint_service * copies
        terms["rank_wire"] = execution.wire_seconds
        t = t * repeats + terms["rank_endpoint_service"] + terms["rank_wire"] + network_bridge_service
    if k.clock_network_terms:
        # These are the constituent terms of the network total already used
        # to schedule the kernel. Keep them visible for limiting attribution.
        terms.update({name: seconds / (f if f_off is None else f_off)
                      for name, seconds in k.clock_network_terms.items()})
        terms.pop(INTERCONNECT, None)
    if flow_mode:
        terms = _ClockTerms(terms, frozenset(fifo_reservations), transfer_service)
    if not terms:
        return 0.0, terms, "none"
    if not diagnostics:
        return t, terms, ""
    # What bounds the kernel: compute terms whose mapper cycles include memory stalls compete with
    # their compute-only part, so a stall-dominated kernel is labelled by its memory level.
    bterms = dict(terms)
    if k.includes_memory_time:
        for u, s_only in k.comp_only_s.items():
            if f"compute:{u}" in bterms:
                bterms[f"compute:{u}"] = min(bterms[f"compute:{u}"], s_only / f / ceff)
    bound = max(bterms, key=lambda x: bterms[x])
    if bound.startswith("compute:"):
        u = bound.split(":", 1)[1]
        cls = k.comp_class.get(u)
        if cls and cls[0] not in ("flop", "fma"):
            bound = f"{bound}:{cls[0]}"
    return t, terms, bound


def _own_port_time(k: _Kernel, busy: Dict[str, float]) -> Dict[str, float]:
    """``busy`` with the workspace port's time split between the products and the element work, by the bytes each moves (accuracy.fused_stages). The staged rule puts the whole
    port in the element work's stage; the partial sums and the streamed operand cross it while the array multiplies."""
    port = f"memory:{k.joined_workspace}"
    moved = {True: 0.0, False: 0.0}
    for matrix, _, access in k.stages:
        moved[matrix] += sum(tr.read_bytes + tr.write_bytes for tr in access.get(k.joined_workspace, {}).values())
    total_bytes = moved[True] + moved[False]
    if port not in busy or not total_bytes:
        return busy
    return {**busy, port: busy[port] * moved[False] / total_bytes, f"{port}:products": busy[port] * moved[True] / total_bytes}


def _stages_in_series(k: _Kernel, terms, transfer_terms) -> float:
    """Seconds of a fused kernel whose products and element work follow one another (accuracy.fused_stages, vlsr/derivations/fused_stage_sim.py).

    Members that follow each other on the same kind of unit are one stage: chained element work streams through the lanes. A stage takes the largest of its compute and of each
    path's service for its own traffic. The members' compute is scaled to the kernel's priced terms, so clocks and stack efficiencies carry over."""
    stages: List[Tuple[bool, Dict[str, float], Dict[str, Dict[str, LevelTraffic]]]] = []
    for matrix, seconds, access in k.stages:
        if not stages or stages[-1][0] != matrix:
            stages.append((matrix, {}, {}))
        for unit, value in seconds.items():
            stages[-1][1][unit] = stages[-1][1].get(unit, 0.0) + value
        _add_access(stages[-1][2], access)
    whole: Dict[str, float] = defaultdict(float)
    for _, seconds, _ in stages:
        for unit, value in seconds.items():
            whole[unit] += value
    total_s = 0.0
    for _, seconds, access in stages:
        compute = sum(terms.get(f"compute:{unit}", 0.0) * value / whole[unit] for unit, value in seconds.items() if whole[unit])
        intake = max((terms.get(f"logic_ingress:{unit}", 0.0) * value / whole[unit] for unit, value in seconds.items() if whole[unit]), default=0.0)
        moved = transfer_terms(access, None) if access else {}
        total_s += max(compute, intake, max(moved.values(), default=0.0))
    return total_s


def _kernel_conflict(hw, left, right, comm_overlap):
    if left == right:
        return True
    if left is None or right is None:
        return not comm_overlap
    return not _concurrent(hw, left, right)


def _kernel_resources(kernel):
    units = kernel.units
    return (*units, None) if kernel.uses_network else units


def _serial_without_launch(hw, kernels, comm_overlap, sync_s, step_pre):
    if step_pre or any(k.launch_s or k.n_kernels != 1 or (sync_s and k.syncs) for k in kernels):
        return False
    return all(i in successor.deps or any(_kernel_conflict(hw, a, b, comm_overlap)
                                          for a in _kernel_resources(prior) for b in _kernel_resources(successor))
               for i, (prior, successor) in enumerate(zip(kernels, kernels[1:])))


def _schedule(hw: HardwareSpec, kernels: Sequence[_Kernel], durations: Sequence[float],
              comm_overlap: bool, with_launch: bool = True, launch_mode: str = "eager",
              sync_s: Optional[float] = None,
              step_pre: Optional[Tuple[int, float, float]] = None,
              resource_times: Optional[Sequence[Mapping[str, float]]] = None, commands=None, visibility=None, *,
              serial=False, region_capacity=None, finish_times=None) -> Tuple[float, List[float]]:
    """List schedule. Kernel launches go through one host queue that never waits for the
    device: in ``eager`` mode the host spends each kernel's ``launch_s`` before issuing it and a
    kernel cannot start before it has been issued; in ``graph`` mode one launch (the largest
    per-kernel cost) covers the whole step. A kernel with ``syncs`` (eager) makes the host wait
    until it has finished, then spend ``syncs x sync_s`` before issuing the next. ``step_pre``
    = (n, host s, GPU s): kernels the software stack launches per step outside the IR, issued
    first; they occupy the device (every unit) until the last of them finishes."""
    if serial:
        span, starts = 0.0, []
        for kernel, duration in zip(kernels, durations):
            starts.append(span)
            span += kernel_label(duration, kernel.name)
        return span, starts
    launch_s = max((k.launch_s for k in kernels), default=0.0) if with_launch else 0.0
    busy: Dict[Optional[str], float] = {}
    memory_busy: Dict[str, float] = {}
    shared = {f"memory:{m.name}" for m in hw.memory if m.scope != "per_unit"}
    regional = {name: level.addressable_regions for level in hw.memory
                if (name := f"memory:{level.name}") in shared and level.addressable_regions
                and not any((level.read_ceiling_bytes_per_s, level.write_ceiling_bytes_per_s,
                             level.shared_ceiling_bytes_per_s))
                and any(level.name in k.addressed_access for k in kernels)}
    workspace_busy = {}
    region_capacity = region_capacity or {}
    shared |= {bridge_component(pair) for pair in hw.meta.get("_clock_bridges", {})}
    finish: List[float] = [0.0] * len(kernels)
    starts: List[float] = [0.0] * len(kernels)
    host = launch_s if launch_mode == "graph" else 0.0

    def conflicts(a: Optional[str], b: Optional[str]) -> bool:
        return _kernel_conflict(hw, a, b, comm_overlap)

    resources = [_kernel_resources(k) for k in kernels]
    gpu_pre = float()
    if step_pre and step_pre[0]:
        n_pre, host_pre, kern_pre = step_pre
        for _ in range(int(n_pre)):
            if launch_mode == "eager" and with_launch:
                host += host_pre
            gpu_pre = maximum(gpu_pre, host) + kern_pre
        for u in {u for units in resources for u in units}:
            busy[u] = gpu_pre

    all_finished = 0.0
    ordered = active_cache() is not None and visibility is None and commands is None
    for i, k in enumerate(kernels):
        row = resource_times[i] if resource_times is not None else {}
        fifo_reservations = getattr(row, "clock_reservations", ())
        fifo_components = {component for component, _ in fifo_reservations}
        occupied = {name: seconds for name, seconds in row.items()
                    if (name in shared or name.startswith("link:")) and name not in fifo_components}
        # The analytical kernel has no phase-resolved start offsets. Hold a
        # used direction through the kernel so another kernel cannot overlap it.
        occupied.update(dict.fromkeys(fifo_reservations, durations[i]))
        # Once all preceding kernels are serialized, their latest finish
        # dominates the earlier reservations.
        for name in regional.keys() & occupied.keys():
            seconds = occupied.pop(name)
            rows = k.addressed_access.get(name.removeprefix("memory:"))
            for region in range(regional[name]):
                if rows is None or any(access.bytes for access in rows[region].values()):
                    occupied[f"{name}/region/{region}"] = seconds
        if ordered and i and (i - 1 in k.deps or any(
                conflicts(a, b) for a in resources[i - 1] for b in resources[i])):
            t0 = finish[i - 1]
        else:
            ordered &= not i
            t0 = maximum((finish[d] for d in k.deps), default=0.0)
            for resource in occupied:
                t0 = maximum(t0, memory_busy.get(resource, 0.0))
            for r, until in busy.items():
                if any(conflicts(r, u) for u in resources[i]):
                    t0 = maximum(t0, until)
        if visibility is not None:
            edges, delay = visibility
            t0 = maximum(t0, maximum((finish[d] + delay for d in edges[i]), default=0.0))
        if commands is not None and durations[i] > 0:
            t0 = max(t0, commands.ready(commands.next_index))
        # An IR kernel the stack runs as n GPU kernels is issued one GPU kernel at a time: each
        # costs the host its launch, then runs t/n once issued and once the previous one is done
        # (a non-integer n, an expected count, as ceil(n) slices of n/ceil(n) launches each).
        eager = launch_mode == "eager" and with_launch
        n_k = k.n_kernels
        slices = max(math.ceil(n_k), 1) if eager else 1
        host_per = (k.launch_s * n_k / slices) if eager else float()
        t_slice = kernel_label(durations[i] / slices, k.name)
        if k.region_workspace:
            # Live buffers must fit through the complete kernel. A later
            # operation on another compute unit may already have a future start.
            t0 = max(t0, host + host_per)
            interval = (slices - 1) * max(t_slice, host_per) + t_slice
            while True:
                wait = t0
                for key, size in k.region_workspace.items():
                    window = [(start, end, allocated) for start, end, allocated in workspace_busy.get(key, ())
                              if start < t0 + interval and t0 < end]
                    for instant in sorted({t0, *(start for start, _, _ in window if start > t0)}):
                        active = [(end, amount) for start, end, amount in window if start <= instant < end]
                        if size + sum(amount for _, amount in active) > region_capacity[key]:
                            wait = max(wait, min(end for end, _ in active))
                            break
                if wait == t0:
                    break
                t0 = wait
        end = t0
        for j in range(slices):
            host += host_per
            begin = maximum(end, host) if j else maximum(t0, host)
            if j == 0:
                starts[i] = begin
            end = begin + t_slice
        finish[i] = end
        for key, amount in k.region_workspace.items():
            workspace_busy.setdefault(key, []).append((starts[i], end, amount))
        if commands is not None and durations[i] > 0:
            all_finished = max(all_finished, end)
            commands.finished(commands.next_index, starts[i], end, all_finished)
            commands.next_index += 1
        # The aggregate mapper does not locate each resource visit inside the
        # kernel. Reserve the entire interval so a delayed write cannot share
        # a port with another kernel's read. Disjoint ports can still overlap.
        for resource in occupied:
            memory_busy[resource] = finish[i]
        for u in resources[i]:
            busy[u] = maximum(busy.get(u, 0.0), finish[i])
        if k.syncs and launch_mode == "eager" and with_launch:
            host = maximum(host, maximum(finish[: i + 1])) + k.syncs * (sync_s or 0.0)
    if finish_times is not None:
        finish_times.extend(finish)
    terminal = finish[-1:] if ordered else finish
    return (maximum(terminal + [host, gpu_pre]) if finish else gpu_pre), starts


_NATIVE_CACHE_FORK = CacheWindow.fork
_NATIVE_PLAN_METHODS = {name: getattr(PlanUse, name) for name in ("decision", "_copy_decision", "capture")}


EXCLUDABLE_TERMS = ("static_power", "launch", "staging", "thermal", "power_limit", "min_kernel", "kernel_fixed")
NOT_COMPUTED = "not computed (pass --sensitivity)"


@fixed_evaluation
def evaluate(hw: HardwareSpec, wl: Workload, **options) -> Report:
    """Evaluate the workload at the thermal operating point when available."""
    from vlsr.cache_traffic import window_outcome_scope

    from vlsr import kernel_concurrency as _kc
    _kc.configure(hw)
    if _kc.active():
        # reserve: whole-interval port holds (pessimistic); floor / none: no holds (floor adds the shared-service floor)
        options = {**options, "reserve_shared_ports": _kc._STATE.get("shared_bandwidth") == "reserve"}
    # Opt-in software overhead: a fixed dispatch time added to every kernel (options.kernel_dispatch_us; 0 = none).
    _kc._STATE_DISPATCH = float(options.pop("kernel_dispatch_us", 0.0) or 0.0)
    # Opt-in per-op sequencer cost in cycles of the kernel's unit clock (options.kernel_dispatch_cycles =
    # {"issue": n, "vector_fill": m}): every kernel pays `issue`; a kernel with a vector term also pays `vector_fill`
    # (a dependent op refills the vector pipeline). See vlsr/op_fixed_cost.py.
    from vlsr import op_fixed_cost as _ofc
    _ofc.configure(hw, options.pop("kernel_dispatch_cycles", None))
    with window_outcome_scope():
        from vlsr import epilogue
        from vlsr.working_room import choose
        report = epilogue.choose(lambda work, **asked: choose(lambda **stated: _evaluate_at_operating_point(hw, work, **stated), hw, work, asked), hw, wl, options)
        from vlsr.mappers.sum_home import account
        account(hw, report)
        return report.with_sram_temperature_status() if report.thermal_detail.get("sram_temperature_failures") else report


def evaluate_wafer_layout(hw: HardwareSpec, wl: Workload, **options) -> list[ResidencyRecord]:
    """Return physical residency for shared-pool planning."""
    from vlsr.cache_traffic import window_outcome_scope

    with window_outcome_scope():
        records = _evaluate(hw, wl, _wafer_layout_only=True, **options)
    if not isinstance(records, list):
        raise EvaluationError("wafer layout evaluation must return residency records")
    return records


_selected_report_scope: ContextVar[bool] = ContextVar("selected_report_scope", default=False)
traffic_log: ContextVar[Optional[Dict[str, Any]]] = ContextVar("traffic_log", default=None)   # filled for vlsr.memory_views when it is a dict
_crossing_probe: ContextVar[bool] = ContextVar("crossing_sizing_probe", default=False)


_no_assertion_replays: ContextVar[bool] = ContextVar("no_assertion_replays", default=False)


@contextmanager
def without_assertion_replays():
    """Evaluations whose reader wants the step and not how it moves when each asserted input does: nine tenths of the time of a preset's step."""
    token = _no_assertion_replays.set(True)
    try:
        yield
    finally:
        _no_assertion_replays.reset(token)


@contextmanager
def crossing_sizing_probe():
    """Evaluations made only to size clock-domain crossings.

    Sizing reads a probe's crossing words, nominal kernel terms and lowered crossings. Those are
    recorded before the report's published diagnostics, and the probe's report is then discarded.
    So a probe omits two output-only diagnostics: the clock-handoff sensitivity arms, which reprice
    every kernel only to publish a default assumption, and the DRAM service summary. The published
    evaluation computes both."""
    token = _crossing_probe.set(True)
    try:
        yield
    finally:
        _crossing_probe.reset(token)


class _AssertionReplay:
    """One report's assertion replays, run at most once, from a copy of the report as evaluated and in the
    context it was evaluated in, so their inputs match an immediate replay."""

    def __init__(self, report, attach):
        self.basis, self.attach, self.context = deepcopy(report), attach, copy_context()
        self.result = None
        self.views = []

    def resolve(self):
        if self.result is None:
            target = SimpleNamespace(asserted=None)
            self.context.run(self.attach, target, self.basis)
            self.result = target.asserted
            self.basis = self.attach = self.context = None      # a whole report and its pricing memo
            for view_ref in self.views:
                # A live pending mapping is empty until this first replay.
                if (view := view_ref()) is not None:
                    view.update(deepcopy(self.result))
            self.views.clear()
        return deepcopy(self.result)


class _PendingAssertions(dict):
    """Asserted inputs of an evaluated report, replayed only if a selected report carries them.

    Temperature and refresh trials the evaluation discards never replay. Copies of the report share the
    replay, and every copy is filled when it runs."""

    __slots__ = ("replay", "__weakref__")

    def __init__(self, replay):
        super().__init__()
        self.replay = replay
        if replay.result is None:
            replay.views.append(ref(self))
        else:
            self.update(deepcopy(replay.result))

    def __copy__(self):
        return _PendingAssertions(self.replay)

    def __deepcopy__(self, memo):
        return _PendingAssertions(self.replay)

    def __reduce__(self):
        # A pickled report leaves this process: carry the replayed values.
        return dict, (self.replay.resolve(),)


def _selected_assertions(report: Report) -> Report:
    pending = getattr(report, "asserted", None)
    if isinstance(pending, _PendingAssertions):
        report.asserted = pending.replay.resolve()
    return report


def _evaluate_at_operating_point(hw: HardwareSpec, wl: Workload, **options) -> Report:
    token = _selected_report_scope.set(True)
    try:
        return _evaluate_selected_point(hw, wl, **options)
    finally:
        _selected_report_scope.reset(token)


def _evaluate_selected_point(hw: HardwareSpec, wl: Workload, **options) -> Report:
    _check_format_recipe(hw, wl)
    from vlsr.dram_temperature import evaluate_at_dram_temperature, operating_timing

    if (_crossing_probe.get() or _no_assertion_replays.get()) and "_compute_assertions" not in options:
        options["_compute_assertions"] = False

    def evaluate_report(current, workload, **settings) -> Report:
        return cast(Report, _evaluate(current, workload, **settings))

    def price(current, settings):
        if current.meta.get("_dram_temperature_priced") or not any(map(operating_timing, current.memory)):
            return evaluate_report(current, wl, **settings)
        return evaluate_at_dram_temperature(evaluate_report, current, wl, settings)

    from vlsr.backends import chosen_backend, native_registrations
    from vlsr.backends.builtin import HotSpotThermal
    from vlsr.clock_domains import record_mapped_report
    from vlsr.hardware_coverage import network_standby_gaps
    from vlsr.thermal_characterization import price_at_temperature, temperature_energy_components

    if hw.meta.get("thermal_component_characterization") or (
            physical_thermal(hw) and (temperature_energy_components(hw) or options.get("clock_distribution") == "charged")):
        # Missing installed standby prevents generated HotSpot from solving at any trial temperature.
        temperature_unavailable = (
            hw.package.static_power_w is None
            and not wl.expert_program
            and hw.thermal.transient is None
            and HotSpotThermal.generated_for(hw)
            and chosen_backend(hw, "thermal", options.get("backends")) == "hotspot"
            and all("static_power" not in options.get(key, ())
                    for key in ("exclude_terms", "_default_exclude_terms"))
            and native_registrations()
            and bool(network_standby_gaps(hw))
        )
        return record_mapped_report(_selected_assertions(price_at_temperature(
            hw, options, price, temperature_unavailable=temperature_unavailable)))
    return record_mapped_report(_selected_assertions(price(hw, options)))


@memory_pricing_scope()
def _evaluate(hw: HardwareSpec, wl: Workload, *,
             mapper: Union[None, str, Mapper, Mapping[str, str]] = None,
             mapper_options: Optional[Mapping[str, Any]] = None,
             overlap: bool = True,
             comm_overlap: Optional[bool] = None,
             priority: Optional[Sequence[str]] = None,
             pin: Optional[Mapping[str, str]] = None,
             placement: Optional[Sequence[Mapping[str, Any]]] = None,
             allowed_classes: Optional[Mapping[str, Sequence[str]]] = None,
             thermal_policy: Optional[str] = None,
             link_die_fraction: Optional[float] = None,
             fmt_fallback: Optional[Mapping[str, str]] = None,
             unit_for: Optional[Mapping[str, str]] = None,
             _mapping_pool: Optional[str] = None,
             _mapping_rank: Optional[int] = None,
             _mapping_rank_context: Any = None,
             _mapping_rules: Optional[Sequence] = None,
             _mapping_selection: Any = None,
             chips: Optional[int] = None,
             include_latency: bool = DEFAULT_INCLUDE_LATENCY,
             reserve_shared_ports: bool = False,
             weight_prefetch: Any = None,
             weight_unpack: Any = None,
             backends: Optional[Mapping[str, str]] = None,
             backend_options: Optional[Mapping[str, Mapping[str, Any]]] = None,
             launch_mode: Optional[str] = None,
             stack: Any = None,
             control: Optional[Mapping[str, Any]] = None,
             handoff: Optional[Mapping[str, Any]] = None,
             _physical_timing: bool = False,
             _dispatch_enabled: bool = True,
             _control_path: str = "options.control",
             link_activity: Optional[Mapping[str, float]] = None,
             link_miller: Optional[Mapping[str, Any]] = None,
             clock_distribution: str = "reported",
             exclude_terms: Sequence[str] = (),
             floor_boundary: Optional[Mapping[str, Any]] = None,
             assumption_sensitivity: bool = False,
             provenance: bool = True,
             _compute_defaults: bool = True,
             _compute_assertions: bool = True,
             _default_exclude_terms: Sequence[str] = (),
             _pool_reserved_bytes: Optional[Mapping[str, float]] = None,
             _pool_partition_banks: Sequence[str] = (),
             _pool_reserved_regions: Optional[Mapping[str, Sequence[float]]] = None,
             _pool_address_layout: Optional[physical_placement.SharedAddresses] = None,
             _board_power_reserve_w: float = 0.0,
             _grid_transport_bound_w: Optional[float] = None,
             _working_room: Optional[Mapping[str, float]] = None,
             _pipeline_resident_copies: Optional[Mapping[str, int]] = None,
             _wafer_layout_only: bool = False,
             _allow_partial_indexed: bool = False,
             _wafer_admission_tensors: Optional[set[str]] = None,
             _expert_preferred: Optional[Mapping[str, Sequence[str]]] = None,
             _exclude_collective_latency: bool = False,
             _cache_window: Any = None,
             _cache_namespace: Optional[str] = None,
             _cache_shared_allocations: Optional[Mapping[str, tuple]] = None,
             _fixed_plan: Optional[PlanUse] = None,
             _thermal_budget: Optional[Any] = None,
             _clock_trial: Optional[Mapping[str, Any]] = None,
             _fixed_thermal_clock: bool = False,
             _thermal_link_pass: bool = False,
             _capture_scheduled_heat: bool = False,
             _mapping_observer: Optional[Callable[[int, ComputeUnit, Op, MappingResult, str,
                                                   Optional[str]], None]] = None) -> Report | list[ResidencyRecord]:
    """Evaluate one step of ``wl`` on ``hw``.

    Options (all recorded in ``Report.options``; apply them identically to every
    design you compare):

    mapper: mapper name for every unit, a ``{unit_name: mapper_name}`` dict (``"*"`` =
        default), or a Mapper instance. Default: ``ComputeUnit.mapper``, else
        ``hw.meta['mapper']``, else ``vlsr.mappers.default_mapper_name(op.kind)``
        (analytic at this API; the design command supplies AccelForge).
    mapper_options: passed to mapper factories (analytic: ``double_buffered``, ``fill_drain``).
    overlap: overlap compute with memory transfers inside a kernel (False = sum).
    comm_overlap: let collectives run concurrently with compute (ops implicitly after a
        collective do not wait for it). Default ``wl.meta['comm_overlap']`` or False.
    priority: residency order of tensor classes (rest by traffic/byte).
    pin: ``{tensor_name or 'cls:<class>': level}``.
    placement: ordered tensor/class/layer and MoE expert rules from ``vlsr.placement``.
        Pins take precedence. Values internal to a fused group still use its local tile.
    allowed_classes: ``{level: [classes]}`` (default ``hw.meta.residency.allowed_classes``).
    thermal_policy: override ``hw.thermal.policy`` (throttle | reject | ignore).
    link_die_fraction: share of link and interconnect energy dissipated on the compute
        die when the far end is off the die stack. No default: taken from
        ``hw.meta['thermal_attribution']['link_die_fraction']`` (stated, with its source, in
        the preset) and required only when the thermal check needs it.
    fmt_fallback: ``{fmt: fmt}`` explicit format substitutions (recorded per op).
    unit_for: ``{op_kind: unit_name}`` explicit unit assignment.
    chips: chips running the per-chip program (default from the workload meta).
    include_latency: constrain execution with causal memory path completion; report missing path inputs.
        The design entry point enables this by default.
    reserve_shared_ports: exclude overlapping kernels that use a common memory port or link whose
        intra-kernel access schedule is unresolved. The design entry point always reserves shared ports.
    backends: ``{slot: name}`` for the collective / vector / memory / thermal cost backends
        (see :mod:`vlsr.backends`); default ``hw.meta['backends']``, then the built-ins
        (alpha_beta, roofline, fields, w_per_mm2).
    backend_options: ``{slot: {option: value}}`` passed to the backend factories.
    launch_mode: ``"eager"`` (``system.launch_overhead_us`` per kernel, a fused group is one
        kernel) or ``"graph"`` (CUDA-graph style: one launch per step). Default
        ``wl.meta['launch_mode']`` or eager. Applies to every design in a sweep.
    stack: a software-stack profile (name in ``vlsr/presets/stacks``, path, dict or
        :class:`vlsr.stacks.StackProfile`): kernels and bytes per IR op that the stack
        does not fuse, and optionally what it fuses. None = one kernel and the compulsory bytes
        per IR op (stated in ``Report.excludes``).
    link_activity: ``{tensor name | "cls:<class>": bit-toggle probability}`` of data crossing
        links. This mapping can also be declared in ``wl.meta['link_activity']``. A link that splits its energy
        (``fixed_pj_per_bit`` + activity x ``switching_pj_per_toggle``) is charged at that
        activity; otherwise, and for tensors not listed, at the link's characterized activity.
    link_miller: opt-in ``{tensor name | "cls:<class>": energy Miller factor}`` of data crossing links, a number or
        ``{"line": m, "grid": m}`` by lane arrangement (vlsr.derivations.link_coupling). Analytical
        lanes are sized at the same clock target and priced at the measured factor. Links with a stated energy
        split and no lane derivation charge switching + (m - miller) x coupling per toggle.
    clock_distribution: ``"reported"`` (default) reports each clock domain's in-tile H-tree beside the ledger;
        ``"charged"`` also charges its C V^2 f at the domain clock and its buffer leakage for the whole step as
        ``static:clock_tree``, on the die and thermal node of each member (vlsr.derivations.clock_tree).
    exclude_terms: cost terms to leave out even when the hardware states them
        (``static_power``, ``launch``, ``staging``, ``thermal``, ``power_limit``,
        ``min_kernel``), to compare designs on a common basis; recorded in ``Report.terms``.
    floor_boundary: report physical service floors for a stage call. An empty mapping
        specifies cold inputs and materialized writes. See docs/backends/PHYSICAL_FLOORS.md.
    assumption_sensitivity: also compute d log(tokens/J) and d log(tokens/s) for every stated
        assumption the run used (2 evaluations each). Off by default; the assumptions are
        always listed in ``Report.assumptions_used``.
    """
    # Opt-in native weight unpack (vlsr.weight_unpack): integer weight widening in the arrays' load path.
    from vlsr.weight_unpack import apply as _apply_weight_unpack
    wl, unpacked_ops = _apply_weight_unpack(wl, weight_unpack)
    if (not _wafer_layout_only and hw.thermal.transient is not None and not _thermal_link_pass and "thermal" not in exclude_terms
            and "thermal" not in _default_exclude_terms):
        options = {k: v for k, v in locals().items() if k not in ("_apply_weight_unpack", "unpacked_ops")}
        from vlsr.thermal_transient import settings as transient_settings

        transient = transient_settings(hw.thermal.transient)
        if wl.expert_program:
            raise EvaluationError("thermal.transient: expert routing needs a per-rank phase power trace")
        if transient.get("copper_links"):
            from vlsr.thermal_links import solve

            options.pop("hw")
            options.pop("wl")
            options["_thermal_link_pass"] = True
            installed = _fixed_plan.plan.hardware if _fixed_plan is not None and _fixed_plan.replaying else hw

            return solve(hw, transient["copper_links"], lambda priced: _evaluate(priced, wl, **options),
                         validate=lambda priced: check_read_windows(installed, priced),
                         solder=transient.get("solder_resistance"), policy=thermal_policy or hw.thermal.policy)
    if wl.expert_program:
        if hw.meta.get("fabric", {}).get("power_delivery"):
            raise EvaluationError("hardware.power_delivery: expert routing needs a joint rank-local supply load map")
        if physical_placement.has_slices(placement):
            raise EvaluationError("placement.slices needs address-resolved expert shards and rank-local ports")
        from vlsr.expert_evaluation import evaluate_experts

        if _fixed_plan is not None and _fixed_plan.replaying:
            if hw is _fixed_plan.plan.hardware:
                return deepcopy(_fixed_plan.plan.report)
            raise ReplayUnavailable("Rank-resolved expert routing does not expose a fixed-plan repricer.")
        options = {k: v for k, v in locals().items() if k not in ("_apply_weight_unpack", "unpacked_ops")}
        for name in ("hw", "wl", "evaluate_experts", "_fixed_plan"):
            options.pop(name)
        for name in ("_cache_window", "_cache_namespace", "_cache_shared_allocations"):
            options[name] = None
        from vlsr.fixed_plan import product_active

        evaluator = evaluate if product_active() else evaluate.__wrapped__
        return evaluate_experts(evaluator, hw, wl, options)

    from vlsr.dispatch import resolve_control
    from vlsr.fixed_operation_time import tensor_edges, visibility_model
    from vlsr.hardware_coverage import coverage
    from vlsr.unpublished import BOARD_LIMIT, unavailable

    unpublished = unavailable(hw)
    missing_staging = {
        path for level in hw.memory for tier in level.staged_through or ()
        if (path := f"memory.{level.name}.staging_buffer_bytes.{tier}") in unpublished
    }

    declared_stack = stack
    visibility = visibility_model(handoff, hw)
    if _physical_timing or control is not None:
        stack = None
    replaying = _fixed_plan is not None and _fixed_plan.replaying
    range_metrics = _fixed_plan is not None and _fixed_plan.range_metrics
    if replaying:
        check_layout(_fixed_plan.plan.hardware, hw)
        # Copper trials retain the installed storage and captured allocations.
        # Check the read-window bound at the priced route returned by the solve.
        if not _thermal_link_pass:
            check_read_windows(_fixed_plan.plan.hardware, hw)
    clocks = _fixed_plan.clocks if _fixed_plan is not None else None
    pricing_only = (_fixed_plan is not None and _fixed_plan.pricing_only
                    and not any(level.kind == "cache" for level in hw.memory))
    pipeline_records = _pipeline_resident_copies is not None

    def decide(key, choose, *, immutable=False):
        return _fixed_plan.decision(key, choose, immutable=immutable) if _fixed_plan is not None else choose()

    warnings: List[str] = []
    if not wl.ops:
        raise EvaluationError(f"workload {wl.name!r} has no ops")
    mapper_options = dict(mapper_options or {})
    mapping_coverage = mapper_options.get("coverage", "contractions")
    if mapping_coverage not in ("contractions", "all"):
        raise EvaluationError("options.mapper_options.coverage must be contractions or all")
    if mapping_coverage == "all":
        from vlsr.mappers.vector import bind_rotary_tables

        resident_inputs = (pin or {}) if _pool_reserved_bytes is not None else None
        wl = bind_rotary_tables(wl, hw, mapper, mapper_options, stack, resident_inputs=resident_inputs)
    fmt_fallback = dict(fmt_fallback or {})
    unit_for = dict(unit_for or {})
    if comm_overlap is None:
        comm_overlap = bool(wl.meta.get("comm_overlap", False))
    launch_mode = launch_mode or wl.meta.get("launch_mode") or "eager"
    control_model = (resolve_control(control, hw, launch_mode, path=_control_path)
                     if _physical_timing or control is not None else None)
    controlled = control_model is not None
    if control is not None and (declared_stack is not None or any(
            unit.launch_overhead_us is not None for unit in hw.compute) or hw.fusion.launch_overhead_us):
        raise ValueError(f"{_control_path}: conflicts with stack or legacy launch_overhead_us; select one control declaration")
    asserted_terms = {"launch" for row in hw.meta.get("asserted_inputs", {}).values()
                      if row["field"].endswith((".launch_overhead_us", ".dispatch.host_submit_time"))}
    asserted_terms.update("min_kernel" for row in hw.meta.get("asserted_inputs", {}).values()
                          if row["field"].endswith(".min_kernel_us"))
    asserted_terms.update("kernel_fixed" for row in hw.meta.get("asserted_inputs", {}).values()
                          if row["field"].endswith(".kernel_ramp_us"))
    skip_terms = set(exclude_terms) | (set(_default_exclude_terms) - asserted_terms)
    if control is not None:
        skip_terms.update(("launch", "min_kernel", "kernel_fixed"))
    if "launch" in exclude_terms and not _physical_timing:
        _dispatch_enabled = False
    unknown_terms = skip_terms - set(EXCLUDABLE_TERMS)
    if unknown_terms:
        raise EvaluationError(f"exclude_terms {sorted(unknown_terms)} unknown; choose from {EXCLUDABLE_TERMS}")
    if launch_mode not in ("eager", "graph"):
        raise EvaluationError(f"launch_mode must be eager|graph, got {launch_mode!r}")
    if missing_staging and not _allow_partial_indexed:
        raise EvaluationError("Staging residency requires " + ", ".join(sorted(missing_staging)))
    call_opts: Dict[str, Any] = dict(_default_exclude_terms=_default_exclude_terms,
        mapper=mapper, mapper_options=mapper_options, overlap=overlap, comm_overlap=comm_overlap, priority=priority,
        pin=pin, placement=placement, allowed_classes=allowed_classes, thermal_policy=thermal_policy,
        link_die_fraction=link_die_fraction,
        fmt_fallback=fmt_fallback, unit_for=unit_for, chips=chips, include_latency=include_latency,
        reserve_shared_ports=reserve_shared_ports, weight_prefetch=weight_prefetch, weight_unpack=weight_unpack,
        backends=backends, backend_options=backend_options, launch_mode=launch_mode, stack=declared_stack, control=control, handoff=handoff, _control_path=_control_path,
        _physical_timing=_physical_timing, _dispatch_enabled=_dispatch_enabled,
        link_activity=link_activity, exclude_terms=tuple(exclude_terms), floor_boundary=floor_boundary)
    if _thermal_link_pass:
        call_opts["_thermal_link_pass"] = True
    if _fixed_thermal_clock:
        call_opts["_fixed_thermal_clock"] = True
    if _capture_scheduled_heat:
        call_opts["_capture_scheduled_heat"] = True
    if link_miller:
        call_opts["link_miller"] = link_miller
    from vlsr.derivations.clock_tree import charge_mode, charged_members, charged_summary

    try:
        clock_distribution = charge_mode(clock_distribution)
    except ValueError as exc:
        raise EvaluationError(str(exc)) from None
    if clock_distribution != "reported":
        call_opts["clock_distribution"] = clock_distribution
    if _working_room is not None:
        call_opts["_working_room"] = _working_room
    if _pipeline_resident_copies is not None:
        call_opts["_pipeline_resident_copies"] = _pipeline_resident_copies
    peer_bytes = dict(_pool_reserved_bytes or {})
    if _mapping_pool is not None:
        call_opts["_mapping_pool"] = _mapping_pool
    if _mapping_rank is not None:
        call_opts["_mapping_rank"] = _mapping_rank
    if _mapping_rules is not None:
        call_opts["_mapping_rules"] = _mapping_rules
    if _mapping_rank_context is not None:
        call_opts["_mapping_rank_context"] = _mapping_rank_context
    if any(name not in {level.name for level in hw.memory} or type(size) not in (int, float)
           or not math.isfinite(size) or size < 0 for name, size in peer_bytes.items()):
        raise EvaluationError("shared pool residence needs finite, non-negative bytes on installed tiers")
    if peer_bytes:
        call_opts["_pool_reserved_bytes"] = peer_bytes
    if ((not isinstance(_board_power_reserve_w, (int, float)) or isinstance(_board_power_reserve_w, bool))
            or not math.isfinite(_board_power_reserve_w)
            or _board_power_reserve_w < 0):
        raise EvaluationError("board power reserve needs finite nonnegative watts per rank")
    if _board_power_reserve_w:
        call_opts["_board_power_reserve_w"] = _board_power_reserve_w
    if _grid_transport_bound_w is not None:
        if ((not isinstance(_grid_transport_bound_w, (int, float)) or isinstance(_grid_transport_bound_w, bool))
                or not math.isfinite(_grid_transport_bound_w) or _grid_transport_bound_w < 0):
            raise EvaluationError("routed transport supply bound needs finite nonnegative watts per rank")
        call_opts["_grid_transport_bound_w"] = _grid_transport_bound_w
    peer_regions = {name: tuple(float(size) for size in sizes) for name, sizes in (_pool_reserved_regions or {}).items()}
    if any(name not in peer_bytes or any(not math.isfinite(size) or size < 0 for size in sizes)
           for name, sizes in peer_regions.items()):
        raise EvaluationError("shared pool residence by reticle needs finite, non-negative bytes on reserved tiers")
    if peer_regions:
        call_opts["_pool_reserved_regions"] = peer_regions
    if _pool_address_layout is not None:
        call_opts["_pool_address_layout"] = _pool_address_layout
    act_given = {**dict(wl.meta.get("link_activity") or {}), **dict(link_activity or {})}
    if link_miller is not None and not isinstance(link_miller, Mapping):
        raise EvaluationError("options.link_miller: give Miller factors by tensor name or tensor class")
    miller_given = dict(link_miller or {})
    for key, val in miller_given.items():
        entries = val.items() if isinstance(val, Mapping) else ((None, val),)
        for topology, m in entries:
            if (topology is not None and topology not in ("line", "grid")
                    or type(m) not in (int, float) or not 0.0 <= m <= 2.0):
                raise EvaluationError(f"options.link_miller[{key!r}]: give a factor in [0, 2] or factors by line/grid")
    for key, val in act_given.items():
        if not 0.0 <= float(val) <= 1.0:
            raise EvaluationError(f"link_activity[{key!r}] = {val} is not a probability")
    if hw.system.collective_hierarchy.get("levels"):
        from vlsr.network_collectives import bind_model_reductions

        wl = bind_model_reductions(wl)
    preferred, shard_banks = dict(_expert_preferred or {}), {}
    source_workload = wl
    if any(unit.vector_instructions for unit in hw.compute):
        from vlsr.vector import lower_matrix_emulation, lower_rms_norm, with_vector_accesses

        wl = lower_rms_norm(with_vector_accesses(wl), hw, unit_for, fmt_fallback)
        wl = lower_matrix_emulation(wl, hw, unit_for, fmt_fallback)
    if placement or _pool_partition_banks:
        from vlsr.placement import prepare_placement

        if any("kv_pages" in rule for rule in placement or ()) and hw.meta.get("fabric", {}).get("wafer_stitch"):
            raise EvaluationError("placement.kv_pages needs a rank-local address layout; wafer KV is routed by reticle")
        wl, preferred, shard_banks = decide(
            "prepared placement", lambda: prepare_placement(wl, placement or (), partition_banks=_pool_partition_banks),
            immutable=pricing_only)
    if _pool_partition_banks:
        call_opts["_pool_partition_banks"] = _pool_partition_banks
    tensor_cls = {a.tensor.name: a.tensor.cls for o in wl.ops for a in o.accesses}
    cache_accounting = None
    if any(level.kind == "cache" for level in hw.memory):
        from vlsr.cache_traffic import CacheAccounting

        cache_accounting = CacheAccounting(hw, wl.tensors(), window=_cache_window, namespace=_cache_namespace,
                                           shared_allocations=_cache_shared_allocations, ranks=workload_chips(wl),
                                           plan=_fixed_plan)
    link_act_used: Dict[str, Dict[str, Any]] = {}
    miller_links = {}
    miller_clock_limits = {}
    unsplit_act: set = set()
    profile = load_stack(stack) if stack is not None else None
    hw = _stack_fusion(hw, profile)
    native_window = _cache_window is None or (
        type(_cache_window) is CacheWindow and CacheWindow.fork is _NATIVE_CACHE_FORK
        and "fork" not in vars(_cache_window)
    )
    native_plan = _fixed_plan is None or (
        type(_fixed_plan) is PlanUse and type(_fixed_plan.plan) is EvaluationPlan
        and type(_fixed_plan.plan.decisions) is dict
        and all(getattr(PlanUse, name) is method and name not in vars(_fixed_plan)
                for name, method in _NATIVE_PLAN_METHODS.items())
    )
    native_mapper = mapper is None or type(mapper) is str or (
        type(mapper) is dict and all(type(key) is str and type(value) is str for key, value in mapper.items())
    )
    prepare_compiled_routes(
        hw, callbacks=_mapping_observer is not None or _mapping_selection is not None
        or not native_window or not native_plan or not native_mapper,
    )
    policy = thermal_policy or hw.thermal.policy
    if policy not in ("throttle", "reject", "ignore"):
        raise EvaluationError(f"thermal policy must be throttle|reject|ignore, got {policy!r}")
    wafer = None
    if hw.capabilities.installation.get("wafer_stitch"):
        from vlsr.wafer import WaferTraffic

        wafer = WaferTraffic(hw, retain_packets=bool(hw.meta.get("_clock_bridges")) or (_fixed_plan is not None and not replaying))
    n_chips = workload_chips(wl)
    address_peers = _pool_address_layout.peers if _pool_address_layout is not None else {}
    layouts = physical_placement.prepare_regions(
        hw, wl, placement or (), shared=_pool_address_layout,
        unsupported=bool((peer_bytes and _pool_address_layout is None) or wafer or profile is not None
                         or _pool_partition_banks))
    addressable_tiers = {layout.tier for layout in layouts.values()} | address_peers.keys()
    addressed_dram_tiers = {level.name for level in hw.memory if level.dram_timing and level.name in addressable_tiers}
    constraints = {}
    mapping_decisions = {}
    rank_network, rank_sources = _mapping_rank_context or (None, None)
    rank_relocations = {}
    if "constraints" in mapper_options or _mapping_rules is not None:
        from vlsr.mapping_control import parse_mapping_rules, resolve_mapping_rules

        rules = _mapping_rules if _mapping_rules is not None else parse_mapping_rules(mapper_options["constraints"])
        if rank_sources is None:
            order = hw.system.collective_hierarchy.get("rank_order") or range(n_chips)
            rank_sources = tuple(order[:n_chips]) if _mapping_rank is None else (_mapping_rank,)
        constraints = resolve_mapping_rules(wl, hw, rules, ranks=n_chips, pool=_mapping_pool,
                                            rank_slots=tuple(rank_network.active) if rank_network is not None
                                            else rank_sources)
        rank_relocations = {name: pin for name, pin in constraints.items()
                            if pin.rank is not None and rank_sources != (pin.rank,)}
        if rank_relocations:
            rank_pin = next(iter(rank_relocations.values()))
            if profile is not None or addressable_tiers or wafer or cache_accounting:
                raise rank_pin.error("rank: needs a stable dense rank-local residency and an ordered operation schedule")
            if replaying:
                raise ReplayUnavailable("Dense rank placement requires re-evaluating the physical endpoint schedule.")
            if rank_network is None:
                from vlsr.mappers.rank_execution import rank_transport

                rank_network = rank_transport(hw, Parallelism(tp=n_chips), (rank_sources,))

    nested = ()
    if hw.meta.get("nests") or wl.meta.get("nests"):   # operations with a loop nest of the user's own (vlsr.ideas.memory)
        from vlsr.ideas.memory import NestMapper, schedule

        nested = NestMapper(hw, schedule(hw, wl))
        nested.decisions = mapping_decisions

    def assigned_unit(op, homes=None):
        constraint = constraints.get(op.name)
        staging_enabled = "staging" not in skip_terms
        if op.name in nested and nested.unit(op.name):
            return select_unit(hw, op, fmt_fallback, {op.kind: nested.unit(op.name)}, homes, staging=staging_enabled)
        if constraint is None or constraint.unit is None:
            return select_unit(hw, op, fmt_fallback, unit_for, homes, staging=staging_enabled)
        unit = hw.unit(constraint.unit)
        if not _unit_accepts(unit, op):
            raise constraint.error(f"unit {unit.name!r} cannot execute {op.kind} operation {op.name!r}")
        try:
            return select_unit(hw, op, fmt_fallback, {op.kind: unit.name}, homes, staging=staging_enabled)
        except EvaluationError as exc:
            raise constraint.error(str(exc)) from exc
    if _parallelism(wl).get("pp", _PAR.pp) > _PAR.pp:
        raise EvaluationError("workload.parallelism.pp needs the capacity, work and transfers of every pipeline stage; "
                              "use a model configuration with vlsr design")
    if chips is not None and int(chips) != n_chips:
        raise EvaluationError(f"chips={chips} but workload {wl.name!r} is a per-chip program for {n_chips} chip(s) "
                              f"(its parallelism); rebuild the workload for the parallelism you want")
    if n_chips > hw.system.chips:
        if hw.capabilities.installation:
            raise EvaluationError(f"workload.parallelism requires {n_chips} ranks but the hardware installs "
                                  f"{hw.system.chips}; adjust workload.parallelism or "
                                  "system.packages × system.chips_per_package")
        raise EvaluationError(
            f"workload runs on {n_chips} chips but {hw.name!r} has system.chips={hw.system.chips} "
            f"(set system.chips in the YAML or --set system.chips={n_chips})")

    be = resolve_backends(hw, backends, backend_options,
                          excluded=("thermal",) if "thermal" in skip_terms else ())
    mem_be, vec_be, coll_be, th_be = be["memory"], be["vector"], be["collective"], be["thermal"]
    generated_heat = "thermal" not in skip_terms and getattr(th_be, "generated_for", lambda _: False)(hw)
    if generated_heat and pricing_only:
        raise ReplayUnavailable("An affine rate replay cannot certify the coupled HotSpot operating point. "
                                "Use options.exclude_terms: [thermal] for a diagnostic rate comparison.")
    if any(u.vector_instructions for u in hw.compute) and vec_be.name != "roofline":
        raise EvaluationError(f"vector backend {vec_be.name!r} cannot schedule a routed instruction bank; "
                              "use the roofline vector backend")
    network_levels = hw.system.collective_hierarchy.get("levels", ())
    rank_wire_by_kernel = {}
    rank_endpoint_by_kernel = {}
    window_endpoint_words = Counter()
    window_memory_words = Counter()
    window_tables = {
        key.removeprefix("memory:"): table
        for key, table in hw.meta.get("thermal_component_characterization", {}).items()
        if "idle_power_basis" in table.get("stock_liberty", {})
    }
    network_switch_energy = Counter()
    if network_levels:
        from vlsr.network_collectives import BACKEND, validate_metadata

        validate_metadata(wl)

        if coll_be.name != BACKEND:
            raise EvaluationError("options.backends.collective: system.network_levels requires the package_network backend")
        if comm_overlap:
            raise EvaluationError("options.comm_overlap: package networks reserve collective endpoint access serially; "
                                  "set comm_overlap to false")
    if mem_be.name != "fields":
        unsupported(f"memory backend {mem_be.name} supplies no affine decisions")
    if vec_be.name != "roofline":
        unsupported(f"vector backend {vec_be.name} supplies no affine decisions")

    # ---- mappers ---------------------------------------------------------------------
    mapper_cache: Dict[str, Mapper] = {}

    def mapper_for(unit: ComputeUnit, op_kind: str, op_name: Optional[str] = None) -> Mapper:
        if op_name in nested:
            return nested
        if unit.direct_rate:
            if "ideal" not in mapper_cache:
                mapper_cache["ideal"] = make_mapper("ideal")
            return mapper_cache["ideal"]
        if mapper is not None and not isinstance(mapper, (str, Mapping)):
            return mapper  # a Mapper instance
        name = selected_mapper_name(mapper, hw, unit, op_kind)
        if name not in mapper_cache:
            mapper_cache[name] = make_mapper(name, **mapper_options)
        return mapper_cache[name]

    if rank_relocations:
        detached = {op.fusion_group for op in wl.ops if op.name in rank_relocations and op.fusion_group}
        if detached:
            wl = dataclasses.replace(wl, ops=[
                dataclasses.replace(op, fusion_group=None, fusion_kind=None) if op.fusion_group in detached else op
                for op in wl.ops])

    # ---- fusion and residency (transients decided per value occurrence) -------------------
    constrained_group = {op.fusion_group for op in wl.ops
                         if (constraint := constraints.get(op.name)) is not None and constraint.native
                         and op.fusion_kind not in ("pointwise_chain", "norm_projection")}
    groups = decide("fusion", lambda: {group: members for group, members in fused_groups(hw, wl).items()
                                      if group not in constrained_group}, immutable=pricing_only)
    internal_acc = decide("transients", lambda: classify_transients(wl, groups), immutable=pricing_only)

    def charge_fused_clock_transfers(kernel, indices, units):
        # A clocked scratch route receives both operations' actual visits.
        # Streamed transients use the direct producer-to-consumer edge.
        if clocked_memory_port(hw, loc_lvl):
            return
        sources = {}
        for index, unit in zip(indices, units):
            op = wl.ops[index]
            if unit is None:
                continue
            for position, access in enumerate(op.accesses):
                if not internal_acc.get((index, position)):
                    continue
                source = sources.get(access.tensor.name)
                if source and access.read_bytes:
                    for pair, words in compute_handoff(hw, source, unit.name, access.read_bytes,
                                                       flows=kernel.direct_clock_flows).items():
                        kernel.compute_handoffs[pair] = kernel.compute_handoffs.get(pair, 0) + words
            for position, access in enumerate(op.accesses):
                if internal_acc.get((index, position)) and access.write_bytes:
                    sources[access.tensor.name] = unit.name

    loc_lvl = local_level(hw)
    native_groups = {}
    materialized_groups = {}
    group_fallbacks = {}
    paged_groups = {op.fusion_group for op in wl.ops if op.softmax_reduction and op.softmax_reduction.key_ranges}
    if profile is None and not replaying:
        for group, indices in groups.items():
            ops = tuple(wl.ops[i] for i in indices)
            if not any(op.kind == "matmul" for op in ops):
                continue
            selected = tuple(assigned_unit(op) for op in ops)
            units = tuple(unit for unit, _, _ in selected)
            matrix = [(op, unit) for op, unit in zip(ops, units) if op.kind == "matmul"]
            mp = mapper_for(matrix[0][1], "matmul", matrix[0][0].name)
            classify_group = getattr(mp, "group_kind", None)
            if classify_group is None:
                continue
            if any(op != effective for op, (_, effective, _) in zip(ops, selected)):
                group_fallbacks[group] = "joined plans require the declared operation formats"
                continue
            if indices != list(range(indices[0], indices[-1] + 1)):
                group_fallbacks[group] = "joined plans require contiguous group members"
                continue
            if any(mapper_for(unit, op.kind, op.name) is not mp for op, unit in matrix):
                group_fallbacks[group] = "group contractions use different mappers"
                continue
            kind, reason = classify_group(ops, units)
            if kind is None:
                if mapping_coverage == "all" and mp.name == "accelforge" and group not in paged_groups:
                    from vlsr.mappers.fusion_search import materializable_epilogue

                    if materializable_epilogue(ops):
                        materialized_groups[group] = {
                            "decision": "searched", "fusion": "materialized",
                            "members": tuple(op.name for op in ops), "units": sorted({unit.name for unit in units}),
                            "declined_join": reason,
                        }
                group_fallbacks[group] = reason
                continue
            values = mp.internal_group_values(ops, kind)
            if not all(internal_acc.get((i, j), False) for i in indices
                       for j, access in enumerate(wl.ops[i].accesses) if access.tensor.name in values):
                group_fallbacks[group] = "a joined intermediate is also materialized outside the group"
                continue
            native_groups[group] = (mp, indices, ops, units, matrix[0][1], kind)
    if replaying:
        definitions, group_fallbacks = decide("native groups", None, immutable=pricing_only)
        if pricing_only:
            group_fallbacks = group_fallbacks.copy()
        for group, (indices, names, unit_name, kind) in definitions.items():
            ops = tuple(wl.ops[i] for i in indices)
            units = tuple(hw.unit(name) for name in names)
            matrix = hw.unit(unit_name)
            native_groups[group] = (mapper_for(matrix, "matmul"), indices, ops, units, matrix, kind)
    elif _fixed_plan is not None:
        definitions = {name: (indices, tuple(u.name for u in units), matrix.name, kind)
                       for name, (_, indices, _, units, matrix, kind) in native_groups.items()}
        _fixed_plan.capture("native groups", (definitions, group_fallbacks))
    if mapping_coverage == "all":
        materialized_groups = decide("materialized native groups", lambda: materialized_groups, immutable=True)
        if materialized_groups:
            groups = {name: indices for name, indices in groups.items() if name not in materialized_groups}
            internal_acc = decide("materialized transients", lambda: classify_transients(wl, groups), immutable=pricing_only)
            mapping_decisions.update(materialized_groups)
    all_trans = {a.tensor.name for op in wl.ops for a in op.accesses if a.tensor.transient}
    materialized = {wl.ops[i].accesses[j].tensor.name for (i, j), ok in internal_acc.items() if not ok}
    internal = all_trans - materialized
    if paged_groups - native_groups.keys():
        raise EvaluationError("placement.kv_pages requires native fused online attention on the configured compute")
    legacy = {group: indices for group, indices in groups.items() if group not in native_groups}
    analytical_tiles = {}
    if (include_latency and hw.fusion.analytical_attention and profile is None and cache_accounting is None
            and wafer is None and reserves_scratch(hw)):
        for indices in legacy.values():
            if indices == list(range(indices[0], indices[-1] + 1)):
                tile = query_tile([wl.ops[i] for i in indices])
                if tile is not None:
                    analytical_tiles[indices[0]] = tile
    cache_order_available = all(indices == list(range(indices[0], indices[-1] + 1)) for indices in groups.values())
    legacy_accesses = {ij: state for ij, state in internal_acc.items() if wl.ops[ij[0]].fusion_group in legacy}
    staging, scratch = _buffer_reservations(hw, wl, legacy, legacy_accesses, loc_lvl, analytical_tiles)
    if _wafer_admission_tensors is not None:
        # Retain operation geometry for KV ownership while reserving only the
        # installed state. Workspace belongs to the dispatched wave shape.
        internal = internal | (wl.tensors().keys() - _wafer_admission_tensors)
        staging, scratch, peer_bytes = {}, {}, {}
    from vlsr.accuracy import choice as accuracy_choice
    staged_kernels = accuracy_choice("fused_stages") == "in_series"
    from vlsr.split_step import current as _step_edit
    if (edit := _step_edit()) is not None and not replaying:
        pin = edit.pins(lambda *a, **k: plan_residency(*a, priority=priority, allowed_classes=allowed_classes, aliases=shard_banks,
                                                       comm_overlap=comm_overlap, **k),
                        hw, wl, pin, internal, {m.name: peer_bytes.get(m.name, 0.0) + staging.get(m.name, 0.0) + scratch.get(m.name, 0.0)
                                                for m in hw.memory})
    home, res_records, used = decide("residency", lambda: plan_residency(
        hw, wl, priority=priority, pin=pin, allowed_classes=allowed_classes, skip=internal,
        resident_copies=_pipeline_resident_copies, preferred=preferred, aliases=shard_banks, comm_overlap=comm_overlap,
        scratch_groups=groups if hw.meta.get("_clock_domains") else None, working_room=_working_room,
        reserved_bytes={m.name: peer_bytes.get(m.name, 0.0) + staging.get(m.name, 0.0) +
                        scratch.get(m.name, 0.0) for m in hw.memory}), immutable=pricing_only)
    if edit is not None:
        used = edit.occupied(used)
    if nested:
        nested.used = used
    if pricing_only:
        res_records, used = list(res_records), used.copy()
    if replaying:
        check_capacity(hw, used, staging, scratch, peer_bytes, {})
    addressed_occupancy = physical_placement.region_occupancy(hw, layouts, res_records, {
        name: staging.get(name, 0.0) + scratch.get(name, 0.0) for name in addressable_tiers
    }, address_peers) if addressable_tiers else {}
    default_dram_layouts = (physical_placement.default_dram_layouts(hw, wl.ops, res_records, layouts,
                                                                   shared=_pool_address_layout)
                            if mapping_coverage == "all" else {})
    wafer_resident_excess = {}
    reticle_occupancy = {}
    if _wafer_layout_only and wafer is None:
        return res_records
    if wafer is not None:
        attention_groups = (ops for _, _, ops, _, _, kind in native_groups.values() if kind == "attention")
        def place_wafer():
            records, regional = wafer.place_cache(attention_groups, res_records, operations=wl.ops,
                                                 resident_copies=_pipeline_resident_copies)
            return records, regional, wafer.cache_layouts

        res_records, regional, wafer.cache_layouts = decide("wafer cache", place_wafer, immutable=pricing_only)
        if pricing_only:
            res_records = list(res_records)
        if _wafer_layout_only:
            return res_records
        regions = len(wafer.nodes)
        for level in {*regional, *peer_regions}:
            pieces = regional.get(level, [float()] * regions)
            # Co-resident peers occupy their own reticle layouts. Without one,
            # a peer reservation is a whole-stripe allocation spread evenly.
            peer = peer_regions.get(level) or (peer_bytes.get(level, float()) / regions,) * regions
            if len(peer) != regions:
                raise EvaluationError(f"shared pool residence in {level!r} names {len(peer)} reticles; "
                                      f"the wafer installs {regions}")
            used[level] = sum(pieces)
            reticle_occupancy[level] = [own + other for own, other in zip(pieces, peer)]
            peak = max(reticle_occupancy[level])
            fixed = (staging.get(level, float()) + scratch.get(level, float())) / regions
            capacity = level_capacity(hw, _level(hw, level)) / regions
            if peak + fixed > capacity + _REL_TOL:
                raise CapacityError(f"{level!r} needs {peak + fixed:g} B on its busiest reticle for resident data, "
                                    f"co-resident peers, staging and fused scratch but has {capacity:g} B")
            # Tier-wide checks add this to the resident and peer bytes, which
            # charges every reticle at the busiest one's occupancy.
            wafer_resident_excess[level] = max(float(), peak * regions - used[level] - peer_bytes.get(level, float()))
    tensors_all = wl.tensors()
    for t in sorted(internal):
        tens = tensors_all[t]
        res_records.append(ResidencyRecord(t, tens.cls, tens.fmt, tens.bytes, loc_lvl.name, 0.0,
                                           f"logical transient tiled in the fused scratch level {loc_lvl.name!r}",
                                           is_transient=True))
    if materialized:
        names_ = sorted(materialized)
        warnings.append(f"{len(names_)} transient tensor(s) materialized at their home level because a value is "
                        f"read outside its fused group or the pattern is not fused: {', '.join(names_)}")

    def op_home_levels(i: int, op: Op) -> Dict[str, MemoryLevel]:
        out_: Dict[str, MemoryLevel] = {}
        for j, a in enumerate(op.accesses):
            t = a.tensor.name
            inner = internal_acc.get((i, j), t in internal)    # an operand that an earlier member of its group loaded
            lvl = loc_lvl if inner else _level(hw, home[t])
            if t in out_ and out_[t].name != lvl.name:      # one op, two roles: charge the materialized one
                lvl = _level(hw, home[t])
            out_[t] = lvl
        return out_

    blocked = {}
    blocked_groups = set()
    unpriced = {}
    if _allow_partial_indexed:
        from vlsr.mappers.base import GatherMemoryCharacterizationError

        bandwidth_paths = {level.name: f"memory.{level.name}.bandwidth_bytes_per_s"
                           for level in hw.memory
                           if f"memory.{level.name}.bandwidth_bytes_per_s" in unpublished}
        for i, op in enumerate(wl.ops):
            if op.kind != "gather" and (not bandwidth_paths or not op.accesses):
                continue
            try:
                traffic = declared_traffic(op, op_home_levels(i, op), hw)
                if "staging" not in skip_terms:
                    traffic = with_staging(hw, traffic)
            except GatherMemoryCharacterizationError as error:
                gather_completion = error.memory_completion or {}
                if not gather_completion.get("missing") or not set(gather_completion["missing"]).issubset(
                        gather_completion.get("unpublished", {})):
                    raise
                blocked[i] = error
            else:
                missing = sorted(bandwidth_paths[level] for level, accesses in traffic.items()
                                 if level in bandwidth_paths and any(item.bytes for item in accesses.values()))
                if missing:
                    unpriced[i] = missing
            if (i in blocked or i in unpriced) and op.fusion_group in groups:
                blocked_groups.add(op.fusion_group)

    floor_stage = None
    # The generic pricing cache does not key entries by physical slice extents
    # or by array slot. Reprice those layouts through their full ledgers.
    addressed_routes = addressable_tiers or default_dram_layouts or rank_relocations or any(
        item.array is not None for item in constraints.values())
    cache = None if addressed_routes else active_cache()
    if floor_boundary is not None and not range_metrics and not (pricing_only and cache is not None and cache.floor_unchanged):
        from vlsr.physical_floor import StageFloor, boundary_credit

        credit = boundary_credit(floor_boundary)
        if profile is None:
            floor_stage = StageFloor(hw, wl, credit, ranks=n_chips, staging="staging" not in skip_terms,
                                     expert_aliases=shard_banks,
                                     warm_tensors=cache_accounting.warm_tensors if cache_accounting else ())
        else:
            credit.validate_hardware(hw)

    # Native workspace has bank-local allocations after residency, DMA staging,
    # controller queues and fused scratch. A bank slot is reserved for the entire kernel.
    mapper_workspace: Dict[str, Dict[str, float]] = {}
    residency_policy = hw.meta.get("residency", {})
    bank_regions = residency_policy.get("bank_regions", {})
    bank_stripes = residency_policy.get("bank_stripe_bytes", {})
    concurrent_workspace = any(u.concurrent_with for u in hw.compute)

    def workspace_budgets(unit: ComputeUnit, array_slot=None) -> Dict[str, WorkspaceBudget]:
        budgets = {}
        for level in hw.memory:
            if level.kind == "cache":
                continue
            name = level.name
            regions = bank_regions.get(name, unit.count if level.scope == "per_unit" else 1)
            if name in addressed_occupancy:
                regions = len(addressed_occupancy[name])
            slots_per_region = math.ceil(unit.count / regions)
            granule = math.ceil(bank_stripes.get(name, 0) / regions or level.access_granularity_bytes or 1)
            capacity = math.floor(level_capacity(hw, level) / regions)
            occupied = peer_bytes.get(name, 0.0) + used[name] + staging.get(name, 0.0) + scratch.get(name, 0.0)
            if name in addressed_occupancy:
                local = addressed_occupancy[name]
                resident = local[array_slot % regions] if array_slot is not None else max(local)
                occupied = resident * regions + staging.get(name, 0.0) + scratch.get(name, 0.0)
                if array_slot is not None:
                    slots_per_region = len((array_slot,))
            occupied += wafer_resident_excess.get(name, float())
            occupied += sum(workspace.get(name, 0.0) for u, workspace in mapper_workspace.items()
                            if concurrent_workspace and u != unit.name and name not in addressed_occupancy)
            # A partially occupied stripe can still fill another bank granule.
            allocated = math.ceil(occupied / (regions * granule)) * granule
            free = max(0, (capacity - allocated) // slots_per_region)
            budgets[name] = WorkspaceBudget(free, regions * slots_per_region, granule)
        return budgets

    def region_workspace_capacity():
        free = {}
        for name, occupants in addressed_occupancy.items():
            level = _level(hw, name)
            grain = level.access_granularity_bytes or 1
            regions = len(occupants)
            fixed = staging.get(name, 0.0) + scratch.get(name, 0.0)
            fixed = math.ceil(fixed / (regions * grain)) * grain
            capacity = level_capacity(hw, level) / regions
            for i, amount in enumerate(occupants):
                if amount + fixed > capacity:
                    raise CapacityError(f"placement.slices: {name!r} region {i} needs {amount + fixed:g} B; "
                                        f"the region has {capacity:g} B")
                free[name, i] = capacity - amount - fixed
        return free

    def reserve_workspace(unit: ComputeUnit, plan: TilePlan, kernel: _Kernel) -> None:
        slot = getattr(plan, "array_slot", None)
        if replaying:
            budgets = workspace_budgets(unit, slot)
            for level, size in plan.reserved_bytes.items():
                budget = budgets[level]
                total = budget.bytes_per_bank * budget.bank_slots
                if size > total + _REL_TOL:
                    raise CapacityError(f"memory.{level}.capacity_bytes: fixed plan workspace needs {size:g} B "
                                        f"across its banks for {unit.name!r}; {total:g} B is available")
        reservation = mapper_workspace.setdefault(unit.name, {})
        for level, size in plan.reserved_bytes.items():
            if level not in addressed_occupancy:
                reservation[level] = max(reservation.get(level, 0.0), size)
                continue
            regions = len(addressed_occupancy[level])
            grain = _level(hw, level).access_granularity_bytes or 1
            assignments = ((slot % regions, size),) if slot is not None else (
                (i, math.ceil(size / (regions * grain)) * grain) for i in range(regions))
            for index, amount in assignments:
                key = level, index
                kernel.region_workspace[key] = max(kernel.region_workspace.get(key, 0.0), amount)

    def wafer_weight_routes(plan):
        if plan.bank_local_input_roles and (plan.grid["m"] > 1 or plan.grid["g"] > 1):
            # Row and instance partitions can reuse a weight slice on
            # different reticles. Drive them from its single striped copy.
            return set(plan.bank_local_input_roles)
        return set()

    collective_rate = collective_only(hw, cache, coll_be)
    reuse_traffic = (pricing_only and cache is not None and _fixed_plan.plan.kernels and profile is None
                     and cache_accounting is None
                     and not analytical_tiles
                     and (collective_rate or cache.kind in {"matrix_service", "operand_intake", "vector_issue"})
                     and cache.supports_memory(mem_be) and vec_be.name == "roofline")
    captured_by_op = ({op: kernel for kernel in _fixed_plan.plan.kernels for op in kernel.ops}
                      if reuse_traffic else {})

    def record_array_heat(kernel, unit_name, runs, slots, selected=None):
        if not generated_heat:
            return
        from vlsr.floorplan_traffic import wave_runs

        work = kernel.thermal_array_work.setdefault(unit_name, defaultdict(float))
        for wave, repeats in wave_runs(runs, slots):
            for slot, issued in enumerate(wave, selected or 0):
                work[slot] += issued * repeats

    def charge_operand_ingress(kernel, unit_name, demand, installed, active, seconds, basis=None):
        intake = kernel.operand_ingress.setdefault(unit_name, {
            "bytes": 0.0, "installed_bytes_per_s": 0.0, "active_bytes_per_s": 0.0, "seconds": 0.0,
        })
        if basis:
            intake["basis"] = basis
        intake["bytes"] += demand
        intake["seconds"] += seconds
        # Members share the interface. Report peak supply and aggregate service.
        intake["installed_bytes_per_s"] = max(intake["installed_bytes_per_s"], installed)
        intake["active_bytes_per_s"] = max(intake["active_bytes_per_s"], active)
        intake["effective_bytes_per_s"] = intake["bytes"] / intake["seconds"] if intake["seconds"] else 0.0

    def apply_bank_service(kernel: _Kernel, unit: ComputeUnit, plan: TilePlan, fmt, workspace_tier=None) -> None:
        kernel.array_slot = plan.array_slot
        wave_banks = unit.count if plan.array_slot is None else 1
        record_array_heat(kernel, unit.name, ((panel.issued_macs or panel.rows * panel.columns, panel.repetitions)
                                              for panel in plan.panels), wave_banks, plan.array_slot)
        installed = unit.operand_ingress(fmt)
        if installed is not None:
            seconds = plan.ingress_wave_bytes / (installed / unit.count)
            active = installed * plan.active_banks / unit.count
            charge_operand_ingress(kernel, unit.name, plan.ingress_bytes, installed, active, seconds)
        routes = hw.capabilities.installation.get("controller_routes", {})
        if not plan.panels:
            return
        if include_latency:
            if _fixed_plan is not None and not replaying:
                kernel.boundary_input = plan, unit.name, fmt
            if reuse_traffic and cache.kind != "matrix_service":
                kernel.mapped_boundaries = captured_by_op[kernel.ops[0]].mapped_boundaries
            else:
                retained = ()
                if reuse_traffic:
                    original = captured_by_op[kernel.ops[0]]
                    if original.boundary_input and original.boundary_input[0] is plan:
                        retained = original.mapped_boundaries
                kernel.mapped_boundaries = compile_boundaries(
                    hw, unit, plan, fmt,
                    lambda access: with_staging(hw, access) if "staging" not in skip_terms else access, mem_be,
                    retained=retained,
                )
        if reuse_traffic:
            return
        local_tiers = {level.name for level in hw.memory if level.scope == "per_unit"}
        if workspace_tier is not None:
            local_tiers.add(workspace_tier)
        if not local_tiers and not routes and wafer is None and not hw.meta.get("floorplan_branches"):
            return
        def panel_accesses(traffic_by_level):
            accesses = {}
            for tier, operands in traffic_by_level.items():
                for role, traffic in operands.items():
                    _add_access(accesses, {tier: {plan.operands[role]: traffic}})
            return with_staging(hw, accesses) if "staging" not in skip_terms else accesses

        phases = tuple(tuple((panel_accesses(panel.operand_traffic_by_level), panel.repetitions) for panel in panels)
                       for panels in plan.panel_phases or (plan.panels,))
        if hw.meta.get("floorplan_branches"):
            from vlsr.floorplan_traffic import bank_specific, panel_payloads

            kernel.placed_panels += panel_payloads(hw, phases)
            kernel.placed_wave_latency = include_latency and (bank_specific(hw) or plan.array_slot is not None)
            if bank_specific(hw):
                local_tiers.update(hw.meta.get("residency", {}).get("bank_regions", {}))
        for level in local_tiers:
            regions = (unit.count if _level(hw, level).scope == "per_unit" else
                       bank_regions.get(level, 1))
            kernel.banked_memory_accesses[level] = wave_banks, regions, tuple(
                tuple((accesses.get(level, {}), repetitions) for accesses, repetitions in panels)
                for panels in phases
            )
        if wafer is not None:
            regions = len(wafer.nodes)
            cache_packets, cache_sources = wafer.cache_delivery(plan, unit.count)
            if plan.attention_schedule is not None and plan.attention_schedule.algorithm == "split_kv":
                query_packets, query_sources = wafer.split_query_delivery(plan, unit.count)
                for wave, packets in query_packets.items():
                    cache_packets[wave] = cache_packets.get(wave, ()) + packets
                for level, waves in query_sources.items():
                    by_wave = cache_sources.setdefault(level, {})
                    for wave, reticles in waves.items():
                        _add_access(by_wave.setdefault(wave, {}), reticles)
            kernel.wafer_input_packets = cache_packets
            for level, waves in cache_sources.items():
                for reticles in waves.values():
                    for access in reticles.values():
                        for name, traffic in access.items():
                            key = level, name
                            kernel.wafer_backing_reads[key] = kernel.wafer_backing_reads.get(key, float()) + traffic.read_bytes
            backing = {name for name in plan.operands.values() if tensor_cls.get(name) == "weight"}
            backing.update(plan.operands[role] for role in plan.bank_local_input_roles)
            backing.difference_update(plan.operands[role] for role in wafer_weight_routes(plan))
            mailbox = {plan.operands[role] for role in plan.exchange_operands}
            for tier in hw.memory:
                level = tier.name
                if level in local_tiers:
                    continue
                regional_phases = []
                for index, panels in enumerate(phases):
                    receiving = level == plan.mailbox_tier and index
                    sources = cache_sources.get(level, {}) if not index else {}
                    if receiving:
                        sources = {0: wafer.mailbox_source_accesses(plan, unit.count, index)}
                    local_tensors = backing | mailbox if level == plan.mailbox_tier and not index else backing
                    regional = tuple(
                        ({name: traffic for name, traffic in accesses.get(level, {}).items()
                          if name in local_tensors}, repetitions)
                        for accesses, repetitions in panels
                    )
                    if sources:
                        waves = defaultdict(lambda: defaultdict(dict))
                        for wave, reticles in sources.items():
                            for reticle, access in reticles.items():
                                _add_access(waves[wave], {reticle: access})
                        slot = 0
                        for demand_run, (accesses, repetitions) in zip(regional, panels):
                            if receiving:
                                writes = {name: dataclasses.replace(item, read_bytes=float(), gather_reads=())
                                          for name, item in accesses.get(level, {}).items() if item.write_bytes}
                                demand_run = (writes, repetitions)
                            demand, repeats = demand_run
                            for bank in range(slot, slot + repeats):
                                wave, bank_slot = divmod(bank, unit.count)
                                _add_access(waves[wave], {bank_slot % regions: demand})
                            slot += repeats
                        combined = []
                        for _, reticles in sorted(waves.items()):
                            combined.extend((reticles.get(region, {}), 1) for region in range(regions))
                            if unit.count > regions:
                                combined.append(({}, unit.count - regions))
                        regional = tuple(combined)
                    regional_phases.append(regional)
                if any(access for phase in regional_phases for access, _ in phase):
                    kernel.banked_memory_accesses[level] = unit.count, regions, tuple(regional_phases)
        # A bank-assigned corridor carries the busiest bank's transfers in
        # each wave. Dependency phases cannot borrow unused lanes from one another.
        for route in routes.values():
            name = route.get("link")
            if name is None or "branches" in route:
                continue
            controller_banks = route["lane_count"] // route["lanes_per_bank"]
            per_bank_rate = hw.link(name).bandwidth_bytes_per_s / controller_banks
            payload_tiers = {level.name for level in hw.memory if name in link_path(level)}
            request_tiers = {level.name: level for level in hw.memory
                             if name in request_route_links(level, hw.links)}

            def bank_link_bytes(tier, traffic):
                payload = (traffic.bytes + sum(packet_header_bytes(hw.link(name), traffic))
                           if tier in payload_tiers else float())
                level = request_tiers.get(tier)
                if level is None:
                    return payload
                accesses = (traffic,)
                return payload + sum(command for link, command in request_link_bytes(
                    level, accesses, memory_access_directions(level, accesses), hw.links) if link == name)

            payloads = tuple(tuple(
                ({(tier, tensor): bank_link_bytes(tier, traffic) for tier, tensors in accesses.items()
                  if tier in payload_tiers or tier in request_tiers for tensor, traffic in tensors.items()}, repetitions)
                for accesses, repetitions in panels) for panels in phases
            )
            kernel.banked_link_payloads[f"link:{name}"] = per_bank_rate, wave_banks, payloads

        if plan.panel_phases:
            def scale_access(accesses, repetitions):
                return {level: {
                    name: dataclasses.replace(traffic, read_bytes=traffic.read_bytes * repetitions,
                                              write_bytes=traffic.write_bytes * repetitions,
                                              gather_reads=traffic.gather_reads * repetitions)
                    for name, traffic in by_tensor.items()
                } for level, by_tensor in accesses.items()}

            ordered = []
            for index, panels in enumerate(phases):
                phase = _Kernel(kernel.name, [], (unit.name,) if hw.meta.get("_clock_bridges") else (),
                                fused=True, serial_service=True)
                for accesses, repetitions in panels:
                    _add_access(phase.access, scale_access(accesses, repetitions))
                if hw.meta.get("_clock_bridges"):
                    for panel in plan.panel_phases[index]:
                        for member, traffic in (panel.boundary_by_member or {}).items():
                            access = panel_accesses(traffic)
                            _add_access(phase.clock_phase_accesses.setdefault(member, {}),
                                        scale_access(access, panel.repetitions))
                phase.banked_memory_accesses = {
                    name: (banks, regions, (panels[index],))
                    for name, (banks, regions, panels) in kernel.banked_memory_accesses.items()
                }
                phase.banked_link_payloads = {
                    name: (rate, banks, (panels[index],))
                    for name, (rate, banks, panels) in kernel.banked_link_payloads.items()
                }
                if kernel.placed_panels:
                    phase.placed_panels = (kernel.placed_panels[index],)
                    phase.placed_wave_latency = kernel.placed_wave_latency
                if include_latency:
                    phase.memory_paths = memory_paths(
                        hw, phase.access, mem_be,
                        omit_placed_branches=bool(phase.placed_wave_latency and kernel.mapped_boundaries))
                ordered.append(phase)
            kernel.ordered_memory = tuple(ordered)


    shape_cache: Dict[Tuple, Tuple[MappingResult, Tuple[str, ...], Optional[str]]] = {}
    addressed_tensors = layouts.keys() | default_dram_layouts.keys()
    native_plan_cache = native_plans()
    joined_picks: Dict[Any, int] = {}
    cache_stats = {"hits": 0, "misses": 0}
    calibrated_fallbacks: set = set()

    def run_mapper(op: Op, unit: ComputeUnit, hl: Mapping[str, MemoryLevel], k: _Kernel
                   ) -> Tuple[MappingResult, Optional[str]]:
        if op.name in nested:
            return nested.map(op, unit, hw, hl), None
        mp = mapper_for(unit, op.kind)
        plan_candidates = getattr(mp, "plan_candidates", None)
        can_plan = plan_candidates is not None and op.kind == "matmul"
        constraint = constraints.get(op.name)
        required = constraint is not None and constraint.native
        if required and (not can_plan or mp.name != "accelforge" or profile is not None):
            raise constraint.error(f"{op.name!r} requires an executable AccelForge matrix loop plan")
        group_reason = (group_fallbacks.get(k.name, "GEMM belongs to a fused kernel")
                        if can_plan and k.fused else None)
        budgets = (workspace_budgets(unit, constraint.array if constraint else None)
                   if can_plan and profile is None and not k.fused else None)
        names = tuple(a.tensor.name for a in op.accesses)
        alias = tuple(names.index(n_) for n_ in names)          # which accesses share a tensor
        key = (getattr(mp, "name", type(mp).__name__), id(mp), unit.name, k.pattern, bool(unit.gemm_tiling), tuple(sorted(unit.work_group.items())),
               op.kind, op.compute_fmt, op.flops,
               op.m, op.n, op.k, op.count, tuple(sorted(op.vector_ops.items())), op.gather_rows,
               op.gather_row_bytes, alias, constraint if required else None,
               (k.fused, tuple(budgets.items()) if budgets is not None else None,
                tuple((name, act_given.get(name, act_given.get(shard_banks.get(name, name))))
                      for name in names) if budgets is not None and act_given else None) if can_plan else None,
               tuple((a.tensor.cls, a.tensor.fmt, a.tensor.bytes, a.tensor.transient, a.tensor.address_index,
                      a.read_bytes, a.write_bytes, a.operand_bytes, hl[a.tensor.name].name) for a in op.accesses))
        # The local winner depends on the current cache history and addressed
        # physical path. Equal shapes and tier names do not guarantee equal prices.
        cacheable = _mapping_selection is None and (
            budgets is None or (cache_accounting is None and addressed_tensors.isdisjoint(names))
        )
        hit = shape_cache.get(key) if cacheable else None
        if hit is not None:
            cache_stats["hits"] += 1
            res, old, fallback = hit
            rename = dict(zip(old, names))                       # alias pattern is equal, so this is 1:1
            acc_new: Dict[str, Dict[str, LevelTraffic]] = {}
            for l, per in res.accesses.items():
                for t, tr in per.items():
                    slot = acc_new.setdefault(l, {}).setdefault(rename.get(t, t), LevelTraffic(random=tr.random,
                                                                                            staged=tr.staged,
                                                                                            row_bytes=tr.row_bytes))
                    slot.read_bytes += tr.read_bytes
                    slot.write_bytes += tr.write_bytes
                    slot.gather_reads += tr.gather_reads
                    slot.independent_lines += tr.independent_lines
            plan = res.plan
            if plan is not None:
                plan = dataclasses.replace(plan, operands={role: rename[name] for role, name in plan.operands.items()})
                reserve_workspace(unit, plan, k)
            stream = res.cache_stream
            if stream:
                from vlsr.cache_stream import rename_program

                stream = rename_program(stream, rename)
            return dataclasses.replace(res, accesses=acc_new, notes=list(res.notes), cache_stream=stream,
                                       cycles_by_class=dict(res.cycles_by_class), plan=plan), group_reason or fallback
        cache_stats["misses"] += 1
        fallback = None
        candidates = ()
        if budgets is not None:
            if required:
                try:
                    candidates, fallback = plan_candidates(op, unit, hw, hl, budgets, constraint=constraint)
                except EvaluationError as exc:
                    raise constraint.error(f"{op.name!r}: {exc}") from exc
                if not candidates:
                    raise constraint.error(f"{op.name!r}: {fallback or 'no legal loop plan'}")
            else:
                candidates, fallback = plan_candidates(op, unit, hw, hl, budgets)
        elif can_plan:
            fallback = group_reason or "a software stack profile supplies the mapping assumptions"
        if candidates:
            rank_candidate = lambda candidate: candidate_cost(candidate, unit, k, op)
            res = (min(candidates, key=rank_candidate) if _mapping_selection is None
                   else _mapping_selection.choose(op.name, candidates, rank_candidate))
            if fallback:
                res = dataclasses.replace(res, candidate_rejections=fallback)
                fallback = None
            reserve_workspace(unit, res.plan, k)
        else:
            res = mp.map(op, unit, hw, dict(hl))
        for lname in res.accesses:
            _level(hw, lname)
        if cacheable:
            shape_cache[key] = (res, names, fallback)
        return res, fallback

    from vlsr.hardware_coverage import nullable_sum

    # ---- interconnect ------------------------------------------------------------------
    ic = resolved_interconnect(hw, include_latency=not _exclude_collective_latency)
    collective_latency_path = f"links.{ic.link}.latency_ns" if ic.link else "system.interconnect.latency_us"
    missing_collective_latency = (ic.latency_us is None and collective_latency_path in unpublished
                                  and not network_levels)
    if missing_collective_latency:
        # Compute the bandwidth-only service ceiling. Qualification retains the missing input.
        ic = dataclasses.replace(ic, latency_us=0.0)
    collective_system = hw.system
    hierarchy = collective_system.collective_hierarchy
    if _exclude_collective_latency and hierarchy.get("within", {}).get("latency_us") is not None:
        within = {**hierarchy["within"], "latency_us": float()}
        collective_system = dataclasses.replace(collective_system,
                                                collective_hierarchy={**hierarchy, "within": within})
    kernels: List[_Kernel] = []
    if traffic_log.get() is not None:                  # the last evaluation of the step is the one that stays
        traffic_log.get().clear()
        traffic_log.get()["step"] = wl
    full_read_links: set = set()

    owned_tiers = {level.name: level.owner for level in hw.memory if level.owner is not None}

    def check_tier_ownership(accesses, consumer):
        for tier, traffic in accesses.items():
            owner = owned_tiers.get(tier)
            if owner is not None and owner != consumer and any(tr.bytes for tr in traffic.values()):
                endpoint = f"hardware.compute.{consumer}" if consumer else "the collective endpoint"
                raise EvaluationError(f"hardware.memory.{tier}.owner: {endpoint} has no declared delivery "
                                      f"route to the port owned by hardware.compute.{owner}")

    def stationary_register_cost(unit: ComputeUnit, fmt: str, plan: TilePlan, notes: List[str], *, missing=None):
        if plan.dataflow == "output_stationary":
            return {"native_operand_values_written": plan.native_stationary_values,
                    "physical_tile_loads": plan.stationary_loads, "charged_writes": int(),
                    "energy_j": float(), "mode": "output accumulator charged as MAC work"}
        writes_for_array, mode = weight_load_writes(unit, fmt)
        values_per_tile = (unit.shape[0] * unit.physical_columns(fmt) if unit.systolic_columns_by_format
                           else math.prod(unit.shape))
        writes_per_value = writes_for_array // values_per_tile
        values = plan.native_stationary_values
        writes = values * writes_per_value
        pj = unit.stationary_write_energy_pj.get(fmt, unit.weight_load_pj_per_pe.get(fmt))
        if writes and pj is None:
            notes.append(f"stationary register writes lack energy on {unit.name} at {fmt}")
            if missing is not None:
                write_field = f"compute.{unit.name}.stationary_write_energy_pj.{fmt}"
                load_field = f"compute.{unit.name}.weight_load_pj_per_pe.{fmt}"
                # The legacy weight-load coefficient also prices these writes.
                missing.add(load_field if write_field not in unpublished and load_field in unpublished
                            else write_field)
        return {"native_operand_values_written": values, "physical_tile_loads": plan.stationary_loads,
                "writes_per_operand_value": writes_per_value, "charged_writes": writes,
                "energy_pj_per_write": pj, "energy_j": None if writes and pj is None else writes * (pj or 0.0) * PJ,
                "mode": mode}

    cache_line_paths = {}

    def apply_cache(kernel, op, accesses, stream=(), *, record, compiled=True):
        if cache_accounting is None:
            return accesses
        if not record and kernel.cache_trial_window is None:
            kernel.cache_trial_window = cache_accounting.window.fork()
        accesses, circuit = cache_accounting.apply(
            op, accesses, stream, record=record,
            run_affine=compiled and cache_order_available
            and not (kernel.ordered_memory or kernel.includes_memory_time)
            and (wafer is None or (op is not None and op.ordered_spans and not kernel.tile_plans)),
            trial_window=None if record else kernel.cache_trial_window,
        )
        for level, (seconds, energy) in circuit.items():
            kernel.serial_service = True
            kernel.cache_port_s[level] = kernel.cache_port_s.get(level, 0.0) + seconds
            key = f"memory:{level}"
            kernel.energy[key] = kernel.energy.get(key, 0.0) + energy * PJ
        rewritten = {backing.name for name, (_, backing, _) in cache_accounting.tiers.items() if name in accesses}
        if rewritten:
            kernel.serial_service = True
            kernel.cache_rewritten_levels.update(rewritten)
            # Native wave completion is tied to the untransformed boundary.
            # Price the rewritten path at the rank boundary with no overlap.
            kernel.mapped_boundaries = ()
            _label(kernel, "cache", "HayStack affine LRU demand and serialized cache service", UNVALIDATED)
            if wafer is not None:
                for tier, (level, backing, geometry) in cache_accounting.tiers.items():
                    array = accesses.get(tier)
                    if not array:
                        continue
                    line = geometry.line_bytes
                    backing_events = [entry for tensor in array for entry in accesses[backing.name][tensor].independent_lines]
                    fills = sum(reads for _, reads, _ in backing_events)
                    drains = sum(writes for _, _, writes in backing_events)
                    lookups = sum(tr.read_bytes for tr in array.values()) / line - drains
                    stores = sum(tr.write_bytes for tr in array.values()) / line - fills
                    endpoint = hw.meta["fabric"]["memory"][tier]["wafer_reticle"]
                    command = (level.controller_pipeline or {}).get("request_bytes", line)
                    routing = wafer.tagged_requests(endpoint, lookup=lookups, reads=lookups - stores, writes=stores,
                                                   fills=fills, drains=drains, line=line, command=command)
                    price_wafer_transfer(kernel, routing)
                    regional_service = (fills + drains) * line * len(wafer.nodes) / level_bandwidth(hw, backing)
                    kernel.cache_region_service_s[backing.name] = (
                        kernel.cache_region_service_s.get(backing.name, float()) + regional_service)
            if include_latency:
                for name, (level, backing, geometry) in cache_accounting.tiers.items():
                    if name not in accesses:
                        continue
                    line = geometry.line_bytes
                    owners = hw.meta["chips_per_package"] if level.scope == "per_package" else 1
                    parallel = geometry.banks * geometry.slices if geometry.port_schedule == "balanced" else 1
                    paths = kernel.cache_backing_paths.setdefault(backing.name, [])
                    for tensor in accesses[name]:
                        traffic = accesses[backing.name][tensor]
                        for direction in ("read_bytes", "write_bytes"):
                            volume = getattr(traffic, direction)
                            if not volume:
                                continue
                            key = backing.name, direction, traffic.random, line
                            if key not in cache_line_paths:
                                transaction = LevelTraffic(**{direction: line})
                                cache_line_paths[key] = memory_paths(
                                    hw, {backing.name: {tensor: transaction}}, mem_be)
                            paths.append((volume / line * owners / parallel, cache_line_paths[key]))
        return accesses

    def candidate_cost(result: MappingResult, unit: ComputeUnit, kernel: _Kernel, op: Op
                       ) -> Tuple[float, float, float]:
        fmt = op.compute_fmt
        plan = result.plan
        trial = _Kernel(kernel.name, [], (unit.name,), fused=False)
        trial.comp_cycles_s[unit.name] = result.cycles / (unit.freq_ghz * HZ_PER_GHZ)
        apply_bank_service(trial, unit, plan, fmt)
        trial.access = result.accesses if "staging" in skip_terms else with_staging(hw, result.accesses)
        trial.access = apply_cache(trial, op, trial.access, result.cache_stream, record=False,
                                   compiled=not result.includes_memory_time)
        if not addressed_tensors.isdisjoint(plan.operands.values()):
            trial.access = {level: dict(traffic) for level, traffic in trial.access.items()}
            address_memory(trial)
        if include_latency:
            trial.memory_paths = memory_paths(hw, trial.access, mem_be,
                                              omit_placed_branches=bool(trial.placed_wave_latency and trial.mapped_boundaries))
            trial.tile_plans[kernel.name] = plan
        price_accesses(trial, trial.access, timed=None, record=False)
        price_placed_wires(trial, record=False)
        if wafer is not None:
            price_wafer_plan(trial, unit, plan)
        charge_partial_sums(trial, unit, op, result)
        price_clock_handoffs(trial)
        if unit.min_kernel_us and "min_kernel" not in skip_terms:
            trial.min_kernel_s = unit.min_kernel_us * US
        rule = overlap_rule(hw, kernel.pattern, None) if kernel.pattern is not None else None
        seconds, _, _ = _kernel_terms(hw, trial, 1.0, overlap if rule is None else rule, mem_be)
        register = stationary_register_cost(unit, fmt, plan, [])
        macs = macs_of(op) if result.issued_macs is None else result.issued_macs
        arithmetic_j = macs * unit.energy_pj_per_mac.get(fmt, 0.0) * PJ
        return (seconds, sum(trial.energy.values()) + (register["energy_j"] or 0.0) + result.extra_energy_pj * PJ + arithmetic_j,
                sum(plan.reserved_bytes.values()))

    def wafer_operand_payload(acc):
        # Operations without an ordered bank plan use rank-wide transfers.
        # This includes updates to the placed KV cache.
        return sum(tr.bytes if tensor_cls.get(name) == "kv_cache" else tr.read_bytes
                   for tier, traffic in acc.items() for name, tr in traffic.items()
                   if (tensor_cls.get(name) != "weight" and not tr.independent_lines
                       and (cache_accounting is None or tier not in cache_accounting.tiers)))

    def price_wafer_transfer(kernel, transfer, phase=None):
        if not transfer.edge_usage:
            return
        kernel.wafer_s += transfer.seconds
        if phase is not None:
            kernel.wafer_phase_s[phase] = kernel.wafer_phase_s.get(phase, float()) + transfer.seconds
        kernel.wafer_transfers.append(transfer)
        kernel.uses_network = True
        energy_key = f"link:{wafer.name}"
        kernel.energy[energy_key] = kernel.energy.get(energy_key, 0.0) + wafer.energy(transfer)

    def price_wafer_plan(kernel, unit, plan):
        from vlsr.wafer import MappedStitchPhase

        if not plan.panels:
            return
        # Weight and KV views stay with consuming banks. Route only the
        # backing inputs requested by each physical wave.
        roles = {role for role, name in plan.operands.items()
                 if tensor_cls.get(name) != "weight" and name not in wafer.cache_layouts
                 and role not in plan.exchange_operands}
        roles.difference_update(plan.bank_local_input_roles)
        routed = wafer_weight_routes(plan)
        roles.update(routed)
        shared_roles = plan.shared_input_roles
        if routed and plan.grid["g"] == plan.grid["n"] == 1:
            shared_roles = (*shared_roles, *sorted(routed))
        if plan.attention_schedule is not None and plan.attention_schedule.algorithm == "split_kv" and "Q" in roles:
            roles.remove("Q")
        phases = plan.panel_phases or (plan.panels,)
        banks = unit.count if plan.array_slot is None else 1
        for index, panels in enumerate(phases):
            extra = kernel.wafer_input_packets if not index else None
            inputs = wafer.mapped_input_waves(panels, banks, roles, shared_roles, extra,
                                            first_bank=plan.array_slot or 0)
            kernel.wafer_stitch_phases[index] = MappedStitchPhase(inputs)
            for transfer in inputs.batches:
                price_wafer_transfer(kernel, transfer, index)
        if plan.mailbox_tier is not None:
            # Producer-local mailbox reads follow all shard writes. The
            # joined evaluator serializes this service with its bank phases.
            for index, transfer in enumerate(wafer.mailbox(plan, unit.count), 1):
                phase_index = index if plan.exchange_scans else len(phases) - 1
                price_wafer_transfer(kernel, transfer, phase_index)
                if transfer.edge_usage and phase_index in kernel.wafer_stitch_phases:
                    phase = kernel.wafer_stitch_phases[phase_index]
                    kernel.wafer_stitch_phases[phase_index] = replace(phase, mailbox=(*phase.mailbox, transfer))

    def stack_keys(k: _Kernel, op: Op) -> List[str]:
        base = ([k.pattern, "default"] if k.fused and k.pattern else
                op_keys(op, op.stack_kind,
                        structural_kind(op) if op.kind == "vector" else op.kind))
        return qualified_keys(base, op)

    def library_tiling(unit: ComputeUnit, k: _Kernel, op: Op) -> ComputeUnit:
        """The unit as the op's stack entry runs it: an entry with gemm_tiling false (an implementation whose
        matmuls are not library GEMMs, e.g. fused attention) maps them without the unit's GEMM tile model."""
        if not unit.gemm_tiling or profile is None:
            return unit
        skey_, sop_ = profile.entry(stack_keys(k, op))
        if _stack_for_op(sop_, op)[0].gemm_tiling:
            return unit
        k.notes.append(f"{op.name}: not tiled as a library GEMM ({profile.name}.{skey_} sets gemm_tiling false): "
                       f"{unit.name}'s plain matrix rate")
        return dataclasses.replace(unit, gemm_tiling=dict())

    # for the stack's calls rules: fusion-group members, and each layer's expert count
    group_members: Dict[str, List[Op]] = {}
    layer_experts: Dict[Any, int] = {}
    for o in wl.ops:
        if o.fusion_group:
            group_members.setdefault(o.fusion_group, []).append(o)
        # experts: matmuls with several instances over weight tensors (attention's per-head
        # matmuls read activations and the KV cache, not weights)
        if o.kind == "matmul" and o.count > 1 and any(a.tensor.cls == "weight" for a in o.accesses):
            layer_experts[o.layer] = max(layer_experts.get(o.layer, 0), int(o.count))
    op_kernel: Dict[int, int] = {}
    group_kernel: Dict[str, int] = {}

    vec_units = [u for u in hw.compute if u.kind in VECTOR_KINDS]

    last_routes: Tuple[Any, ...] = (None, None, None, ())

    def route_classes(
        op_eff: Op, unit: ComputeUnit, conversion_source: Optional[Op] = None,
    ) -> List[Tuple[ComputeUnit, Op]]:
        """Split a vector op's element-op classes over the units that list them (an exp on an SFU
        unit, the rest on the vector unit). Classes the chosen unit lists stay on it.

        The vector search, the physical floor and the kernel's own pricing ask for one operation in turn,
        so the latest answer is kept; operations and units are immutable."""
        nonlocal last_routes
        if last_routes[0] is not op_eff or last_routes[1] is not unit or last_routes[2] is not conversion_source:
            last_routes = op_eff, unit, conversion_source, tuple(split_classes(op_eff, unit, conversion_source))
        return list(last_routes[3])

    def split_classes(op_eff: Op, unit: ComputeUnit, conversion_source: Optional[Op]) -> List[Tuple[ComputeUnit, Op]]:
        scaled_cast = has_scaled_cast(op_eff)
        if scaled_cast and unit.direct_rate:
            raise EvaluationError(f"operation {op_eff.name!r}: dependent issue latency needs a clocked compute unit")
        if unit.vector_instructions or not op_eff.vector_ops or unit.kind not in VECTOR_KINDS:
            return [(unit, op_eff)]
        parts: Dict[str, Dict[str, float]] = {}
        constraint = constraints.get(op_eff.name)
        mapping_pin = constraint is not None and constraint.unit is not None
        pinned = mapping_pin or op_eff.kind in unit_for
        eligible = [] if pinned else [
            u for u in vec_units if u.name != unit.name and not u.exact_vector_instructions
        ]
        available = [u for u in [unit, *eligible] if _unit_accepts(u, op_eff)
                     and (not op_eff.vector_dependency or not u.direct_rate)]
        # A joined mapper already accounted for its traffic. Retain the original
        # operands only as format evidence for a directional bank.
        cast_op = op_eff
        if conversion_source is not None and not op_eff.accesses and not op_eff.vector_conversions:
            cast_op = dataclasses.replace(op_eff, accesses=conversion_source.accesses)
        # A scaled conversion, or a directional cast recipe, runs complete on one clocked bank.
        directional = op_eff.vector_ops.get("convert", 0) and _directional_casts(cast_op, unit)
        cast_classes = _vector_class_mix(cast_op, unit, "convert") if scaled_cast or directional else {}
        counts = _vector_class_work(cast_op, unit)
        if counts.get("convert", 0) and not scaled_cast:
            # Another bank may issue the casts through its measured directional opcodes.
            for candidate in available:
                if (issue_rate(candidate, "convert", op_eff.compute_fmt) or 0) > 0:
                    break
                recipe = _directional_casts(cast_op, candidate)
                if recipe:
                    conversions = counts.pop("convert")
                    parts[candidate.name] = {opcode: conversions * amount for opcode, amount in recipe.items()}
                    break
        for c, n_ in counts.items():
            target = next((u for u in available if (c not in cast_classes or u.name == unit.name)
                           and (issue_rate(u, c, op_eff.compute_fmt) or 0) > 0), None)
            if target is None:
                if pinned or c in cast_classes:
                    message = f"unit {unit.name!r} has no positive {c!r} rate at {op_eff.compute_fmt}"
                    if mapping_pin:
                        raise constraint.error(message)
                    raise EvaluationError(message)
                raise EvaluationError(
                    f"op {op_eff.name!r} needs {c!r} element-ops but no vector unit on {hw.name!r} states a positive "
                    f"vector_rates[{c!r}] (or [{c}:{op_eff.compute_fmt}])")
            work = parts.setdefault(target.name, {})
            work[c] = work.get(c, 0) + n_
        out_ = []
        if not parts:
            return [(unit, op_eff)]
        traffic_owner = unit.name if unit.name in parts else next(iter(parts))
        total_issued = sum(sum(work.values()) for work in parts.values())
        for uname, vops in parts.items():
            u = hw.unit(uname)
            share = sum(vops.values()) / max(total_issued, 1e-300)
            sub = dataclasses.replace(op_eff, vector_ops=vops, flops=op_eff.flops * share,
                                      accesses=op_eff.accesses if uname == traffic_owner else (),
                                      vector_accesses=(), vector_schedule=None)
            out_.append((u, sub))
        return out_

    def vector_work(op, counts):
        return dataclasses.replace(op, vector_ops=counts, flops=sum(
            amount * FLOPS_PER_ELEMENT_OP.get(cls, float()) for cls, amount in counts.items()
        ))

    def address_memory(kernel):
        tiers = addressable_tiers | {item.tier for item in default_dram_layouts.values()}
        for level in tiers & kernel.access.keys():
            traffic = kernel.access[level]
            memory = _level(hw, level)
            if memory.dram_timing:
                for name in layouts.keys() & traffic.keys():
                    traffic[name] = dataclasses.replace(traffic[name], dram_extents=layouts[name].traffic(traffic[name], name))
                for name in default_dram_layouts.keys() & traffic.keys():
                    if traffic[name].address_ranges:
                        extents = default_dram_layouts[name].traffic(traffic[name], name)
                        traffic[name] = dataclasses.replace(traffic[name], dram_extents=extents)
            elif layouts.keys() & traffic.keys():
                kernel.addressed_access[level] = physical_placement.region_traffic(memory, traffic, layouts)

    def vector_ports(kernel, candidate, unit, cache_append=None):
        if not candidate.panel_runs:
            return
        panels = tuple(candidate.ordered_panels())
        for name in candidate.cycles_by_unit:
            record_array_heat(kernel, name, ((panel.rows * panel.columns, panel.repetitions) for panel in panels),
                              unit.count)
        phases = (tuple((panel.operand_traffic_by_level, panel.repetitions) for panel in panels),)
        if hw.meta.get("floorplan_branches"):
            from vlsr.floorplan_traffic import panel_payloads

            staged = (tuple((access if "staging" in skip_terms else with_staging(hw, access), repeats)
                            for access, repeats in phases[0]),)
            kernel.placed_panels = panel_payloads(hw, staged)
            kernel.placed_wave_latency = False
        for level in hw.memory:
            if level.scope != "per_unit":
                continue
            kernel.banked_memory_accesses[level.name] = unit.count, unit.count, (
                tuple((access.get(level.name, {}), repeats) for access, repeats in phases[0]),)
        if wafer is not None:
            roles = {name for panel in panels for name in panel.resident_reads}
            for transfer in wafer.mapped_inputs(panels, unit.count, roles, ()):
                price_wafer_transfer(kernel, transfer)
            local = candidate.bank_local_buffers
            if cache_append is not None:
                local = (*local, cache_append.tensor)
                transfers, owners, regional_bytes = wafer.mapped_cache_append(panels, unit.count, cache_append)
                for transfer in transfers:
                    price_wafer_transfer(kernel, transfer)
                level = _level(hw, cache_append.tier)
                kernel.cache_region_service_s[level.name] = regional_bytes * len(wafer.nodes) / level_bandwidth(hw, level)
            else:
                owners = None
            for transfer in wafer.mapped_outputs(panels, unit.count, local=local):
                price_wafer_transfer(kernel, transfer)
            return owners

    def vector_candidate_cost(candidate, kernel, op, cache_append=None):
        trial = _Kernel(kernel.name, [], tuple(candidate.cycles_by_unit), fused=False)
        trial.serial_service = bool(candidate.reserved_bytes)
        for name, cycles in candidate.cycles_by_unit.items():
            trial.comp_cycles_s[name] = cycles / (hw.unit(name).freq_ghz * HZ_PER_GHZ)
        trial.access = candidate.accesses if "staging" in skip_terms else with_staging(hw, candidate.accesses)
        address_memory(trial)
        vector_ports(trial, candidate, hw.unit(next(iter(candidate.cycles_by_unit))), cache_append)
        if include_latency:
            trial.memory_paths = memory_paths(hw, trial.access, mem_be)
        price_accesses(trial, trial.access, timed=None, record=False)
        rule = overlap_rule(hw, kernel.pattern, op.n) if kernel.pattern is not None else None
        return _kernel_terms(hw, trial, 1.0, overlap if rule is None else rule, mem_be)[0]

    def charge_partial_sums(kernel, matrix, op, result, plan=None):
        name = matrix.partial_sum_unit
        if name is None or op.kind != "matmul" or matrix.kind != "systolic" or not (op.m and op.n and op.k):
            return None
        folds = math.ceil(op.k / matrix.shape[0])
        adds = result.partial_sum_adds
        if adds is None:
            adds = op.m * op.n * op.count * (folds - 1) * (computed_fraction(op) or 1.0)
        if not adds:
            return None
        mapped = plan or result.plan
        banks = (mapped.active_banks if mapped else min(
            matrix.count, op.count * math.ceil(op.n / matrix.physical_columns(op.compute_fmt))))
        fmt = matrix.accumulator_fmt[op.compute_fmt]
        add = Op(f"{op.name}.merge_partials", "vector", op.phase, adds, fmt,
                 vector_ops={"add": adds}, vector_storage_lowered=True)
        unit = hw.unit(name)
        active = dataclasses.replace(unit, count=min(unit.count, banks))
        cost = _vector_result(vec_be.vector_op_cost(add, active, hw, {}), active, add)
        depth = folds - 1 if result.partial_sum_depth is None else result.partial_sum_depth
        native_add = "int_add" if fmt == "int32" else "add"
        ready = depth * active.vector_instructions[native_add] / (active.freq_ghz * HZ_PER_GHZ)
        seconds = max(cost.time_s, ready)
        kernel.comp_cycles_s[name] = kernel.comp_cycles_s.get(name, float()) + seconds
        previous = kernel.comp_class.get(name)
        if previous is None or seconds > previous[1]:
            kernel.comp_class[name] = (native_add, seconds)
        key = f"compute:{name}"
        kernel.energy[key] = kernel.energy.get(key, float()) + cost.energy_j
        kernel.notes.append(f"{op.name}: {adds:g} {fmt} partial-sum adds on {name}; accumulator traffic is in the matrix plan")
        kernel.units = tuple(sorted(set(kernel.units) | {name}))
        for pair, words in vector_handoffs(hw, matrix.name, name, add).items():
            kernel.compute_handoffs[pair] = kernel.compute_handoffs.get(pair, 0) + words
        return unit, add

    def mapped_vector_op(op, member, unit):
        from vlsr.vector import conversion_mix

        conversions = op.vector_conversions
        issued = op.vector_ops if member.issued_vector_ops is None else member.issued_vector_ops
        if (unit.vector_instructions and not conversions
                and ("convert" in issued or "convert" in op.vector_dependency)):
            conversions = conversion_mix(op)
        bound = dataclasses.replace(op, accesses=(), compute_fmt=member.compute_fmt or op.compute_fmt,
                                    vector_conversions=conversions, vector_accesses=(), vector_schedule=None)
        modeled = bound if member.issued_vector_ops is None else vector_work(bound, member.issued_vector_ops)
        if member.floor_vector_ops is not None:
            bound = vector_work(bound, member.floor_vector_ops)
        if member.storage_casts:
            # The floor retains one traversal of each operand. The selected panel prices its actual casts.
            bound = dataclasses.replace(bound, accesses=op.accesses)
        return bound, modeled

    def mapped_vector_service(vc, sub, unit, member, matrix):
        if member.bank_schedule:
            from vlsr.mappers.vector import bank_schedule_cycles

            return max(vc.time_s, bank_schedule_cycles(unit, member.bank_schedule) / (unit.freq_ghz * HZ_PER_GHZ)), vc.bound
        if member.compute_cycles is not None:
            return max(vc.time_s, member.compute_cycles / (unit.freq_ghz * HZ_PER_GHZ)), vc.bound
        if member.bank_work_by_class:
            counts = {cls: amount * member.bank_work_by_class[cls] for cls, amount in sub.vector_ops.items()}
            bank = dataclasses.replace(unit, count=unit.count // matrix.count)
            work = vector_work(sub, counts)
            service = _vector_result(vec_be.vector_op_cost(work, bank, hw, {}), bank, work)
            return service.time_s, service.bound
        if member.bank_work is not None:
            return vc.time_s * matrix.count * member.bank_work, vc.bound
        return vc.time_s, vc.bound

    def mapped_vector_boundary(kernel, sub, unit, member, matrix, member_index, seconds):
        if not kernel.mapped_boundaries:
            return
        bank = dataclasses.replace(unit, count=unit.count // matrix.count)

        def bank_work_s(ops):
            counts = {cls: count for cls, count in ops.items() if cls in sub.vector_ops and count}
            if not counts:
                return float()
            work = vector_work(sub, counts)
            if unit.vector_instructions:
                work = dataclasses.replace(work, vector_dependency=tuple(
                    cls for cls in work.vector_dependency if cls in counts))
            return _vector_result(vec_be.vector_op_cost(work, bank, hw, {}), bank, work).time_s

        for index, ops in enumerate(member.phase_vector_ops):
            # A bank schedule supplies the complete producer phase, including storage casts.
            phase_seconds = seconds if member.bank_schedule and ops else bank_work_s(ops)
            kernel.mapped_vector_phases_s[index] = max(kernel.mapped_vector_phases_s.get(index, float()),
                                                       phase_seconds)
        for phase, boundary in enumerate(kernel.mapped_boundaries):
            for index, wave in enumerate(boundary.last_wave):
                if wave.post_array_member == member_index and wave.post_array_ops:
                    key = phase, index
                    kernel.mapped_post_array_s[key] = max(kernel.mapped_post_array_s.get(key, float()),
                                                          bank_work_s(wave.post_array_ops))

    def joined_vector_failure(group, ops, units, matrix):
        for op, unit, member in zip(ops, units, group.members):
            if unit.kind in VECTOR_KINDS:
                try:
                    _, modeled = mapped_vector_op(op, member, unit)
                    routed = route_classes(modeled, unit, op)
                except EvaluationError as error:
                    return str(error)
                for target, _ in routed:
                    if target.count % matrix.count:
                        return (f"joined vector unit {target.name!r} has {target.count} lanes, which cannot be "
                                f"placed evenly across {matrix.count} matrix banks")
        return None

    def configure_joined_kernel(k, plan, matrix, fmt, *, record=False):
        k.tile_plans[k.name] = plan
        k.serial_service = True
        # Overlapped service (joined_service_time): two waves in flight when two waves' reserved workspace fits
        # the installed level; otherwise, with a double-buffered stationary operand, the input stream overlaps the
        # array within each wave while the matrix and vector stages stay in series.
        reserved = float((plan.reserved_bytes or {}).get(loc_lvl.name, 0.0))
        if plan.waves > 1 and reserved and 2 * reserved <= level_capacity(hw, loc_lvl):
            k.joined_service = "pipelined"
        elif getattr(matrix, "fold_pipelining", None) in ("pipelined", "double_buffered"):
            k.joined_service = "staged"
        else:
            k.joined_service = ""
        k.joined_waves, k.joined_workspace, k.joined_matrix = plan.waves, loc_lvl.name, matrix.name
        _label(k, "joined_service", {"pipelined": "two waves in flight: prologue + busiest resource + epilogue",
                                     "staged": "stream overlaps the array; matrix and vector stages in series",
                                     "": "serial: compute + intake + the sum of transfers"}[k.joined_service],
               UNVALIDATED)
        apply_bank_service(k, matrix, plan, fmt, loc_lvl.name)
        if not reuse_traffic:
            register = stationary_register_cost(matrix, fmt, plan, k.notes, missing=k.missing_energy if record else None)
            k.stationary_register_loads[k.name] = register
            k.energy[f"compute:{matrix.name}"] = register["energy_j"] or 0.0
            if wafer is not None:
                price_wafer_plan(k, matrix, plan)

    def price_clock_handoffs(kernel):
        if not hw.meta.get("_clock_bridges"):
            return
        if kernel.clock_member_accesses:
            # The mapper's member visits identify the actual receiving and
            # sending ports. Wafer fanout changes backing reads before they
            # enter this ledger. The local copies remain in each member.
            visits = _clock_member_phases(kernel) if installed_crossing(hw) == ASYNC_FIFO else ()
            remapped_reads = defaultdict(float)
            for _, _, access in kernel.clock_member_accesses:
                for level, tensor in kernel.wafer_backing_reads:
                    item = access.get(level, {}).get(tensor)
                    if item:
                        remapped_reads[level, tensor] += item.read_bytes
            for phase_key, owner, access in visits or tuple((None, owner, access)
                                                            for _, owner, access in kernel.clock_member_accesses):
                visit = kernel if phase_key is None else kernel.ordered_memory[phase_key[0]]
                if remapped_reads:
                    access = {tier: dict(tensors) for tier, tensors in access.items()}
                    for (level, name), amount in remapped_reads.items():
                        item = access.get(level, {}).get(name)
                        if item and amount:
                            factor = kernel.access[level][name].read_bytes / amount
                            access[level][name] = dataclasses.replace(item, read_bytes=item.read_bytes * factor)
                flows = []
                for pair, words in memory_handoffs(hw, access, (owner,), flows=flows,
                                                   posted_reads=False).items():
                    visit.compute_handoffs[pair] = visit.compute_handoffs.get(pair, 0) + words
                visit.direct_clock_flows.extend(dataclasses.replace(flow, member_phase=phase_key) for flow in flows)
            kernel.clock_member_accesses.clear()
        for phase in (*kernel.ordered_memory, kernel):
            flows = list(phase.direct_clock_flows) if installed_crossing(hw) == ASYNC_FIFO else None
            phase.clock_work = kernel_handoffs(hw, phase, flows=flows)
            phase.clock_fifo_flows = tuple(flows) if flows is not None else None
            for component, (_, energy) in clock_charges(hw, phase.clock_work).items():
                kernel.energy[component] = kernel.energy.get(component, 0.0) + energy

    def clock_member_memory(kernel, unit, access, member):
        # The joint mapper supplies both scratch visits with the member
        # that declared each visit. The aggregate bank schedule owns the
        # memory service, while these member visits own its clock handoffs.
        kernel.clock_memory_routed = True
        for phase in kernel.ordered_memory:
            phase.clock_memory_routed = True
        kernel.clock_member_accesses.append((member, unit.name, access))

    def joined_candidate_cost(group, kernel, ops, units, matrix, fmt):
        trial = _Kernel(kernel.name, [], tuple(sorted({unit.name for unit in units})), fused=True)
        configure_joined_kernel(trial, group.plan, matrix, fmt)
        trial.cache_group_stream = group.cache_stream if cache_accounting else ()
        joint_cache = bool(trial.cache_group_stream)
        for member_index, (op, unit, member) in enumerate(zip(ops, units, group.members)):
            acc = member.accesses if (member.includes_staging or "staging" in skip_terms) else with_staging(
                hw, member.accesses
            )
            if not joint_cache:
                acc = apply_cache(trial, op, acc, member.cache_stream, record=False,
                                  compiled=bool(member.cache_stream or op.ordered_spans))
            _add_access(trial.access, acc)
            if staged_kernels:
                trial.stages.append((unit.kind in MATRIX_KINDS, {}, deepcopy(acc)))
            if not joint_cache and hw.meta.get("_clock_bridges"):
                clock_member_memory(trial, unit, acc, member_index)
            if not joint_cache and not trial.ordered_memory and not trial.wafer_backing_reads:
                price_accesses(trial, acc, timed=False, record=False)
            if unit.kind in VECTOR_KINDS:
                _, modeled = mapped_vector_op(op, member, unit)
                for target, sub in route_classes(modeled, unit, op):
                    for pair, words in vector_handoffs(hw, unit.name, target.name, sub,
                                                       flows=trial.direct_clock_flows).items():
                        trial.compute_handoffs[pair] = trial.compute_handoffs.get(pair, 0) + words
                    vc = _vector_result(vec_be.vector_op_cost(sub, target, hw, {}), target, sub)
                    seconds, _ = mapped_vector_service(vc, sub, target, member, matrix)
                    mapped_vector_boundary(trial, sub, target, member, matrix, member_index, seconds)
                    trial.comp_cycles_s[target.name] = trial.comp_cycles_s.get(target.name, float()) + seconds
                    component = f"compute:{target.name}"
                    trial.energy[component] = trial.energy.get(component, float()) + vc.energy_j
                    if member.storage_casts:
                        from vlsr.vector import cast_energy_j

                        trial.energy[component] += cast_energy_j(sub, target, member.storage_casts)
            else:
                seconds = member.cycles / (unit.freq_ghz * HZ_PER_GHZ)
                trial.comp_cycles_s[unit.name] = trial.comp_cycles_s.get(unit.name, float()) + seconds
                issued = member.issued_macs if member.issued_macs is not None else macs_of(op)
                component = f"compute:{unit.name}"
                energy = (issued * unit.energy_pj_per_mac.get(op.compute_fmt, float()) + member.extra_energy_pj) * PJ
                trial.energy[component] = trial.energy.get(component, float()) + energy
                charge_partial_sums(trial, unit, op, member, group.plan)
        if joint_cache:
            # Like the selected group, route the rewritten aggregate after the cache fills,
            # writebacks and local cache hits determine its physical visits.
            trial.access = apply_cache(trial, None, trial.access, trial.cache_group_stream, record=False)
        if trial.ordered_memory:
            price_joined_phases(trial, record=False)
        elif trial.wafer_backing_reads:
            reconcile_wafer_backing_reads(trial)
            price_accesses(trial, trial.access, timed=None, record=False)
        else:
            price_accesses(trial, trial.access, timed=None if joint_cache else True, record=False)
        price_placed_wires(trial, record=False)
        price_clock_handoffs(trial)
        if include_latency:
            trial.memory_paths = memory_paths(hw, trial.access, mem_be,
                                              omit_placed_branches=bool(trial.placed_wave_latency and trial.mapped_boundaries))
        if "min_kernel" not in skip_terms:
            trial.min_kernel_s = max((hw.unit(name).min_kernel_us or float() for name in trial.comp_cycles_s),
                                     default=float()) * US
        with transfer_pricing_scope():
            seconds, _, _ = _kernel_terms(hw, trial, 1.0, overlap, mem_be)
        return seconds, sum(trial.energy.values()), sum(group.plan.reserved_bytes.values())

    base_ops = _fixed_plan.plan.report.ops if pricing_only and _fixed_plan.plan.report is not None else ()
    invariant_energy = bool(base_ops and not pipeline_records and cache is not None and cache.supports_memory(mem_be)
                            and cache_accounting is None)

    def price_accesses(k: _Kernel, accesses: Mapping[str, Mapping[str, LevelTraffic]], *,
                       timed: Optional[bool], record: bool = True) -> None:
        if invariant_energy and record:
            return
        for lname, per_t in accesses.items():
            lvl = _level(hw, lname)
            if timed is not None and bool(lvl.dram_timing) != timed:
                continue
            per_t = {name: tr for name, tr in per_t.items() if tr.bytes}
            if not per_t:
                continue
            if record and lvl.dram_timing and (missing_dq := lvl.dram_timing.get("dq_energy_missing")):
                k.missing_energy.add(missing_dq)
            streamed = [tr for tr in per_t.values() if not tr.random]
            s_b = sum(tr.bytes for tr in streamed)
            rf_l = sum(tr.read_bytes for tr in streamed) / s_b if s_b > 0 else None
            directions = dict(zip(per_t, memory_access_directions(lvl, per_t.values(), for_energy=True)))
            if lname in window_tables:
                grain = lvl.access_granularity_bytes
                for name, tr in per_t.items():
                    bus, dq = directions[name]
                    reads, writes = dq.read_bytes, dq.write_bytes
                    if tr.independent_lines:
                        for size, n_read, n_write in tr.independent_lines:
                            padding = math.ceil(size / grain) * grain - size
                            reads += n_read * padding
                            writes += n_write * padding
                    directions[name] = (bus, DirectionBytes(math.ceil(reads / grain) * grain,
                                                             math.ceil(writes / grain) * grain))
                if record:
                    window_memory_words[lname] += math.fsum(dq.bytes / grain for _, dq in directions.values())
            pj = [_level_access_energy_pj(mem_be, lvl, tr, rf_l, dq_bytes=directions[name][1])
                  for name, tr in per_t.items()]
            if record and any(x is None for x in pj):
                k.missing_energy.add(f"memory.{lname}.energy_pj_per_bit")
            e_lvl = sum(x for x in pj if x is not None)
            k.energy[f"memory:{lname}"] = k.energy.get(f"memory:{lname}", 0.0) + e_lvl * PJ
            memory_layout = hw.meta.get("fabric", {}).get("memory", {}).get(lname, {})
            thermal_memory = (record and generated_heat and lvl.location in ("package_25d", "stacked_3d")
                              and memory_layout.get("attachment") != "on_die")
            if thermal_memory:
                from vlsr.thermal import memory_instance_shares

                instance_shares = {
                    (name, read): memory_instance_shares(lvl, tr, read=read)
                    for name, tr in per_t.items() for read in (True, False)
                }

                def allocate(term, label, name, joules, *, read):
                    if not joules:
                        return
                    for instance, share in enumerate(instance_shares[name, read]):
                        if share:
                            key = term, f"{label}/{instance}"
                            k.thermal_dram_j[key] = k.thermal_dram_j.get(key, 0.0) + share * joules

                for name, value in zip(per_t, pj):
                    if value is None or value == 0:
                        continue
                    traffic = per_t[name]
                    _, dq = directions[name]
                    if not dq.write_bytes:
                        read_pj = value
                    elif not dq.read_bytes:
                        read_pj = 0.0
                    else:
                        read_traffic = dataclasses.replace(
                            traffic, write_bytes=0.0,
                            independent_lines=tuple((size, reads, 0) for size, reads, _ in traffic.independent_lines),
                        )
                        read_pj = _level_access_energy_pj(mem_be, lvl, read_traffic,
                                                          rf_l, dq_bytes=DirectionBytes(dq.read_bytes, 0.0))
                    term = f"memory:{lname}"
                    allocate(term, term, name, read_pj * PJ, read=True)
                    allocate(term, term, name, (value - read_pj) * PJ, read=False)
            pipeline = lvl.controller_pipeline or {}
            if lvl.dram_timing or "controller_burst_bytes" in pipeline:
                if record and pipeline.get("qualification") == "unresolved" and "activity_pj_per_burst" not in pipeline:
                    k.missing_energy.add(f"memory.{lname}.controller_pipeline.activity_pj_per_burst")
                control = sum(controller_energy_pj(lvl, per_t[name], dq) for name, (_, dq) in directions.items())
                if control:
                    component = f"memory_controller:{lname}"
                    k.energy[component] = k.energy.get(component, 0.0) + control * PJ
            if hw.capabilities.directional_serial_links:
                directions = {name: part for name, part in directions.items() if not per_t[name].staged}
            if not directions:
                continue
            # An unstated request packet on a hop with bit energy leaves the request energy open. Staging
            # copies carry no request, as in request_link_bytes.
            if record:
                k.missing_energy.update(request_packet_energy_gaps(
                    hw, lvl, *(sum(getattr(per_t[name], key) for name in directions if not per_t[name].staged)
                               for key in ("read_bytes", "write_bytes"))))
            for ln, command_bytes in request_link_bytes(lvl, (per_t[name] for name in directions), directions.values(),
                                                        hw.links):
                if ln in hw.meta.get("floorplan_branches", {}):
                    continue
                link = hw.link(ln)
                if link.energy_pj_per_bit is None:
                    if record:
                        k.missing_energy.add(f"links.{ln}.energy_pj_per_bit")
                    continue
                component = f"link:{ln}"
                energy = command_bytes * BITS_PER_BYTE * link.energy_pj_per_bit * PJ
                k.energy[component] = k.energy.get(component, 0.0) + energy
            for pos, ln in enumerate(link_path(lvl)):
                if ln in hw.meta.get("floorplan_branches", {}):
                    continue
                lk = hw.link(ln)
                timing = lvl.dram_timing or lvl.dram_energy_timing or {}
                device_dq = not pos and bool(timing.get("dq_energy"))
                fixed_dq = is_dram_attachment(lvl, pos) and timing.get("dq_attachment_pj_per_bit") is not None
                split = not fixed_dq and (device_dq or (
                    lk.fixed_pj_per_bit is not None and lk.switching_pj_per_toggle is not None))
                read_share = read_host_share(lk) if lvl.drives_link and not pos else None
                if (record and not hw.capabilities.checks_metric_coverage and lvl.drives_link and not pos
                        and lk.energy_pj_per_bit is not None and read_share is None
                        and any(useful.read_bytes for useful, _ in directions.values())):
                    full_read_links.add(f"{ln} (behind {lvl.name})")
                e_link = 0.0
                for tname, (useful, dq) in directions.items():
                    alpha = act_given.get(tname, act_given.get(shard_banks.get(tname, tname),
                                                              act_given.get(f"cls:{tensor_cls.get(tname)}")))
                    payload = hop_payload(hw, lvl, ln, useful, per_t[tname])
                    m_w = (_miller_for(lk, miller_given.get(tname, miller_given.get(
                        shard_banks.get(tname, tname), miller_given.get(f"cls:{tensor_cls.get(tname)}"))))
                           if miller_given and not fixed_dq else None)
                    priced, sizing = lk, None
                    if m_w is not None and m_w != lk.miller:
                        from vlsr.link_resizing import resized_link

                        key = ln, m_w
                        if key not in miller_links:
                            miller_links[key] = resized_link(lk, m_w)
                        priced, sizing = miller_links[key]
                    pj, missing = _link_access_energy_pj(priced, lvl, pos, payload, dq, activity=alpha, miller=m_w,
                                                         allow_full_read=not hw.capabilities.checks_metric_coverage)
                    if missing:
                        if record:
                            k.missing_energy.update(missing)
                        continue
                    if record and alpha is not None and not split:
                        unsplit_act.add(ln)
                    e_link += pj * PJ
                    if thermal_memory and not pos:
                        read_pj, _ = _link_access_energy_pj(
                            priced, lvl, pos, DirectionBytes(useful.read_bytes, 0.0),
                            DirectionBytes(dq.read_bytes, 0.0), activity=alpha, miller=m_w,
                            allow_full_read=not hw.capabilities.checks_metric_coverage)
                        label = "attachment" if read_share is None else "receiver"
                        allocate(f"link:{ln}", f"{label}:{ln}", tname, read_pj * PJ, read=True)
                        allocate(f"link:{ln}", f"attachment:{ln}", tname, (pj - read_pj) * PJ, read=False)
                    if record:
                        act_rec = link_act_used.setdefault(ln, {
                            "characterized_activity": None if fixed_dq else lk.activity, "split": split,
                            "workload_activity": {}})
                        if alpha is not None and split:
                            act_rec["workload_activity"][tname] = float(alpha)
                        if m_w is not None:
                            act_rec.setdefault("workload_miller", {"characterized_miller": lk.miller})[tname] = m_w
                        if sizing is not None:
                            act_rec.setdefault("miller_sizing", {})[tname] = {
                                "miller": m_w, "repeater_count": sizing.n_repeaters, "repeater_size": sizing.repeater_size,
                                "lane_rate_gbps": sizing.lane_rate_gbps,
                            }
                            if lk.lane_rate_gbps and (sizing.lane_rate_gbps * lk.clock_ratio + math.ulp(lk.lane_rate_gbps)
                                                      < lk.lane_rate_gbps):
                                miller_clock_limits[ln, m_w] = (sizing.lane_rate_gbps, lk.lane_rate_gbps)
                if device_dq or lk.energy_pj_per_bit is not None:
                    k.energy[f"link:{ln}"] = k.energy.get(f"link:{ln}", 0.0) + e_link

    def price_placed_wires(kernel, *, record):
        if not hw.meta.get("floorplan_branches"):
            return
        from vlsr.floorplan_traffic import placed_link_service

        def activity(name, tensor, default):
            alpha = act_given.get(tensor, act_given.get(shard_banks.get(tensor, tensor),
                                                       act_given.get(f"cls:{tensor_cls.get(tensor)}")))
            if record:
                used = link_act_used.setdefault(name, {"characterized_activity": default, "split": True,
                                                       "workload_activity": {}})
                if alpha is not None:
                    used["workload_activity"][tensor] = float(alpha)
            return default if alpha is None else float(alpha)

        def miller(name, tensor, model):
            factor = miller_given.get(tensor, miller_given.get(
                shard_banks.get(tensor, tensor), miller_given.get(f"cls:{tensor_cls.get(tensor)}")))
            if isinstance(factor, Mapping):
                factor = factor.get(model["coupling_topology"])
            if factor is not None:
                value = float(factor)
                if record:
                    link_act_used[name].setdefault(
                        "workload_miller", {"characterized_miller": model["miller"]})[tensor] = value
                return value

        endpoint_energy = defaultdict(float) if record and generated_heat else None
        for phase in kernel.ordered_memory or (kernel,):
            _, links = placed_link_service(hw, phase.access, phase.placed_panels, energy_activity=activity,
                                           energy_miller=miller if miller_given else None,
                                           energy_by_endpoint=endpoint_energy,
                                           aggregate_tiers=phase.cache_rewritten_levels, array_slot=phase.array_slot)
            for name, energy in links.items():
                key = f"link:{name}"
                kernel.energy[key] = kernel.energy.get(key, 0.0) + energy

        if endpoint_energy is not None:
            kernel.placed_energy_by_endpoint = dict(endpoint_energy)

    def reconcile_wafer_backing_reads(kernel, producer=None):
        # The mapper reports reads at the consuming arrays. A multicast has
        # one physical backing read, with separate writes to consumer scratch.
        for (level, name), delivered in kernel.wafer_backing_reads.items():
            traffic = kernel.access[level][name]
            source = traffic if producer is None else producer.access[level][name]
            if delivered > source.read_bytes and not math.isclose(delivered, source.read_bytes):
                raise EvaluationError(f"{kernel.name}: wafer delivery of {name!r} exceeds the mapped backing reads")
            if producer is None:
                traffic.read_bytes = delivered
            else:
                traffic.read_bytes -= source.read_bytes - delivered
                source.read_bytes = delivered
        if producer is not None and include_latency:
            producer.memory_paths = memory_paths(hw, producer.access, mem_be)

    def price_joined_phases(kernel, *, record):
        combined = {}
        for phase in kernel.ordered_memory:
            _add_access(combined, phase.access)
        if combined != kernel.access:
            raise EvaluationError(f"{kernel.name}: joined phase transfers disagree with its operation ledger")
        if kernel.wafer_backing_reads:
            reconcile_wafer_backing_reads(kernel, kernel.ordered_memory[0])
        for phase in kernel.ordered_memory:
            price_accesses(kernel, phase.access, timed=None, record=record)

    prepared = (_fixed_plan.plan if pricing_only and reusable(_fixed_plan.plan, hw, cache, mem_be, coll_be, vec_be)
                else None)
    subset = (reuse_kernels(_fixed_plan.plan, hw, cache.resources, collective=collective_rate)
              if pricing_only and prepared is None and cache is not None and invariant_energy
              and profile is None and vec_be.name == "roofline" else {})
    retained = set()
    retained_floor = bool(prepared is not None or subset)
    if subset:
        saved_workspace, _ = _fixed_plan.plan.decisions["prepared workspace"]
        mapper_workspace = {name: dict(values) for name, values in saved_workspace.items()}
    if _fixed_plan is not None and not replaying:
        floor_inputs = []
    else:
        floor_inputs = None

    mapped_members = {}
    analytical_phases = defaultdict(list)
    indexed_groups = {name for name, indices in groups.items() if any(_indexed_read(wl.ops[i]) for i in indices)}
    used_vector = defaultdict(set) if _fixed_plan is not None and not replaying else None
    for i, op in enumerate(wl.ops if prepared is None else ()):
        if i in blocked or i in unpriced or op.fusion_group in blocked_groups:
            if op.kind in MATRIX_KINDS or op.kind in VECTOR_KINDS or op.kind == "gather":
                assigned_unit(op, op_home_levels(i, op))
            if op.fusion_group in blocked_groups:
                if op.fusion_kind not in (hw.fusion.overlap or {}):
                    raise EvaluationError(f"{hw.name!r} fuses {op.fusion_kind!r} kernels but does not state "
                                          f"fusion.overlap.{op.fusion_kind}")
            continue
        if i in subset:
            k = subset[i]
            if i == k.ops[0]:
                if k.fused:
                    group_kernel[op.fusion_group] = len(kernels)
                retained.add(len(kernels))
                kernels.append(k)
            op_kernel[i] = group_kernel[op.fusion_group] if k.fused else len(kernels) - 1
            continue
        wafer_routed = False
        if op.fusion_group in groups:
            if op.fusion_group in group_kernel:
                k = kernels[group_kernel[op.fusion_group]]
            else:
                k = _Kernel(name=op.fusion_group, ops=[], units=(), fused=True)
                k.pattern = op.fusion_kind
                k.tiled = (hw.fusion.overlap or {}).get(k.pattern) == TILED
                if k.pattern == LIBRARY_GEMM:
                    k.overlap = (hw.fusion.overlap or {}).get(LIBRARY_GEMM, True)          # weights stream in and are widened while earlier tiles multiply
                elif k.pattern not in (hw.fusion.overlap or {}):
                    raise EvaluationError(
                        f"{hw.name!r} fuses {k.pattern!r} kernels but does not state fusion.overlap.{k.pattern} "
                        f"(whether memory traffic and compute overlap inside one such kernel); add it to the YAML")
                group_kernel[op.fusion_group] = len(kernels)
                kernels.append(k)
        else:
            k = _Kernel(name=op.name, ops=[], units=(), fused=False)
            if op.kind == "vector":
                # an unfused op is its own kernel: its overlap rule and path launch cost are its
                # structural kind's (softmax, norm, ...), never its unfused group's kind
                k.pattern = structural_kind(op)
            kernels.append(k)
        op_kernel[i] = group_kernel[op.fusion_group] if k.fused else len(kernels) - 1
        k.ops.append(i)
        query_boundary = analytical_tiles.get(k.ops[0])
        before_compute = k.comp_cycles_s.copy() if query_boundary else {}
        hl = op_home_levels(i, op)
        if include_latency and i == k.ops[0]:
            k.entry_read_tiers = frozenset(hl[a.tensor.name].name for a in op.accesses if a.read_bytes > 0)
        k.home_levels |= {hl[a.tensor.name].name for a in op.accesses if a.tensor.name in hl}
        if profile is not None and not k.fused:
            skey, sop = profile.entry(stack_keys(k, op))
            sop, _rg = _stack_for_op(sop, op)
            if sop.kernels == 0:                  # a view: the stack launches nothing for this op
                k.stack_key, k.extra_kernels = skey, sop.kernels - 1   # n_kernels 0
                _label(k, "stack", f"{profile.name}.{skey}: a view (no kernel, no bytes)", UNVALIDATED)
                continue

        e = k.energy
        constraint = constraints.get(op.name)
        floor_routes = []
        if k.fused and k.name in native_groups and len(k.ops) == 1:
            mp, indices, ops, units, matrix, kind = native_groups[k.name]
            homes = {name: level for index, member in zip(indices, ops)
                     for name, level in op_home_levels(index, member).items()}
            member_constraints = tuple(constraints.get(member.name) for member in ops)
            hard_join = next((pin for pin in member_constraints if pin is not None and pin.native), None)

            # The layers of a model repeat their kernels. What a plan costs depends on the problem and not on names, unless tensors have addresses or caches of their own.
            repeats = (_mapping_selection is None and hard_join is None and not addressed_occupancy and _pool_address_layout is None and cache_accounting is None
                       and _wafer_admission_tensors is None and not wl.expert_program and not os.environ.get("VLSR_EVERY_PLAN"))

            def choose_joined():
                from vlsr.mappers.accelforge import AccelForgeMapper

                budgets = workspace_budgets(matrix, hard_join.array if hard_join else None)
                share_panels = kind == "attention" and type(mp) is AccelForgeMapper and _mapping_selection is None
                if hard_join is not None and kind == "norm_projection" and type(mp) is AccelForgeMapper:
                    from vlsr.mappers.norm_projection import candidates as norm_projection_candidates

                    candidates, reason = norm_projection_candidates(
                        mp, ops, units, hw, homes, loc_lvl, budgets, member_constraints)
                elif type(mp) is AccelForgeMapper:
                    candidates, reason = native_plan_cache.candidates(
                        mp, ops, units, hw, homes, loc_lvl, budgets, kind, share_panels=share_panels, picks=joined_picks if repeats else None)
                else:
                    candidates, reason = mp.group_candidates(ops, units, hw, homes, loc_lvl, budgets, kind)
                every = candidates
                if candidates:
                    supported = []
                    for candidate in candidates:
                        if matrix.count > 1 and not candidate.plan.panels:
                            reason = "the joined mapper did not report traffic by active bank"
                            continue
                        vector_failure = joined_vector_failure(candidate, ops, units, matrix)
                        if vector_failure is None:
                            supported.append(candidate)
                        else:
                            reason = vector_failure
                    candidates = tuple(supported)
                fmt = next(op.compute_fmt for op in ops if op.kind == "matmul")
                if len(candidates) > 1:
                    rank_candidate = lambda candidate: joined_candidate_cost(candidate, k, ops, units, matrix, fmt)
                    if _mapping_selection is not None:
                        group = _mapping_selection.choose(k.name, candidates, rank_candidate)
                    else:
                        group = min(candidates, key=rank_candidate)
                        if repeats and type(mp) is AccelForgeMapper and hard_join is None:
                            joined_picks[native_plan_cache.problem] = next(place for place, candidate in enumerate(every) if candidate is group)
                else:
                    group = next(iter(candidates), None)
                if group is not None and share_panels:
                    group = deepcopy(group)
                return group, reason

            group, reason = decide(("joined mapping", i), choose_joined, immutable=pricing_only)
            fmt = next(op.compute_fmt for op in ops if op.kind == "matmul")
            if group is None:
                if hard_join is not None:
                    raise hard_join.error(f"{k.name}: {reason}")
                if k.name in paged_groups:
                    raise CapacityError(f"placement.kv_pages in {k.name}: {reason}")
                # A declined group retains the analytical fusion contract.
                # Its workspace must fit with the existing homes and all other buffers.
                legacy[k.name] = indices
                legacy_internal = {ij: state for ij, state in internal_acc.items()
                                   if wl.ops[ij[0]].fusion_group in legacy}
                _, fallback_scratch = _buffer_reservations(hw, wl, legacy, legacy_internal, loc_lvl, analytical_tiles)
                for level_name, size in (fallback_scratch.items() if not subset else ()):
                    level = _level(hw, level_name)
                    workspaces = [workspace.get(level_name, 0.0) for workspace in mapper_workspace.values()]
                    occupied = (sum(workspaces) if concurrent_workspace else max(workspaces, default=0.0))
                    required = peer_bytes.get(level_name, 0.0) + used[level_name] + staging.get(level_name, 0.0) + size + occupied
                    required += wafer_resident_excess.get(level_name, float())
                    if required > level_capacity(hw, level) + _REL_TOL:
                        raise CapacityError(f"{k.name}: {reason}; analytical fusion requires {required:g} B in {level_name!r}; "
                                            f"the tier has {level_capacity(hw, level):g} B")
                scratch.update(fallback_scratch)
                group_fallbacks[k.name] = reason
            else:
                mapped_members.update(zip(indices, enumerate(group.members)))
                if not subset:
                    reserve_workspace(matrix, group.plan, k)
                configure_joined_kernel(k, group.plan, matrix, fmt, record=True)
                for member, control, schedule in zip(ops, member_constraints, group.member_schedules):
                    if control is not None:
                        mapping_decisions.setdefault(member.name, {}).update(schedule)
                if cache_accounting and profile is None:
                    k.cache_group_stream = group.cache_stream
                k.mappers.add(mp.name)
        member_index, mapped_member = mapped_members.pop(i, (None, None))
        ring = None
        cache_stream = mapped_member.cache_stream if mapped_member is not None else ()
        if op.kind == "collective":
            if not op.collective:
                raise EvaluationError(f"collective op {op.name!r} has no collective pattern")
            info = _collective_info(wl).get(op.name, {})
            if network_levels:
                field_path = f"workload.collectives.{op.name}"
                if not isinstance(info, dict):
                    raise EvaluationError(f"{field_path}: expected collective metadata mapping")
                if "group_size" in info and (type(info["group_size"]) is not int or info["group_size"] < 1):
                    raise EvaluationError(f"{field_path}.group_size: give a positive integer")
                if "payload_bytes" in info and (type(info["payload_bytes"]) not in (int, float) or
                                                info["payload_bytes"] != op.collective_bytes):
                    raise EvaluationError(f"{field_path}.payload_bytes: must equal the collective's buffer size")
                if type(op.collective_bytes) not in (int, float) or not math.isfinite(op.collective_bytes) or op.collective_bytes < 0:
                    raise EvaluationError(f"{field_path}.payload_bytes: give a finite nonnegative byte count")
            p = _collective_group(op, wl, n_chips, warnings)
            if p > hw.system.chips:
                raise EvaluationError(f"collective {op.name!r} spans {p} chips; hardware has {hw.system.chips}")
            info = info or {}
            if info.get("payload_bytes") and abs(float(info["payload_bytes"]) - op.collective_bytes) > \
                    _REL_TOL * float(info["payload_bytes"]):
                warnings.append(f"collective {op.name!r}: collective_bytes {op.collective_bytes:.6g} differs from "
                                f"the payload {float(info['payload_bytes']):.6g} the builder recorded")
            if "ring_scope" in info:
                from vlsr.fabric_collectives import ring_round

                if profile is not None:
                    raise EvaluationError("options.stack: explicit gradient rings require their declared endpoint schedule")
                ring = ring_round(hw, ic, op.collective_bytes, info)
                cost = ring.path
                if (missing_collective_latency and not _exclude_collective_latency
                        and info["ring_scope"] in {"direct", "between"} and op.collective_bytes > 0):
                    k.unpublished_collective_latency = collective_latency_path
                k.net_s += cost.seconds
                if cost.energy_j is not None:
                    e[INTERCONNECT] = e.get(INTERCONNECT, 0.0) + cost.energy_j
                k.collective_by_link[cost.name] = {"seconds": cost.seconds, "wire_bytes": cost.wire_bytes,
                                                   "energy_j": cost.energy_j}
                if cost.endpoint_energy_j is not None:
                    k.collective_by_link[cost.name]["endpoint_energy_j"] = cost.endpoint_energy_j
                if not ring.energy_known:
                    k.missing_energy.add(f"links.{cost.name}.energy_pj_per_bit")
                if hw.meta.get("_clock_domains") and cost.physical_link:
                    _record_clock_collective(hw, k, cost, info["package_stripes"])
                    component = f"link:{cost.physical_link}"
                    k.clock_network_terms[component] = k.clock_network_terms.get(component, float()) + cost.seconds
                k.notes.append(f"Explicit one-way ring round on {cost.name}")
            elif network_levels or (p > 1 and op.collective_bytes > 0):
                if missing_collective_latency and not _exclude_collective_latency:
                    k.unpublished_collective_latency = collective_latency_path
                if coll_be.name not in {"alpha_beta", "fabric_hierarchy", "routed_mesh", "scheduled_pipeline"}:
                    unsupported(f"collective backend {coll_be.name} supplies no affine decisions")
                if hw.capabilities.installation and not network_levels and not getattr(coll_be, "physical_rank_map", False):
                    _validate_fabric_collective(hw, ic, p)
                missing_ic = [f for f, v in (("topology", ic.topology),
                                             ("link_bandwidth", ic.link_bandwidth_bytes_per_s),
                                             ("links_per_chip", ic.links_per_chip),
                                             ("latency_us", ic.latency_us)) if v is None]
                if missing_ic and not network_levels:
                    via = (f"; links.{ic.link} does not give them either (link_bandwidth needs lanes, lane_rate_gbps "
                           f"and wires_per_bit; latency_us needs latency_ns)") if ic.link else ""
                    raise EvaluationError(f"collective {op.name!r} over {p} chips needs system.interconnect "
                                          f"{', '.join(missing_ic)} on {hw.name!r} (not stated){via}")
                kw = {}
                if not network_levels and "system" in inspect.signature(coll_be.collective_time).parameters:
                    kw = {"system": collective_system, "stack": profile.collective_stack if profile is not None else None}
                path_costs = getattr(coll_be, "link_costs", None)
                range_network = hw.meta.get("range_network", {})
                if range_network and (kw.get("stack") or coll_be.name not in
                                      {"alpha_beta", "fabric_hierarchy", "routed_mesh", "scheduled_pipeline"}):
                    raise ReplayUnavailable(f"collective backend {coll_be.name} has no physical startup contract "
                                            "for the selected stack")
                networks = hw.meta.get("fabric", {}).get("networks", {})
                placed_network = (networks.get(ic.link.removeprefix("fabric_")) if ic.link and
                                  hw.meta.get("floorplan_branches") is not None else None)
                placed = None
                if network_levels:
                    costs = path_costs(op, op.collective_bytes, p, hw, n_chips,
                                       stack=profile.collective_stack if profile is not None else None,
                                       parallelism=_parallelism(wl), info=info)
                    k.serial_service = True
                    for cost in costs:
                        rank_wire_by_kernel.setdefault(i, Counter()).update(cost.rank_wire_energy)
                        rank_endpoint_by_kernel.setdefault(i, Counter()).update(cost.rank_work_energy)
                        window_endpoint_words.update(cost.endpoint_accesses)
                        network_switch_energy.update(cost.physical_switch_energy)
                elif placed_network and not path_costs and not getattr(coll_be, "physical_rank_map", False):
                    from vlsr.fabric_collectives import placed_collective

                    if coll_be.name != "alpha_beta" or kw.get("stack"):
                        raise EvaluationError("hardware.floorplan: the selected collective backend or measured stack "
                                              "cannot assign traffic to placed ports")
                    label = ic.link.removeprefix("fabric_")
                    placed = placed_collective(label, op.collective, p, op.collective_bytes, ic, placed_network,
                                                realistic=True)
                    costs = [placed]
                    if placed_network["equivalent_edges"]:
                        nominal = coll_be.collective_time(op, op.collective_bytes, p, ic, **kw)
                        # Equivalent unconstrained hops retain the closed form and its accounting.
                        if placed.seconds <= nominal + math.ulp(nominal):
                            costs = None
                elif path_costs:
                    costs = path_costs(op, op.collective_bytes, p, ic, **kw)
                else:
                    costs = None
                if costs is not None:
                    k.net_s += total(cost.seconds for cost in costs)
                    e[INTERCONNECT] = e.get(INTERCONNECT, 0.0) + sum(
                        cost.energy_j for cost in costs
                        if cost.energy_j is not None and not cost.name.startswith(COMPONENT_PREFIX))
                    for cost in costs:
                        if cost.energy_j is not None and cost.name.startswith(COMPONENT_PREFIX):
                            e[cost.name] = e.get(cost.name, 0.0) + cost.energy_j
                        path = k.collective_by_link.setdefault(
                            cost.name, {"seconds": float(), "wire_bytes": float(), "energy_j": float()})
                        path["seconds"] += cost.seconds
                        path["wire_bytes"] += cost.wire_bytes
                        path["energy_j"] = nullable_sum(path["energy_j"], cost.energy_j)
                        if getattr(cost, "missing_energy", None):
                            k.missing_energy.add(cost.missing_energy)
                        physical = (hw.system.collective_hierarchy.get("within", {}).get("link", ic.link)
                                    if cost.name == "within" else ic.link)
                        if physical in range_network and not cost.name.startswith(COMPONENT_PREFIX):
                            term, delta = range_network[physical]
                            path["range_cost"] = term
                            path["range_traversals"] = path.get("range_traversals", int()) + cost.traversals
                            path["range_local_s"] = path.get("range_local_s", float()) + cost.traversals * delta * NS
                        if getattr(cost, "endpoint_energy_j", None) is not None:
                            path["endpoint_energy_j"] = path.get("endpoint_energy_j", float()) + cost.endpoint_energy_j
                        if network_levels and cost.switch_energy_j:
                            path["switch_energy_j"] = path.get("switch_energy_j", float()) + cost.switch_energy_j
                        if network_levels and cost.endpoint_work_j:
                            path["endpoint_work_j"] = path.get("endpoint_work_j", float()) + cost.endpoint_work_j
                        if hw.meta.get("_clock_domains") and not network_levels:
                            if cost.physical_link:
                                _record_clock_collective(hw, k, cost)
                            component = cost.name if cost.name.startswith(COMPONENT_PREFIX) else (
                                f"link:{cost.physical_link or ic.link}")
                            k.clock_network_terms[component] = k.clock_network_terms.get(component, float()) + cost.seconds
                else:
                    seconds = preserve(coll_be.collective_time(op, op.collective_bytes, p, ic, **kw))
                    k.net_s += seconds
                    wire_fn = getattr(coll_be, "wire_bytes", None)
                    wire = float(wire_fn(op, op.collective_bytes, p, ic, **kw)) if wire_fn else op.collective_bytes
                    path = k.collective_by_link.setdefault(
                        ic.link or ic.topology or INTERCONNECT,
                        {"seconds": float(), "wire_bytes": float(), "energy_j": float()})
                    path["seconds"] += seconds
                    path["wire_bytes"] += wire
                    if ic.link in range_network:
                        term, delta = range_network[ic.link]
                        traversals = coll_be.startup_traversals(op, op.collective_bytes, p, ic, hw.system)
                        path["range_cost"] = term
                        path["range_traversals"] = path.get("range_traversals", int()) + traversals
                        path["range_local_s"] = path.get("range_local_s", float()) + traversals * delta * NS
                    if hw.meta.get("_clock_domains") and ic.link:
                        # Matching network totals still have the placed per-phase wire service and stripe widths.
                        if placed is not None:
                            _record_clock_collective(hw, k, placed)
                        else:
                            from vlsr.fabric_collectives import clock_rounds

                            k.clock_collectives.extend((ic.link, size, rounds, 1, None)
                                                       for size, rounds in clock_rounds(
                                                           op.collective, op.collective_bytes, p, ic))
                        component = f"link:{ic.link}"
                        k.clock_network_terms[component] = k.clock_network_terms.get(component, float()) + seconds
                    if ic.energy_pj_per_bit is None:
                        path["energy_j"] = None
                        field = f"links.{ic.link}.energy_pj_per_bit" if ic.link else "system.interconnect.energy_pj_per_bit"
                        k.missing_energy.add(field)
                    else:
                        energy_j = wire * BITS_PER_BYTE * ic.energy_pj_per_bit * PJ
                        e[INTERCONNECT] = e.get(INTERCONNECT, 0.0) + energy_j
                        path["energy_j"] += energy_j
                if getattr(coll_be, "last_source", ""):
                    k.notes.append(f"{op.collective} time from {coll_be.last_source}")
            k.uses_network = True
            acc = declared_traffic(op, hl, hw)
            if ring is not None and "staging" not in skip_terms:
                acc = with_staging(hw, acc)
            if owned_tiers:
                check_tier_ownership(with_staging(hw, acc) if "staging" not in skip_terms else acc, None)
            topology = "package network levels" if network_levels else ic.topology
            k.notes.append(f"{op.collective} over {p} chips ({topology}): {op.collective_bytes:.4g} B buffer"
                           + (f"; per-link bandwidth, energy and latency from links.{ic.link}" if ic.link else ""))
            if ring is not None:
                _label(k, "collective", "dependent gradient ring rounds on declared direct routes", UNVALIDATED)
                k.backend_used["collective"] = "explicit gradient ring"
            else:
                _label(k, "collective", _describe(coll_be)["model"], _describe(coll_be)["status"])
                if network_levels and coll_be.last_schedule:
                    k.models["collective"]["schedule"] = coll_be.last_schedule
                k.backend_used["collective"] = coll_be.name
        else:
            unit, op_eff, notes = assigned_unit(op, hl)
            if k.clock_owner is None:
                k.clock_owner = unit.name
            k.notes += notes
            indexed_read = _indexed_read(op)
            if indexed_read and not unit.direct_rate and selected_mapper_name(mapper, hw, unit, op.kind) == "calibrated":
                # A fitted gather efficiency is the user's measured price for this class: it replaces
                # the transaction schedule exactly as it replaces the roofline for every other class.
                from vlsr.mappers.builtin import CalibratedMapper

                indexed_read = CalibratedMapper.efficiency_key(op, unit) is None
            mp = None if indexed_read else mapper_for(unit, op.kind, op.name)
            if constraint is not None:
                if profile is not None:
                    raise constraint.error("a software stack profile fixes the execution mapping")
                decision = {"decision": "user-pinned", "units": [unit.name], "fields": constraint.fields,
                            "requested": constraint.requested()}
                if constraint.rank is not None:
                    decision["rank"] = constraint.rank
                if constraint.pool is not None:
                    decision["pool"] = constraint.pool
                mapping_decisions.setdefault(op.name, {}).update(decision)
            acc = {}
            use_vector_backend = not indexed_read and unit.kind in VECTOR_KINDS and (
                unit.vector_instructions or has_scaled_cast(op_eff) or mapped_member is not None
                or not getattr(mp, "handles_vector", False)
            )
            if op.vector_dependency:
                chain = op.vector_dependency
                if any(chain.count(cls) > op.vector_ops.get(cls, 0) for cls in set(chain)):
                    raise EvaluationError(f"op {op.name!r}: vector_dependency must use classes and counts "
                                          "present in the vector operation")
                routes = route_classes(op_eff, unit) if use_vector_backend else [(unit, op_eff)]
                if unit.vector_instructions:
                    from vlsr.vector import dependency_cycles

                    seconds = dependency_cycles(op_eff, unit, chain) / (unit.freq_ghz * HZ_PER_GHZ)
                else:
                    from vlsr.vector import is_directional_cast

                    if any(u.direct_rate for u, _ in routes):
                        raise EvaluationError(f"operation {op.name!r}: dependent issue latency needs a clocked compute unit")
                    period = {cls: 1 / (u.freq_ghz * HZ_PER_GHZ) for u, sub in routes for cls in sub.vector_ops}
                    issued_chain = [(issued, count) for cls in chain
                                    for issued, count in _vector_class_mix(op_eff, unit, cls).items()]
                    # A directional cast states its issue interval, not its result latency.
                    if any(is_directional_cast(issued) or (issued == "convert" and issued not in period)
                           for issued, _ in issued_chain):
                        raise EvaluationError(f"operation {op.name!r}: dependent conversion requires characterized "
                                              "result latency on the selected vector unit")
                    seconds = sum(math.ceil(count) * period[issued] for issued, count in issued_chain)
                k.vector_dependency_s = max(k.vector_dependency_s, seconds)
            if indexed_read:
                if constraint and constraint.native:
                    raise constraint.error(f"{op.name!r}: the operation has no supported native loop domain")
                k.units = tuple(sorted(set(k.units) | {unit.name}))
                if not reuse_traffic:
                    acc = declared_traffic(op_eff, hl, hw)
                    if "staging" not in skip_terms:
                        acc = with_staging(hw, acc)
                ingress = unit.operand_ingress(op.compute_fmt)
                demand = sum(a.read_bytes for a in op.accesses)
                if ingress and demand:
                    charge_operand_ingress(k, unit.name, demand, ingress, ingress, demand / ingress)
                elif (demand and unit.kind in VECTOR_KINDS and unit.vector_rates
                      and any(a.write_bytes for a in op.accesses)):
                    # A vector unit states no port of its own. Its datapath bounds what it can take:
                    # installed over every operand port, engaged at one operand per lane, since
                    # delivered rows arrive as one value per issue (the crossing model's bound).
                    # Only a read whose rows the unit writes passes through its lanes. A selection
                    # with no output, such as expert weights the fused GEMMs take as their own
                    # operand or rows a network endpoint sends, is taken in by that consumer.
                    from vlsr.clock_domains import vector_operand_intake

                    try:
                        (installed, _), (active, basis) = vector_operand_intake(unit)
                    except ValueError as exc:
                        raise EvaluationError(f"operation {op.name!r}: {exc}") from exc
                    charge_operand_ingress(k, unit.name, demand, installed, active, demand / active,
                                           basis=basis.replace("1 operands per op", "1 delivered value per lane"))
            elif use_vector_backend:
                bound_op = op_eff
                vector_plan = None
                search_vector = mapping_coverage == "all" or (constraint and constraint.native)
                cache_append = (wafer.cache_append(op_eff, hl)
                                if wafer is not None and search_vector and not k.fused else None)
                cache_owners = None
                vector_search = getattr(mp, "vector_candidates", None)
                reason = group_fallbacks.get(k.name, f"AccelForge has no standalone plan for {op.kind}")
                if mapped_member is None and search_vector:
                    if op.kind != "vector" or vector_search is None:
                        reason = "the operation has no supported vector loop domain"
                    elif profile is not None:
                        reason = "the software stack declares the execution mapping"
                    elif op.rotary_table is not None and op.vector_schedule is None and _pool_reserved_bytes is not None:
                        reason = "the shared pool has no resident coefficient source for changing rotary positions"
                    elif wafer is not None and cache_append is None and any(
                        a.tensor.cls == "kv_cache" for a in op.accesses
                    ):
                        reason = "the placed cache needs a complete typed row write with a known producer bank"
                    else:
                        vector_routes = route_classes(op_eff, unit)
                        candidates, reason = vector_search(op_eff, vector_routes, hw, hl, workspace_budgets(unit),
                                                           constraint, addressed=layouts, allocation_names=tensor_cls)
                        if wafer is not None or hw.meta.get("floorplan_branches"):
                            candidates = tuple(plan for plan in candidates if plan.panel_runs)
                            reason = reason or "this vector schedule lacks a physical panel route on the layout"

                        def layout_key(plan):
                            return tuple(plan.tile.items()), plan.loop_order, tuple(plan.reserved_bytes)

                        def choose_vector():
                            if candidates:
                                rank_candidate = lambda plan: vector_candidate_cost(plan, k, op, cache_append)
                                selected = (min(candidates, key=rank_candidate) if _mapping_selection is None
                                            else _mapping_selection.choose(op.name, candidates, rank_candidate))
                                return layout_key(selected)
                            return None

                        chosen = decide(("vector panel", i), choose_vector, immutable=True)
                        if chosen is not None:
                            vector_plan = next((plan for plan in candidates if layout_key(plan) == chosen), None)
                            if vector_plan is None:
                                raise ReplayUnavailable(f"{op.name}: fixed vector panel no longer fits its hardware")
                            acc = vector_plan.accesses
                            if not reuse_traffic:
                                cache_owners = vector_ports(k, vector_plan, unit, cache_append)
                                wafer_routed = wafer is not None and bool(vector_plan.panel_runs)
                            reserve_workspace(unit, vector_plan, k)
                            k.serial_service = k.serial_service or bool(vector_plan.reserved_bytes)
                            k.mappers.add(mp.name)
                            k.vector_search_members.append(op.name)
                            _label(k, f"mapping:{unit.name}", "AccelForge standalone vector panels", UNVALIDATED)
                            mapping_decisions.setdefault(op.name, {"decision": "searched"}).update(
                                units=list(vector_plan.cycles_by_unit), tile=vector_plan.tile,
                                loop_order=vector_plan.loop_order, active_banks=vector_plan.banks,
                                waves=vector_plan.waves, reserved_bytes=vector_plan.reserved_bytes,
                                candidates=len(candidates),
                                native_actions=[dataclasses.asdict(a) for a in vector_plan.actions])
                            if cache_owners is not None:
                                mapping_decisions[op.name]["cache_write_bytes_by_reticle"] = dict(cache_owners)
                    if vector_plan is None and constraint and constraint.native:
                        raise constraint.error(f"{op.name!r}: {reason}")
                if mapped_member is None and vector_plan is None and getattr(mp, "name", None) == "accelforge":
                    backend = "analytical fallback" if vec_be.name == "roofline" else f"{vec_be.name} fallback"
                    k.vector_mapping_fallbacks[op.name] = f"{backend} ({reason})"
                conversion_source = None
                if mapped_member is not None:
                    # The joint plan supplies scratch traffic. Route and price
                    # the typed reduction's element operations as usual.
                    acc = mapped_member.accesses
                    conversion_source = op_eff
                    bound_op, op_eff = mapped_vector_op(op_eff, mapped_member, unit)
                if (floor_stage is not None and not retained_floor) or _mapping_selection is not None:
                    floor_routes.extend((u, sub) for u, sub in route_classes(bound_op, unit, conversion_source)
                                        if _unit_accepts(u, sub))
                routes = route_classes(op_eff, unit, conversion_source)
                if mapped_member is None and len(routes) > 1 and op_eff.accesses and not hw.meta.get("_clock_domains"):
                    k.notes.append("Split operation classes share one declared operand stream. "
                                   "Inter-unit operand delivery is outside this service estimate.")
                for u, sub in routes:
                    for pair, words in vector_handoffs(hw, unit.name, u.name, sub, flows=k.direct_clock_flows).items():
                        k.compute_handoffs[pair] = k.compute_handoffs.get(pair, 0) + words
                    if used_vector is not None:
                        classes = ("fma",) if sub.kind == "matmul" else sub.vector_ops or ("flop",)
                        rates = u.vector_ops_per_s if u.direct_rate else u.vector_rates
                        keys = {f"{cls}:{sub.compute_fmt}" if f"{cls}:{sub.compute_fmt}" in rates else cls
                                for cls in classes}
                        if u.vector_instructions:
                            from vlsr.vector import expand
                            from vlsr.vector_recipes import counts_for

                            issued = set(expand(sub, u))
                            if mapped_member is not None:
                                for opcode in mapped_member.storage_casts:
                                    issued.update((opcode,) if opcode in u.vector_instructions else counts_for(opcode, u.vector_instructions))
                            keys.update(f"{opcode}:{sub.compute_fmt}" if f"{opcode}:{sub.compute_fmt}" in rates else opcode
                                        for opcode in issued)
                        used_vector[u.name].update(keys)
                        k.vector_classes.setdefault(u.name, set()).update(keys)
                        if mapped_member is None and vector_plan is None:
                            k.vector_calls.setdefault(u.name, []).append(sub)
                        else:
                            k.mapped_vector_units.add(u.name)
                    vc = _vector_result(vec_be.vector_op_cost(sub, u, hw, {a.tensor.name: hl[a.tensor.name]
                                                                           for a in sub.accesses}), u, sub)
                    k.missing_energy.update(vc.missing_energy)
                    k.notes.extend(vc.notes)
                    if mapped_member is None and vector_plan is None and not reuse_traffic:
                        sub_acc = vc.accesses if vc.accesses is not None else declared_traffic(sub, hl, hw)
                        for lname in sub_acc:
                            _level(hw, lname)
                        if owned_tiers:
                            owners = routes if len(routes) > 1 else [(u, sub)]
                            for consumer, _ in owners:
                                check_tier_ownership(with_staging(hw, sub_acc) if "staging" not in skip_terms
                                                     else sub_acc, consumer.name)
                        _add_access(acc, sub_acc)
                    elif owned_tiers:
                        check_tier_ownership(acc, u.name)
                    time_s, bound = vc.time_s, vc.bound
                    if vector_plan is not None:
                        time_s = max(time_s, vector_plan.cycles_by_unit[u.name] / (u.freq_ghz * HZ_PER_GHZ))
                    if mapped_member is not None:
                        matrix = native_groups[k.name][4]
                        time_s, bound = mapped_vector_service(vc, sub, u, mapped_member, matrix)
                        mapped_vector_boundary(k, sub, u, mapped_member, matrix, member_index, time_s)
                    k.comp_cycles_s[u.name] = k.comp_cycles_s.get(u.name, 0.0) + time_s
                    if not pricing_only:
                        k.useful_s += vc.time_s
                    if bound and not pricing_only:
                        prev = k.comp_class.get(u.name)
                        if prev is None or time_s > prev[1]:
                            k.comp_class[u.name] = (bound, time_s)
                    ck = f"compute:{u.name}"
                    e[ck] = e.get(ck, 0.0) + vc.energy_j
                    if vector_plan is not None and u.vector_instructions:
                        from vlsr.mappers.vector import panel_cast_energy_j

                        e[ck] += panel_cast_energy_j(vector_plan, u, sub)
                    elif mapped_member is not None and mapped_member.storage_casts:
                        from vlsr.vector import cast_energy_j

                        e[ck] += cast_energy_j(sub, u, mapped_member.storage_casts)
                    _label(k, f"vector:{u.name}", _describe(vec_be)["model"], _describe(vec_be)["status"])
                    k.backend_used["vector"] = vec_be.name
                    if time_s and not u.vector_instructions:
                        k.pipeline_missing.add(f"compute.{u.name}.pipeline_depth_cycles")
                    k.units = tuple(sorted(set(k.units) | {u.name}))
            else:
                if used_vector is not None and unit.kind in VECTOR_KINDS:
                    classes = ("fma",) if op_eff.kind == "matmul" else op_eff.vector_ops or ("flop",)
                    keys = {f"{cls}:{op_eff.compute_fmt}" if f"{cls}:{op_eff.compute_fmt}" in unit.vector_rates else cls
                            for cls in classes}
                    used_vector[unit.name].update(keys)
                    k.vector_classes.setdefault(unit.name, set()).update(keys)
                    k.mapped_vector_units.add(unit.name)
                if (floor_stage is not None and not retained_floor or _mapping_selection is not None
                    ) and _unit_accepts(unit, op_eff):
                    floor_routes.append((unit, op_eff))
                f_hz = unit.timing_units_per_s
                ckey = f"compute:{unit.name}"
                if mapped_member is not None:
                    res, fallback = mapped_member, None
                else:
                    map_unit = library_tiling(unit, k, op)
                    res, fallback = decide(("mapping", i), lambda: run_mapper(op_eff, map_unit, hl, k),
                                           immutable=pricing_only and op.kind != "gather" and profile is None)
                    lowered = None
                    if replaying:
                        kept = _fixed_plan.plan.decisions.get(("vector lowering", i))
                        if kept is not None:
                            # the plan's choice of unit stands; its cycles follow the unit's present rates
                            name, mapped = kept
                            lane = hw.unit(name)
                            cycles, by_class = vector_cycles(op_eff, lane)
                            lowered = lane, replace(deepcopy(mapped), cycles=cycles, cycles_by_class=by_class)
                    elif (not pricing_only and profile is None
                            and (constraint is None or constraint.unit is None)
                            and op.kind not in unit_for and op.name not in nested):
                        lowered = _lower_padded_matmul_to_vector(
                            hw, op_eff, unit, res, hl,
                            memory_backend=mem_be, staging="staging" not in skip_terms,
                        )
                        if lowered is not None and _fixed_plan is not None:
                            _fixed_plan.capture(("vector lowering", i), (lowered[0].name, lowered[1]))
                    if lowered is not None:
                        unit, res = lowered
                        f_hz = unit.timing_units_per_s
                        ckey = f"compute:{unit.name}"
                        if used_vector is not None:
                            key = f"fma:{op_eff.compute_fmt}" if f"fma:{op_eff.compute_fmt}" in unit.vector_rates else "fma"
                            used_vector[unit.name].add(key)
                            k.vector_classes.setdefault(unit.name, set()).add(key)
                            k.mapped_vector_units.add(unit.name)
                    if replaying and res.plan is not None and not subset:
                        reserve_workspace(unit, res.plan, k)
                if replaying and (mapped_member is not None or lowered is None):
                    from vlsr.fixed_plan import reprice_mapping

                    res = reprice_mapping(_fixed_plan.plan.hardware, hw, unit, op_eff, res, mp,
                                          joined=mapped_member is not None)
                cache_stream = res.cache_stream
                if res.pipeline_edges is not None:
                    cycles, events, basis = res.pipeline_edges
                    k.pipeline_edges.append((unit.name, cycles, events, basis))
                elif op_eff.kind == "matmul":
                    field = "mapper.pipeline_edges"
                    k.pipeline_missing.add(f"compute.{unit.name}.{field}")
                elif res.cycles and not unit.vector_instructions:
                    k.pipeline_missing.add(f"compute.{unit.name}.pipeline_depth_cycles")
                if fallback:
                    k.mapping_fallbacks[op.name] = fallback
                if res.plan is not None:
                    k.tile_plans[op.name] = res.plan
                    apply_bank_service(k, unit, res.plan, op_eff.compute_fmt)
                    if wafer is not None and not reuse_traffic:
                        price_wafer_plan(k, unit, res.plan)
                        wafer_routed = bool(res.plan.panels)
                    if not reuse_traffic:
                        register = stationary_register_cost(unit, op_eff.compute_fmt, res.plan, k.notes, missing=k.missing_energy)
                        k.stationary_register_loads[op.name] = register
                        e[ckey] = e.get(ckey, 0.0) + (register["energy_j"] or 0.0)
                    if res.plan.dataflow or constraint is not None:
                        decision = mapping_decisions.setdefault(op.name, {"decision": "searched", "units": [unit.name]})
                        decision.update(dataflow=res.plan.dataflow or "weight_stationary", tile=res.plan.tile,
                                        active_banks=res.plan.active_banks, waves=res.plan.waves)
                        if res.plan.loop_order:
                            decision["loop_order"] = res.plan.loop_order
                        if res.plan.array_slot is not None:
                            decision["array"] = f"array/{res.plan.array_slot}"
                        if res.candidate_rejections:
                            decision["rejected_candidates"] = res.candidate_rejections
                        if res.plan.dataflow:
                            from vlsr.mappers.systolic import describe_plan

                            decision["schedule"] = describe_plan(res.plan)
                            dimensions = {"unit", "dataflow", "array", "loop_order", "workspace", "register_bypass_operands",
                                          *(f"tile.{axis}" for axis in res.plan.tile)}
                            decision["dimension_sources"] = (constraint.dimension_sources(dimensions) if constraint else
                                                              dict.fromkeys(sorted(dimensions), "searched"))
                k.notes += res.notes
                if any(n_.startswith("no calibrated efficiency") for n_ in res.notes):
                    calibrated_fallbacks.add(f"{op.kind} on {unit.name}")
                mname = res.mapper_name or getattr(mp, "name", type(mp).__name__)
                if _mapping_observer is not None:
                    _mapping_observer(i, unit, op_eff, res, mname, fallback or res.fallback_reason)
                k.mappers.add(mname)
                _label(k, f"mapping:{unit.name}", f"{mname}: {res.model}" if res.model else mname, res.validation)
                if not reuse_traffic:
                    acc = (res.accesses if res.includes_staging or "staging" in skip_terms
                           else with_staging(hw, res.accesses))
                    if owned_tiers:
                        check_tier_ownership(acc, unit.name)
                elapsed_cycles = res.cycles
                if k.fused and k.name in indexed_groups and res.operand_ingress_bytes and res.array_cycles is not None:
                    ingress = unit.operand_ingress(op_eff.compute_fmt)
                    if ingress:
                        # Fold timing already included an intake bound. Move it to the shared port ledger.
                        demand = res.operand_ingress_bytes
                        charge_operand_ingress(k, unit.name, demand, ingress, ingress, demand / ingress)
                        ideal = ideal_cycles(op_eff, unit)[0]
                        elapsed_cycles = ideal if unit.direct_rate else maximum(res.array_cycles, ideal)
                        if replaying:
                            elapsed_cycles /= array_service_multiplier(hw, unit.name)
                k.comp_cycles_s[unit.name] = k.comp_cycles_s.get(unit.name, 0.0) + elapsed_cycles / f_hz
                cc = elapsed_cycles
                if res.includes_memory_time:
                    # the unit's own time with infinitely fast memory (fill/drain, weight intake and
                    # MACs), as the mapper reports it: the bound label compares it with every transfer
                    # term, for every mapper alike; a mapper that does not split its time is "compute"
                    cc = res.compute_cycles if res.compute_cycles is not None else res.cycles
                k.comp_only_s[unit.name] = k.comp_only_s.get(unit.name, 0.0) + preserve(cc) / f_hz
                if not pricing_only:
                    k.useful_s += ideal_cycles(op_eff, unit)[0] / f_hz if res.cycles else 0.0
                k.includes_memory_time = k.includes_memory_time or res.includes_memory_time
                if res.cycles_by_class and not pricing_only:
                    c, s_ = max(res.cycles_by_class.items(), key=lambda kv: kv[1])
                    prev = k.comp_class.get(unit.name)
                    if prev is None or s_ / f_hz > prev[1]:
                        k.comp_class[unit.name] = (c, s_ / f_hz)
                if res.extra_energy_pj:               # stationary tile loads counted by the mapper
                    e[ckey] = e.get(ckey, 0.0) + res.extra_energy_pj * PJ
                k.missing_energy.update(res.missing_energy if hw.capabilities.checks_metric_coverage
                                        else unpublished.intersection(res.missing_energy))
                if op_eff.kind == "matmul" and unit.kind in MATRIX_KINDS:
                    # a matmul on a matrix unit: its MACs at energy_pj_per_mac (once; not also as fma
                    # element-ops); an emulated format: passes x the via format's MACs, plus the stated
                    # split / convert element-ops per emulated MAC
                    epm = unit.energy_pj_per_mac.get(op_eff.compute_fmt)
                    issued = macs_of(op_eff) if res.issued_macs is None else res.issued_macs
                    if epm is None and issued:
                        k.missing_energy.add(f"compute.{unit.name}.energy_pj_per_mac.{op_eff.compute_fmt}")
                    e[ckey] = e.get(ckey, 0.0) + issued * (epm or 0.0) * PJ
                    mapped_plan = next(iter(k.tile_plans.values()), None) if mapped_member is not None else None
                    merge = charge_partial_sums(k, unit, op_eff, res, mapped_plan)
                    if merge is not None and used_vector is not None:
                        from vlsr.vector import expand

                        target, work = merge
                        keys = {f"{opcode}:{work.compute_fmt}" if f"{opcode}:{work.compute_fmt}" in target.vector_rates
                                else opcode for opcode in expand(work, target)}
                        used_vector[target.name].update(keys)
                        k.vector_classes.setdefault(target.name, set()).update(keys)
                        k.mapped_vector_units.add(target.name)
                    if floor_stage is not None and merge:
                        floor_routes.append(merge)
                    em = (unit.emulates or {}).get(op.compute_fmt) if op_eff.compute_fmt != op.compute_fmt else None
                    if em and em.get("vector_ops_per_mac"):
                        extra = {c: n_ * macs_of(op) for c, n_ in em["vector_ops_per_mac"].items()}
                        e[ckey] = e.get(ckey, 0.0) + vector_energy_j(unit, extra, op_eff.compute_fmt, k.missing_energy)
                else:
                    # element-ops on a vector unit (a matmul there runs as fma)
                    classes = ({"fma": macs_of(op_eff)} if op_eff.kind == "matmul" else
                               (dict(op_eff.vector_ops) if op_eff.vector_ops else {"flop": op_eff.flops}))
                    e[ckey] = e.get(ckey, 0.0) + vector_energy_j(unit, classes, op_eff.compute_fmt, k.missing_energy)
                k.units = tuple(sorted(set(k.units) | {unit.name}))
            if use_vector_backend and not reuse_traffic and "staging" not in skip_terms:
                acc = with_staging(hw, acc)
            if not reuse_traffic and op.kind == "gather" and op.gather_rows > 0:
                tensors = {a.tensor.name: a.tensor for a in op.accesses}
                for lname, per in acc.items():
                    lvl_g = _level(hw, lname)
                    for tname, tr in per.items():
                        # the gathered source (read, at its home: not a staging copy); long rows that
                        # stream (random_row_max_bytes) still hit the cache when the source fits it
                        if (tname not in tensors or tensors[tname].address_index or tr.staged
                                or tr.read_bytes <= 0):
                            continue
                        if tr.gather_reads and lvl_g.indexed_read_issue_ns is not None:
                            model = "Whole-granule indexed reads priced by the greater of schedule and installed supply time"
                        elif tr.gather_reads and lvl_g.dram_timing:
                            model = "DRAM command timing and DQ service for the gathered rows"
                        elif tr.random:
                            model = f"Rounded row granules priced with the memory backend's random-pattern efficiency ({mem_be.name})"
                        else:
                            model = "Gathered rows priced at streaming service"
                        _label(k, "gather", model, UNVALIDATED)
                        reuse = lvl_g.gather_reuse_level
                        source_bytes = tensors[tname].bytes
                        if reuse and tname in shard_banks:
                            base_name = shard_banks[tname]
                            source_bytes = sum(tensors[n].bytes for n in tensors if shard_banks.get(n) == base_name)
                        useful = tr.read_bytes
                        if tr.gather_reads:
                            useful = (sum(extent for _, extent in tr.gather_reads)
                                      if lvl_g.indexed_read_issue_ns is not None
                                      else logical_access_bytes(lvl_g, tr).read_bytes)
                        if decide(("gather reuse", i, lname, tname), lambda: (
                                reuse and source_bytes <= level_capacity(hw, _level(hw, reuse)) and
                                useful > tensors[tname].bytes)):
                            if replaying and source_bytes > level_capacity(hw, _level(hw, reuse)):
                                raise CapacityError(f"memory.{reuse}.capacity_bytes: fixed gather reuse for "
                                                    f"{tname!r} needs {source_bytes:g} B")
                            extent = float(tensors[tname].bytes)
                            k.notes.append(f"gather source {tname} ({tensors[tname].bytes:.4g} B) fits in {reuse}: "
                                           f"{lname} reads it once ({useful:.4g} B gathered)")
                            _rescale_staged(acc, hw, lname, tname, extent / useful)
                            if tr.gather_reads:
                                row = tr.gather_reads[0][0]
                                tr.gather_reads = ((row, extent),)
                                if lvl_g.indexed_read_issue_ns is not None:
                                    tr.read_bytes = indexed_read_transactions(lvl_g, tr.gather_reads) * lvl_g.access_granularity_bytes
                                else:
                                    tr.read_bytes, _ = gather_extent(lvl_g, row, extent)
                            else:
                                tr.read_bytes = extent
                        if lvl_g.random_row_ns and tr.random and not lvl_g.dram_timing:
                            rows_s = op.gather_rows * lvl_g.random_row_ns * NS
                            k.floor_s["gather_rows"] = max(rows_s, k.floor_s.get("gather_rows", rows_s))
        stages_traffic = any(tr.staged for per in acc.values() for tr in per.values())
        if _mapping_selection is not None:
            _mapping_selection.arithmetic_floor.record(hw, op, floor_routes, constraint.array if constraint else None)
        if floor_stage is not None and not retained_floor:
            floor_internal = {j for j in range(len(op.accesses)) if internal_acc.get((i, j))}
            floor_staging = stages_traffic and "staging" not in skip_terms
            floor_stage.record(op, hl, floor_internal, floor_routes, staging=floor_staging,
                               member_summary=not pricing_only)
            collective_schedule = k.models.get("collective", {}).get("schedule")
            if collective_schedule:
                floor_stage.record_collective(op.name, collective_schedule["links"])
            if ring is not None:
                floor_stage.record_ring_round(op.name, info["sequence"], ring)
            if floor_inputs is not None:
                floor_inputs.append((op, {name: level.name for name, level in hl.items()}, floor_internal,
                                     tuple((unit.name, sub) for unit, sub in floor_routes), floor_staging))
        if stages_traffic:
            _label(k, "staging", "data from far levels written into and read from every staged_through level "
                                 "(MemoryLevel.staged_through)", UNVALIDATED)
        if profile is not None:
            skey, sop = profile.entry(stack_keys(k, op))
            sop, regime = _stack_for_op(sop, op)
            if sop.kernels == 0:
                raise EvaluationError(f"stack entry {profile.name}.{skey} is a view (kernels 0) but op {op.name!r} is "
                                      f"inside fused kernel {k.name!r}")
            acc = _stack_scaled(sop, acc, indexed_levels={
                level.name for level in hw.memory if level.indexed_read_issue_ns is not None
            })
            n_calls = calls_of(sop, op, [o for o in group_members.get(op.fusion_group or "", []) if o is not op],
                               layer_experts, structural_kind)
            n_k = sop.kernels * n_calls
            k.stack_key, k.extra_kernels = skey, max(k.extra_kernels, n_k - 1)
            if sop.kernel_us and "kernel_fixed" not in skip_terms:
                k.fixed_s = max(k.fixed_s, n_k * sop.kernel_us * US)
            k.bw_fraction, k.compute_eff = sop.bandwidth_fraction, sop.compute_efficiency
            if sop.host_us is not None:
                k.stack_host_s = sop.host_us * US
            k.overlap_units = k.overlap_units or sop.overlap_units
            k.syncs = max(k.syncs, sop.sync * n_calls) if sop.sync else k.syncs
            if sop.row_ns and op.m:
                rows_s = op.m * max(op.count, 1) * sop.row_ns * NS
                k.floor_s["rows"] = max(rows_s, k.floor_s.get("rows", rows_s))
            if sop.kv_per_query_head and op.kind == "matmul" and op.m and op.n and op.k:
                for a in op.accesses:                 # K / V streamed once per query row, not per KV head
                    if a.tensor.cls == "kv_cache" and a.read_bytes > 0:
                        per_q = op.count * op.m * op.n * op.k * FORMAT_BITS[a.tensor.fmt] / BITS_PER_BYTE
                        tr = acc.get(hl[a.tensor.name].name, {}).get(a.tensor.name)
                        if tr is not None and per_q > a.read_bytes:
                            _rescale_staged(acc, hw, hl[a.tensor.name].name, a.tensor.name, per_q / a.read_bytes)
                            tr.read_bytes *= per_q / a.read_bytes
                            k.notes.append(f"{a.tensor.name}: read once per query head ({per_q:.4g} B, the IR "
                                           f"states {a.read_bytes:.4g} B)")
            if sop.index_us and op.gather_rows:
                idx_s = op.gather_rows * sop.index_us * US
                k.floor_s["serial_index"] = max(idx_s, k.floor_s.get("serial_index", idx_s))
            expected = not float(n_k).is_integer()
            _label(k, "stack", f"{profile.name}.{skey}"
                               + (" [" + ", ".join(f"{c} {v:g}" for c, v in regime.items()) + "]" if regime else "")
                               + f": {sop.kernels:g} kernel(s)"
                               + (f" x {n_calls:g} calls" if n_calls > 1 else "")
                               + (f" = {n_k:.4g} expected launches (an expectation over the data the IR does not "
                                  f"fix, e.g. routing)" if expected else "")
                               + f", reads x{sop.read_factor:g}, writes x{sop.write_factor:g}"
                               + (f", +{sop.kernel_us:g} us per kernel" if sop.kernel_us else "")
                               + (f", bandwidth x{sop.bandwidth_fraction:g}" if sop.bandwidth_fraction else "")
                               + (f", compute efficiency {sop.compute_efficiency:g}" if sop.compute_efficiency
                                  else "")
                               + (", units overlap in-kernel" if sop.overlap_units else ""), UNVALIDATED)
        if not reuse_traffic:
            if k.cache_group_stream:
                _add_access(k.access, acc)
                if i == native_groups[k.name][1][-1]:
                    k.access = apply_cache(k, None, k.access, k.cache_group_stream, record=True)
                    if not k.ordered_memory and not k.wafer_backing_reads:
                        price_accesses(k, k.access, timed=False)
                continue
            acc = apply_cache(k, op, acc, cache_stream, record=True,
                              compiled=profile is None and (mapped_member is None or bool(cache_stream or op.ordered_spans)))
            if layouts and op.ordered_spans:
                addressed = physical_placement.bind_ordered_spans(op, acc, layouts, addressed_dram_tiers)
                for level, commands in addressed.items():
                    k.addressed_request_order.setdefault(level, []).extend(commands)
            _add_access(k.access, acc)
            if staged_kernels and k.fused and op.kind != "collective":
                before = {}
                for _, seconds, _ in k.stages:
                    for name, value in seconds.items():
                        before[name] = before.get(name, 0.0) + value
                own = {name: value - before.get(name, 0.0) for name, value in k.comp_cycles_s.items() if value > before.get(name, 0.0)}
                k.stages.append((op_eff.kind == "matmul" and unit.kind in MATRIX_KINDS, own, deepcopy(acc)))
            if k.fused and op.kind != "collective" and hw.meta.get("_clock_bridges"):
                clock_member_memory(k, unit, acc, member_index)
        if wafer is not None and not reuse_traffic and mapped_member is None and not wafer_routed:
            if op.kind == "collective":
                # Gather and scatter through the physically assigned gateway only when
                # the collective has a participating remote wafer.
                if p > 1:
                    price_wafer_transfer(k, wafer.collective(op.collective_bytes))
            else:
                # The static program keeps weight and KV shards at consuming banks.
                # Other input traffic has region-striped ownership and shared consumers.
                price_wafer_transfer(k, wafer.multicast(wafer_operand_payload(acc)))
        if not k.ordered_memory and not k.wafer_backing_reads:
            price_accesses(k, acc, timed=False)
        if query_boundary and not (k.includes_memory_time or k.tile_plans):
            member = len(k.ops) - 1
            seconds = {name: elapsed - before_compute.get(name, float())
                       for name, elapsed in k.comp_cycles_s.items() if elapsed > before_compute.get(name, float())}
            concurrent = all(_concurrent(hw, a, b) for a, b in combinations(seconds, 2))
            duration = (max if concurrent else sum)(seconds.values()) if seconds else float()
            phase = tile_phase(hw, query_boundary, member, op, acc, duration,
                               lambda traffic: traffic if "staging" in skip_terms else with_staging(hw, traffic), mem_be)
            analytical_phases[k.ops[0]].append(phase)
            group = groups[op.fusion_group]
            if i == group[-1]:
                phases = analytical_phases.pop(k.ops[0])
                if len(phases) == len(group) and all(phases):
                    k.attention_phases = tuple(phases)
    if prepared is not None:
        kernels = reprice_kernels(
            prepared, hw, cache, mem_be, include_latency=include_latency, wafer=wafer,
            stage_access=lambda access: with_staging(hw, access) if "staging" not in skip_terms else access)
        mapper_workspace, scratch = prepared.decisions["prepared workspace"]
        scratch = dict(scratch)
    if subset:
        _, scratch = _fixed_plan.plan.decisions["prepared workspace"]
        scratch = dict(scratch)
    if retained_floor and floor_stage is not None:
        for op, homes, internal_members, routes, staged in _fixed_plan.plan.floor_inputs:
            floor_stage.record(op, {name: _level(hw, level) for name, level in homes.items()}, internal_members,
                               [(hw.unit(name), sub) for name, sub in routes], staging=staged, member_summary=False)
    rank_mailboxes = {}
    for index, k in enumerate(kernels if prepared is None else ()):
        if index in retained:
            continue
        if invariant_energy:
            k.energy = base_ops[index].energy_by_component
            k.missing_energy.update(base_ops[index].missing_energy)
        if reuse_traffic:
            captured = captured_by_op[k.ops[0]]
            k.access, k.units, k.stages = captured.access, captured.units, captured.stages
            k.banked_memory_accesses, k.banked_link_payloads = captured.banked_memory_accesses, captured.banked_link_payloads
            k.addressed_access = captured.addressed_access
            k.thermal_array_work = captured.thermal_array_work
            k.addressed_request_order = captured.addressed_request_order
            k.ordered_memory, k.memory_paths = captured.ordered_memory, captured.memory_paths
            k.wafer_s, k.wafer_phase_s = captured.wafer_s, captured.wafer_phase_s
            k.wafer_stitch_phases = captured.wafer_stitch_phases
            k.wafer_transfers = captured.wafer_transfers
            k.clock_work, k.clock_owner = captured.clock_work, captured.clock_owner
            k.clock_fifo_flows, k.direct_clock_flows = captured.clock_fifo_flows, captured.direct_clock_flows
            k.compute_handoffs, k.clock_memory_routed = captured.compute_handoffs, captured.clock_memory_routed
            continue
        if k.name in rank_relocations:
            from vlsr.mappers.rank_execution import plan as rank_plan

            op = wl.ops[k.ops[0]]
            rank_pin = rank_relocations[k.name]
            execution = rank_plan(rank_network, rank_sources, rank_pin.rank, op, op_home_levels(k.ops[0], op), rank_pin)
            k.rank_execution = execution
            incoming_mailbox = dict(execution.mailbox_bytes)
            local_relays = [size for rank, size in execution.relay_bytes.items() if rank in rank_sources]
            if local_relays:
                name = rank_network.local_memory.name
                incoming_mailbox[name] = max(incoming_mailbox.get(name, float()), max(local_relays))
            for level, size in incoming_mailbox.items():
                rank_mailboxes[level] = max(rank_mailboxes.get(level, float()), size)
            copies = float(len(execution.copied_sources)) / n_chips
            endpoint = _Kernel(k.name, [], (), False)
            visits = []
            from vlsr.floorplan_traffic import placed_link_service

            for access in execution.phases:
                if "staging" not in skip_terms:
                    access = with_staging(hw, access)
                endpoint.access = access
                price_accesses(endpoint, access, timed=None)
                price_placed_wires(endpoint, record=True)
                placed, _ = placed_link_service(hw, access, (), energy_activity=lambda _, __, activity: activity)
                copy_flows = []
                handoffs = memory_handoffs(hw, access, flows=copy_flows)
                for component, (_, energy) in clock_charges(hw, handoffs).items():
                    endpoint.energy[component] = endpoint.energy.get(component, float()) + energy
                visits.append((access, memory_paths(hw, access, mem_be) if include_latency else (), placed, handoffs,
                               tuple(copy_flows)))
            k.rank_copy_service = tuple(visits)
            for name, energy in endpoint.energy.items():
                k.energy[name] = k.energy.get(name, float()) + copies * energy
            k.missing_energy.update(endpoint.missing_energy | execution.missing_energy)
            k.energy[INTERCONNECT] = k.energy.get(INTERCONNECT, float()) + execution.wire_joules / n_chips
            for component, energy in execution.clock_energy.items():
                k.energy[component] = k.energy.get(component, float()) + energy / n_chips
            k.rank_copy_stats = {level: sum(directions.values()) / n_chips
                                 for level, directions in execution.endpoint_bytes.items()}
            mapping_decisions.setdefault(op.name, {})["rank_execution"] = execution.receipt()
        # The command scheduler and energy ledger share the complete fused
        # kernel's stream and gather groups at each timed memory tier.
        if layouts or default_dram_layouts:
            address_memory(k)
        for level, requests in tuple(k.addressed_request_order.items()):
            traffic = k.access.get(level, {}).values()
            totals = ("read_bytes", "write_bytes")
            if any(sum(getattr(part, field) for part in requests) != sum(getattr(tr, field) for tr in traffic)
                   for field in totals):
                del k.addressed_request_order[level]
        if k.ordered_memory:
            price_joined_phases(k, record=True)
        elif k.wafer_backing_reads:
            reconcile_wafer_backing_reads(k)
            price_accesses(k, k.access, timed=None)
        else:
            price_accesses(k, k.access, timed=True)
        price_placed_wires(k, record=True)
        if k.fused and not k.serial_service and hw.meta.get("_clock_bridges"):
            charge_fused_clock_transfers(k, k.ops, (
                assigned_unit(wl.ops[i], op_home_levels(i, wl.ops[i]))[0]
                if wl.ops[i].kind != "collective" else None
                for i in k.ops))
        price_clock_handoffs(k)
        if include_latency:
            k.memory_paths = memory_paths(hw, k.access, mem_be,
                                          omit_placed_branches=bool(k.placed_wave_latency and k.mapped_boundaries))
    if rank_mailboxes:
        for level, size in rank_mailboxes.items():
            scratch[level] = scratch.get(level, float()) + size
        workspace = {m.name: max((reservation.get(m.name, float()) for reservation in mapper_workspace.values()),
                                 default=float()) for m in hw.memory}
        check_capacity(hw, used, staging, scratch, peer_bytes, workspace)
    capacity_by_region = region_workspace_capacity()
    for kernel in kernels:
        for key, amount in kernel.region_workspace.items():
            if amount > capacity_by_region[key]:
                level, region = key
                raise CapacityError(f"placement.slices: {kernel.name!r} requires {amount:g} B of workspace "
                                    f"in {level!r} region {region}, with {capacity_by_region[key]:g} B free")

    if blocked or unpriced or missing_staging:
        from vlsr.mappers.base import MemoryCharacterizationError
        from vlsr.mappers.input_evidence import check, input_policy

        workspace = {}
        for level in hw.memory:
            reservations = [values.get(level.name, 0.0) for values in mapper_workspace.values()]
            workspace[level.name] = sum(reservations) if concurrent_workspace else max(reservations, default=0.0)
        check_capacity(hw, used, staging, scratch, peer_bytes, {
            name: workspace[name] + wafer_resident_excess.get(name, 0.0) for name in workspace
        })
        if policy := input_policy(mapper_options):
            units = {unit for kernel in kernels for unit in kernel.units}
            levels = {level for level, size in used.items() if size}
            levels.update(level for kernel in kernels for level, traffic in kernel.access.items()
                          if any(item.bytes for item in traffic.values()))
            for i, op in enumerate(wl.ops):
                if i not in blocked and i not in unpriced and op.fusion_group not in blocked_groups:
                    continue
                homes = op_home_levels(i, op)
                if op.kind in MATRIX_KINDS or op.kind in VECTOR_KINDS or op.kind == "gather":
                    unit, _ = assigned_unit(op, homes)
                    units.add(unit.name)
                levels.update(level.name for level in homes.values())
            levels.update(path.split(".")[1] for paths in unpriced.values() for path in paths)
            check(hw, wl, None, policy, active_units=units, active_levels=levels)
        missing = set(missing_staging)
        for item in blocked.values():
            missing.update(item.memory_completion["missing"])
        for paths in unpriced.values():
            missing.update(paths)
        rows = hw.meta["unpublished_inputs"]
        error = MemoryCharacterizationError(
            "Memory service or residency requires " + ", ".join(sorted(missing)),
            memory_completion={"status": "incomplete", "added_kernel_s": None,
                               "missing": sorted(missing), **completion_sides(missing, (), (), ()),
                               "unpublished": {path: rows[path] for path in sorted(missing)}},
        )
        error.gathers = [{"operation": wl.ops[i].name, "reason": str(item), **item.memory_completion}
                         for i, item in blocked.items()]
        error.resident_bytes = dict(used)
        error.missing_staging = sorted(missing_staging)
        error.unpriced_operations = {wl.ops[i].name: paths for i, paths in unpriced.items()}
        error.board_power_constraint = None
        if BOARD_LIMIT in unpublished and "power_limit" not in skip_terms:
            error.board_power_constraint = {"status": "unchecked", "field": BOARD_LIMIT,
                                            "limit_w_per_rank": None, "missing": [BOARD_LIMIT]}
        elif hw.package.power_limit_w is not None and "power_limit" not in skip_terms:
            # An incomplete schedule can already have known energy coverage gaps.
            dynamic = {path for kernel in kernels for path in kernel.missing_energy}
            gaps = coverage(hw, dynamic, include_idle="static_power" not in skip_terms)
            error.board_power_constraint = unchecked_board_cap(
                hw.package, sorted(missing.union(gaps.get("board_power", ()))),
            )
        raise error
    if replaying:
        cache_stats = decide("mapping cache", None)
    elif _fixed_plan is not None:
        _fixed_plan.capture("mapping cache", cache_stats)
    if calibrated_fallbacks:
        warnings.append("calibrated mapper had no fitted efficiency for " + ", ".join(sorted(calibrated_fallbacks))
                        + ": those ops used the analytic mapper")

    unstated_overlap: set = set()
    for k in kernels:
        if k.pattern is not None:
            rows = [wl.ops[i].n for i in k.ops if wl.ops[i].kind == "vector" and wl.ops[i].n]
            k.overlap = overlap_rule(hw, k.pattern, max(rows) if rows else None)
            if k.overlap is None:
                unstated_overlap.add(k.pattern)
        if k.fused:
            _label(k, "fusion", f"fused kernel: transients tiled in {loc_lvl.name!r}, compute summed per unit, "
                                "memory traffic shared", UNVALIDATED)
        ov = not k.serial_service and (k.overlap if k.overlap is not None else overlap)
        _label(k, "overlap", ("kernel time = max(compute, each level, each link)" if ov else
                              "kernel time = compute + sum of transfers")
               + (f" (fusion.overlap of {k.pattern!r})" if k.overlap is not None else " (evaluator overlap option)"),
               UNVALIDATED)
        _label(k, "energy", "read/write bytes x (level pJ/bit + link pJ/bit along the path), "
                            "plus activation/precharge per opened page where stated, MACs x pJ/MAC(format), "
                            "element-ops x pJ/op; data-independent", UNVALIDATED)
        if k.access:
            _label(k, "memory_access", _describe(mem_be)["model"], _describe(mem_be)["status"])
            k.backend_used["memory"] = mem_be.name

    # ---- dependencies: list order, explicit deps, and dataflow through tensors ---------------
    for i, (dep_ops, _, _) in enumerate(_operation_dependencies(wl, comm_overlap) if prepared is None else ()):
        ki = op_kernel[i]
        if ki in retained:
            continue
        kernels[ki].deps.update(op_kernel[d] for d in dep_ops if op_kernel[d] != ki)
    for ki, k in enumerate(kernels):
        if rank_relocations and ki:
            k.deps.add(ki - 1)
        if any(d >= ki for d in k.deps):
            raise EvaluationError(f"kernel {k.name!r} depends on a later op; order ops topologically")

    # ---- few-CTA streaming (stack entries with cta_gbs), once each kernel is complete --------
    if profile is not None and prepared is None:
        order = [m.name for m in hw.memory]
        for k in kernels:
            if not k.ops or k.stack_key is None:
                continue
            members = [wl.ops[i] for i in k.ops]
            first_op = members[0]
            _, sop0 = profile.entry(stack_keys(k, first_op))
            sop0, _ = _stack_for_op(sop0, first_op)
            # A stack may take the CTA shape from a particular member of a fused kernel.
            want = sop0.cta_from
            if want:
                matches = [op for op in members if want in op.stack_roles]
                if len(matches) != 1:
                    raise EvaluationError(f"stack entry {profile.name}.{k.stack_key}: cta_from {want!r} needs one "
                                          f"member with that stack role in kernel {k.name!r}, found {len(matches)}")
                src, = matches
                why = f"cta_from {want!r}"
            else:
                src = next((o for o in members if o.kind == "matmul"), first_op) if k.fused else first_op
                why = "the fused kernel's first matmul" if k.fused and src.kind == "matmul" else "the op itself"
            _, sop = profile.entry(stack_keys(k, src))
            sop, _ = _stack_for_op(sop, src)
            if not sop.cta_gbs:
                continue
            ctas = (math.ceil(src.m * max(src.count, 1) / sop.cta_rows) if sop.cta_rows and src.m else
                    math.ceil(src.n / sop.cta_columns) * max(src.count, 1) if sop.cta_columns and src.n else int())
            slots = next((u for u in hw.compute if u.name == sop.cta_unit), None)
            if slots is None:
                raise EvaluationError(f"stack entry {profile.name}.{k.stack_key}: cta_unit {sop.cta_unit!r} names no "
                                      f"compute unit of {hw.name!r}")
            sms = slots.count
            # the bytes the kernel streams from its outermost level (staging copies in nearer levels excluded)
            far = max(k.access, key=order.index) if k.access else None
            k_bytes = sum(tr.bytes for tr in k.access[far].values()) if far else float()
            if ctas and sms and k_bytes:
                waves = math.ceil(ctas / (sms * (sop.ctas_per_sm or 1.0)))
                k.floor_s["cta_stream"] = waves * (k_bytes / ctas) / (sop.cta_gbs * GBS)
                k.notes.append(f"few-CTA streaming: {ctas} CTAs from {src.name} ({why}), {waves} wave(s) on {sms} "
                               f"SMs ({sop.cta_unit} count) x {sop.ctas_per_sm or 1.0:g} resident, {k_bytes:.4g} B "
                               f"from {far}")

    # ---- energy totals (independent of throttle) ----------------------------------------
    dyn: Dict[str, float] = {}
    for k in kernels:
        for c, v in k.energy.items():
            dyn[c] = dyn.get(c, 0.0) + v
    loc = {m.name: m.location for m in hw.memory}
    fabric = hw.meta.get("fabric", {})
    carrier = (fabric.get("carrier_link") or {}).get("from")
    controller_owners = {
        name: carrier for name, tier in fabric.get("memory", {}).items() if carrier and tier.get("host") == carrier
    }

    def controller_thermal_key(name):
        return controller_owners.get(name, hw.compute[0].name)

    if link_die_fraction is None:
        link_die_fraction = (hw.meta.get("thermal_attribution") or {}).get("link_die_fraction")

    def link_on_stack(name: str) -> bool:
        """Wires on the compute die and bonds inside its 3D stack dissipate there entirely;
        interposer, SerDes and off-chip links have one end elsewhere."""
        return hw.link(name).kind in ON_STACK_LINK_KINDS

    needs_fraction = [c for c, v in dyn.items() if v > 0 and (
        c == INTERCONNECT or (c.startswith("link:") and not link_on_stack(c.split(":", 1)[1])))]

    network_endpoints_j = 0.0
    network_external_j = 0.0

    def rank_energy_totals(by_kernel):
        by_rank = defaultdict(list)
        for kernel_charges in by_kernel.values():
            for rank, joules in kernel_charges.items():
                by_rank[rank].append(joules)
        # Counter addition leaves only ranks with positive charges.
        totals = Counter({rank: math.fsum(charges) for rank, charges in by_rank.items()})
        return +totals

    rank_wire = rank_energy_totals(rank_wire_by_kernel)
    rank_endpoint = rank_energy_totals(rank_endpoint_by_kernel)
    if network_levels:
        uplinks = {level.uplink for level in network_levels if level.uplink}
        for kernel in kernels:
            for name, path in kernel.collective_by_link.items():
                network_endpoints_j += path.get("endpoint_work_j", float())
                network_external_j += path["energy_j"] if name in uplinks else path.get("switch_energy_j", float())
    if hw.meta.get("fabric", {}).get("floorplan"):
        for kernel in kernels:
            for name, path in kernel.collective_by_link.items():
                network = hw.meta["fabric"]["networks"].get(name.removeprefix("fabric_"), {})
                network_endpoints_j += path.get("endpoint_energy_j", path["wire_bytes"] * BITS_PER_BYTE * PJ *
                                                network.get("endpoint_energy_pj_per_bit", float()))

    bridge_hosts = {bridge_component(pair): bridge for pair, bridge in hw.meta.get("_clock_bridges", {}).items()}

    def on_die_share(comp: str) -> float:
        kind, _, name = comp.partition(":")
        if comp in bridge_hosts:
            return float(bridge_hosts[comp].on_logic_die)
        if kind == "compute":
            return 1.0
        if kind == "memory_controller":
            return 0.0 if name in controller_owners else 1.0
        if kind == "memory":
            return 1.0 if loc[name] in ON_DIE_LOCATIONS else 0.0
        if kind == "link" and link_on_stack(name):
            return 1.0
        if kind == "link" or comp == INTERCONNECT:
            if link_die_fraction is None:
                raise EvaluationError(
                    f"power density on {hw.name!r} needs the share of {comp} energy dissipated on the compute "
                    f"die: state meta.thermal_attribution.link_die_fraction (with a source) in the hardware YAML "
                    f"or pass link_die_fraction=")
            fraction = float(link_die_fraction)
            if comp == INTERCONNECT and (network_endpoints_j or network_external_j) and dyn.get(INTERCONNECT):
                local = network_endpoints_j / dyn[INTERCONNECT]
                unassigned = 1 - local
                if network_levels:
                    unassigned = max(unassigned - network_external_j / dyn[INTERCONNECT], 0)
                return local + unassigned * fraction
            return fraction
        return 0.0

    # ---- static power, launch overhead ---------------------------------------------------
    excludes: List[str] = []
    outside_package_idle = float()
    network_idle_per_active_rank = float()
    powered_idle = hw.meta.get("compute_powered_idle_w", {})
    powered_idle_w = math.fsum(powered_idle.values())
    controller_standby = _controller_standby_w(hw)
    def memory_leakage(level):
        watts = level.leakage_w + partial_refresh_w(level)
        if level.kind == "cache" and level.scope == "per_package":
            return watts * math.ceil(n_chips / hw.meta["chips_per_package"]) / n_chips
        return watts

    use_static = "static_power" not in skip_terms
    window_endpoint = hw.system.collective_hierarchy.get("endpoint")
    window_endpoint_tier = window_endpoint.buffer_tier if window_endpoint is not None else None
    active_window_tiers = set(window_memory_words)
    if window_endpoint_words:
        active_window_tiers.add(window_endpoint_tier)
    if window_tables and (pricing_only or rank_relocations or (invariant_energy and
                             any(set(kernel.access) & window_tables.keys() for kernel in kernels))):
        raise EvaluationError("total-window SRAM: this execution mode lacks an exact macro-access ledger")
    pk = hw.package
    tree_rows = charged_members(hw) if clock_distribution == "charged" and use_static else []
    tree_w = sum(row["dynamic_w"] + row["leakage_w"] for row in tree_rows)
    static_w, static_die, static_without_tree, static_missing, leak_total, adapter_idle = _board_static_power(
        hw, wafer, use_static, excludes, coll_be, controller_standby, memory_leakage, tree_rows)
    idle_temperature_missing = (use_static and pk.static_power_w is not None and bool(pk.static_power_w_per_c)
                                and pk.die_temp_c is None)
    network_standby = {}
    network_idle_components = {}
    unpriced_idle = ()
    if network_levels and use_static:
        from vlsr.network_collectives import network_host_standby, network_idle

        idle_die, idle_total, unpriced_idle = network_idle(network_levels, hw.links)
        network_idle_components = idle_die
        for key, watts in idle_die.items():
            static_die[key] = static_die.get(key, 0.0) + watts
        network_standby = network_host_standby(hw, idle_die)
        network_idle_per_active_rank = idle_total * hw.system.chips / n_chips
        outside_package_idle = network_idle_per_active_rank - sum(idle_die.values())
        static_without_tree += network_idle_per_active_rank
        for name in unpriced_idle:
            excludes.append(f"lane leakage of links.{name} (leakage_w_per_lane not stated)")
    static_total = static_without_tree + tree_w
    if use_static and static_missing:
        excludes.append(f"static power of {', '.join(static_missing)} (package.static_power_w / leakage_w not stated)")
        warnings.append(f"energy excludes static power of {', '.join(static_missing)}: package.static_power_w is "
                        f"not stated" + (" and they state no leakage_w" if leak_total else ""))
    # Launch cost per kernel: the largest stated launch_overhead_us of its units (one launch per
    # kernel; a fused group is one kernel). Collectives are kernels on the same device: they pay
    # the largest stated value of any unit.
    stated_launch = ({u.name: u.launch_overhead_us for u in hw.compute if u.launch_overhead_us is not None}
                     if "launch" not in skip_terms else {})
    unstated_launch = sorted({u for k in kernels if k.stack_host_s is None for u in k.units
                              if u not in stated_launch})
    any_launch = max(stated_launch.values(), default=None)
    matrix_units = {u.name for u in hw.compute if u.kind in MATRIX_KINDS}
    path_launch = dict(hw.fusion.launch_overhead_us or {}) if "launch" not in skip_terms else {}
    dispatch_s = hw.meta.get("dispatch", {}).get("host_submit_time") if "launch" not in skip_terms else None
    for k in kernels:
        if dispatch_s is not None:
            k.launch_s = dispatch_s
            continue
        if k.stack_host_s is not None and "launch" not in skip_terms:   # the stack entry's host cost
            k.launch_s = k.stack_host_s
            continue
        if k.pattern in path_launch:              # the software path's own launch cost (FusionSpec)
            k.launch_s = float(path_launch[k.pattern]) * US
            continue
        vals = [stated_launch[u] for u in k.units if u in stated_launch]
        if k.pattern == LIBRARY_GEMM:             # a matrix kernel that widens or scales its own operands is launched as a matrix kernel
            vals = [stated_launch[u] for u in k.units if u in stated_launch and u in matrix_units] or vals
        if k.uses_network and any_launch is not None:
            vals.append(any_launch)
        k.launch_s = max(vals) * US if vals else 0.0
    if "launch" in skip_terms:
        unstated_launch = []
        excludes.append("kernel launch overhead (excluded by the caller: exclude_terms)")
    if unstated_launch:
        excludes.append(f"kernel launch overhead on {', '.join(unstated_launch)} (launch_overhead_us not stated)")
        warnings.append(f"kernel launch/dispatch overhead not modelled on {', '.join(unstated_launch)}: "
                        "launch_overhead_us is not stated")
    launch_s = max((k.launch_s for k in kernels), default=0.0)
    launch_us = {u: stated_launch[u] for u in sorted(stated_launch)}
    # Opt-in: launched kernels per op from the real stack's structure (hardware meta kernel_counts)
    from vlsr import kernel_counts as _kcounts
    _kcounts.apply(hw, wl, kernels)
    _optimizer_launches(hw, wl, kernels)
    # GPU-side floor of each kernel: n_kernels x the largest min_kernel_us of its units
    min_us = {u.name: u.min_kernel_us for u in hw.compute if u.min_kernel_us is not None}
    no_floor = []
    if "min_kernel" in skip_terms:
        excludes.append("minimum kernel time (excluded by the caller: exclude_terms)")
    else:
        for k in kernels:
            vals = [min_us[u] for u in k.units if u in min_us]
            k.min_kernel_s = max(vals) * US * k.n_kernels if vals else 0.0
        no_floor = sorted({u for k in kernels for u in k.units if u not in min_us})
        if no_floor:
            excludes.append(f"minimum kernel time on {', '.join(no_floor)} (min_kernel_us not stated)")
    if "kernel_fixed" in skip_terms:
        excludes.append("fixed kernel time of the software stack (excluded by the caller: exclude_terms)")
    else:
        # Per-kernel ramp (ComputeUnit.kernel_ramp_us), added per launched kernel after the kernel counts.
        ramp_us = {u.name: u.kernel_ramp_us for u in hw.compute if u.kernel_ramp_us is not None}
        if ramp_us:
            for k in kernels:
                vals = [ramp_us[u] for u in k.units if u in ramp_us]
                if vals:
                    k.fixed_s += max(vals) * US * k.n_kernels
    _decode_attention_waves(hw, wl, kernels, skip_terms)
    _gemm_stream_floor(hw, wl, kernels)
    _library_efficiency(hw, wl, kernels)
    _attention_schedule(hw, wl, kernels)
    _kernel_loops(hw, wl, kernels)
    _recurrent_chunk_loop(hw, wl, kernels)
    from vlsr import eager_rate
    eager_rate.apply(hw, wl, kernels)
    if profile is None:
        excludes.append("software stack: one kernel and the compulsory bytes per IR op (no stack profile)")
    if not include_latency:
        excludes.append("memory access completion (include_latency off). Collective startup and flight remain charged"
                        if network_levels else "memory/link access latency (include_latency off)")
    if "staging" in skip_terms:
        excludes.append("staging traffic (excluded by the caller: exclude_terms)")

    # Which thermal check runs, and what power it is given (backends/__init__.py, thermal slot).
    from vlsr.hardware_coverage import PACKAGE_STATIC_RESIDUAL_PATH, unresolved_static_fraction

    missing_energy = {path for kernel in kernels for path in kernel.missing_energy}
    metric_coverage = coverage(hw, missing_energy, include_idle=use_static, link_die_fraction=link_die_fraction,
                               needs_link_attribution=bool(needs_fraction and link_die_fraction is None),
                               network_idle_missing=unpriced_idle)
    th_scope = getattr(th_be, "power_scope", "die")
    missing_limits = sorted(path for path in unpublished if (
        (th_be.name == "w_per_mm2" and path in {"package.area_mm2", "thermal.max_w_per_mm2"}) or
        (th_be.name == "hotspot" and path.startswith("thermal.tj_max_c."))))
    if "thermal" in skip_terms:
        th_reason = "excluded by the caller: exclude_terms"
    else:
        th_reason = _thermal_unchecked_reason(th_be, hw)
    thermal_missing = sorted({*metric_coverage.get("step_energy" if th_scope != "die" else "power_density", ()),
                              *missing_limits})
    residual_static = 0.0
    if generated_heat and use_static and static_w:
        residual_static = static_w - static_die["static:package"]
        residual = (hw.meta.get("thermal_attribution") or {}).get("package_static_residual")
        missing_placement = None
        if unresolved_static_fraction(hw, static_w):
            missing_placement = "package.static_on_die_fraction"
        elif residual_static:
            if not residual:
                missing_placement = PACKAGE_STATIC_RESIDUAL_PATH
            elif not isinstance(residual.get("source"), str) or not residual["source"].strip():
                missing_placement = f"{PACKAGE_STATIC_RESIDUAL_PATH}.source"
            elif not residual.get("destinations"):
                missing_placement = f"{PACKAGE_STATIC_RESIDUAL_PATH}.destinations"
        if missing_placement:
            thermal_missing = sorted({*(thermal_missing or ()), missing_placement})
    if thermal_missing and (th_reason is None or (missing_limits and "thermal" not in skip_terms)):
        th_reason = "missing " + ", ".join(thermal_missing)
    power_delivery = hw.meta.get("fabric", {}).get("power_delivery")
    pdn_grids = hw.meta.get("fabric", {}).get("pdn_grids", {})
    has_supply_grid = power_delivery is not None or bool(pdn_grids)
    grid_unavailable = None
    grid_transport_w = 0.0
    # Board draw outside this call's ledger: the serving reserve and the routed endpoint peak bound.
    outside_transport_w = _board_power_reserve_w + (_grid_transport_bound_w or 0.0)
    if has_supply_grid:
        if th_reason is not None or not generated_heat:
            grid_unavailable = th_reason or "generated package thermal placement is unavailable"
        elif not use_static:
            grid_unavailable = "the supplied die load needs static power for the grid loss calculation"
        elif any(kernel.rank_execution is not None for kernel in kernels):
            grid_unavailable = "rank-relocated execution needs rank-local loads before grid loss can be squared"
        elif (hw.meta.get("_power_delivery_unplaced_transport")
              or pipeline_records and _grid_transport_bound_w is None):
            from vlsr.power_delivery import JOINT_TRANSPORT_GAP

            grid_unavailable = JOINT_TRANSPORT_GAP
        elif _board_power_reserve_w or _grid_transport_bound_w:
            # Transport outside this call's placed map draws on unknown supplied dies. Every grid
            # carries the whole serving reserve and routed endpoint bound on each rank.
            grid_transport_w = outside_transport_w
        elif network_levels:
            network_loads = rank_wire + rank_endpoint
            mean = math.fsum(network_loads.values()) / n_chips
            if max(network_loads.values(), default=float()) > mean + math.ulp(mean):
                grid_unavailable = "uneven package-network traffic needs rank-local loads before grid loss can be squared"
        if grid_unavailable is not None:
            th_reason = grid_unavailable
            for metric in ("step_energy", "board_power", "power_density"):
                metric_coverage.setdefault(metric, []).append(f"hardware.power_delivery: {grid_unavailable}")
    thermal_wanted = th_reason is None
    window_points = {}
    if active_window_tiers and (
        thermal_wanted or has_supply_grid or pipeline_records
        or (hw.package.power_limit_w is not None and "power_limit" not in skip_terms)
    ):
        raise EvaluationError("total-window SRAM: thermal, supply, pipeline and power-limit calculations "
                              "require a time-resolved macro load ledger")
    if active_window_tiers:
        from vlsr.thermal_characterization import point_at

        window_points = {name: point_at(window_tables[name], window_tables[name]["reference_c"])
                         for name in sorted(active_window_tiers)}
    full_window_idle_w = (math.fsum(memory_leakage(_level(hw, name)) for name in window_points)
                          if use_static else 0.0)

    def sram_standby_j(elapsed: float, rank: int | None = None) -> float:
        if not use_static:
            return 0.0
        parts = []
        for name, point in window_points.items():
            words = window_memory_words[name]
            if name == window_endpoint_tier and rank is not None:
                words += window_endpoint_words[rank]
            parts.append(memory_leakage(_level(hw, name)) * elapsed
                         - words * point["window_ns"] * NS * point["leakage_w"])
        return math.fsum(parts)

    def peak_network_and_sram_j(elapsed: float, wire_share: float) -> float:
        ranks = rank_wire.keys() | rank_endpoint.keys() | window_endpoint_words.keys()
        rank_energy = (rank_endpoint[r] + rank_wire[r] * wire_share + sram_standby_j(elapsed, r) for r in ranks)
        peak = max(rank_energy, default=0.0)
        return max(peak, sram_standby_j(elapsed)) if len(ranks) < n_chips else peak
    generated_thermal = None
    if hw.thermal.transient is not None and "thermal" not in skip_terms:
        from vlsr.thermal_transient import settings as transient_settings

        transient_settings(hw.thermal.transient)
        if not generated_heat or wafer is not None or not hw.meta.get("fabric"):
            raise EvaluationError("thermal.transient: requires a generated rectangular HotSpot fabric package")
        if (rank_relocations or network_levels or control_model is not None
                and (control_model.style != "static_schedule" or control_model.load is not None)):
            raise EvaluationError("thermal.transient: the schedule needs per-rank placement and timed dispatch traces")
    if thermal_wanted and generated_heat:
        from vlsr.thermal import PackageThermal, select_operating_point
        from vlsr.thermal_leakage import POWER_ACCOUNTING_TOL

        from vlsr.thermal_wafer import WaferThermal

        thermal_type = WaferThermal if wafer is not None else PackageThermal
        generated_thermal = thermal_type(hw, active_ranks=n_chips, link_die_fraction=link_die_fraction,
                                         workdir=th_be.workdir)
        if wafer is None:
            generated_thermal.budget = _thermal_budget
            generated_thermal.grid_transport_w = grid_transport_w
    # Off-stack link energy needs link_die_fraction only when an on-die power check needs it.
    attribute_links = link_die_fraction is not None or (thermal_wanted and th_scope == "die")
    clock_power = _unit_clock_power(hw)
    die_dyn = {c: v * on_die_share(c) for c, v in {**clock_power, **dyn}.items()
               if (attribute_links or c not in needs_fraction) and (v > 0 or c in clock_power)}
    e_die_dyn = sum(die_dyn.values())
    static_on_die = sum(static_die.values())

    # host cost of one synchronisation (stack entries with `sync`)
    sync_s = profile.sync_us * US if profile is not None and profile.sync_us is not None else None
    # kernels the stack launches per step outside the IR (StackProfile.step_kernels), issued first
    step_pre: Optional[Tuple[int, float, float]] = None
    if profile is not None and profile.step_kernels and not {"launch", "kernel_fixed"} <= skip_terms:
        host_k = (profile.step_host_us * US if profile.step_host_us is not None
                  else max((k.launch_s for k in kernels), default=float()))
        step_pre = (profile.step_kernels, host_k if "launch" not in skip_terms else float(),
                    profile.step_kernel_us * US if "kernel_fixed" not in skip_terms else float())
    elif profile is None and (fw := (hw.meta or {}).get("framework_kernels")) and "kernel_fixed" not in skip_terms:
        # A GPU preset's serving framework launches kernels every step that have no IR op (runner bookkeeping,
        # library split-K reduces, copies): hardware meta framework_kernels {kernels_per_step, kernel_us, source}.
        step_pre = (int(fw["kernels_per_step"]),
                    max((k.launch_s for k in kernels), default=float()) if "launch" not in skip_terms else float(),
                    float(fw["kernel_us"]) * US)
    n_syncs = sum(k.syncs for k in kernels) if launch_mode == "eager" and "launch" not in skip_terms else 0
    # Per-kernel clock caps (package.power_limit_scope kernel): kernel i runs at min(f, cap_i).
    k_caps: Optional[Sequence[float]] = clocks.kernel_caps if clocks is not None else None

    def k_factor(i: int, f_: float) -> float:
        return f_ if k_caps is None else min(f_, k_caps[i])

    handoff_edges = tensor_edges(wl, kernels) if not range_metrics or visibility is not None else ()
    visibility_schedule = (handoff_edges, visibility[0]) if visibility is not None and include_latency else None
    if _fixed_plan is not None and not replaying:
        _fixed_plan.plan.kernels = tuple(kernels)
        _fixed_plan.plan.floor_inputs = tuple(floor_inputs)
        _fixed_plan.capture("prepared workspace", (mapper_workspace, scratch))

    if pricing_only and cache is not None and cache.supports_memory(mem_be):
        pricing_kernels = []
        for k in kernels:
            components = [cache.memory(hw, tier, paths=include_latency) for tier in k.access]
            footprint = tuple(signature for signature, _ in components)
            varying = any(flag for _, flag in components) or varies(
                k.net_s, k.wafer_s, *k.comp_cycles_s.values(), *k.comp_only_s.values(),
                *(value["seconds"] for value in k.operand_ingress.values()),
                *k.mapped_vector_phases_s.values(), *k.mapped_post_array_s.values(),
                *(rate for rate, _, _ in k.banked_link_payloads.values()),
                *(phase.array_s for phase in k.mapped_boundaries))
            pricing_kernels.append((footprint, varying, kernel_signature(cache, k)))
    else:
        pricing_kernels = None

    # Operating-point pricing and the clock-handoff arms reprice built kernels at other clocks.
    # Placed branch service is clock independent and keyed by the kernel's own records.
    placed_memo = {}

    def price_kernel(i, f, f_off):
        k, clock = kernels[i], k_factor(i, f)
        if pricing_kernels is None:
            return _kernel_terms(hw, k, clock, overlap, mem_be, f_off, diagnostics=not pricing_only,
                                 placed_memo=placed_memo)
        footprint, varying, signature = pricing_kernels[i]
        key = ("kernel", cache.identity(_fixed_plan.plan), footprint, signature, overlap,
               numeric(clock), numeric(f_off))
        return cache.get(key, lambda: _kernel_terms(hw, k, clock, overlap, mem_be, f_off, diagnostics=False,
                                                    placed_memo=placed_memo),
                         varying=varying or varies(clock, f_off))

    serial = (pricing_only and cache is not None and visibility_schedule is None
              and _serial_without_launch(hw, kernels, comm_overlap, sync_s, step_pre))

    def reserved_resource_times(rows):
        if reserve_shared_ports or include_latency:
            return rows
        if hw.meta.get("_clock_bridges"):
            filtered = []
            for row in rows:
                # Crossings into one memory are sized per consumer, not divided among
                # consumers, so kernels that stream a shared memory hold its port:
                # concurrent streams together stay within the memory's own rate.
                terms = {key: value for key, value in row.items() if key.startswith((COMPONENT_PREFIX, "memory:"))}
                if isinstance(row, _ClockTerms):
                    terms = _ClockTerms(terms, row.clock_reservations, row.transfer_service)
                filtered.append(terms)
            return filtered
        return None

    def schedule_priced(durs, all_terms, *, with_launch=True, finish_times=None):
        reserve_ports = reserve_shared_ports or include_latency or cache_accounting is not None
        from vlsr import kernel_concurrency as _kc0
        _rt = all_terms if reserve_ports or layouts else reserved_resource_times(all_terms)
        if _kc0.active() and _kc0._STATE.get("shared_bandwidth") in ("floor", "none"):
            _rt = None     # no whole-interval port holds (the address-layout path would otherwise hold every shared port)
        # Opt-in (a step that states network_shares_memory): a transfer beside a kernel shares its memory port instead of excluding it.
        _shares = comm_overlap and wl.meta.get("network_shares_memory", False)
        if _shares and _rt is not None:
            _rt = [{} if k.uses_network and not k.units else row for k, row in zip(kernels, _rt)]
        span_, starts_ = _schedule(hw, kernels, durs, comm_overlap, with_launch, launch_mode, sync_s, step_pre,
                                   resource_times=_rt,
                                   commands=None, visibility=visibility_schedule, serial=serial,
                                   region_capacity=capacity_by_region, finish_times=finish_times)
        from vlsr import kernel_concurrency as _kc
        if _shares:                # and the step is never shorter than what each shared port has to move
            span_ = max(span_, *_kc.shared_floor(all_terms, [f"memory:{m.name}" for m in hw.memory if m.scope != "per_unit"]).values(), 0.0)
        if _kc.active():
            shared_names = [f"memory:{m.name}" for m in hw.memory if m.scope != "per_unit"]
            floors = _kc.shared_floor(all_terms, shared_names)
            busiest = max(floors.items(), key=lambda kv: kv[1]) if floors else (None, 0.0)
            _kc.LAST.update(dict(schedule_span_s=span_, serial_sum_s=sum(durs), shared_floor=busiest,
                                 shared_totals=floors, mode=_kc._STATE.get("shared_bandwidth")))
            if _kc._STATE.get("shared_bandwidth") == "floor" and busiest[1] > span_:
                span_ = busiest[1]
        return span_, starts_

    # Opt-in cross-kernel weight prefetch (vlsr.weight_prefetch): source-path time of HBM-bound
    # kernels hidden under the idle source path of earlier kernels, staged through on-die SRAM.
    from vlsr.weight_prefetch import PrefetchConfig, WeightPrefetch
    prefetch_cfg = PrefetchConfig.parse(weight_prefetch)
    prefetcher = None
    if prefetch_cfg is not None:
        free_bytes = {m.name: level_capacity(hw, m) - (peer_bytes.get(m.name, 0.0) + used.get(m.name, 0.0)
                                                      + staging.get(m.name, 0.0) + scratch.get(m.name, 0.0))
                      for m in hw.memory}
        prefetcher = WeightPrefetch(hw, wl, kernels, prefetch_cfg, free_bytes=free_bytes, level=_level,
                                    link_path=link_path)

    def run_at(f: float, f_off: Optional[float] = None, finish_times=None):
        durs, all_terms, bounds = [], [], []
        with transfer_pricing_scope():
            for i in range(len(kernels)):
                t, terms, b = price_kernel(i, f, f_off)
                durs.append(t)
                all_terms.append(terms)
                bounds.append(b)
        from vlsr import kernel_concurrency as _kcd
        if getattr(_kcd, "_STATE_DISPATCH", 0.0):
            d_s = _kcd._STATE_DISPATCH * 1e-6
            durs = [d + d_s for d in durs]
            all_terms = [type(t)({**t, "dispatch": d_s}) if not hasattr(t, "clock_reservations") else t for t in all_terms]
        from vlsr import op_fixed_cost as _ofc
        if _ofc.active():
            add = [_ofc.seconds(t, f) for t in all_terms]
            durs = [d + a for d, a in zip(durs, add)]
            all_terms = [type(t)({**t, "op_fixed": a}) if not hasattr(t, "clock_reservations") else t
                         for t, a in zip(all_terms, add)]
        if prefetcher is not None:
            durs, all_terms = prefetcher.apply(durs, all_terms, bounds, dyn)
        span, starts = schedule_priced(durs, all_terms, finish_times=finish_times)
        return span, durs, all_terms, bounds, starts

    f = clocks.clock if clocks is not None else 1.0
    # Price all placed standby switching at the rate of its installed clocks.
    bridge_by_static_term = {f"static:{component}": bridge for component, bridge in bridge_hosts.items()}
    controller_clock_w = {f"static:link:{link}": watts
                          for link, watts in hw.meta.get("controller_clock_power_w", {}).items()
                          if f"static:link:{link}" in static_die}
    clock_member_by_static_term = {
        **{key: key.removeprefix("static:") for key in controller_clock_w},
        **{f"static:clock_tree:{row['member']}": row["member"] for row in tree_rows},
    }
    enabled_clock_w = {
        **{key: bridge.idle_clock_w for key, bridge in bridge_by_static_term.items() if bridge.idle_clock_w},
        **controller_clock_w,
        **{f"static:clock_tree:{row['member']}": row["dynamic_w"] for row in tree_rows},
    } if use_static else {}
    enabled_clock_w.update({f"static:clock:{unit}": watts for unit, watts in powered_idle.items()})
    # The shared compute domain scales separately from external device and link clocks.
    clock_off = clocks.off_core if clocks is not None else (1.0 if clock_power or enabled_clock_w else None)

    def power_clock_factor(term, factor, memory_factor):
        if term in bridge_by_static_term:
            return bridge_clock_factor(hw, bridge_by_static_term[term], factor, memory_factor)
        if member := clock_member_by_static_term.get(term):
            return factor if clock_side(hw, member, "memory") == "logic" else memory_factor
        return factor

    def clock_power_change(factor):
        memory_factor = factor if clock_off is None else clock_off
        if factor == memory_factor == UNCHANGED_RATE:
            return {}
        return {key: (power_clock_factor(key, factor, memory_factor) - UNCHANGED_RATE) * watts
                for key, watts in enabled_clock_w.items()}

    span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
    if include_latency and hw.meta.get("nominal_operation_timing"):
        from vlsr.fixed_operation_time import with_entry_refresh

        timed = with_entry_refresh(hw, kernels, span, _fixed_plan)
        if timed is not kernels:
            kernels = timed
            pricing_kernels = None
            span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
    # Crossings are installed hardware: mapped sizing reads the kernels at the nominal clock.
    nominal_clocks = f, k_caps
    record_nominal_terms([k.name for k in kernels], all_terms)
    if span <= 0:
        raise EvaluationError(f"workload {wl.name!r} takes zero time on {hw.name!r} (no work?)")

    area = hw.package.area_mm2
    static_nodes = {}
    if generated_thermal is not None:
        stack_static = {}
        if use_static and static_w is not None:
            stack_static[f"static:{PACKAGE_STATIC}"] = static_die["static:package"]
            if residual_static := static_w - stack_static[f"static:{PACKAGE_STATIC}"]:
                stack_static["static:package_static_residual"] = residual_static
        elif use_static:
            stack_static.update({f"static:compute:{u.name}": u.leakage_w for u in hw.compute if u.leakage_w})
            stack_static.update({f"static:memory:{m.name}": watts for m in hw.memory if (watts := memory_leakage(m))})
            stack_static.update({f"static:memory_controller:{name}": watts for name, watts in controller_standby.items()})
        stack_static.update({f"static:clock:{name}": watts for name, watts in powered_idle.items()})
        for key, value in static_die.items():
            if key.startswith(("static:link:", "static:collective:", "static:serving_adapter:")) or key == "static:interconnect":
                watts = value - network_idle_components.get(key, 0.0)
                if watts:
                    stack_static[key] = watts
        stack_static.update({f"static:host:{name}": watts for name, watts in network_standby.items()})
        stack_static.update({f"static:clock_tree:{row['member']}": row["dynamic_w"] + row["leakage_w"]
                             for row in tree_rows})
        if use_static:
            # Clock-domain handoffs stand by on the die that hosts them, including memory base dies.
            stack_static.update({f"static:{component}": bridge.leakage_w + bridge.idle_clock_w
                                 for component, bridge in bridge_hosts.items()})
        if outside_package_idle:
            # The network code already normalizes all external and inactive-network
            # standby to active ranks. Do not replicate it on installed idle peers.
            stack_static["remote:network_standby"] = outside_package_idle
        if not math.isclose(math.fsum(stack_static.values()), static_total, rel_tol=POWER_ACCOUNTING_TOL, abs_tol=POWER_ACCOUNTING_TOL):
            raise EvaluationError("thermal.power: installed static power does not reconcile with the energy ledger")
        dyn_name = {c: c for c in {**clock_power, **dyn}}
        static_map = stack_static
    elif th_scope == "stack":
        # Whole power per unit, level, link or physical die, placed by the backend.
        stack_static: Dict[str | DiePowerSource, float] = {}
        if use_static and static_w is not None:
            stack_static[PACKAGE_STATIC] = float(static_w)
        elif use_static:
            for nm, w in [(u.name, u.leakage_w) for u in hw.compute] + [(m.name, memory_leakage(m)) for m in hw.memory]:
                if w:
                    stack_static[nm] = stack_static.get(nm, 0.0) + w
            for key, w in static_die.items():           # lane leakage of links, by link name
                if key.startswith("static:link:"):
                    nm = key[len("static:link:"):]
                    stack_static[nm] = stack_static.get(nm, 0.0) + w
                    static_nodes[key] = nm
                elif key == "static:interconnect":      # the chip-to-chip lanes, placed as the interconnect is
                    stack_static[INTERCONNECT] = stack_static.get(INTERCONNECT, 0.0) + w
        for name, watts in powered_idle.items():
            stack_static[name] = stack_static.get(name, 0.0) + watts
            static_nodes[f"static:clock:{name}"] = name
        die_power_source = getattr(th_be, "die_power_source", str)
        for name, watts in network_standby.items():
            host = die_power_source(name)
            stack_static[host] = stack_static.get(host, 0.0) + watts
        network_levels_by_name = hw.meta.get("package_network", fabric).get("network_levels", {})
        placed_collectives = {
            name: static_die[f"static:collective:{name}"] for name in fabric.get("networks", {})
            if name not in network_levels_by_name and static_die.get(f"static:collective:{name}")
        }
        if placed_collectives or adapter_idle:
            # Explicit stack regions can place the standby of logic ports.
            keys = (set(th_be.stack(hw)[0].power_keys())
                    if thermal_wanted and th_be.name == "hotspot" else set())
            host = hw.compute[0].name
            node = INTERCONNECT if INTERCONNECT in keys else host
            stack_static[node] = stack_static.get(node, 0.0) + sum(placed_collectives.values())
            for name, watts in adapter_idle.items():
                port = f"serving/{name}"
                node = port if port in keys or port in (hw.meta.get("thermal_attribution") or {}).get("power_keys", {}) else host
                stack_static[node] = stack_static.get(node, 0.0) + watts
        if use_static and static_w is None:
            for name, power in controller_standby.items():
                host = controller_thermal_key(name)
                stack_static[host] = stack_static.get(host, 0.0) + power
        def bridge_thermal_node(bridge):
            # The stacked backend resolves compute and memory names to its
            # die regions. Use a component physically attached to each host.
            topology = hw.meta.get("fabric", {}).get("memory", {})
            if bridge.on_logic_die:
                return hw.compute[0].name
            if bridge.host == "external":
                return None
            return next((name for name, record in topology.items() if record["host"] == bridge.host), None)

        if use_static:
            for component, bridge in bridge_hosts.items():
                host = bridge_thermal_node(bridge)
                if host is not None:
                    stack_static[host] = stack_static.get(host, 0.0) + bridge.leakage_w + bridge.idle_clock_w
                    static_nodes[f"static:{component}"] = host
        for row in tree_rows:
            # Each member's tree power heats the member it clocks.
            stack_static[row["node"]] = stack_static.get(row["node"], 0.0) + row["dynamic_w"] + row["leakage_w"]
            static_nodes[f"static:clock_tree:{row['member']}"] = row["node"]
        dyn_name: Dict[str, str] = {}
        for c in {**clock_power, **dyn}:
            if c in bridge_hosts:
                continue
            if c.startswith("memory_controller:"):
                dyn_name[c] = controller_thermal_key(c.partition(":")[2])
                continue
            nm = c.partition(":")[2] if ":" in c else c
            if nm in (name for key, name in dyn_name.items() if not key.startswith("memory_controller:")):
                raise EvaluationError(f"thermal model {th_be.name}: two components are named {nm!r} on {hw.name!r} "
                                      f"(power is keyed by name); rename one")
            dyn_name[c] = nm
        static_map = stack_static
    else:
        static_map = dict(static_die)

    def screen_static_at_clock(factor):
        power = dict(static_map)
        for key, delta in clock_power_change(factor).items():
            node = static_nodes.get(key) if th_scope == "stack" else key
            if node in power:
                power[node] += delta
        return power

    unit_by_name = {u.name: u for u in hw.compute}

    level_rail = {m.name: unit_by_name[m.energy_follows_clock] for m in hw.memory
                  if m.energy_follows_clock and m.name not in window_tables}

    def e_scale(c: str, f_: float) -> float:
        """Dynamic energy of component c at clock factor f_: compute units on their V-f curve, and
        memory levels on the curve of the unit whose rail they share (energy_follows_clock)."""
        kind, _, name = c.partition(":")
        u = unit_by_name.get(name) if kind == "compute" else level_rail.get(name) if kind == "memory" else None
        return vf_energy_scale(u, f_) if u is not None else 1.0

    def dyn_at(f_: float, elapsed: float) -> Dict[str, float]:
        """Activity energy plus the clocked inventory over the elapsed step."""
        if k_caps is None:
            out = {c: v * e_scale(c, f_) for c, v in dyn.items()}
        else:
            out = {}
            for i, k in enumerate(kernels):
                for c, v in k.energy.items():
                    out[c] = out.get(c, 0.0) + v * e_scale(c, k_factor(i, f_))
        for component, nominal_power in clock_power.items():
            out[component] = out.get(component, 0.0) + nominal_power * f_ * elapsed
        return out

    def step_clock_w(f_: float) -> Dict[str, float]:
        # Installed clocks draw power throughout the pipeline interval, regardless of its duration.
        watts = {f"clock:{component.partition(':')[2]}": nominal_power * f_
                 for component, nominal_power in clock_power.items()}
        for unit, nominal_power in powered_idle.items():
            key = f"clock:{unit}"
            watts[key] = watts.get(key, 0.0) + nominal_power * f_
        return watts

    def step_energy(f_: float, elapsed: float) -> Dict[str, float]:
        return {**dyn_at(f_, 0.0), **{name: watts * elapsed for name, watts in step_clock_w(f_).items()}}

    def rank_upper_energy(f_: float, elapsed: float) -> Dict[str, float]:
        energy = dyn_at(f_, elapsed)
        if rank_relocations:
            for i, kernel in enumerate(kernels):
                if kernel.rank_execution is None:
                    continue
                for component, joules in kernel.energy.items():
                    energy[component] += (n_chips - 1) * joules * e_scale(component, k_factor(i, f_))
        return energy

    def die_at(f_: float, elapsed: float) -> Dict[str, float]:
        d_ = rank_upper_energy(f_, elapsed)
        result = {c: d_[c] * on_die_share(c) for c in die_dyn}
        if network_levels and (rank_wire or rank_endpoint):
            result[INTERCONNECT] = max(rank_endpoint[rank] + rank_wire[rank] * float(link_die_fraction or 0)
                                       for rank in rank_wire.keys() | rank_endpoint.keys())
        return result

    branch_heat = defaultdict(float)
    dram_heat = defaultdict(float)
    stitch_heat = defaultdict(float)
    rank_network_energy = rank_wire + rank_endpoint
    average_network_heat = math.fsum(rank_network_energy.values()) / n_chips
    peak_network_heat = max(rank_network_energy.values(), default=float())
    if generated_thermal is not None:
        if network_levels:
            # The package placement and step ledger group the same charges differently.
            # Sum the original kernel charges before comparing their roundoff-scale difference.
            priced_network_heat = math.fsum(kernel.energy.get(INTERCONNECT, float()) for kernel in kernels)
        for i, kernel in enumerate(kernels):
            for terminal, joules in kernel.placed_energy_by_endpoint.items():
                branch_heat[terminal] += joules
            # Per kernel: each kernel's DRAM joules scale on that kernel's own clock, as in dyn_at.
            for (term, destination), joules in kernel.thermal_dram_j.items():
                dram_heat[i, term, destination] += joules
            if wafer is not None:
                from vlsr.wafer import _node

                for transfer in kernel.wafer_transfers:
                    for (left, right), (payload, _) in transfer.edge_usage.items():
                        stitch_heat[f"stitch:{_node(left)}:{_node(right)}"] += payload * wafer.energy_j_per_byte

    def bank_energy(name, access):
        level = _level(hw, name)
        (_, dq), = memory_access_directions(level, (access,), for_energy=True)
        return _level_access_energy_pj(mem_be, level, access, None, dq_bytes=dq) or 0.0

    activity_shares = []

    def activity_placement():
        """Each operation's compute and SRAM joules as fractions over the array slots and banks it used."""
        if activity_shares or generated_thermal is None or wafer is not None:
            return activity_shares
        from vlsr.thermal_transient import activity_weights

        for i, kernel in enumerate(kernels):
            for term, weights in activity_weights(generated_thermal, kernel, bank_energy):
                total = math.fsum(weights.values())
                # Joules already routed to DRAM instances leave the remainder for the banks.
                routed = math.fsum(j for (t, _), j in kernel.thermal_dram_j.items() if t == term)
                activity_shares.append((i, term, kernel.energy[term] - routed,
                                        {key: weight / total for key, weight in weights.items()}))
        activity_shares.append(None)
        return activity_shares

    def power_by_unit(s_: float, f_: float) -> Dict[str | DiePowerSource, float]:
        if th_scope == "stack":
            out = static_at_clock(f_) if generated_thermal is not None else screen_static_at_clock(f_)
            if generated_thermal is None:
                dynamic = rank_upper_energy(f_, s_)
            elif isinstance(generated_thermal, PackageThermal):
                # Keep small placed work separate from the much larger continuous clock charge.
                dynamic = dyn_at(f_, 0.0)
            else:
                dynamic = dyn_at(f_, s_)
            if generated_thermal is not None and network_levels:
                dynamic.pop(INTERCONNECT, None)
                remote = priced_network_heat - average_network_heat
                if remote < -math.ulp(priced_network_heat) * n_chips:
                    raise EvaluationError("thermal.power: package network energy exceeds its priced total")
                out["collective:package_network"] = average_network_heat / s_
                out["remote:network_dynamic"] = max(remote, float()) / s_
            for (link, host, port), value in branch_heat.items():
                endpoint = generated_thermal.endpoint(host, port)
                term = f"link:{link}"
                dynamic[term] -= value
                out[endpoint] = out.get(endpoint, 0.0) + value / s_
            for (i, term, destination), joules in dram_heat.items():
                moved = joules * e_scale(term, k_factor(i, f_))
                dynamic[term] -= moved
                out[destination] = out.get(destination, 0.0) + moved / s_
            for row in activity_placement():
                if row is None:
                    continue
                i, term, joules, shares = row
                moved = joules * e_scale(term, k_factor(i, f_))
                if moved <= 0 or term not in dynamic:
                    continue
                dynamic[term] -= moved
                for destination, share in shares.items():
                    out[destination] = out.get(destination, 0.0) + moved * share / s_
            for destination, joules in stitch_heat.items():
                dynamic[f"link:{wafer.name}"] -= joules
                out[destination] = joules / s_
            for c, v in dynamic.items():
                if v > 0 and (c != "link:wafer_stitch" or v > 1e-12 * dyn.get(c, 0)):
                    local = die_at(f_, s_).get(c, float()) if generated_thermal is None and network_levels and c == INTERCONNECT else v
                    # The generated package places handoff heat on its host die by component name.
                    name = (bridge_thermal_node(bridge_hosts[c]) if generated_thermal is None and c in bridge_hosts
                            else dyn_name[c])
                    if name is not None:
                        out[name] = out.get(name, 0.0) + local / s_
                elif v < 0 and abs(v) > 1e-12 * dyn.get(c, 0):
                    raise EvaluationError(f"thermal.power.{c}: placed branch heat exceeds the link energy ledger")
            return out
        return {**{c: v / s_ for c, v in die_at(f_, s_).items()}, **screen_static_at_clock(f_)}

    def within(s_: float, f_: float) -> bool:
        return th_be.limit(hw, power_by_unit(s_, f_)) >= 1.0 - _REL_TOL

    feasible = True
    infeasibility_reasons: List[str] = []

    def infeasible(reason: str) -> None:
        nonlocal feasible
        feasible = False
        if reason not in infeasibility_reasons:
            infeasibility_reasons.append(reason)
            warnings.append(reason)

    for (name, factor), (achieved, required) in miller_clock_limits.items():
        infeasible(f"links.{name}: Miller factor {factor:g} closes at {achieved:g} Gb/s per lane "
                   f"against the installed {required:g} Gb/s per lane")

    # ---- board power limit: the compute clock (and SM-local memories) drop until power fits;
    # HBM, L2 and links keep their clocks. Energy per op follows the units' V-f curves.
    clock_by: List[str] = []
    power_limit = hw.package.power_limit_w
    unchecked_cap = None
    static_board = static_total - outside_package_idle + _board_power_reserve_w

    def board_static_at_clock(factor):
        return static_board + math.fsum(clock_power_change(factor).values())

    if "power_limit" in skip_terms:
        excludes.append("board power limit (excluded by the caller: exclude_terms)")
        power_limit = None
    elif BOARD_LIMIT in unpublished:
        unchecked_cap = {"status": "unchecked", "field": BOARD_LIMIT, "limit_w_per_rank": None,
                         "missing": [BOARD_LIMIT]}
        excludes.append(f"board power limit unchecked: missing {BOARD_LIMIT}")
    elif power_limit is None:
        excludes.append("board power limit (package.power_limit_w not stated)")
    elif metric_coverage.get("board_power"):
        missing = metric_coverage["board_power"]
        unchecked_cap = unchecked_board_cap(hw.package, missing)
        excludes.append("board power limit unchecked: missing " + ", ".join(missing))
        power_limit = None

    def board_power(f_: float, s_: float) -> float:
        energy = rank_upper_energy(f_, s_)
        board_static_w = board_static_at_clock(f_) - full_window_idle_w
        if network_levels:
            network_and_idle = peak_network_and_sram_j(s_, 1.0)
            other_energy = math.fsum(j for component, j in energy.items() if component != INTERCONNECT)
        else:
            network_and_idle = sram_standby_j(s_)
            other_energy = math.fsum(energy.values())
        return (other_energy + network_and_idle) / s_ + board_static_w

    # Sustained clock of a power-limited kernel (ComputeUnit.power_limited_freq_ghz): the
    # two-state alternative to solving the limit on the V-f curve, when every busy unit states it.
    def sustained(units: Iterable[str]) -> Optional[float]:
        us = [unit_by_name[u] for u in units if u in unit_by_name]
        if not us or any(u.power_limited_freq_ghz is None for u in us):
            return None
        return min(u.power_limited_freq_ghz / u.freq_ghz for u in us)

    direct_units = {unit.name for unit in hw.compute if unit.direct_rate}

    def require_clock_model(field, active):
        if direct_units.intersection(active):
            raise EvaluationError(f"hardware.{field}: the declared limit is exceeded at the nominal service rate; "
                                  "provide clocked compute to model a reduction")

    limit_scope = hw.package.power_limit_scope or "step"
    # the lowest clock factor the busy compute units can run at (their vf_curve's lowest point)
    vf_floors = [min(fq for fq, _ in u.vf_curve) / u.freq_ghz for u in hw.compute
                 if u.vf_curve and dyn.get(f"compute:{u.name}", float()) > 0]
    f_floor = max(vf_floors) if vf_floors else None

    def kernel_board_power(i, factor, installed_factor, duration):
        if duration <= 0:
            return 0.0
        kernel = kernels[i]
        joules = sum(value * e_scale(term, factor) for term, value in kernel.energy.items()
                     if term != INTERCONNECT or not network_levels)
        if network_levels:
            wire = rank_wire_by_kernel.get(kernel.ops[0], Counter())
            endpoint = rank_endpoint_by_kernel.get(kernel.ops[0], Counter())
            joules += max((wire[rank] + endpoint[rank] for rank in wire.keys() | endpoint.keys()), default=float())
        if kernel.rank_execution is not None:
            joules *= n_chips
        return joules / duration + board_static_at_clock(installed_factor) + sum(clock_power.values()) * installed_factor

    def board_demand(factor, elapsed, durations):
        if limit_scope != "kernel":
            return board_power(factor, elapsed)
        return maximum((kernel_board_power(i, k_factor(i, factor), factor, duration)
                        for i, duration in enumerate(durations) if duration > 0),
                       default=board_static_at_clock(factor) + sum(clock_power.values()) * factor)

    if generated_thermal is not None:
        pass  # Check the electrical cap at solved leakage in the coupled evaluation below.
    elif clocks is not None:
        if power_limit is not None:
            observed = board_demand(f, span, durs)
            if observed > power_limit * (1 + _REL_TOL):
                infeasible(f"fixed clocks require {observed:.4g} W against the {power_limit:g} W board limit")
    elif power_limit is not None and (board_static_at_clock(0) > power_limit or
                                      (board_static_at_clock(0) == power_limit and any(dyn.values()))):
        load = "static power and serving transport reserve" if _board_power_reserve_w else "static power"
        infeasible(f"{load} is {board_static_at_clock(0):.4g} W against a {power_limit:g} W board limit; "
                   "no power remains for dynamic activity")
    elif power_limit is not None and limit_scope == "kernel" and not (
            clock_power or any(clock_power_change(0.0).values())):
        # Each kernel's own board power (static + its dynamic energy / its duration) against the
        # limit; an over-limit kernel runs at its units' sustained clock, else the clock that fits.
        caps: List[float] = []
        over = 0
        for i, k in enumerate(kernels):
            def p_k(f_: float) -> float:
                t_ = _kernel_terms(hw, k, f_, overlap, mem_be, f, diagnostics=not pricing_only)[0]
                return kernel_board_power(i, f_, f, t_)

            cap = f
            if durs[i] > 0 and p_k(f) > power_limit * (1 + _REL_TOL):
                require_clock_model("package.power_limit_w", k.units)
                over += 1
                cap = sustained(u for u in k.units if f"compute:{u}" in k.energy) or 0.0
                if cap <= 0 or p_k(cap) > power_limit * (1 + _REL_TOL):
                    unsupported("per-kernel board-power clock solve")
                    lo, hi = 0.0, cap or f
                    for _ in range(_BISECT_ITERS):
                        mid = 0.5 * (lo + hi)
                        if mid <= 0:
                            break
                        if p_k(mid) <= power_limit * (1 + _REL_TOL):
                            lo = mid
                        else:
                            hi = mid
                    cap = lo
                # the clock cannot go below the units' lowest V-f point: there the kernel runs over the limit
                floors = [min(fq for fq, _ in u.vf_curve) / u.freq_ghz for u in hw.compute
                          if u.name in k.units and u.vf_curve]
                f_min = max(floors) if floors else None
                if f_min is not None and cap < f_min:
                    cap = f_min
                    infeasible(f"kernel {k.name!r} requires {p_k(f_min):.4g} W at its lowest clock "
                               f"(x{f_min:.4f}) against a {power_limit:g} W board limit")
                elif cap <= 0:              # no V-f curve to floor at: keep the clock, flag it
                    cap = f
                    infeasible(f"no modeled clock meets the {power_limit:g} W board limit for kernel {k.name!r}; "
                               f"nominal power is {p_k(f):.4g} W")
            caps.append(cap)
        if over:
            clock_off = f                 # memories and links stay at their nominal clocks
            k_caps = caps
            span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
            clock_by.append("power limit (per kernel)")
            lowest = min(caps)
            warnings.append(f"{over} of {len(kernels)} kernels exceed the {power_limit:g} W board limit at the "
                            f"nominal clock: their compute clock is lowered (lowest x{lowest:.4f})")
    elif power_limit is not None and (p_nominal := board_demand(f, span, durs)) > power_limit * (1 + _REL_TOL):
        # Installed clock power applies across the shared domain. A kernel-scoped cap selects a shared
        # clock at which each kernel satisfies its own cap.
        require_clock_model("package.power_limit_w", (unit for k in kernels for unit in k.units))
        clock_off = f                     # memories and links stay at their nominal clocks

        def demand_at_clock(factor):
            seconds, durations, *_ = run_at(factor, f_off=clock_off)
            return board_demand(factor, seconds, durations)

        two_state = sustained(c.split(":", 1)[1] for c in dyn if c.startswith("compute:") and dyn[c] > 0)
        if two_state is not None and demand_at_clock(two_state) <= power_limit * (1 + _REL_TOL):
            f = two_state
            span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
            clock_by.append("power limit")
            warnings.append(f"board power {p_nominal:.4g} W at the nominal clock exceeds the {power_limit:g} W "
                            f"limit: compute clock at the sustained power-limited clock (x{f:.4f})")
        else:
            unsupported("board-power clock solve")
            lo, hi = 0.0, two_state or 1.0
            for _ in range(_BISECT_ITERS):
                mid = 0.5 * (lo + hi)
                if mid <= 0:
                    break
                if demand_at_clock(mid) <= power_limit * (1 + _REL_TOL):
                    lo = mid
                else:
                    hi = mid
            if f_floor is not None and lo < f_floor:      # the units cannot clock below their V-f curve
                f = f_floor
                span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
                clock_by.append("power limit")
                infeasible(f"board power is {board_demand(f, span, durs):.4g} W at the lowest clock on the units' vf_curve "
                           f"(x{f_floor:.4f}) "
                           f"against the {power_limit:g} W limit")
            elif lo <= 0:
                infeasible(f"no modeled clock meets the {power_limit:g} W board limit; "
                           f"nominal power is {p_nominal:.4g} W")
            else:
                f = lo
                span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
                clock_by.append("power limit")
                warnings.append(f"board power {p_nominal:.4g} W at the nominal clock exceeds the {power_limit:g} W "
                                f"limit: compute clock x{f:.4f}")
    f_cap = f
    unchecked_thermal = None
    scale0 = None
    if (not thermal_wanted and (missing_limits or generated_heat or hw.thermal.model
                                or hw.thermal.max_w_per_mm2 is not None)
            and "thermal" not in skip_terms):
        density_limit = hw.thermal.max_w_per_mm2 if th_be.name == "w_per_mm2" else None
        field = missing_limits[0] if missing_limits else (
            "thermal.max_w_per_mm2" if density_limit is not None else "thermal.model")
        unchecked_thermal = {
            "status": "unchecked", "model": th_be.name, "policy": policy, "reason": th_reason,
            "missing": thermal_missing, "field": field,
            **({"limit_w_per_mm2": density_limit} if field == "thermal.max_w_per_mm2" else {}),
        }
    thermal_detail: Dict[str, Any] = {}
    scheduled_trace = None
    dram_energy_unqualified = False
    thermal_checked = thermal_wanted
    grid_model_solved = False
    sram_grid_cap_solved = False
    grid_on_logic = power_delivery and any(die["role"] == "logic" and die["name"] == power_delivery["die"]
                                           for die in hw.meta["fabric"]["dies"])
    if generated_thermal is not None:
        unsupported("HotSpot operating points do not supply affine thermal decisions")
        from vlsr.thermal_characterization import check_spatial_energy_range

        if clocks is not None and enabled_clock_w and k_caps is not None and any(cap < f for cap in k_caps):
            raise ReplayUnavailable("HotSpot enabled switching power requires a common clock multiplier "
                                    "across kernels for fixed-clock replay.")

        def static_at_clock(factor):
            standby = {**stack_static, **{key: stack_static[key] + delta
                                         for key, delta in clock_power_change(factor).items() if key in stack_static}}
            if isinstance(generated_thermal, PackageThermal):
                _placed_clock_standby(standby, clock_power, factor)
            return standby

        thermal_components = hw.meta.get("thermal_component_characterization")
        if thermal_components:
            from vlsr.presets.tile_derivations import SRAM_CLOCK_GHZ
            from vlsr.thermal_characterization import clock_checks

            tested_units = {unit.name: [i for i, k in enumerate(kernels) if unit.name in k.units]
                            for unit in hw.compute if f"compute:{unit.name}" in thermal_components}
            tested_memory = {level.name for level in hw.memory if f"memory:{level.name}" in thermal_components
                             and any(any(t.bytes for t in k.access.get(level.name, {}).values()) for k in kernels)}

            def characterized_frequencies(factor):
                speeds = {f"compute:{name}": unit_by_name[name].freq_ghz * max(k_factor(i, factor) for i in uses)
                          for name, uses in tested_units.items() if uses}
                clocks = hw.meta.get("_clock_domains", {})
                for name in tested_memory:
                    key = f"memory:{name}"
                    installed = hw.meta["fabric"]["memory"][name].get("sram_macro")
                    rated = clocks[key].ghz if key in clocks else installed["clock_ghz"] if installed else SRAM_CLOCK_GHZ
                    derate = factor if clock_off is None or clock_side(hw, key, "memory") == "logic" else clock_off
                    speeds[key] = rated * derate
                return speeds

        kernel_network_skew_j = {}
        if has_supply_grid and limit_scope == "kernel" and network_levels:
            for i, kernel in enumerate(kernels):
                loads = Counter()
                for op_index in kernel.ops:
                    loads.update(rank_wire_by_kernel.get(op_index, {}))
                    loads.update(rank_endpoint_by_kernel.get(op_index, {}))
                # Kernel energy already includes the rank mean. Keep any
                # unassigned network energy and add only the busiest-rank excess.
                kernel_network_skew_j[i] = (max(loads.values(), default=float())
                                            - math.fsum(loads.values()) / n_chips)

        def heat_trace(thermal, schedule, factor):
            from vlsr.thermal_transient import scheduled_heat

            return scheduled_heat(thermal, schedule, kernels, static_at_clock(factor),
                                  clock_for=lambda index: k_factor(index, factor),
                                  energy_scale=e_scale, bank_energy=bank_energy)

        from vlsr.dram_temperature import (
            CLOCK_BUDGET_EXHAUSTED, UNCOVERED_CLOCK, clock_energy_gaps, withdraw_grid_load_verdict,
        )

        dram_references = hw.meta.get("_dram_reference_tiers", {})
        dram_clock_levels = tuple(dram_references.get(level.name, level) for level in hw.memory) if use_static else ()

        def at_point(schedule, factor, thermal=generated_thermal):
            seconds, durations, *_ = schedule
            assess_options = {}
            if hw.thermal.transient is not None and isinstance(thermal, PackageThermal):
                power_map, trace = heat_trace(thermal, schedule, factor)
                assess_options["trace"] = trace
            else:
                power_map = power_by_unit(seconds, factor)
            placed_compute = defaultdict(Counter)
            sources = defaultdict(set)
            for row in activity_placement():
                if row is None:
                    continue
                index, source, joules, destinations = row
                if joules <= 0 or not source.startswith("compute:"):
                    continue
                moved = joules * e_scale(source, k_factor(index, factor))
                for destination, share in destinations.items():
                    placed_compute[source][destination] += moved * share
                    sources[destination].add(source)
            if placed_compute:
                for source, weights in placed_compute.items():
                    if unplaced_w := power_map.get(source):
                        weights[source] += unplaced_w * seconds
                for link, host, port in branch_heat:
                    endpoint = thermal.endpoint(host, port)
                    if endpoint in sources and branch_heat[link, host, port]:
                        sources[endpoint].add(f"link:{link}")
                assess_options["logic_activity"] = placed_compute
            result = thermal.assess(power_map, **assess_options)
            if "transient_packages" in result:
                aggregate = [f"compute:{unit.name}" for unit in hw.compute]
                aggregate.extend(f"memory:{level.name}" for level in hw.memory)
                result["aggregate_activity_w_per_active_rank"] = {key: power_map[key] for key in aggregate
                                                                  if power_map.get(key)}
            if sources and "logic_energy_basis" in result:
                result["logic_activity_sources"] = {name: sorted(terms) for name, terms in sources.items()}
            timing_points = result.get("component_characterization", {})
            if network_levels and peak_network_heat > average_network_heat and result["status"] == "within modeled junction limit":
                # The charged map represents mean network energy. The busiest
                # rank bounds every active rank without adding watts to the ledger.
                upper_map = {**power_map, "collective:package_network": peak_network_heat / seconds}
                upper = thermal.assess(upper_map)
                result["package_network_heat_envelope"] = {
                    "average_w_per_rank": average_network_heat / seconds, "peak_w_per_rank": peak_network_heat / seconds,
                    "status": upper["status"], "margin_c": upper.get("margin_c"),
                }
                if upper["status"] != "within modeled junction limit":
                    result.update(status=upper["status"], reason="Busiest package-network rank: " + upper["reason"])
                from vlsr.thermal import sram_temperature_status

                result.update(sram_temperature_status((result, upper)))
                if thermal_components and upper.get("component_characterization"):
                    timing_points = {
                        name: max((point, upper["component_characterization"].get(name, point)),
                                  key=lambda row: row.get("period_bound_s", math.inf))
                        for name, point in timing_points.items()
                    }
            if thermal_components and timing_points:
                clock_limits = clock_checks(timing_points, characterized_frequencies(factor))
                result["characterized_clock_limits"] = clock_limits
                exceeded = sorted(name for name, row in clock_limits.items() if row["exceeded"])
                if exceeded and result["status"] == "within modeled junction limit":
                    result.update(status="characterized clock limit",
                                  reason="The measured cycle period exceeds the tested clock period on " + ", ".join(exceeded))
            static = result.get("max_active_static_w")
            electrical_w = None
            if static is not None:
                delivery = result.get("power_delivery")
                pre_grid_static = result.get("max_active_pre_grid_static_w", static)
                package_clock_heat = isinstance(thermal, PackageThermal)
                if limit_scope == "kernel":
                    electrical_w = max(
                        ((math.fsum(joules * e_scale(term, k_factor(i, factor)) for term, joules in kernel.energy.items())
                          * (n_chips if kernel.rank_execution is not None else 1)
                          + kernel_network_skew_j.get(i, float())) / duration
                         for i, (kernel, duration) in enumerate(zip(kernels, durations)) if duration > 0),
                        default=float()) + pre_grid_static
                    if not package_clock_heat:
                        electrical_w += math.fsum(clock_power.values()) * factor
                else:
                    dynamic = rank_upper_energy(factor, 0.0 if package_clock_heat else seconds)
                    if network_levels:
                        dynamic[INTERCONNECT] = peak_network_heat
                    electrical_w = math.fsum(dynamic.values()) / seconds + pre_grid_static
                pre_grid_board_w = electrical_w
                if delivery:
                    from vlsr.power_delivery import grid_loss_w, peak_grid_drop_v

                    drop = delivery["worst_grid_peak_drop_v"]
                    if "transient_packages" in result:
                        if limit_scope == "kernel":
                            electrical_w = (delivery["peak_dynamic_board_w_per_rank"] + pre_grid_static
                                            + delivery["peak_active_grid_loss_w"])
                        else:
                            electrical_w += delivery["max_active_grid_loss_w"]
                    elif limit_scope == "kernel" or peak_network_heat > average_network_heat:
                        # Whole-board demand bounds the selected die's short-interval or peak rank load.
                        # Keep the upper bound separate from charged stage-average heat. Transport outside
                        # the placed map joins the load before the drop and the square, as on the placed grid.
                        supplied_w = electrical_w + grid_transport_w
                        drop = max(drop, peak_grid_drop_v(delivery, supplied_w))
                        electrical_w += grid_loss_w(delivery, supplied_w)
                    else:
                        electrical_w += delivery["max_active_grid_loss_w"]
                    delivery["dc_drop_check_v"] = drop
                    delivery["dc_drop_status"] = "within budget"
                    if drop > delivery["max_dc_drop_v"]:
                        delivery["dc_drop_status"] = "over budget"
                        drop_scope = "scheduled" if "transient_packages" in result else limit_scope
                        result["grid_limit_failure"] = (
                            f"hardware.power_delivery: {drop_scope} drop bound {drop:.6g} V exceeds "
                            f"the {delivery['max_dc_drop_v']:.6g} V nominal-rail budget")
                    if any(vf_energy_scale(unit_by_name[name], k_factor(i, factor)) != 1.0
                           for i, kernel in enumerate(kernels) for name in kernel.units):
                        result["grid_unresolved_rail"] = (
                            "hardware.power_delivery: a voltage-changing clock trial needs a resolved supply rail")
                        result.setdefault("grid_limit_failure", result["grid_unresolved_rail"])
                if derived := result.get("pdn_grid_loss"):
                    from vlsr.power_delivery import grid_loss_w

                    if "transient_packages" in result and limit_scope == "kernel":
                        if not delivery:
                            peak_dynamic_w = next(iter(derived.values()))["peak_dynamic_board_w_per_rank"]
                            electrical_w = peak_dynamic_w + pre_grid_static
                        electrical_w += math.fsum(row["peak_active_grid_loss_w"] for row in derived.values())
                    elif "transient_packages" not in result and (limit_scope == "kernel"
                                                                  or peak_network_heat > average_network_heat):
                        electrical_w += math.fsum(grid_loss_w(row, pre_grid_board_w + grid_transport_w)
                                                  for row in derived.values())
                    else:
                        electrical_w += math.fsum(row["max_active_grid_loss_w"] for row in derived.values())
                    if not delivery and any(vf_energy_scale(unit_by_name[name], k_factor(i, factor)) != 1.0
                                            for i, kernel in enumerate(kernels) for name in kernel.units):
                        result["grid_unresolved_rail"] = "PDN grid loss needs a resolved supply rail for voltage changes"
                        result["grid_limit_failure"] = result["grid_unresolved_rail"]
                electrical_w = max(electrical_w, result.get("max_idle_static_w", float()))
                static = max(static, result.get("max_idle_static_w", float()))
            result["board_power_w_per_rank"] = electrical_w
            result["board_static_w_per_rank"] = static
            result["board_limit_scope"] = limit_scope
            # The serving reserve and the routed endpoint bound draw board power outside this call's
            # ledger on every rank, the idle peak included. Their grid loss is already in electrical_w.
            required_w = None if electrical_w is None else electrical_w + outside_transport_w
            if outside_transport_w and required_w is not None:
                result["board_cap_required_w_per_rank"] = required_w
            result["board_limit_exceeded"] = (power_limit is not None and electrical_w is not None
                                               and required_w > power_limit * (1 + _REL_TOL))
            if dram_clock_levels and (missing := clock_energy_gaps(dram_clock_levels, result)):
                result["dram_energy_missing"] = missing
                withdraw_grid_load_verdict(result)
                result["board_limit_exceeded"] = None
            return check_spatial_energy_range(result)

        def run_thermal_clock(candidate):
            require_clock_model("thermal.policy", (unit for kernel in kernels for unit in kernel.units))
            return run_at(candidate, f_off=clock_off)

        def spare_solves(trials):
            """A solver's budget covers one more trial like those so far, and as much again for what follows the search."""
            budget = getattr(generated_thermal, "budget", None)
            return budget is None or budget.remaining_s * trials >= 2 * budget.charged_s

        f, schedule, thermal_detail = select_operating_point(
            run_thermal_clock, at_point,
            (span, durs, all_terms, bounds, starts), floor=f_floor, policy=policy,
            nominal_factor=f, fixed=clocks is not None or _fixed_thermal_clock,
            pinned=_clock_trial if clocks is None and not _fixed_thermal_clock else None, power_limit=power_limit, spare=spare_solves)
        span, durs, all_terms, bounds, starts = schedule
        grid_model_solved = thermal_detail["status"] in ("within modeled junction limit", "over junction limit")
        if thermal_detail.get("sram_temperature_failures") and has_supply_grid:
            # An unqualified SRAM service point still carries solved rail evidence.
            grid_model_solved = (thermal_detail.get("board_power_w_per_rank") is not None
                                 and (not power_delivery or bool(thermal_detail.get("power_delivery")))
                                 and pdn_grids.keys() <= thermal_detail.get("pdn_grid_loss", {}).keys())
        if (_capture_scheduled_heat and not thermal_detail.get("dram_energy_missing")
                and isinstance(generated_thermal, PackageThermal)
                and not (rank_relocations or network_levels or pipeline_records or has_supply_grid)
                and (control_model is None or control_model.style == "static_schedule" and control_model.load is None)
                and _pool_reserved_bytes is not None and use_static
                and thermal_detail["status"] == "within modeled junction limit"):
            from vlsr.backends import hotspot as hs

            def scheduled_trace(thermal=generated_thermal, timing=schedule, factor=f):
                # Expand bank and array activity only for an exact serving trajectory.
                try:
                    power, trace = heat_trace(thermal, timing, factor)
                    dynamic_w = math.fsum(watts for name, watts in power.items() if name not in trace[2])
                    if math.isclose(dynamic_w * timing[0], math.fsum(dyn_at(factor, 0.0).values()),
                                    rel_tol=POWER_ACCOUNTING_TOL):
                        seconds, visits, standby = trace
                        standby = dict(standby)
                        for unit, groups in hw.meta.get("_compute_powered_idle_site_w", {}).items():
                            term = f"static:clock:{unit}"
                            del standby[term]
                            declared_w = clock_power.get(f"compute:{unit}", 0.0)
                            # The request envelope sees the upper slot load over the active packages.
                            for ranks in groups.values():
                                for sites in ranks.values():
                                    for site, watts in sites.items():
                                        key = f"{term}:site:{site}"
                                        standby[key] = max(standby.get(key, 0.0),
                                                           (watts + declared_w / len(sites)) * factor)
                        return seconds, visits, standby
                except hs.StackError:
                    # The stage's steady result remains an isolated diagnostic.
                    return None
                return None

            def steady_power(timing=schedule, factor=f):
                # The stage-average map the selected steady operating point was solved with.
                return dict(power_by_unit(timing[0], factor))

            scheduled_trace.steady_power = steady_power
        clock_by.extend(thermal_detail["clock_domain"]["binding"])
        sram_temperature_unqualified = bool(thermal_detail.get("sram_temperature_failures"))
        thermal_budget_exhausted = thermal_detail["status"] == CLOCK_BUDGET_EXHAUSTED
        dram_energy_unqualified = bool(thermal_detail.get("dram_energy_missing"))
        if not dram_energy_unqualified:
            for trial in thermal_detail["clock_search"]["trials"]:
                if missing := trial.get("dram_energy_missing"):
                    warnings.append(f"Clock x{trial['factor']:.5g} unchecked. Missing DRAM rail data: {', '.join(missing)}.")
        if f < 1.0 and not dram_energy_unqualified:
            warnings.append(f"joint thermal and electrical clock selection: shared domain x{f:.4f}")
        if not sram_temperature_unqualified and (stop := thermal_detail.get("clock_search_stop")):
            warnings.append(stop)
            thermal_detail["operating_point_qualification"] = "unverified search"
            if stop == CLOCK_BUDGET_EXHAUSTED:
                if feasible is True:
                    feasible = None
                for trial in thermal_detail["clock_search"]["trials"]:
                    if trial["status"] == stop and (reason := trial.get("reason")) and reason not in warnings:
                        warnings.append(reason)
        elif not sram_temperature_unqualified and thermal_detail["status"] not in (
                "within modeled junction limit", "over junction limit", "characterized clock limit"):
            thermal_detail["operating_point_qualification"] = "unverified model"
        if not dram_energy_unqualified and thermal_detail["status"] != "within modeled junction limit" and (
                not sram_temperature_unqualified or thermal_detail["status"] == "over junction limit"):
            reason = thermal_detail["reason"] or thermal_detail["status"]
            if policy == "ignore":
                thermal_detail["status"] = "counterfactual: thermal policy ignore"
                warnings.append(f"thermal qualification bypassed: {reason}")
            elif thermal_budget_exhausted:
                if feasible is True:
                    feasible = None
                if reason not in warnings:
                    warnings.append(reason)
            else:
                failure = f"HotSpot {thermal_detail['status']}: {reason}"
                if thermal_detail["status"] in ("over junction limit", "mesh-sensitive junction limit",
                                                 "unqualified DRAM rail allocation"):
                    thermal_detail["junction_limit_failure"] = failure
                infeasible(failure)
        def replay_thermal(model):
            trial_clock, trial_schedule, point = select_operating_point(
                run_thermal_clock,
                lambda schedule, clock: at_point(schedule, clock, model),
                run_at(clocks.clock if clocks else 1.0, f_off=clock_off), floor=f_floor, policy=policy,
                nominal_factor=clocks.clock if clocks else 1.0, fixed=clocks is not None, power_limit=power_limit, spare=spare_solves)
            if missing := point.get("dram_energy_missing"):
                return {"status": UNCOVERED_CLOCK, "qualified": False, "clock_factor": trial_clock,
                        "reason": ", ".join(missing), "margin_c": None, "margin_change_c": None,
                        "rate_change_fraction": None, "installed_stage_energy_j": None}
            trial_s = trial_schedule[0]
            qualified = (point["status"] == "within modeled junction limit" and not point["board_limit_exceeded"]
                         and not point.get("grid_limit_failure"))
            return {"status": point["status"], "qualified": qualified, "clock_factor": trial_clock,
                    **({"component_cost_basis": "Component costs fixed at the nominal solved temperature"}
                       if thermal_components else {}),
                    **({"reason": point["reason"]} if point.get("reason") else {}),
                    "margin_c": point.get("margin_c"),
                    "margin_change_c": (point["margin_c"] - thermal_detail["margin_c"]
                                        if "margin_c" in point else None),
                    "rate_change_fraction": span / trial_s - 1 if qualified else None,
                    "installed_stage_energy_j": (point["installed_mapped_power_w"] * trial_s
                                                 if "installed_mapped_power_w" in point else None)}
        thermal_detail["default_assumptions"] = generated_thermal.assumptions(
            thermal_detail, replay=replay_thermal if assumption_sensitivity and not dram_energy_unqualified else None,
            extended_budget=assumption_sensitivity)
        if policy == "ignore" and thermal_detail["status"] == "within modeled junction limit":
            thermal_detail["status"] = "counterfactual: thermal policy ignore"
        sram_grid_cap_solved = (sram_temperature_unqualified and has_supply_grid and grid_model_solved
                                and not thermal_detail.get("grid_unresolved_rail"))
        check_grid_cap = (not has_supply_grid or sram_grid_cap_solved
                          or (grid_model_solved and not thermal_detail.get("grid_limit_failure")))
        if not dram_energy_unqualified and thermal_detail.get("board_limit_exceeded") and check_grid_cap:
            static_w_at_point = thermal_detail["board_static_w_per_rank"] + _board_power_reserve_w
            clock_scope = f" at the tested shared clock x{f:.5g}"
            reserve_scope = " and serving transport reserve" if _board_power_reserve_w else ""
            if static_w_at_point >= power_limit:
                reason = (f"temperature-adjusted static power{reserve_scope} is {static_w_at_point:.9g} W against the "
                          f"{power_limit:.9g} W board limit{clock_scope}")
            else:
                required_w = thermal_detail.get("board_cap_required_w_per_rank", thermal_detail["board_power_w_per_rank"])
                if _grid_transport_bound_w:
                    reserve_scope += " and routed endpoint transport"
                reason = (f"temperature-adjusted {limit_scope} power{reserve_scope} {required_w:.9g} W "
                          f"exceeds the {power_limit:.9g} W board limit{clock_scope}")
            thermal_detail["board_limit_failure"] = reason
            infeasible(reason)
        elif (not dram_energy_unqualified and not sram_temperature_unqualified
              and power_limit is not None and thermal_detail["board_power_w_per_rank"] is None):
            if not has_supply_grid:
                if thermal_budget_exhausted and policy != "ignore":
                    unchecked_cap = unchecked_board_cap(hw.package, [thermal_detail["reason"]])
                    power_limit = None
                else:
                    reason = "temperature-adjusted board power is unqualified"
                    thermal_detail["board_limit_failure"] = reason
                    infeasible(reason)
        if electrical_failure := thermal_detail.get("grid_limit_failure"):
            infeasible(electrical_failure)
        if "installed_mapped_power_w" in thermal_detail:
            adjusted_w = thermal_detail["leakage_w_per_rank"]
            thermal_detail["operating_clock_factor"] = f
            advisory_base_w = (sum(die_at(f, span).values()) / span + static_on_die
                               + math.fsum(delta for key, delta in clock_power_change(f).items() if key in static_die))
            for key, watts in adjusted_w.items():
                static_without_tree += watts - stack_static[key]
                if key.startswith(("static:memory:", "static:compute:")):
                    die_key = "static:" + key.split(":", 2)[2]
                    if die_key in static_die:
                        static_die[die_key] = watts
            static_total = static_without_tree + tree_w
            static_on_die = sum(static_die.values())
            # Retain the nominal screen on configurations without a grid.
            if area and hw.thermal.max_w_per_mm2 is not None:
                delivery = thermal_detail.get("power_delivery")
                derived_logic_w = math.fsum(
                    row["active_grid_loss_w_per_rank"] for die in hw.meta["fabric"]["dies"] if die["role"] == "logic"
                    if (row := thermal_detail.get("pdn_grid_loss", {}).get(die["name"])) is not None
                ) if pdn_grids else 0.0
                density = (delivery["active_supplied_die_power_w_per_rank"] / delivery["die_area_mm2"]
                           if delivery and grid_on_logic else (advisory_base_w + derived_logic_w) / area)
                thermal_detail["density_prefilter"] = {"w_per_mm2": density, "budget_w_per_mm2": hw.thermal.max_w_per_mm2,
                                                       "exceeds_budget": density > hw.thermal.max_w_per_mm2,
                                                       "effect": "advisory only"}
        thermal_checked = (not dram_energy_unqualified
                           and thermal_detail["status"] in ("within modeled junction limit", "over junction limit"))
        if not thermal_checked:
            excludes.append(f"thermal limit ({UNCOVERED_CLOCK if dram_energy_unqualified else thermal_detail['status']})")
    else:
        if thermal_wanted and th_be.name != "w_per_mm2":
            unsupported(f"thermal backend {th_be.name} supplies no affine decisions")
        scale0 = th_be.limit(hw, power_by_unit(span, f)) if thermal_wanted else math.inf
        thermal_checked = thermal_wanted
        if not thermal_checked:
            excludes.append(f"thermal limit ({th_reason})")
            warnings.append(f"thermal unchecked: {th_reason}")
            if "thermal" in skip_terms and declares_hotspot(hw):
                from vlsr.thermal_characterization import logic_energy_status

                thermal_detail = {"model": "hotspot", "status": "counterfactual: thermal excluded",
                                  "reason": th_reason, "logic_energy_status": logic_energy_status(hw)}
        elif scale0 < 1.0 - _REL_TOL:
            over_power = power_by_unit(span, f)
            density_cap = hw.thermal.max_w_per_mm2
            if th_be.name == "w_per_mm2" and density_cap is not None:
                what = (f"die power density of {sum(over_power.values()) / hw.package.area_mm2:.4g} W/mm² "
                        f"against {density_cap:g} W/mm²")
            else:
                what = f"{th_be.name} thermal limit (allowed power scale {scale0:.3g})"
            if clocks is not None and policy != "ignore":
                infeasible(f"fixed clocks exceed the thermal budget ({what})")
            elif policy == "throttle":
                if static_map and not th_be.limit(hw, screen_static_at_clock(0)) >= 1.0 - _REL_TOL:
                    infeasible(f"static power alone exceeds the thermal budget: {what}")
                else:
                    require_clock_model("thermal.policy", (unit for kernel in kernels for unit in kernel.units))
                    unsupported("thermal clock solve")
                    lo, hi = 0.0, f_cap
                    for _ in range(_BISECT_ITERS):
                        mid = 0.5 * (lo + hi)
                        if mid <= 0:
                            break
                        if within(run_at(mid, f_off=clock_off)[0], mid):
                            lo = mid
                        else:
                            hi = mid
                    if f_floor is not None and lo < f_floor:  # not below the units' V-f curve
                        f = min(f_floor, f_cap)
                        span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
                        clock_by.append("thermal limit")
                        infeasible(f"lowest compute clock (x{f_floor:.4f}) still exceeds the thermal budget: {what}")
                    elif lo <= 0:
                        infeasible(f"no positive clock meets the thermal budget: {what}")
                    else:
                        f = lo
                        span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
                        clock_by.append("thermal limit")
                        warnings.append(f"thermally throttled to {f:.4f} x clock"
                                        + (" and bandwidth" if clock_off is None else "") + f" to fit the thermal budget ({what})")
            elif policy == "reject":
                infeasible(f"thermal budget exceeded (reject policy): {what}")
            else:
                warnings.append(f"exceeds the {what} (policy ignore)")
    if _fixed_plan is not None and not replaying:
        _fixed_plan.plan.operating_point = OperatingPoint(f, clock_off, tuple(k_caps) if k_caps is not None else None)
    tj_now = None
    if generated_thermal is None:
        seed_temperature = (idle_temperature_missing and hasattr(th_be, "details")
                            and "thermal" not in skip_terms and thermal_missing == ["package.die_temp_c"]
                            and _thermal_unchecked_reason(th_be, hw) is None)
        if thermal_checked:
            if hasattr(th_be, "details"):
                thermal_detail = dict(th_be.details(hw, power_by_unit(span, f)))
            thermal_detail["allowed_power_scale_at_nominal"] = None if scale0 == math.inf else scale0
            if scale0 == math.inf:
                thermal_detail["allowed_power_scale_reason"] = "no power-limited component"
        elif "status" not in thermal_detail:
            # The record names the model the design would be screened by, and why no screen ran.
            thermal_detail = {"model": th_be.name, "status": "unchecked", "reason": th_reason,
                              "allowed_power_scale_at_nominal": None, "allowed_power_scale_reason": th_reason}
            if unchecked_thermal is not None:
                thermal_detail["missing"] = unchecked_thermal["missing"]
        if idle_temperature_missing and thermal_checked:
            tj_now = _hottest_tj(thermal_detail)
        elif seed_temperature:
            tj_now = _hottest_tj(th_be.details(hw, power_by_unit(span, f)))
    enabled_clock_factor = f
    enabled_memory_factor = f if clock_off is None else clock_off
    if clock_delta := clock_power_change(f):
        static_delta = math.fsum(clock_delta.values())
        tree_delta = math.fsum(clock_delta[f"static:clock_tree:{row['member']}"] for row in tree_rows)
        static_without_tree += static_delta - tree_delta
        static_total += static_delta
        for key in static_die.keys() & clock_delta.keys():
            static_die[key] += clock_delta[key]
        static_on_die = sum(static_die.values())
        tree_rows = [{**row, "dynamic_w": row["dynamic_w"] * power_clock_factor(
            f"static:clock_tree:{row['member']}", enabled_clock_factor, enabled_memory_factor)} for row in tree_rows]
        tree_w = sum(row["dynamic_w"] + row["leakage_w"] for row in tree_rows)
    from vlsr.backends import HOTSPOT_MISSING_REASON, hotspot_default_missing

    if hotspot_default_missing(hw) and "thermal" not in skip_terms:
        # The power-density screen ran in place of the default HotSpot solve; the record says so.
        screen = {"screen_status": "unchecked", "screen_reason": thermal_detail["reason"]} if (
            thermal_detail.get("status") == "unchecked" and thermal_detail.get("reason")) else {}
        thermal_detail = {**thermal_detail, **screen, "status": "unchecked", "reason": HOTSPOT_MISSING_REASON}

    grid_result = thermal_detail.get("power_delivery")
    pdn_results = thermal_detail.get("pdn_grid_loss", {})
    grid_standby_w = ((grid_result["active_standby_grid_loss_w_per_rank"] if grid_result else 0.0)
                      + math.fsum(row["active_standby_grid_loss_w_per_rank"] for row in pdn_results.values()))
    if has_supply_grid and (dram_energy_unqualified or power_delivery and grid_result is None or pdn_grids.keys() - pdn_results.keys()
                            or thermal_detail.get("grid_limit_failure") or not grid_model_solved):
        reason = (grid_unavailable or thermal_detail.get("grid_unresolved_rail") or thermal_detail.get("grid_limit_failure")
                  or (UNCOVERED_CLOCK if dram_energy_unqualified else None)
                  or (thermal_detail.get("reason") if thermal_detail.get("status") != "unchecked" else None)
                  or "on-die grid loss requires a placed load and solved package leakage")
        if power_delivery:
            thermal_detail["power_delivery"] = {**(grid_result or power_delivery),
                                                "status": "unqualified", "reason": reason}
        if pdn_grids:
            thermal_detail["pdn_grid_status"] = {"status": "unqualified", "reason": reason}
        for metric in ("step_energy", "board_power", "power_density"):
            if grid_unavailable is None:
                metric_coverage.setdefault(metric, []).append(reason)
        if power_limit is not None and not sram_grid_cap_solved:
            unchecked_cap = unchecked_board_cap(hw.package, metric_coverage["board_power"])
            power_limit = None
        if "board_limit_exceeded" in thermal_detail and not sram_grid_cap_solved:
            thermal_detail["board_limit_exceeded"] = None
        if feasible:
            feasible = None

    if grid_transport_w and has_supply_grid:
        thermal_detail["grid_transport_bound"] = {
            "w_per_rank": grid_transport_w,
            "serving_reserve_w": _board_power_reserve_w,
            "routed_endpoint_w": _grid_transport_bound_w or 0.0,
            "classification": "upper bound",
            "basis": "Transport outside the call's placed map is added in full to every rank on every supplied die "
                     "before the grid loss is squared. Its heat is not placed, so only its grid loss is charged.",
        }

    def charge_grid(energy, stage_seconds, report_seconds):
        if grid_result:
            stage_w = grid_result["active_grid_loss_w_per_rank"]
            standby_w = grid_result["active_standby_grid_loss_w_per_rank"]
            energy["grid_loss"] = max(0.0, stage_w - standby_w) * stage_seconds
            energy["static:grid_loss"] = standby_w * report_seconds
        for die, row in pdn_results.items():
            standby_w = row["active_standby_grid_loss_w_per_rank"]
            energy[f"grid_loss:{die}"] = max(0.0, row["active_grid_loss_w_per_rank"] - standby_w) * stage_seconds
            energy[f"static:grid_loss:{die}"] = standby_w * report_seconds

    # The layer scheduler consumes repriced visits as well as the stage total.
    if pricing_only and not pipeline_records and _fixed_plan.plan.report is not None:
        if tj_now is not None:
            return _static_power_at_tj(hw, source_workload, tj_now, dict(
                call_opts, assumption_sensitivity=assumption_sensitivity,
                provenance=provenance, _fixed_plan=_fixed_plan))
        for level in hw.memory:
            reservations = [workspace.get(level.name, 0.0) for workspace in mapper_workspace.values()]
            if reservations:
                scratch[level.name] = scratch.get(level.name, 0.0) + (
                    sum(reservations) if concurrent_workspace else max(reservations))
        check_capacity(hw, used, staging, scratch, peer_bytes, wafer_resident_excess)
        if cache is not None and clocks is None:
            cache.fixed_clock_agrees &= feasible and f == UNCHANGED_RATE and k_caps is None
        base = _fixed_plan.plan.report
        stage_seconds = span
        span *= base.pipeline["bubble_factor"]
        energy = step_energy(f, span)
        static_without_clock = static_without_tree - powered_idle_w * f
        if use_static and static_without_clock:
            energy["static"] = static_without_clock * span
        if tree_w:
            energy["static:clock_tree"] = tree_w * span
        charge_grid(energy, stage_seconds, span)
        _array_modes(hw, energy, kernels, durs, all_terms, span, static_die)
        chip_e = sum(energy.values())
        return dataclasses.replace(
            base, step_time_s=span, feasible=feasible, infeasibility_reasons=infeasibility_reasons,
            tokens_per_s=base.tokens_per_step / span, chip_energy_j=chip_e, system_energy_j=chip_e * n_chips,
            tokens_per_j=base.tokens_per_step / (chip_e * n_chips) if chip_e > 0 else None,
            j_per_token=chip_e * n_chips / base.tokens_per_step if base.tokens_per_step else None,
            power_w=chip_e / span, system_power_w=chip_e * n_chips / span, thermal_detail=thermal_detail,
            energy_by_component=energy, clock_limited_by=clock_by, metric_coverage=metric_coverage,
            _dynamic_energy_j=math.fsum(dyn_at(f, span).values()) if unpublished else None,
            clock_domains=report_domain_crossings(
                hw, base.clock_domains, energy=energy, step_s=span, use_static=use_static,
                enabled_clock_factor=enabled_clock_factor, enabled_memory_factor=enabled_memory_factor),
            thermal_checked=thermal_checked, thermal_constraint=unchecked_thermal, board_power_constraint=unchecked_cap,
            _off_core_clock_factor=clock_off,
            **({"power_limit_w": power_limit,
                "terms": {**base.terms, "power_limit": power_limit is not None, "thermal": thermal_checked}}
               if has_supply_grid else {}),
            physical_floor=floor_stage.result(cache_accounting) if floor_stage else base.physical_floor,
            ops=base.ops,
        )
    launch_extra = (span - schedule_priced(durs, all_terms, with_launch=False)[0]
                    if launch_s or n_syncs or step_pre else 0.0)
    if f < 1.0:
        no_vf = sorted(u.name for u in hw.compute if not u.vf_curve and f"compute:{u.name}" in dyn)
        if no_vf:
            excludes.append(f"voltage scaling on {', '.join(no_vf)} (vf_curve not stated: energy per op held at the "
                            f"nominal clock's)")
    # host issue vs GPU busy (async launches: the step is the later of the two)
    host_issue = (max((k.launch_s for k in kernels), default=0.0) if launch_mode == "graph"
                  else sum(k.launch_s * k.n_kernels for k in kernels) + n_syncs * (sync_s or 0.0)
                  + (step_pre[0] * step_pre[1] if step_pre else float()))
    busy_s, cur_s, cur_e = 0.0, None, None
    for st, du in sorted(zip(starts, durs)):
        if cur_e is None or st > cur_e:
            busy_s += (cur_e - cur_s) if cur_e is not None else 0.0
            cur_s, cur_e = st, st + du
        else:
            cur_e = max(cur_e, st + du)
    busy_s += (cur_e - cur_s) if cur_e is not None else 0.0
    if step_pre:                          # the stack's per-step kernels outside the IR keep the device busy
        busy_s += step_pre[0] * step_pre[2]
    if network_levels:
        from vlsr.network_collectives import switch_power_rows

        switches_power = switch_power_rows(network_levels, hw.links, network_switch_energy, span,
                                           use_static=use_static)
        if "power_limit" not in skip_terms:
            for row in switches_power:
                if row["power_limit_w"] is not None and row["power_w"] > row["power_limit_w"]:
                    infeasible(f"network level {row['level']} {row['tier']} draws {row['power_w']:.4g} W "
                               f"against its {row['power_limit_w']:g} W switch power limit")
        thermal_detail["package_network_power"] = {
            "package_cap_worst_rank_w": (thermal_detail.get("board_power_w_per_rank") if has_supply_grid
                                         else board_power(f, span)),
            "external_and_inactive_network_idle_w_per_active_rank": outside_package_idle,
            "network_dynamic_j_by_rank": {rank: {"package_wire": rank_wire[rank], "endpoint": rank_endpoint[rank]}
                                          for rank in sorted(rank_wire.keys() | rank_endpoint.keys())},
            "switch_tiers": switches_power,
        }

    # ---- pipeline parallelism: the per-chip program is one stage ----------------------------
    par = _parallelism(wl)
    pp, mb = par.get("pp", _PAR.pp), max(_PAR.microbatches, par.get("microbatches", _PAR.microbatches))
    stage_time = span
    # a training step: Workload.phase train (full step; train_fwd still accepted) / train_bwd / optimizer
    training = wl.phase in ("train", "train_fwd", "train_bwd", "optimizer") or scenario_phase(wl).startswith("train")
    pipeline = {"pp": pp, "microbatches": mb, "stage_time_s": stage_time, "bubble_factor": float(_PAR.pp),
                "token_latency_s": pp * stage_time / mb if not training else None}

    # ---- assemble ------------------------------------------------------------------------
    energy = step_energy(f, span)
    _acg_summary = None
    # Idle power of memory levels this step neither reads, writes nor stores anything in (the
    # hardware is there, so it is charged), shown on its own line so it is not mistaken for work.
    touched = {l for k in kernels for l, per in k.access.items() if any(tr.bytes for tr in per.values())}
    touched.update(active_window_tiers)
    unused_w = ({m.name: watts for m in hw.memory if m.name not in touched and (watts := memory_leakage(m))
                 and not used.get(m.name)} if use_static and static_w is None else {})
    if generated_thermal is not None:
        solved = thermal_detail["leakage_w_per_rank"]
        unused_w = {name: solved.get(f"static:memory:{name}", value) for name, value in unused_w.items()}
    idle_w = {}
    standby = (static_without_tree - powered_idle_w * f - sum(unused_w.values()) - sum(adapter_idle.values())
               - network_idle_per_active_rank - full_window_idle_w)
    if use_static and standby:
        idle_w["static"] = standby
    if tree_w:
        idle_w["static:clock_tree"] = tree_w
    if network_idle_per_active_rank:
        idle_w["static:package_network"] = network_idle_per_active_rank
    idle_w.update({f"static:serving_adapter:{name}": watts for name, watts in adapter_idle.items()})
    if unused_w:
        idle_w["static:unused_levels"] = sum(unused_w.values())
    energy.update({name: watts * span for name, watts in idle_w.items()})
    _e_before = math.fsum(energy.values())
    _acg_summary = _array_modes(hw, energy, kernels, durs, all_terms, span, static_die)
    if _acg_summary is not None and "installed_mapped_power_w" in thermal_detail:
        # The heat map was solved with the ungated array power (a conservative, slightly hot die): keep the thermal
        # ledger consistent with the gated energy without re-solving the temperature.
        _acg_summary["thermal_note"] = "temperature solved at ungated array power (not fed back)"
        thermal_detail["installed_mapped_power_w"] += (math.fsum(energy.values()) - _e_before) * n_chips / stage_time
    if window_points:
        from vlsr.thermal_characterization import sram_organization

        window_accounting = {}
        for name, point in window_points.items():
            level = _level(hw, name)
            macros, remainder = divmod(level.capacity_bytes,
                                        sram_organization()["words"] * level.access_granularity_bytes)
            if remainder or level.scope != "per_chip" or level.location not in ON_DIE_LOCATIONS:
                raise EvaluationError(f"memory.{name}: total-window SRAM requires whole on-die macros per chip")
            endpoint = window_endpoint_words if name == window_endpoint_tier else {}
            words = window_memory_words[name]
            mean_words = words + math.fsum(endpoint.values()) / n_chips
            busiest_words = words + max(endpoint.values(), default=0)
            installed_s = macros * span
            window_s = point["window_ns"] * NS
            if busiest_words * window_s > installed_s + math.ulp(installed_s):
                raise EvaluationError(f"memory.{name}: priced access windows exceed the installed single-port "
                                      "macro time on a mapped chip")
            active_s = mean_words * window_s
            idle_s = max(0.0, installed_s - active_s)
            idle_j = idle_s * point["leakage_w"] if use_static else 0.0
            if use_static:
                energy[f"static:memory:{name}"] = idle_j
            window_accounting[name] = {"accesses_per_mapped_rank": mean_words,
                                       "reference_temperature_c": window_tables[name]["reference_c"],
                                       "access_window_s": window_s,
                                       "active_macro_s_per_mapped_rank": active_s,
                                       "idle_macro_s_per_mapped_rank": idle_s, "idle_j_per_mapped_rank": idle_j}
        thermal_detail["total_window_sram"] = window_accounting
    charge_grid(energy, stage_time, span)
    chip_e = sum(energy.values())
    # Installed rank slots the step leaves idle: the declared packages times their ranks, less
    # the mapped ranks. Each idle slot draws the per-rank static power, whether or not a thermal
    # model runs; a thermal solve only replaces it with its temperature-adjusted value.
    ranks_per_package = hw.meta.get("fabric", {}).get("ranks_per_package") or hw.meta.get("chips_per_package") or 1
    installed_slots = -(-max(hw.system.chips, n_chips) // ranks_per_package) * ranks_per_package
    idle_slots = installed_slots - n_chips
    thermal_ledger = generated_thermal is not None and "installed_mapped_power_w" in thermal_detail
    if thermal_ledger:
        installed_idle_w = thermal_detail["installed_idle_power_w"]
        idle_source = "thermal model, per-slot static power at the solved idle temperature plus idle grid loss"
    else:
        # The network standby already normalized onto the mapped ranks is not repeated on idle slots.
        installed_idle_w = idle_slots * (static_total - outside_package_idle + math.fsum(clock_power.values()) * f)
        idle_source = "per-rank static power at the stated leakage"
    installed_idle_j = installed_idle_w * span
    thermal_detail["installed_idle"] = {"installed_rank_slots": installed_slots, "mapped_ranks": n_chips,
                                        "idle_rank_slots": idle_slots, "power_w": installed_idle_w,
                                        "energy_j": installed_idle_j, "source": idle_source,
                                        **({"adapter_power_w": math.fsum(adapter_idle.values()) * idle_slots}
                                           if adapter_idle else {})}
    if thermal_ledger:
        mapped_stage_j = thermal_detail["installed_mapped_power_w"] * stage_time
        active_idle_w = static_total + grid_standby_w + math.fsum(clock_power.values()) * f
        bubble_idle_j = (active_idle_w * n_chips + installed_idle_w) * (span - stage_time)
        installed_j = chip_e * n_chips + installed_idle_j
        if not math.isclose(installed_j, mapped_stage_j + bubble_idle_j,
                            rel_tol=POWER_ACCOUNTING_TOL, abs_tol=POWER_ACCOUNTING_TOL):
            raise EvaluationError("thermal.power: installed heat maps and final system energy ledger disagree")
        idle_ranks = max(0, hw.system.chips - n_chips)
        thermal_detail["energy_balance"] = {
            "stage_interval_s": stage_time, "report_interval_s": span, "mapped_stage_j_installed": mapped_stage_j,
            "installed_idle_adapter_j": math.fsum(adapter_idle.values()) * idle_ranks * span,
            "pipeline_bubble_static_j_installed": bubble_idle_j, "installed_idle_j": installed_idle_j,
            "report_j_per_rank": chip_e, "report_j_installed": installed_j,
        }
    sys_e = chip_e * n_chips + installed_idle_j
    if (energy_warning := missing_energy_warning(missing_energy, metric_coverage)) is not None:
        warnings.append(energy_warning)
    if unstated_overlap:
        warnings.append(f"fusion.overlap not stated for {', '.join(sorted(unstated_overlap))} on {hw.name!r}: those "
                        f"kernels used the evaluator's overlap option ({overlap}); state the rule in the YAML")
    if any(k.coarse_fused_completion for k in kernels):
        warnings.append("Fused timing without a tile schedule assumes all operands arrive before compute "
                        "and output beats are released at compute completion.")
    if full_read_links:
        excludes.append("the device-side I/O share of reads on " + ", ".join(sorted(full_read_links)) + " is counted "
                        "twice (in the drives_link level and the typed link; state links.<name>.read_host_share)")
    if unsplit_act:
        warnings.append(f"link_activity given but links {sorted(unsplit_act)} do not split their energy "
                        f"(fixed_pj_per_bit, switching_pj_per_toggle): charged at their characterized activity")

    op_records: List[OpRecord] = []
    time_by: Dict[str, float] = {}
    if (f, k_caps) == nominal_clocks:
        record_nominal_terms([k.name for k in kernels], all_terms)
    busy: Dict[str, float] = {}
    from vlsr.memory_completion import fabric_link_circuits, link_stage_gaps

    # Local memory paths and collective link stages are reported apart, so an open or estimated stage names
    # the side of the step it times.
    local_missing: set[str] = set()
    local_estimated: set[str] = set()
    collective_missing: set[str] = set()
    collective_estimated: set[str] = set()
    for ki, (k, t, terms, b, s) in enumerate(zip(kernels, durs, all_terms, bounds, starts)):
        fk = k_factor(ki, f)
        first = wl.ops[k.ops[0]]
        fmts = sorted({wl.ops[i].compute_fmt for i in k.ops})
        bytes_by = {l: sum(tr.bytes for tr in per.values()) for l, per in k.access.items()}
        for level, amount in k.rank_copy_stats.items():
            bytes_by[level] = bytes_by.get(level, float()) + amount
        network_time_scale = UNCHANGED_RATE
        if k.net_s:
            elapsed = k.net_s / (fk if clock_off is None else clock_off) if k.clock_network_terms else terms[INTERCONNECT]
            network_time_scale = elapsed / k.net_s
        network_paths = {name: {**path, "seconds": path["seconds"] * network_time_scale}
                         for name, path in k.collective_by_link.items()}
        local_paths = {}
        for path in network_paths.values():
            if "range_local_s" in path:
                path["range_local_s"] *= network_time_scale
        if wafer and k.wafer_s:
            scale = terms[f"link:{wafer.name}"] / k.wafer_s
            # Multiple ops may share a fused kernel. Preserve all origin-message phases.
            for transfer in k.wafer_transfers:
                wafer.record(transfer, scale)
                if _pipeline_resident_copies is not None:
                    wafer.record(transfer, scale, totals=local_paths)
            local_paths = wafer.path_costs(totals=local_paths)
            if cost := hw.meta.get("range_wafer_router"):
                term, cycles = cost
                traversals = sum(transfer.directed_hops for transfer in k.wafer_transfers)
                network_paths[wafer.name] = {"range_cost": term, "range_traversals": traversals,
                                             "range_local_s": traversals * cycles * wafer.period_s * scale}
        captured = base_ops[ki] if base_ops else None
        floor_detail = (floor_stage.kernel(wl.ops[i].name for i in k.ops) if floor_stage
                        else captured.physical_floor if captured else None)
        network_missing = set()
        network_estimated = set()
        if k.unpublished_collective_latency:
            network_missing.add(k.unpublished_collective_latency)
            collective_missing.update(network_missing)
        if include_latency:
            for name in k.collective_by_link:
                link = hw.links.get(name) or hw.links.get(f"fabric_{name}")
                if link:
                    opened, charged = link_stage_gaps(link.name, link.timing_unknown,
                                                      fabric_link_circuits(hw, link.name))
                    network_missing.update(opened)
                    network_estimated.update(charged)
            if wafer is not None and k.wafer_s:
                opened, charged = link_stage_gaps(wafer.name, wafer.link.timing_unknown,
                                                  fabric_link_circuits(hw, wafer.name))
                network_missing.update(opened)
                network_estimated.update(charged)
            collective_estimated.update(network_estimated)
        # Request hops are timed only with a stated request packet.
        local_missing.update(gap for name, per_t in k.access.items() for gap in request_packet_gaps(
            _level(hw, name), *(sum(getattr(traffic, key) for traffic in per_t.values() if not traffic.staged)
                                for key in ("read_bytes", "write_bytes")), hw.links))
        memory_detail = captured.memory_completion if captured else None
        if memory_detail:
            side_gaps = record_sides(memory_detail)
            local_missing.update(side_gaps.local_missing)
            collective_missing.update(side_gaps.collective_missing)
            if include_latency:
                local_estimated.update(side_gaps.local_estimated)
                collective_estimated.update(side_gaps.collective_estimated)
        if k.rank_execution is not None:
            local_missing.update(name for _, paths, _, _, _ in k.rank_copy_service
                                 for path in paths for name in path.missing)
            if include_latency:
                local_estimated.update(name for _, paths, _, _, _ in k.rank_copy_service
                                       for path in paths for name in path.estimated)
        if not pricing_only and (k.memory_paths or network_missing) and not (range_metrics and not include_latency):
            phases = tuple(phase.memory_paths for phase in k.ordered_memory) or (k.memory_paths,)
            paths = [path for phase in phases for path in phase]
            path_missing = {name for path in paths for name in path.missing}
            path_estimated = set()
            if include_latency:
                path_estimated.update(name for path in paths for name in path.estimated)
            path_missing.update(unordered_completion_gaps(k, paths))
            # Collective link stages and the wafer stitch time transfers between dies or ranks, so they form
            # the collective side. The stitch-arrival offsets are the arrival times of mapped operands over the
            # wafer link, the same transfer whose open link stages are listed above.
            transfer_missing = set(network_missing)
            stitched_boundaries = bool(k.mapped_boundaries and k.wafer_phase_s)
            complete_stitch = stitched_boundaries and all(
                index < len(k.mapped_boundaries)
                and (phase := k.wafer_stitch_phases.get(index)) is not None
                and phase.inputs.count == k.mapped_boundaries[index].wave_count
                for index in k.wafer_phase_s
            )
            if stitched_boundaries and not complete_stitch:
                transfer_missing.add("mapped wafer operands: stitch-arrival offsets")
            for phase in k.attention_phases:
                paths_in_tile = (*phase.reads, *phase.writes, *(path for _, path in phase.inputs))
                path_missing.update(name for path in paths_in_tile for name in path.missing)
                if include_latency:
                    path_estimated.update(name for path in paths_in_tile for name in path.estimated)
            missing = path_missing | transfer_missing
            estimated = (path_estimated | network_estimated) - missing
            local_missing.update(path_missing)
            local_estimated.update(path_estimated)
            collective_missing.update(transfer_missing)
            mapped_waves = []
            if k.mapped_boundaries and not range_metrics:
                phase_floors = [_kernel_terms(hw, phase, fk, False, mem_be, clock_off)[0]
                                for phase in k.ordered_memory]
                vector_floors = [k.mapped_vector_phases_s.get(i, float()) for i in range(len(k.mapped_boundaries))]
                memory_clock = fk if clock_off is None else clock_off
                stitch = ({index: k.wafer_stitch_phases[index].timing(hw, fk, memory_clock)
                           for index in k.wafer_phase_s} if complete_stitch else {})
                _, mapped_waves = boundary_timing(k.mapped_boundaries, logic=fk,
                                                 memory=memory_clock,
                                                 memory_floors=phase_floors, vector_floors=vector_floors,
                                                 post_array_floors=k.mapped_post_array_s, details=True,
                                                 stream_scale=_stack_stream_scale(hw, k), stitch=stitch)
                if k.wafer_phase_s:
                    scale = terms[f"link:{wafer.name}"] / k.wafer_s
                    for index, wave in enumerate(mapped_waves):
                        wave["stitch_service_s"] = k.wafer_phase_s.get(index, float()) * scale
            events = []
            for index, phase in enumerate(phases):
                if range_metrics:
                    credit_tiers = {path.tier for path in phase if path.read_credits}
                    phase = tuple(path for path in phase if path.tier in credit_tiers or any(
                        stage.range_cost for stage in (*path.stages, *path.command)))
                _, trace = completion(phase, logic=fk, memory=fk if clock_off is None else clock_off, details=True,
                                      stream_scale=_stack_stream_scale(hw, k), costs_only=range_metrics)
                if k.ordered_memory:
                    for event in trace:
                        event["dependency_phase"] = index
                        if index < len(mapped_waves):
                            event["phase_start_not_before_s"] = mapped_waves[index]["phase_start_not_before_s"]
                events.extend(trace)
            memory_detail = {"status": "incomplete" if missing else "complete",
                             "missing": sorted(missing), "paths": events,
                             **({"estimated": sorted(estimated)} if estimated else {}),
                             **completion_sides(path_missing, path_estimated, transfer_missing, network_estimated),
                             "mapped_wave_boundaries": mapped_waves,
                             "unknown_network_stages": dict.fromkeys(sorted(network_missing)),
                             "added_kernel_s": terms.get("memory_completion", float())}
            if k.coarse_fused_completion:
                memory_detail["path_scope"] = ("Unloaded path bounds. Without a tile schedule, compute starts at the "
                                               "last operand beat and releases output at completion.")
            elif k.serial_rank_completion:
                memory_detail["path_scope"] = ("Unloaded path bounds served in sequence. The rewritten cache path has "
                                               "no native wave boundaries, so every operand arrives before compute "
                                               "and every output drains after it.")
            if complete_stitch:
                memory_detail["mapped_wave_scope"] = ("Local bank and memory arrival bounds with routed stitch "
                                                      "receiver offsets for mapped inputs and ordered mailbox scans.")
            if k.attention_phases and not range_metrics:
                _, tile = tile_timing(k.attention_phases, logic=fk, memory=fk if clock_off is None else clock_off,
                                      kernel_issue_s=max(k.comp_cycles_s.values()), details=True,
                                      stream_scale=_stack_stream_scale(hw, k))
                memory_detail["analytical_query_tile"] = tile
                memory_detail["path_scope"] = "Unloaded path bounds for the full kernel's shared traffic ledger."
        op_energy = (k.energy if _pipeline_resident_copies is None else
                     {name: value * e_scale(name, fk) for name, value in k.energy.items()})
        link_bytes = {}
        if hw.capabilities.directional_serial_links or hw.meta.get("fabric", {}).get("attachments"):
            for level_name, traffic in k.access.items():
                for name, counts in serial_link_traffic(hw, _level(hw, level_name), traffic.values()):
                    entry = link_bytes.setdefault(name, {"read_bytes": float(), "write_bytes": float()})
                    entry["read_bytes"] += counts.read_bytes
                    entry["write_bytes"] += counts.write_bytes
        indexed_service = {}
        for level_name, traffic in k.access.items():
            level = _level(hw, level_name)
            if level.indexed_read_issue_ns is None:
                continue
            commands = sum(indexed_read_transactions(level, tr.gather_reads) for tr in traffic.values())
            if not commands:
                continue
            indexed_service[level_name] = {
                "transactions": commands, "granule_bytes": level.access_granularity_bytes,
                "nominal_issue_ns_per_scope": level.indexed_read_issue_ns,
                "scope": level.scope,
                "nominal_issue_s": indexed_read_issue_seconds(level, commands),
                "installed_supply_bytes_per_s": level_bandwidth(hw, level),
                "charged_service_s": terms.get(f"memory:{level_name}"),
                "source": (level.assumptions.get("indexed_read_issue_ns") or level.assumptions.get("*")
                           or level.source),
                "technology_source": level.source,
            }
        # The report exposes time terms. Scheduling retains the FIFO directions
        # and carrier service in all_terms for subsequent replays.
        report_terms = dict(terms) if isinstance(terms, _ClockTerms) else terms
        if traffic_log.get() is not None:
            traffic_log.get().setdefault("kernels", {})[k.name] = {
                "ops": tuple(wl.ops[i].name for i in k.ops), "access": {level: {t: (tr.read_bytes, tr.write_bytes, tr.staged) for t, tr in per.items()} for level, per in k.access.items()}}
        op_records.append(OpRecord(
            name=k.name, kind="fused" if k.fused else first.kind, phase=first.phase, layer=first.layer,
            units=sorted(set(k.units) | ({INTERCONNECT} if k.uses_network else set())), compute_fmt="/".join(fmts), flops=sum(wl.ops[i].flops for i in k.ops),
            time_s=t, start_s=s, energy_j=sum(op_energy.values()), bound_by=b,
            utilization=(k.useful_s / fk) / t if t > 0 else 0.0, terms_s=report_terms, bytes_by_level=bytes_by,
            energy_by_component=dict(op_energy), collective_by_link=network_paths, bytes_by_link=link_bytes,
            missing_energy=tuple(sorted(k.missing_energy)) if metric_coverage else (),
            ops=[wl.ops[i].name for i in k.ops] if k.fused else [],
            notes=sorted(set(k.notes) | {f"serial kernel: the staging copy in {st} pipelined with the {hm} stream (max "
                                          f"of the two, not their sum; both accesses still priced)"
                                          for st, hm in k.pipelined_staging.items()}),
            models=k.models, mapper="/".join(sorted(k.mappers)), indexed_read_service=indexed_service,
            backends=dict(k.backend_used), clock_factor=fk, pipelined_staging=dict(k.pipelined_staging),
            physical_floor=floor_detail,
            tile_plans=k.tile_plans, mapping_fallbacks=k.mapping_fallbacks,
            native_gemms=[wl.ops[i].name for i in k.ops if wl.ops[i].kind == "matmul"
                          and (wl.ops[i].name in k.tile_plans or k.name in k.tile_plans)],
            vector_mapping_fallbacks=k.vector_mapping_fallbacks,
            vector_search_members=tuple(k.vector_search_members),
            mapped_traffic=k.access if k.tile_plans or k.vector_search_members or paged_groups else {},
            addressed_request_order={level: tuple(commands) for level, commands in k.addressed_request_order.items()},
            stationary_register_loads=k.stationary_register_loads,
            memory_completion=memory_detail, path_costs=local_paths,
            operand_ingress={unit: {**fields, "seconds": fields["seconds"] / fk,
                                    "effective_bytes_per_s": fields["effective_bytes_per_s"] * fk,
                                    "active_bytes_per_s": fields["active_bytes_per_s"] * fk}
                             for unit, fields in k.operand_ingress.items()}))
        # The summary keeps its network bucket, while each kernel and clock
        # domain retain the specific wire or converter that bound the result.
        category = INTERCONNECT if b in k.clock_network_terms else b
        time_by[category] = time_by.get(category, 0.0) + t
        for u in k.units:
            busy[u] = busy.get(u, 0.0) + t
        if k.uses_network and INTERCONNECT not in {unit.name for unit in hw.compute}:
            busy[INTERCONNECT] = busy.get(INTERCONNECT, 0.0) + t
    if launch_extra > 0:
        time_by["launch"] = launch_extra

    n_t = {m.name: 0 for m in hw.memory}
    for r in res_records:
        if r.tensor not in internal:
            n_t[r.level] += 1
    moved = {m.name: 0.0 for m in hw.memory}
    for k in kernels:
        for l, per in k.access.items():
            moved[l] += sum(tr.bytes for tr in per.values())
        for level, amount in k.rank_copy_stats.items():
            moved[level] += amount
    for level in hw.memory:
        reservations = [workspace.get(level.name, 0.0) for workspace in mapper_workspace.values()]
        if reservations:
            peak = sum(reservations) if concurrent_workspace else max(reservations)
            scratch[level.name] = scratch.get(level.name, 0.0) + peak
    events = {}
    region_ends = []
    if any(kernel.region_workspace for kernel in kernels):
        run_at(f, f_off=clock_off, finish_times=region_ends)
    for kernel, start, end in zip(kernels, starts, region_ends):
        for key, amount in kernel.region_workspace.items():
            timeline = events.setdefault(key[0], Counter())
            timeline[start] += amount
            timeline[end] -= amount
    for name, timeline in events.items():
        live = peak = float()
        for _, change in sorted(timeline.items()):
            live += change
            peak = max(peak, live)
        scratch[name] = scratch.get(name, 0.0) + peak
    if replaying:
        check_capacity(hw, used, staging, scratch, peer_bytes, wafer_resident_excess)
    levels = [LevelUsage(m.name, m.location, level_capacity(hw, m), used[m.name], n_t[m.name], moved[m.name],
                         energy.get(f"memory:{m.name}", 0.0), staging.get(m.name, 0.0), scratch.get(m.name, 0.0))
              for m in hw.memory]
    if wafer is not None:
        regions = len(wafer.nodes)
        for level in levels:
            # The final scratch includes the mapped kernels' bank workspace.
            occupied = reticle_occupancy.get(level.name) or [float()]
            level.busiest_reticle_bytes = max(occupied) + (level.reserved_staging_bytes +
                                                           level.reserved_scratch_bytes) / regions
            level.reticle_capacity_bytes = level.capacity_bytes / regions

    power = chip_e / span
    die_energy = die_at(f, span)
    if window_points and network_levels and (rank_wire or rank_endpoint):
        on_die_j = math.fsum(j for component, j in die_energy.items() if component != INTERCONNECT)
        on_die_j += peak_network_and_sram_j(span, float(link_die_fraction or 0))
    else:
        on_die_j = sum(die_energy.values()) + sram_standby_j(span)
    p_die = on_die_j / span + (static_on_die - full_window_idle_w)
    density_area = area
    if grid_result and grid_on_logic:
        p_die = grid_result["active_supplied_die_power_w_per_rank"]
        density_area = grid_result["die_area_mm2"]
    elif pdn_results:
        p_die += math.fsum(pdn_results[die["name"]]["active_grid_loss_w_per_rank"]
                           for die in hw.meta["fabric"]["dies"]
                           if die["role"] == "logic" and die["name"] in pdn_results)
    tokens = int(wl.tokens_per_step)               # SYSTEM-wide (ir.py); ops are one chip's share
    legacy = wl.meta.get("tokens_per_step_system")
    if legacy is not None and int(legacy) != tokens:
        warnings.append(f"Workload.tokens_per_step = {tokens} but meta['tokens_per_step_system'] = {int(legacy)}: "
                        f"ir.py makes tokens_per_step the system-wide count; using the meta value (a builder from "
                        f"before that contract)")
        tokens = int(legacy)
    dp = int(_parallelism(wl).get("dp", _PAR.dp))
    sc = wl.meta.get("scenario")
    batch_system = int(sc["batch"]) if isinstance(sc, dict) and sc.get("batch") is not None else wl.batch * dp
    options = {
        "mapper": mapper if isinstance(mapper, (str, type(None))) else
        (dict(mapper) if isinstance(mapper, Mapping) else getattr(mapper, "name", repr(mapper))),
        **({"pool_reserved_bytes": peer_bytes} if peer_bytes else {}),
        **({"pool_reserved_regions": peer_regions} if peer_regions else {}),
        **({"board_power_reserve_w": _board_power_reserve_w} if _board_power_reserve_w else {}),
        "mappers_used": sorted(mapper_cache), "mapper_options": mapper_options, "overlap": overlap,
        "comm_overlap": comm_overlap, "priority": list(priority or DEFAULT_PRIORITY), "pin": dict(pin or {}),
        "placement": list(placement or ()),
        "thermal_policy": policy, "link_die_fraction": link_die_fraction, "fmt_fallback": fmt_fallback,
        "unit_for": unit_for, "chips": n_chips, "include_latency": include_latency, "launch_mode": launch_mode,
        "reserve_shared_ports": reserve_shared_ports,
        "weight_prefetch": prefetcher.summary() if prefetcher is not None else None,
        "array_clock_gating": _acg_summary,
        "weight_unpack": {"pairs": [list(p) for p in weight_unpack or ()], "removed_ops": len(unpacked_ops)},
        "fusion_patterns": list(hw.fusion.patterns or []), "fusion_overlap": dict(hw.fusion.overlap),
        "mapping_cache": cache_stats,
        "backends": {sl: be[sl].name for sl in SLOTS},
        "link_activity": link_act_used,
    }
    prov: Dict[str, Any] = {"hardware": hw.name, "hardware_sources": hardware_sources(hw),
                            "workload": wl.name, "workload_meta": dict(wl.meta)}
    if mapping_decisions:
        prov["mapping_decisions"] = mapping_decisions
    for target, is_dram in (("addressed_sram", False), ("addressed_dram", True)):
        selected = {name: layout for name, layout in layouts.items() if bool(_level(hw, layout.tier).dram_timing) == is_dram}
        occupied = {name: regions for name, regions in addressed_occupancy.items()
                    if bool(_level(hw, name).dram_timing) == is_dram}
        if not occupied:
            continue
        prov[target] = {
            "allocations": {name: {"tier": layout.tier, "rule": layout.field, "extent_bytes": layout.extent,
                                    "slices": [dataclasses.asdict(item) for item in layout.slices],
                                    "base_bytes_by_region": dict(layout.bases),
                                    "bytes_by_region": dict(layout.bytes_by_region())} for name, layout in selected.items()},
            "occupied_bytes_by_region": occupied,
            "capacity_bytes_per_region": {name: level_capacity(hw, _level(hw, name)) / len(regions)
                                          for name, regions in occupied.items()},
        }
    coverage_receipt = mapper_options.get("coverage_receipt", False)
    if type(coverage_receipt) is not bool:
        raise EvaluationError("options.mapper_options.coverage_receipt must be a boolean")
    if mapping_coverage == "all" or constraints or coverage_receipt:
        from vlsr.mapping_control import operation_coverage

        selected = None if mapping_coverage == "all" or coverage_receipt else constraints
        prov["operation_coverage"] = operation_coverage(
            wl, op_records, selected=selected, coverage=mapping_coverage if coverage_receipt else None,
            hardware=hw if coverage_receipt else None)
    activity = _projection_gemv_activity(hw, wl, op_records)
    if activity:
        prov["projection_gemv_activity"] = activity
    if "build_options" in wl.meta or "build_options_stated" in wl.meta:
        # workloads.builders.BuildOptions in effect, and which of them the caller stated (CLI / YAML)
        prov["build_options"] = {"effective": wl.meta.get("build_options"),
                                 "stated": wl.meta.get("build_options_stated", {})}
    if any(op.tile_plans for op in op_records):
        from vlsr.mappers.accelforge import ACCELFORGE_COMMIT, ACCELFORGE_VERSION

        prov["accelforge"] = {"version": ACCELFORGE_VERSION, "commit": ACCELFORGE_COMMIT}
    if provenance:
        if "git" not in _GIT_CACHE:
            _GIT_CACHE["git"] = git_info()
        prov["git"] = _GIT_CACHE["git"]
        prov["tools"] = tool_versions()
    model_status = {
        "residency": {"model": "whole tensors, nearest eligible level with room, class priority "
                               f"{list(priority or DEFAULT_PRIORITY)} then traffic per byte"
                               + ("; materialized inference scratch reuses per-tier slots across ordered lifetimes"
                                  if any(r.storage_slot for r in res_records) else "")
                               + ("; staging reserves physical buffers; fused scratch is the largest live banked tile set"
                                  if hw.capabilities.installation else ""),
                      "status": UNVALIDATED},
        "schedule": {"model": "list schedule in dependency order; units overlap only if concurrent_with; " + (
                              "concurrent kernels that use a shared memory port take it in turn"
                              if reserve_shared_ports or hw.meta.get("_clock_bridges") else
                              "no memory-bandwidth contention between concurrent kernels"), "status": UNVALIDATED},
        "launch": {"model": (f"{launch_mode}: host issue queue, launch_overhead_us {launch_us} per "
                             f"{'kernel (max over its units)' if launch_mode == 'eager' else 'step (one graph launch)'}"
                             + (f"; not stated on {unstated_launch}" if unstated_launch else "")
                             if launch_us else "not modelled (no unit states launch_overhead_us)"),
                   "status": UNVALIDATED},
        "thermal": {"model": (f"{th_be.name}: {getattr(th_be, 'model', '')}; policy {policy}: uniform clock and "
                              f"bandwidth scaling, energy per op on each unit's vf_curve where stated (held where "
                              f"none is), not below the curve's lowest clock"
                              if thermal_checked else f"unchecked ({th_reason if thermal_detail.get('status', 'unchecked') == 'unchecked' else thermal_detail['status']})"),
                    "status": getattr(th_be, "validation", UNVALIDATED)},
        "power_attribution": {"model": ("typed ledger rows assigned to package blocks or outside the package"
                                        if generated_thermal is not None else "whole power per unit, level and link, placed on package.thermal_stack by "
                                        "meta.thermal_attribution.power_keys (off_stack where it says so)"
                                        if generated_thermal is None and th_scope == "stack" and thermal_checked else
                                        "compute + on_die/stacked_3d memory + links to them + package static power; "
                                        f"other links and the interconnect at link_die_fraction={link_die_fraction}"),
                              "status": UNVALIDATED},
        "static_power": {"model": (f"package.static_power_w {static_w:.6g} W x step time"
                                   + (f" (static_power_w {pk.static_power_w:g} W + {pk.static_power_w_per_c:g} W/C x "
                                      f"({pk.die_temp_c:.4g} - {pk.static_power_ref_c:g}) C)"
                                      if pk.static_power_w_per_c and pk.die_temp_c is not None else "")
                                   if static_w is not None else
                                   "sum of stated leakage_w x step time" if leak_total else
                                   "not modelled (package.static_power_w not stated)"), "status": UNVALIDATED},
        "latency": {"model": "causal first/last memory beat completion alongside resource service" if include_latency else
                    "not modelled (include_latency off)", "status": UNVALIDATED},
        "link_energy": {"model": ("per bit: fixed_pj_per_bit + activity x switching_pj_per_toggle where a link splits "
                                  "its energy (activity: the workload's per tensor where given, else the link's "
                                  "characterized one), else energy_pj_per_bit at the characterized activity; lane "
                                  "leakage x lanes as static power where stated; reads from a drives_link level "
                                  "charge its attached link only the host-side receiver share"), "status": UNVALIDATED},
        "power_limit": {"model": (f"package.power_limit_w {power_limit} W per {limit_scope}: "
                                  "actual demand and solved static power at the scheduled shared clock"
                                  if generated_thermal is not None and power_limit is not None else
                                  f"package.power_limit_w {power_limit} W per {limit_scope}: compute clock (and "
                                  f"per_unit levels) lowered until {limit_scope} power fits, to the units' "
                                  f"power_limited_freq_ghz where stated; HBM, shared levels and links keep their "
                                  f"clocks; energy per op on each unit's vf_curve (held where none is stated)"
                                  if power_limit is not None else "not modelled"), "status": UNVALIDATED},
        "min_kernel": {"model": (f"kernel time >= kernels x min_kernel_us {dict(sorted(min_us.items()))}" if min_us
                                 else "not modelled (no unit states min_kernel_us)"), "status": UNVALIDATED},
        "stack": {"model": (f"software stack {profile.name}: kernels and bytes per unfused IR op from "
                            f"{profile.path or 'the given profile'}"
                            + (f"; {profile.step_kernels} kernels per step outside the IR, "
                               f"{profile.step_kernel_us:g} us each on the GPU (no energy charged)"
                               if profile.step_kernels else "") if profile is not None else
                            "none: one kernel and the compulsory bytes per IR op"), "status": UNVALIDATED},
    }
    crossing_styles = {bridge.style for bridge in hw.meta.get("_clock_bridges", {}).values()}
    if ASYNC_FIFO in crossing_styles:
        warnings.append("FIFO timing, area and enabled power use an isolated routed Nangate45 reference. "
                        "Installed routing, absolute rail energy and system metastability are unqualified.")
    if crossing_styles - {ASYNC_FIFO}:
        warnings.append("Clock handoff area and energy use pre-layout Nangate45 characterization. "
                        "Routing, clock distribution and metastability reliability are unqualified.")
    # clocks as the kernels ran them: time-weighted per unit (and overall), and the lowest
    clock_eff: Dict[str, float] = {}
    clock_min: Dict[str, float] = {}
    for u in hw.compute:
        if u.direct_rate:
            continue
        ran = [(k_factor(i, f), durs[i]) for i, k in enumerate(kernels) if u.name in k.units and durs[i] > 0]
        tot = sum(d_ for _, d_ in ran)
        clock_eff[u.name] = u.freq_ghz * (sum(fk_ * d_ for fk_, d_ in ran) / tot if tot > 0 else f)
        clock_min[u.name] = u.freq_ghz * (min(fk_ for fk_, _ in ran) if ran else f)
    all_t = sum(durs)
    f_weighted = sum(k_factor(i, f) * durs[i] for i in range(len(kernels))) / all_t if all_t > 0 else f
    physical_floor = floor_stage.result(cache_accounting) if floor_stage else None
    if floor_boundary is not None and profile is not None:
        physical_floor = {"seconds": None, "reason": "A software stack profile can substitute compiled operations."}
    terms = {
        "static_power": use_static and not static_missing and not idle_temperature_missing and not metric_coverage.get("idle_power"),
        "launch": "launch" not in skip_terms and not unstated_launch,
        "latency": bool(include_latency),
        "staging": "staging" not in skip_terms,
        "thermal": thermal_checked,
        "power_limit": power_limit is not None,
        "min_kernel": "min_kernel" not in skip_terms and not no_floor,
        "kernel_fixed": "kernel_fixed" not in skip_terms,
        "stack": profile is not None,
    }
    completion_missing = local_missing | collective_missing
    completion_estimated = local_estimated | collective_estimated
    completion_status = (("incomplete" if completion_missing else "complete")
                         if include_latency or completion_missing & unpublished else "disabled")
    sides = {} if completion_status == "disabled" else completion_sides(
        local_missing, local_estimated if include_latency else (),
        collective_missing, collective_estimated if include_latency else ())
    report = Report(
        model_status=model_status,
        _compact_memory_trace=not provenance and not range_metrics,
        hardware=hw.name, workload=wl.name, phase=scenario_phase(wl), batch=wl.batch, seq_len=wl.seq_len,
        tokens_per_step=tokens, chips=n_chips, step_time_s=span, chip_energy_j=chip_e, system_energy_j=sys_e,
        tokens_per_s=tokens / span, tokens_per_j=tokens / sys_e if sys_e > 0 else None,
        j_per_token=sys_e / tokens if tokens else None, power_w=power, system_power_w=power * n_chips + installed_idle_j / span,
        power_on_die_w=p_die,
        power_density_w_mm2=p_die / density_area if density_area is not None and density_area > 0 else None,
        throttle_factor=f_weighted,
        thermal_policy=policy, feasible=feasible, time_by_component=time_by, energy_by_component=energy,
        unit_busy_s=busy, ops=op_records, residency=res_records, levels=levels, warnings=warnings,
        provenance=prov, options=options, excludes=excludes, thermal_checked=thermal_checked,
        launch_overhead_s=launch_extra, pipeline=pipeline, terms=terms,
        batch_system=batch_system, dp_replicas=dp, thermal_detail=thermal_detail, _off_core_clock_factor=clock_off,
        effective_clock_ghz=clock_eff, min_clock_ghz=clock_min, clock_limited_by=clock_by,
        clock_domains=report_domains(hw, clock_eff, clock_min, set(bounds),
                                     logic=(f_weighted, min((k_factor(i, f) for i in range(len(kernels))), default=f)),
                                     memory=f if clock_off is None else clock_off, energy=energy, step_s=span,
                                     tree_charge=charged_summary(tree_rows, span) if tree_rows else None,
                                     use_static=use_static, enabled_clock_factor=enabled_clock_factor,
                                     enabled_memory_factor=enabled_memory_factor),
        clock_bandwidth_paths=hw.meta.get("fabric", {}).get("bandwidth_paths", {}),
        power_limit_w=power_limit, host_issue_s=host_issue, gpu_busy_fraction=busy_s / span if span > 0 else 0.0,
        kernels_per_step=sum(k.n_kernels for k in kernels) + (step_pre[0] if step_pre else int()), host_syncs=n_syncs,
        stack=profile.name if profile is not None else None, idle_unused_levels_w=unused_w,
        pipeline_idle_w={
            **idle_w,
            **{f"static:{name}": watts for name, watts in step_clock_w(f).items()},
        } if pipeline_records else {},
        infeasibility_reasons=infeasibility_reasons, path_costs=wafer.path_costs() if wafer else {},
        metric_coverage=metric_coverage, board_power_constraint=unchecked_cap, thermal_constraint=unchecked_thermal,
        physical_floor=physical_floor, missing_energy=tuple(sorted(missing_energy)),
        hardware_cache=cache_accounting.report() if cache_accounting else {},
        unpublished_inputs=hw.meta.get("unpublished_inputs", {}),
        _dynamic_energy_j=math.fsum(dyn_at(f, span).values()) if unpublished else None,
        memory_completion={"status": completion_status,
                           "missing": sorted(completion_missing),
                           **({"estimated": sorted(completion_estimated - completion_missing)}
                              if include_latency and completion_estimated - completion_missing else {}),
                           **sides,
                           **({"qualification": "unavailable", "unpublished": sorted(completion_missing & unpublished),
                               "timing_scope": "nominal timing at stated service ceilings"}
                              if completion_missing & unpublished else {}),
                           "mapped_boundary_kernels": sum(bool(k.mapped_boundaries) for k in kernels),
                           **({"analytical_query_tile_kernels": sum(bool(k.attention_phases) for k in kernels)}
                              if any(k.attention_phases for k in kernels) else {}),
                           "added_kernel_s": sum(terms.get("memory_completion", float()) for terms in all_terms)})

    if scheduled_trace is not None:
        report._scheduled_heat = scheduled_trace

    if not (pricing_only or product_repricing() or range_metrics or _crossing_probe.get()) and any(
            m.dram_timing for m in hw.memory):
        from vlsr.dram_timing import summarize_dram_service

        report.dram_timing = summarize_dram_service(hw, kernels, all_terms)

    if not pricing_only and not range_metrics:
        from vlsr.dispatch import dispatch_term
        from vlsr.fixed_operation_time import hardware_terms

        ports = all_terms if layouts else reserved_resource_times(all_terms)
        visibility_delta = None
        if visibility_schedule is not None:
            without_signal, _ = _schedule(hw, kernels, durs, comm_overlap, with_launch=not controlled,
                                          launch_mode=launch_mode, sync_s=sync_s, step_pre=step_pre, resource_times=ports,
                                          region_capacity=capacity_by_region)
            visibility_delta = stage_time - without_signal
        fixed = hardware_terms(hw, kernels, report, k_factor, f, include_latency, handoff_edges, visibility,
                               visibility_delta)
        receipt = hw.meta.get("asserted_inputs", {}).get("dispatch.host_submit_time")
        if receipt is not None and dispatch_s is not None and _dispatch_enabled:
            fixed["launch_dispatch"] = {
                "status": "charged", "style": f"asserted_software_{launch_mode}",
                "event_count": 1 if launch_mode == "graph" else report.kernels_per_step,
                "event_unit": "kernel launch", "host_busy_s": host_issue, "exposed_s": launch_extra,
                "stage_seconds": {"host_submission_s": dispatch_s}, "missing": [],
                "asserted": {"dispatch.host_submit_time": receipt},
                "scope": "The design schedule includes this asserted software submission time.",
            }
        elif controlled:
            from functools import partial

            schedule = partial(_schedule, region_capacity=capacity_by_region)
            fixed["launch_dispatch"] = dispatch_term(
                hw, kernels, durs, stage_time, schedule, ports, comm_overlap, control_model,
                enabled=_dispatch_enabled, bubble=pipeline["bubble_factor"], visibility=visibility_schedule)
        elif "launch" in skip_terms:
            fixed["launch_dispatch"] = {"status": "disabled", "style": "legacy", "missing": []}
        elif host_issue or n_syncs:
            fixed["launch_dispatch"] = {"status": "priced proxy", "style": f"legacy_{launch_mode}",
                                        "event_count": report.kernels_per_step, "event_unit": "kernel launch",
                                        "host_busy_s": host_issue, "exposed_s": launch_extra, "missing": []}
        else:
            fixed["launch_dispatch"] = {"status": "incomplete", "style": "unknown",
                                        "missing": ["options.control.style"]}
        report.fixed_operation_time = fixed
        if controlled and (declared_stack is not None or (control is None and
                (any(unit.launch_overhead_us is not None for unit in hw.compute) or hw.fusion.launch_overhead_us))):
            software_options = {**call_opts, "stack": declared_stack, "control": None,
                                "_physical_timing": False, "_dispatch_enabled": True}
            software_options["exclude_terms"] = tuple(dict.fromkeys((*exclude_terms, "launch")))
            if _dispatch_enabled:
                software = evaluate(hw, wl, **software_options, provenance=False, _fixed_plan=None)
                report.software_control = {"scope": "Legacy software/control scenario",
                                           "legacy_host_pricing": "disabled",
                                           "stack": software.stack, "launch_mode": launch_mode,
                                           "step_time_s": software.step_time_s, "host_busy_s": software.host_issue_s,
                                           "host_syncs": software.host_syncs, "launches": software.kernels_per_step,
                                           "exposed_s": software.launch_overhead_s}
    if _fixed_plan is not None and not replaying:
        active = {key for terms in all_terms for key, value in terms.items() if value}
        active.update(f"link:{name}" for k in kernels for name in k.collective_by_link)
        active.update(name for k in kernels for name in k.banked_link_payloads)
        for level in hw.memory:
            if level.name in touched:
                active.update(f"link:{name}" for name in (*link_path(level), *(level.request_path or ())))
        if physical_floor:
            active.update(row["resource"] for row in physical_floor.get("resources", {}).values()
                          if row["required_work"])
        _fixed_plan.plan.activity = {"resources": active, "vector": dict(used_vector)}
        limits = {"clock_limited_by": clock_by, "thermal_checked": thermal_checked}
        if power_limit is not None and not dram_energy_unqualified:
            required_w = thermal_detail.get("board_cap_required_w_per_rank", thermal_detail.get("board_power_w_per_rank"))
            if required_w is None:
                required_w = board_demand(f, span, durs)
            limits["package.power_limit_w"] = power_limit - required_w
        if "w_per_mm2" in thermal_detail and hw.thermal.max_w_per_mm2 is not None:
            limits["thermal.max_w_per_mm2"] = hw.thermal.max_w_per_mm2 - thermal_detail["w_per_mm2"]
        for region, value in (thermal_detail.get("tj_c", {}) if not dram_energy_unqualified else {}).items():
            budget = thermal_detail.get("tj_max_c", {}).get(region)
            if budget is not None:
                limits[f"thermal.tj_max_c.{region}"] = budget - value
        _fixed_plan.plan.limits = limits

    report.term_coverage = _term_coverage(hw, report.terms, use_static, static_w, kernels, stated_launch, min_us,
                                          skip_terms)

    # ---- static power at the thermal model's junction temperature (fixed point) ------------
    if tj_now is not None:
        return _static_power_at_tj(hw, source_workload, tj_now, dict(call_opts, assumption_sensitivity=assumption_sensitivity,
                                                         provenance=provenance, _fixed_plan=_fixed_plan))

    if range_metrics:
        return report

    # ---- assumptions this run used, and the result's sensitivity to each -------------------
    if pricing_only or product_repricing():
        report.validation_status = validation_status(report)
        return report
    used_records = _records_used(hw, wl, report, kernels, needs_fraction=bool(needs_fraction),
                                 places_residual=bool(residual_static))

    def thermal_sensitivity():
        """Replay options for one diagnostic, with its own assessment budget.

        Perturbed replays never spend the budget of the assessment they describe: later solves of that
        assessment, such as DRAM refresh-band repricing, see the same budget whether or not diagnostics run.
        """
        if generated_thermal is None:
            return {}
        from vlsr.thermal import assessment_budget

        return {"_base_report": report, "_budget": assessment_budget()}

    entries = stated_assumptions(hw, used_records)
    if entries and assumption_sensitivity:
        with isolate_mapped_reports():
            sens = sensitivity(hw, source_workload, params=[e["path"] for e in entries], **thermal_sensitivity(),
                               **dict(call_opts, provenance=False, assumption_sensitivity=False))
        for e in entries:
            r_ = sens.get(e["path"], {})
            e["d_log_tokj"] = r_.get("tokens_per_j")
            e["d_log_toks"] = r_.get("tokens_per_s")
            if "error" in r_ or "note" in r_:
                e["note"] = r_.get("error") or r_.get("note")
            for metric, reason in (("d_log_tokj", "energy unavailable"), ("d_log_toks", "throughput unavailable")):
                if e[metric] is None:
                    e[metric] = "not computable: " + str(e.get("note") or reason)
            e["exercised"] = any(isinstance(x, float) and x != 0.0 for x in (e["d_log_tokj"], e["d_log_toks"]))
    elif entries:
        for e in entries:
            e.update(d_log_tokj=NOT_COMPUTED, d_log_toks=NOT_COMPUTED, exercised=None)
    report.assumptions_used = entries
    if _compute_defaults:
        from vlsr.fixed_plan import independent_evaluation
        from vlsr.hardware_provenance import declared_defaults

        defaults = declared_defaults(hw, used_records)
        if defaults:
            numeric_paths = [path for path, entry in defaults.items() if "alternatives" not in entry]
            sensitivity_options = dict(call_opts, provenance=False, assumption_sensitivity=False,
                                       _compute_defaults=False, _compute_assertions=False)
            with independent_evaluation(), isolate_mapped_reports():
                changes = sensitivity(hw, source_workload, params=numeric_paths, rel=_DEFAULT_SENSITIVITY_REL,
                                      **thermal_sensitivity(), **sensitivity_options) if numeric_paths else {}
                for path, entry in defaults.items():
                    if "alternatives" in entry:
                        trials = {}
                        for label, edits in entry["alternatives"].items():
                            try:
                                scenario = evaluate(apply_overrides(hw, edits), source_workload, **sensitivity_options)
                            except (EvaluationError, KeyError, ValueError) as exc:
                                trials[label] = {"overrides": edits, "error": str(exc)}
                            else:
                                if scenario.feasible is not True:
                                    trials[label] = {"overrides": edits, "error": "Trial feasibility is unavailable."}
                                    continue
                                reference = {(op.name, tuple(op.ops)): op.time_s for op in report.ops}
                                matched = [(op.name, op.time_s - reference[key]) for op in scenario.ops
                                           if (key := (op.name, tuple(op.ops))) in reference]
                                largest = max(matched, key=lambda row: abs(row[1]), default=(None, None))
                                trials[label] = {
                                    "overrides": edits, "step_time_s": scenario.step_time_s,
                                    "step_time_change_s": scenario.step_time_s - report.step_time_s,
                                    "tokens_per_s_change_fraction": (scenario.tokens_per_s / report.tokens_per_s - 1
                                                                     if report.tokens_per_s else None),
                                    "matched_kernels": len(matched),
                                    "largest_kernel_change": {"name": largest[0], "time_change_s": largest[1]},
                                }
                        changes[path] = {"trials": trials}
            report.default_assumptions = [
                {"path": path, **entry, "sensitivity": changes[path]} for path, entry in defaults.items()]
        if bridge_hosts and not _crossing_probe.get():
            from vlsr.clock_domains import ESTIMATE_SCOPE, cell_clock_limit_ghz
            from vlsr.derivations.pulp_fifo import SCOPE as FIFO_SCOPE

            trial_arms = {"lower": 1 - _DEFAULT_SENSITIVITY_REL, "upper": 1 + _DEFAULT_SENSITIVITY_REL}
            extrapolated = {component for component, bridge in bridge_hosts.items() if bridge.width_extrapolated}

            def bridge_assumption(name, selected, *, service, power, basis):
                switch_j = sum(energy.get(component, 0.0) for component in selected)
                idle = sum(
                    bridge.leakage_w + bridge.idle_clock_w * bridge_clock_factor(
                        hw, bridge, enabled_clock_factor, enabled_memory_factor)
                    for bridge in (bridge_hosts[component] for component in selected)
                ) if use_static else 0.0
                throughput, efficiency = {}, {}
                for arm, factor in trial_arms.items():
                    trial_span = span
                    if service and selected:
                        scaled = dict.fromkeys(selected, factor)
                        repriced = [_kernel_terms(hw, kernel, k_factor(index, f), overlap, mem_be, clock_off,
                                                  diagnostics=False, clock_service=scaled, placed_memo=placed_memo)
                                    for index, kernel in enumerate(kernels)]
                        arm_times = [row[0] for row in repriced]
                        arm_terms = [row[1] for row in repriced]
                        trial, _ = _schedule(hw, kernels, arm_times, comm_overlap, True, launch_mode, sync_s,
                                             step_pre, resource_times=arm_terms if layouts else reserved_resource_times(arm_terms),
                                             visibility=visibility_schedule, serial=serial, region_capacity=capacity_by_region)
                        trial_span = max(trial * pipeline["bubble_factor"],
                                         (physical_floor or {}).get("seconds") or 0.0)
                    trial_j = chip_e + static_total * (trial_span - span)
                    if power:
                        trial_j += (factor - 1) * (switch_j + idle * trial_span)
                    throughput[arm] = span / trial_span - 1
                    efficiency[arm] = chip_e / trial_j - 1 if trial_j > 0 and not metric_coverage.get("step_energy") else None
                return {"path": f"clock_handoff.{name}", "kind": "default_assumption",
                        "source_class": "local_characterization", "value": UNCHANGED_RATE, "basis": basis,
                        "sensitivity": {"tokens_per_s_change_fraction": throughput,
                                        "tokens_per_j_change_fraction": efficiency,
                                        "scope": "Fixed mapping and clock policy. Perturbation, not a confidence interval."}}

            groups = defaultdict(set)
            for key, bridge in hw.meta["_clock_bridges"].items():
                groups[bridge.style, key[2] if len(key) > 2 else None].add(bridge_component(key))
            for (style, traffic), selected in groups.items():
                suffix = f".{traffic}" if traffic else ""
                timing_scope = (FIFO_SCOPE if style == ASYNC_FIFO else
                                f"{ESTIMATE_SCOPE} Mapped cell timing through {cell_clock_limit_ghz():g} GHz.")
                report.default_assumptions.extend((
                    bridge_assumption(f"word_service{suffix}", selected, service=True, power=False,
                                      basis=f"{timing_scope} {service_basis(style)}"),
                    bridge_assumption(f"power{suffix}", selected, service=False, power=True, basis=power_basis(style)),
                ))
            if extrapolated:
                report.default_assumptions.append(bridge_assumption(
                    "width_extrapolation", extrapolated, service=True, power=True,
                    basis="Affine cell cost and modeled word service beyond 64 bits at the installed word width."))
        if report.clock_domains.get("placed_bus_handoffs"):
            from vlsr.clock_domains import BUS_SERVICE_SCOPE

            report.default_assumptions.append({"path": "clock_handoff.placed_bus_control", "value": "unknown",
                                               "kind": "default_assumption", "source_class": "design_budget",
                                               "basis": BUS_SERVICE_SCOPE, "sensitivity": {
                                                   "note": "No qualified service coefficient to perturb."}})
    if _compute_assertions and hw.meta.get("asserted_inputs"):
        replayed = provenance and not product_repricing()
        retained = _fixed_plan.plan if _fixed_plan is not None else None
        diagnostic_options = dict(call_opts, provenance=False, assumption_sensitivity=False,
                                  _compute_defaults=False, _compute_assertions=False)

        def attach_assertions(target, basis):
            from vlsr.asserted import sensitivities
            from vlsr.default_assumptions import isolated_default_diagnostic

            target.asserted = (isolated_diagnostic(isolated_default_diagnostic, sensitivities, hw, source_workload,
                                                   basis, diagnostic_options, retained=retained)
                               if replayed else hw.meta["asserted_inputs"])
            actual = (basis.fixed_operation_time or {}).get("launch_dispatch", {}).get("asserted", {})
            if visibility is not None and "handoff.visibility_s" in target.asserted:
                actual = {**actual, "handoff.visibility_s": visibility[2]}
            for path, receipt in actual.items():
                target.asserted[path] = {**target.asserted.get(path, {}), **receipt}

        if replayed and _selected_report_scope.get():
            # Temperature and refresh trials may replace this report: replay only the selected one.
            report.asserted = _PendingAssertions(_AssertionReplay(report, attach_assertions))
        else:
            attach_assertions(report, report)
    report.validation_status = validation_status(report)
    return report


def _records_used(hw: HardwareSpec, wl: Workload, r: "Report", kernels: Sequence[_Kernel],
                  needs_fraction: bool, places_residual: bool) -> set:
    """Spec records whose numbers this run read."""
    from vlsr.hardware_coverage import PACKAGE_STATIC_RESIDUAL_PATH

    used = {"system"}
    units = {u for k in kernels for u in k.units}
    used |= {f"compute.{u.name}" for u in hw.compute if u.name in units}
    for lv in r.levels:
        if lv.bytes_moved > 0 or lv.used_bytes > 0:
            used.add(f"memory.{lv.name}")
            lvl = _level(hw, lv.name)
            if lv.bytes_moved > 0:
                used.update(f"links.{name}" for name in link_path(lvl))
    if r.path_costs and hw.capabilities.installation.get("wafer_stitch"):
        used.add("links.wafer_stitch")
    if any(k.uses_network and k.net_s for k in kernels):
        used.add("system.interconnect")
        if hw.system.interconnect.link:
            used.add(f"links.{hw.system.interconnect.link}")
        for kernel in kernels:
            for name in kernel.collective_by_link:
                link = hw.links.get(name) or hw.links.get(f"fabric_{name}")
                if link:
                    used.add(f"links.{link.name}")
    if r.thermal_checked:
        used |= {"thermal", "package"}
        if needs_fraction:
            used.add("meta.thermal_attribution")
        if places_residual:
            used.add(PACKAGE_STATIC_RESIDUAL_PATH)
    if hw.package.static_power_w is not None:
        used.add("package")
    if any(k.fused for k in kernels) or any(op.fusion_group for op in wl.ops):
        used.add("fusion")
    return used


def _record_objects(hw: HardwareSpec) -> Dict[str, Any]:
    out: Dict[str, Any] = {f"compute.{u.name}": u for u in hw.compute}
    out.update({f"memory.{m.name}": m for m in hw.memory})
    out.update({f"links.{k}": l for k, l in hw.links.items()})
    out.update({"package": hw.package, "thermal": hw.thermal, "fusion": hw.fusion, "system": hw.system,
                "system.interconnect": hw.system.interconnect})
    return out


def _leaf_paths(obj: Any, key: str) -> List[str]:
    """Numeric leaves an assumption key names on one record: a field, ``field.key`` of a dict
    field, a whole dict field, ``derive.<param>`` of a derived link, or an fnmatch glob."""
    from fnmatch import fnmatchcase

    leaves: List[str] = []
    fields = ({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)} if dataclasses.is_dataclass(obj)
              else dict(obj))
    if key.startswith("derive.") and getattr(obj, "derived_from", None):
        return [key] if key.split(".", 1)[1] in obj.derived_from else []
    # a YAML key (``bandwidth``, ``capacity``, ``link_bandwidth``) names the field spec.py parses it into
    alias = _ALIASES.get(key, (None,))[0]
    if alias in fields and key not in fields:
        v = fields[alias]
        return [key] if isinstance(v, (int, float)) and not isinstance(v, bool) else []
    for name, v in fields.items():
        if name in ("source", "assumptions", "derived_from", "name"):
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                p = f"{name}.{kk}"
                if isinstance(vv, (int, float)) and not isinstance(vv, bool) and (
                        key in (name, p) or fnmatchcase(p, key)):
                    leaves.append(p)
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and (key == name or fnmatchcase(name, key)):
            leaves.append(name)
    return leaves


def stated_assumptions(hw: HardwareSpec, records: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Every `assumptions:` entry on the given records (all records if None), resolved to the
    dotted path(s) and value(s) it covers. One entry per assumption key."""
    objs = _record_objects(hw)
    ta = (hw.meta.get("thermal_attribution") or {})
    out: List[Dict[str, Any]] = []
    for rec, obj in objs.items():
        if records is not None and rec not in records:
            continue
        for key, why in (getattr(obj, "assumptions", None) or {}).items():
            leaves = _leaf_paths(obj, key)
            if not leaves:
                continue
            path = f"{rec}.{key}"
            vals = [get_path(hw, f"{rec}.{l}") for l in leaves]
            out.append({"path": path, "value": vals[0] if len(vals) == 1 else dict(zip(leaves, vals)),
                        "justification": why})
    if (records is None or "meta.thermal_attribution" in records) and ta.get("assumptions"):
        for key, why in ta["assumptions"].items():
            if key in ta:
                out.append({"path": f"meta.thermal_attribution.{key}", "value": ta[key], "justification": why})
    return out


_ENERGY_FIELDS = ("energy", "static_power", "leakage", "link_die_fraction", "activation_page_bytes")


def assumption_dependence(r: "Report") -> Dict[str, List[str]]:
    """Which headline metrics each stated assumption can move (from the field it covers):
    energy fields move tokens/J only; every other field moves time, and so both metrics."""
    out: Dict[str, List[str]] = {"tokens_per_j": [], "tokens_per_s": []}
    for a in r.assumptions_used:
        out["tokens_per_j"].append(a["path"])
        if not any(f in a["path"] for f in _ENERGY_FIELDS):
            out["tokens_per_s"].append(a["path"])
    return out


def validation_status(r: "Report") -> Dict[str, Any]:
    by = mapping_status_summary(r)
    dependent = assumption_dependence(r)
    exercised = [a for a in r.assumptions_used if a.get("exercised")]
    ranked = sorted(exercised, key=lambda a: -max(abs(_elasticity(a, "d_log_tokj")), abs(_elasticity(a, "d_log_toks"))))
    parts = [f"{k} {v:.0%} of kernel time" for k, v in sorted(by.items(), key=lambda kv: -kv[1])]
    if not r.assumptions_used:
        dep = "depends on no stated assumptions"
    elif all(a.get("exercised") is None for a in r.assumptions_used):
        dep = (f"uses {len(r.assumptions_used)} stated assumptions ({len(dependent['tokens_per_j'])} bear on tok/J, "
               f"{len(dependent['tokens_per_s'])} on tok/s; run with --sensitivity for their effect)")
    else:
        top = ", ".join(f"{a['path'].split('.', 1)[-1]} ({_fmt_d(a)})" for a in ranked[:3])
        dep = f"depends on {len(exercised)} assumptions" + (f"; largest: {top}" if top else "")
    line = "; ".join(parts) + "; " + dep
    if r.excludes:
        line += "; excludes " + ", ".join(e.split(" (")[0] for e in r.excludes)
    return {"kernel_time_by_status": by, "assumptions_exercised": len(exercised),
            "assumption_dependent": dependent,
            "assumptions_touched": len(r.assumptions_used), "top_assumptions": [a["path"] for a in ranked[:3]],
            "line": line}


def _elasticity(a: Mapping[str, Any], metric: str) -> float:
    """The computed elasticity, or 0 for a metric reported as not computable."""
    value = a.get(metric)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _fmt_d(a: Mapping[str, Any]) -> str:
    j, s_ = _elasticity(a, "d_log_tokj"), _elasticity(a, "d_log_toks")
    return f"{j:+.2f} on tok/J" if abs(j) >= abs(s_) else f"{s_:+.2f} on tok/s"


# ======================================================================================
# Overrides by dotted path, and sensitivity
# ======================================================================================

# YAML keys whose dataclass field has another name (spec.py parses them with units).
_ALIASES = {"capacity": ("capacity_bytes", parse_bytes), "bandwidth": ("bandwidth_bytes_per_s", parse_bandwidth),
            "link_bandwidth": ("link_bandwidth_bytes_per_s", parse_bandwidth)}


def _coerce(value: Any) -> Any:
    if isinstance(value, str):
        v = value.strip()
        for conv in (int, float):
            try:
                return conv(v)
            except ValueError:
                pass
        if v.lower() in ("true", "false"):
            return v.lower() == "true"
        if v.startswith(("[", "{")):
            return json.loads(v)
    return value


def _set_field(obj: Any, rest: List[str], value: Any) -> Any:
    if not rest:
        return value
    name = rest[0]
    if isinstance(obj, dict):
        new = dict(obj)
        new[name] = _set_field(obj.get(name, {}), rest[1:], value) if len(rest) > 1 else _coerce(value)
        return new
    if name in _ALIASES and len(rest) == 1 and hasattr(obj, _ALIASES[name][0]):
        fname, parse = _ALIASES[name]
        v = _coerce(value)
        return dataclasses.replace(obj, **{fname: parse(v)})
    if not hasattr(obj, name):
        raise KeyError(f"{type(obj).__name__} has no field {name!r}")
    cur = getattr(obj, name)
    if len(rest) == 1:
        v = _coerce(value)
        if isinstance(v, str) and name.endswith("_bytes_per_s"):
            v = parse_bandwidth(v)
        elif isinstance(v, str) and name.endswith("_bytes"):
            v = parse_bytes(v)
        if isinstance(cur, tuple) and isinstance(v, list):
            v = tuple(v)
        if isinstance(cur, (int, float)) and not isinstance(cur, bool) and isinstance(v, str):
            raise EvaluationError(f"{type(obj).__name__}.{name} is numeric; cannot set it to {v!r}")
        return dataclasses.replace(obj, **{name: v})
    return dataclasses.replace(obj, **{name: _set_field(cur, rest[1:], value)})


def set_path(hw: HardwareSpec, path: str, value: Any) -> HardwareSpec:
    """Return a copy of ``hw`` with one field changed.

    Paths: ``compute.<unit>.<field>[.<key>]``, ``memory.<level>.<field>`` (``capacity`` /
    ``bandwidth`` accept unit strings), ``links.<name>.<field>``, ``package.<field>``,
    ``thermal.<field>``, ``fusion.patterns``, ``system.chips``,
    ``system.interconnect.<field>`` (``link_bandwidth`` accepts units), ``meta.<key>...``.
    """
    parts = path.split(".")
    head = parts[0]
    if head in ("compute", "memory"):
        items = list(getattr(hw, head))
        for i, it in enumerate(items):
            if it.name == parts[1]:
                items[i] = _set_field(it, parts[2:], value)
                return dataclasses.replace(hw, **{head: items})
        raise KeyError(f"{head} has no entry named {parts[1]!r}")
    if head == "links":
        links = dict(hw.links)
        if parts[1] not in links:
            raise KeyError(f"no link {parts[1]!r}")
        if parts[2:3] == ["derive"]:
            if len(parts[3:]) != 1:
                raise KeyError(f"{path!r}: use links.<name>.derive.<input>")
            links[parts[1]] = _rederive(links[parts[1]], {parts[3]: _coerce(value)})
        elif parts[2:] == ["energy_pj_per_bit"] and _is_split(links[parts[1]]):
            links[parts[1]] = _rescale_link_energy(links[parts[1]], float(_coerce(value)))
        else:
            links[parts[1]] = _set_field(links[parts[1]], parts[2:], value)
        return dataclasses.replace(hw, links=links)
    if head == "system":
        if parts[1] == "interconnect":
            ic = hw.system.interconnect
            if parts[2:] == ["bandwidth"]:
                raise KeyError("system.interconnect.bandwidth is ambiguous: use link_bandwidth (one link, one "
                               "direction) or links_per_chip")
            ic = _set_field(ic, parts[2:], value)
            return dataclasses.replace(hw, system=dataclasses.replace(hw.system, interconnect=ic))
        return dataclasses.replace(hw, system=_set_field(hw.system, parts[1:], value))
    if head in ("package", "thermal", "fusion"):
        return dataclasses.replace(hw, **{head: _set_field(getattr(hw, head), parts[1:], value)})
    if head == "meta":
        return dataclasses.replace(hw, meta=_set_field(hw.meta, parts[1:], value))
    if head in ("name", "tech") and len(parts) == 1:
        return dataclasses.replace(hw, **{head: str(value)})
    raise KeyError(f"cannot set {path!r}")


_HOST_SHARE_CACHE: Dict[Any, float] = {}


def missing_energy_warning(missing_energy, metric_coverage):
    """The report warning for operations without an energy input, or None when every operation has one.

    Energy is unavailable only when the coverage records dynamic energy as missing; other recorded gaps (idle or
    board power, power delivery) leave the step energy computed, so the unpriced operations count as 0 J."""
    if not missing_energy:
        return None
    if missing := (metric_coverage or {}).get("dynamic_energy"):
        return "energy unavailable: missing " + ", ".join(missing)
    return "no energy given for: " + ", ".join(sorted(missing_energy)) + " (counted as 0 J)"


def read_host_share(link: LinkModel) -> Optional[float]:
    """Share of a link's per-bit energy a read from a drives_link level dissipates outside that
    level's I/O: the stated LinkModel.read_host_share, else for a derived link its receiver end
    (receiver + clocked receiver + capture flops) over fixed + activity x switching, from the same
    silicon.links design; None for a typed link that states none (charged in full)."""
    if link.read_host_share is not None:
        return link.read_host_share
    if not link.derived_from:
        return None
    key = tuple(sorted((k, repr(v)) for k, v in link.derived_from.items()))
    if key not in _HOST_SHARE_CACHE:
        from silicon.links import characterize_link_detailed

        p = {k: v for k, v in link.derived_from.items() if k not in ("kind", "tech")}
        _, d = characterize_link_detailed(link.name, link.derived_from["tech"], link.derived_from["kind"], **p)
        tot = d.e_per_bit_no_leak_pj
        host = d.e_clock_pj + d.e_receiver_pj + d.e_ff_pj        # the design's parts are per bit at its activity
        _HOST_SHARE_CACHE[key] = host / tot if tot > 0 else float()
    return _HOST_SHARE_CACHE[key]


def _is_split(link: LinkModel) -> bool:
    return link.fixed_pj_per_bit is not None and link.switching_pj_per_toggle is not None and link.activity is not None


def _rescale_link_energy(link: LinkModel, energy: float) -> LinkModel:
    """A link priced as fixed + activity x switching (every derived link) with its per-bit energy
    set to ``energy`` at its characterized activity: both components scale by energy / old, so
    the override takes effect (setting energy_pj_per_bit alone would be ignored by the pricing)."""
    old = link.fixed_pj_per_bit + link.activity * link.switching_pj_per_toggle
    r = energy / old if old else float()
    if not old and energy:
        raise KeyError(f"link {link.name!r} has zero energy to scale: set derive inputs or its components")
    return dataclasses.replace(
        link, energy_pj_per_bit=energy, fixed_pj_per_bit=link.fixed_pj_per_bit * r,
        switching_pj_per_toggle=link.switching_pj_per_toggle * r,
        coupling_pj_per_toggle=None if link.coupling_pj_per_toggle is None else link.coupling_pj_per_toggle * r,
        source=f"{link.source} | energy_pj_per_bit overridden to {energy:.6g} (fixed and switching x {r:.6g})")


def _rederive(link: LinkModel, overrides: Mapping[str, Any]) -> LinkModel:
    """Re-run silicon.links.characterize_link for a `derive:`d link with some inputs changed
    (``links.<name>.derive.<param>`` paths), keeping its YAML source and assumptions."""
    if not link.derived_from:
        raise KeyError(f"link {link.name!r} was not derived: no derive.* inputs to change")
    from vlsr.package_wires import characterize_design_link

    params = {k: v for k, v in link.derived_from.items() if k not in ("kind", "tech")}
    unknown = set(overrides) - set(params)
    if unknown:
        raise KeyError(f"link {link.name!r}: derive has no input(s) {sorted(unknown)}")
    params.update(overrides)
    new = characterize_design_link(name=link.name, tech=link.derived_from["tech"], kind=link.derived_from["kind"],
                                   lanes=link.lanes, **params)
    return dataclasses.replace(new, source=f"{link.source} | re-derived with derive {dict(overrides)}: {new.source}",
                               assumptions=dict(link.assumptions), read_host_share=link.read_host_share,
                               shared_directions=link.shared_directions)


def get_path(hw: HardwareSpec, path: str) -> Any:
    for receipt in hw.meta.get("asserted_inputs", {}).values():
        if receipt["field"] == path and "unit" in receipt:
            return receipt["value"]
    records = _record_objects(hw)
    record = max((name for name in records if path == name or path.startswith(name + ".")),
                 key=len, default="")
    obj: Any = records[record] if record else hw
    parts = path[len(record):].lstrip(".").split(".") if path != record else []
    i = 0
    while i < len(parts):
        p = parts[i]
        if p == "derive" and isinstance(obj, LinkModel):
            if not obj.derived_from:
                raise KeyError(f"{path}: link {obj.name!r} was not derived")
            obj = obj.derived_from
        elif isinstance(obj, (list, tuple)):
            obj = obj[int(p)]
        elif isinstance(obj, dict):
            obj = obj[p]
        else:
            if p in _ALIASES and not hasattr(obj, p):
                p = _ALIASES[p][0]
            obj = getattr(obj, p)
        i += 1
    return obj


def apply_fabric_overrides(definition, overrides, *, hw=None, retain_declaration=False):
    """Apply one override batch at the declaration, assertion, and compiled boundaries."""
    from vlsr.chip_names import normalize_hardware
    from vlsr.fabric import override_fabric, split_fabric_overrides
    from vlsr.spec import hardware_from_dict

    definition = normalize_hardware(definition)
    meta = hw.meta if hw is not None else {}
    assertion_fields = {path: path for path in definition.get("asserted", {})}
    assertion_fields.update({row["field"]: path for path, row in meta.get("asserted_inputs", {}).items()})
    assertions, declared, compiled = split_fabric_overrides(definition, overrides, assertion_fields)
    previous = meta.get("_fabric_compiled_overrides", ())
    # The density ceiling is a policy input. A sweep of that ceiling must
    # preserve the loaded device's mapper calibration and thermal backend.
    if hw is not None and not assertions and declared.keys() == {"thermal.max_w_per_mm2"}:
        density = _coerce(declared["thermal.max_w_per_mm2"])
        if density is not None and (type(density) not in (int, float) or not 0 < density < math.inf):
            raise EvaluationError("thermal.max_w_per_mm2 must be a finite positive number")
        compiled = {**declared, **compiled}
        declared = {}
    if hw is None or declared or assertions:
        if declared:
            definition = override_fabric(definition, declared)
        if assertions:
            definition = {**definition, "asserted": {
                path: {**row, "value": assertions[path]} if path in assertions else row
                for path, row in definition["asserted"].items()
            }}
        context = meta.get("asserted_context", {"serving": meta.get("_fabric_serving", False)})
        hw = hardware_from_dict(definition, **context)
        if meta.get("nominal_operation_timing"):
            from vlsr.range_defaults import nominal_hardware

            hw = nominal_hardware(hw)
        if retain_declaration:
            hw = dataclasses.replace(hw, meta={**hw.meta, "fabric_declaration": definition})
        edits = (*previous, *compiled.items())
    else:
        edits = compiled.items()
    protected = {
        f"meta.fabric.link_circuits.{name}"
        for name, circuit in hw.meta.get("fabric", {}).get("link_circuits", {}).items()
        if circuit.get("ethernet") == "40GBASE-KR4"
    }
    if protected:
        protected.update({"meta.fabric_rate_inputs", "meta.fabric_declaration", "meta.asserted_definition",
                          "meta._fabric_compiled_overrides"})
    for path, value in edits:
        if any(path == bound or path.startswith(bound + ".") or bound.startswith(path + ".")
               for bound in protected):
            raise EvaluationError(f"{path}: use the fabric attachment inputs to recompile 40GBASE-KR4 signaling")
        hw = set_path(hw, path, value)
    if (previous or compiled) and (retain_declaration or
                                   hw.meta.keys() & {"asserted_definition", "fabric_declaration", "fabric_rate_inputs"}):
        hw = dataclasses.replace(hw, meta={
            **hw.meta, "_fabric_compiled_overrides": (*previous, *compiled.items()),
        })
    return _validate_overrides(hw, overrides)


def apply_overrides(hw: HardwareSpec, overrides: Mapping[str, Any]) -> HardwareSpec:
    """Apply dotted-path overrides and re-validate the spec."""
    asserted = hw.meta.get("asserted_definition", {})
    retained = hw.meta.get("fabric_declaration")
    fabric = (asserted if asserted and hw.capabilities.installation
              else retained or hw.meta.get("fabric_rate_inputs"))
    if fabric and overrides:
        return apply_fabric_overrides(fabric, overrides, hw=hw, retain_declaration=retained is not None)
    if hw.meta.get("asserted_inputs"):
        from vlsr.asserted import shifted_hardware

        if (shifted := shifted_hardware(hw, overrides)) is not None:
            return shifted
    authored = hw.meta.get("rate_inputs", {})
    if authored and not hw.capabilities.installation:
        from vlsr.rate_evidence import override_rate_hardware
        from vlsr.spec import hardware_from_dict

        return hardware_from_dict(override_rate_hardware(authored, overrides))
    for k, v in overrides.items():
        hw = set_path(hw, k, v)
    return _validate_overrides(hw, overrides)


def _validate_overrides(hw, overrides):
    try:
        return hw.validate()
    except ValueError as e:
        raise EvaluationError(f"overrides {dict(overrides)} make the hardware invalid: {e}") from e


_SENS_FIELDS = {
    "compute": ("freq_ghz", "macs_per_pe_per_cycle", "flops_per_cycle", "energy_pj_per_mac", "energy_pj_per_flop",
                "vector_rates", "vector_ops_per_s", "macs_per_s", "flops_per_s", "energy_pj_per_vector_op",
                "leakage_w", "efficiency", "launch_overhead_us"),
    "memory": ("capacity_bytes", "bandwidth_bytes_per_s", "energy_pj_per_bit", "write_energy_pj_per_bit",
               "activation_energy_pj_per_page", "activation_page_bytes", "latency_ns", "leakage_w",
               "random_access_efficiency", "indexed_read_issue_ns", "stream_efficiency", "staging_buffer_bytes"),
    "links": ("energy_pj_per_bit", "lane_rate_gbps", "latency_ns"),
    "interconnect": ("link_bandwidth_bytes_per_s", "energy_pj_per_bit", "latency_us"),
}


def sourced_params(hw: HardwareSpec) -> List[str]:
    """Dotted paths of every non-zero numeric field on an object that carries a source."""
    out: List[str] = []

    def add(prefix: str, obj: Any, names: Sequence[str]) -> None:
        for n in names:
            v = getattr(obj, n)
            if isinstance(v, dict):
                out.extend(f"{prefix}.{n}.{k}" for k, x in sorted(v.items())
                           if isinstance(x, (int, float)) and not isinstance(x, bool) and x)
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and v:
                out.append(f"{prefix}.{n}")

    from vlsr.hardware_provenance import evidence_for
    evidence = evidence_for(hw)["fields"] if hw.meta.get("rate_inputs") else {}

    for u in hw.compute:
        if u.source or evidence:
            add(f"compute.{u.name}", u, _SENS_FIELDS["compute"])
    for m in hw.memory:
        if m.source or evidence:
            add(f"memory.{m.name}", m, _SENS_FIELDS["memory"])
        elif m.indexed_read_issue_ns is not None and (m.assumptions.get("indexed_read_issue_ns")
                                                       or m.assumptions.get("*")):
            add(f"memory.{m.name}", m, ("indexed_read_issue_ns",))
    for k, l in hw.links.items():
        if l.source or l.derived_from:
            add(f"links.{k}", l, _SENS_FIELDS["links"])
        if l.derived_from:                   # a derived link's numbers move through its derive inputs
            out.extend(f"links.{k}.derive.{p}" for p, v in sorted(l.derived_from.items())
                       if isinstance(v, (int, float)) and not isinstance(v, bool) and v and p not in ("tech", "kind"))
    if hw.package.source and hw.package.area_mm2:
        out.append("package.area_mm2")
    if hw.package.source and hw.package.static_power_w:
        out.append("package.static_power_w")
    ta = hw.meta.get("thermal_attribution") or {}
    residual = ta.get("package_static_residual") or {}
    if (hw.package.static_power_w and hw.package.static_on_die_fraction not in (None, 0, 1)
            and residual.get("source")):
        out.append("package.static_on_die_fraction")
    if ta.get("source") and ta.get("link_die_fraction"):
        out.append("meta.thermal_attribution.link_die_fraction")
    if hw.thermal.source and hw.thermal.max_w_per_mm2:
        out.append("thermal.max_w_per_mm2")
    if hw.system.interconnect.source:
        add("system.interconnect", hw.system.interconnect, _SENS_FIELDS["interconnect"])
    if hw.capabilities.strict_rate_evidence:
        return [path for path in out if path in evidence or
                any(path.replace(alias, raw) in evidence for alias, raw in (
                    (".capacity_bytes", ".capacity"), (".bandwidth_bytes_per_s", ".bandwidth"),
                    (".link_bandwidth_bytes_per_s", ".link_bandwidth")))]
    return out


def expand_param(hw: HardwareSpec, path: str) -> List[str]:
    """Concrete numeric leaf paths for a parameter path: itself, every numeric key of a dict
    field, or every match of an fnmatch glob in the last component."""
    from fnmatch import fnmatchcase

    try:
        v = get_path(hw, path)
    except (KeyError, AttributeError):
        v = None
    head, _, last = path.rpartition(".")
    if v is None and any(ch in last for ch in "*?["):
        parent = get_path(hw, head)
        fields = parent if isinstance(parent, dict) else (
            {f.name: getattr(parent, f.name) for f in dataclasses.fields(parent)} if dataclasses.is_dataclass(parent)
            else {})
        return [f"{head}.{k}" for k, v in fields.items()
                if fnmatchcase(str(k), last) and isinstance(v, (int, float)) and not isinstance(v, bool)]
    if v is None:
        v = get_path(hw, path)
    if isinstance(v, dict):
        return [f"{path}.{k}" for k, x in v.items() if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return [path]


def _scaled(hw: HardwareSpec, leaves: Sequence[str], factor: float) -> HardwareSpec:
    return apply_overrides(hw, {leaf: get_path(hw, leaf) * factor for leaf in leaves})


def fixed_plan_signature(report):
    """Identify the placement, operations and tiles held fixed in a replay."""
    return (tuple((row.tensor, row.level, row.bytes) for row in report.residency),
            tuple((op.name, tuple(op.ops), op.mapper, tuple(op.units), op.tile_plans) for op in report.ops))


def sensitivity(hw: HardwareSpec, wl: Workload, params: Optional[Sequence[str]] = None,
                rel: float = 0.1, *, fixed_plan: bool = False, _retained_plan=None,
                _base_report: Optional[Report] = None, _budget: Optional[Any] = None,
                **opts: Any) -> Dict[str, Dict[str, Any]]:
    """Central-difference elasticities d log(metric) / d log(param) for tokens/J and tokens/s.

    ``params`` defaults to :func:`sourced_params`. A path naming a dict field or an fnmatch
    glob scales all its numeric leaves together; ``links.<l>.derive.<input>`` re-derives the
    link. A perturbation that makes the workload infeasible is reported as an error string;
    a zero value (elasticity undefined) as a note.
    """
    params = list(params) if params is not None else sourced_params(hw)
    opts.setdefault("provenance", False)
    opts.setdefault("assumption_sensitivity", False)
    opts["_compute_defaults"] = False
    opts["_compute_assertions"] = False
    if _budget is None and physical_thermal(hw) and "thermal" not in opts.get("exclude_terms", ()):
        from vlsr.thermal import assessment_budget

        _budget = assessment_budget()
    if _budget is not None:
        opts["_thermal_budget"] = _budget
    reprice = _retained_plan.replay if _retained_plan is not None else lambda model: evaluate(model, wl, **opts)
    base = _base_report if _base_report is not None else (
        _retained_plan.report if _retained_plan is not None else reprice(hw))
    out: Dict[str, Dict[str, Any]] = {}
    dl = math.log(1 + rel) - math.log(1 - rel)
    for p in params:
        if _budget is not None and _budget.exhausted:
            out[p] = {"note": "thermal qualification budget exhausted"}
            continue
        if _budget is not None and base.feasible is not True:
            out[p] = {"note": "the baseline operating point is unqualified"}
            continue
        try:
            leaves = expand_param(hw, p)
            vals = [get_path(hw, leaf) for leaf in leaves]
        except (KeyError, AttributeError, TypeError) as e:
            out[p] = {"error": f"cannot resolve {p!r}: {e}"}
            continue
        v = vals[0] if len(vals) == 1 else dict(zip(leaves, vals))
        if not leaves or all(x == 0 for x in vals):
            out[p] = {"value": v, "note": "value is 0 (or no numeric leaf): elasticity undefined"}
            continue
        try:
            dn = reprice(_scaled(hw, leaves, 1 - rel))
        except (EvaluationError, ValueError) as e:
            out[p] = {"value": v, "error": str(e)}
            continue
        if _budget is not None and _budget.exhausted:
            out[p] = {"value": v, "note": "thermal qualification budget exhausted"}
            continue
        try:
            up, lo_dl, note = reprice(_scaled(hw, leaves, 1 + rel)), dl, None
        except (EvaluationError, ValueError):
            # e.g. an efficiency already at 1.0 cannot go up: one-sided (backward) difference
            up, lo_dl, note = base, -math.log(1 - rel), "one-sided: the parameter cannot increase"
        if fixed_plan and (fixed_plan_signature(dn) != fixed_plan_signature(base)
                           or fixed_plan_signature(up) != fixed_plan_signature(base)):
            out[p] = {"value": v, "error": "Perturbation changes the compiled plan."}
            continue
        if _budget is not None and any(row.feasible is not True or not row.tokens_per_s for row in (up, dn)):
            out[p] = {"value": v, "note": "a perturbed operating point is unqualified"}
            continue
        out[p] = {
            "value": v,
            "tokens_per_j": (None if any(point.metric_coverage.get("step_energy") or point.tokens_per_j is None
                                         or point.tokens_per_j <= 0
                                         for point in (up, dn)) else
                             (math.log(up.tokens_per_j) - math.log(dn.tokens_per_j)) / lo_dl),
            "tokens_per_s": (math.log(up.tokens_per_s) - math.log(dn.tokens_per_s)) / lo_dl,
            "tokens_per_s_change_fraction": {
                "lower": dn.tokens_per_s / base.tokens_per_s - 1,
                "upper": None if note else up.tokens_per_s / base.tokens_per_s - 1,
            },
        }
        if note:
            out[p]["note"] = note
    out["_base"] = {"tokens_per_j": base.summary()["tokens_per_j"], "tokens_per_s": base.tokens_per_s, "rel": rel}
    return out


# ======================================================================================
# Text output
# ======================================================================================

def _si(x: Optional[float], unit: str = "") -> str:
    if x is None:
        return "unavailable"
    if x == 0 or not math.isfinite(x):
        return f"{x:g}{unit}"
    for s, m in (("P", 1e15), ("T", 1e12), ("G", 1e9), ("M", 1e6), ("k", 1e3), ("", 1.0), ("m", 1e-3), ("u", 1e-6),
                 ("n", 1e-9), ("p", 1e-12)):
        if abs(x) >= m:
            return f"{x / m:.3g}{s}{unit}"
    return f"{x:.3g}{unit}"


def _unit_clock_power_w(unit):
    return unit.clock_pj_per_cycle * PJ * unit.freq_ghz * HZ_PER_GHZ * unit.count


def _formats_said(r: Report) -> str:
    from vlsr.format_notes import effective, said
    return said(effective(((r.provenance or {}).get("workload_meta") or {}).get("precision") or {}, r.residency))


def format_report(r: Report, top: int = 10) -> str:
    L: List[str] = []
    bdesc = (f"B={r.batch_system} system ({r.batch} per replica x {r.dp_replicas} replicas)"
             if r.dp_replicas > 1 or (r.batch_system and r.batch_system != r.batch) else f"B={r.batch}")
    L.append(f"{r.hardware} | {r.workload} | {r.phase} {bdesc} S={r.seq_len} chips={r.chips}" + (f" | {said}" if (said := _formats_said(r)) else ""))
    metrics = r.summary()
    from vlsr.running_chips import box_note, running
    own = running({**metrics, "system_power_w": r.system_power_w})
    energy_rate = metrics["tokens_per_j"] if own.get("installed_power_w") is None else 1 / own["j_per_token"] if own["j_per_token"] else None
    rate_text = "unavailable" if energy_rate is None else f"{energy_rate:,.2f}"
    if r.feasible is False and r.expert_routing is not None:
        L.append(f"  infeasible expert schedule   estimated step {_si(r.step_time_s, 's')}")
    elif r.tokens_per_s is None:
        if failures := r.thermal_detail.get("sram_temperature_failures"):
            L.append(f"  unqualified SRAM temperature   diagnostic step {_si(r.step_time_s, 's')}")
            L.extend(f"  {reason}" for reason in dict.fromkeys(row["reason"] for row in failures))
        else:
            L.append(f"  throughput and efficiency unverified   estimated step {_si(r.step_time_s, 's')}")
        status = r.expert_status()
        if status:
            reasons = (*status["unverified_reasons"], *status["precision_reasons"])
            L.extend(f"  {reason}" for reason in reasons if reason not in
                     {row["reason"] for row in r.thermal_detail.get("sram_temperature_failures", ())})
    else:
        L.append(f"  tokens/s {r.tokens_per_s:,.1f}   tokens/J {rate_text}   J/token {_si(own['j_per_token'], 'J')}   "
             f"step {_si(r.step_time_s, 's')}"
             + (("   (static power partly excluded)" if "static" in (r.energy_by_component or {}) else
                 "   (energy excludes static power)") if not r.terms.get("static_power") else ""))
        if box := box_note(own, r.chips):
            L.append(f"  {box}")
    td = r.thermal_detail or {}
    if r.thermal_checked and td.get("junction_temperature_upper_c") is not None:
        where = f"wafer junction upper bound {td['junction_temperature_upper_c']:.2f} C"
    elif r.thermal_checked and td.get("tj_c"):
        lim = td["tj_max_c"]
        order = sorted(td["tj_c"], key=lambda k: lim[k] - td["tj_c"][k])
        tj = ", ".join(f"{k} {td['tj_c'][k]:.1f}/{lim[k]:g} C" for k in order)
        where = f"on stack {sum(td['power_on_stack_w'].values()):,.1f} W; Tj {tj}; {td['model']} {td['stack']}, {td['cooler']}"
    else:
        dens = f"{r.power_density_w_mm2:.3f} W/mm2" if r.thermal_checked else "thermal unchecked"
        where = ("on-die power unavailable, " if r.power_on_die_w is None or r.metric_coverage.get("die_power") else
                 f"on die {r.power_on_die_w:,.1f} W, ") + dens
    power = metrics["power_w"]
    label = "unavailable" if power is None else f"{power:,.1f} W/chip"
    L.append(f"  power {label} ({where})"
             f"   throttle x{r.throttle_factor:.3f} ({r.thermal_policy}){'' if r.feasible is not False else '   INFEASIBLE'}")
    if logic_energy := td.get("logic_energy_status"):
        L.append(f"  temperature-dependent logic energy   {logic_energy}")
    from vlsr.thermal_characterization import clock_tree_energy_lines, energy_basis_lines
    L.extend(f"  {line}" for line in clock_tree_energy_lines(td.get("clock_tree_energy")))
    for line in energy_basis_lines(td.get("logic_energy_basis", {})):
        L.append(f"  energy basis   {line}")
    energy = r.energy_by_component or {}
    tot = sum(energy.values()) or 1.0
    parts = sorted(energy.items(), key=lambda kv: -kv[1])
    missing = r.metric_coverage.get("step_energy")
    if missing:
        L.append("  energy unavailable. Missing: " + ", ".join(missing))
    elif parts:
        L.append("  energy: " + ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in parts))
    from vlsr.unpublished import disclosure_lines, energy_lines

    L.extend(f"  {line}" for line in disclosure_lines(r.unpublished_inputs))
    if scoped := metrics.get("dynamic_energy"):
        L.extend(f"  {line}" for line in energy_lines(scoped))
    L.extend(f"  {line}" for line in power_coverage_lines(r.metric_coverage))
    if timing := (r.memory_completion or {}).get("unpublished"):
        L.append("  Physical completion timing unavailable. Missing: " + ", ".join(timing))
        L.append(f"  Timing scope {r.memory_completion['timing_scope']}")
    if r.board_power_constraint:
        cap = r.board_power_constraint
        watts = cap["limit_w_per_rank"]
        limit = f"{watts:g} W/chip" if watts is not None else "unavailable"
        L.append(f"  board power limit {cap['field']} ({limit}) unchecked. Missing: "
                 + ", ".join(cap["missing"]))
        if basis := board_cap_basis_line(cap):
            L.append(f"  {basis}")
    if r.thermal_constraint:
        thermal = r.thermal_constraint
        density = thermal.get("limit_w_per_mm2")
        limit = f"{density:g} W/mm²" if density is not None else thermal["model"]
        L.append(f"  thermal limit {thermal['field']} ({limit}) unchecked. {thermal['reason']}")
    elif reason := td.get("allowed_power_scale_reason"):
        L.append(f"  thermal power scale unbounded at nominal service: {reason}")
    if r.idle_unused_levels_w and not missing:
        L.append("  idle power of unused levels: " + ", ".join(f"{k} {w:.3g} W" for k, w in r.idle_unused_levels_w.items())
                 + f" ({100 * r.energy_by_component.get('static:unused_levels', 0.0) / tot:.1f}% of energy; the "
                   f"hardware is present, nothing in this step uses it)")
    ttot = sum(r.time_by_component.values()) or 1.0
    shown = [(k, v) for k, v in sorted(r.time_by_component.items(), key=lambda kv: -kv[1]) if v / ttot >= 1e-3]
    L.append("  bound:  " + ", ".join(f"{k} {100 * v / ttot:.1f}%" for k, v in shown)
             + ("" if len(shown) == len(r.time_by_component) else " (others < 0.1%)"))
    from vlsr.format_notes import note as format_note

    if line := format_note(r.ops):
        L.append(f"  NOTE: {line}")
    from vlsr.known_errors import known_error

    if known := known_error(r.hardware):
        L.append(f"  NOTE: {known[1]}")
    if r.phase == "decode":
        from vlsr.gpu_sampler import note as sampler_note

        if line := sampler_note(r.ops, r.time_by_component):
            L.append(f"  NOTE: {line}")
    if r.clock_domains:
        from vlsr.clock_domains import format_domains

        L.extend(format_domains(r.clock_domains))
    L.append("  residency: " + ", ".join(
        f"{lv.name} {_si(lv.used_bytes, 'B')}/{_si(lv.capacity_bytes, 'B')} ({lv.n_tensors} tensors)" for lv in r.levels))
    ops = sorted(r.ops, key=lambda o: -o.time_s)[: (top if top else len(r.ops))]
    if ops:
        w = max(len("op"), max(len(o.name) for o in ops))
        L.append(f"  {'op':<{w}} {'time':>9} {'%':>5} {'energy':>9} {'util':>6}  {'bound-by':<22} mapper / backends")
        for o in ops:
            prod = "/".join(x for x in [o.mapper] + [f"{k}={v}" for k, v in sorted(o.backends.items())] if x)
            joules = None if o.missing_energy else o.energy_j
            L.append(f"  {o.name[:w]:<{w}} {_si(o.time_s, 's'):>9} {100 * o.time_s / ttot:5.1f} "
                     f"{_si(joules, 'J'):>9} {o.utilization:6.3f}  {o.bound_by:<22} {prod}")
        if top and len(r.ops) > top:
            L.append(f"  ... {len(r.ops) - top} more kernels (JSON has all)")
    if r.pipeline.get("pp", 1) > 1:
        pl = r.pipeline
        L.append(f"  pipeline: pp={pl['pp']} microbatches={pl['microbatches']} stage {_si(pl['stage_time_s'], 's')} "
                 f"x bubble {pl['bubble_factor']:.3g}" + (f", token latency {_si(pl['token_latency_s'], 's')}"
                                                          if pl.get("token_latency_s") else ""))
    L.append("  terms: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in r.terms.items()))
    vs = r.validation_status or validation_status(r)
    L.append(f"  validation: {vs['line']}")
    for wmsg in r.warnings:
        L.append(f"  warning: {wmsg}")
    if r.hardware_cache:
        from vlsr.cache_traffic import cache_lines

        L.extend(cache_lines(r.hardware_cache))
    return "\n".join(L)
