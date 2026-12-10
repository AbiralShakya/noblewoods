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
   ideal roofline fitted by :mod:`noblewoods.calibrate`). Register more with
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
import platform
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

from noblewoods.ir import FORMAT_BITS, Op, Parallelism, Tensor, Workload
from noblewoods.mapped_timing import DependencyPhase, boundary_timing, compile_boundaries
from noblewoods.memory_completion import MemoryPath, completion, memory_paths
from noblewoods.dram_timing import (
    DirectionBytes, gather_extent, gather_read_allocations, is_dram_attachment, logical_access_bytes, memory_access_directions,
    stream_activation_count,
)
from noblewoods.mappers.base import TilePlan, WorkspaceBudget, shared_region_wave_sum, wave_peak_sum, weight_load_writes
from noblewoods.mappers.native_plan_cache import native_plans
from noblewoods.mappers.base import access_efficiency as _access_eff  # noqa: E402
from noblewoods.mappers import (MATRIX_KINDS, VECTOR_KINDS, CapacityError, EvaluationError, LevelTraffic, Mapper,
                                FLOPS_PER_ELEMENT_OP, class_value, link_path, vector_energy_j,
                                MappingResult, available_mappers, declared_traffic, default_mapper_name, ideal_cycles,
                                level_bandwidth, level_by_name as _level, level_capacity, macs_of, make_mapper,
                                register_mapper, transfer_times as _transfer_times)
from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, parse_bandwidth, parse_bytes
from noblewoods.backends import SLOTS, VectorCost, describe as _describe, resolve_backends
from noblewoods.backends.builtin import PACKAGE_STATIC, alpha_beta, default_dims, ring_sent_bytes  # noqa: F401
from noblewoods.stacks import (StackProfile, calls_of, for_op as _stack_for_op, load_stack, op_keys,  # noqa: E402,F401
                               qualified_keys, scaled as _stack_scaled)

from noblewoods.mappers import CALIBRATED, UNVALIDATED, VALIDATED  # noqa: E402

if TYPE_CHECKING:
    from noblewoods.wafer import StitchPacket, StitchTransfer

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


def _concurrent(hw: HardwareSpec, a: str, b: str) -> bool:
    if a == b:
        return False
    ua = next((u for u in hw.compute if u.name == a), None)
    ub = next((u for u in hw.compute if u.name == b), None)
    return bool((ua and b in ua.concurrent_with) or (ub and a in ub.concurrent_with))


def select_unit(hw: HardwareSpec, op: Op, fmt_fallback: Mapping[str, str],
                unit_for: Mapping[str, str]) -> Tuple[Optional[ComputeUnit], Op, List[str]]:
    """Pick the unit for ``op``; returns (unit, op with effective compute_fmt, notes)."""
    notes: List[str] = []
    if op.kind in unit_for:
        u = hw.unit(unit_for[op.kind])
        cands = [u]
    else:
        cands = [u for u in hw.compute if op.kind in _executes(u)]
    if not cands:
        if op.kind == "gather" and op.flops == 0 and not any("gather" in _executes(u) for u in hw.compute):
            raise EvaluationError(
                f"op {op.name!r} is a gather but no compute unit executes 'gather' "
                f"(add 'gather' to some unit's executes:, e.g. the vector/DMA unit)")
        raise EvaluationError(
            f"no compute unit on {hw.name!r} executes {op.kind!r} ops (needed by op {op.name!r}); "
            f"units: {[(u.name, u.kind, list(_executes(u))) for u in hw.compute]}")
    if op.kind != "matmul":
        return cands[0], op, notes
    fmt = op.compute_fmt
    for u in cands:
        if u.kind not in MATRIX_KINDS or fmt in u.macs_per_pe_per_cycle:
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
            if u.kind not in MATRIX_KINDS or new in u.macs_per_pe_per_cycle:
                notes.append(f"compute format {fmt} run as {new} (fmt_fallback)")
                return u, dataclasses.replace(op, compute_fmt=new), notes
    if hw.meta.get("fabric"):
        formats = sorted({f for u in cands for f in (*u.macs_per_pe_per_cycle, *u.emulates)})
        raise EvaluationError(f"operation {op.name!r} requires {fmt!r} matrix compute but the logic supports "
                              f"{formats}; choose compatible workload.precision or hardware.logic.formats")
    raise EvaluationError(
        f"op {op.name!r} computes in {fmt!r} but no matmul unit supports it: "
        f"{[(u.name, sorted(u.macs_per_pe_per_cycle)) for u in cands]} and none emulates it (ComputeUnit.emulates); "
        f"pass fmt_fallback={{'{fmt}': '<fmt>'}} to run it in another format explicitly")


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
    if res.get("energy_j") is not None:
        energy, notes = float(res["energy_j"]), []
    elif op is not None and op.vector_ops:
        lacking: set = set()
        energy = vector_energy_j(unit, op.vector_ops, op.compute_fmt, lacking)
        notes = [f"no energy for {m}" for m in sorted(lacking)]
    else:
        energy = float()
        notes = [f"no energy for {unit.name}.energy_pj_per_vector_op.{c}" for c in res.get("energy_missing_classes", [])]
    return VectorCost(time_s=float(by_unit.get(unit.name, sum(by_unit.values()))), energy_j=energy,
                      bound=max(by_cls, key=by_cls.get) if by_cls else "", notes=notes)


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


def resolved_interconnect(hw: HardwareSpec) -> Any:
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
    interconnect if stated there, else stays None (collectives then raise "not stated")."""
    ic = hw.system.interconnect
    if not ic.link:
        return ic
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
    return dataclasses.replace(ic, **out)


def _term_coverage(hw: HardwareSpec, terms: Mapping[str, bool], use_static: bool, static_w: Optional[float],
                   kernels: Sequence["_Kernel"], stated_launch: Mapping[str, float], min_us: Mapping[str, float],
                   skip_terms: Iterable[str]) -> Dict[str, Tuple[str, ...]]:
    """Report.term_coverage: what each cost term covers, by category."""
    def share(names: Sequence[str], stated: Iterable[str]) -> str:
        names, st = list(names), set(stated)
        n = sum(1 for x in names if x in st)
        return "none" if not names or n == 0 else "all" if n == len(names) else "some"

    used_units = sorted({u for k in kernels for u in k.units if u != INTERCONNECT})
    cov: Dict[str, Tuple[str, ...]] = {}
    if not use_static:
        cov["static_power"] = ("excluded",)
    elif static_w is not None:
        cov["static_power"] = ("package",)
    else:
        links_on_path = [ln for ln in hw.links if any(ln in link_path(m) for m in hw.memory)]
        cov["static_power"] = (
            "compute:" + share([u.name for u in hw.compute], [u.name for u in hw.compute if u.leakage_w]),
            "memory:" + share([m.name for m in hw.memory], [m.name for m in hw.memory if m.leakage_w]),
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


def _static_power_at_tj(hw: HardwareSpec, wl: Workload, tj: float, opts: Mapping[str, Any]) -> "Report":
    """Re-evaluate with package.die_temp_c at the thermal model's hottest junction until static
    power (static_power_w_per_c) and junction temperature agree to the thermal model's resolution."""
    from noblewoods.backends.hotspot import _PRINT_K     # HotSpot prints temperatures to 0.01 K

    t, prev, it = tj, None, 0
    r: Optional[Report] = None
    while it < _BISECT_ITERS and (prev is None or abs(t - prev) > _PRINT_K):
        it += 1
        r = evaluate(set_path(hw, "package.die_temp_c", t), wl, **opts)
        prev, t = t, _hottest_tj(r.thermal_detail) or t
    assert r is not None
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
    if hw.package.area_mm2 <= 0:
        return "package.area_mm2 not stated"
    return f"{th_be.name} applies no limit" if math.isinf(th_be.limit(hw, {"probe": hw.package.area_mm2})) else None


def _stack_fusion(hw, profile):
    if profile is None or profile.fusion_patterns is None:
        return hw
    return dataclasses.replace(hw, fusion=dataclasses.replace(
        hw.fusion, patterns=tuple(profile.fusion_patterns),
        overlap={**dict(profile.fusion_overlap), **dict(hw.fusion.overlap or {})}))


def fused_groups(hw: HardwareSpec, wl: Workload) -> Dict[str, List[int]]:
    """Fusion groups the hardware fuses: group name -> op indices."""
    kinds = wl.fusion_group_kinds()
    if hw.fusion.patterns is None:
        if kinds:
            raise EvaluationError(
                f"workload {wl.name!r} has fusion groups but hardware {hw.name!r} does not state fusion.patterns "
                f"(e.g. [attention, gemm_epilogue, norm], or [none] for unfused)")
        return {}
    pats = set(hw.fusion.patterns)
    if "none" in pats:
        return {}
    out = {group: [] for group, kind in kinds.items() if kind in pats}
    for i, op in enumerate(wl.ops):
        if op.fusion_group in out:
            out[op.fusion_group].append(i)
    return {group: indices for group, indices in out.items() if len(indices) > 1
            and all(wl.ops[i].kind != "collective" for i in indices)}


def classify_transients(wl: Workload, groups: Mapping[str, Sequence[int]]) -> Dict[Tuple[int, int], bool]:
    """For every access (op index, access index) to a transient tensor: True when it stays
    inside one fused-group occurrence, False when the value must be materialized.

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
    return {ij: all(ok[v] for v in vids) for ij, vids in touched.items()}


TRANSIENT_ROLES = ("input", "output")     # a fused transient is written by one op and read by the next


def local_level(hw: HardwareSpec) -> MemoryLevel:
    """Where fused transients live: the nearest per_unit level (registers / scratch next to the
    unit, which the fused kernel uses), else the nearest level; only levels whose
    ``MemoryLevel.holds`` admits both inputs and outputs (empty = any), so an accumulator that
    holds partial sums and outputs only is skipped."""
    ok = [m for m in hw.memory if not m.holds or all(r in m.holds for r in TRANSIENT_ROLES)]
    if not ok:
        raise EvaluationError(f"no memory level of {hw.name!r} may hold fused transients (MemoryLevel.holds must "
                              f"admit {list(TRANSIENT_ROLES)} somewhere)")
    return next((m for m in ok if m.scope == "per_unit"), ok[0])


def _buffer_reservations(hw: HardwareSpec, wl: Workload, groups: Mapping[str, Sequence[int]],
                         internal_acc: Mapping[Tuple[int, int], bool], local: MemoryLevel,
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
    if not hw.meta.get("fabric"):
        return stage_bytes, scratch_bytes
    if any(internal_acc.values()) and (local.location != "on_die" or local.technology != "sram"):
        raise EvaluationError("fused fabric kernels need a compute-local on-die SRAM tier for scratch capacity")
    tile_elements = max((u.count * math.prod(u.shape[:2]) for u in hw.compute if u.kind in MATRIX_KINDS),
                        default=int())
    if internal_acc and not tile_elements:
        raise EvaluationError("fabric fused scratch needs a matrix-array tile shape and count")
    concurrent_groups = any(u.concurrent_with for u in hw.compute)
    for indices in groups.values():
        sizes: Dict[str, float] = {}
        first: Dict[str, int] = {}
        last: Dict[str, int] = {}
        for i in indices:
            for j, access in enumerate(wl.ops[i].accesses):
                if not internal_acc.get((i, j)):
                    continue
                tensor = access.tensor
                size = min(tensor.bytes, tile_elements * FORMAT_BITS[tensor.fmt] / BITS_PER_BYTE)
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
        scratch_bytes[name] = scratch_bytes.get(name, float()) + rounded(size, _level(hw, name))
    return stage_bytes, scratch_bytes


def with_staging(hw: HardwareSpec, acc: Mapping[str, Mapping[str, LevelTraffic]]) -> Dict[str, Dict[str, LevelTraffic]]:
    """Add the traffic of every staging level (MemoryLevel.staged_through): data read from a far
    level is written into each staging level and read from it (and the reverse for writes)."""
    out: Dict[str, Dict[str, LevelTraffic]] = {l: {t: dataclasses.replace(tr) for t, tr in per.items()}
                                              for l, per in acc.items()}
    for lname, per in acc.items():
        home = _level(hw, lname)
        for st in (home.staged_through or ()):
            for t, tr in per.items():
                if tr.bytes <= 0:
                    continue
                slot = out.setdefault(st, {}).setdefault(f"{t}@{lname}", LevelTraffic(staged=True))
                payload = logical_access_bytes(home, tr).bytes
                slot.read_bytes += payload
                slot.write_bytes += payload
    return out


def _level_access_energy_pj(backend: Any, level: MemoryLevel, traffic: LevelTraffic,
                            read_fraction: Optional[float], *, dq_bytes: DirectionBytes) -> Optional[float]:
    """Incremental memory energy, using explicit scope when provided by the device."""
    per_page = level.activation_energy_pj_per_page
    write = level.write_energy_pj_per_bit
    if per_page is None and write is None:
        _, per_bit = _access_eff(backend, level, traffic, read_fraction)
        return None if per_bit is None else per_bit * dq_bytes.bytes * BITS_PER_BYTE

    read = level.energy_pj_per_bit
    write = read if write is None else write
    total = (read * dq_bytes.read_bytes + write * dq_bytes.write_bytes) * BITS_PER_BYTE
    if per_page is None:
        return total
    page = level.activation_page_bytes
    assert page is not None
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
        if op.deps:
            for d in op.deps:
                if d not in name_to_idx:
                    raise EvaluationError(f"op {op.name!r} depends on unknown op {d!r}")
                dep_ops.add(name_to_idx[d])
        else:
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

    def __init__(self, hw, wl, names, comm_overlap):
        self.values = {}
        self.before = {}
        self.slots = {}
        if not names:
            return
        # A fused kernel occupies a single interval. Use strict dependency order,
        # independent of unit assignment, durations, throttling or launch timing.
        groups = fused_groups(hw, wl)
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
    constraints = (hw.meta.get("residency") or {}).get("allowed_classes", {}) or {}
    if allowed_classes is None:
        return constraints
    if hw.meta.get("fabric"):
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
                   ) -> Tuple[Dict[str, str], List[ResidencyRecord], Dict[str, float]]:
    """Place tensors nearest-first under real per-chip capacity.

    ``pin`` maps a tensor name or ``"cls:<class>"`` to a level name.
    ``allowed_classes`` maps a level name to the tensor classes it may hold (default
    from ``hw.meta['residency']['allowed_classes']``; unlisted levels hold anything).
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
    for lname in list(allowed_classes) + list(pin.values()) + [name for levels in preferred.values() for name in levels]:
        _level(hw, lname)
    excluded = set(skip)
    tensors = {k: v for k, v in wl.tensors().items() if k not in excluded}
    retained = wl.retained_activations()
    scratch_names = ({name for name, t in tensors.items() if t.scratch and name not in retained}
                     if wl.phase in ("decode", "prefill") else set())
    overlap = wl.meta.get("comm_overlap", False) if comm_overlap is None else comm_overlap
    slots = _ScratchSlots(hw, wl, scratch_names, overlap)
    region_stripe = hw.meta.get("fabric", {}).get("wafer_stitch", {}).get("region_stripe_bytes")

    def allocation(name: str) -> float:
        return _allocation_extent(tensors[name].bytes, region_stripe)

    traffic: Dict[str, float] = {k: 0.0 for k in tensors}
    for op in wl.ops:
        for a in op.accesses:
            if a.tensor.name in traffic:
                traffic[a.tensor.name] += a.read_bytes + a.write_bytes

    def density(name: str) -> float:
        b = tensors[name].bytes
        return traffic[name] / b if b > 0 else float("inf")

    ordered: List[str] = []
    seen = set()
    for cls in priority:
        group = sorted((n for n, t in tensors.items() if t.cls == cls), key=lambda n: (-density(n), n))
        ordered += group
        seen.update(group)
    ordered += sorted((n for n in tensors if n not in seen), key=lambda n: (-density(n), n))

    reserved_bytes = reserved_bytes or {}
    free = {}
    for m in hw.memory:
        capacity = level_capacity(hw, m)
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
        return allowed is None or tensors[name].cls in allowed

    def put(name: str, lname: str, reason: str) -> None:
        t = tensors[name]
        amount = allocation(name)
        charge, index = slots.fit(lname, name, amount)
        slot = slots.occupy(lname, name, amount, index)
        free[lname] -= charge
        used[lname] += charge
        home[name] = lname
        records.append(ResidencyRecord(name, t.cls, t.fmt, amount, lname, traffic[name], reason,
                                       logical_bytes=t.bytes if amount != t.bytes else None,
                                       storage_slot=slot, allocated_bytes=charge if slot is not None else None,
                                       retained=name in retained))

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
                                    f"choose an eligible tier or amend its classes")
            needed, _ = slots.fit(target, name, allocation(name))
            if needed > free[target] + _REL_TOL:
                raise CapacityError(
                    f"tensor {name!r} ({needed:.4g} B reserved) "
                    f"is pinned to {target!r} with only {free[target]:.4g} B free"
                    + (f" after reserving {reserved_bytes[target]:.4g} B" if reserved_bytes.get(target) else ""))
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
            raise CapacityError(f"tensor {name!r} ({tensors[name].bytes:.4g} B) fits in no placement level ({room})")
    for name in ordered:
        if name in home:
            continue
        t = tensors[name]
        for m in hw.memory:
            if not eligible(name, m.name) or (m.name in auto_classes and t.cls not in auto_classes[m.name]):
                continue
            if slots.fit(m.name, name, allocation(name))[0] <= free[m.name] + _REL_TOL:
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
                f"{extent}. Adjust workload.parallelism, placement, tensor precision, or the tier capacities.")
    return home, records, used


# ======================================================================================
# Collectives
# ======================================================================================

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
                                  "adjust workload.parallelism or system.ranks_per_package")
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
    collective_by_link: Dict[str, Dict[str, float]] = field(default_factory=dict)
    physical_floor: Optional[Dict[str, Any]] = None
    tile_plans: Dict[str, TilePlan] = field(default_factory=dict)
    native_gemms: List[str] = field(default_factory=list)
    operand_ingress: Dict[str, Dict[str, float]] = field(default_factory=dict)
    mapping_fallbacks: Dict[str, str] = field(default_factory=dict)
    vector_mapping_fallbacks: Dict[str, str] = field(default_factory=dict)
    mapped_traffic: Dict[str, Dict[str, LevelTraffic]] = field(default_factory=dict)
    stationary_register_loads: Dict[str, Dict[str, Union[float, str, None]]] = field(default_factory=dict)
    memory_completion: Optional[Dict[str, Any]] = None


@dataclass
class LevelUsage:
    name: str
    location: str
    capacity_bytes: float
    used_bytes: float
    n_tensors: int
    bytes_moved: float
    energy_j: float
    reserved_staging_bytes: float = field(default_factory=float)
    reserved_scratch_bytes: float = field(default_factory=float)
    # A stitched wafer binds on its fullest reticle: own and co-resident bytes there plus an even share of buffers.
    busiest_reticle_bytes: Optional[float] = None
    reticle_capacity_bytes: Optional[float] = None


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
    chip_energy_j: float            # one chip, one step
    system_energy_j: float          # all chips, one step
    tokens_per_s: float
    tokens_per_j: float
    j_per_token: float
    power_w: float                  # one chip
    system_power_w: float
    power_on_die_w: float
    power_density_w_mm2: float
    throttle_factor: float
    thermal_policy: str
    feasible: bool
    time_by_component: Dict[str, float]
    energy_by_component: Dict[str, float]     # one chip, one step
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

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), default=_json_default, **kw)

    def summary(self) -> Dict[str, Any]:
        """Headline numbers only (what sweeps store per point)."""
        return {
            "hardware": self.hardware, "workload": self.workload, "phase": self.phase, "batch": self.batch,
            "batch_per_replica": self.batch, "batch_system": self.batch_system, "dp_replicas": self.dp_replicas,
            "tokens_per_step_system": self.tokens_per_step,
            "seq_len": self.seq_len, "chips": self.chips, "tokens_per_s": self.tokens_per_s,
            "tokens_per_j": self.tokens_per_j, "j_per_token": self.j_per_token, "step_time_s": self.step_time_s,
            "power_w": self.power_w, "power_density_w_mm2": self.power_density_w_mm2,
            "throttle_factor": self.throttle_factor, "feasible": self.feasible,
            "energy_by_component": self.energy_by_component, "time_by_component": self.time_by_component,
            "residency_by_level": {lv.name: lv.used_bytes for lv in self.levels},
            "reservations_by_level": {lv.name: {"staging_bytes": lv.reserved_staging_bytes,
                                                "scratch_bytes": lv.reserved_scratch_bytes}
                                      for lv in self.levels},
            "terms": self.terms, "term_coverage": self.term_coverage, "pipeline": self.pipeline,
            "model_status": self.model_status, "mapping_status": mapping_status_summary(self),
            "validation_status": self.validation_status, "assumptions_used": self.assumptions_used,
            "excludes": self.excludes, "thermal_checked": self.thermal_checked,
            "thermal_detail": {k: v for k, v in self.thermal_detail.items()
                               if k not in ("stack_sources", "stack_assumptions")},
            "effective_clock_ghz": self.effective_clock_ghz, "min_clock_ghz": self.min_clock_ghz,
            "clock_limited_by": self.clock_limited_by,
            "host_issue_s": self.host_issue_s, "gpu_busy_fraction": self.gpu_busy_fraction,
            "kernels_per_step": self.kernels_per_step, "host_syncs": self.host_syncs, "stack": self.stack,
            "idle_unused_levels_w": self.idle_unused_levels_w,
            "infeasibility_reasons": self.infeasibility_reasons,
            "dram_timing": self.dram_timing,
            "memory_completion": self.memory_completion,
            "warnings": self.warnings,
        }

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


def _json_default(o: Any) -> Any:
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


# ======================================================================================
# Provenance
# ======================================================================================

def hardware_sources(hw: HardwareSpec) -> Dict[str, str]:
    """Every ``source`` string in the spec, keyed by dotted path."""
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
    return out


def git_info(repo: Optional[Path] = None) -> Dict[str, Any]:
    repo = repo or Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                             timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True,
                                    timeout=10).stdout.strip())
        return {"sha": sha or None, "dirty": dirty}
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
    vector_dependency_s: float = field(default_factory=float)  # a dependent chain at nominal logic clocks
    # unit -> compute-only seconds at f=1 when a mapper's cycles include memory stalls (bound label only)
    comp_only_s: Dict[str, float] = field(default_factory=dict)
    comp_class: Dict[str, Tuple[str, float]] = field(default_factory=dict)   # unit -> (dominant class, s)
    operand_ingress: Dict[str, Dict[str, float]] = field(default_factory=dict)
    banked_link_payloads: Dict[str, Tuple[float, int, tuple]] = field(default_factory=dict)
    banked_memory_accesses: Dict[str, Tuple[int, int, tuple]] = field(default_factory=dict)
    ordered_memory: Tuple[_Kernel, ...] = ()
    mapped_boundaries: Tuple[DependencyPhase, ...] = ()
    mapped_vector_phases_s: Dict[int, float] = field(default_factory=dict)
    mapped_post_array_s: Dict[Tuple[int, int], float] = field(default_factory=dict)
    stationary_register_loads: Dict[str, Dict[str, Union[float, str, None]]] = field(default_factory=dict)
    tile_plans: Dict[str, TilePlan] = field(default_factory=dict)
    mapping_fallbacks: Dict[str, str] = field(default_factory=dict)
    vector_mapping_fallbacks: Dict[str, str] = field(default_factory=dict)
    access: Dict[str, Dict[str, LevelTraffic]] = field(default_factory=dict)
    net_s: float = 0                      # collective backend time at f=1 (scaled 1/f under throttle)
    memory_paths: Tuple[MemoryPath, ...] = ()
    entry_read_tiers: frozenset[str] = frozenset()
    includes_memory_time: bool = False
    overlap: Optional[bool] = None        # hw.fusion.overlap[pattern] when stated; None = evaluator option
    pattern: Optional[str] = None         # declared fusion kind, or a single vector op's structural kind
    launch_s: float = 0.0                 # launch cost of this kernel (max over its units' launch_overhead_us)
    extra_kernels: float = field(default_factory=int)   # GPU kernels beyond one the stack launches (may be expected)
    min_kernel_s: float = field(default_factory=float)  # floor of its GPU time: n_kernels x min_kernel_us
    fixed_s: float = field(default_factory=float)       # added GPU time: n_kernels x the stack entry's kernel_us
    bw_fraction: Optional[float] = None   # stack entry: share of the stream rates these kernels reach
    floor_s: Dict[str, float] = field(default_factory=dict)   # stack time floors: "rows", "serial_index"
    stack_host_s: Optional[float] = None  # stack entry's host dispatch time per GPU kernel (replaces launch_s)
    serial_service: bool = False  # ordered compute, intake and transfer service
    overlap_units: bool = field(default_factory=bool)   # stack entry: its units run concurrently in-kernel
    home_levels: set = field(default_factory=set)        # home levels of the kernel's tensors (bandwidth_fraction)
    # serial kernels: staging level -> the home level whose stream it pipelines with (time rule)
    pipelined_staging: Dict[str, str] = field(default_factory=dict)
    collective_by_link: Dict[str, Dict[str, float]] = field(default_factory=dict)
    wafer_s: float = field(default_factory=float)
    wafer_transfers: List[StitchTransfer] = field(default_factory=list)
    wafer_input_packets: Dict[int, Tuple[StitchPacket, ...]] = field(default_factory=dict)
    wafer_backing_reads: Dict[Tuple[str, str], float] = field(default_factory=dict)
    wafer_phase_s: Dict[int, float] = field(default_factory=dict)
    syncs: int = field(default_factory=int)   # host waits for the GPU after this kernel (stack entry `sync`)
    compute_eff: Optional[float] = None   # stack entry: share of the compute units' rates
    stack_key: Optional[str] = None       # stack-profile entry that priced it
    useful_s: float = 0.0                 # ideal compute seconds at f=1 (for utilization)
    energy: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    models: Dict[str, Dict[str, str]] = field(default_factory=dict)
    mappers: set = field(default_factory=set)
    backend_used: Dict[str, str] = field(default_factory=dict)

    @property
    def n_kernels(self) -> float:
        """GPU kernels the software stack launches for this IR kernel (stack profile); non-integer
        when the stack states an expected count."""
        return 1 + self.extra_kernels


def _rescale_staged(acc: Dict[str, Dict[str, LevelTraffic]], hw: HardwareSpec, home: str, tensor: str,
                    ratio: float) -> None:
    """Scale the staging copies of ``tensor``'s reads from ``home`` (with_staging keys them
    "<tensor>@<home>" at each staged_through level) when its home read is adjusted by ``ratio``."""
    for st in (_level(hw, home).staged_through or ()):
        tr = acc.get(st, {}).get(f"{tensor}@{home}")
        if tr is not None:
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
            x = d.setdefault(t, LevelTraffic(random=tr.random, staged=tr.staged, row_bytes=tr.row_bytes))
            x.read_bytes += tr.read_bytes
            x.write_bytes += tr.write_bytes
            x.gather_reads += tr.gather_reads
            x.random = x.random or tr.random
            x.staged = x.staged or tr.staged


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


def _kernel_terms(hw: HardwareSpec, k: _Kernel, f: float, overlap: bool,
                  mem_backend: Any = None, f_off: Optional[float] = None) -> Tuple[float, Dict[str, float], str]:
    """Kernel time and its terms at clock factor ``f`` (``f_off``: factor of everything outside
    the compute units' clock domain, e.g. 1 under a power limit; None = f, a uniform throttle)."""
    terms: Dict[str, float] = {}
    ceff = k.compute_eff or 1.0
    f_mem = f if f_off is None else f_off         # the memory system's clock (f_off under a compute-only limit)
    for u, s in k.comp_cycles_s.items():
        if s > 0:
            if k.includes_memory_time and u in k.comp_only_s:
                # the mapper's cycles hold memory stalls: only its compute part follows the compute
                # clock and the stack's compute efficiency; the stalls follow the memory system
                terms[f"compute:{u}"] = max(k.comp_only_s[u] / f / ceff, s / f_mem)
            else:
                terms[f"compute:{u}"] = s / f / ceff
    for unit, ingress in k.operand_ingress.items():
        if ingress["seconds"] > 0:
            terms[f"logic_ingress:{unit}"] = ingress["seconds"] / f
    def transfer_terms(access):
        terms = _transfer_times(hw, access, f, mem_backend, f_off)
        for level, (banks, regions, phases) in k.banked_memory_accesses.items():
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
            terms[key] = max(terms[key], region_service)
        for name, (lane_rate, banks, phases) in k.banked_link_payloads.items():
            if name in terms:
                per_wave = sum(wave_peak_sum(
                    ((sum(volumes.get((level, tensor), 0.0) for level, tensors in access.items() for tensor in tensors),
                      repetitions) for volumes, repetitions in panels), banks
                ) for panels in phases)
                terms[name] = max(terms[name], per_wave / (lane_rate * f_mem))
        return terms

    transfers = transfer_terms(k.access)
    stream_scale = _stack_stream_scale(hw, k)
    if stream_scale:                      # the stack's fraction of the home levels' stream rates (and their links)
        transfers = {x: v * stream_scale[x] if x in stream_scale else v for x, v in transfers.items()}
    terms.update(transfers)
    if k.net_s:
        terms[INTERCONNECT] = k.net_s / (f if f_off is None else f_off)
    combine = sum if k.serial_service else max
    compute = {unit: combine((terms.get(f"compute:{unit}", 0.0), terms.get(f"logic_ingress:{unit}", 0.0)))
               for unit in k.comp_cycles_s if k.comp_cycles_s[unit] > 0 or unit in k.operand_ingress}
    units = list(compute)
    all_conc = not k.serial_service and (
        k.overlap_units or all(_concurrent(hw, a, b) for i, a in enumerate(units) for b in units[i + 1:])
    )
    comp = (max if all_conc else sum)(compute.values()) if compute else 0.0
    others = {x: v for x, v in terms.items() if not x.startswith(("compute:", "logic_ingress:"))}
    if k.vector_dependency_s:
        terms["vector_dependency"] = k.vector_dependency_s / f
        comp = max(comp, terms["vector_dependency"])
    if k.overlap is not None:
        overlap = k.overlap
    if k.serial_service:
        overlap = False
    opaque = k.includes_memory_time or bool(k.tile_plans)
    entry = k.entry_read_tiers if k.fused and not opaque else None
    materialized = bool(k.memory_paths) and not (k.fused or opaque)
    phase_floors = []
    if k.ordered_memory:
        phased_terms: Dict[str, float] = {}
        memory_s = float()
        k.pipelined_staging = {}
        for phase in k.ordered_memory:
            seconds, detail, _ = _kernel_terms(hw, phase, f, False, mem_backend, f_off)
            phase_floors.append(seconds)
            memory_s += seconds
            k.pipelined_staging.update(phase.pipelined_staging)
            for key, value in detail.items():
                phased_terms[key] = phased_terms.get(key, float()) + value
        terms.update(phased_terms)
        t = comp + memory_s + others.get(INTERCONNECT, float())
    elif overlap or k.includes_memory_time:
        t = max([comp] + list(others.values()))
        causal, _ = completion(k.memory_paths, logic=f, memory=f_mem, compute_s=comp,
                               materialized=materialized, entry_tiers=entry, stream_scale=stream_scale)
        if causal > t:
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
            service = transfer_terms({lname: per_t})
            return max(service.values(), default=float()) / frac_l

        # the home a staging copy belongs to, from the declared path only: with_staging keys it
        # "<tensor>@<home>"; mappers that count staging themselves keep the tensor's name, whose
        # home is the level where it has unstaged traffic
        home_of = {t: lname for lname, per_t in k.access.items() for t, tr in per_t.items() if not tr.staged}

        def staged_home(t_: str) -> Optional[str]:
            base, _, at = t_.rpartition("@")
            return at if base and at in k.access else home_of.get(t_)

        own: Dict[str, Dict[str, LevelTraffic]] = {}
        staged_for: Dict[str, Dict[str, Dict[str, LevelTraffic]]] = {}     # home -> staging level -> traffic
        for lname, per_t in k.access.items():
            for t_, tr in per_t.items():
                h_ = staged_home(t_) if tr.staged else None
                if h_ and h_ != lname and lname in (_level(hw, h_).staged_through or ()):
                    staged_for.setdefault(h_, {}).setdefault(lname, {})[t_] = tr
                else:
                    own.setdefault(lname, {})[t_] = tr
        mem, added = 0.0, 0.0
        k.pipelined_staging = {}
        for lname, per_t in own.items():
            group = level_time(lname, per_t)
            for st_lvl, sub in staged_for.get(lname, {}).items():
                group = max(group, level_time(st_lvl, sub))
                k.pipelined_staging[st_lvl] = lname
            paths = tuple(path for path in k.memory_paths if path.tier == lname)
            causal, _ = completion(paths, logic=f, memory=f_mem, stream_scale=stream_scale)
            added += max(0.0, causal - group)
            mem += max(group, causal)
        service = comp + mem
        causal, _ = completion(k.memory_paths, logic=f, memory=f_mem, compute_s=comp,
                               materialized=materialized, serial=True, entry_tiers=entry, stream_scale=stream_scale)
        added += max(0.0, causal - service)
        t = max(service, causal) + others.get(INTERCONNECT, 0.0)
        if added:
            terms["memory_completion"] = added
    if k.mapped_boundaries:
        vector_floors = [k.mapped_vector_phases_s.get(i, float()) for i in range(len(k.mapped_boundaries))]
        native, _ = boundary_timing(k.mapped_boundaries, logic=f, memory=f_mem, memory_floors=phase_floors,
                                    vector_floors=vector_floors, post_array_floors=k.mapped_post_array_s,
                                    stream_scale=stream_scale)
        if native > t:
            terms["memory_completion"] = terms.get("memory_completion", float()) + native - t
            t = native
    if k.wafer_s:
        # The transferred input must reach its bank groups before the local operation.
        terms["link:wafer_stitch"] = k.wafer_s / f_mem
        t += terms["link:wafer_stitch"]
    # The kernel-side fixed times (stack floors, the minimum kernel time, the stack's fixed time per
    # kernel) slow with a uniform throttle (f_off None: the whole chip's clock drops); a compute-only
    # limit (f_off set) leaves them, as it leaves the memory system.
    f_fix = f if f_off is None else 1.0
    for name_, v in k.floor_s.items():    # the stack's per-row / per-index floors
        if v / f_fix > t:
            terms[name_] = v / f_fix
            t = v / f_fix
    if k.min_kernel_s / f_fix > t:        # the GPU-side floor of its kernels (ComputeUnit.min_kernel_us)
        terms["min_kernel"] = k.min_kernel_s / f_fix
        t = k.min_kernel_s / f_fix
    if k.fixed_s:                         # fixed time per kernel of the software stack, added
        terms["kernel_fixed"] = k.fixed_s / f_fix
        t += k.fixed_s / f_fix
    if not terms:
        return 0.0, terms, "none"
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


def _schedule(hw: HardwareSpec, kernels: Sequence[_Kernel], durations: Sequence[float],
              comm_overlap: bool, with_launch: bool = True, launch_mode: str = "eager",
              sync_s: Optional[float] = None,
              step_pre: Optional[Tuple[int, float, float]] = None,
              resource_times: Optional[Sequence[Mapping[str, float]]] = None) -> Tuple[float, List[float]]:
    """List schedule. Kernel launches go through one host queue that never waits for the
    device: in ``eager`` mode the host spends each kernel's ``launch_s`` before issuing it and a
    kernel cannot start before it has been issued; in ``graph`` mode one launch (the largest
    per-kernel cost) covers the whole step. A kernel with ``syncs`` (eager) makes the host wait
    until it has finished, then spend ``syncs x sync_s`` before issuing the next. ``step_pre``
    = (n, host s, GPU s): kernels the software stack launches per step outside the IR, issued
    first; they occupy the device (every unit) until the last of them finishes."""
    launch_s = max((k.launch_s for k in kernels), default=0.0) if with_launch else 0.0
    busy: Dict[str, float] = {}
    memory_busy: Dict[str, float] = {}
    shared = {f"memory:{m.name}" for m in hw.memory if m.scope != "per_unit"}
    finish: List[float] = [0.0] * len(kernels)
    starts: List[float] = [0.0] * len(kernels)
    host = launch_s if launch_mode == "graph" else 0.0

    def conflicts(a: str, b: str) -> bool:
        if a == b:
            return True
        if INTERCONNECT in (a, b):
            return not comm_overlap
        return not _concurrent(hw, a, b)

    gpu_pre = float()
    if step_pre and step_pre[0]:
        n_pre, host_pre, kern_pre = step_pre
        for _ in range(int(n_pre)):
            if launch_mode == "eager" and with_launch:
                host += host_pre
            gpu_pre = max(gpu_pre, host) + kern_pre
        for u in {u for k in kernels for u in k.units}:
            busy[u] = gpu_pre

    for i, k in enumerate(kernels):
        t0 = max((finish[d] for d in k.deps), default=0.0)
        occupied = {name: seconds for name, seconds in resource_times[i].items()
                    if name in shared or name.startswith("link:")} if resource_times is not None else {}
        for resource in occupied:
            t0 = max(t0, memory_busy.get(resource, 0.0))
        for r, until in busy.items():
            if any(conflicts(r, u) for u in k.units):
                t0 = max(t0, until)
        # An IR kernel the stack runs as n GPU kernels is issued one GPU kernel at a time: each
        # costs the host its launch, then runs t/n once issued and once the previous one is done
        # (a non-integer n, an expected count, as ceil(n) slices of n/ceil(n) launches each).
        eager = launch_mode == "eager" and with_launch
        n_k = k.n_kernels
        slices = max(math.ceil(n_k), 1) if eager else 1
        host_per = (k.launch_s * n_k / slices) if eager else float()
        t_slice = durations[i] / slices
        end = t0
        for j in range(slices):
            host += host_per
            begin = max(end, host) if j else max(t0, host)
            if j == 0:
                starts[i] = begin
            end = begin + t_slice
        finish[i] = end
        # The aggregate mapper does not locate each resource visit inside the
        # kernel. Reserve the entire interval so a delayed write cannot share
        # a port with another kernel's read. Disjoint ports can still overlap.
        for resource in occupied:
            memory_busy[resource] = finish[i]
        for u in k.units:
            busy[u] = max(busy.get(u, 0.0), finish[i])
        if k.syncs and launch_mode == "eager" and with_launch:
            host = max(host, max(finish[: i + 1])) + k.syncs * (sync_s or 0.0)
    return (max(finish + [host, gpu_pre]) if finish else gpu_pre), starts


EXCLUDABLE_TERMS = ("static_power", "launch", "staging", "thermal", "power_limit", "min_kernel", "kernel_fixed")
NOT_COMPUTED = "not computed (pass --sensitivity)"


def terms_included(excludes: Sequence[str], include_latency: bool, hw: HardwareSpec) -> Dict[str, bool]:
    """Which cost terms a report's numbers contain."""
    def has(prefix: str) -> bool:
        return not any(e.startswith(prefix) for e in excludes)
    return {"static_power": has("static power"), "launch": has("kernel launch"), "latency": bool(include_latency),
            "staging": has("staging"), "thermal": has("thermal limit"), "power_limit": has("board power limit"),
            "min_kernel": has("minimum kernel time"), "kernel_fixed": has("fixed kernel time"),
            "stack": has("software stack")}


def evaluate(hw: HardwareSpec, wl: Workload, *,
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
             chips: Optional[int] = None,
             include_latency: bool = DEFAULT_INCLUDE_LATENCY,
             reserve_shared_ports: bool = False,
             backends: Optional[Mapping[str, str]] = None,
             backend_options: Optional[Mapping[str, Mapping[str, Any]]] = None,
             launch_mode: Optional[str] = None,
             stack: Any = None,
             link_activity: Optional[Mapping[str, float]] = None,
             exclude_terms: Sequence[str] = (),
             floor_boundary: Optional[Mapping[str, Any]] = None,
             assumption_sensitivity: bool = False,
             provenance: bool = True,
             _pool_reserved_bytes: Optional[Mapping[str, float]] = None,
             _pool_partition_banks: Sequence[str] = (),
             _pool_reserved_regions: Optional[Mapping[str, Sequence[float]]] = None,
             _wafer_layout_only: bool = False,
             _mapping_observer: Optional[Callable[[int, ComputeUnit, Op, MappingResult, str,
                                                   Optional[str]], None]] = None) -> Report:
    """Evaluate one step of ``wl`` on ``hw``.

    Options (all recorded in ``Report.options``; apply them identically to every
    design you compare):

    mapper: mapper name for every unit, a ``{unit_name: mapper_name}`` dict (``"*"`` =
        default), or a Mapper instance. Default: ``ComputeUnit.mapper``, else
        ``hw.meta['mapper']``, else ``noblewoods.mappers.default_mapper_name(op.kind)``
        (analytic at this API; the design command supplies AccelForge).
    mapper_options: passed to mapper factories (analytic: ``double_buffered``, ``fill_drain``).
    overlap: overlap compute with memory transfers inside a kernel (False = sum).
    comm_overlap: let collectives run concurrently with compute (ops implicitly after a
        collective do not wait for it). Default ``wl.meta['comm_overlap']`` or False.
    priority: residency order of tensor classes (rest by traffic/byte).
    pin: ``{tensor_name or 'cls:<class>': level}``.
    placement: ordered tensor/class/layer and MoE expert rules from ``noblewoods.placement``.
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
        (see :mod:`noblewoods.backends`); default ``hw.meta['backends']``, then the built-ins
        (alpha_beta, roofline, fields, w_per_mm2).
    backend_options: ``{slot: {option: value}}`` passed to the backend factories.
    launch_mode: ``"eager"`` (``system.launch_overhead_us`` per kernel, a fused group is one
        kernel) or ``"graph"`` (CUDA-graph style: one launch per step). Default
        ``wl.meta['launch_mode']`` or eager. Applies to every design in a sweep.
    stack: a software-stack profile (name in ``noblewoods/presets/stacks``, path, dict or
        :class:`noblewoods.stacks.StackProfile`): kernels and bytes per IR op that the stack
        does not fuse, and optionally what it fuses. None = one kernel and the compulsory bytes
        per IR op (stated in ``Report.excludes``).
    link_activity: ``{tensor name | "cls:<class>": bit-toggle probability}`` of data crossing
        links. This mapping can also be declared in ``wl.meta['link_activity']``. A link that splits its energy
        (``fixed_pj_per_bit`` + activity x ``switching_pj_per_toggle``) is charged at that
        activity; otherwise, and for tensors not listed, at the link's characterized activity.
    exclude_terms: cost terms to leave out even when the hardware states them
        (``static_power``, ``launch``, ``staging``, ``thermal``, ``power_limit``,
        ``min_kernel``), to compare designs on a common basis; recorded in ``Report.terms``.
    floor_boundary: report physical service floors for a stage call. An empty mapping
        specifies cold inputs and materialized writes. See docs/backends/PHYSICAL_FLOORS.md.
    assumption_sensitivity: also compute d log(tokens/J) and d log(tokens/s) for every stated
        assumption the run used (2 evaluations each). Off by default; the assumptions are
        always listed in ``Report.assumptions_used``.
    """
    warnings: List[str] = []
    if not wl.ops:
        raise EvaluationError(f"workload {wl.name!r} has no ops")
    mapper_options = dict(mapper_options or {})
    fmt_fallback = dict(fmt_fallback or {})
    unit_for = dict(unit_for or {})
    if comm_overlap is None:
        comm_overlap = bool(wl.meta.get("comm_overlap", False))
    launch_mode = launch_mode or wl.meta.get("launch_mode") or "eager"
    skip_terms = set(exclude_terms)
    unknown_terms = skip_terms - set(EXCLUDABLE_TERMS)
    if unknown_terms:
        raise EvaluationError(f"exclude_terms {sorted(unknown_terms)} unknown; choose from {EXCLUDABLE_TERMS}")
    if launch_mode not in ("eager", "graph"):
        raise EvaluationError(f"launch_mode must be eager|graph, got {launch_mode!r}")
    call_opts: Dict[str, Any] = dict(
        mapper=mapper, mapper_options=mapper_options, overlap=overlap, comm_overlap=comm_overlap, priority=priority,
        pin=pin, placement=placement, allowed_classes=allowed_classes, thermal_policy=thermal_policy,
        link_die_fraction=link_die_fraction,
        fmt_fallback=fmt_fallback, unit_for=unit_for, chips=chips, include_latency=include_latency,
        reserve_shared_ports=reserve_shared_ports,
        backends=backends, backend_options=backend_options, launch_mode=launch_mode, stack=stack,
        link_activity=link_activity, exclude_terms=tuple(exclude_terms), floor_boundary=floor_boundary)
    peer_bytes = dict(_pool_reserved_bytes or {})
    if any(name not in {level.name for level in hw.memory} or type(size) not in (int, float)
           or not math.isfinite(size) or size < 0 for name, size in peer_bytes.items()):
        raise EvaluationError("shared pool residence needs finite, non-negative bytes on installed tiers")
    if peer_bytes:
        call_opts["_pool_reserved_bytes"] = peer_bytes
    peer_regions = {name: tuple(float(size) for size in sizes) for name, sizes in (_pool_reserved_regions or {}).items()}
    if any(name not in peer_bytes or any(not math.isfinite(size) or size < 0 for size in sizes)
           for name, sizes in peer_regions.items()):
        raise EvaluationError("shared pool residence by reticle needs finite, non-negative bytes on reserved tiers")
    if peer_regions:
        call_opts["_pool_reserved_regions"] = peer_regions
    act_given = {**dict(wl.meta.get("link_activity") or {}), **dict(link_activity or {})}
    for key, val in act_given.items():
        if not 0.0 <= float(val) <= 1.0:
            raise EvaluationError(f"link_activity[{key!r}] = {val} is not a probability")
    preferred, shard_banks = {}, {}
    source_workload = wl
    if placement or _pool_partition_banks:
        from noblewoods.placement import prepare_placement

        wl, preferred, shard_banks = prepare_placement(wl, placement or (), partition_banks=_pool_partition_banks)
    if _pool_partition_banks:
        call_opts["_pool_partition_banks"] = _pool_partition_banks
    tensor_cls = {a.tensor.name: a.tensor.cls for o in wl.ops for a in o.accesses}
    link_act_used: Dict[str, Dict[str, Any]] = {}
    unsplit_act: set = set()
    profile = load_stack(stack) if stack is not None else None
    hw = _stack_fusion(hw, profile)
    policy = thermal_policy or hw.thermal.policy
    if policy not in ("throttle", "reject", "ignore"):
        raise EvaluationError(f"thermal policy must be throttle|reject|ignore, got {policy!r}")
    wafer = None
    if hw.meta.get("fabric", {}).get("wafer_stitch"):
        from noblewoods.wafer import WaferTraffic

        wafer = WaferTraffic(hw)
    n_chips = workload_chips(wl)
    if hw.meta.get("fabric") and _parallelism(wl).get("pp", _PAR.pp) > _PAR.pp:
        raise EvaluationError("fabric throughput evaluation needs the capacity, work and transfers of every "
                              "pipeline stage; set workload.parallelism.pp to 1 or inspect hardware alone")
    if chips is not None and int(chips) != n_chips:
        raise EvaluationError(f"chips={chips} but workload {wl.name!r} is a per-chip program for {n_chips} chip(s) "
                              f"(its parallelism); rebuild the workload for the parallelism you want")
    if n_chips > hw.system.chips:
        if hw.meta.get("fabric"):
            raise EvaluationError(f"workload.parallelism requires {n_chips} ranks but the hardware installs "
                                  f"{hw.system.chips}; adjust workload.parallelism or "
                                  "system.packages × system.ranks_per_package")
        raise EvaluationError(
            f"workload runs on {n_chips} chips but {hw.name!r} has system.chips={hw.system.chips} "
            f"(set system.chips in the YAML or --set system.chips={n_chips})")

    be = resolve_backends(hw, backends, backend_options,
                          excluded=("thermal",) if "thermal" in skip_terms else ())
    mem_be, vec_be, coll_be, th_be = be["memory"], be["vector"], be["collective"], be["thermal"]

    # ---- mappers ---------------------------------------------------------------------
    mapper_cache: Dict[str, Mapper] = {}

    def mapper_for(unit: ComputeUnit, op_kind: str) -> Mapper:
        if mapper is not None and not isinstance(mapper, (str, Mapping)):
            return mapper  # a Mapper instance
        name = None
        if isinstance(mapper, Mapping):
            name = mapper.get(unit.name) or mapper.get("*")
        elif isinstance(mapper, str):
            name = mapper
        name = (name or getattr(unit, "mapper", "") or hw.meta.get("mapper")
                or default_mapper_name(op_kind))
        if name not in mapper_cache:
            mapper_cache[name] = make_mapper(name, **mapper_options)
        return mapper_cache[name]

    # ---- fusion and residency (transients decided per value occurrence) -------------------
    groups = fused_groups(hw, wl)
    internal_acc = classify_transients(wl, groups)
    all_trans = {a.tensor.name for op in wl.ops for a in op.accesses if a.tensor.transient}
    materialized = {wl.ops[i].accesses[j].tensor.name for (i, j), ok in internal_acc.items() if not ok}
    internal = all_trans - materialized
    loc_lvl = local_level(hw)
    native_groups = {}
    group_fallbacks = {}
    if profile is None:
        for group, indices in groups.items():
            ops = tuple(wl.ops[i] for i in indices)
            if not any(op.kind == "matmul" for op in ops):
                continue
            selected = tuple(select_unit(hw, op, fmt_fallback, unit_for) for op in ops)
            units = tuple(unit for unit, _, _ in selected)
            matrix = [(op, unit) for op, unit in zip(ops, units) if op.kind == "matmul"]
            mp = mapper_for(matrix[0][1], "matmul")
            classify_group = getattr(mp, "group_kind", None)
            if classify_group is None:
                continue
            if any(op != effective for op, (_, effective, _) in zip(ops, selected)):
                group_fallbacks[group] = "joined plans require the declared operation formats"
                continue
            if indices != list(range(indices[0], indices[-1] + 1)):
                group_fallbacks[group] = "joined plans require contiguous group members"
                continue
            if any(mapper_for(unit, op.kind) is not mp for op, unit in matrix):
                group_fallbacks[group] = "group contractions use different mappers"
                continue
            kind, reason = classify_group(ops, units)
            if kind is None:
                group_fallbacks[group] = reason
                continue
            values = mp.internal_group_values(ops, kind)
            if not all(internal_acc.get((i, j), False) for i in indices
                       for j, access in enumerate(wl.ops[i].accesses) if access.tensor.name in values):
                group_fallbacks[group] = "a joined intermediate is also materialized outside the group"
                continue
            native_groups[group] = (mp, indices, ops, units, matrix[0][1], kind)
    legacy = {group: indices for group, indices in groups.items() if group not in native_groups}
    legacy_accesses = {ij: state for ij, state in internal_acc.items() if wl.ops[ij[0]].fusion_group in legacy}
    staging, scratch = _buffer_reservations(hw, wl, legacy, legacy_accesses, loc_lvl)
    home, res_records, used = plan_residency(hw, wl, priority=priority, pin=pin,
                                             allowed_classes=allowed_classes, skip=internal,
                                             preferred=preferred, aliases=shard_banks, comm_overlap=comm_overlap,
                                             reserved_bytes={m.name: peer_bytes.get(m.name, 0.0) + staging.get(m.name, 0.0) +
                                                             scratch.get(m.name, 0.0) for m in hw.memory})
    wafer_resident_excess = {}
    reticle_occupancy = {}
    if _wafer_layout_only and wafer is None:
        return res_records
    if wafer is not None:
        attention_groups = (ops for _, _, ops, _, _, kind in native_groups.values() if kind == "attention")
        res_records, regional = wafer.place_cache(attention_groups, res_records, operations=wl.ops)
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
            inner = internal_acc.get((i, j), False)
            lvl = loc_lvl if inner else _level(hw, home[t])
            if t in out_ and out_[t].name != lvl.name:      # one op, two roles: charge the materialized one
                lvl = _level(hw, home[t])
            out_[t] = lvl
        return out_

    floor_stage = None
    if floor_boundary is not None:
        from noblewoods.physical_floor import StageFloor, boundary_credit

        credit = boundary_credit(floor_boundary)
        if profile is None:
            floor_stage = StageFloor(hw, wl, credit, ranks=n_chips, staging="staging" not in skip_terms,
                                     expert_aliases=shard_banks)
        else:
            credit.validate_hardware(hw)

    # Native workspace has bank-local allocations after residency, DMA staging,
    # controller queues and fused scratch. A bank slot is reserved for the entire kernel.
    mapper_workspace: Dict[str, Dict[str, float]] = {}
    residency_policy = hw.meta.get("residency", {})
    bank_regions = residency_policy.get("bank_regions", {})
    bank_stripes = residency_policy.get("bank_stripe_bytes", {})
    concurrent_workspace = any(u.concurrent_with for u in hw.compute)

    def workspace_budgets(unit: ComputeUnit) -> Dict[str, WorkspaceBudget]:
        budgets = {}
        for level in hw.memory:
            name = level.name
            regions = bank_regions.get(name, unit.count if level.scope == "per_unit" else 1)
            slots_per_region = math.ceil(unit.count / regions)
            granule = math.ceil(bank_stripes.get(name, 0) / regions or level.access_granularity_bytes or 1)
            capacity = math.floor(level_capacity(hw, level) / regions)
            occupied = peer_bytes.get(name, 0.0) + used[name] + staging.get(name, 0.0) + scratch.get(name, 0.0)
            occupied += wafer_resident_excess.get(name, float())
            occupied += sum(workspace.get(name, 0.0) for u, workspace in mapper_workspace.items()
                            if concurrent_workspace and u != unit.name)
            # A partially occupied stripe can still fill another bank granule.
            allocated = math.ceil(occupied / (regions * granule)) * granule
            free = max(0, (capacity - allocated) // slots_per_region)
            budgets[name] = WorkspaceBudget(free, regions * slots_per_region, granule)
        return budgets

    def reserve_workspace(unit: ComputeUnit, plan: TilePlan) -> None:
        reservation = mapper_workspace.setdefault(unit.name, {})
        for level, size in plan.reserved_bytes.items():
            reservation[level] = max(reservation.get(level, 0.0), size)

    def wafer_weight_routes(plan):
        if plan.bank_local_input_roles and (plan.grid["m"] > 1 or plan.grid["g"] > 1):
            # Row and instance partitions can reuse a weight slice on
            # different reticles. Drive them from its single striped copy.
            return set(plan.bank_local_input_roles)
        return set()

    def apply_bank_service(kernel: _Kernel, unit: ComputeUnit, plan: TilePlan, fmt, workspace_tier=None) -> None:
        installed = unit.operand_ingress_bytes_per_s
        if installed is not None:
            seconds = plan.ingress_wave_bytes / (installed / unit.count)
            active = installed * plan.active_banks / unit.count
            kernel.operand_ingress[unit.name] = {
                "bytes": plan.ingress_bytes, "installed_bytes_per_s": installed,
                "active_bytes_per_s": active, "seconds": seconds,
                "effective_bytes_per_s": plan.ingress_bytes / seconds if seconds else 0.0,
            }
        routes = hw.meta.get("fabric", {}).get("controller_routes", {})
        if not plan.panels:
            return
        if include_latency:
            kernel.mapped_boundaries = compile_boundaries(
                hw, unit, plan, fmt,
                lambda access: with_staging(hw, access) if "staging" not in skip_terms else access, mem_be,
            )
        local_tiers = {level.name for level in hw.memory if level.scope == "per_unit"}
        if workspace_tier is not None:
            local_tiers.add(workspace_tier)
        if not local_tiers and not routes and wafer is None:
            return
        def panel_accesses(panel):
            accesses = {}
            for tier, operands in panel.operand_traffic_by_level.items():
                for role, traffic in operands.items():
                    _add_access(accesses, {tier: {plan.operands[role]: traffic}})
            return with_staging(hw, accesses) if "staging" not in skip_terms else accesses

        phases = tuple(tuple((panel_accesses(panel), panel.repetitions) for panel in panels)
                       for panels in plan.panel_phases or (plan.panels,))
        for level in local_tiers:
            regions = (unit.count if _level(hw, level).scope == "per_unit" else
                       bank_regions.get(level, 1))
            kernel.banked_memory_accesses[level] = unit.count, regions, tuple(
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
            if name is None:
                continue
            controller_banks = route["lane_count"] // route["lanes_per_bank"]
            per_bank_rate = hw.link(name).bandwidth_bytes_per_s / controller_banks
            tiers = {level.name for level in hw.memory if name in link_path(level)}
            payloads = tuple(tuple(
                ({(tier, tensor): traffic.bytes for tier, tensors in accesses.items()
                  if tier in tiers for tensor, traffic in tensors.items()}, repetitions)
                for accesses, repetitions in panels) for panels in phases
            )
            kernel.banked_link_payloads[f"link:{name}"] = per_bank_rate, unit.count, payloads

        if plan.panel_phases:
            ordered = []
            for index, panels in enumerate(phases):
                phase = _Kernel(kernel.name, [], (), fused=True, serial_service=True)
                for accesses, repetitions in panels:
                    scaled = {level: {
                        name: dataclasses.replace(traffic, read_bytes=traffic.read_bytes * repetitions,
                                                  write_bytes=traffic.write_bytes * repetitions,
                                                  gather_reads=traffic.gather_reads * repetitions)
                        for name, traffic in by_tensor.items()
                    } for level, by_tensor in accesses.items()}
                    _add_access(phase.access, scaled)
                phase.banked_memory_accesses = {
                    name: (banks, regions, (panels[index],))
                    for name, (banks, regions, panels) in kernel.banked_memory_accesses.items()
                }
                phase.banked_link_payloads = {
                    name: (rate, banks, (panels[index],))
                    for name, (rate, banks, panels) in kernel.banked_link_payloads.items()
                }
                if include_latency:
                    phase.memory_paths = memory_paths(hw, phase.access, mem_be)
                ordered.append(phase)
            kernel.ordered_memory = tuple(ordered)


    shape_cache: Dict[Tuple, Tuple[MappingResult, Tuple[str, ...], Optional[str]]] = {}
    native_plan_cache = native_plans()
    cache_stats = {"hits": 0, "misses": 0}
    calibrated_fallbacks: set = set()

    def run_mapper(op: Op, unit: ComputeUnit, hl: Mapping[str, MemoryLevel], k: _Kernel
                   ) -> Tuple[MappingResult, Optional[str]]:
        mp = mapper_for(unit, op.kind)
        plan_candidates = getattr(mp, "plan_candidates", None)
        can_plan = plan_candidates is not None and op.kind == "matmul"
        group_reason = (group_fallbacks.get(k.name, "GEMM belongs to a fused kernel")
                        if can_plan and k.fused else None)
        budgets = workspace_budgets(unit) if can_plan and profile is None and not k.fused else None
        names = tuple(a.tensor.name for a in op.accesses)
        alias = tuple(names.index(n_) for n_ in names)          # which accesses share a tensor
        key = (getattr(mp, "name", type(mp).__name__), id(mp), unit.name, bool(unit.gemm_tiling), op.kind, op.compute_fmt, op.flops,
               op.m, op.n, op.k, op.count, tuple(sorted(op.vector_ops.items())), op.gather_rows,
               op.gather_row_bytes, alias,
               (k.fused, tuple(budgets.items()) if budgets is not None else None,
                tuple((name, act_given.get(name, act_given.get(shard_banks.get(name, name))))
                      for name in names) if budgets is not None and act_given else None) if can_plan else None,
               tuple((a.tensor.cls, a.tensor.fmt, a.tensor.bytes, a.tensor.transient, a.read_bytes, a.write_bytes,
                      a.operand_bytes, hl[a.tensor.name].name) for a in op.accesses))
        hit = shape_cache.get(key)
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
            plan = res.plan
            if plan is not None:
                plan = dataclasses.replace(plan, operands={role: rename[name] for role, name in plan.operands.items()})
                reserve_workspace(unit, plan)
            return dataclasses.replace(res, accesses=acc_new, notes=list(res.notes),
                                       cycles_by_class=dict(res.cycles_by_class), plan=plan), group_reason or fallback
        cache_stats["misses"] += 1
        fallback = None
        candidates = ()
        if budgets is not None:
            candidates, fallback = plan_candidates(op, unit, hw, hl, budgets)
        elif can_plan:
            fallback = group_reason or "a software stack profile supplies the mapping assumptions"
        if candidates:
            res = min(candidates, key=lambda candidate: candidate_cost(candidate, unit, k, op.compute_fmt))
            reserve_workspace(unit, res.plan)
        else:
            res = mp.map(op, unit, hw, dict(hl))
        for lname in res.accesses:
            _level(hw, lname)
        shape_cache[key] = (res, names, fallback)
        return res, fallback

    # ---- interconnect ------------------------------------------------------------------
    ic = resolved_interconnect(hw)
    missing_energy: set = set()

    kernels: List[_Kernel] = []
    full_read_links: set = set()

    def stationary_register_cost(unit: ComputeUnit, fmt: str, plan: TilePlan, notes: List[str]):
        writes_for_array, mode = weight_load_writes(unit)
        writes_per_value = writes_for_array // math.prod(unit.shape)
        values = plan.native_stationary_values
        writes = values * writes_per_value
        pj = unit.stationary_write_energy_pj.get(fmt, unit.weight_load_pj_per_pe.get(fmt))
        if pj is None:
            notes.append(f"stationary register writes lack energy on {unit.name} at {fmt}")
        return {"native_operand_values_written": values, "physical_tile_loads": plan.stationary_loads,
                "writes_per_operand_value": writes_per_value, "charged_writes": writes,
                "energy_pj_per_write": pj, "energy_j": writes * (pj or 0.0) * PJ, "mode": mode}

    def candidate_cost(result: MappingResult, unit: ComputeUnit, kernel: _Kernel, fmt: str
                       ) -> Tuple[float, float, float]:
        plan = result.plan
        trial = _Kernel(kernel.name, [], (unit.name,), fused=False)
        trial.comp_cycles_s[unit.name] = result.cycles / (unit.freq_ghz * HZ_PER_GHZ)
        apply_bank_service(trial, unit, plan, fmt)
        trial.access = result.accesses if "staging" in skip_terms else with_staging(hw, result.accesses)
        if include_latency:
            trial.memory_paths = memory_paths(hw, trial.access, mem_be)
            trial.tile_plans[kernel.name] = plan
        price_accesses(trial, trial.access, timed=None, record=False)
        if wafer is not None:
            price_wafer_plan(trial, unit, plan)
        if unit.min_kernel_us and "min_kernel" not in skip_terms:
            trial.min_kernel_s = unit.min_kernel_us * US
        rule = overlap_rule(hw, kernel.pattern, None) if kernel.pattern is not None else None
        seconds, _, _ = _kernel_terms(hw, trial, 1.0, overlap if rule is None else rule, mem_be)
        register = stationary_register_cost(unit, fmt, plan, [])
        return seconds, sum(trial.energy.values()) + register["energy_j"], sum(plan.reserved_bytes.values())

    def wafer_operand_payload(acc):
        # Operations without an ordered bank plan use rank-wide transfers.
        # This includes updates to the placed KV cache.
        return sum(tr.bytes if tensor_cls.get(name) == "kv_cache" else tr.read_bytes
                   for traffic in acc.values() for name, tr in traffic.items()
                   if tensor_cls.get(name) != "weight")

    def price_wafer_transfer(kernel, transfer, phase=None):
        if not transfer.edge_usage:
            return
        kernel.wafer_s += transfer.seconds
        if phase is not None:
            kernel.wafer_phase_s[phase] = kernel.wafer_phase_s.get(phase, float()) + transfer.seconds
        kernel.wafer_transfers.append(transfer)
        kernel.units = tuple(sorted(set(kernel.units) | {INTERCONNECT}))
        energy_key = f"link:{wafer.name}"
        kernel.energy[energy_key] = kernel.energy.get(energy_key, 0.0) + wafer.energy(transfer)

    def price_wafer_plan(kernel, unit, plan):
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
        for index, panels in enumerate(phases):
            extra = kernel.wafer_input_packets if not index else None
            for transfer in wafer.mapped_inputs(panels, unit.count, roles, shared_roles, extra):
                price_wafer_transfer(kernel, transfer, index)
        if plan.mailbox_tier is not None:
            # Producer-local mailbox reads follow all shard writes. The
            # joined evaluator serializes this service with its bank phases.
            for index, transfer in enumerate(wafer.mailbox(plan, unit.count), 1):
                price_wafer_transfer(kernel, transfer, index if plan.exchange_scans else len(phases) - 1)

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

    def route_classes(op_eff: Op, unit: ComputeUnit) -> List[Tuple[ComputeUnit, Op]]:
        """Split a vector op's element-op classes over the units that list them (an exp on an SFU
        unit, the rest on the vector unit). Classes the chosen unit lists stay on it."""
        if not op_eff.vector_ops or unit.kind not in VECTOR_KINDS:
            return [(unit, op_eff)]
        parts: Dict[str, Dict[str, float]] = {}
        available = (unit, *(u for u in vec_units if u.name != unit.name))
        for c, n_ in op_eff.vector_ops.items():
            target = next((u for u in available if (class_value(u.vector_rates, c, op_eff.compute_fmt) or 0) > 0), None)
            if target is None:
                raise EvaluationError(
                    f"op {op_eff.name!r} needs {c!r} element-ops but no vector unit on {hw.name!r} states a positive "
                    f"vector_rates[{c!r}] (or [{c}:{op_eff.compute_fmt}])")
            parts.setdefault(target.name, {})[c] = n_
        out_ = []
        for uname, vops in parts.items():
            u = hw.unit(uname)
            share = sum(vops.values()) / max(sum(op_eff.vector_ops.values()), 1e-300)
            sub = dataclasses.replace(op_eff, vector_ops=vops, flops=op_eff.flops * share,
                                      accesses=op_eff.accesses if u is unit else ())
            out_.append((u, sub))
        return out_

    def vector_work(op, counts):
        return dataclasses.replace(op, vector_ops=counts, flops=sum(
            amount * FLOPS_PER_ELEMENT_OP.get(cls, float()) for cls, amount in counts.items()
        ))

    def mapped_vector_op(op, member):
        bound = dataclasses.replace(op, accesses=(), compute_fmt=member.compute_fmt or op.compute_fmt)
        modeled = bound if member.issued_vector_ops is None else vector_work(bound, member.issued_vector_ops)
        if member.floor_vector_ops is not None:
            bound = vector_work(bound, member.floor_vector_ops)
        return bound, modeled

    def mapped_vector_service(vc, sub, unit, member, matrix):
        if member.bank_work_by_class:
            counts = {cls: amount * member.bank_work_by_class[cls] for cls, amount in sub.vector_ops.items()}
            bank = dataclasses.replace(unit, count=unit.count // matrix.count)
            work = vector_work(sub, counts)
            service = _vector_result(vec_be.vector_op_cost(work, bank, hw, {}), bank, work)
            return service.time_s, service.bound
        if member.bank_work is not None:
            return vc.time_s * matrix.count * member.bank_work, vc.bound
        return vc.time_s, vc.bound

    def mapped_vector_boundary(kernel, sub, unit, member, matrix, member_index):
        if not kernel.mapped_boundaries:
            return
        bank = dataclasses.replace(unit, count=unit.count // matrix.count)

        def bank_work_s(ops):
            counts = {cls: count for cls, count in ops.items() if cls in sub.vector_ops and count}
            if not counts:
                return float()
            work = vector_work(sub, counts)
            return _vector_result(vec_be.vector_op_cost(work, bank, hw, {}), bank, work).time_s

        for index, ops in enumerate(member.phase_vector_ops):
            kernel.mapped_vector_phases_s[index] = max(kernel.mapped_vector_phases_s.get(index, float()),
                                                       bank_work_s(ops))
        for phase, boundary in enumerate(kernel.mapped_boundaries):
            for index, wave in enumerate(boundary.last_wave):
                if wave.post_array_member == member_index and wave.post_array_ops:
                    key = phase, index
                    kernel.mapped_post_array_s[key] = max(kernel.mapped_post_array_s.get(key, float()),
                                                          bank_work_s(wave.post_array_ops))

    def joined_vector_failure(group, ops, units, matrix):
        for op, unit, member in zip(ops, units, group.members):
            if unit.kind in VECTOR_KINDS:
                _, modeled = mapped_vector_op(op, member)
                try:
                    routed = route_classes(modeled, unit)
                except EvaluationError as error:
                    return str(error)
                for target, _ in routed:
                    if target.count % matrix.count:
                        return (f"joined vector unit {target.name!r} has {target.count} lanes, which cannot be "
                                f"placed evenly across {matrix.count} matrix banks")
        return None

    def configure_joined_kernel(k, plan, matrix, fmt):
        k.tile_plans[k.name] = plan
        k.serial_service = True
        apply_bank_service(k, matrix, plan, fmt, loc_lvl.name)
        register = stationary_register_cost(matrix, fmt, plan, k.notes)
        k.stationary_register_loads[k.name] = register
        k.energy[f"compute:{matrix.name}"] = register["energy_j"]
        if wafer is not None:
            price_wafer_plan(k, matrix, plan)

    def joined_candidate_cost(group, kernel, ops, units, matrix, fmt):
        trial = _Kernel(kernel.name, [], tuple(sorted({unit.name for unit in units})), fused=True)
        configure_joined_kernel(trial, group.plan, matrix, fmt)
        for member_index, (op, unit, member) in enumerate(zip(ops, units, group.members)):
            acc = member.accesses if (member.includes_staging or "staging" in skip_terms) else with_staging(
                hw, member.accesses
            )
            _add_access(trial.access, acc)
            if not trial.ordered_memory and not trial.wafer_backing_reads:
                price_accesses(trial, acc, timed=False, record=False)
            if unit.kind in VECTOR_KINDS:
                _, modeled = mapped_vector_op(op, member)
                for target, sub in route_classes(modeled, unit):
                    vc = _vector_result(vec_be.vector_op_cost(sub, target, hw, {}), target, sub)
                    seconds, _ = mapped_vector_service(vc, sub, target, member, matrix)
                    mapped_vector_boundary(trial, sub, target, member, matrix, member_index)
                    trial.comp_cycles_s[target.name] = trial.comp_cycles_s.get(target.name, float()) + seconds
                    component = f"compute:{target.name}"
                    trial.energy[component] = trial.energy.get(component, float()) + vc.energy_j
            else:
                seconds = member.cycles / (unit.freq_ghz * HZ_PER_GHZ)
                trial.comp_cycles_s[unit.name] = trial.comp_cycles_s.get(unit.name, float()) + seconds
                issued = member.issued_macs if member.issued_macs is not None else macs_of(op)
                component = f"compute:{unit.name}"
                energy = issued * unit.energy_pj_per_mac.get(op.compute_fmt, float()) * PJ
                trial.energy[component] = trial.energy.get(component, float()) + energy
        if trial.ordered_memory:
            price_joined_phases(trial, record=False)
        elif trial.wafer_backing_reads:
            reconcile_wafer_backing_reads(trial)
            price_accesses(trial, trial.access, timed=None, record=False)
        else:
            price_accesses(trial, trial.access, timed=True, record=False)
        if include_latency:
            trial.memory_paths = memory_paths(hw, trial.access, mem_be)
        if "min_kernel" not in skip_terms:
            trial.min_kernel_s = max((hw.unit(name).min_kernel_us or float() for name in trial.comp_cycles_s),
                                     default=float()) * US
        seconds, _, _ = _kernel_terms(hw, trial, 1.0, overlap, mem_be)
        return seconds, sum(trial.energy.values()), sum(group.plan.reserved_bytes.values())

    def price_accesses(k: _Kernel, accesses: Mapping[str, Mapping[str, LevelTraffic]], *,
                       timed: Optional[bool], record: bool = True) -> None:
        for lname, per_t in accesses.items():
            lvl = _level(hw, lname)
            if timed is not None and bool(lvl.dram_timing) != timed:
                continue
            streamed = [tr for tr in per_t.values() if not tr.random]
            s_b = sum(tr.bytes for tr in streamed)
            rf_l = sum(tr.read_bytes for tr in streamed) / s_b if s_b > 0 else None
            directions = dict(zip(per_t, memory_access_directions(lvl, per_t.values())))
            pj = [_level_access_energy_pj(mem_be, lvl, tr, rf_l, dq_bytes=directions[name][1])
                  for name, tr in per_t.items()]
            if record and any(x is None for x in pj):
                missing_energy.add(f"memory.{lname}.energy_pj_per_bit")
            e_lvl = sum(x for x in pj if x is not None)
            k.energy[f"memory:{lname}"] = k.energy.get(f"memory:{lname}", 0.0) + e_lvl * PJ
            for pos, ln in enumerate(link_path(lvl)):
                lk = hw.link(ln)
                if lk.energy_pj_per_bit is None:
                    if record:
                        missing_energy.add(f"links.{ln}.energy_pj_per_bit")
                    continue
                split = lk.fixed_pj_per_bit is not None and lk.switching_pj_per_toggle is not None
                read_share = read_host_share(lk) if lvl.drives_link and not pos else None
                if record and lvl.drives_link and not pos and read_share is None:
                    full_read_links.add(f"{ln} (behind {lvl.name})")
                e_link = 0.0
                for tname, (useful, dq) in directions.items():
                    alpha = act_given.get(tname, act_given.get(shard_banks.get(tname, tname),
                                                              act_given.get(f"cls:{tensor_cls.get(tname)}")))
                    if record and alpha is not None and not split:
                        unsplit_act.add(ln)
                    pj_bit = (lk.fixed_pj_per_bit + (lk.activity if alpha is None else float(alpha))
                              * lk.switching_pj_per_toggle) if split else lk.energy_pj_per_bit
                    carried = dq if is_dram_attachment(lvl, pos) else useful
                    billed = carried.bytes if read_share is None else carried.read_bytes * read_share + carried.write_bytes
                    e_link += billed * BITS_PER_BYTE * pj_bit * PJ
                    if record:
                        act_rec = link_act_used.setdefault(ln, {"characterized_activity": lk.activity, "split": split,
                                                                "workload_activity": {}})
                        if alpha is not None and split:
                            act_rec["workload_activity"][tname] = float(alpha)
                k.energy[f"link:{ln}"] = k.energy.get(f"link:{ln}", 0.0) + e_link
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

    mapped_members = {}
    for i, op in enumerate(wl.ops):
        wafer_routed = False
        if op.fusion_group in groups:
            if op.fusion_group in group_kernel:
                k = kernels[group_kernel[op.fusion_group]]
            else:
                k = _Kernel(name=op.fusion_group, ops=[], units=(), fused=True)
                k.pattern = op.fusion_kind
                if k.pattern not in (hw.fusion.overlap or {}):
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
        floor_routes = []
        if k.fused and k.name in native_groups and len(k.ops) == 1:
            mp, indices, ops, units, matrix, kind = native_groups[k.name]
            homes = {name: level for index, member in zip(indices, ops)
                     for name, level in op_home_levels(index, member).items()}
            from noblewoods.mappers.accelforge import AccelForgeMapper

            budgets = workspace_budgets(matrix)
            if type(mp) is AccelForgeMapper:
                candidates, reason = native_plan_cache.candidates(mp, ops, units, hw, homes, loc_lvl, budgets, kind)
            else:
                candidates, reason = mp.group_candidates(ops, units, hw, homes, loc_lvl, budgets, kind)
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
                group = min(candidates, key=lambda candidate: joined_candidate_cost(candidate, k, ops, units, matrix, fmt))
            else:
                group = next(iter(candidates), None)
            if group is None:
                # A declined group retains the analytical fusion contract.
                # Its workspace must fit with the existing homes and all other buffers.
                legacy[k.name] = indices
                legacy_internal = {ij: state for ij, state in internal_acc.items()
                                   if wl.ops[ij[0]].fusion_group in legacy}
                _, fallback_scratch = _buffer_reservations(hw, wl, legacy, legacy_internal, loc_lvl)
                for level_name, size in fallback_scratch.items():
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
                reserve_workspace(matrix, group.plan)
                configure_joined_kernel(k, group.plan, matrix, fmt)
                k.mappers.add(mp.name)
        member_index, mapped_member = mapped_members.pop(i, (None, None))
        if op.kind == "collective":
            if not op.collective:
                raise EvaluationError(f"collective op {op.name!r} has no collective pattern")
            p = _collective_group(op, wl, n_chips, warnings)
            if p > hw.system.chips:
                raise EvaluationError(f"collective {op.name!r} spans {p} chips; hardware has {hw.system.chips}")
            info = _collective_info(wl).get(op.name) or {}
            if info.get("payload_bytes") and abs(float(info["payload_bytes"]) - op.collective_bytes) > \
                    _REL_TOL * float(info["payload_bytes"]):
                warnings.append(f"collective {op.name!r}: collective_bytes {op.collective_bytes:.6g} differs from "
                                f"the payload {float(info['payload_bytes']):.6g} the builder recorded")
            if p > 1 and op.collective_bytes > 0:
                if hw.meta.get("fabric") and not getattr(coll_be, "physical_rank_map", False):
                    _validate_fabric_collective(hw, ic, p)
                missing_ic = [f for f, v in (("topology", ic.topology),
                                             ("link_bandwidth", ic.link_bandwidth_bytes_per_s),
                                             ("links_per_chip", ic.links_per_chip),
                                             ("latency_us", ic.latency_us)) if v is None]
                if missing_ic:
                    via = (f"; links.{ic.link} does not give them either (link_bandwidth needs lanes, lane_rate_gbps "
                           f"and wires_per_bit; latency_us needs latency_ns)") if ic.link else ""
                    raise EvaluationError(f"collective {op.name!r} over {p} chips needs system.interconnect "
                                          f"{', '.join(missing_ic)} on {hw.name!r} (not stated){via}")
                kw = {}
                if "system" in inspect.signature(coll_be.collective_time).parameters:
                    kw = {"system": hw.system, "stack": profile.collective_stack if profile is not None else None}
                path_costs = getattr(coll_be, "link_costs", None)
                if path_costs:
                    costs = path_costs(op, op.collective_bytes, p, ic, **kw)
                    k.net_s += sum(cost.seconds for cost in costs)
                    e[INTERCONNECT] = e.get(INTERCONNECT, 0.0) + sum(cost.energy_j for cost in costs)
                    for cost in costs:
                        path = k.collective_by_link.setdefault(
                            cost.name, {"seconds": float(), "wire_bytes": float(), "energy_j": float()})
                        path["seconds"] += cost.seconds
                        path["wire_bytes"] += cost.wire_bytes
                        path["energy_j"] += cost.energy_j
                else:
                    seconds = float(coll_be.collective_time(op, op.collective_bytes, p, ic, **kw))
                    k.net_s += seconds
                    wire_fn = getattr(coll_be, "wire_bytes", None)
                    wire = float(wire_fn(op, op.collective_bytes, p, ic, **kw)) if wire_fn else op.collective_bytes
                    path = k.collective_by_link.setdefault(
                        ic.link or ic.topology or INTERCONNECT,
                        {"seconds": float(), "wire_bytes": float(), "energy_j": float()})
                    path["seconds"] += seconds
                    path["wire_bytes"] += wire
                    if ic.energy_pj_per_bit is None:
                        missing_energy.add("system.interconnect.energy_pj_per_bit")
                    else:
                        energy_j = wire * BITS_PER_BYTE * ic.energy_pj_per_bit * PJ
                        e[INTERCONNECT] = e.get(INTERCONNECT, 0.0) + energy_j
                        path["energy_j"] += energy_j
                if getattr(coll_be, "last_source", ""):
                    k.notes.append(f"{op.collective} time from {coll_be.last_source}")
            k.units = tuple(sorted(set(k.units) | {INTERCONNECT}))
            acc = declared_traffic(op, hl)
            k.notes.append(f"{op.collective} over {p} chips ({ic.topology}): {op.collective_bytes:.4g} B buffer"
                           + (f"; per-link bandwidth, energy and latency from links.{ic.link}" if ic.link else ""))
            _label(k, "collective", _describe(coll_be)["model"], _describe(coll_be)["status"])
            k.backend_used["collective"] = coll_be.name
        else:
            unit, op_eff, notes = select_unit(hw, op, fmt_fallback, unit_for)
            k.notes += notes
            mp = mapper_for(unit, op.kind)
            acc = {}
            use_vector_backend = unit.kind in VECTOR_KINDS and (
                mapped_member is not None or not getattr(mp, "handles_vector", False)
            )
            if op.vector_dependency:
                chain = op.vector_dependency
                if any(chain.count(cls) > op.vector_ops.get(cls, 0) for cls in set(chain)):
                    raise EvaluationError(f"op {op.name!r}: vector_dependency must use classes and counts "
                                          "present in the vector operation")
                routes = route_classes(op_eff, unit) if use_vector_backend else [(unit, op_eff)]
                period = {cls: 1 / (u.freq_ghz * HZ_PER_GHZ) for u, sub in routes for cls in sub.vector_ops}
                k.vector_dependency_s = max(k.vector_dependency_s, sum(period[cls] for cls in chain))
            if use_vector_backend:
                bound_op = op_eff
                if mapped_member is None and getattr(mp, "name", None) == "accelforge":
                    reason = group_fallbacks.get(k.name, f"AccelForge has no standalone plan for {op.kind}")
                    backend = "analytical fallback" if vec_be.name == "roofline" else f"{vec_be.name} fallback"
                    k.vector_mapping_fallbacks[op.name] = f"{backend} ({reason})"
                if mapped_member is not None:
                    # The joint plan supplies scratch traffic. Route and price
                    # the typed reduction's element operations as usual.
                    acc = mapped_member.accesses
                    bound_op, op_eff = mapped_vector_op(op_eff, mapped_member)
                if floor_stage is not None:
                    floor_routes.extend((u, sub) for u, sub in route_classes(bound_op, unit)
                                        if sub.kind in _executes(u))
                for u, sub in route_classes(op_eff, unit):
                    vc = _vector_result(vec_be.vector_op_cost(sub, u, hw, {a.tensor.name: hl[a.tensor.name]
                                                                           for a in sub.accesses}), u, sub)
                    for n_ in vc.notes:
                        (missing_energy.add(n_[len("no energy for "):]) if n_.startswith("no energy for ")
                         else k.notes.append(n_))
                    if mapped_member is None:
                        sub_acc = vc.accesses if vc.accesses is not None else declared_traffic(sub, hl)
                        for lname in sub_acc:
                            _level(hw, lname)
                        _add_access(acc, sub_acc)
                    time_s, bound = vc.time_s, vc.bound
                    if mapped_member is not None:
                        matrix = native_groups[k.name][4]
                        time_s, bound = mapped_vector_service(vc, sub, u, mapped_member, matrix)
                        mapped_vector_boundary(k, sub, u, mapped_member, matrix, member_index)
                    k.comp_cycles_s[u.name] = k.comp_cycles_s.get(u.name, 0.0) + time_s
                    k.useful_s += vc.time_s
                    if bound:
                        prev = k.comp_class.get(u.name)
                        if prev is None or time_s > prev[1]:
                            k.comp_class[u.name] = (bound, time_s)
                    ck = f"compute:{u.name}"
                    e[ck] = e.get(ck, 0.0) + vc.energy_j
                    _label(k, f"vector:{u.name}", _describe(vec_be)["model"], _describe(vec_be)["status"])
                    k.backend_used["vector"] = vec_be.name
                    k.units = tuple(sorted(set(k.units) | {u.name}))
            else:
                if floor_stage is not None and op_eff.kind in _executes(unit):
                    floor_routes.append((unit, op_eff))
                f_hz = unit.freq_ghz * HZ_PER_GHZ
                ckey = f"compute:{unit.name}"
                res, fallback = ((mapped_member, None) if mapped_member is not None else
                                 run_mapper(op_eff, library_tiling(unit, k, op), hl, k))
                if fallback:
                    k.mapping_fallbacks[op.name] = fallback
                if res.plan is not None:
                    k.tile_plans[op.name] = res.plan
                    apply_bank_service(k, unit, res.plan, op_eff.compute_fmt)
                    if wafer is not None:
                        price_wafer_plan(k, unit, res.plan)
                        wafer_routed = bool(res.plan.panels)
                    register = stationary_register_cost(unit, op_eff.compute_fmt, res.plan, k.notes)
                    k.stationary_register_loads[op.name] = register
                    e[ckey] = e.get(ckey, 0.0) + register["energy_j"]
                k.notes += res.notes
                if any(n_.startswith("no calibrated efficiency") for n_ in res.notes):
                    calibrated_fallbacks.add(f"{op.kind} on {unit.name}")
                mname = res.mapper_name or getattr(mp, "name", type(mp).__name__)
                if _mapping_observer is not None:
                    _mapping_observer(i, unit, op_eff, res, mname, fallback or res.fallback_reason)
                k.mappers.add(mname)
                _label(k, f"mapping:{unit.name}", f"{mname}: {res.model}" if res.model else mname, res.validation)
                acc = res.accesses if (res.includes_staging or "staging" in skip_terms) else \
                    with_staging(hw, res.accesses)
                k.comp_cycles_s[unit.name] = k.comp_cycles_s.get(unit.name, 0.0) + res.cycles / f_hz
                cc = res.cycles
                if res.includes_memory_time:
                    # the unit's own time with infinitely fast memory (fill/drain, weight intake and
                    # MACs), as the mapper reports it: the bound label compares it with every transfer
                    # term, for every mapper alike; a mapper that does not split its time is "compute"
                    cc = res.compute_cycles if res.compute_cycles is not None else res.cycles
                k.comp_only_s[unit.name] = k.comp_only_s.get(unit.name, 0.0) + float(cc) / f_hz
                k.useful_s += ideal_cycles(op_eff, unit)[0] / f_hz if res.cycles else 0.0
                k.includes_memory_time = k.includes_memory_time or res.includes_memory_time
                if res.cycles_by_class:
                    c, s_ = max(res.cycles_by_class.items(), key=lambda kv: kv[1])
                    prev = k.comp_class.get(unit.name)
                    if prev is None or s_ / f_hz > prev[1]:
                        k.comp_class[unit.name] = (c, s_ / f_hz)
                if res.extra_energy_pj:               # stationary tile loads counted by the mapper
                    e[ckey] = e.get(ckey, 0.0) + res.extra_energy_pj * PJ
                if op_eff.kind == "matmul" and unit.kind in MATRIX_KINDS:
                    # a matmul on a matrix unit: its MACs at energy_pj_per_mac (once; not also as fma
                    # element-ops); an emulated format: passes x the via format's MACs, plus the stated
                    # split / convert element-ops per emulated MAC
                    epm = unit.energy_pj_per_mac.get(op_eff.compute_fmt)
                    if epm is None:
                        missing_energy.add(f"{unit.name}.energy_pj_per_mac.{op_eff.compute_fmt}")
                        epm = 0.0
                    issued = macs_of(op_eff) if res.issued_macs is None else res.issued_macs
                    e[ckey] = e.get(ckey, 0.0) + issued * epm * PJ
                    em = (unit.emulates or {}).get(op.compute_fmt) if op_eff.compute_fmt != op.compute_fmt else None
                    if em and em.get("vector_ops_per_mac"):
                        extra = {c: n_ * macs_of(op) for c, n_ in em["vector_ops_per_mac"].items()}
                        e[ckey] = e.get(ckey, 0.0) + vector_energy_j(unit, extra, op_eff.compute_fmt, missing_energy)
                else:
                    # element-ops on a vector unit (a matmul there runs as fma)
                    classes = ({"fma": macs_of(op_eff)} if op_eff.kind == "matmul" else
                               (dict(op_eff.vector_ops) if op_eff.vector_ops else {"flop": op_eff.flops}))
                    e[ckey] = e.get(ckey, 0.0) + vector_energy_j(unit, classes, op_eff.compute_fmt, missing_energy)
                k.units = tuple(sorted(set(k.units) | {unit.name}))
            if use_vector_backend and "staging" not in skip_terms:
                acc = with_staging(hw, acc)
            if op.kind == "gather" and op.gather_rows > 0:
                _label(k, "gather", "rows x ceil(row_bytes/granule) x granule at the home level, priced with the "
                                    f"memory backend's random-pattern efficiency ({mem_be.name})", UNVALIDATED)
                tensors = {a.tensor.name: a.tensor for a in op.accesses}
                for lname, per in acc.items():
                    lvl_g = _level(hw, lname)
                    for tname, tr in per.items():
                        # the gathered source (read, at its home: not a staging copy); long rows that
                        # stream (random_row_max_bytes) still hit the cache when the source fits it
                        if tname not in tensors or tr.staged or tr.read_bytes <= 0:
                            continue
                        reuse = lvl_g.gather_reuse_level
                        source_bytes = tensors[tname].bytes
                        if reuse and tname in shard_banks:
                            base_name = shard_banks[tname]
                            source_bytes = sum(tensors[n].bytes for n in tensors if shard_banks.get(n) == base_name)
                        useful = logical_access_bytes(lvl_g, tr).read_bytes if tr.gather_reads else tr.read_bytes
                        if reuse and source_bytes <= level_capacity(hw, _level(hw, reuse)) and \
                                useful > tensors[tname].bytes:
                            extent = float(tensors[tname].bytes)
                            k.notes.append(f"gather source {tname} ({tensors[tname].bytes:.4g} B) fits in {reuse}: "
                                           f"{lname} reads it once ({useful:.4g} B gathered)")
                            _rescale_staged(acc, hw, lname, tname, extent / useful)
                            if tr.gather_reads:
                                row = tr.gather_reads[0][0]
                                tr.gather_reads = ((row, extent),)
                                tr.read_bytes, _ = gather_extent(lvl_g, row, extent)
                            else:
                                tr.read_bytes = extent
                        if lvl_g.random_row_ns and tr.random and not lvl_g.dram_timing:
                            rows_s = op.gather_rows * lvl_g.random_row_ns * NS
                            k.floor_s["gather_rows"] = max(rows_s, k.floor_s.get("gather_rows", rows_s))
        stages_traffic = any(tr.staged for per in acc.values() for tr in per.values())
        if floor_stage is not None:
            floor_stage.record(op, hl, {j for j in range(len(op.accesses)) if internal_acc.get((i, j))},
                               floor_routes, staging=stages_traffic and "staging" not in skip_terms)
        if stages_traffic:
            _label(k, "staging", "data from far levels written into and read from every staged_through level "
                                 "(MemoryLevel.staged_through)", UNVALIDATED)
        if profile is not None:
            skey, sop = profile.entry(stack_keys(k, op))
            sop, regime = _stack_for_op(sop, op)
            if sop.kernels == 0:
                raise EvaluationError(f"stack entry {profile.name}.{skey} is a view (kernels 0) but op {op.name!r} is "
                                      f"inside fused kernel {k.name!r}")
            acc = _stack_scaled(sop, acc)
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
        _add_access(k.access, acc)
        if wafer is not None and mapped_member is None and not wafer_routed:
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
    for k in kernels:
        # The command scheduler and energy ledger share the complete fused
        # kernel's stream and gather groups at each timed memory tier.
        if k.ordered_memory:
            price_joined_phases(k, record=True)
        elif k.wafer_backing_reads:
            reconcile_wafer_backing_reads(k)
            price_accesses(k, k.access, timed=None)
        else:
            price_accesses(k, k.access, timed=True)
        if include_latency:
            k.memory_paths = memory_paths(hw, k.access, mem_be)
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
    for i, (dep_ops, _, _) in enumerate(_operation_dependencies(wl, comm_overlap)):
        ki = op_kernel[i]
        kernels[ki].deps.update(op_kernel[d] for d in dep_ops if op_kernel[d] != ki)
    for ki, k in enumerate(kernels):
        if any(d >= ki for d in k.deps):
            raise EvaluationError(f"kernel {k.name!r} depends on a later op; order ops topologically")

    # ---- few-CTA streaming (stack entries with cta_gbs), once each kernel is complete --------
    if profile is not None:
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

    if link_die_fraction is None:
        link_die_fraction = (hw.meta.get("thermal_attribution") or {}).get("link_die_fraction")

    def link_on_stack(name: str) -> bool:
        """Wires on the compute die and bonds inside its 3D stack dissipate there entirely;
        interposer, SerDes and off-chip links have one end elsewhere."""
        return hw.link(name).kind in ON_STACK_LINK_KINDS

    needs_fraction = [c for c, v in dyn.items() if v > 0 and (
        c == INTERCONNECT or (c.startswith("link:") and not link_on_stack(c.split(":", 1)[1])))]

    def on_die_share(comp: str) -> float:
        kind, _, name = comp.partition(":")
        if kind == "compute":
            return 1.0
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
            return float(link_die_fraction)
        return 0.0

    # ---- static power, launch overhead ---------------------------------------------------
    excludes: List[str] = []
    static_w = hw.package.static_power_w
    leak_total = sum(u.leakage_w for u in hw.compute) + sum(m.leakage_w for m in hw.memory)
    if static_w is not None and leak_total:
        raise EvaluationError(f"{hw.name!r} states package.static_power_w and per-component leakage_w: state one "
                              f"(static power would be counted twice)")
    use_static = "static_power" not in skip_terms
    pk = hw.package
    if static_w is not None and pk.static_power_w_per_c and use_static:
        if pk.die_temp_c is not None:           # static power at the die temperature (the slope's line)
            static_w = static_w + pk.static_power_w_per_c * (pk.die_temp_c - pk.static_power_ref_c)
        else:
            excludes.append(f"static power's temperature slope ({pk.static_power_w_per_c:g} W/degC): no die "
                            f"temperature (package.die_temp_c, or a thermal model that reports junction "
                            f"temperatures); static_power_w {pk.static_power_w:g} W at {pk.static_power_ref_c:g} C used")
    if static_w is not None and use_static:
        static_die = {"static:package": float(static_w)}       # package static power counted on the die
        static_total = float(static_w)
        static_missing: List[str] = []
    elif use_static:
        static_die = {f"static:{u.name}": u.leakage_w for u in hw.compute if u.leakage_w}
        static_die.update({f"static:{m.name}": m.leakage_w for m in hw.memory
                           if m.leakage_w and m.location in ON_DIE_LOCATIONS})
        static_total = leak_total
        if wafer:
            static_die[f"static:link:{wafer.name}"] = wafer.idle_w
            static_total += wafer.idle_w
        # link lane circuits: leakage_w_per_lane x lanes (their transceivers sit on the die)
        for ln, lk in hw.links.items():
            if lk.leakage_w_per_lane is not None and any(ln in link_path(m) for m in hw.memory):
                if not lk.lanes:
                    excludes.append(f"lane leakage of link {ln} (lanes not stated)")
                    continue
                static_die[f"static:link:{ln}"] = lk.leakage_w_per_lane * lk.lanes
                static_total += lk.leakage_w_per_lane * lk.lanes
        # the chip-to-chip links' lane circuits, on a multi-chip system (per chip: lanes of one link
        # x links_per_chip)
        icl = hw.system.interconnect.link
        if hw.system.chips > 1 and icl:
            lk = hw.links[icl]
            n_links = hw.system.interconnect.links_per_chip
            if lk.leakage_w_per_lane is None or not lk.lanes or not n_links:
                excludes.append(f"lane leakage of the interconnect link {icl} (leakage_w_per_lane, lanes or "
                                f"links_per_chip not stated)")
            else:
                w_ic = lk.leakage_w_per_lane * lk.lanes * n_links
                static_die["static:interconnect"] = w_ic
                static_total += w_ic
        elif hw.system.chips > 1:
            excludes.append("lane leakage of the interconnect (system.interconnect names no link)")
        static_missing = [u.name for u in hw.compute if not u.leakage_w] + [m.name for m in hw.memory
                                                                           if not m.leakage_w]
    else:
        static_die, static_total, static_missing = {}, 0.0, []
        excludes.append("static power (excluded by the caller: exclude_terms)")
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
                              if u != INTERCONNECT and u not in stated_launch})
    any_launch = max(stated_launch.values(), default=None)
    path_launch = dict(hw.fusion.launch_overhead_us or {}) if "launch" not in skip_terms else {}
    for k in kernels:
        if k.stack_host_s is not None and "launch" not in skip_terms:   # the stack entry's host cost
            k.launch_s = k.stack_host_s
            continue
        if k.pattern in path_launch:              # the software path's own launch cost (FusionSpec)
            k.launch_s = float(path_launch[k.pattern]) * US
            continue
        vals = [stated_launch[u] for u in k.units if u in stated_launch]
        if INTERCONNECT in k.units and any_launch is not None:
            vals.append(any_launch)
        k.launch_s = max(vals) * US if vals else 0.0
    is_gpu = any(u.kind == "tensor_core" for u in hw.compute)
    if "launch" in skip_terms:
        unstated_launch = []
        excludes.append("kernel launch overhead (excluded by the caller: exclude_terms)")
    if unstated_launch:
        excludes.append(f"kernel launch overhead on {', '.join(unstated_launch)} (launch_overhead_us not stated)")
        warnings.append(f"kernel launch/dispatch overhead not modelled on {', '.join(unstated_launch)}: "
                        f"launch_overhead_us is not stated" + (" on a GPU" if is_gpu else ""))
    launch_s = max((k.launch_s for k in kernels), default=0.0)
    launch_us = {u: stated_launch[u] for u in sorted(stated_launch)}
    # GPU-side floor of each kernel: n_kernels x the largest min_kernel_us of its units
    min_us = {u.name: u.min_kernel_us for u in hw.compute if u.min_kernel_us is not None}
    if "min_kernel" in skip_terms:
        excludes.append("minimum kernel time (excluded by the caller: exclude_terms)")
    else:
        for k in kernels:
            vals = [min_us[u] for u in k.units if u in min_us]
            k.min_kernel_s = max(vals) * US * k.n_kernels if vals else 0.0
        no_floor = sorted({u for k in kernels for u in k.units if u != INTERCONNECT and u not in min_us})
        if no_floor:
            excludes.append(f"minimum kernel time on {', '.join(no_floor)} (min_kernel_us not stated)")
    if "kernel_fixed" in skip_terms:
        excludes.append("fixed kernel time of the software stack (excluded by the caller: exclude_terms)")
    if profile is None:
        excludes.append("software stack: one kernel and the compulsory bytes per IR op (no stack profile)")
    if not include_latency:
        excludes.append("memory/link access latency (include_latency off)")
    if "staging" in skip_terms:
        excludes.append("staging traffic (excluded by the caller: exclude_terms)")

    # Which thermal check runs, and what power it is given (backends/__init__.py, thermal slot).
    th_scope = getattr(th_be, "power_scope", "die")
    th_reason = ("excluded by the caller: exclude_terms" if "thermal" in skip_terms
                 else _thermal_unchecked_reason(th_be, hw))
    thermal_wanted = th_reason is None
    # Off-stack link energy needs link_die_fraction only when an on-die power check needs it.
    attribute_links = link_die_fraction is not None or (thermal_wanted and th_scope == "die")
    die_dyn = {c: v * on_die_share(c) for c, v in dyn.items()
               if (attribute_links or c not in needs_fraction) and v > 0}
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
    n_syncs = sum(k.syncs for k in kernels) if launch_mode == "eager" and "launch" not in skip_terms else 0
    # Per-kernel clock caps (package.power_limit_scope kernel): kernel i runs at min(f, cap_i).
    k_caps: Optional[List[float]] = None

    def k_factor(i: int, f_: float) -> float:
        return f_ if k_caps is None else min(f_, k_caps[i])

    def run_at(f: float, with_launch: bool = True, f_off: Optional[float] = None):
        durs, all_terms, bounds = [], [], []
        for i, k in enumerate(kernels):
            t, terms, b = _kernel_terms(hw, k, k_factor(i, f), overlap, mem_be, f_off)
            durs.append(t)
            all_terms.append(terms)
            bounds.append(b)
        span, starts = _schedule(hw, kernels, durs, comm_overlap, with_launch, launch_mode, sync_s, step_pre,
                                 resource_times=all_terms if reserve_shared_ports or include_latency else None)
        return span, durs, all_terms, bounds, starts

    span, durs, all_terms, bounds, starts = run_at(1.0)
    if span <= 0:
        raise EvaluationError(f"workload {wl.name!r} takes zero time on {hw.name!r} (no work?)")

    area = hw.package.area_mm2
    if th_scope == "stack":
        # Whole power per unit / level / link name; the backend places it on its stack.
        stack_static: Dict[str, float] = {}
        if use_static and static_w is not None:
            stack_static[PACKAGE_STATIC] = float(static_w)
        elif use_static:
            for nm, w in [(u.name, u.leakage_w) for u in hw.compute] + [(m.name, m.leakage_w) for m in hw.memory]:
                if w:
                    stack_static[nm] = stack_static.get(nm, 0.0) + w
            for key, w in static_die.items():           # lane leakage of links, by link name
                if key.startswith("static:link:"):
                    nm = key[len("static:link:"):]
                    stack_static[nm] = stack_static.get(nm, 0.0) + w
                elif key == "static:interconnect":      # the chip-to-chip lanes, placed as the interconnect is
                    stack_static[INTERCONNECT] = stack_static.get(INTERCONNECT, 0.0) + w
        dyn_name: Dict[str, str] = {}
        for c in dyn:
            nm = c.partition(":")[2] if ":" in c else c
            if nm in dyn_name.values():
                raise EvaluationError(f"thermal model {th_be.name}: two components are named {nm!r} on {hw.name!r} "
                                      f"(power is keyed by name); rename one")
            dyn_name[c] = nm
        static_map = stack_static
    else:
        static_map = dict(static_die)

    unit_by_name = {u.name: u for u in hw.compute}

    level_rail = {m.name: unit_by_name[m.energy_follows_clock] for m in hw.memory if m.energy_follows_clock}

    def e_scale(c: str, f_: float) -> float:
        """Dynamic energy of component c at clock factor f_: compute units on their V-f curve, and
        memory levels on the curve of the unit whose rail they share (energy_follows_clock)."""
        kind, _, name = c.partition(":")
        u = unit_by_name.get(name) if kind == "compute" else level_rail.get(name) if kind == "memory" else None
        return vf_energy_scale(u, f_) if u is not None else 1.0

    def dyn_at(f_: float) -> Dict[str, float]:
        """Dynamic energy per component with every kernel at its clock (V-f scaled)."""
        if k_caps is None:
            return {c: v * e_scale(c, f_) for c, v in dyn.items()}
        out: Dict[str, float] = {}
        for i, k in enumerate(kernels):
            for c, v in k.energy.items():
                out[c] = out.get(c, 0.0) + v * e_scale(c, k_factor(i, f_))
        return out

    def die_at(f_: float) -> Dict[str, float]:
        d_ = dyn_at(f_)
        return {c: d_[c] * on_die_share(c) for c in die_dyn}

    def power_by_unit(s_: float, f_: float) -> Dict[str, float]:
        if th_scope == "stack":
            out = dict(stack_static)
            for c, v in dyn_at(f_).items():
                if v > 0:
                    out[dyn_name[c]] = out.get(dyn_name[c], 0.0) + v / s_
            return out
        return {**{c: v / s_ for c, v in die_at(f_).items()}, **static_die}

    def within(s_: float, f_: float) -> bool:
        return th_be.limit(hw, power_by_unit(s_, f_)) >= 1.0 - _REL_TOL

    f = 1.0
    feasible = True
    infeasibility_reasons: List[str] = []

    def infeasible(reason: str) -> None:
        nonlocal feasible
        feasible = False
        if reason not in infeasibility_reasons:
            infeasibility_reasons.append(reason)
            warnings.append(reason)

    # ---- board power limit: the compute clock (and SM-local memories) drop until power fits;
    # HBM, L2 and links keep their clocks. Energy per op follows the units' V-f curves.
    clock_off: Optional[float] = None     # clock factor outside the compute domain (None: uniform throttle)
    clock_by: List[str] = []
    power_limit = hw.package.power_limit_w
    static_board = static_total if use_static else 0.0
    if "power_limit" in skip_terms:
        excludes.append("board power limit (excluded by the caller: exclude_terms)")
        power_limit = None
    elif power_limit is None:
        excludes.append("board power limit (package.power_limit_w not stated)")

    def board_power(f_: float, s_: float) -> float:
        return sum(dyn_at(f_).values()) / s_ + static_board

    # Sustained clock of a power-limited kernel (ComputeUnit.power_limited_freq_ghz): the
    # two-state alternative to solving the limit on the V-f curve, when every busy unit states it.
    def sustained(units: Iterable[str]) -> Optional[float]:
        us = [unit_by_name[u] for u in units if u in unit_by_name]
        if not us or any(u.power_limited_freq_ghz is None for u in us):
            return None
        return min(u.power_limited_freq_ghz / u.freq_ghz for u in us)

    limit_scope = hw.package.power_limit_scope or "step"
    # the lowest clock factor the busy compute units can run at (their vf_curve's lowest point)
    vf_floors = [min(fq for fq, _ in u.vf_curve) / u.freq_ghz for u in hw.compute
                 if u.vf_curve and dyn.get(f"compute:{u.name}", float()) > 0]
    f_floor = max(vf_floors) if vf_floors else None
    p_nominal = board_power(1.0, span)
    if power_limit is not None and static_board >= power_limit:
        infeasible(f"static power is {static_board:.4g} W against a {power_limit:g} W board limit; "
                   "no power remains for dynamic activity")
    elif power_limit is not None and limit_scope == "kernel":
        # Each kernel's own board power (static + its dynamic energy / its duration) against the
        # limit; an over-limit kernel runs at its units' sustained clock, else the clock that fits.
        caps: List[float] = []
        over = 0
        for i, k in enumerate(kernels):
            busy_c = [c for c, v in k.energy.items() if v > 0]

            def p_k(f_: float) -> float:
                t_ = _kernel_terms(hw, k, f_, overlap, mem_be, f)[0]
                return (sum(k.energy[c] * e_scale(c, f_) for c in busy_c) / t_ + static_board) if t_ > 0 else 0.0

            cap = f
            if durs[i] > 0 and p_k(f) > power_limit * (1 + _REL_TOL):
                over += 1
                cap = sustained(u for u in k.units if f"compute:{u}" in k.energy) or 0.0
                if cap <= 0 or p_k(cap) > power_limit * (1 + _REL_TOL):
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
    elif power_limit is not None and p_nominal > power_limit * (1 + _REL_TOL):
        clock_off = f                     # memories and links stay at their nominal clocks
        two_state = sustained(c.split(":", 1)[1] for c in dyn if c.startswith("compute:") and dyn[c] > 0)
        if two_state is not None and board_power(two_state, run_at(two_state, f_off=clock_off)[0]) \
                <= power_limit * (1 + _REL_TOL):
            f = two_state
            span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
            clock_by.append("power limit")
            warnings.append(f"board power {p_nominal:.4g} W at the nominal clock exceeds the {power_limit:g} W "
                            f"limit: compute clock at the sustained power-limited clock (x{f:.4f})")
        else:
            lo, hi = 0.0, two_state or 1.0
            for _ in range(_BISECT_ITERS):
                mid = 0.5 * (lo + hi)
                if mid <= 0:
                    break
                if board_power(mid, run_at(mid, f_off=clock_off)[0]) <= power_limit * (1 + _REL_TOL):
                    lo = mid
                else:
                    hi = mid
            if f_floor is not None and lo < f_floor:      # the units cannot clock below their V-f curve
                f = f_floor
                span, durs, all_terms, bounds, starts = run_at(f, f_off=clock_off)
                clock_by.append("power limit")
                infeasible(f"board power is {board_power(f, span):.4g} W at the lowest clock on the units' vf_curve "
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
    scale0 = th_be.limit(hw, power_by_unit(span, f)) if thermal_wanted else math.inf
    thermal_checked = thermal_wanted
    if not thermal_checked:
        excludes.append(f"thermal limit ({th_reason})")
        warnings.append(f"thermal unchecked: {th_reason}")
    elif scale0 < 1.0 - _REL_TOL:
        over_power = power_by_unit(span, f)
        density_cap = hw.thermal.max_w_per_mm2
        if th_be.name == "w_per_mm2" and density_cap is not None:
            what = (f"die power density of {sum(over_power.values()) / hw.package.area_mm2:.4g} W/mm² "
                    f"against {density_cap:g} W/mm²")
        else:
            what = f"{th_be.name} thermal limit (allowed power scale {scale0:.3g})"
        if policy == "throttle":
            if static_map and not th_be.limit(hw, dict(static_map)) >= 1.0 - _REL_TOL:
                infeasible(f"static power alone exceeds the thermal budget: {what}")
            else:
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
    launch_extra = span - run_at(f, with_launch=False, f_off=clock_off)[0] if launch_s else 0.0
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
    thermal_detail: Dict[str, Any] = {}
    if thermal_checked and hasattr(th_be, "details"):
        thermal_detail = dict(th_be.details(hw, power_by_unit(span, f)))
        thermal_detail["allowed_power_scale_at_nominal"] = scale0

    # ---- pipeline parallelism: the per-chip program is one stage ----------------------------
    par = _parallelism(wl)
    pp, mb = par.get("pp", _PAR.pp), max(_PAR.microbatches, par.get("microbatches", _PAR.microbatches))
    stage_time = span
    # a training step: Workload.phase train (full step; train_fwd still accepted) / train_bwd / optimizer
    training = wl.phase in ("train", "train_fwd", "train_bwd", "optimizer") or scenario_phase(wl).startswith("train")
    if training:
        bubble = (mb + pp - 1) / mb              # fill and drain of the 1F1B pipeline (1 when pp = 1)
    else:
        bubble = max(1.0, pp / mb)               # fewer microbatches than stages leave stages idle
        if mb < pp:
            warnings.append(f"pipeline: {mb} microbatch(es) over {pp} stages leaves each stage idle "
                            f"{1 - mb / pp:.0%} of the time")
    span = stage_time * bubble
    pipeline = {"pp": pp, "microbatches": mb, "stage_time_s": stage_time, "bubble_factor": bubble,
                "token_latency_s": pp * stage_time / mb if not training else None}

    # ---- assemble ------------------------------------------------------------------------
    energy = dyn_at(f)
    # Idle power of memory levels this step neither reads, writes nor stores anything in (the
    # hardware is there, so it is charged), shown on its own line so it is not mistaken for work.
    touched = {l for k in kernels for l, per in k.access.items() if any(tr.bytes for tr in per.values())}
    unused_w = ({m.name: m.leakage_w for m in hw.memory if m.leakage_w and m.name not in touched
                 and not used.get(m.name)} if use_static and static_w is None else {})
    if static_total:
        energy["static"] = (static_total - sum(unused_w.values())) * span   # idle stages burn static power too
    if unused_w:
        energy["static:unused_levels"] = sum(unused_w.values()) * span
    chip_e = sum(energy.values())
    sys_e = chip_e * n_chips
    if missing_energy:
        warnings.append("no energy given for: " + ", ".join(sorted(missing_energy)) + " (counted as 0 J)")
    if unstated_overlap:
        warnings.append(f"fusion.overlap not stated for {', '.join(sorted(unstated_overlap))} on {hw.name!r}: those "
                        f"kernels used the evaluator's overlap option ({overlap}); state the rule in the YAML")
    if full_read_links:
        excludes.append("the device-side I/O share of reads on " + ", ".join(sorted(full_read_links)) + " is counted "
                        "twice (in the drives_link level and the typed link; state links.<name>.read_host_share)")
    if unsplit_act:
        warnings.append(f"link_activity given but links {sorted(unsplit_act)} do not split their energy "
                        f"(fixed_pj_per_bit, switching_pj_per_toggle): charged at their characterized activity")

    op_records: List[OpRecord] = []
    time_by: Dict[str, float] = {}
    busy: Dict[str, float] = {}
    completion_missing: set[str] = set()
    for ki, (k, t, terms, b, s) in enumerate(zip(kernels, durs, all_terms, bounds, starts)):
        fk = k_factor(ki, f)
        first = wl.ops[k.ops[0]]
        fmts = sorted({wl.ops[i].compute_fmt for i in k.ops})
        bytes_by = {l: sum(tr.bytes for tr in per.values()) for l, per in k.access.items()}
        network_time_scale = terms.get(INTERCONNECT, 0.0) / k.net_s if k.net_s else 1.0
        network_paths = {name: {**path, "seconds": path["seconds"] * network_time_scale}
                         for name, path in k.collective_by_link.items()}
        if wafer and k.wafer_s:
            scale = terms[f"link:{wafer.name}"] / k.wafer_s
            # Multiple ops may share a fused kernel. Preserve all origin-message phases.
            for transfer in k.wafer_transfers:
                wafer.record(transfer, scale)
        floor_detail = floor_stage.kernel(wl.ops[i].name for i in k.ops) if floor_stage else None
        memory_detail = None
        network_missing = set()
        if include_latency:
            for name in k.collective_by_link:
                link = hw.links.get(name) or hw.links.get(f"fabric_{name}")
                if link:
                    network_missing.update(f"links.{link.name}.{stage}" for stage in link.timing_unknown)
            if wafer is not None and k.wafer_s:
                network_missing.update(f"links.{wafer.name}.{stage}" for stage in wafer.link.timing_unknown)
        if k.memory_paths or network_missing:
            phases = tuple(phase.memory_paths for phase in k.ordered_memory) or (k.memory_paths,)
            paths = [path for phase in phases for path in phase]
            missing = {name for path in paths for name in path.missing} | network_missing
            if not k.mapped_boundaries and (k.fused or k.includes_memory_time or k.tile_plans):
                if k.includes_memory_time:
                    owner = "mapper with aggregate memory stalls"
                elif k.tile_plans:
                    owner = "mapper without ordered panel boundaries"
                else:
                    owner = f"analytical {k.pattern} fusion without a tile schedule"
                for path in paths:
                    if path.direction == "write":
                        missing.add(f"{owner}: output beat release")
                    elif k.includes_memory_time or k.tile_plans or path.tier not in k.entry_read_tiers:
                        missing.add(f"{owner}: operand beat readiness")
            if k.mapped_boundaries and k.wafer_phase_s:
                missing.add("mapped wafer operands: stitch-arrival offsets")
            completion_missing.update(missing)
            mapped_waves = []
            if k.mapped_boundaries:
                phase_floors = [_kernel_terms(hw, phase, fk, False, mem_be, clock_off)[0]
                                for phase in k.ordered_memory]
                vector_floors = [k.mapped_vector_phases_s.get(i, float()) for i in range(len(k.mapped_boundaries))]
                _, mapped_waves = boundary_timing(k.mapped_boundaries, logic=fk,
                                                 memory=fk if clock_off is None else clock_off,
                                                 memory_floors=phase_floors, vector_floors=vector_floors,
                                                 post_array_floors=k.mapped_post_array_s, details=True,
                                                 stream_scale=_stack_stream_scale(hw, k))
                if k.wafer_phase_s:
                    scale = terms[f"link:{wafer.name}"] / k.wafer_s
                    for index, wave in enumerate(mapped_waves):
                        wave["stitch_service_s"] = k.wafer_phase_s.get(index, float()) * scale
            events = []
            for index, phase in enumerate(phases):
                _, trace = completion(phase, logic=fk, memory=fk if clock_off is None else clock_off, details=True,
                                      stream_scale=_stack_stream_scale(hw, k))
                if k.ordered_memory:
                    for event in trace:
                        event["dependency_phase"] = index
                        if index < len(mapped_waves):
                            event["phase_start_not_before_s"] = mapped_waves[index]["phase_start_not_before_s"]
                events.extend(trace)
            memory_detail = {"status": "incomplete" if missing else "complete",
                             "missing": sorted(missing), "paths": events,
                             "mapped_wave_boundaries": mapped_waves,
                             "unknown_network_stages": dict.fromkeys(sorted(network_missing)),
                             "added_kernel_s": terms.get("memory_completion", float())}
            if k.mapped_boundaries and k.wafer_phase_s:
                memory_detail["mapped_wave_scope"] = ("Local bank and memory arrival bounds. Stitch service is "
                                                      "accounted in kernel time and reported per dependency phase.")
        op_records.append(OpRecord(
            name=k.name, kind="fused" if k.fused else first.kind, phase=first.phase, layer=first.layer,
            units=list(k.units), compute_fmt="/".join(fmts), flops=sum(wl.ops[i].flops for i in k.ops),
            time_s=t, start_s=s, energy_j=sum(k.energy.values()), bound_by=b,
            utilization=(k.useful_s / fk) / t if t > 0 else 0.0, terms_s=terms, bytes_by_level=bytes_by,
            energy_by_component=dict(k.energy), collective_by_link=network_paths,
            ops=[wl.ops[i].name for i in k.ops] if k.fused else [],
            notes=sorted(set(k.notes) | {f"serial kernel: the staging copy in {st} pipelined with the {hm} stream (max "
                                          f"of the two, not their sum; both accesses still priced)"
                                          for st, hm in k.pipelined_staging.items()}),
            models=k.models, mapper="/".join(sorted(k.mappers)),
            backends=dict(k.backend_used), clock_factor=fk, pipelined_staging=dict(k.pipelined_staging),
            physical_floor=floor_detail,
            tile_plans=k.tile_plans, mapping_fallbacks=k.mapping_fallbacks,
            native_gemms=[wl.ops[i].name for i in k.ops if wl.ops[i].kind == "matmul"
                          and (wl.ops[i].name in k.tile_plans or k.name in k.tile_plans)],
            vector_mapping_fallbacks=k.vector_mapping_fallbacks,
            mapped_traffic=k.access if k.tile_plans else {},
            stationary_register_loads=k.stationary_register_loads,
            memory_completion=memory_detail,
            operand_ingress={unit: {**fields, "seconds": fields["seconds"] / fk,
                                    "effective_bytes_per_s": fields["effective_bytes_per_s"] * fk,
                                    "active_bytes_per_s": fields["active_bytes_per_s"] * fk}
                             for unit, fields in k.operand_ingress.items()}))
        time_by[b] = time_by.get(b, 0.0) + t
        for u in k.units:
            busy[u] = busy.get(u, 0.0) + t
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
    for level in hw.memory:
        reservations = [workspace.get(level.name, 0.0) for workspace in mapper_workspace.values()]
        if reservations:
            peak = sum(reservations) if concurrent_workspace else max(reservations)
            scratch[level.name] = scratch.get(level.name, 0.0) + peak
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
    p_die = sum(die_at(f).values()) / span + static_on_die
    if pp > 1:
        time_by["pipeline_bubble"] = span - stage_time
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
        "mappers_used": sorted(mapper_cache), "mapper_options": mapper_options, "overlap": overlap,
        "comm_overlap": comm_overlap, "priority": list(priority or DEFAULT_PRIORITY), "pin": dict(pin or {}),
        "placement": list(placement or ()),
        "thermal_policy": policy, "link_die_fraction": link_die_fraction, "fmt_fallback": fmt_fallback,
        "unit_for": unit_for, "chips": n_chips, "include_latency": include_latency, "launch_mode": launch_mode,
        "reserve_shared_ports": reserve_shared_ports,
        "fusion_patterns": list(hw.fusion.patterns or []), "fusion_overlap": dict(hw.fusion.overlap),
        "mapping_cache": cache_stats,
        "backends": {sl: be[sl].name for sl in SLOTS},
        "link_activity": link_act_used,
    }
    prov: Dict[str, Any] = {"hardware": hw.name, "hardware_sources": hardware_sources(hw),
                            "workload": wl.name, "workload_meta": dict(wl.meta)}
    activity = _projection_gemv_activity(hw, wl, op_records)
    if activity:
        prov["projection_gemv_activity"] = activity
    if "build_options" in wl.meta or "build_options_stated" in wl.meta:
        # workloads.builders.BuildOptions in effect, and which of them the caller stated (CLI / YAML)
        prov["build_options"] = {"effective": wl.meta.get("build_options"),
                                 "stated": wl.meta.get("build_options_stated", {})}
    if any(op.tile_plans for op in op_records):
        from noblewoods.mappers.accelforge import ACCELFORGE_COMMIT, ACCELFORGE_VERSION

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
                                  if hw.meta.get("fabric") else ""),
                      "status": UNVALIDATED},
        "schedule": {"model": "list schedule in dependency order; units overlap only if concurrent_with; "
                              "no memory-bandwidth contention between concurrent kernels", "status": UNVALIDATED},
        "launch": {"model": (f"{launch_mode}: host issue queue, launch_overhead_us {launch_us} per "
                             f"{'kernel (max over its units)' if launch_mode == 'eager' else 'step (one graph launch)'}"
                             + (f"; not stated on {unstated_launch}" if unstated_launch else "")
                             if launch_us else "not modelled (no unit states launch_overhead_us)"),
                   "status": UNVALIDATED},
        "thermal": {"model": (f"{th_be.name}: {getattr(th_be, 'model', '')}; policy {policy}: uniform clock and "
                              f"bandwidth scaling, energy per op on each unit's vf_curve where stated (held where "
                              f"none is), not below the curve's lowest clock"
                              if thermal_checked else f"unchecked ({th_reason})"),
                    "status": getattr(th_be, "validation", UNVALIDATED)},
        "power_attribution": {"model": ("whole power per unit, level and link, placed on package.thermal_stack by "
                                        "meta.thermal_attribution.power_keys (off_stack where it says so)"
                                        if th_scope == "stack" and thermal_checked else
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
        "power_limit": {"model": (f"package.power_limit_w {power_limit} W per {limit_scope}: compute clock (and "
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
    # clocks as the kernels ran them: time-weighted per unit (and overall), and the lowest
    clock_eff: Dict[str, float] = {}
    clock_min: Dict[str, float] = {}
    for u in hw.compute:
        ran = [(k_factor(i, f), durs[i]) for i, k in enumerate(kernels) if u.name in k.units and durs[i] > 0]
        tot = sum(d_ for _, d_ in ran)
        clock_eff[u.name] = u.freq_ghz * (sum(fk_ * d_ for fk_, d_ in ran) / tot if tot > 0 else f)
        clock_min[u.name] = u.freq_ghz * (min(fk_ for fk_, _ in ran) if ran else f)
    all_t = sum(durs)
    f_weighted = sum(k_factor(i, f) * durs[i] for i in range(len(kernels))) / all_t if all_t > 0 else f
    physical_floor = floor_stage.result() if floor_stage else None
    if floor_boundary is not None and profile is not None:
        physical_floor = {"seconds": None, "reason": "A software stack profile can substitute compiled operations."}
    report = Report(
        model_status=model_status,
        hardware=hw.name, workload=wl.name, phase=scenario_phase(wl), batch=wl.batch, seq_len=wl.seq_len,
        tokens_per_step=tokens, chips=n_chips, step_time_s=span, chip_energy_j=chip_e, system_energy_j=sys_e,
        tokens_per_s=tokens / span, tokens_per_j=tokens / sys_e if sys_e > 0 else float("inf"),
        j_per_token=sys_e / tokens if tokens else float("inf"), power_w=power, system_power_w=power * n_chips,
        power_on_die_w=p_die, power_density_w_mm2=p_die / area if area > 0 else 0.0, throttle_factor=f_weighted,
        thermal_policy=policy, feasible=feasible, time_by_component=time_by, energy_by_component=energy,
        unit_busy_s=busy, ops=op_records, residency=res_records, levels=levels, warnings=warnings,
        provenance=prov, options=options, excludes=excludes, thermal_checked=thermal_checked,
        launch_overhead_s=launch_extra, pipeline=pipeline, terms=terms_included(excludes, include_latency, hw),
        batch_system=batch_system, dp_replicas=dp, thermal_detail=thermal_detail,
        effective_clock_ghz=clock_eff, min_clock_ghz=clock_min, clock_limited_by=clock_by,
        power_limit_w=power_limit, host_issue_s=host_issue, gpu_busy_fraction=busy_s / span if span > 0 else 0.0,
        kernels_per_step=sum(k.n_kernels for k in kernels) + (step_pre[0] if step_pre else int()), host_syncs=n_syncs,
        stack=profile.name if profile is not None else None, idle_unused_levels_w=unused_w,
        infeasibility_reasons=infeasibility_reasons, path_costs=wafer.path_costs() if wafer else {},
        physical_floor=physical_floor,
        memory_completion={"status": ("incomplete" if completion_missing else "complete") if include_latency else
                           "disabled", "missing": sorted(completion_missing),
                           "mapped_boundary_kernels": sum(bool(k.mapped_boundaries) for k in kernels),
                           "added_kernel_s": sum(terms.get("memory_completion", float()) for terms in all_terms)})

    if any(m.dram_timing for m in hw.memory):
        from noblewoods.dram_timing import summarize_dram_service

        report.dram_timing = summarize_dram_service(hw, kernels, all_terms)

    report.term_coverage = _term_coverage(hw, report.terms, use_static, static_w, kernels, stated_launch, min_us,
                                          skip_terms)

    # ---- static power at the thermal model's junction temperature (fixed point) ------------
    tj_now = _hottest_tj(thermal_detail)
    if (pk.static_power_w_per_c and pk.static_power_w is not None and pk.die_temp_c is None and use_static
            and tj_now is not None):
        return _static_power_at_tj(hw, source_workload, tj_now, dict(call_opts, assumption_sensitivity=assumption_sensitivity,
                                                         provenance=provenance))

    # ---- assumptions this run used, and the result's sensitivity to each -------------------
    used_records = _records_used(hw, wl, report, kernels, needs_fraction=bool(needs_fraction))
    entries = stated_assumptions(hw, used_records)
    if entries and assumption_sensitivity:
        sens = sensitivity(hw, source_workload, params=[e["path"] for e in entries], **dict(call_opts, provenance=False,
                                                                                assumption_sensitivity=False))
        for e in entries:
            r_ = sens.get(e["path"], {})
            e["d_log_tokj"] = r_.get("tokens_per_j")
            e["d_log_toks"] = r_.get("tokens_per_s")
            if "error" in r_ or "note" in r_:
                e["note"] = r_.get("error") or r_.get("note")
            if e["d_log_tokj"] is None:
                e["d_log_tokj"] = e["d_log_toks"] = "not computable: " + str(e.get("note", ""))
            e["exercised"] = any(isinstance(x, float) and x != 0.0 for x in (e["d_log_tokj"], e["d_log_toks"]))
    elif entries:
        for e in entries:
            e.update(d_log_tokj=NOT_COMPUTED, d_log_toks=NOT_COMPUTED, exercised=None)
    report.assumptions_used = entries
    report.validation_status = validation_status(report)
    return report


def _records_used(hw: HardwareSpec, wl: Workload, r: "Report", kernels: Sequence[_Kernel],
                  needs_fraction: bool) -> set:
    """Spec records whose numbers this run read."""
    used = {"system"}
    units = {u for k in kernels for u in k.units}
    used |= {f"compute.{u.name}" for u in hw.compute if u.name in units}
    for lv in r.levels:
        if lv.bytes_moved > 0 or lv.used_bytes > 0:
            used.add(f"memory.{lv.name}")
            lvl = _level(hw, lv.name)
            if lv.bytes_moved > 0:
                used.update(f"links.{name}" for name in link_path(lvl))
    if r.path_costs and hw.meta.get("fabric", {}).get("wafer_stitch"):
        used.add("links.wafer_stitch")
    if any(INTERCONNECT in k.units and k.net_s for k in kernels):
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
    ranked = sorted(exercised, key=lambda a: -max(abs(a.get("d_log_tokj") or 0), abs(a.get("d_log_toks") or 0)))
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


def _fmt_d(a: Mapping[str, Any]) -> str:
    j, s_ = a.get("d_log_tokj") or 0, a.get("d_log_toks") or 0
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
        if parts[1] == "chips":
            return dataclasses.replace(hw, system=dataclasses.replace(hw.system, chips=int(_coerce(value))))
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
        source=f"{link.source} | energy_pj_per_bit overridden to {energy:.6g} (fixed and switching x {r:.6g})")


def _rederive(link: LinkModel, overrides: Mapping[str, Any]) -> LinkModel:
    """Re-run silicon.links.characterize_link for a `derive:`d link with some inputs changed
    (``links.<name>.derive.<param>`` paths), keeping its YAML source and assumptions."""
    if not link.derived_from:
        raise KeyError(f"link {link.name!r} was not derived: no derive.* inputs to change")
    from silicon.links import characterize_link

    params = {k: v for k, v in link.derived_from.items() if k not in ("kind", "tech")}
    unknown = set(overrides) - set(params)
    if unknown:
        raise KeyError(f"link {link.name!r}: derive has no input(s) {sorted(unknown)}")
    params.update(overrides)
    new = characterize_link(name=link.name, tech=link.derived_from["tech"], kind=link.derived_from["kind"],
                            lanes=link.lanes, **params)
    return dataclasses.replace(new, source=f"{link.source} | re-derived with derive {dict(overrides)}: {new.source}",
                               assumptions=dict(link.assumptions), read_host_share=link.read_host_share,
                               shared_directions=link.shared_directions)


def get_path(hw: HardwareSpec, path: str) -> Any:
    parts = path.split(".")
    obj: Any = hw
    i = 0
    while i < len(parts):
        p = parts[i]
        if p == "derive" and isinstance(obj, LinkModel):
            if not obj.derived_from:
                raise KeyError(f"{path}: link {obj.name!r} was not derived")
            obj = obj.derived_from
        elif isinstance(obj, list):
            obj = next((x for x in obj if getattr(x, "name", None) == p), None)
            if obj is None:
                raise KeyError(path)
        elif isinstance(obj, dict):
            obj = obj[p]
        else:
            if p in _ALIASES and not hasattr(obj, p):
                p = _ALIASES[p][0]
            obj = getattr(obj, p)
        i += 1
    return obj


def apply_overrides(hw: HardwareSpec, overrides: Mapping[str, Any]) -> HardwareSpec:
    """Apply dotted-path overrides, then re-validate the spec (an override cannot make a spec
    the YAML loader would reject)."""
    for k, v in overrides.items():
        hw = set_path(hw, k, v)
    try:
        return hw.validate()
    except ValueError as e:
        raise EvaluationError(f"overrides {dict(overrides)} make the hardware invalid: {e}") from e


_SENS_FIELDS = {
    "compute": ("freq_ghz", "macs_per_pe_per_cycle", "flops_per_cycle", "energy_pj_per_mac", "energy_pj_per_flop",
                "vector_rates", "energy_pj_per_vector_op", "leakage_w", "efficiency", "launch_overhead_us"),
    "memory": ("capacity_bytes", "bandwidth_bytes_per_s", "energy_pj_per_bit", "write_energy_pj_per_bit",
               "activation_energy_pj_per_page", "activation_page_bytes", "latency_ns", "leakage_w",
               "random_access_efficiency", "stream_efficiency", "staging_buffer_bytes"),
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

    for u in hw.compute:
        if u.source:
            add(f"compute.{u.name}", u, _SENS_FIELDS["compute"])
    for m in hw.memory:
        if m.source:
            add(f"memory.{m.name}", m, _SENS_FIELDS["memory"])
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
    if ta.get("source") and ta.get("link_die_fraction"):
        out.append("meta.thermal_attribution.link_die_fraction")
    if hw.thermal.source and hw.thermal.max_w_per_mm2:
        out.append("thermal.max_w_per_mm2")
    if hw.system.interconnect.source:
        add("system.interconnect", hw.system.interconnect, _SENS_FIELDS["interconnect"])
    return out


def expand_param(hw: HardwareSpec, path: str) -> List[str]:
    """Concrete numeric leaf paths for a parameter path: itself, every numeric key of a dict
    field, or every match of an fnmatch glob in the last component."""
    from fnmatch import fnmatchcase

    head, _, last = path.rpartition(".")
    if any(ch in last for ch in "*?["):
        parent = get_path(hw, head)
        fields = parent if isinstance(parent, dict) else (
            {f.name: getattr(parent, f.name) for f in dataclasses.fields(parent)} if dataclasses.is_dataclass(parent)
            else {})
        return [f"{head}.{k}" for k, v in fields.items()
                if fnmatchcase(str(k), last) and isinstance(v, (int, float)) and not isinstance(v, bool)]
    v = get_path(hw, path)
    if isinstance(v, dict):
        return [f"{path}.{k}" for k, x in v.items() if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return [path]


def _scaled(hw: HardwareSpec, leaves: Sequence[str], factor: float) -> HardwareSpec:
    for leaf in leaves:
        hw = set_path(hw, leaf, get_path(hw, leaf) * factor)
    return hw


def sensitivity(hw: HardwareSpec, wl: Workload, params: Optional[Sequence[str]] = None,
                rel: float = 0.1,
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
    base = evaluate(hw, wl, **opts)
    out: Dict[str, Dict[str, Any]] = {}
    dl = math.log(1 + rel) - math.log(1 - rel)
    for p in params:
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
            dn = evaluate(_scaled(hw, leaves, 1 - rel), wl, **opts)
        except (EvaluationError, ValueError) as e:
            out[p] = {"value": v, "error": str(e)}
            continue
        try:
            up, lo_dl, note = evaluate(_scaled(hw, leaves, 1 + rel), wl, **opts), dl, None
        except (EvaluationError, ValueError):
            # e.g. an efficiency already at 1.0 cannot go up: one-sided (backward) difference
            up, lo_dl, note = base, -math.log(1 - rel), "one-sided: the parameter cannot increase"
        out[p] = {
            "value": v,
            "tokens_per_j": (math.log(up.tokens_per_j) - math.log(dn.tokens_per_j)) / lo_dl,
            "tokens_per_s": (math.log(up.tokens_per_s) - math.log(dn.tokens_per_s)) / lo_dl,
        }
        if note:
            out[p]["note"] = note
    out["_base"] = {"tokens_per_j": base.tokens_per_j, "tokens_per_s": base.tokens_per_s, "rel": rel}
    return out


# ======================================================================================
# Text output
# ======================================================================================

def _si(x: float, unit: str = "") -> str:
    if x == 0 or not math.isfinite(x):
        return f"{x:g}{unit}"
    for s, m in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("k", 1e3), ("", 1.0), ("m", 1e-3), ("u", 1e-6),
                 ("n", 1e-9), ("p", 1e-12)):
        if abs(x) >= m:
            return f"{x / m:.3g}{s}{unit}"
    return f"{x:.3g}{unit}"


def format_report(r: Report, top: int = 10) -> str:
    L: List[str] = []
    bdesc = (f"B={r.batch_system} system ({r.batch} per replica x {r.dp_replicas} replicas)"
             if r.dp_replicas > 1 or (r.batch_system and r.batch_system != r.batch) else f"B={r.batch}")
    L.append(f"{r.hardware} | {r.workload} | {r.phase} {bdesc} S={r.seq_len} chips={r.chips}")
    L.append(f"  tokens/s {r.tokens_per_s:,.1f}   tokens/J {r.tokens_per_j:,.2f}   J/token {_si(r.j_per_token, 'J')}   "
             f"step {_si(r.step_time_s, 's')}"
             + (("   (static power partly excluded)" if "static" in r.energy_by_component else
                 "   (energy excludes static power)") if any(e.startswith("static power") for e in r.excludes) else ""))
    td = r.thermal_detail or {}
    if r.thermal_checked and td.get("tj_c"):
        lim = td["tj_max_c"]
        order = sorted(td["tj_c"], key=lambda k: lim[k] - td["tj_c"][k])
        tj = ", ".join(f"{k} {td['tj_c'][k]:.1f}/{lim[k]:g} C" for k in order)
        where = f"on stack {sum(td['power_on_stack_w'].values()):,.1f} W; Tj {tj}; {td['model']} {td['stack']}, {td['cooler']}"
    else:
        dens = f"{r.power_density_w_mm2:.3f} W/mm2" if r.thermal_checked else "thermal unchecked"
        where = f"on die {r.power_on_die_w:,.1f} W, {dens}"
    L.append(f"  power {r.power_w:,.1f} W/chip ({where})"
             f"   throttle x{r.throttle_factor:.3f} ({r.thermal_policy}){'' if r.feasible else '   INFEASIBLE'}")
    tot = sum(r.energy_by_component.values()) or 1.0
    parts = sorted(r.energy_by_component.items(), key=lambda kv: -kv[1])
    L.append("  energy: " + ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in parts))
    if r.idle_unused_levels_w:
        L.append("  idle power of unused levels: " + ", ".join(f"{k} {w:.3g} W" for k, w in r.idle_unused_levels_w.items())
                 + f" ({100 * r.energy_by_component.get('static:unused_levels', 0.0) / tot:.1f}% of energy; the "
                   f"hardware is present, nothing in this step uses it)")
    ttot = sum(r.time_by_component.values()) or 1.0
    shown = [(k, v) for k, v in sorted(r.time_by_component.items(), key=lambda kv: -kv[1]) if v / ttot >= 1e-3]
    L.append("  bound:  " + ", ".join(f"{k} {100 * v / ttot:.1f}%" for k, v in shown)
             + ("" if len(shown) == len(r.time_by_component) else " (others < 0.1%)"))
    L.append("  residency: " + ", ".join(
        f"{lv.name} {_si(lv.used_bytes, 'B')}/{_si(lv.capacity_bytes, 'B')} ({lv.n_tensors} tensors)" for lv in r.levels))
    ops = sorted(r.ops, key=lambda o: -o.time_s)[: (top if top else len(r.ops))]
    if ops:
        w = max(len("op"), max(len(o.name) for o in ops))
        L.append(f"  {'op':<{w}} {'time':>9} {'%':>5} {'energy':>9} {'util':>6}  {'bound-by':<22} mapper / backends")
        for o in ops:
            prod = "/".join(x for x in [o.mapper] + [f"{k}={v}" for k, v in sorted(o.backends.items())] if x)
            L.append(f"  {o.name[:w]:<{w}} {_si(o.time_s, 's'):>9} {100 * o.time_s / ttot:5.1f} "
                     f"{_si(o.energy_j, 'J'):>9} {o.utilization:6.3f}  {o.bound_by:<22} {prod}")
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
    return "\n".join(L)
