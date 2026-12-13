"""Built-in mappers: ideal (peak), analytic (dataflow cycle model), calibrated (fitted efficiency)."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Dict, List, Optional

from noblewoods.ir import Op
from noblewoods.mappers.base import (CALIBRATED, MATRIX_KINDS, UNVALIDATED, EvaluationError, LevelTraffic, MappingResult, declared_traffic, weight_load_pj,
                                     ideal_cycles, ideal_matrix_cycles, make_mapper, register_mapper,
                                     transfer_times, vector_cycles, _shape_note, computed_fraction,
                                     operand_bytes, operand_ingress_cycles)
from noblewoods.spec import ComputeUnit


class IdealMapper:
    """Peak rate for the op's format; declared traffic at home levels."""
    name = "ideal"

    def __init__(self, **_: Any) -> None:
        pass

    def map(self, op, unit, hw, home_levels):
        cyc, by_class = ideal_cycles(op, unit)
        if unit.direct_rate and unit.kind in MATRIX_KINDS:
            notes = []
            elapsed = max(cyc, operand_ingress_cycles(op, unit, notes))
            return MappingResult(cycles=elapsed, utilization=cyc / elapsed if elapsed else 0.0,
                                 accesses=declared_traffic(op, home_levels), cycles_by_class=by_class,
                                 notes=notes, validation=UNVALIDATED, model="Direct MAC rate and operand intake")
        return MappingResult(cycles=cyc, utilization=cyc / cyc if cyc else 0.0,
                             accesses=declared_traffic(op, home_levels), cycles_by_class=by_class,
                             validation=UNVALIDATED, model="ideal: peak rate (upper bound)")


class AnalyticMapper:
    """Cycle and reuse-traffic model per dataflow (first-order, unvalidated).

    Systolic ``[R, C]`` (``C_eff = C * macs_per_pe_per_cycle[fmt]`` MAC columns). A *fold*
    is one placement of the stationary operand:

    * weight_stationary (and ``native``): ``ceil(K/R) * ceil(N/C_eff)`` folds, M rows
      streamed per fold, the R x C_eff weights loaded in R cycles;
    * output_stationary: ``ceil(M/R) * ceil(N/C_eff)`` folds, K streamed, outputs drained in
      R cycles;
    * input_stationary: ``ceil(K/R) * ceil(M/C_eff)`` folds, N streamed, inputs loaded in R.

    How folds follow each other is ``ComputeUnit.fold_pipelining`` (required, no default):
    ``none``: per fold ``stream + (R-1) + (C-1) + load``; ``double_buffered``: per fold
    ``stream + (R-1) + (C-1)``; ``pipelined``: per fold ``max(stream, load)`` and one
    ``(R-1) + (C-1)`` fill/drain per round of folds. Folds are spread over ``count`` arrays
    (the streamed dimension is split when there are fewer folds than arrays). When
    ``split_reduction=False``, arrays take disjoint output tiles. Consecutive K folds for an
    output tile stay on its array and the stationary operand is loaded once per fold.

    Reuse traffic (``reuse_traffic=True``) is added at the nearest shared (not per_unit) level
    that may hold the operand (``MemoryLevel.holds``: "input" / "weight"; empty = any), where
    re-streamed operands are buffered: WS re-streams the input ``ceil(N/C_eff) - 1`` extra times
    and IS the weights ``ceil(M/C_eff) - 1`` times; OS re-streams both (``ceil(N/C_eff) - 1`` x
    input, ``ceil(M/R) - 1`` x weights). WS and IS accumulate partial sums over ``ceil(K/R)``
    folds: ``ceil(K/R) - 1`` read-modify-writes of M x N partial sums in
    ``ComputeUnit.accumulator_fmt[compute_fmt]`` (required when they spill) at the nearest
    per_unit level that may hold "psum", else the nearest level that may. Operand roles come from
    the declared read sizes (m*k vs k*n elements in each tensor's format).

    Tensor cores ``[m, n, k]``: output tiles ``ceil(M/m) * ceil(N/n)`` (x count) in waves over
    the units, ``ceil(K/k)`` MMA steps each, issued back to back (no fill/drain, like
    ``pipelined``). Operand re-reads are not modelled for tensor cores: the spec has no
    thread-block tile, so traffic is the declared compulsory traffic.
    Matmuls without a shape run at the ideal rate with a note.
    """
    name = "analytic"

    def __init__(self, reuse_traffic: bool = True, **_: Any) -> None:
        self.reuse_traffic = bool(reuse_traffic)

    def map(self, op, unit, hw, home_levels):
        acc = declared_traffic(op, home_levels)
        if not (op.kind == "matmul" and unit.kind in MATRIX_KINDS):
            cyc, by_class = vector_cycles(op, unit)
            return MappingResult(cycles=cyc, utilization=cyc / cyc if cyc else 0.0, accesses=acc,
                                 cycles_by_class=by_class, validation=UNVALIDATED,
                                 model="vector roofline: sum over element-op classes of count / per-class rate")
        notes = []
        n = _shape_note(op)
        if n:
            notes.append(n)
        ideal = ideal_matrix_cycles(op, unit)
        if not (op.m and op.n and op.k):
            notes.append("matmul has no GEMM shape (m,n,k); analytic mapper used the peak rate")
            cycles = max(ideal, operand_ingress_cycles(op, unit, notes))
            return MappingResult(cycles=cycles, utilization=ideal / cycles if cycles else 0.0, accesses=acc, notes=notes,
                                 validation=UNVALIDATED, model="analytic without shape: peak rate", array_cycles=ideal)
        load_pj = float()
        edges = None

        missing_energy = []
        frac = computed_fraction(op)            # masked GEMM (causal attention): only that share is computed
        if unit.kind == "systolic":
            cycles, extra, tile_loads, edges = self._systolic(op, unit, hw, home_levels, notes)
            if frac is not None:
                cycles, tile_loads = cycles * frac, tile_loads * frac
                edges = (edges[0] * frac, edges[1] * frac, edges[2])
                extra = {l: {t: LevelTraffic(read_bytes=tr.read_bytes * frac, write_bytes=tr.write_bytes * frac,
                                             random=tr.random) for t, tr in per.items()} for l, per in extra.items()}
            load_pj = weight_load_pj(unit, op.compute_fmt, tile_loads, notes, missing_energy)
            if load_pj:
                notes.append(f"stationary tile loads = {load_pj:.4g} pJ")
            if self.reuse_traffic:
                for lname, per in extra.items():
                    for t, tr in per.items():
                        slot = acc.setdefault(lname, {}).setdefault(t, LevelTraffic())
                        slot.read_bytes += tr.read_bytes
                        slot.write_bytes += tr.write_bytes
            model = (f"analytic systolic {unit.dataflow}, folds {unit.fold_pipelining}: fold quantization, "
                     f"fill/drain (R-1)+(C-1)" + (", operand re-reads and partial sums per dataflow"
                                                  if self.reuse_traffic else ", compulsory traffic only"))
        else:
            if unit.gemm_tiling:
                timing = self._cta_tiled(op, unit)
                frequency = unit.freq_ghz * 1e9
                cycles = timing["compute_s"] * unit.freq_ghz * 1e9 * (frac or 1.0)
                edges = (timing["edge_s"] * frequency * (frac or 1.0),
                         timing["waves"] * (frac or 1.0),
                         "asserted (user)" if unit.cta_issue_cycles is not None or unit.cta_drain_cycles is not None
                         else "priced proxy")
            else:
                cycles = self._tensor_core(op, unit) * (frac or 1.0)
            model = ("analytic tensor-core: MMA-tile and wave quantization, back-to-back issue; "
                     "compulsory traffic only (no thread-block tile in the spec)")
        ingress_cycles = operand_ingress_cycles(op, unit, notes)
        if ingress_cycles > cycles:
            notes.append("matrix input port takes longer than the array cycle model")
        array_cycles = cycles
        cycles = max(cycles, ideal, ingress_cycles)
        return MappingResult(cycles=cycles, stall_cycles=cycles - ideal,
                             utilization=ideal / cycles if cycles else 0.0, accesses=acc, notes=notes,
                             validation=UNVALIDATED, model=model, extra_energy_pj=load_pj, array_cycles=array_cycles,
                             pipeline_edges=edges, missing_energy=tuple(missing_energy))

    def _systolic(self, op: Op, unit: ComputeUnit, hw, home_levels, notes: List[str]):
        if len(unit.shape) < 2:
            raise EvaluationError(f"systolic unit {unit.name!r} needs shape [rows, cols]")
        if unit.fold_pipelining is None:
            raise EvaluationError(f"systolic unit {unit.name!r} does not state fold_pipelining "
                                  f"(none | double_buffered | pipelined); the analytic mapper needs it")
        R, C = int(unit.shape[0]), int(unit.shape[1])
        per_pe = unit.macs_per_pe_per_cycle[op.compute_fmt]
        c_eff = max(1, int(round(C * per_pe)))
        M, N, K, G, U = op.m, op.n, op.k, max(op.count, 1), unit.count
        df = unit.dataflow
        if df == "native":
            df = "weight_stationary"
            notes.append(f"unit {unit.name!r} dataflow 'native' mapped as weight_stationary")
        # stationary tile intake: ceil(R / rows per cycle) cycles (ComputeUnit.weight_load_rows_per_cycle;
        # not stated = a shift chain, one row per cycle)
        rows_pc = unit.weight_load_rows_per_cycle
        load_in = math.ceil(R / rows_pc) if rows_pc else R
        n_tile = c_eff                                 # output columns one fold covers
        reduction_folds = 1
        if df == "weight_stationary":
            reduction_folds = math.ceil(K / R)
            folds, stream, load = reduction_folds * math.ceil(N / c_eff), M, load_in
        elif df == "output_stationary":
            if M >= R:
                folds, stream, load = math.ceil(M / R) * math.ceil(N / c_eff), K, R   # R-cycle output drain
            else:
                # fewer output rows than array rows (decode): N folds onto the idle rows, R // M groups
                # of M rows, each group with its own weight stream: g x C weights enter per cycle, no
                # weight-load stall, so the weights' memory and link bandwidth bound the GEMV
                g = R // M
                n_tile = g * c_eff
                folds, stream, load = math.ceil(N / n_tile), K, R
                notes.append(f"output-stationary, M={M} < R={R}: N spread over {g} groups of {M} rows; the array "
                             f"takes {n_tile} weights per cycle (memory and links bound it)")
        elif df == "input_stationary":
            reduction_folds = math.ceil(K / R)
            folds, stream, load = reduction_folds * math.ceil(M / c_eff), N, load_in
        else:
            raise EvaluationError(f"unknown dataflow {unit.dataflow!r} on {unit.name!r}")
        if df in ("weight_stationary", "input_stationary"):
            notes.append(f"stationary tile load {load} cycles: " + (
                f"{rows_pc} rows per cycle (weight_load_rows_per_cycle)" if rows_pc else
                "1 row per cycle, the shift-chain model (weight_load_rows_per_cycle not stated)"))
        total = folds * G
        if unit.split_reduction is False:
            output_tiles = total // reduction_folds
            rounds, s = math.ceil(output_tiles / U) * reduction_folds, stream
            notes.append(f"{output_tiles} independent output tiles across {U} arrays, "
                         f"{reduction_folds} K folds per tile (split_reduction disabled)")
        elif total >= U:
            rounds, s = math.ceil(total / U), stream
        else:
            rounds, s = 1, math.ceil(stream / (U // total))
        fill = unit.array_edge_cycles((R - 1) + (C - 1))
        mode = unit.fold_pipelining
        if mode == "none":
            cycles = rounds * (s + fill + load)
        elif mode == "double_buffered":
            cycles = rounds * (s + fill)
        elif mode == "pipelined":
            cycles = rounds * max(s, load) + fill
        else:
            raise EvaluationError(f"unknown fold_pipelining {mode!r} on {unit.name!r}")
        edges = 1 if mode == "pipelined" else rounds
        return cycles, self._reuse(op, df, R, n_tile, hw, home_levels, notes, unit), (
            total if df in ("weight_stationary", "input_stationary") else 0), (fill * edges, edges, unit.array_edge_basis)

    @staticmethod
    def _reuse(op: Op, df: str, R: int, c_eff: int, hw, home_levels, notes: List[str], unit: ComputeUnit):
        """Extra traffic from re-streamed operands and partial sums (see the class docstring)."""
        from noblewoods.ir import FORMAT_BITS

        M, N, K, G = op.m, op.n, op.k, max(op.count, 1)
        ob = operand_bytes
        # operands by the bytes the compute consumes (Access.operand_bytes: an expert GEMM's weight moved by a
        # gather has 0 read bytes here); re-streams re-read the whole operand from the near level
        reads = [a for a in op.accesses if ob(a) > 0]
        if not reads:
            return {}

        def bytes_as(a, rows, cols):
            return rows * cols * G * FORMAT_BITS[a.tensor.fmt] / 8.0

        def mismatch(a, rows, cols):
            want = bytes_as(a, rows, cols)
            return abs(ob(a) - want) / want if want else math.inf

        a_in = min(reads, key=lambda a: mismatch(a, M, K))                 # streamed input, M x K
        rest = [a for a in reads if a is not a_in] or reads
        a_w = min(rest, key=lambda a: mismatch(a, K, N))                    # stationary weights, K x N

        def level_for(role: str, per_unit_first: bool) -> str:
            """Nearest level that may hold ``role`` (MemoryLevel.holds; empty = any)."""
            ok = [m for m in hw.memory if m.kind != "cache" and (not m.holds or role in m.holds)]
            if not ok:
                raise EvaluationError(f"no memory level of {hw.name!r} may hold {role!r} operands (MemoryLevel.holds)")
            pref = [m for m in ok if (m.scope == "per_unit") == per_unit_first]
            return (pref or ok)[0].name

        near_in, near_w = level_for("input", False), level_for("weight", False)    # shared buffers
        extra: Dict[str, Dict[str, LevelTraffic]] = {}

        def add(level, t, r, w):
            if r <= 0 and w <= 0:
                return
            slot = extra.setdefault(level, {}).setdefault(t, LevelTraffic())
            slot.read_bytes += r
            slot.write_bytes += w

        passes_n = math.ceil(N / c_eff)
        if df in ("weight_stationary", "output_stationary"):
            add(near_in, a_in.tensor.name, r=(passes_n - 1) * ob(a_in), w=float())
        if df == "output_stationary":
            add(near_w, a_w.tensor.name, r=(math.ceil(M / R) - 1) * ob(a_w), w=float())
        if df == "input_stationary":
            add(near_w, a_w.tensor.name, r=(math.ceil(M / c_eff) - 1) * ob(a_w), w=float())
        if df in ("weight_stationary", "input_stationary"):
            k_folds = math.ceil(K / R)
            out = max((a for a in op.accesses if a.write_bytes > 0), key=lambda a: a.write_bytes, default=None)
            if out is not None and k_folds > 1:
                acc_fmt = unit.accumulator_fmt.get(op.compute_fmt)
                if acc_fmt is None:
                    raise EvaluationError(
                        f"{op.name!r} on {unit.name!r}: partial sums spill over {k_folds} K folds but "
                        f"{unit.name}.accumulator_fmt states no format for {op.compute_fmt!r} (e.g. {{bf16: fp32, "
                        f"int8: int32}}); state it in the hardware YAML")
                if acc_fmt not in FORMAT_BITS:
                    raise EvaluationError(f"{unit.name}.accumulator_fmt[{op.compute_fmt!r}] = {acc_fmt!r} is not a "
                                          f"known format ({sorted(FORMAT_BITS)})")
                psum = M * N * G * FORMAT_BITS[acc_fmt] / 8.0
                add(level_for("psum", True), out.tensor.name, r=(k_folds - 1) * psum, w=(k_folds - 1) * psum)
        if extra:
            notes.append(f"reuse traffic: {', '.join(f'{l} {sum(t.bytes for t in per.values()):.4g} B' for l, per in extra.items())}")
        return extra

    @staticmethod
    def _tensor_core(op: Op, unit: ComputeUnit) -> float:
        if len(unit.shape) < 3:
            raise EvaluationError(f"tensor_core unit {unit.name!r} needs shape [m, n, k]")
        m, n, k = (int(x) for x in unit.shape[:3])
        per_pe = unit.macs_per_pe_per_cycle[op.compute_fmt]
        out_tiles = math.ceil(op.m / m) * math.ceil(op.n / n) * max(op.count, 1)
        rounds = math.ceil(out_tiles / unit.count)
        return rounds * math.ceil(op.k / k) * (m * n * k) / (m * per_pe)


    @staticmethod
    def _cta_tiled(op: Op, unit: ComputeUnit) -> float:
        """Cycles at the unit's clock of the compute part of noblewoods.derivations.gemm_tiling's
        cuBLAS-like tile choice (tile and wave quantization, occupancy, per-CTA prologue and
        epilogue, latency hiding when stall_cycles is stated); memory and fixed time are the
        evaluator's own terms (its memory model, the stack's kernel_us)."""
        from noblewoods.derivations import gemm_tiling as gt
        from noblewoods.ir import FORMAT_BITS
        from noblewoods.mappers.base import _matrix_rate_per_cycle

        g = unit.gemm_tiling
        sms = int(g["sms"])
        gpu = gt.GpuSpec(name=unit.name, sms=sms,
                         mma_fma_per_clk_per_sm=int(round(_matrix_rate_per_cycle(unit, op.compute_fmt) * unit.count / sms)),
                         boost_ghz=unit.freq_ghz, smem_per_sm=int(g["smem_per_sm_bytes"]),
                         smem_reserved_per_cta=int(g["smem_reserved_per_cta_bytes"]), regs_per_sm=int(g["regs_per_sm"]),
                         max_threads_per_sm=int(g["max_threads_per_sm"]), max_ctas_per_sm=int(g["max_ctas_per_sm"]),
                         l2_bytes_per_clk=float(g["l2_bytes_per_clk"]), mem_latency_cycles=float(g["mem_latency_cycles"]),
                         cta_issue_cycles=unit.cta_issue_cycles, cta_drain_cycles=unit.cta_drain_cycles)
        eb = FORMAT_BITS[op.compute_fmt] / 8.0
        p = gt.Params(fixed_us=float(), aux_kernel_us=float(), elem_bytes=eb, out_bytes=eb,   # eta: the default, 1
                      stall_cycles=float(g.get("stall_cycles", float())))
        r = gt.cublas_like_tile(int(op.m), int(op.n), int(op.k), unit.freq_ghz, gpu=gpu, p=p, batch=max(op.count, 1))
        return r


class CalibratedMapper:
    """Time = ideal roofline time / efficiency, efficiency from ``ComputeUnit.efficiency``.

    Keys tried in order: ``"<kind>.<compute_fmt>"``, ``"<kind>"``, ``"default"``. The ideal
    roofline is max(peak compute, declared bytes / nominal bandwidth per level and link).
    Classes without a fitted efficiency fall back to ``fallback`` (default analytic) with a note.
    """
    name = "calibrated"
    handles_vector = True      # fitted efficiencies cover vector and gather ops too (else the vector backend runs)

    def __init__(self, fallback: str = "analytic", **options: Any) -> None:
        self.fallback = make_mapper(fallback, **options)

    @staticmethod
    def efficiency_key(op: Op, unit: ComputeUnit) -> Optional[str]:
        for key in (f"{op.kind}.{op.compute_fmt}", op.kind, "default"):
            if key in unit.efficiency:
                return key
        return None

    def map(self, op, unit, hw, home_levels):
        key = self.efficiency_key(op, unit)
        if key is None:
            res = self.fallback.map(op, unit, hw, home_levels)
            mapper_name = res.mapper_name or self.fallback.name
            reason = f"no calibrated efficiency for {op.kind!r} on {unit.name!r}"
            return replace(res, mapper_name=mapper_name, fallback_reason=reason,
                           notes=[*res.notes, f"{reason}; used {mapper_name}"])
        eta = float(unit.efficiency[key])
        if eta <= 0:
            raise EvaluationError(f"efficiency[{key!r}] on {unit.name!r} must be > 0")
        acc = declared_traffic(op, home_levels)
        cyc, by_class = ideal_cycles(op, unit)
        f_hz = unit.freq_ghz * 1e9
        t_ideal = max([cyc / f_hz] + list(transfer_times(hw, acc, 1.0).values()))
        cycles = t_ideal / eta * f_hz
        return MappingResult(cycles=cycles, stall_cycles=max(0.0, cycles - cyc),
                             utilization=cyc / cycles if cycles else 0.0, accesses=acc,
                             notes=[f"calibrated efficiency {key}={eta:.3g}"], cycles_by_class=by_class,
                             includes_memory_time=True, compute_cycles=min(cyc / eta, cycles),
                             validation=CALIBRATED,
                             model=f"ideal roofline / efficiency[{key}] (fitted by noblewoods.calibrate)")


register_mapper("ideal", IdealMapper)
register_mapper("analytic", AnalyticMapper)
register_mapper("calibrated", CalibratedMapper)


