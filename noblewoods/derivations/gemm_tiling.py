"""GPU GEMM time from tile quantization, SM/wave quantization and a per-CTA pipeline.

Replaces the single fitted ``compute_efficiency`` of ``cublas_gemm`` in the A100 stack profile
(noblewoods/presets/stacks/pytorch_2_14_eager_a100.yaml: 0.860 + 9.29 us per kernel, fitted by
validation/gpu/a100_match/fit.py) with a mechanism, and measures how much of the 0.86 the mechanism
leaves unexplained.

Model of one cuBLAS/CUTLASS-style GEMM kernel ``y[M, N] = x[M, K] @ W[N, K]^T`` (F.linear, the "tn"
layout; cuBLAS sees it column-major as C^T = W x^T, so the kernel tile ``AxB`` in a cuBLAS kernel name
is A along N (output features) and B along M (tokens) -- checked against the traced grids):

* tiles: ``ctas = ceil(N / tile_n) * ceil(M / tile_m) * split_k``;
* occupancy: co-resident CTAs per SM from shared memory (``stages * (tile_m + tile_n) * tile_k * 2 B``
  + 1 KiB reserved), registers and threads;
* per-CTA cycles at the full tensor-core rate: ``k_tiles * tile_m * tile_n * tile_k / FMA_per_clk_per_SM``
  for the main loop (``k_tiles = ceil(K / split_k / tile_k)``), plus an exposed prologue (memory
  latency + one stage of operands at the CTA's share of L2 bandwidth) and epilogue (the output tile at
  the same share);
* SM quantization: the tensor pipe of an SM is shared by its co-resident CTAs, so the main-loop time
  is ``ceil(ctas / SMs)`` CTA main loops; the exposed prologue/epilogue is paid once per wave of
  ``SMs * occupancy`` CTAs (a co-resident CTA's main loop hides the other's);
* ``t = fixed + max(t_compute / eta, t_dram, t_l2)`` with the clock an explicit input (``clock_ghz``:
  the A100 calibration engineer's physical clock plugs in here), ``t_dram`` the compulsory HBM
  traffic at the measured stream rates and ``t_l2`` the operand re-reads of the tiling at the
  datasheet L2 bandwidth.

``eta`` (main-loop issue efficiency) is the only fitted scalar: everything the mechanism does not
explain. The tile is either the one cuBLAS ran (``parse_cublas_kernel`` on the profiler's kernel name
and grid: "oracle tile") or the one a heuristic picks (``choose_tile``: minimum predicted time over
``CANDIDATES`` and split-K 1-4).

Run ``python -m noblewoods.derivations.gemm_tiling`` to rewrite data/derivations/gemm_tiling.json.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import statistics
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

US = 1e-6
KIB = 1024


# ======================================================================================
# Hardware and tiles
# ======================================================================================

@dataclass(frozen=True)
class GpuSpec:
    """Per-GPU numbers the tiling model needs. Defaults: A100 (80GB PCIe), datasheet unless noted."""
    name: str = "a100_pcie_80gb"
    sms: int = 108                         # A100 whitepaper: 108 SMs
    mma_fma_per_clk_per_sm: int = 1024     # dense fp16/bf16: 4 tensor cores x 256 FMA/clk; 108 x 1024 x 2 x 1.41 GHz = 312 TFLOPS
    boost_ghz: float = 1.41                # datasheet boost clock (peak rates are quoted at it)
    smem_per_sm: int = 164 * KIB           # max shared-memory carveout per SM (CUDA guide, cc 8.0)
    smem_reserved_per_cta: int = 1 * KIB   # system-reserved shared memory per CTA (cc 8.0)
    regs_per_sm: int = 65536
    max_threads_per_sm: int = 2048
    max_ctas_per_sm: int = 32
    l2_bytes_per_clk: float = 5120.0       # A100 whitepaper p.35: L2 read bandwidth 5120 B/clk
    mem_latency_cycles: float = 290.0      # global-memory load latency, microbenchmarks (Abdelkhalik et al. 2022,
                                           # arXiv:2208.11174); enters only the per-CTA prologue (< 1% of a CTA)
    hbm_bytes_per_s: float = 1.935e12      # 80GB PCIe datasheet
    eta_read: float = 0.8078               # measured HBM read / write stream rate (calibrated preset, R1 primitives)
    eta_write: float = 0.9145
    cta_issue_cycles: Optional[float] = None
    cta_drain_cycles: Optional[float] = None

    @property
    def peak_flops_boost(self) -> float:
        return 2.0 * self.sms * self.mma_fma_per_clk_per_sm * self.boost_ghz * 1e9


A100 = GpuSpec()


@dataclass(frozen=True)
class Tile:
    """A CTA tile: ``tile_n`` along N (output features), ``tile_m`` along M (tokens), ``tile_k`` per
    main-loop step, ``stages`` of operand buffers in shared memory."""
    tile_n: int
    tile_m: int
    tile_k: int
    stages: int
    threads: int = 0              # 0: 256 for tiles of >= 32768 outputs, else 128 (the cuBLAS Ampere kernels)
    regs_per_thread: int = 0      # 0: accumulators per thread + REG_OVERHEAD, capped at 255
    warp_n: int = 0               # 0: CUTLASS Ampere default warp tile: 64 along N, 64 along M for tile_m >= 128
    warp_m: int = 0               #    else 32 (128x128 -> 2x2 warps of 64x64; 64x64 -> 1x2 of 64x32, K sliced in 2)

    @property
    def n_threads(self) -> int:
        return self.threads or (256 if self.tile_n * self.tile_m >= 32768 else 128)

    @property
    def regs(self) -> int:
        return self.regs_per_thread or min(255, self.tile_n * self.tile_m // self.n_threads + REG_OVERHEAD)

    @property
    def warp_tile(self) -> Tuple[int, int]:
        return (self.warp_n or min(64, self.tile_n),
                self.warp_m or (min(64, self.tile_m) if self.tile_m >= 128 else min(32, self.tile_m)))

    @property
    def warps(self) -> int:
        return self.n_threads // 32

    def warp_mma_cycles(self, tc_fma_per_clk: float = 256.0) -> float:
        """Tensor-core cycles one warp's MMAs take per k16 step (its SM sub-partition's tensor core)."""
        wn, wm = self.warp_tile
        return wn * wm * 16 / tc_fma_per_clk

    def smem_bytes(self, elem_bytes: float = 2.0) -> float:
        return self.stages * (self.tile_n + self.tile_m) * self.tile_k * elem_bytes

    @property
    def label(self) -> str:
        return f"{self.tile_n}x{self.tile_m}_{self.tile_k}x{self.stages}"


REG_OVERHEAD = 110   # non-accumulator registers per thread: reproduces the traced 238 regs of the 256-thread
                     # 256x128 kernel (128 accumulators) and 146 of the 64x64 one (32) within 4

# Tile shapes of the Ampere bf16 cuBLAS kernels this stack ran for M >= 512 (profiler kernel names,
# e.g. ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn).
CANDIDATES: Tuple[Tile, ...] = (
    Tile(256, 128, 64, 3), Tile(128, 256, 64, 3), Tile(256, 128, 32, 3),
    Tile(128, 128, 64, 3), Tile(128, 128, 32, 5), Tile(128, 64, 64, 4), Tile(128, 64, 32, 6),
    Tile(64, 64, 64, 6), Tile(64, 64, 64, 5),
)
SPLIT_K = (1, 2, 3, 4)


def occupancy(tile: Tile, gpu: GpuSpec = A100, elem_bytes: float = 2.0) -> int:
    """Co-resident CTAs per SM: the tightest of shared memory, registers, threads, the CTA cap."""
    smem = tile.smem_bytes(elem_bytes) + gpu.smem_reserved_per_cta
    regs = tile.n_threads * (math.ceil(tile.regs / 8) * 8)   # register allocation granularity: 8 per thread
    return max(1, min(int(gpu.smem_per_sm // smem), int(gpu.regs_per_sm // regs),
                      gpu.max_threads_per_sm // tile.n_threads, gpu.max_ctas_per_sm))


def grid(m: int, n: int, tile: Tile, split_k: int = 1) -> Tuple[int, int, int]:
    """(N tiles, M tiles, K slices) -- the traced cuBLAS grid (x, y, z)."""
    return math.ceil(n / tile.tile_n), math.ceil(m / tile.tile_m), split_k


def ctas(m: int, n: int, tile: Tile, split_k: int = 1) -> int:
    gx, gy, gz = grid(m, n, tile, split_k)
    return gx * gy * gz


def waves(n_ctas: int, ctas_per_sm: int, gpu: GpuSpec = A100) -> int:
    """Waves of ``SMs x occupancy`` co-resident CTAs."""
    return math.ceil(n_ctas / (gpu.sms * ctas_per_sm))


def sm_rounds(n_ctas: int, gpu: GpuSpec = A100) -> int:
    """CTA main loops the busiest SM runs back to back (its tensor pipe is shared by co-resident CTAs)."""
    return math.ceil(n_ctas / gpu.sms)


def k_tiles(k: int, tile: Tile, split_k: int = 1) -> int:
    return math.ceil(math.ceil(k / split_k) / tile.tile_k)


def issue_util(tile: Tile, coresident: int, stall_cycles: float, gpu: GpuSpec = A100) -> float:
    """Tensor-pipe utilisation of an SM sub-partition from latency hiding: each warp keeps its
    tensor core busy ``b`` cycles per k16 step (its warp tile's MMAs) and then stalls ``stall_cycles``
    (fragment loads from shared memory, the per-k-tile barrier); ``w`` resident warps per
    sub-partition interleave, so util = min(1, w b / (b + stall))."""
    w = coresident * tile.warps / SMSP_PER_SM
    b = tile.warp_mma_cycles(gpu.mma_fma_per_clk_per_sm / SMSP_PER_SM)
    return min(1.0, w * b / (b + stall_cycles))


SMSP_PER_SM = 4


@dataclass(frozen=True)
class Params:
    """What the mechanism does not derive. ``eta``: main-loop issue efficiency (fitted, the
    unexplained part); ``fixed_us``: GPU time of the kernel outside its CTAs (launch ramp, drain);
    ``aux_kernel_us``: one extra kernel of a serial split-K (the traced Memset)."""
    eta: float = 1.0
    fixed_us: float = 2.592       # ncu duration of the empty-ish kernel launch_overhead.add_one_element (R1 primitive)
    aux_kernel_us: float = 1.10   # median traced Memset (Device) next to serial split-K GEMMs (fit set)
    out_bytes: float = 2.0        # bf16 output
    elem_bytes: float = 2.0       # bf16 operands
    partial_bytes: float = 4.0    # fp32 split-K partials
    stall_cycles: float = 0.0     # per-warp stall per k16 step (latency hiding); run() measures it on the fit-set
                                  # Nsight Compute GEMMs with one warp per sub-partition (0 = off)


def cta_cycles(tile: Tile, kt: int, gpu: GpuSpec = A100, p: Params = Params(), split_k: int = 1,
               ctas_per_sm: int = 1) -> Dict[str, float]:
    """Cycles of one CTA alone on an SM: main loop at the full tensor-core rate, exposed prologue
    (latency + one operand stage) and epilogue (the output tile; split-K slices also read and write an
    fp32 partial) at the CTA's share of the L2 bandwidth (all SMs stream at once)."""
    per_sm_l2 = gpu.l2_bytes_per_clk / gpu.sms
    main = kt * tile.tile_n * tile.tile_m * tile.tile_k / gpu.mma_fma_per_clk_per_sm
    stage = (tile.tile_n + tile.tile_m) * tile.tile_k * p.elem_bytes
    pro = (gpu.mem_latency_cycles + stage / per_sm_l2
           if gpu.cta_issue_cycles is None else gpu.cta_issue_cycles)
    out = tile.tile_n * tile.tile_m * (p.out_bytes + (2.0 * p.partial_bytes if split_k > 1 else 0.0))
    epi = out / per_sm_l2 if gpu.cta_drain_cycles is None else gpu.cta_drain_cycles
    return {"main": main, "prologue": pro, "epilogue": epi}


def gemm_time(m: int, n: int, k: int, tile: Tile, clock_ghz: float, *, split_k: int = 1, gpu: GpuSpec = A100,
              p: Params = Params(), read_bytes: Optional[float] = None, write_bytes: Optional[float] = None,
              aux_kernels: Optional[int] = None, batch: int = 1) -> Dict[str, Any]:
    """Kernel time (s) of one GEMM with ``tile`` and ``split_k`` at SM clock ``clock_ghz``; returns the
    terms. ``read_bytes`` / ``write_bytes``: compulsory HBM traffic (default: x, W read once, y written once)."""
    f = clock_ghz * 1e9
    occ = occupancy(tile, gpu, p.elem_bytes)
    nc = ctas(m, n, tile, split_k) * batch
    kt = k_tiles(k, tile, split_k)
    cyc = cta_cycles(tile, kt, gpu, p, split_k, occ)
    rounds = sm_rounds(nc, gpu)
    nw = waves(nc, occ, gpu)
    util = issue_util(tile, min(occ, rounds), p.stall_cycles, gpu) if p.stall_cycles else 1.0
    t_main = rounds * cyc["main"] / util / f
    t_edge = nw * (cyc["prologue"] + cyc["epilogue"]) / f
    t_compute = t_main / p.eta + t_edge
    rb = batch * (m * k + n * k) * p.elem_bytes if read_bytes is None else read_bytes
    wb = batch * m * n * p.out_bytes if write_bytes is None else write_bytes
    t_dram = rb / (gpu.hbm_bytes_per_s * gpu.eta_read) + wb / (gpu.hbm_bytes_per_s * gpu.eta_write)
    # operands every CTA streams from L2: x panel re-read per N tile, W panel per M tile
    gx, gy, _ = grid(m, n, tile, split_k)
    l2_bytes = batch * (gx * m + gy * n) * k * p.elem_bytes
    t_l2 = l2_bytes / (gpu.l2_bytes_per_clk * f)
    n_aux = (1 if split_k > 1 else 0) if aux_kernels is None else aux_kernels
    fixed = (p.fixed_us + n_aux * p.aux_kernel_us) * US
    t = fixed + max(t_compute, t_dram, t_l2)
    ideal = 2.0 * batch * m * n * k / (2.0 * gpu.sms * gpu.mma_fma_per_clk_per_sm * f)
    return {"time_s": t, "fixed_s": fixed, "compute_s": t_compute, "main_s": t_main, "edge_s": t_edge,
            "dram_s": t_dram, "l2_s": t_l2, "ctas": nc, "ctas_per_sm": occ, "waves": nw, "sm_rounds": rounds,
            "k_tiles": kt, "issue_util": util, "tile": tile.label, "split_k": split_k, "clock_ghz": clock_ghz,
            # tile/wave efficiency: ideal MMA time over the main-loop time (no eta, no edges)
            "quantization_eff": ideal * util / t_main if t_main else 0.0,
            # everything the mechanism explains: ideal MMA time over the compute term at eta = 1
            "mechanism_eff": ideal / (t_main + t_edge) if t_main else 0.0}


def choose_tile(m: int, n: int, k: int, clock_ghz: float, *, gpu: GpuSpec = A100, p: Params = Params(),
                candidates: Sequence[Tile] = CANDIDATES, splits: Sequence[int] = SPLIT_K,
                tie: float = 0.02) -> Dict[str, Any]:
    """The tile and split-K a time-minimising heuristic picks; among choices within ``tie`` of the
    fastest, the one with the fewest CTAs (less L2 traffic, what cuBLAS's larger tiles favour)."""
    opts = [gemm_time(m, n, k, t, clock_ghz, split_k=s, gpu=gpu, p=p) for t in candidates for s in splits
            if k_tiles(k, t, s) >= 4]
    best = min(o["time_s"] for o in opts)
    near = [o for o in opts if o["time_s"] <= best * (1.0 + tie)]
    return min(near, key=lambda o: (o["ctas"], o["time_s"]))


MIN_CTAS = 64          # cuBLAS (this stack, Ampere bf16) picks the largest tile that still gives >= 64 CTAs:
                       # the traced tile area of 65 of the 69 M >= 512 GEMMs, and split-K too in 64 (gemm_tiling.json)
SPLIT_K_MIN_K = 3072   # ... and splits K (<= 3 ways, <= 2 waves of CTAs) for >= 32768-output tiles under one wave


def cublas_like_tile(m: int, n: int, k: int, clock_ghz: float, *, gpu: GpuSpec = A100, p: Params = Params(),
                     candidates: Sequence[Tile] = CANDIDATES, batch: int = 1) -> Dict[str, Any]:
    """The choice cuBLAS's heuristic makes on these shapes, as a rule: the largest tile area with at
    least MIN_CTAS CTAs (else the smallest tile); for big tiles under one wave at K >= SPLIT_K_MIN_K,
    split K up to 3 ways within two waves; among tiles of that area (orientation, K step) the fastest."""
    areas = sorted({t.tile_n * t.tile_m for t in candidates}, reverse=True)
    area = next((a for a in areas if any(_fits(m, n, t) for t in candidates if t.tile_n * t.tile_m == a)), areas[-1])
    opts = []
    for t in candidates:
        if t.tile_n * t.tile_m != area or (area > areas[-1] and not _fits(m, n, t)):
            continue
        sk = 1
        if area >= 32768 and ctas(m, n, t) < gpu.sms and k >= SPLIT_K_MIN_K:
            sk = max(s for s in (1, 2, 3) if s == 1 or ctas(m, n, t, s) <= 2 * gpu.sms)
        elif area == areas[-1] and ctas(m, n, t) < MIN_CTAS:
            sk = min(4, math.ceil(MIN_CTAS / ctas(m, n, t)))     # smallest tile still short of CTAs: split K
        opts.append(gemm_time(m, n, k, t, clock_ghz, split_k=sk, gpu=gpu, p=p, batch=batch))
    return min(opts, key=lambda o: o["time_s"])


def _fits(m: int, n: int, t: Tile) -> bool:
    """Enough CTAs, and the tile no larger than the matrix along either side (no half-empty tiles)."""
    return ctas(m, n, t) >= MIN_CTAS and t.tile_n <= n and t.tile_m <= m


_TILE_RE = re.compile(r"_(\d+)x(\d+)(?:_sliced\dx\d)?_(?:ldg8_f2f_)?(?:stages_)?(\d+)x(\d+)_")


def parse_cublas_kernel(name: str, grid_xyz: Optional[Sequence[int]] = None) -> Optional[Tuple[Tile, int]]:
    """(tile, split_k) of a traced cuBLAS/CUTLASS Ampere GEMM kernel name, e.g.
    ``ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn`` or
    ``cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8``; split-K from the grid's z."""
    mt = _TILE_RE.search(name + "_")
    if not mt:
        return None
    a, b, tk, st = (int(x) for x in mt.groups())
    tile = Tile(a, b, tk, st)
    split = int(grid_xyz[2]) if grid_xyz and len(grid_xyz) > 2 and grid_xyz[2] else 1
    return tile, max(1, split)


# ======================================================================================
# Evaluation on the A100 bench (same fit / held-out split as validation/gpu/a100_match)
# ======================================================================================

ROOT = Path(__file__).resolve().parents[2]
RUN = "data/gpu_validation/20261208-195556-1a233aa"
INPUTS = {
    "bench": f"{RUN}/gpu1/bench.measurements.json.gz",
    "split": f"{RUN}/a100_match/split.json",
    "predictions": f"{RUN}/a100_match/predictions.json",
    "fit": f"{RUN}/a100_match/fit.json",
}
OUT = "data/derivations/gemm_tiling.json"
GEMM_IMPL = "cublas_gemm"
HUBER_DELTA = 0.1   # as validation/gpu/a100_match/fitting.py


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Any:
    return json.load(gzip.open(path) if path.suffix == ".gz" else open(path))


def _huber(r: float, d: float = HUBER_DELTA) -> float:
    a = abs(r)
    return 0.5 * r * r if a <= d else d * (a - 0.5 * d)


def err_summary(pairs: Sequence[Tuple[float, float]]) -> Dict[str, float]:
    """As validation/gpu/a100_match/fitting.err_summary: n, median / p90 |err|, bias (geomean
    predicted / measured), share within 15 % and 25 %."""
    pairs = [(a, b) for a, b in pairs if a and b]
    if not pairs:
        return {"n": 0}
    ae = sorted(abs(a / b - 1.0) for a, b in pairs)
    k90 = int(round(0.9 * (len(ae) - 1)))
    return {"n": len(ae), "median_abs_err": round(statistics.median(ae), 4), "p90_abs_err": round(ae[k90], 4),
            "bias": round(math.exp(statistics.fmean(math.log(a / b) for a, b in pairs)), 4),
            "within_15pct": round(sum(x <= 0.15 for x in ae) / len(ae), 4),
            "within_25pct": round(sum(x <= 0.25 for x in ae) / len(ae), 4)}


@dataclass
class Case:
    id: str
    set: str
    m: int
    n: int
    k: int
    read_bytes: float
    write_bytes: float
    measured_s: float                 # kernel time per call (trace; the a100_match fit target)
    clock_model_ghz: float            # the a100_match two-state clock for this kernel (predictions.json)
    clock_nvml_ghz: float             # NVML SM clock sampled right after the timing loop
    current_pred_s: float             # the current 0.860 + 9.29 us model (predictions.json)
    traced: List[Dict[str, Any]]      # the profiler's kernels per call
    ncu: Optional[Dict[str, float]] = None
    batch: int = 1
    impl: str = GEMM_IMPL

    def oracle(self) -> Optional[Tuple[Tile, int, int]]:
        """(tile, split_k, extra kernels) cuBLAS ran, from the trace."""
        main = [kk for kk in self.traced if kk.get("kclass") == "gemm" and "splitKreduce" not in kk["name"]]
        if not main:
            return None
        got = parse_cublas_kernel(main[0]["name"], main[0].get("grid"))
        if got is None:
            return None
        # batched GEMMs put the batch on the grid's z: split-K = z / batch
        return got[0], max(1, got[1] // self.batch), len(self.traced) - 1


def load_cases(root: Path = ROOT, impl: str = GEMM_IMPL) -> Tuple[List[Case], Dict[str, Any]]:
    bench = _load(root / INPUTS["bench"])
    split = _load(root / INPUTS["split"])["cases"]
    preds = _load(root / INPUTS["predictions"])["cases"]
    out: List[Case] = []
    prim: Dict[str, Any] = {"memset_us": []}
    for c in bench["cases"]:
        meas = c.get("measured") or {}
        info = split.get(c["id"]) or {}
        for kk in meas.get("kernels") or []:
            if kk["name"].startswith("Memset") and info.get("set") == "fit":
                prim["memset_us"].append(kk["time_per_call_s"] / US)
        if c["op_class"] == "launch_overhead" and meas.get("ncu"):
            prim["launch_overhead_ncu_us"] = meas["ncu"]["sum"]["gpu__time_duration.sum"] / US
            prim["launch_overhead_event_us"] = meas["time_s"]["median"] / US
        pr = preds.get(c["id"])
        if not pr or [x["impl"] for x in pr.get("parts", [])] != [impl]:
            continue
        op = c["ir_ops"][0]
        rb = sum(a["read_bytes"] for a in op["accesses"])
        wb = sum(a["write_bytes"] for a in op["accesses"])
        ncu = None
        if meas.get("ncu"):
            s, d = meas["ncu"]["sum"], meas["ncu"]["duration_weighted"]
            ncu = {"time_s": s["gpu__time_duration.sum"], "clock_ghz": d["gpc__cycles_elapsed.avg.per_second"] / 1e9,
                   "sm_active": s["sm__cycles_active.sum"] / s["sm__cycles_elapsed.sum"],
                   "hmma_pct_active": d["sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"],
                   "cycles_elapsed_per_sm": s["sm__cycles_elapsed.sum"] / A100.sms,
                   "waves_ncu": d.get("launch__waves_per_multiprocessor"),
                   "occupancy_limit_smem": d.get("launch__occupancy_limit_shared_mem"),
                   "occupancy_limit_regs": d.get("launch__occupancy_limit_registers")}
        out.append(Case(id=c["id"], set=info["set"], m=int(op["m"]), n=int(op["n"]), k=int(op["k"]),
                        read_bytes=rb, write_bytes=wb, measured_s=meas["kernel_time_s"]["median"],
                        clock_model_ghz=float(pr["parts"][0]["clock_ghz"]),
                        clock_nvml_ghz=meas["nvml"]["after"]["sm_clock_mhz"] / 1000.0,
                        current_pred_s=float(pr["time_s"]), traced=meas.get("kernels") or [], ncu=ncu,
                        batch=max(1, int(op.get("count") or 1)) if impl == "cublas_bmm" else 1, impl=impl))
    return out, prim


@dataclass(frozen=True)
class PowerRule:
    """validation/gpu/a100_match's two-state clock rule (model._power_limited), applied to this
    mechanism's own time: boost unless idle + board energy / time at boost exceeds the limit, then
    the sustained power-capped clock. Values from a100_match fit.json (fit set)."""
    limit_w: float = 300.0
    idle_w: float = 81.5446
    pj_per_flop: float = 1.00683
    pj_per_bit: float = 14.411
    f_cap_ghz: float = 1.14
    f_boost_ghz: float = 1.41


RULE = PowerRule()


def predict(c: Case, clock: str, tile_mode: str, p: Params, gpu: GpuSpec = A100) -> Dict[str, Any]:
    if clock == "rule":
        r = predict(replace(c, clock_model_ghz=RULE.f_boost_ghz), "model", tile_mode, p, gpu)
        e = 2.0 * c.batch * c.m * c.n * c.k * RULE.pj_per_flop * 1e-12 + (c.read_bytes + c.write_bytes) * 8 * RULE.pj_per_bit * 1e-12
        if RULE.idle_w + e / r["time_s"] <= RULE.limit_w:
            return r
        return predict(replace(c, clock_model_ghz=RULE.f_cap_ghz), "model", tile_mode, p, gpu)
    f = c.clock_model_ghz if clock == "model" else c.clock_nvml_ghz
    if tile_mode == "oracle":
        tile, sk, extra = c.oracle()
        r = gemm_time(c.m, c.n, c.k, tile, f, split_k=sk, gpu=gpu, p=p, read_bytes=c.read_bytes,
                      write_bytes=c.write_bytes, aux_kernels=extra, batch=c.batch)
        if any("splitKreduce" in kk["name"] for kk in c.traced):
            # parallel split-K: the reduce kernel reads split x M x N fp32 partials and writes y
            red = (sk * c.m * c.n * p.partial_bytes) / (gpu.hbm_bytes_per_s * gpu.eta_read) + \
                c.write_bytes / (gpu.hbm_bytes_per_s * gpu.eta_write) + (p.fixed_us - p.aux_kernel_us) * US
            r = {**r, "time_s": r["time_s"] + red, "reduce_s": red}
        return r
    if tile_mode == "rule":
        choice = cublas_like_tile(c.m, c.n, c.k, f, gpu=gpu, p=p, batch=c.batch)
    else:
        choice = choose_tile(c.m, c.n, c.k, f, gpu=gpu, p=p)
    tile = next(t for t in CANDIDATES if t.label == choice["tile"])
    return gemm_time(c.m, c.n, c.k, tile, f, split_k=choice["split_k"], gpu=gpu, p=p, read_bytes=c.read_bytes,
                     write_bytes=c.write_bytes, batch=c.batch)


def _loss(cases: Sequence[Case], clock: str, tile_mode: str, p: Params) -> float:
    return sum(_huber(math.log(predict(c, clock, tile_mode, p)["time_s"] / c.measured_s)) for c in cases)


def _golden(f, lo: float, hi: float, iters: int = 40) -> float:
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    x1, x2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = f(x1), f(x2)
    for _ in range(iters):
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = f(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = f(x2)
    return (a + b) / 2


def fit_eta(cases: Sequence[Case], clock: str, tile_mode: str, p: Params) -> float:
    return _golden(lambda e: _loss(cases, clock, tile_mode, replace(p, eta=e)), 0.3, 1.5)


def fit_eta_fixed(cases: Sequence[Case], clock: str, tile_mode: str, p: Params) -> Tuple[float, float]:
    """Two-parameter variant (eta and fixed_us), the same count as the current model: coordinate descent."""
    e, fx = p.eta, p.fixed_us
    for _ in range(4):
        fx = _golden(lambda u: _loss(cases, clock, tile_mode, replace(p, eta=e, fixed_us=u)), 0.0, 20.0)
        e = _golden(lambda x: _loss(cases, clock, tile_mode, replace(p, eta=x, fixed_us=fx)), 0.3, 1.5)
    return e, fx


def implied_eta(c: Case, clock: str, tile_mode: str, p: Params) -> Optional[float]:
    """The eta that makes this case exact (compute-bound cases only): its per-shape 'unexplained'."""
    r = predict(c, clock, tile_mode, replace(p, eta=1.0))
    left = c.measured_s - (r["time_s"] - r["compute_s"]) - r["edge_s"]
    if r["compute_s"] < max(r["dram_s"], r["l2_s"]) or left <= 0:
        return None
    return r["main_s"] / left


def implied_flat_eff(c: Case, kernel_us: float = 9.293007) -> Optional[float]:
    """The flat a100_match efficiency this case alone would need (MMA peak at its model clock)."""
    ideal = 2.0 * c.m * c.n * c.k / (A100.peak_flops_boost * c.clock_model_ghz / A100.boost_ghz)
    left = c.measured_s - kernel_us * US
    return ideal / left if left > 0 else None


def _spread(xs: Iterable[Optional[float]]) -> Dict[str, float]:
    v = sorted(x for x in xs if x)
    if not v:
        return {"n": 0}
    mu = statistics.fmean(v)
    return {"n": len(v), "median": round(statistics.median(v), 4), "min": round(v[0], 4), "max": round(v[-1], 4),
            "cv": round(statistics.pstdev(v) / mu, 4)}


def measure_stall(cases: Sequence[Case], p: Params) -> Tuple[float, List[Dict[str, Any]]]:
    """Per-warp stall cycles per k16 step from Nsight Compute on fit-set GEMMs that ran one warp per
    SM sub-partition: tensor-pipe utilisation over the CTA's main loop = hmma-active share / main-loop
    share of the CTA's cycles; stall = b (1 / util - 1)."""
    rows = []
    for c in cases:
        if c.set != "fit" or not c.ncu:
            continue
        tile, sk, _extra = c.oracle()
        r = gemm_time(c.m, c.n, c.k, tile, c.ncu["clock_ghz"], split_k=sk, p=replace(p, stall_cycles=0.0))
        if min(r["ctas_per_sm"], r["sm_rounds"]) * tile.warps / SMSP_PER_SM != 1:
            continue
        util = c.ncu["hmma_pct_active"] / 100.0 / (r["main_s"] / (r["main_s"] + r["edge_s"]))
        b = tile.warp_mma_cycles(A100.mma_fma_per_clk_per_sm / SMSP_PER_SM)
        rows.append({"id": c.id, "tile": tile.label, "warp_tile": list(tile.warp_tile), "b_cycles": b,
                     "hmma_active": round(c.ncu["hmma_pct_active"] / 100.0, 4), "mainloop_util": round(util, 4),
                     "stall_cycles": round(b * (1.0 / util - 1.0), 1)})
    return statistics.median(r["stall_cycles"] for r in rows), rows


def run(root: Path = ROOT) -> Dict[str, Any]:
    cases, prim = load_cases(root)
    fit = [c for c in cases if c.set == "fit"]
    held = [c for c in cases if c.set == "heldout"]
    base0 = Params(fixed_us=round(prim["launch_overhead_ncu_us"], 3),
                   aux_kernel_us=round(statistics.median(prim["memset_us"]), 3))
    stall, stall_rows = measure_stall(cases, base0)
    base = replace(base0, stall_cycles=round(stall, 1))
    res: Dict[str, Any] = {"variants": {}}

    def summarise(clock: str, tile_mode: str, p: Params) -> Dict[str, Any]:
        pr = {c.id: predict(c, clock, tile_mode, p) for c in cases}
        return {"params": {"eta": round(p.eta, 4), "fixed_us": round(p.fixed_us, 3),
                           "aux_kernel_us": p.aux_kernel_us},
                "fit": err_summary([(pr[c.id]["time_s"], c.measured_s) for c in fit]),
                "heldout": err_summary([(pr[c.id]["time_s"], c.measured_s) for c in held]),
                "_pred": pr}

    current = {"params": {"compute_efficiency": 0.860496, "kernel_us": 9.293007, "clock": "model (two-state)"},
               "fit": err_summary([(c.current_pred_s, c.measured_s) for c in fit]),
               "heldout": err_summary([(c.current_pred_s, c.measured_s) for c in held])}
    res["variants"]["current_flat_0.860"] = current
    for clock in ("model", "rule", "nvml"):
        for tile_mode in ("oracle", "rule", "heuristic"):
            tag = f"{tile_mode}_tile.{clock}_clock"
            res["variants"][f"mechanism_only.{tag}"] = summarise(clock, tile_mode, base)
            e = fit_eta(fit, clock, tile_mode, base)
            res["variants"][f"mechanism_eta.{tag}"] = summarise(clock, tile_mode, replace(base, eta=e))
            e2, fx2 = fit_eta_fixed(fit, clock, tile_mode, base)
            res["variants"][f"mechanism_eta_fixed.{tag}"] = summarise(clock, tile_mode, replace(base, eta=e2, fixed_us=fx2))
            ie = {c.id: implied_eta(c, clock, tile_mode, replace(base, eta=e)) for c in fit}
            res["variants"][f"mechanism_eta.{tag}"]["implied_eta_fit_set"] = _spread(ie.values())
    e0 = fit_eta(fit, "model", "oracle", base0)
    res["variants"]["mechanism_eta_no_stall.oracle_tile.model_clock"] = summarise("model", "oracle", replace(base0, eta=e0))
    res["variants"]["mechanism_eta_no_stall.oracle_tile.model_clock"].pop("_pred")
    res["stall_measurement"] = {"value_cycles": base.stall_cycles, "cases": stall_rows,
                                "method": measure_stall.__doc__.strip()}
    res["flat_implied_efficiency_fit_set"] = _spread(implied_flat_eff(c) for c in fit)

    # tile choice: heuristic vs what cuBLAS ran
    res["tile_choice"] = {}
    for mode in ("rule", "heuristic"):
        agree = []
        for c in cases:
            o = c.oracle()
            h = res["variants"][f"mechanism_eta.{mode}_tile.model_clock"]["_pred"][c.id]
            hn, hm = (int(x) for x in h["tile"].split("_")[0].split("x"))
            agree.append((o[0].tile_n * o[0].tile_m, o[1], hn * hm, h["split_k"]))
        res["tile_choice"][mode] = {"same_tile_area": sum(a[0] == a[2] for a in agree),
                                    "same_tile_area_and_split": sum(a[0] == a[2] and a[1] == a[3] for a in agree),
                                    "n": len(agree)}

    # clock-free check against Nsight Compute (8 held-out Qwen3-8B GEMMs at M = 2048)
    nc = []
    for c in cases:
        if not c.ncu:
            continue
        tile, sk, extra = c.oracle()
        r = gemm_time(c.m, c.n, c.k, tile, c.ncu["clock_ghz"], split_k=sk, p=base)
        ideal_cyc = c.m * c.n * c.k / (A100.sms * A100.mma_fma_per_clk_per_sm)
        nc.append({"id": c.id, "tile": tile.label, "split_k": sk, "ctas": r["ctas"], "ctas_per_sm": r["ctas_per_sm"],
                   "waves_model": r["ctas"] / (A100.sms * r["ctas_per_sm"]), "waves_ncu": c.ncu["waves_ncu"],
                   "sm_active_ncu": round(c.ncu["sm_active"], 4),
                   "sm_active_model": round(r["ctas"] / (A100.sms * r["sm_rounds"]), 4),
                   "eff_at_running_clock_ncu": round(ideal_cyc / c.ncu["cycles_elapsed_per_sm"], 4),
                   "mechanism_eff_model": round(r["mechanism_eff"], 4),
                   "hmma_pipe_active_ncu": round(c.ncu["hmma_pct_active"] / 100.0, 4),
                   "mainloop_share_model": round(r["main_s"] / (r["main_s"] + r["edge_s"]), 4),
                   "implied_eta_ncu": round(ideal_cyc / c.ncu["cycles_elapsed_per_sm"] / r["mechanism_eff"], 4),
                   "clock_ncu_ghz": round(c.ncu["clock_ghz"], 4),
                   # SM cycles the kernel takes (ncu) over its traced time in the timing loop: the clock it ran at there
                   "clock_in_timing_loop_ghz": round(c.ncu["cycles_elapsed_per_sm"] / 1e9 / sum(
                       kk["time_per_call_s"] for kk in c.traced if kk.get("kclass") == "gemm"
                       and "splitKreduce" not in kk["name"]), 4),
                   "clock_model_ghz": c.clock_model_ghz, "clock_nvml_after_ghz": c.clock_nvml_ghz})
    res["ncu_check"] = nc

    # transfer, no refit: the GEMM's eta on the other cuBLAS implementations' tensor-core kernels
    eta_gemm = res["variants"]["mechanism_eta.oracle_tile.rule_clock"]["params"]["eta"]
    res["transfer"] = {}
    for impl in ("cublas_skinny", "cublas_bmm"):
        cs, _ = load_cases(root, impl)
        cs = [c for c in cs if c.oracle() is not None and c.m >= 64]
        pr = {c.id: predict(c, "rule", "oracle", replace(base, eta=eta_gemm)) for c in cs}
        res["transfer"][impl] = {
            "cases": "M >= 64 (compute-relevant regime), tensor-core kernels whose tile parses from the trace",
            "eta": eta_gemm,
            "mechanism": {s_: err_summary([(pr[c.id]["time_s"], c.measured_s) for c in cs if c.set == s_])
                          for s_ in ("fit", "heldout")},
            "current_stack_model": {s_: err_summary([(c.current_pred_s, c.measured_s) for c in cs if c.set == s_])
                                    for s_ in ("fit", "heldout")},
            "per_case": [{"id": c.id, "set": c.set, "m": c.m, "n": c.n, "k": c.k, "batch": c.batch,
                          "tile": pr[c.id]["tile"], "split_k": pr[c.id]["split_k"],
                          "measured_us": round(c.measured_s / US, 2), "pred_us": round(pr[c.id]["time_s"] / US, 2),
                          "pred_current_us": round(c.current_pred_s / US, 2),
                          "bound": max(("compute_s", "dram_s", "l2_s"), key=lambda t: pr[c.id][t])} for c in cs]}

    res["per_case"] = []
    vbest = res["variants"]["mechanism_eta.rule_tile.rule_clock"]["_pred"]
    vor = res["variants"]["mechanism_eta.oracle_tile.model_clock"]["_pred"]
    vnv = res["variants"]["mechanism_eta.oracle_tile.nvml_clock"]["_pred"]
    v0 = res["variants"]["mechanism_only.rule_tile.rule_clock"]["_pred"]
    for c in cases:
        o = c.oracle()
        res["per_case"].append({
            "id": c.id, "set": c.set, "m": c.m, "n": c.n, "k": c.k, "measured_us": round(c.measured_s / US, 2),
            "clock_model_ghz": c.clock_model_ghz, "clock_nvml_ghz": c.clock_nvml_ghz,
            "cublas_tile": o[0].label, "cublas_split_k": o[1], "rule_tile": vbest[c.id]["tile"],
            "rule_split_k": vbest[c.id]["split_k"], "rule_clock_ghz": vbest[c.id]["clock_ghz"], "ctas": vbest[c.id]["ctas"], "waves": vbest[c.id]["waves"],
            "quantization_eff": round(vbest[c.id]["quantization_eff"], 4),
            "pred_current_us": round(c.current_pred_s / US, 2),
            "pred_mechanism_only_us": round(v0[c.id]["time_s"] / US, 2),
            "pred_rule_tile_rule_clock_eta_us": round(vbest[c.id]["time_s"] / US, 2),
            "pred_oracle_eta_us": round(vor[c.id]["time_s"] / US, 2),
            "pred_oracle_eta_nvml_clock_us": round(vnv[c.id]["time_s"] / US, 2)})
    for v in res["variants"].values():
        v.pop("_pred", None)
    res["primitives"] = {k: (round(v, 3) if isinstance(v, float) else None) for k, v in prim.items() if k != "memset_us"}
    res["primitives"]["memset_us_median_fit"] = base.aux_kernel_us
    res["primitives"]["memset_n"] = len(prim["memset_us"])
    res["gpu"] = asdict(A100)
    res["candidates"] = [t.label for t in CANDIDATES]
    res["schema"] = "noblewoods.derivation/gemm_tiling/v1"
    res["provenance"] = {"generator": "python -m noblewoods.derivations.gemm_tiling",
                         "inputs": {v: _sha256(root / v) for v in INPUTS.values()},
                         "target": "measured.kernel_time_s.median (trace kernel time per call), as a100_match",
                         "split": "a100_match split.json (fit / heldout), cases the a100_match model maps to cublas_gemm"}
    return res


def main() -> None:
    res = run()
    out = ROOT / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, sort_keys=False) + "\n")
    for name, v in res["variants"].items():
        print(f"{name:52s} {v['params']}  fit {v['fit'].get('median_abs_err')}/{v['fit'].get('p90_abs_err')} "
              f"held {v['heldout'].get('median_abs_err')}/{v['heldout'].get('p90_abs_err')} "
              f"bias {v['fit'].get('bias')}/{v['heldout'].get('bias')} "
              f"{v.get('implied_eta_fit_set', '')}")
    print("flat implied eff", res["flat_implied_efficiency_fit_set"])
    print("tile choice", res["tile_choice"])
    for k_, v_ in res["transfer"].items():
        print("transfer", k_, v_["mechanism"], "current", v_["current_stack_model"])
    for r in res["ncu_check"]:
        print(r)
    print(res["primitives"])


if __name__ == "__main__":
    main()
