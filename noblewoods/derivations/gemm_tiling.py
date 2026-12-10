"""Analytic GEMM tiling, occupancy and per-CTA pipeline timing."""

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
    pro = gpu.mem_latency_cycles + stage / per_sm_l2
    out = tile.tile_n * tile.tile_m * (p.out_bytes + (2.0 * p.partial_bytes if split_k > 1 else 0.0))
    epi = out / per_sm_l2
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
