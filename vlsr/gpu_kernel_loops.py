"""GPU kernels priced by their own loops, where peak rates miss the time: FlashAttention-2, a cuBLAS product, PyTorch's fused optimizer.

A GPU description may state (hardware meta), each with a ``source``:

    attention_loops:   a list, one entry per compiled kernel shape, {pass: forward | backward, head_dim, block_m, block_n, blocks_per_sm,
                       loop_cycles, block_cycles, causal_block_cycles, sms}
    gemm_tiles:        {wave_cycles, macs_per_sm_cycle, sms}
    optimizer_launch:  {chunk_elements, tensors, chunks}

Forward attention launches one thread block per head and block_m rows, which walks the keys; backward one per head and block_n keys, which walks
the rows and recomputes the scores. A causal mask leaves out the blocks above the diagonal. Each costs steps x loop_cycles + block_cycles
(+ causal_block_cycles under a mask); blocks_per_sm of them share an SM, as their shared memory allows, and the kernel ends when the last SM does.
The published speeds behind the constants hold the softmax, so the loop is the kernel's whole compute time.
A product is cut into whole tiles, one per SM, in waves. cuBLAS's own choice of tile is not public: the largest tile that gives at least 160 is used.
Two rules fitted the published sweeps about equally, and a blind run on a model never measured chose this one. A product of fewer than 64 rows (decode at small batch) runs another loop and is left out.
The fused optimizer packs all parameters into launches of at most ``tensors`` tensors and ``chunks`` chunks of chunk_elements.
Constants and checks: validation/gpu_model/kernel_loops.py, docs/predictions/gpu_training_kernels.md, docs/predictions/gpu_kernels_2.md."""
from __future__ import annotations

import heapq
import math
from functools import lru_cache
from typing import Any, List, Mapping, Sequence

TILES = ((256, 128), (128, 256), (128, 128), (128, 64), (64, 128), (64, 64))     # rows x columns of the A100 cuBLAS kernels' names
SMALLEST_ROWS = min(a for a, _ in TILES)     # with fewer rows cuBLAS splits K over the SMs or calls a GEMV: another loop, not this one
MIN_TILES = 160     # with wave_cycles 3,000 and 0.96 of peak a tile: LLMCompass's sweeps, then a blind run (docs/results/a100_training_blind2.md)
ATTENTION_FIELDS = ("head_dim", "block_m", "block_n", "blocks_per_sm", "loop_cycles", "block_cycles", "causal_block_cycles", "sms", "source")
GEMM_FIELDS = ("wave_cycles", "macs_per_sm_cycle", "sms", "source")
OPTIMIZER_FIELDS = ("chunk_elements", "tensors", "chunks", "source")
MAY_BE_ZERO = ("wave_cycles", "block_cycles", "causal_block_cycles")


def check(name: str, spec: Mapping[str, Any], fields) -> None:
    if set(spec) != set(fields):
        raise ValueError(f"hardware.meta.{name}: give exactly {sorted(fields)}")
    for key in fields[:-1]:
        if isinstance(spec[key], bool) or not isinstance(spec[key], (int, float)) or spec[key] < 0 or (key not in MAY_BE_ZERO and not spec[key]):
            raise ValueError(f"hardware.meta.{name}.{key}: expected a positive number")


def attention_specs(entries: Sequence[Mapping[str, Any]]) -> dict:
    """(pass, head width) -> its entry, checked."""
    out = {}
    for entry in entries:
        key = entry.get("pass"), entry.get("head_dim")
        if key[0] not in ("forward", "backward") or key in out:
            raise ValueError("hardware.meta.attention_loops: each entry needs pass forward or backward, once per head_dim")
        check("attention_loops", {k: v for k, v in entry.items() if k != "pass"}, ATTENTION_FIELDS)
        out[key] = entry
    return out


def last_finish(blocks: Sequence[float], sms: int, per_sm: int = 1) -> float:
    """When the last thread block ends. They start in order, each where a slot frees first; those on one SM share it equally."""
    if per_sm == 1:
        free = [0.0] * sms
        for cycles in blocks:
            heapq.heapreplace(free, free[0] + cycles)
        return max(free)
    now, served, running, version = [0.0] * sms, [0.0] * sms, [[] for _ in range(sms)], [0] * sms     # served: cycles each block there has had
    waiting, events, end = iter(blocks), [], 0.0

    def schedule(i):
        version[i] += 1
        if running[i]:
            heapq.heappush(events, (now[i] + (running[i][0] - served[i]) * len(running[i]), i, version[i]))
    for _ in range(per_sm):
        for i in range(sms):
            cycles = next(waiting, None)
            if cycles is not None:
                heapq.heappush(running[i], cycles)
    for i in range(sms):
        schedule(i)
    while events:
        t, i, v = heapq.heappop(events)
        if v != version[i]:
            continue
        served[i] = heapq.heappop(running[i])
        now[i] = end = t
        cycles = next(waiting, None)
        if cycles is not None:
            heapq.heappush(running[i], served[i] + cycles)
        schedule(i)
    return end


@lru_cache(maxsize=256)
def attention_makespan(heads: int, length: int, block_m: int, block_n: int, loop_cycles: float, block_cycles: float, sms: int, causal: bool,
                       forward: bool = False, blocks_per_sm: int = 1, causal_block_cycles: float = 0.0) -> float:
    """Cycles until the last SM finishes. Blocks start in launch order: a head's rows (forward) or columns (backward), then the next head's."""
    rows, columns = math.ceil(length / block_m), math.ceil(length / block_n)
    if forward:
        steps = [min(columns, math.ceil((i + 1) * block_m / block_n)) if causal else columns for i in range(rows)]
    else:
        steps = [max(1, rows - j * block_n // block_m) if causal else rows for j in range(columns)]
    fixed = block_cycles + (causal_block_cycles if causal else 0.0)
    return last_finish([n * loop_cycles + fixed for n in steps] * int(heads), int(sms), int(blocks_per_sm))


def optimizer_launches(elements: Sequence[float], chunk_elements: int, tensors: int, chunks: int) -> List[int]:
    """Kernels begun while packing each parameter tensor, in order (PyTorch, MultiTensorApply.cuh). They sum to the kernels launched."""
    out, held_tensors, held_chunks = [], 0, 0
    for n in elements:
        begun, left, inside = 0, math.ceil(n / chunk_elements), False
        while left > 0:
            if not held_chunks or held_chunks == chunks or (not inside and held_tensors == tensors):
                begun, held_tensors, held_chunks, inside = begun + 1, 0, 0, False
            if not inside:
                held_tensors, inside = held_tensors + 1, True
            take = min(left, chunks - held_chunks)
            held_chunks, left = held_chunks + take, left - take
        out.append(begun)
    return out


def gemm_cycles(count: float, m: float, n: float, k: float, wave_cycles: float, sms: int, macs_per_sm_cycle: float = 1024) -> float:
    """Cycles of ``count`` m x n x k products at the tile's full rate, plus wave_cycles for every wave. The tile is the largest no wider than the
    product that still cuts it into MIN_TILES, else the smallest."""
    fits = [(a, b) for a, b in TILES if (a <= m or a == SMALLEST_ROWS) and (b <= n or b == SMALLEST_ROWS)]
    tiles = {(a, b): math.ceil(m / a) * math.ceil(n / b) for a, b in fits}
    enough = [t for t in fits if tiles[t] >= MIN_TILES] or [min(fits, key=lambda t: t[0] * t[1])]
    area = max(a * b for a, b in enough)
    return min(math.ceil(count * tiles[t] / sms) * (area * k / macs_per_sm_cycle + wave_cycles) for t in enough if t[0] * t[1] == area)
