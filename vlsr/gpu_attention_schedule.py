"""A GPU attention kernel as a schedule of one processor's units (opt-in: hardware meta ``attention_schedule``).

The default model of a fused kernel adds its units' times. FlashAttention-3 and 4 exist to overlap them. Here the kernel's tile loop is played out: warpgroups take turns on
the tensor cores in the order the published kernels enforce, each step starts when its inputs and its unit are free, and the steady time of a block of scores is read off the
schedule. Units: tensor cores, exponentials, single-precision lanes, shared memory (operand reads).

``accumulator``
    registers       (A100, H100) tensor cores and exponentials take turns. FlashAttention-4, section 2.2: Hopper MMAs write to registers and block on register writeback.
    tensor_memory   (B200) every unit may overlap, up to the dependences of the loop.
``loop``
    pingpong        FlashAttention-3: a warpgroup's turn is Q K^T of block j, then P V of block j - 1; its softmax runs while others hold the tensor cores.
    in_order        FlashAttention-2: a thread block runs Q K^T, softmax, P V. Overlap comes only from the other thread blocks on its processor.
    two_tiles       FlashAttention-4: two query tiles; Q K^T, softmax, P V of one tile run in order; the two exponential sections do not overlap.

Every constant carries a source. ``row_cycles`` (starting and finishing a thread block) is the only fitted one. Derivation, scores and misses: docs/results/gpu_attention_schedule.md."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Sequence, Tuple

UNITS = ("tensor", "exponential", "fp32", "smem")
FIELDS = ("sms", "tensor_macs_per_clock", "tensor_efficiency", "exponentials_per_clock", "fp32_per_clock", "minmax_per_clock", "smem_bytes_per_clock", "tmem_bytes_per_clock",
          "accumulator", "order", "row_cycles", "kernels", "source")
KERNEL_FIELDS = ("pass", "head_dim", "mask", "loop", "block_m", "block_n", "slots", "emulated_exponentials")
EMULATED_OPS = 6.0        # per software exponential: max 1, packed add and two subtracts 1.5, three packed multiply-adds 1.5, shift 1, integer add 1 (flash_attn/cute/utils.py ex2_emulation_2)


def check(spec: Mapping[str, Any]) -> None:
    name = "hardware.meta.attention_schedule"
    optional = {"tmem_bytes_per_clock"} if spec.get("accumulator") == "registers" else set()          # no tensor memory before Blackwell
    if set(spec) | optional != set(FIELDS):
        raise ValueError(f"{name}: give exactly {', '.join(FIELDS)}")
    if spec["accumulator"] not in ("registers", "tensor_memory") or spec["order"] not in ("launch", "longest_first"):
        raise ValueError(f"{name}: accumulator is registers or tensor_memory, order is launch or longest_first")
    for key in FIELDS[:8]:
        if key in optional:
            continue
        if isinstance(spec[key], bool) or not isinstance(spec[key], (int, float)) or not spec[key] > 0:
            raise ValueError(f"{name}.{key}: expected a positive number")
    if not spec["tensor_efficiency"] <= 1 or isinstance(spec["row_cycles"], bool) or not spec["row_cycles"] >= 0:
        raise ValueError(f"{name}: tensor_efficiency is at most 1 and row_cycles at least 0")
    seen = set()
    for k in spec["kernels"]:
        key = k.get("pass"), k.get("head_dim"), k.get("mask")
        if set(k) != set(KERNEL_FIELDS) or key in seen or k["pass"] not in ("forward", "backward") or k["mask"] not in ("causal", "none"):
            raise ValueError(f"{name}.kernels: each gives {', '.join(KERNEL_FIELDS)}, once per pass, head_dim and mask")
        if k["loop"] not in ("pingpong", "in_order", "two_tiles", "backward_two_cta") or (k["pass"] == "backward") != (k["loop"] == "backward_two_cta"):
            raise ValueError(f"{name}.kernels.loop: pingpong, in_order or two_tiles forward, backward_two_cta backward")
        seen.add(key)


class _Units:
    """When each unit is free, and how long it has worked."""

    def __init__(self, exclusive: bool):
        self.free = dict.fromkeys(UNITS, 0.0)
        self.busy = dict.fromkeys(UNITS, 0.0)
        self.exclusive = exclusive          # exponentials and tensor cores take turns

    def run(self, ready: float, work: Mapping[str, float]) -> float:
        """One step that needs ``work`` cycles of some units together. Tensor cores and exponentials serve one step at a time (the kernels' barriers enforce it). The
        single-precision lanes and shared memory interleave warps instruction by instruction, so they are never queued for; their total work bounds the loop (_steady)."""
        self.busy["fp32"] += work.get("fp32", 0.0)
        self.busy["smem"] += work.get("smem", 0.0)
        held = [u for u in ("tensor", "exponential") if work.get(u, 0.0) > 0]
        wait = set(held) | ({"tensor", "exponential"} if self.exclusive and {"tensor", "exponential"} & set(held) else set())
        start = max([ready, *(self.free[u] for u in wait)])
        for u in held:
            self.free[u] = start + work[u]
            self.busy[u] += work[u]
        if self.exclusive and {"tensor", "exponential"} & set(held):
            self.free["tensor"] = self.free["exponential"] = max(self.free["tensor"], self.free["exponential"])
        return start + max([0.0, *work.values()])


def _steps(spec: Mapping[str, Any], k: Mapping[str, Any], rows: int, fp8: bool) -> Dict[str, Dict[str, float]]:
    """Cycles of each step of one block of ``rows`` x block_n scores, by unit."""
    n, d, byte = k["block_n"], k["head_dim"], 1 if fp8 else 2
    macs = spec["tensor_macs_per_clock"] * spec["tensor_efficiency"] * (2 if fp8 else 1)
    product, scores = rows * n * d / macs, rows * n
    lanes, packed = spec["fp32_per_clock"], 0.5 if spec["accumulator"] == "tensor_memory" else 1.0     # Blackwell adds and multiplies two floats an instruction (f32x2)
    soft = k["emulated_exponentials"]
    memory = spec.get("tmem_bytes_per_clock")
    return {
        # shared-memory reads: both operands of Q K^T; of P V only V, since P sits in registers or tensor memory (FlashAttention-4, equation 2)
        "qk": {"tensor": product, "smem": (rows + n) * d * byte / spec["smem_bytes_per_clock"]},
        "pv": {"tensor": product, "smem": n * d * byte / spec["smem_bytes_per_clock"]},
        "load": {"fp32": 4 * scores / memory if memory else 0.0},                                      # scores leave tensor memory as fp32
        "max": {"fp32": scores / spec["minmax_per_clock"]},
        "exp": {"exponential": scores * (1 - soft) / spec["exponentials_per_clock"], "fp32": scores * (packed + soft * EMULATED_OPS) / lanes},     # scale and subtract, then 2^x
        "sum": {"fp32": scores * packed / lanes + (byte * scores / memory if memory else 0.0)},         # and store P
        "rescale": {"fp32": 0.0 if memory else rows * d / lanes},                                      # its own warpgroup, and mostly skipped, in FlashAttention-4
    }


def _chain(units: _Units, ready: float, s: Mapping[str, Mapping[str, float]], names: Sequence[str]) -> float:
    for name in names:
        ready = units.run(ready, s[name])
    return ready


@lru_cache(maxsize=512)
def _steady(key: Tuple) -> Tuple[float, Tuple[Tuple[str, float], ...]]:
    """(cycles, busy cycles by unit) of a processor for one block of block_m x block_n scores, in the steady part of the loop."""
    spec, k, fp8 = dict(key[0]), dict(key[1]), key[2]
    units = _Units(spec["accumulator"] == "registers")
    loop, marks, rounds = k["loop"], [], 60
    if loop == "pingpong":
        groups = k["block_m"] // 64
        s = _steps(spec, k, 64, fp8)
        after = [0.0] * groups
        for _ in range(rounds):
            for g in range(groups):
                turn = units.run(after[g], s["qk"])
                values = units.run(turn, s["pv"])
                after[g] = max(_chain(units, turn, s, ("max", "exp", "sum")), 0.0)
                after[g] = units.run(max(after[g], values), s["rescale"])
            marks.append((max(after), dict(units.busy)))
        blocks = 1
    elif loop in ("in_order", "two_tiles"):
        s = _steps(spec, k, k["block_m"], fp8)
        after = [0.0] * k["slots"]
        names = ("qk", "load", "max", "exp", "sum", "pv") + (("rescale",) if loop == "in_order" else ())
        at = [0] * k["slots"]                          # steps done by each tile or thread block; none waits for another except at a unit
        while min(at) < rounds * len(names):
            g = min(range(k["slots"]), key=lambda g: (after[g], g))        # whichever is ready first goes first
            after[g] = units.run(after[g], s[names[at[g] % len(names)]])
            at[g] += 1
            if g == 0 and at[g] % len(names) == 0:
                marks.append((after[g], dict(units.busy)))
        blocks = k["slots"]
    else:
        return _backward(spec, k)
    (t0, b0), (t1, b1) = marks[rounds // 2], marks[rounds - 1]
    count = (rounds - 1 - rounds // 2) * blocks
    busy = tuple((u, (b1[u] - b0[u]) / count) for u in UNITS)
    return max((t1 - t0) / count, *(c for _, c in busy)), busy


def _freeze(spec, k, fp8):
    return tuple((f, spec.get(f)) for f in FIELDS[:9]), tuple((f, k[f]) for f in KERNEL_FIELDS), bool(fp8)


def _backward(spec: Mapping[str, Any], k: Mapping[str, Any]) -> Tuple[float, Tuple[Tuple[str, float], ...]]:
    """FlashAttention-4's backward loop with paired thread blocks (sections 3.2.2 and 3.2.3, Figure 2). Five products in this order on the tensor cores: S of block j, dK of
    j - 1, dP of j, dQ of j - 1, dV of j. Beside them, P = exp(S - log-sum) after S, and dS = P (dP - delta) after P and dP. Shared memory is the total of their Table 3."""
    m, n, d = k["block_m"], k["block_n"], k["head_dim"]
    product, scores = m * n * d / (spec["tensor_macs_per_clock"] * spec["tensor_efficiency"]), m * n
    lanes, memory = spec["fp32_per_clock"], spec["tmem_bytes_per_clock"]
    p_step = {"exponential": scores * (1 - k["emulated_exponentials"]) / spec["exponentials_per_clock"], "fp32": scores * (0.5 + k["emulated_exponentials"] * EMULATED_OPS) / lanes}
    moves_p, ds_step = {"fp32": 6 * scores / memory}, {"fp32": scores / lanes + (4 + 2 + 2) * scores / memory}         # S out, P in; dP and P out, dS in, a subtract and a multiply
    # bytes of Table 3 at M = 256 a pair, N = d = 128: operands 6 MNd, dS 1 write and 1.5 exchanged, dQ 2, in units of MN bf16 elements, scaled to this block
    smem = (6 + 1 + 1.5 + 2) * 2 * scores * (d / 128 if d > 128 else 1.0) / spec["smem_bytes_per_clock"]
    units, marks = _Units(False), []
    t = p_done = ds_done = 0.0
    for _ in range(60):
        t = s_done = units.run(max(t, p_done), {"tensor": product})
        t = units.run(max(t, ds_done), {"tensor": product})                      # dK of the last block
        p_done = units.run(units.run(s_done, p_step), moves_p)
        t = dp_done = units.run(t, {"tensor": product})
        t = units.run(max(t, ds_done), {"tensor": product})                      # dQ of the last block
        ds_done = units.run(max(p_done, dp_done), ds_step)
        t = units.run(max(t, p_done), {"tensor": product})                       # dV
        units.busy["smem"] += smem
        marks.append((t, dict(units.busy)))
    (t0, b0), (t1, b1) = marks[29], marks[59]
    busy = tuple((u, (b1[u] - b0[u]) / 30) for u in UNITS)
    return max((t1 - t0) / 30, *(c for _, c in busy)), busy


def kernel(spec: Mapping[str, Any], way: str, head_dim: int, causal: bool):
    return next((k for k in spec["kernels"] if (k["pass"], k["head_dim"], k["mask"]) == (way, head_dim, "causal" if causal else "none")), None)


def attention_cycles(spec: Mapping[str, Any], k: Mapping[str, Any], heads: int, length: int, causal: bool, fp8: bool = False) -> Dict[str, Any]:
    """Cycles until the last processor finishes ``heads`` heads of ``length`` tokens, and each unit's busy cycles on an average processor."""
    from vlsr.gpu_kernel_loops import last_finish
    block, busy = _steady(_freeze(spec, k, fp8))
    m, n = k["block_m"], k["block_n"]
    rows, columns = math.ceil(length / m), math.ceil(length / n)
    steps: List[int] = [min(columns, math.ceil(min(length, (i + 1) * m) / n)) if causal else columns for i in range(rows)] * int(heads)
    if spec["order"] == "longest_first":
        steps.sort(reverse=True)
    cycles = last_finish([s * block + spec["row_cycles"] for s in steps], int(spec["sms"]), int(k["slots"]))
    share = sum(steps) / spec["sms"]
    return {"cycles": cycles, "block_cycles": block, "blocks": sum(steps), "busy": {u: c * share for u, c in busy}, "block_busy": dict(busy)}
