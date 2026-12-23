"""Decode attention on a GPU whose FlashAttention kernel cannot fill HBM in its last wave.

A GPU description may declare its FlashAttention-2 decode tiling (hardware meta ``decode_attention_tiling``):

    decode_attention_tiling:
      block_m: 64                  # query rows per CTA (kBlockM)
      block_n: 64                  # keys per main-loop block at this head size (kBlockN)
      split_slots_per_sm: 2        # CTA slots per SM the split heuristic assumes (vLLM flash_api.cpp: num_sm * 2)
      split_threshold: 0.8         # one split once batch x heads x m-blocks >= threshold x slots
      split_efficiency: 0.85       # smallest split count within this share of the best wave efficiency
      max_splits: 128
      block_loop_cycles: 3440      # SM cycles one CTA spends per key block (padded MMA + softmax + latency)
      sms: 108
      smem_per_sm_bytes: 167936    # largest shared-memory carveout per SM
      kv_level: hbm
      source: ...

The decode attention of one layer (GQA swapped: q rows = query heads per KV head) runs as
CTAs = batch x KV heads x ceil(q rows / block_m) x splits; the SM holds as many CTAs as its shared memory allows
((block_m + 2 block_n) x head_dim x element bytes each). Full waves stream KV at the level's rate R; the last wave's
n CTAs each stream at most r = 2 block_n head_dim B / (block_loop_cycles / f), so when n r < R the last wave's bytes
take longer: extra = B_last (1 / (n r) - 1 / R). Derivation and calibration: docs/predictions/a100_batch_gap.md.

A prompt's attention (prefill) runs the same kernel with one CTA per SM, so it takes at least blocks x block_loop_cycles over the SMs
(docs/predictions/gpu_timing_power.md).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional

FIELDS = ("block_m", "block_n", "split_slots_per_sm", "split_threshold", "split_efficiency", "max_splits",
          "block_loop_cycles", "sms", "smem_per_sm_bytes", "kv_level", "source")


def check(spec: Mapping[str, Any]) -> None:
    if set(spec) - {"prompt"} != set(FIELDS):
        raise ValueError(f"hardware.meta.decode_attention_tiling: give exactly {sorted(FIELDS)}")
    for name in FIELDS[:9]:
        if not isinstance(spec[name], (int, float)) or isinstance(spec[name], bool) or not spec[name] > 0:
            raise ValueError(f"hardware.meta.decode_attention_tiling.{name}: expected a positive number")


def num_splits(rows: int, slots: float, n_blocks: int, threshold: float, efficiency: float, max_splits: int) -> int:
    """FlashAttention-2's num_splits_heuristic (vllm-project/flash-attention csrc/flash_attn/flash_api.cpp)."""
    if rows >= threshold * slots:
        return 1
    limit = int(min(max_splits, slots, n_blocks))

    def eligible(s):   # is_split_eligible: a split count that changes the blocks per split
        return s == 1 or math.ceil(n_blocks / s) != math.ceil(n_blocks / (s - 1))

    effs = []
    for s in range(1, limit + 1):
        waves = rows * s / slots
        effs.append(waves / math.ceil(waves) if eligible(s) else 0.0)
    best = max(effs, default=0.0)
    for s, eff in enumerate(effs, start=1):
        if eligible(s) and eff >= efficiency * best:
            return s
    return 1


def prompt_blocks(*, rows: float, q_rows: float, keys: float, head_dim: float, flops: float, block_m: int, block_n: int) -> float:
    """block_m x block_n blocks a prompt's attention runs through: a causal mask skips the blocks above the diagonal and keeps whole the ones
    on it. ``flops`` is the QK^T product's, two per unmasked score and head element."""
    m_blocks, n_blocks = math.ceil(q_rows / block_m), math.ceil(keys / block_n)
    kept = min(1.0, flops / (2.0 * rows * q_rows * keys * head_dim))
    return rows * min(m_blocks * n_blocks, m_blocks * n_blocks * kept + (m_blocks / 2 if kept < 1 else 0))


def last_wave_extra_s(spec: Mapping[str, Any], *, rows: int, q_rows: int, seqlen_k: int, head_dim: int,
                      elem_bytes: float, kv_bytes: float, sms: int, smem_per_sm: float, clock_hz: float,
                      level_rate: float) -> Optional[dict]:
    """Extra seconds of one layer's decode attention from an under-filled last wave (None: no extra).
    rows = batch x KV heads; kv_bytes = the layer's K and V bytes read."""
    bm, bn = int(spec["block_m"]), int(spec["block_n"])
    m_blocks = math.ceil(q_rows / bm)
    n_blocks = math.ceil(seqlen_k / bn)
    slots_h = sms * float(spec["split_slots_per_sm"])
    splits = num_splits(rows * m_blocks, slots_h, n_blocks, float(spec["split_threshold"]),
                        float(spec["split_efficiency"]), int(spec["max_splits"]))
    ctas = rows * m_blocks * splits
    smem_per_cta = (bm + 2 * bn) * head_dim * elem_bytes
    per_sm = max(1, int(smem_per_sm // smem_per_cta))
    slots = sms * per_sm
    n_last = ctas % slots
    out = {"splits": splits, "ctas": ctas, "ctas_per_sm": per_sm, "last_wave_ctas": n_last, "extra_s": 0.0}
    if n_last == 0:
        return out
    r_cta = 2 * bn * head_dim * elem_bytes / (float(spec["block_loop_cycles"]) / clock_hz)
    out["cta_rate"] = r_cta
    if n_last * r_cta >= level_rate:
        return out
    b_last = kv_bytes / ctas * n_last
    out["extra_s"] = b_last * (1.0 / (n_last * r_cta) - 1.0 / level_rate)
    return out
