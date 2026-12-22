"""FlashAttention-2 decode last wave (vlsr/gpu_decode_attention.py), against hand derivations.

docs/predictions/a100_batch_gap.md: Qwen3.5-2B attention layer (2 KV heads, 4 query heads per KV head, head 256,
bf16 KV) on an A100 (108 SMs, 164 KiB shared memory per SM) with vLLM's heuristic (2 slots per SM, threshold 0.8).
* batch 128: 256 rows >= 0.8 x 216 -> 1 split; a CTA's tiles (64 + 2 x 64) x 256 x 2 B = 96 KiB -> 1 per SM;
  256 CTAs = 2 waves of 108 + 40. Per CTA 8,192 x 256 x 2 x 2 B = 8.39 MB at 8k context.
  Per-CTA rate 2 x 64 x 256 x 2 B / (3,440 / 1.41 GHz) = 26.86 GB/s; the last wave 40 x 26.86 GB/s = 1.074 TB/s
  < 1.748 TB/s, so extra = 40 x 8.39 MB x (1 / 1.074 TB/s - 1 / 1.748 TB/s) = 120.3 us per layer.
* batch 32: 64 rows; split counts 1..min(128, 216, 128 blocks): wave efficiencies 64 s / 216 / ceil(...);
  s = 3 gives 192 / 216 = 0.889, the best is s = 10 (640 / 648 = 0.988 within 3 waves), 0.85 x 0.988 = 0.840,
  so s = 3; 192 CTAs = 108 + 84, and 84 x 26.86 GB/s = 2.26 TB/s > 1.748: no extra.
"""
import pytest

from vlsr.gpu_decode_attention import last_wave_extra_s, num_splits

SPEC = dict(block_m=64, block_n=64, split_slots_per_sm=2, split_threshold=0.8, split_efficiency=0.85,
            max_splits=128, block_loop_cycles=3440)
A100 = dict(q_rows=4, head_dim=256, elem_bytes=2.0, sms=108, smem_per_sm=167936, clock_hz=1.41e9,
            level_rate=2.039e12 * 0.857296)


def test_batch_128_last_wave():
    ctx, b = 8192, 128
    r = last_wave_extra_s(SPEC, rows=2 * b, seqlen_k=ctx, kv_bytes=2 * 256 * 2 * ctx * 2 * b, **A100)
    assert (r["splits"], r["ctas"], r["ctas_per_sm"], r["last_wave_ctas"]) == (1, 256, 1, 40)
    rate = 2 * 64 * 256 * 2 / (3440 / 1.41e9)
    assert r["cta_rate"] == pytest.approx(rate)
    b_last = 40 * ctx * 256 * 2 * 2
    assert r["extra_s"] == pytest.approx(b_last * (1 / (40 * rate) - 1 / (2.039e12 * 0.857296)), rel=1e-12)
    assert r["extra_s"] == pytest.approx(120.3e-6, rel=2e-3)


def test_batch_32_splits_and_no_extra():
    assert num_splits(64, 216, 128, 0.8, 0.85, 128) == 3
    r = last_wave_extra_s(SPEC, rows=64, seqlen_k=8192, kv_bytes=2 * 256 * 2 * 8192 * 2 * 32, **A100)
    assert (r["splits"], r["ctas"], r["last_wave_ctas"], r["extra_s"]) == (3, 192, 84, 0.0)
