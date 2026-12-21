"""B200 small-batch decode: split-K spreads small-M tensor-core ops over idle SMs (nvidia_b200 sm_tensor.split_k)."""
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from vlsr.mappers.builtin import AnalyticMapper
from vlsr.presets import resolve_hardware_path
from vlsr.spec import load_hardware

QWEN3_8B = Path(__file__).resolve().parent / "fixtures" / "hf_configs" / "qwen3_8b" / "config.json"
HBM_BYTES_PER_S = 7.7e12   # HGX B200 published HBM3E bandwidth (preset memory.hbm, S8)


def _sm_tensor():
    hw = load_hardware(resolve_hardware_path("nvidia_b200"))
    return next(u for u in hw.compute if u.name == "sm_tensor")


def _decode_projections():
    """(name, n, k) of each Qwen3-8B weight GEMV at batch 1 (m = 1)."""
    c = json.loads(QWEN3_8B.read_text())
    h, d = c["hidden_size"], c["head_dim"]
    q, kv, ff = c["num_attention_heads"] * d, c["num_key_value_heads"] * d, c["intermediate_size"]
    return [("qkv", q + 2 * kv, h), ("o", h, q), ("gate", ff, h), ("up", ff, h), ("down", h, ff)]


def test_b200_preset_enables_split_k_without_changing_the_mma_tile():
    unit = _sm_tensor()
    assert unit.split_k is True
    assert tuple(unit.shape) == (128, 256, 16) and unit.count == 148
    assert unit.macs_per_pe_per_cycle["bf16"] == 32


# Expected cycles: one 128x256x16 bf16 MMA step is 128 cycles; out_tiles = ceil(n / 256);
# splits = min(148 // out_tiles, k_steps); slowest SM runs ceil(k_steps / splits) steps.
@pytest.mark.parametrize(("name", "off", "on"), [
    ("qkv", 256 * 128, math.ceil(256 / 6) * 128),     # 24 tiles -> 6-way split
    ("o", 256 * 128, math.ceil(256 / 9) * 128),       # 16 tiles -> 9-way split
    ("gate", 256 * 128, math.ceil(256 / 3) * 128),    # 48 tiles -> 3-way split
    ("down", 768 * 128, math.ceil(768 / 9) * 128),    # 16 tiles, K = 12288 -> 9-way split
])
def test_b200_qwen3_8b_b1_decode_gemv_cycles(name, off, on):
    unit = _sm_tensor()
    n, k = next((n, k) for p, n, k in _decode_projections() if p == name)
    op = NS(m=1, n=n, k=k, count=1, compute_fmt="bf16")
    assert AnalyticMapper._tensor_core(op, replace(unit, split_k=False)) == pytest.approx(off)
    assert AnalyticMapper._tensor_core(op, unit) == pytest.approx(on)


def test_b200_b1_decode_is_bounded_by_weight_streaming_not_idle_sms():
    """B=1 decode GEMVs stream every weight once from HBM, so HBM should bound them. Without split-K,
    each output tile keeps its whole K on one SM and only 16-48 of 148 SMs run, so the tensor-core
    time is 1.35-4x above the HBM time. With split-K it is below the HBM time for every projection."""
    unit = _sm_tensor()
    clock = unit.freq_ghz * 1e9
    for name, n, k in _decode_projections():
        op = NS(m=1, n=n, k=k, count=1, compute_fmt="bf16")
        hbm_s = n * k * 2 / HBM_BYTES_PER_S
        off_s = AnalyticMapper._tensor_core(op, replace(unit, split_k=False)) / clock
        on_s = AnalyticMapper._tensor_core(op, unit) / clock
        assert off_s > 1.3 * hbm_s, name
        assert on_s < hbm_s, name


def test_b200_split_k_leaves_large_gemms_and_prefill_unchanged():
    unit = _sm_tensor()
    for op in (NS(m=4096, n=12288, k=4096, count=1, compute_fmt="bf16"),     # B=1 x 4K-token prefill FFN
               NS(m=128 * 148, n=256, k=4096, count=1, compute_fmt="bf16")):  # exactly one tile per SM
        assert AnalyticMapper._tensor_core(op, unit) == AnalyticMapper._tensor_core(op, replace(unit, split_k=False))
