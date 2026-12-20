"""Opt-in split-K in the tensor-core mapper (mappers.builtin._tensor_core, ComputeUnit.split_k)."""
from types import SimpleNamespace as NS
import pytest
from noblewoods.mappers.builtin import AnalyticMapper as BuiltinMapper


def _unit(split):
    return NS(shape=(128, 256, 16), macs_per_pe_per_cycle={"bf16": 32}, count=160, split_k=split)


def test_split_k_spreads_a_gemv_over_idle_units():
    op = NS(m=1, n=256, k=8192, count=1, compute_fmt="bf16")
    off = BuiltinMapper._tensor_core(op, _unit(False))
    on = BuiltinMapper._tensor_core(op, _unit(True))
    assert off == pytest.approx(512 * 128)                 # one SM, 512 K steps x 128 cycles (the 34 us artifact)
    assert on == pytest.approx(math_ceil(512 / 160) * 128)  # K split over 160 SMs
    big = NS(m=4096, n=4096, k=4096, count=1, compute_fmt="bf16")   # enough output tiles: unchanged
    assert BuiltinMapper._tensor_core(big, _unit(True)) == BuiltinMapper._tensor_core(big, _unit(False))


def math_ceil(x):
    import math
    return math.ceil(x)
