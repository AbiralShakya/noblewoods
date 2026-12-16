from dataclasses import replace

from noblewoods.mappers.timeloop import partial_sum_bits
from noblewoods.run import load_hw


def test_mi300x_matrix_partial_sum_formats():
    unit = load_hw("amd_mi300x").unit("cu_matrix")
    expected = {
        "bf16": "fp32",
        "fp16": "fp32",
        "fp32": "fp32",
        "fp8_e4m3": "fp32",
        "fp8_e5m2": "fp32",
        "tf32": "fp32",
        "int8": "int32",
    }
    assert unit.accumulator_fmt == expected
    assert set(expected) <= unit.macs_per_pe_per_cycle.keys()
    for compute_fmt in expected:
        assert partial_sum_bits(unit, compute_fmt, out_bits=16, option=None) == 32

    narrower = replace(unit, accumulator_fmt={**unit.accumulator_fmt, "bf16": "bf16"})
    assert partial_sum_bits(narrower, "bf16", out_bits=16, option=None) == 16
