from dataclasses import replace

import pytest
from test_evaluate_helpers import gemm

from noblewoods.mappers import timeloop
from noblewoods.mappers.base import EvaluationError
from noblewoods.mappers.builtin import AnalyticMapper
from noblewoods.run import load_hw


def test_trainium2_tensor_engine_partial_sum_width():
    hw = load_hw("aws_trainium2")
    engine = hw.unit("tensor_engine")
    # Both FP8 input formats run on the Tensor Engine, which accumulates internally in FP32.
    supported = ("fp8_e4m3", "fp8_e5m2", "bf16", "fp16", "tf32", "fp32")
    assert engine.accumulator_fmt == dict.fromkeys(supported, "fp32")
    assert set(engine.macs_per_pe_per_cycle) == set(supported)
    assert all(timeloop.partial_sum_bits(engine, fmt, 16, None) == 32 for fmt in engine.accumulator_fmt)
    # TensorE takes no INT8 inputs, so no accumulator width is stated for it.
    with pytest.raises(EvaluationError, match="int8"):
        timeloop.partial_sum_bits(engine, "int8", 16, None)

    hbm = next(level for level in hw.memory if level.name == "hbm")
    mapper = AnalyticMapper()
    single = gemm("single", m=16, n=32, k=128)
    homes = {access.tensor.name: hbm for access in single.accesses}
    final = mapper.map(single, engine, hw, homes).accesses["hbm"]["single.y"]
    assert (final.read_bytes, final.write_bytes) == (0, 2 * single.m * single.n)

    folded = gemm("folded", m=16, n=32, k=256)
    homes = {access.tensor.name: hbm for access in folded.accesses}
    # Partial sums never stay in the output-only SBUF or HBM tiers.
    installed = next(level for level in hw.memory if level.name == "psum")
    assert installed.holds == ("psum",) and installed.bandwidth_bytes_per_s is None
    no_psum = replace(hw, memory=[level for level in hw.memory if level.name != "psum"])
    with pytest.raises(EvaluationError, match="no memory level .* may hold 'psum' operands"):
        mapper.map(folded, engine, no_psum, homes)

    # The installed PSUM array service rate is unpublished. Give the PSUM tier a
    # test-only rate so the mapper can expose the byte effect of accumulator precision.
    psum = replace(hbm, name="psum", kind="sram", scope="per_unit", holds=("psum",), staged_through=())
    with_psum = replace(hw, memory=[psum if level.name == "psum" else level for level in hw.memory])
    narrow = replace(engine, accumulator_fmt={**engine.accumulator_fmt, "bf16": "bf16"})
    wide_traffic = mapper.map(folded, engine, with_psum, homes).accesses
    narrow_traffic = mapper.map(folded, narrow, with_psum, homes).accesses
    wide = wide_traffic["psum"]["folded.y"]
    narrow_sum = narrow_traffic["psum"]["folded.y"]
    assert (wide.read_bytes, wide.write_bytes) == (4 * folded.m * folded.n,) * 2
    assert (narrow_sum.read_bytes, narrow_sum.write_bytes) == (2 * folded.m * folded.n,) * 2
    assert wide_traffic["hbm"]["folded.y"] == narrow_traffic["hbm"]["folded.y"]


def test_trainium2_timeloop_rejects_partial_sums_at_hbm(monkeypatch):
    hw = load_hw("aws_trainium2")
    engine = hw.unit("tensor_engine")
    hbm = next(level for level in hw.memory if level.name == "hbm")
    op = gemm("folded", m=128, n=128, k=256)
    homes = {access.tensor.name: hbm for access in op.accesses}
    # Exercise traffic accounting with fixture counts. The installed preset's HBM
    # energy and effective bandwidth stay uncharacterized.
    output = {"Scalar updates (per-instance)": op.m * op.n}
    stats = {"summary": {"Cycles": 8}, "levels": {"home": {"level": {}, "ds": {"Z": output}}}}
    monkeypatch.setattr(timeloop, "_eff_bandwidth", lambda hw, level: 1.0)
    monkeypatch.setattr(timeloop, "_energy_pj_per_bit", lambda hw, level: 1.0)
    monkeypatch.setattr(timeloop, "run_cached", lambda spec, opts: (stats, {}, "fixture"))
    monkeypatch.setattr(timeloop, "timeloop_version", lambda: "fixture")

    mapper = timeloop.TimeloopMapper()
    final = mapper.map(op, engine, hw, homes).accesses["hbm"]["folded.y"]
    assert (final.read_bytes, final.write_bytes) == (0, 2 * op.m * op.n)

    output["Scalar updates (per-instance)"] *= 2
    with pytest.raises(EvaluationError, match="Timeloop placed partial sums at 'hbm'"):
        mapper.map(op, engine, hw, homes)

    # HBM is staged through SBUF, which passes final outputs but holds no partial sums.
    spec = timeloop.build_timeloop_inputs(op, engine, hw, homes, mapper.opts)
    assert spec.output_only == ("sbuf",)
    output["Scalar updates (per-instance)"] = op.m * op.n
    stats["levels"]["sbuf"] = {"level": {}, "ds": {"Z": {"Scalar updates (per-instance)": op.m * op.n,
                                                       "Scalar reads (per-instance)": op.m * op.n}}}
    staged = mapper.map(op, engine, hw, homes).accesses["sbuf"]["folded.y"]
    assert (staged.read_bytes, staged.write_bytes) == (2 * op.m * op.n,) * 2
    stats["levels"]["sbuf"]["ds"]["Z"]["Scalar fills (per-instance)"] = op.m * op.n
    with pytest.raises(EvaluationError, match="Timeloop placed partial sums at 'sbuf'"):
        mapper.map(op, engine, hw, homes)
