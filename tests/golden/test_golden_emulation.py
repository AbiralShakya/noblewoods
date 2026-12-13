"""Golden emulation test: a format the matrix unit lacks, executed with one it has.

Every expected number below is worked out by hand from the contract (noblewoods/spec.py
ComputeUnit.emulates). None is copied from the implementation. If one of these fails, the
disagreement is a finding: don't edit the number.

Contract used here
------------------
* ``emulates: {fp32: {via: bf16, passes: 3, vector_ops_per_mac: {convert: 2}}}`` (TPU-style bf16x3):
  an fp32 matmul runs 3 x its MACs in bf16, so throughput is the bf16 rate / 3 and MAC energy is
  3 x the bf16 energy per MAC, plus 2 convert element-ops per fp32 MAC at the unit's convert energy.
* mapper "ideal": cycles = MACs run / (R x C x MACs/PE/cycle).
* An op whose format no unit has or emulates raises, naming the op and the format.

Hardware ("golden_emulation")
-----------------------------
mxu : systolic 128 x 128, 1.0 GHz, bf16 1 MAC/PE/cycle, 0.5 pJ/MAC, convert 0.1 pJ per element-op
sram: 64 MiB, 1e15 B/s (memory never binds), no energy
Workload: an fp32 GEMM 128 x 1024 x 1024 = 134,217,728 MACs (fp32 operands in fp32 tensors).
  cycles  = 3 x 134,217,728 / 16,384 = 24,576 -> 24.576 us
  energy  = 134,217,728 x (3 x 0.5 + 2 x 0.1) pJ = 134,217,728 x 1.7e-12 J = 2.281701376e-4 J
"""

from __future__ import annotations


import pytest

from noblewoods.evaluate import EvaluationError, evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

MACS = 128 * 1024 * 1024
EXCL = ("static_power", "launch", "thermal")


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def hw(emulates):
    return HardwareSpec(
        name="golden_emulation",
        compute=[ComputeUnit(name="mxu", kind="systolic", count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5},
                             energy_pj_per_vector_op={"convert": 0.1}, accumulator_fmt={"bf16": "fp32"},
                             dataflow="weight_stationary", fold_pipelining="pipelined", emulates=emulates,
                             source="golden: mxu")],
        memory=[MemoryLevel(name="sram", capacity_bytes=64 * 2**20, bandwidth_bytes_per_s=1e15, energy_pj_per_bit=0.0,
                            stream_efficiency=1.0, latency_ns=0.0, source="golden: sram")],
    ).validate()


def gemm_fp32() -> Workload:
    a = Tensor("a", "activation", 128 * 1024 * 4, "fp32", False)
    w = Tensor("w", "weight", 1024 * 1024 * 4, "fp32")
    c = Tensor("c", "activation", 128 * 1024 * 4, "fp32", False)
    op = Op("g", "matmul", "prefill", 2.0 * MACS, "fp32", (Access(a, a.bytes), Access(w, w.bytes), Access(c, 0.0, c.bytes)),
            m=128, n=1024, k=1024)
    return Workload("golden_emulation", "prefill", 1, 128, 128, [op])


EMU = {"fp32": {"via": "bf16", "passes": 3, "vector_ops_per_mac": {"convert": 2}}}


def test_emulated_fp32_runs_three_bf16_passes():
    r = evaluate(hw(EMU), gemm_fp32(), mapper="ideal", exclude_terms=EXCL)
    assert r.ops[0].terms_s["compute:mxu"] == exact(3 * MACS / 16384 * 1e-9)
    assert r.energy_by_component["compute:mxu"] == exact(MACS * (3 * 0.5 + 2 * 0.1) * 1e-12)
    assert any("emulated" in n for n in r.ops[0].notes)


def test_fp32_emulation_remains_preferred_with_bf16_fallback():
    report = evaluate(hw(EMU), gemm_fp32(), mapper="ideal", exclude_terms=EXCL,
                      fmt_fallback={"fp32": "bf16"})
    assert report.ops[0].terms_s["compute:mxu"] == exact(3 * MACS / 16384 * 1e-9)
    assert report.energy_by_component["compute:mxu"] == exact(MACS * (3 * 0.5 + 2 * 0.1) * 1e-12)


def test_no_emulation_raises_naming_op_and_format():
    with pytest.raises(EvaluationError, match=r"op 'g' computes in 'fp32'"):
        evaluate(hw({}), gemm_fp32(), mapper="ideal", exclude_terms=EXCL)
