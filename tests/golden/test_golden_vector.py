"""Golden vector-op tests: a softmax on a unit that is poor in exp throughput.

Contract
--------
* time = max( sum over classes count_c / (rate_c * units * f), bytes / bandwidth )
  (classes are summed: one unit issues them, they do not overlap each other);
* energy = sum count_c * pJ_c + memory + link;
* the unit is chosen by what it executes; an op no unit can run is an error
  (no silent fallback to some other rate).

Hardware ("golden_vector")
--------------------------
mxu : systolic 1 x 128 x 128 @ 1 GHz, bf16 1 MAC/PE/cycle, 0.5 pJ/MAC (matmuls only)
vpu : vector, count 2 @ 1 GHz, flops_per_cycle 0 (no fallback rate),
      vector_rates (element-ops/cycle/unit) compare 64, add 64, div 64, exp 4 (default)
      pJ per element-op: compare 0.1, add 0.1, div 0.4, exp 2.0
sram: 32 MiB, 1e12 B/s, 0.25 pJ/bit, no link, stream_efficiency 1.0
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import EvaluationError, evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel, PackageSpec

MiB = 2**20


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


MXU = ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                  macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5})


def vpu(exp_rate: float = 4.0, with_exp: bool = True, executes=()) -> ComputeUnit:
    rates = {"compare": 64.0, "add": 64.0, "div": 64.0}
    energy = {"compare": 0.1, "add": 0.1, "div": 0.4, "exp": 2.0}
    if with_exp:
        rates["exp"] = exp_rate
    return ComputeUnit(name="vpu", kind="vector", count=2, freq_ghz=1.0, flops_per_cycle=0.0,
                       vector_rates=rates, energy_pj_per_vector_op=energy, executes=tuple(executes))


def vector_hw(*units: ComputeUnit) -> HardwareSpec:
    return HardwareSpec(
        name="golden_vector",
        compute=list(units),
        memory=[MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                            capacity_bytes=32 * MiB, bandwidth_bytes_per_s=1e12,
                            energy_pj_per_bit=0.25, stream_efficiency=1.0, location="on_die")],
        package=PackageSpec(area_mm2=100.0),
    ).validate()


# Softmax over a [1024, 4096] score matrix, bf16: E = 4,194,304 elements.
ROWS, COLS = 1024, 4096
E = ROWS * COLS


def softmax_op() -> Op:
    S = Tensor("scores", "activation", E * 2, "bf16", shared_across_batch=False)   # 8 MiB
    P = Tensor("probs", "activation", E * 2, "bf16", shared_across_batch=False)    # 8 MiB
    return Op("softmax", "vector", "prefill", flops=4 * E, compute_fmt="bf16",
              accesses=(Access(S, read_bytes=S.bytes), Access(P, write_bytes=P.bytes)),
              vector_ops={"compare": E, "exp": E, "add": E, "div": E}, m=ROWS, n=COLS)   # m rows of n


def wl_of(*ops: Op) -> Workload:
    return Workload("golden_vector", "prefill", batch=1, seq_len=ROWS, tokens_per_step=ROWS, ops=list(ops))


# Time on vpu (2 units at 1e9 cycles/s):
#   compare 4,194,304 / (64 * 2 * 1e9) = 3.2768e-5 s
#   add     same                       = 3.2768e-5 s
#   div     same                       = 3.2768e-5 s
#   exp     4,194,304 / (4 * 2 * 1e9)  = 5.24288e-4 s   (16/19 = 84% of the op)
#   sum                                = 6.22592e-4 s
# memory: (8 MiB read + 8 MiB write) = 16,777,216 B / 1e12 B/s = 1.6777216e-5 s
# => 6.22592e-4 s, compute-bound on the vpu, dominated by exp.
T_SOFTMAX = 6.22592e-4
# Energy:
#   vector: 4,194,304 * (0.1 + 0.1 + 0.4 + 2.0) pJ = 4,194,304 * 2.6 = 10,905,190.4 pJ = 1.09051904e-5 J
#   sram  : 16,777,216 B * 8 * 0.25 pJ = 33,554,432 pJ                                 = 3.3554432e-5 J
#   total                                                                               = 4.44596224e-5 J


@pytest.mark.parametrize("mapper", [None, "ideal", "analytic"])
def test_softmax_exp_bound_exact_time(mapper):
    # The vector cost model is the contract's, whatever mapper is chosen for matmuls.
    r = evaluate(vector_hw(MXU, vpu()), wl_of(softmax_op()), mapper=mapper)
    op = r.ops[0]
    assert op.units == ["vpu"]
    assert op.bound_by.startswith("compute:vpu"), op.bound_by
    if op.bound_by != "compute:vpu":          # a class-qualified label must name exp
        assert "exp" in op.bound_by, op.bound_by
    assert op.terms_s["memory:sram"] == exact(1.6777216e-5)
    assert op.time_s == exact(T_SOFTMAX)
    assert r.step_time_s == exact(T_SOFTMAX)


def test_softmax_exact_energy():
    r = evaluate(vector_hw(MXU, vpu()), wl_of(softmax_op()), mapper="ideal")
    assert r.energy_by_component.get("compute:vpu", 0.0) == exact(1.09051904e-5)
    assert r.energy_by_component.get("memory:sram", 0.0) == exact(3.3554432e-5)
    assert r.chip_energy_j == exact(4.44596224e-5)


@pytest.mark.parametrize("exp_rate, t", [
    # 3 * 3.2768e-5 + 4,194,304 / (exp_rate * 2e9)
    (8.0, 3.60448e-4),      # 9.8304e-5 + 2.62144e-4
    (64.0, 1.31072e-4),     # 9.8304e-5 + 3.2768e-5  (still above the 1.68e-5 s of memory)
])
def test_softmax_time_follows_the_exp_rate(exp_rate, t):
    r = evaluate(vector_hw(MXU, vpu(exp_rate=exp_rate)), wl_of(softmax_op()), mapper="ideal")
    assert r.ops[0].time_s == exact(t)
    assert r.chip_energy_j == exact(4.44596224e-5)      # energy per element-op is rate-independent


def test_vector_op_with_no_vector_unit_is_an_error():
    with pytest.raises(EvaluationError):
        evaluate(vector_hw(MXU), wl_of(softmax_op()), mapper="ideal")


def test_vector_unit_without_a_rate_for_exp_is_an_error():
    # vpu states compare/add/div but not exp, and has no flops_per_cycle to fall back on:
    # nothing on this chip can run the exp part of the softmax.
    with pytest.raises(EvaluationError):
        evaluate(vector_hw(MXU, vpu(with_exp=False)), wl_of(softmax_op()), mapper="ideal")


def test_unit_that_does_not_execute_vector_ops_is_not_used():
    # Same vpu, but declared to execute only gathers.
    with pytest.raises(EvaluationError):
        evaluate(vector_hw(MXU, vpu(executes=("gather",))), wl_of(softmax_op()), mapper="ideal")


def test_units_chosen_by_what_they_execute():
    # 2 MiB each; with the softmax's 16 MiB everything fits the 32 MiB sram.
    A = Tensor("A", "activation", 1024 * 1024 * 2, "bf16", shared_across_batch=False)
    Wt = Tensor("Wt", "weight", 1024 * 1024 * 2, "bf16")
    C = Tensor("C", "activation", 1024 * 1024 * 2, "bf16", shared_across_batch=False)
    mm = Op("proj", "matmul", "prefill", flops=2 * 1024 * 1024 * 1024, compute_fmt="bf16",
            accesses=(Access(A, read_bytes=A.bytes), Access(Wt, read_bytes=Wt.bytes),
                      Access(C, write_bytes=C.bytes)),
            m=1024, n=1024, k=1024)
    r = evaluate(vector_hw(MXU, vpu()), wl_of(mm, softmax_op()), mapper="ideal")
    by_name = {o.name: o for o in r.ops}
    assert by_name["proj"].units == ["mxu"]
    assert by_name["softmax"].units == ["vpu"]


# --------------------------------------------------------------------------------------
# spec.py: vector_rates / energies keyed "class:fmt" are looked up before "class"
# --------------------------------------------------------------------------------------
# Same softmax, computed in fp32 (storage stays bf16). The vpu adds "exp:fp32": 2 per cycle
# (vs "exp": 4) and 3.0 pJ (vs 2.0); compare/add/div have no fp32 entry -> their plain rates.
#   time   = 3 * 3.2768e-5 + 4,194,304 / (2 * 2 * 1e9) = 9.8304e-5 + 1.048576e-3 = 1.14688e-3 s
#   energy = 4,194,304 * (0.1 + 0.1 + 0.4 + 3.0) pJ = 1.50994944e-5 J + memory 3.3554432e-5 J
#          = 4.86539264e-5 J
# The bf16 softmax on the same unit keeps 6.22592e-4 s and 4.44596224e-5 J.
def _vpu_with_fp32_exp() -> ComputeUnit:
    import dataclasses
    base = vpu()
    return dataclasses.replace(base, vector_rates={**base.vector_rates, "exp:fp32": 2.0},
                               energy_pj_per_vector_op={**base.energy_pj_per_vector_op, "exp:fp32": 3.0})


def _softmax_in(fmt: str) -> Op:
    import dataclasses
    return dataclasses.replace(softmax_op(), compute_fmt=fmt)


def test_vector_rate_at_the_op_format_is_used_first():
    hw = vector_hw(MXU, _vpu_with_fp32_exp())
    assert evaluate(hw, wl_of(_softmax_in("fp32")), mapper="ideal").ops[0].time_s == exact(1.14688e-3)
    assert evaluate(hw, wl_of(_softmax_in("bf16")), mapper="ideal").ops[0].time_s == exact(T_SOFTMAX)


def test_vector_energy_at_the_op_format_is_used_first():
    hw = vector_hw(MXU, _vpu_with_fp32_exp())
    assert evaluate(hw, wl_of(_softmax_in("fp32")), mapper="ideal").chip_energy_j == exact(4.86539264e-5)
    assert evaluate(hw, wl_of(_softmax_in("bf16")), mapper="ideal").chip_energy_j == exact(4.44596224e-5)
