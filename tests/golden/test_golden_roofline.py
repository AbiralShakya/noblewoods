"""Golden roofline tests: hand-computed time and energy for a GEMV and a GEMM.

The expected values are derived by hand from the hardware and workload contracts
in noblewoods/spec.py and noblewoods/ir.py. See docs/GOLDEN_TESTS.md for the derivations.

Contract used here
------------------
* time per op = max(compute time, each level's bytes / bandwidth, each link's bytes /
  link bandwidth); ``overlap=False`` sums them instead.
* mapper "ideal": compute time = MACs / peak, peak = count * R * C * MACs/PE/cycle[fmt] * f.
* every access costs bytes * 8 * (level pJ/bit + pJ/bit of the link the level is reached
  through); compute costs MACs * pJ/MAC[fmt].
* spec.py (changed during this work): ``MemoryLevel.stream_efficiency`` is required for
  any level that carries traffic; streaming time = bytes / (bandwidth * stream_efficiency).
  The specs here state 1.0 so the contract formula bytes / bandwidth applies unchanged.
* the compute rate is the one for the op's compute format (bf16 is not fp8).

Hardware ("golden_roofline"), used by every test in this file
--------------------------------------------------------------
mxu : systolic, count 1, 128 x 128 PEs, 1.0 GHz,
      MACs/PE/cycle {bf16: 1, fp8_e4m3: 2}, pJ/MAC {bf16: 0.5, fp8_e4m3: 0.25}
      peak bf16 = 1 * 16384 * 1 * 1e9 = 1.6384e13 MAC/s ; peak fp8 = 3.2768e13 MAC/s
sram: 1 MiB = 1,048,576 B, 8e12 B/s, 0.25 pJ/bit, no link, on_die, stream_efficiency 1.0
hbm : 16 GiB, 1e12 B/s, 4.0 pJ/bit, through link hbm_phy, package_25d, stream_efficiency 1.0
hbm_phy: 1.5 pJ/bit, single-ended (wires_per_bit 1); no lane count (not rate-limited) unless a
         test says otherwise
No leakage anywhere (all leakage_w = 0). Latencies are stated as 0 (spec.py: None = not stated).
"""

from __future__ import annotations

import dataclasses

import pytest

from noblewoods.evaluate import EvaluationError, evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, PackageSpec

MiB = 2**20
GiB = 2**30


def exact(v: float):
    """Hand-computed value; only float rounding is tolerated."""
    return pytest.approx(v, rel=1e-9, abs=0.0)


def roofline_hw(*, mxu_rates=None, hbm_phy_lanes=0, hbm_phy_lane_gbps=None,
                hbm_stream_efficiency=1.0) -> HardwareSpec:
    return HardwareSpec(
        name="golden_roofline",
        compute=[ComputeUnit(
            name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
            macs_per_pe_per_cycle=dict(mxu_rates or {"bf16": 1.0, "fp8_e4m3": 2.0}),
            energy_pj_per_mac={"bf16": 0.5, "fp8_e4m3": 0.25},
            dataflow="weight_stationary", source="golden: mxu")],
        memory=[
            MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=1 * MiB, bandwidth_bytes_per_s=8e12,
                        energy_pj_per_bit=0.25, stream_efficiency=1.0, location="on_die",
                        source="golden: sram"),
            MemoryLevel(name="hbm", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=16 * GiB, bandwidth_bytes_per_s=1e12,
                        energy_pj_per_bit=4.0, link="hbm_phy", stream_efficiency=hbm_stream_efficiency,
                        location="package_25d", source="golden: hbm"),
        ],
        links={"hbm_phy": LinkModel(name="hbm_phy", latency_ns=0.0, kind="interposer_25d", energy_pj_per_bit=1.5,
                                    activity=0.5, lanes=hbm_phy_lanes, lane_rate_gbps=hbm_phy_lane_gbps,
                                    wires_per_bit=1.0,
                                    source="golden: hbm_phy")},
        package=PackageSpec(kind="2.5d", area_mm2=100.0, source="golden: package"),
        # No thermal limit is set; the evaluator still asks for this to compute power
        # density (see test_golden_thermal.py::test_no_thermal_limit_needs_no_link_die_fraction).
        meta={"validation": "algebraic roofline fixture", "thermal_attribution": {"link_die_fraction": 0.0, "source": "golden: unused, no thermal limit"}},
    ).validate()


def gemv_workload(K: int = 4096, N: int = 4096) -> Workload:
    """y[1,N] = x[1,K] W[K,N], all bf16 (2 B/element)."""
    W = Tensor("W", "weight", K * N * 2, "bf16")
    x = Tensor("x", "activation", K * 2, "bf16", shared_across_batch=False)
    y = Tensor("y", "activation", N * 2, "bf16", shared_across_batch=False)
    op = Op("gemv", "matmul", "decode", flops=2 * K * N, compute_fmt="bf16",
            accesses=(Access(x, read_bytes=x.bytes), Access(W, read_bytes=W.bytes),
                      Access(y, write_bytes=y.bytes)),
            m=1, n=N, k=K)
    return Workload("golden_gemv", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op])


def gemm_workload(M: int, N: int, K: int, fmt: str = "bf16", bytes_per_el: float = 2.0) -> Workload:
    A = Tensor("A", "activation", M * K * bytes_per_el, fmt, shared_across_batch=False)
    B = Tensor("B", "weight", K * N * bytes_per_el, fmt)
    C = Tensor("C", "activation", M * N * bytes_per_el, fmt, shared_across_batch=False)
    op = Op("gemm", "matmul", "prefill", flops=2 * M * N * K, compute_fmt=fmt,
            accesses=(Access(A, read_bytes=A.bytes), Access(B, read_bytes=B.bytes),
                      Access(C, write_bytes=C.bytes)),
            m=M, n=N, k=K)
    return Workload("golden_gemm", "prefill", batch=1, seq_len=M, tokens_per_step=M, ops=[op])


def only_op(r):
    assert len(r.ops) == 1, [o.name for o in r.ops]
    return r.ops[0]


# --------------------------------------------------------------------------------------
# GEMV 4096 x 4096, bf16: memory-bound on HBM
# --------------------------------------------------------------------------------------
# Residency (activations before weights): x = 4096*2 = 8,192 B -> sram; y = 8,192 B -> sram;
#   W = 4096*4096*2 = 33,554,432 B (32 MiB) does not fit the 1 MiB sram -> hbm.
# compute (ideal): MACs = 4096*4096 = 16,777,216 ; / 1.6384e13 MAC/s = 1.024e-6 s
# sram: (8,192 + 8,192) B / 8e12 B/s = 16,384 / 8e12        = 2.048e-9 s
# hbm : 33,554,432 B / 1e12 B/s                               = 3.3554432e-5 s   <- max
# => op time = 3.3554432e-5 s, bound by memory:hbm
# utilization (achieved / peak MAC rate) = 1.024e-6 / 3.3554432e-5 = 0.030517578125 (= 125/4096)
GEMV_T_COMPUTE = 1.024e-6
GEMV_T_SRAM = 2.048e-9
GEMV_T_HBM = 3.3554432e-5
# Energy
#   compute : 16,777,216 MAC * 0.5 pJ                    = 8,388,608 pJ      = 8.388608e-6 J
#   sram    : 16,384 B * 8 b * 0.25 pJ/b = 131,072 b*0.25 = 32,768 pJ        = 3.2768e-8 J
#   hbm     : 33,554,432 B * 8 = 268,435,456 b * 4.0 pJ   = 1,073,741,824 pJ  = 1.073741824e-3 J
#   hbm_phy : 268,435,456 b * 1.5 pJ                      = 402,653,184 pJ    = 4.02653184e-4 J
#   total                                                                     = 1.484816384e-3 J
GEMV_E = {"compute:mxu": 8.388608e-6, "memory:sram": 3.2768e-8,
          "memory:hbm": 1.073741824e-3, "link:hbm_phy": 4.02653184e-4}
GEMV_E_TOTAL = 1.484816384e-3


def test_gemv_memory_bound_exact_time():
    r = evaluate(roofline_hw(), gemv_workload(), mapper="ideal")
    op = only_op(r)
    assert op.bound_by == "memory:hbm"
    assert op.terms_s["compute:mxu"] == exact(GEMV_T_COMPUTE)
    assert op.terms_s["memory:sram"] == exact(GEMV_T_SRAM)
    assert op.terms_s["memory:hbm"] == exact(GEMV_T_HBM)
    assert op.time_s == exact(GEMV_T_HBM)
    assert r.step_time_s == exact(GEMV_T_HBM)
    # The weight is charged at hbm only; sram sees only x and y.
    assert op.bytes_by_level.get("sram", 0.0) == exact(16_384)
    assert op.bytes_by_level.get("hbm", 0.0) == exact(33_554_432)


def test_gemv_utilization_is_achieved_fraction_of_peak():
    # A memory-bound GEMV keeps the 128x128 array busy 1.024 us out of 33.554 us.
    # A utilization of one would assume the entire step is occupied by arithmetic.
    r = evaluate(roofline_hw(), gemv_workload(), mapper="ideal")
    assert only_op(r).utilization == exact(0.030517578125)


def test_gemv_exact_energy_and_headline_metrics():
    r = evaluate(roofline_hw(), gemv_workload(), mapper="ideal")
    op = only_op(r)
    for comp, joules in GEMV_E.items():
        assert op.energy_by_component.get(comp, 0.0) == exact(joules), comp
        assert r.energy_by_component.get(comp, 0.0) == exact(joules), comp
    assert op.energy_j == exact(GEMV_E_TOTAL)
    assert r.chip_energy_j == exact(GEMV_E_TOTAL)
    assert r.system_energy_j == exact(GEMV_E_TOTAL)          # 1 chip
    assert sum(r.energy_by_component.values()) == exact(r.chip_energy_j)
    # 1 token per step:
    #   tokens/s = 1 / 3.3554432e-5 s = 29,802.322387695312
    #   tokens/J = 1 / 1.484816384e-3 J = 673.483947763335 ; J/token = 1.484816384e-3
    assert r.tokens_per_s == exact(29_802.322387695312)
    assert r.tokens_per_j == exact(673.483947763335)
    assert r.j_per_token == exact(1.484816384e-3)


def test_time_by_component_adds_up_to_step_time():
    # One kernel bound by memory:hbm -> the whole step is attributed to it.
    r = evaluate(roofline_hw(), gemv_workload(), mapper="ideal")
    assert sum(r.time_by_component.values()) == exact(r.step_time_s)
    assert r.time_by_component.get("memory:hbm", 0.0) == exact(GEMV_T_HBM)


def test_gemv_overlap_false_sums_compute_and_transfers():
    # overlap=False: 1.024e-6 + 2.048e-9 + 3.3554432e-5 = 3.458048e-5 s.
    # (hbm_phy states no lane rate, so it adds no transfer time.) Energy does not change.
    r = evaluate(roofline_hw(), gemv_workload(), mapper="ideal", overlap=False)
    op = only_op(r)
    assert op.time_s == exact(3.458048e-5)
    assert r.chip_energy_j == exact(GEMV_E_TOTAL)


def test_gemv_link_limited_bandwidth():
    # hbm_phy with 64 lanes x 32 Gb/s, single-ended: 64 * 32e9 / 8 / 1 = 2.56e11 B/s < 1e12 B/s (hbm).
    # link time = 33,554,432 B / 2.56e11 B/s = 1.31072e-4 s (hbm array alone: 3.3554432e-5 s).
    hw = roofline_hw(hbm_phy_lanes=64, hbm_phy_lane_gbps=32.0)
    assert hw.link("hbm_phy").bandwidth_bytes_per_s == 2.56e11
    r = evaluate(hw, gemv_workload(), mapper="ideal")
    op = only_op(r)
    assert op.bound_by == "link:hbm_phy"
    assert op.terms_s["link:hbm_phy"] == exact(1.31072e-4)
    assert op.terms_s["memory:hbm"] == exact(GEMV_T_HBM)
    assert op.time_s == exact(1.31072e-4)
    # Energy is per bit and does not depend on the link rate.
    assert r.chip_energy_j == exact(GEMV_E_TOTAL)


def test_gemv_stream_efficiency_derates_bandwidth_not_energy():
    # spec.py: stream_efficiency = measured streaming bandwidth / bandwidth.
    # hbm at 0.8: 33,554,432 B / (1e12 * 0.8) = 4.194304e-5 s ; energy unchanged.
    r = evaluate(roofline_hw(hbm_stream_efficiency=0.8), gemv_workload(), mapper="ideal")
    op = only_op(r)
    assert op.bound_by == "memory:hbm"
    assert op.time_s == exact(4.194304e-5)
    assert r.chip_energy_j == exact(GEMV_E_TOTAL)


# --------------------------------------------------------------------------------------
# GEMM 4096 x 4096 x 4096: compute-bound at exactly the peak (ideal mapper)
# --------------------------------------------------------------------------------------
# A, B, C = 4096*4096*2 B = 32 MiB each; none fits the 1 MiB sram -> all in hbm.
# compute: MACs = 4096^3 = 68,719,476,736 ; / 1.6384e13 = 4.194304e-3 s   <- max
# hbm    : 3 * 33,554,432 = 100,663,296 B / 1e12       = 1.00663296e-4 s
# energy : compute 68,719,476,736 * 0.5 pJ = 3.4359738368e-2 J
#          hbm+link 100,663,296 B * 8 * (4.0 + 1.5) pJ = 4.429185024e-3 J
#          total 3.8788923392e-2 J
def test_gemm_compute_bound_at_exact_peak():
    r = evaluate(roofline_hw(), gemm_workload(4096, 4096, 4096), mapper="ideal")
    op = only_op(r)
    assert op.bound_by == "compute:mxu"
    assert op.time_s == exact(4.194304e-3)
    assert op.terms_s["memory:hbm"] == exact(1.00663296e-4)
    assert op.utilization == exact(1.0)
    assert r.chip_energy_j == exact(3.8788923392e-2)
    assert r.energy_by_component["compute:mxu"] == exact(3.4359738368e-2)


# --------------------------------------------------------------------------------------
# Format: the same GEMM in bf16 (1 MAC/PE/cycle) and fp8_e4m3 (2 MACs/PE/cycle)
# --------------------------------------------------------------------------------------
# bf16: 4.194304e-3 s (above). fp8: 68,719,476,736 / 3.2768e13 = 2.097152e-3 s; tensors are
# 16 MiB each, hbm 50,331,648 B / 1e12 = 5.0331648e-5 s, so still compute-bound.
# => exactly 2x. fp8 energy: 68,719,476,736 * 0.25 pJ + 50,331,648 * 8 * 5.5 pJ
#                          = 1.7179869184e-2 + 2.214592512e-3 = 1.9394461696e-2 J
def test_format_bf16_vs_fp8_exactly_2x_time():
    hw = roofline_hw()
    r16 = evaluate(hw, gemm_workload(4096, 4096, 4096, "bf16", 2.0), mapper="ideal")
    r8 = evaluate(hw, gemm_workload(4096, 4096, 4096, "fp8_e4m3", 1.0), mapper="ideal")
    o16, o8 = only_op(r16), only_op(r8)
    assert o16.compute_fmt == "bf16" and o8.compute_fmt == "fp8_e4m3"
    assert o16.bound_by == o8.bound_by == "compute:mxu"
    assert o8.time_s == exact(2.097152e-3)
    assert o16.time_s / o8.time_s == exact(2.0)
    assert r8.chip_energy_j == exact(1.9394461696e-2)


def test_bf16_op_is_not_run_at_the_fp8_rate():
    # A unit that only states an fp8 rate has no bf16 rate: a bf16 matmul must be an
    # error (no silent substitution), unless the caller passes an explicit fmt_fallback.
    hw = roofline_hw(mxu_rates={"fp8_e4m3": 2.0})
    with pytest.raises(EvaluationError):
        evaluate(hw, gemm_workload(4096, 4096, 4096, "bf16", 2.0), mapper="ideal")


# --------------------------------------------------------------------------------------
# Each memory level is its own channel: max over levels, not their sum
# --------------------------------------------------------------------------------------
# One GEMV-shaped op (K = 2048, N = 1024 -> 2,097,152 MAC, 1.28e-7 s at 1.6384e13 MAC/s)
# reads four 1 MiB weight shards pinned in four levels with no links:
#   l0 8e12 B/s : 1,048,576 / 8e12 = 1.31072e-7 s
#   l1 4e12 B/s : 2.62144e-7 s
#   l2 2e12 B/s : 5.24288e-7 s
#   l3 1e12 B/s : 1.048576e-6 s   <- max
# overlap=True : 1.048576e-6 s
# overlap=False: 1.28e-7 + (1.31072 + 2.62144 + 5.24288 + 10.48576)e-7 = 2.09408e-6 s
def four_level_hw() -> HardwareSpec:
    def lvl(name, bw):
        return MemoryLevel(name=name, latency_ns=0.0, staged_through=(), io_included=False,
                           capacity_bytes=1.5 * MiB, bandwidth_bytes_per_s=bw,
                           energy_pj_per_bit=1.0, stream_efficiency=1.0)
    return HardwareSpec(
        name="golden_four_channels",
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5})],
        memory=[lvl("l0", 8e12), lvl("l1", 4e12), lvl("l2", 2e12), lvl("l3", 1e12)],
        package=PackageSpec(area_mm2=100.0),
    ).validate()


def sharded_gemv_wl() -> Workload:
    shards = [Tensor(f"W{i}", "weight", 1 * MiB, "bf16") for i in range(4)]
    op = Op("gemv_sharded", "matmul", "decode", flops=2 * 2048 * 1024, compute_fmt="bf16",
            accesses=tuple(Access(w, read_bytes=w.bytes) for w in shards), m=1, n=1024, k=2048)
    return Workload("golden_sharded", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op])


SHARD_PINS = {"W0": "l0", "W1": "l1", "W2": "l2", "W3": "l3"}


def test_levels_are_parallel_channels_max_not_sum():
    r = evaluate(four_level_hw(), sharded_gemv_wl(), mapper="ideal", pin=SHARD_PINS)
    op = only_op(r)
    assert {rec.tensor: rec.level for rec in r.residency} == SHARD_PINS
    assert op.bound_by == "memory:l3"
    assert op.time_s == exact(1.048576e-6)


def test_levels_summed_when_overlap_is_off():
    r = evaluate(four_level_hw(), sharded_gemv_wl(), mapper="ideal", pin=SHARD_PINS, overlap=False)
    assert only_op(r).time_s == exact(2.09408e-6)


# --------------------------------------------------------------------------------------
# Tensor core at peak; no other silent format substitution
# --------------------------------------------------------------------------------------
def test_tensor_core_ideal_peak():
    # spec.py: tensor_core peak = count * shape[0] * MACs/PE/cycle[fmt] * f
    #   = 4 * 16 * 32 * 1.5e9 = 3.072e12 MAC/s
    # GEMM 1024^3 = 1,073,741,824 MAC -> 3.4952533333e-4 s ; tensors 3 x 2 MiB in hbm
    # (sram is 1 MiB): 6,291,456 B / 1e12 = 6.29e-6 s -> compute-bound.
    hw = roofline_hw()
    tc = ComputeUnit(name="tc", kind="tensor_core", count=4, freq_ghz=1.5, shape=(16, 8, 16),
                     macs_per_pe_per_cycle={"bf16": 32.0}, energy_pj_per_mac={"bf16": 0.5})
    hw = HardwareSpec(name="golden_tc", compute=[tc], memory=hw.memory, links=hw.links,
                      package=hw.package, meta=hw.meta).validate()
    r = evaluate(hw, gemm_workload(1024, 1024, 1024), mapper="ideal")
    op = only_op(r)
    assert op.units == ["tc"]
    assert op.bound_by == "compute:tc"
    assert op.time_s == exact(3.4952533333333333e-4)


@pytest.mark.parametrize("op_fmt, unit_rates", [
    ("fp16", {"bf16": 1.0}),          # same width, different format
    ("fp8_e4m3", {"bf16": 1.0}),      # narrower format on a unit without an fp8 path
    ("int8", {"bf16": 1.0, "fp8_e4m3": 2.0}),
], ids=["fp16-on-bf16-unit", "fp8-on-bf16-unit", "int8-on-bf16-fp8-unit"])
def test_no_silent_format_substitution(op_fmt, unit_rates):
    with pytest.raises(EvaluationError):
        evaluate(roofline_hw(mxu_rates=unit_rates), gemm_workload(4096, 4096, 4096, op_fmt, 2.0), mapper="ideal")


def test_explicit_fmt_fallback_runs_at_the_substitute_rate():
    # fmt_fallback={"fp16": "bf16"}: the fp16 GEMM runs at the bf16 rate, 4.194304e-3 s,
    # and the substitution is visible on the op.
    r = evaluate(roofline_hw(mxu_rates={"bf16": 1.0}), gemm_workload(4096, 4096, 4096, "fp16", 2.0),
                 mapper="ideal", fmt_fallback={"fp16": "bf16"})
    op = only_op(r)
    assert op.time_s == exact(4.194304e-3)
    assert op.compute_fmt == "bf16" or any("fp16" in n for n in op.notes), (op.compute_fmt, op.notes)


# --------------------------------------------------------------------------------------
# Latency (spec.py since fe1ba19: None = not stated; latency-aware modes require it)
# --------------------------------------------------------------------------------------
def _unstated_latency_hw() -> HardwareSpec:
    hw = roofline_hw()
    return dataclasses.replace(
        hw, memory=[dataclasses.replace(m, latency_ns=None) for m in hw.memory],
        links={k: dataclasses.replace(v, latency_ns=None) for k, v in hw.links.items()})


def test_unstated_latency_is_incomplete_when_latency_is_modelled():
    r = evaluate(_unstated_latency_hw(), gemv_workload(), mapper="ideal", include_latency=True)
    assert r.memory_completion["status"] == "incomplete"
    assert any(key.endswith(".latency_ns") for key in r.memory_completion["missing"])


def test_unstated_latency_is_fine_when_latency_is_not_modelled():
    r = evaluate(_unstated_latency_hw(), gemv_workload(), mapper="ideal", include_latency=False)
    assert r.step_time_s == exact(GEMV_T_HBM)
    assert r.chip_energy_j == exact(GEMV_E_TOTAL)


def test_stated_read_completion_competes_with_shared_port_service():
    # The read path serves W + x (33,562,624 B) and its characterized latency.
    # The occupied port still pays the independent lower bound W + x + y.
    hw = HardwareSpec(
        name="golden_one_level",
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5})],
        memory=[MemoryLevel(name="hbm", latency_ns=100.0, capacity_bytes=16 * GiB, bandwidth_bytes_per_s=1e12,
                            energy_pj_per_bit=4.0, stream_efficiency=1.0)],
        package=PackageSpec(area_mm2=100.0),
    ).validate()
    r = evaluate(hw, gemv_workload(), mapper="ideal", include_latency=True)
    assert r.step_time_s == exact(3.3662624e-5)
    r0 = evaluate(hw, gemv_workload(), mapper="ideal", include_latency=False)
    assert r0.step_time_s == exact(3.3570816e-5)


# --------------------------------------------------------------------------------------
# spec.py: PackageSpec.static_power_w (None = not stated: "energy excludes static power")
# --------------------------------------------------------------------------------------
def test_unstated_static_power_is_listed_as_excluded():
    r = evaluate(roofline_hw(), gemv_workload(), mapper="ideal")
    assert any("static" in e.lower() for e in r.excludes), r.excludes


def test_stated_static_power_adds_power_times_step_time():
    # 20 W while serving: 1.484816384e-3 J + 20 W * 3.3554432e-5 s = 2.155905024e-3 J ; time unchanged
    hw = roofline_hw()
    hw = dataclasses.replace(hw, package=dataclasses.replace(hw.package, static_power_w=20.0))
    r = evaluate(hw, gemv_workload(), mapper="ideal")
    assert r.step_time_s == exact(GEMV_T_HBM)
    assert r.chip_energy_j == exact(2.155905024e-3)


# --------------------------------------------------------------------------------------
# Whatever the mapper: an hbm-resident weight is never cheaper than its home level
# --------------------------------------------------------------------------------------
# Lower bounds for the GEMV: >= 33,554,432 B at hbm, >= 3.3554432e-5 s, >= 1.073741824e-3 J of
# hbm array energy and >= 4.02653184e-4 J of hbm_phy energy. (Timeloop, the default matmul
# mapper when installed, is not run here: one mapping of this GEMV took 1.5 to over 4 min.)
@pytest.mark.parametrize("mapper", ["ideal", "analytic"])
def test_hbm_weight_is_never_cheaper_than_its_home_level(mapper):
    hw = roofline_hw()
    # spec.py: the analytic mapper needs ComputeUnit.fold_pipelining stated (a design property).
    hw = dataclasses.replace(hw, compute=[dataclasses.replace(hw.compute[0], fold_pipelining="double_buffered")])
    r = evaluate(hw, gemv_workload(), mapper=mapper)
    op = only_op(r)
    lo = 1 - 1e-12
    assert op.bytes_by_level.get("hbm", 0.0) >= 33_554_432 * lo
    assert op.time_s >= GEMV_T_HBM * lo
    assert r.energy_by_component.get("memory:hbm", 0.0) >= GEMV_E["memory:hbm"] * lo
    assert r.energy_by_component.get("link:hbm_phy", 0.0) >= GEMV_E["link:hbm_phy"] * lo


# --------------------------------------------------------------------------------------
# spec.py: MemoryLevel.staged_through ("nearer levels the data must be staged through on its
# way to compute; [] = direct ... each staging level's energy, bandwidth and links are charged too")
# --------------------------------------------------------------------------------------
# The GEMV with hbm staged through sram. Whether a staged byte costs one or two sram accesses
# (written in, read out) is not stated, so only what holds either way is checked:
#   hbm still moves exactly 33,554,432 B and binds: 3.3554432e-5 s (sram, even with two passes:
#   (2 x 33,554,432 + 16,384) / 8e12 = 8.39e-6 s)
#   sram carries at least 33,554,432 + 16,384 = 33,570,816 B
#   energy >= 1.484816384e-3 J (direct) + 33,554,432 B * 8 * 0.25 pJ = 1.551925248e-3 J
def test_staged_through_charges_the_staging_level_too():
    hw = roofline_hw()
    hw = dataclasses.replace(hw, memory=[hw.memory[0], dataclasses.replace(hw.memory[1], staged_through=("sram",))])
    r = evaluate(hw, gemv_workload(), mapper="ideal")
    op = only_op(r)
    lo = 1 - 1e-12
    assert op.bytes_by_level.get("hbm", 0.0) == exact(33_554_432)
    assert op.time_s == exact(GEMV_T_HBM)
    assert op.bound_by == "memory:hbm"
    assert op.bytes_by_level.get("sram", 0.0) >= 33_570_816 * lo
    assert r.chip_energy_j >= 1.551925248e-3 * lo
