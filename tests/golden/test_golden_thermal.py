"""Golden thermal tests: power density, throttling, and what counts against the die.

Contract
--------
* power density = (compute power + on_die memory power + stacked_3d memory power)
  / package.area_mm2; package_25d and off_package memory power do not count;
* policy throttle: clock and bandwidth scale down together by one factor f until the
  density is at the cap. With no leakage, energy per step is unchanged and every time
  term scales by 1/f, so P(f) = f * P0 and f = cap * area / P0 exactly;
* policy reject: over the cap -> infeasible; policy ignore: report only.

The specs here have no links (levels are co-located), so no link_die_fraction is needed,
and no leakage unless a test says so. All levels stream_efficiency 1.0, latency stated as 0.

Throttle hardware ("golden_thermal")
-----------------------------------
mxu : systolic, count 8, 128 x 128 @ 1 GHz, bf16 1 MAC/PE/cycle -> 1.31072e14 MAC/s, 1.0 pJ/MAC
sram: 64 MiB, 1e13 B/s, 0.5 pJ/bit, on_die
package 100 mm^2; thermal cap and policy per test
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import EvaluationError, evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import (ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, PackageSpec,
                             ThermalSpec)

MiB = 2**20
GiB = 2**30


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def at_cap(v: float):
    # The thermal backend searches for the factor; allow a search tolerance of 1e-6.
    return pytest.approx(v, rel=1e-6, abs=0.0)


def thermal_hw(cap, policy: str, leakage_w: float = 0.0) -> HardwareSpec:
    """cap: W/mm^2, or None for "no limit stated"."""
    return HardwareSpec(
        name="golden_thermal",
        meta={"validation": "algebraic density fixture"},
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=8, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 1.0},
                             leakage_w=leakage_w)],
        memory=[MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                            capacity_bytes=64 * MiB, bandwidth_bytes_per_s=1e13,
                            energy_pj_per_bit=0.5, stream_efficiency=1.0, location="on_die")],
        package=PackageSpec(kind="2d", area_mm2=100.0),
        thermal=ThermalSpec(max_w_per_mm2=cap, policy=policy, source="golden: thermal cap"),
    ).validate()


def gemm_wl(n: int = 2048) -> Workload:
    A = Tensor("A", "activation", n * n * 2, "bf16", shared_across_batch=False)
    B = Tensor("B", "weight", n * n * 2, "bf16")
    C = Tensor("C", "activation", n * n * 2, "bf16", shared_across_batch=False)
    op = Op("gemm", "matmul", "prefill", flops=2 * n**3, compute_fmt="bf16",
            accesses=(Access(A, read_bytes=A.bytes), Access(B, read_bytes=B.bytes), Access(C, write_bytes=C.bytes)),
            m=n, n=n, k=n)
    return Workload("golden_gemm", "prefill", batch=1, seq_len=n, tokens_per_step=n, ops=[op])


def gemv_wl(K: int = 4096, N: int = 4096) -> Workload:
    W = Tensor("W", "weight", K * N * 2, "bf16")
    x = Tensor("x", "activation", K * 2, "bf16", shared_across_batch=False)
    y = Tensor("y", "activation", N * 2, "bf16", shared_across_batch=False)
    op = Op("gemv", "matmul", "decode", flops=2 * K * N, compute_fmt="bf16",
            accesses=(Access(x, read_bytes=x.bytes), Access(W, read_bytes=W.bytes), Access(y, write_bytes=y.bytes)),
            m=1, n=N, k=K)
    return Workload("golden_gemv", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op])


# Compute-bound GEMM 2048^3 (A, B, C = 8 MiB each, all in sram):
#   T0 = 8,589,934,592 MAC / 1.31072e14 = 6.5536e-5 s    (sram: 25,165,824 B / 1e13 = 2.5e-6 s)
#   E  = 8,589,934,592 * 1.0 pJ + 25,165,824 B * 8 * 0.5 pJ
#      = 8.589934592e-3 + 1.00663296e-4 = 8.690597888e-3 J
#   P0 = E / T0 = 131.072 + 1.536 = 132.608 W -> 1.32608 W/mm^2 on 100 mm^2
GEMM_T0 = 6.5536e-5
GEMM_E = 8.690597888e-3
GEMM_P0 = 132.608


def test_ignore_reports_density_over_the_cap_without_acting():
    r = evaluate(thermal_hw(0.5, "ignore"), gemm_wl(), mapper="ideal")
    assert r.power_on_die_w == exact(GEMM_P0)
    assert r.power_w == exact(GEMM_P0)
    assert r.power_density_w_mm2 == exact(1.32608)
    assert r.throttle_factor == 1.0
    assert r.feasible is True
    assert r.step_time_s == exact(GEMM_T0)


def test_reject_marks_over_the_cap_infeasible():
    r = evaluate(thermal_hw(0.5, "reject"), gemm_wl(), mapper="ideal")
    assert r.feasible is False
    assert r.throttle_factor == 1.0
    assert r.power_density_w_mm2 == exact(1.32608)


def test_under_the_cap_nothing_happens():
    # 1.32608 W/mm^2 < 2.0 W/mm^2
    r = evaluate(thermal_hw(2.0, "throttle"), gemm_wl(), mapper="ideal")
    assert r.throttle_factor == 1.0
    assert r.feasible is True
    assert r.step_time_s == exact(GEMM_T0)


# Throttle to 0.5 W/mm^2 = 50 W:
#   f = 50 / 132.608 = 3125/8288 = 0.3770511583011583
#   T = T0 / f = 6.5536e-5 * 132.608 / 50 = 1.7381195776e-4 s
#   E unchanged = 8.690597888e-3 J ; density = E / T / 100 = 0.5 W/mm^2
#   tokens/s = 2048 / 1.7381195776e-4 = 11,782,848.696911197
def test_throttle_compute_bound_brings_density_exactly_to_the_cap():
    r = evaluate(thermal_hw(0.5, "throttle"), gemm_wl(), mapper="ideal")
    assert r.power_density_w_mm2 == at_cap(0.5)
    assert r.throttle_factor == at_cap(0.3770511583011583)
    assert r.step_time_s == at_cap(1.7381195776e-4)
    assert r.chip_energy_j == exact(GEMM_E)             # no voltage scaling: energy/step unchanged
    assert r.tokens_per_s == at_cap(11_782_848.696911197)
    assert r.feasible is True


# Memory-bound GEMV 4096 x 4096, everything in sram (W 33,554,432 B + x, y 8,192 B each):
#   T0 = 33,570,816 B / 1e13 = 3.3570816e-6 s     (compute 16,777,216 / 1.31072e14 = 1.28e-7 s)
#   E  = 33,570,816 * 8 * 0.5 pJ + 16,777,216 * 1.0 pJ = 1.34283264e-4 + 1.6777216e-5 = 1.5106048e-4 J
#   P0 = E / T0 = 92200/2049 W = 44.9975597852611 W -> 0.449975... W/mm^2
# Cap 0.2 W/mm^2 = 20 W -> f = 20 / P0 = 2049/4610 = 0.44446854663774404
#   T = T0 / f = 7.553024e-6 s. Only possible if the bandwidth is scaled with the clock:
#   slowing the clock alone leaves a memory-bound kernel (and its power) unchanged.
def test_throttle_memory_bound_scales_bandwidth_with_the_clock():
    r = evaluate(thermal_hw(0.2, "throttle"), gemv_wl(), mapper="ideal")
    assert r.ops[0].bound_by == "memory:sram"
    assert r.power_density_w_mm2 == at_cap(0.2)
    assert r.throttle_factor == at_cap(0.44446854663774404)
    assert r.step_time_s == at_cap(7.553024e-6)
    assert r.chip_energy_j == exact(1.5106048e-4)


# --------------------------------------------------------------------------------------
# Leakage: on-die power that does not scale with the clock
# --------------------------------------------------------------------------------------
# mxu leakage_w = 10 W on the same GEMM. Leakage energy = 10 W x step time.
#   ignore : E = 8.690597888e-3 + 10 * 6.5536e-5 = 9.345957888e-3 J ; P = 142.608 W
#   throttle at 50 W: P(f) = f * 132.608 + 10 = 50 -> f = 40 / 132.608 = 625/2072 = 0.3016409266409266
#            T = 6.5536e-5 / f = 2.172649472e-4 s ; E = 8.690597888e-3 + 10 * T = 1.086324736e-2 J
def test_leakage_energy_is_power_times_step_time():
    r = evaluate(thermal_hw(0.5, "ignore", leakage_w=10.0), gemm_wl(), mapper="ideal")
    assert r.step_time_s == exact(GEMM_T0)
    assert r.chip_energy_j == exact(9.345957888e-3)
    assert r.power_on_die_w == exact(142.608)


def test_throttle_with_leakage_reaches_the_cap():
    r = evaluate(thermal_hw(0.5, "throttle", leakage_w=10.0), gemm_wl(), mapper="ideal")
    assert r.throttle_factor == at_cap(0.3016409266409266)
    assert r.step_time_s == at_cap(2.172649472e-4)
    assert r.chip_energy_j == at_cap(1.086324736e-2)
    assert r.power_density_w_mm2 == at_cap(0.5)


# --------------------------------------------------------------------------------------
# Which memory power counts: on_die and stacked_3d yes; package_25d and off_package no
# --------------------------------------------------------------------------------------
# mxu 1 x 128 x 128 @ 1 GHz (1.6384e13 MAC/s), 1.0 pJ/MAC; package 10 mm^2.
# Four levels of 1.5 MiB, no links; one 1 MiB weight pinned in each, read once by its own
# GEMV (K = 512, N = 1024: 524,288 MAC, 3.2e-8 s compute each):
#   l0_sram  on_die      8e12 B/s   0.5 pJ/b : 1,048,576 / 8e12 = 1.31072e-7 s ; 8,388,608 b * 0.5  = 4.194304e-6 J
#   l1_3d    stacked_3d  4e12 B/s   1.0 pJ/b : 2.62144e-7 s ; 8.388608e-6 J
#   l2_hbm   package_25d 2e12 B/s   4.0 pJ/b : 5.24288e-7 s ; 3.3554432e-5 J
#   l3_dram  off_package 1e12 B/s  10.0 pJ/b : 1.048576e-6 s ; 8.388608e-5 J
#   compute 4 * 524,288 * 1.0 pJ = 2.097152e-6 J
# T = 1.96608e-6 s ; E_total = 1.32120576e-4 J ; E_die = 2.097152e-6 + 4.194304e-6 + 8.388608e-6 = 1.4680064e-5 J
# P_total = 67.2 W ; P_die = 112/15 = 7.466666666666667 W ; density = 0.7466666666666667 W/mm^2
# (if 2.5D counted: 2.4533 ; if off-package counted: 5.0133 ; if 3D dropped: 0.32 ; all: 6.72)
def four_level_hw(cap: float, policy: str) -> HardwareSpec:
    def lvl(name, bw, e, loc):
        return MemoryLevel(name=name, latency_ns=0.0, staged_through=(), io_included=False,
                           capacity_bytes=1.5 * MiB, bandwidth_bytes_per_s=bw,
                           energy_pj_per_bit=e, stream_efficiency=1.0, location=loc)
    return HardwareSpec(
        name="golden_four_levels",
        meta={"validation": "algebraic heat attribution fixture"},
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 1.0})],
        memory=[lvl("l0_sram", 8e12, 0.5, "on_die"), lvl("l1_3d", 4e12, 1.0, "stacked_3d"),
                lvl("l2_hbm", 2e12, 4.0, "package_25d"), lvl("l3_dram", 1e12, 10.0, "off_package")],
        package=PackageSpec(kind="3d", area_mm2=10.0),
        thermal=ThermalSpec(max_w_per_mm2=cap, policy=policy),
    ).validate()


PINS = {"W0": "l0_sram", "W1": "l1_3d", "W2": "l2_hbm", "W3": "l3_dram"}


def four_weight_wl() -> Workload:
    ops = []
    for i in range(4):
        W = Tensor(f"W{i}", "weight", 1 * MiB, "bf16")
        ops.append(Op(f"gemv{i}", "matmul", "decode", flops=2 * 512 * 1024, compute_fmt="bf16",
                      accesses=(Access(W, read_bytes=W.bytes),), m=1, n=1024, k=512))
    return Workload("golden_four_weights", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=ops)


def test_off_package_and_25d_memory_power_excluded_from_density_3d_included():
    r = evaluate(four_level_hw(1000.0, "ignore"), four_weight_wl(), mapper="ideal", pin=PINS)
    assert {rec.tensor: rec.level for rec in r.residency} == PINS
    assert r.step_time_s == exact(1.96608e-6)
    assert r.chip_energy_j == exact(1.32120576e-4)       # all memory energy is still paid
    assert r.power_w == exact(67.2)
    assert r.power_on_die_w == exact(7.466666666666667)
    assert r.power_density_w_mm2 == exact(0.7466666666666667)


def test_off_package_power_does_not_trigger_a_throttle():
    # Cap 1.0 W/mm^2: the die is at 0.7467 W/mm^2 (would be 6.72 if all memory counted).
    r = evaluate(four_level_hw(1.0, "throttle"), four_weight_wl(), mapper="ideal", pin=PINS)
    assert r.throttle_factor == 1.0
    assert r.step_time_s == exact(1.96608e-6)


def test_throttle_uses_only_die_power():
    # Cap 0.5 W/mm^2 = 5 W on the die: f = 5 / (112/15) = 75/112 = 0.6696428571428571
    # T = 1.96608e-6 / f = 2.9360128e-6 s ; total power then 67.2 * f = 45.0 W
    r = evaluate(four_level_hw(0.5, "throttle"), four_weight_wl(), mapper="ideal", pin=PINS)
    assert r.throttle_factor == at_cap(0.6696428571428571)
    assert r.power_density_w_mm2 == at_cap(0.5)
    assert r.step_time_s == at_cap(2.9360128e-6)
    assert r.power_w == at_cap(45.0)


# --------------------------------------------------------------------------------------
# No thermal limit -> no thermal attribution needed
# --------------------------------------------------------------------------------------
def test_no_thermal_limit_needs_no_link_die_fraction():
    # GEMV with the weight in package_25d HBM reached through a link that has energy;
    # thermal.max_w_per_mm2 = None (no limit stated), no thermal_attribution in meta.
    hw = HardwareSpec(
        name="golden_no_limit",
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5})],
        memory=[
            MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=1 * MiB, bandwidth_bytes_per_s=8e12,
                        energy_pj_per_bit=0.25, stream_efficiency=1.0, location="on_die"),
            MemoryLevel(name="hbm", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=16 * GiB, bandwidth_bytes_per_s=1e12,
                        energy_pj_per_bit=4.0,
                        link="hbm_phy", stream_efficiency=1.0, location="package_25d"),
        ],
        links={"hbm_phy": LinkModel(name="hbm_phy", latency_ns=0.0, kind="interposer_25d",
                                    energy_pj_per_bit=1.5, activity=0.5)},
        package=PackageSpec(area_mm2=100.0),
        thermal=ThermalSpec(max_w_per_mm2=None),        # spec.py: None = no limit stated
    ).validate()
    r = evaluate(hw, gemv_wl(), mapper="ideal")
    # Same GEMV as test_golden_roofline: 3.3554432e-5 s, 1.484816384e-3 J.
    assert r.step_time_s == exact(3.3554432e-5)
    assert r.chip_energy_j == exact(1.484816384e-3)
    assert r.throttle_factor == 1.0


# --------------------------------------------------------------------------------------
# spec.py: max_w_per_mm2 None = "no limit stated (report says thermal unchecked)"
# --------------------------------------------------------------------------------------
def test_no_cap_means_thermal_unchecked():
    r = evaluate(thermal_hw(None, "throttle"), gemm_wl(), mapper="ideal")
    assert r.thermal_checked is False
    assert r.throttle_factor == 1.0
    assert r.feasible is True
    assert r.step_time_s == exact(GEMM_T0)


def test_cap_means_thermal_checked():
    r = evaluate(thermal_hw(2.0, "throttle"), gemm_wl(), mapper="ideal")
    assert r.thermal_checked is True
