"""Golden residency tests: where each tensor lives, and what that costs.

Contract: each tensor goes to the nearest memory level with remaining (per-chip) capacity,
in priority order recurrent_state, kv_cache, activation, then the rest (weights) by
bytes moved per step / resident bytes. A tensor that fits nowhere is an error. A tensor
is charged only at its home level: never a nearer level's bandwidth or energy. Each
access costs bytes * 8 * (level pJ/bit + pJ/bit of the link the level is reached through).

Hardware ("golden_residency")
-----------------------------
mxu : systolic 1 x 128 x 128 @ 1 GHz, bf16 1 MAC/PE/cycle (peak 1.6384e13 MAC/s), 0.5 pJ/MAC
sram: capacity per test (default 1 MiB), 8e12 B/s, 0.25 pJ/bit, through sram_bus (0.1 pJ/bit)
hbm : capacity per test (default 64 MiB), 1e12 B/s, 4.0 pJ/bit, through hbm_phy (1.5 pJ/bit)
Both levels stream_efficiency 1.0 (spec.py: required for any level with traffic).
Links not rate-limited (lanes = 0). No leakage, no latency.
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import EvaluationError, evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, PackageSpec

KiB = 2**10
MiB = 2**20


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def residency_hw(sram_bytes: float = 1 * MiB, hbm_bytes: float = 64 * MiB) -> HardwareSpec:
    return HardwareSpec(
        name="golden_residency",
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5})],
        memory=[
            MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=sram_bytes, bandwidth_bytes_per_s=8e12,
                        energy_pj_per_bit=0.25, link="sram_bus", stream_efficiency=1.0, location="on_die"),
            MemoryLevel(name="hbm", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=hbm_bytes, bandwidth_bytes_per_s=1e12,
                        energy_pj_per_bit=4.0, link="hbm_phy", stream_efficiency=1.0,
                        location="package_25d"),
        ],
        links={
            "sram_bus": LinkModel(name="sram_bus", latency_ns=0.0, kind="wire_2d", energy_pj_per_bit=0.1, activity=0.5),
            "hbm_phy": LinkModel(name="hbm_phy", latency_ns=0.0, kind="interposer_25d", energy_pj_per_bit=1.5,
                                 activity=0.5),
        },
        package=PackageSpec(area_mm2=100.0),
        meta={"thermal_attribution": {"link_die_fraction": 0.0, "source": "golden: unused, no thermal limit"}},
    ).validate()


def gemv_op(name: str, W: Tensor, K: int, N: int, x: Tensor = None, y: Tensor = None, reads: int = 1) -> Op:
    """GEMV(s) reading weight W ``reads`` times (count = reads identical GEMVs)."""
    acc = []
    if x is not None:
        acc.append(Access(x, read_bytes=x.bytes))
    acc.append(Access(W, read_bytes=reads * W.bytes))
    if y is not None:
        acc.append(Access(y, write_bytes=y.bytes))
    return Op(name, "matmul", "decode", flops=2 * K * N * reads, compute_fmt="bf16",
              accesses=tuple(acc), m=1, n=N, k=K, count=reads)


def wl_of(*ops: Op) -> Workload:
    return Workload("golden_residency", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=list(ops))


def homes(r) -> dict:
    return {rec.tensor: rec.level for rec in r.residency}


# --------------------------------------------------------------------------------------
# A weight that doesn't fit level 0 lands in level 1 and pays level-1 + link energy exactly
# --------------------------------------------------------------------------------------
# W = 1024 x 1024 bf16 = 2,097,152 B (2 MiB) > 1 MiB sram  -> hbm
# x = y = 1024 * 2 = 2,048 B (activations, placed first)    -> sram
# energy:
#   memory:hbm   2,097,152 B * 8 = 16,777,216 b * 4.0 pJ = 67,108,864 pJ = 6.7108864e-5 J
#   link:hbm_phy 16,777,216 b * 1.5 pJ                    = 25,165,824 pJ = 2.5165824e-5 J
#   memory:sram  4,096 B * 8 = 32,768 b * 0.25 pJ         = 8,192 pJ      = 8.192e-9 J
#   link:sram_bus 32,768 b * 0.1 pJ                       = 3,276.8 pJ    = 3.2768e-9 J
#   compute:mxu  1,048,576 MAC * 0.5 pJ                   = 524,288 pJ    = 5.24288e-7 J
#   total                                                                 = 9.28104448e-5 J
# time: hbm 2,097,152 / 1e12 = 2.097152e-6 s (compute 6.4e-8 s, sram 5.12e-10 s)
def test_weight_too_big_for_level0_lands_in_level1_and_pays_level1_plus_link():
    W = Tensor("W", "weight", 1024 * 1024 * 2, "bf16")
    x = Tensor("x", "activation", 2048, "bf16", shared_across_batch=False)
    y = Tensor("y", "activation", 2048, "bf16", shared_across_batch=False)
    r = evaluate(residency_hw(), wl_of(gemv_op("gemv", W, 1024, 1024, x, y)), mapper="ideal")
    assert homes(r) == {"x": "sram", "y": "sram", "W": "hbm"}
    op = r.ops[0]
    # Never charged a nearer level: sram carries only x and y.
    assert op.bytes_by_level.get("sram", 0.0) == exact(4_096)
    assert op.bytes_by_level.get("hbm", 0.0) == exact(2_097_152)
    e = r.energy_by_component
    assert e.get("memory:hbm", 0.0) == exact(6.7108864e-5)
    assert e.get("link:hbm_phy", 0.0) == exact(2.5165824e-5)
    assert e.get("memory:sram", 0.0) == exact(8.192e-9)
    assert e.get("link:sram_bus", 0.0) == exact(3.2768e-9)
    assert e.get("compute:mxu", 0.0) == exact(5.24288e-7)
    assert r.chip_energy_j == exact(9.28104448e-5)
    assert op.time_s == exact(2.097152e-6)
    assert op.bound_by == "memory:hbm"


# W = 512 x 512 bf16 = 524,288 B; x = y = 1,024 B: all fit the 1 MiB sram (526,336 B).
#   memory:sram   526,336 B * 8 = 4,210,688 b * 0.25 pJ = 1,052,672 pJ = 1.052672e-6 J
#   link:sram_bus 4,210,688 b * 0.1 pJ                  = 421,068.8 pJ = 4.210688e-7 J
#   compute       262,144 MAC * 0.5 pJ                  = 131,072 pJ   = 1.31072e-7 J
#   total 1.6048128e-6 J ; nothing at hbm.
def test_weight_that_fits_level0_stays_there_and_pays_level0_plus_link():
    W = Tensor("W", "weight", 512 * 512 * 2, "bf16")
    x = Tensor("x", "activation", 1024, "bf16", shared_across_batch=False)
    y = Tensor("y", "activation", 1024, "bf16", shared_across_batch=False)
    r = evaluate(residency_hw(), wl_of(gemv_op("gemv", W, 512, 512, x, y)), mapper="ideal")
    assert homes(r) == {"x": "sram", "y": "sram", "W": "sram"}
    e = r.energy_by_component
    assert e.get("memory:sram", 0.0) == exact(1.052672e-6)
    assert e.get("link:sram_bus", 0.0) == exact(4.210688e-7)
    assert e.get("memory:hbm", 0.0) == 0.0
    assert e.get("link:hbm_phy", 0.0) == 0.0
    assert r.chip_energy_j == exact(1.6048128e-6)


def test_tensor_exactly_filling_level0_fits():
    # W = 1 MiB = sram capacity exactly ("remaining capacity" >= bytes -> fits).
    W = Tensor("W", "weight", 1 * MiB, "bf16")
    r = evaluate(residency_hw(), wl_of(gemv_op("gemv", W, 512, 1024)), mapper="ideal")
    assert homes(r) == {"W": "sram"}


# --------------------------------------------------------------------------------------
# Priority: recurrent_state, kv_cache, activation, then weights (whatever their traffic)
# --------------------------------------------------------------------------------------
# Four 256 KiB tensors. Ops list them in reverse priority order, and the weight is read 8x
# (traffic/byte 8, highest of all), so neither list order nor traffic can explain the
# expected placement; only the class priority can.
#   sram 384 KiB (1.5 x 256): R                -> sram (128 KiB left; nothing else fits)
#   sram 640 KiB (2.5 x 256): R, KV            -> sram
#   sram 896 KiB (3.5 x 256): R, KV, A         -> sram ; W -> hbm
@pytest.mark.parametrize("sram_kib, in_sram", [
    (384, {"R"}),
    (640, {"R", "KV"}),
    (896, {"R", "KV", "A"}),
])
def test_class_priority_recurrent_kv_activation_then_weights(sram_kib, in_sram):
    B = 256 * KiB                                   # 262,144 B = 256 x 512 bf16
    R = Tensor("R", "recurrent_state", B, "fp32", shared_across_batch=False)
    KV = Tensor("KV", "kv_cache", B, "bf16", shared_across_batch=False)
    A = Tensor("A", "activation", B, "bf16", shared_across_batch=False)
    W = Tensor("W", "weight", B, "bf16")
    ops = [
        gemv_op("uses_w", W, 256, 512, reads=8),
        Op("uses_a", "matmul", "decode", flops=2 * 256 * 512, compute_fmt="bf16",
           accesses=(Access(A, read_bytes=B),), m=1, n=512, k=256),
        Op("uses_kv", "matmul", "decode", flops=2 * 256 * 512, compute_fmt="bf16",
           accesses=(Access(KV, read_bytes=B),), m=1, n=512, k=256),
        Op("uses_r", "matmul", "decode", flops=2 * 256 * 512, compute_fmt="bf16",
           accesses=(Access(R, read_bytes=B, write_bytes=B),), m=1, n=512, k=256),
    ]
    r = evaluate(residency_hw(sram_bytes=sram_kib * KiB), wl_of(*ops), mapper="ideal")
    h = homes(r)
    assert {t for t, lvl in h.items() if lvl == "sram"} == in_sram, h
    assert {t for t, lvl in h.items() if lvl == "hbm"} == {"R", "KV", "A", "W"} - in_sram, h


# --------------------------------------------------------------------------------------
# Weights: by bytes read per step / resident bytes (not by list order, not by raw traffic)
# --------------------------------------------------------------------------------------
def test_weights_ordered_by_traffic_per_byte():
    # Three 256 KiB weights read 1x, 2x and 4x per step; sram 640 KiB holds two.
    # traffic/byte: W1 = 1, W3 = 2, W2 = 4 -> W2 and W3 in sram, W1 in hbm (W1 is listed first).
    B = 256 * KiB
    W1 = Tensor("W1", "weight", B, "bf16")
    W2 = Tensor("W2", "weight", B, "bf16")
    W3 = Tensor("W3", "weight", B, "bf16")
    ops = [gemv_op("o1", W1, 256, 512, reads=1), gemv_op("o3", W3, 256, 512, reads=2),
           gemv_op("o2", W2, 256, 512, reads=4)]
    r = evaluate(residency_hw(sram_bytes=640 * KiB), wl_of(*ops), mapper="ideal")
    assert homes(r) == {"W1": "hbm", "W2": "sram", "W3": "sram"}


def test_weights_ordered_by_ratio_not_by_raw_traffic():
    # Wsmall: 128 KiB read 4x  -> 512 KiB/step, ratio 4
    # Wbig  : 512 KiB read 2x  -> 1 MiB/step,   ratio 2
    # sram 600 KiB cannot hold both (640 KiB).
    #   by ratio  : Wsmall first (128 KiB), Wbig does not fit the 472 KiB left -> hbm
    #   by traffic: Wbig first, Wsmall does not fit the 88 KiB left            -> (wrong)
    Ws = Tensor("Wsmall", "weight", 128 * KiB, "bf16")     # 256 x 256 bf16
    Wb = Tensor("Wbig", "weight", 512 * KiB, "bf16")       # 512 x 512 bf16
    ops = [gemv_op("big", Wb, 512, 512, reads=2), gemv_op("small", Ws, 256, 256, reads=4)]
    r = evaluate(residency_hw(sram_bytes=600 * KiB), wl_of(*ops), mapper="ideal")
    assert homes(r) == {"Wsmall": "sram", "Wbig": "hbm"}


# --------------------------------------------------------------------------------------
# Capacity overflow is an error, never a silent spill to "somewhere"
# --------------------------------------------------------------------------------------
def test_tensor_larger_than_every_level_is_an_error():
    # 128 MiB weight; sram 1 MiB, hbm 64 MiB.
    W = Tensor("W_huge", "weight", 128 * MiB, "bf16")
    with pytest.raises(EvaluationError) as ei:
        evaluate(residency_hw(), wl_of(gemv_op("gemv", W, 8192, 8192)), mapper="ideal")
    assert "W_huge" in str(ei.value)


def test_remaining_capacity_overflow_is_an_error():
    # sram 1 MiB, hbm 3 MiB. W1 = W2 = 2 MiB: each fits hbm alone, not together, and
    # neither fits sram. Total capacity (4 MiB) equals total bytes, so only an
    # accounting of *remaining* capacity per level catches it.
    W1 = Tensor("W1", "weight", 2 * MiB, "bf16")
    W2 = Tensor("W2", "weight", 2 * MiB, "bf16")
    hw = residency_hw(sram_bytes=1 * MiB, hbm_bytes=3 * MiB)
    with pytest.raises(EvaluationError):
        evaluate(hw, wl_of(gemv_op("a", W1, 1024, 1024), gemv_op("b", W2, 1024, 1024)), mapper="ideal")


# --------------------------------------------------------------------------------------
# ir.py: a tensor accessed by several ops is resident once; traffic counts per access
# --------------------------------------------------------------------------------------
# W (2 MiB) read by two passes of a looped layer -> hbm holds 2,097,152 B once,
# moves 2 x 2,097,152 = 4,194,304 B.
#   energy per pass 9.2798976e-5 J (6.7108864e-5 hbm + 2.5165824e-5 hbm_phy + 5.24288e-7 compute)
#   -> 1.85597952e-4 J ; time 2 x 2.097152e-6 = 4.194304e-6 s
def test_tensor_shared_by_two_ops_is_resident_once_and_trafficked_twice():
    W = Tensor("W", "weight", 1024 * 1024 * 2, "bf16")
    r = evaluate(residency_hw(), wl_of(gemv_op("pass1", W, 1024, 1024), gemv_op("pass2", W, 1024, 1024)),
                 mapper="ideal")
    lv = {l.name: l for l in r.levels}
    assert lv["hbm"].used_bytes == exact(2_097_152)
    assert lv["hbm"].n_tensors == 1
    assert lv["hbm"].bytes_moved == exact(4_194_304)
    assert r.chip_energy_j == exact(1.85597952e-4)
    assert r.step_time_s == exact(4.194304e-6)


# --------------------------------------------------------------------------------------
# spec.py: a per_unit level states capacity and bandwidth PER INSTANCE; the evaluator
# aggregates over the unit count
# --------------------------------------------------------------------------------------
# mxu count 4 (4 x 16,384 MAC/cycle @ 1 GHz = 6.5536e13 MAC/s); "smem" per_unit 256 KiB at
# 1e12 B/s per instance -> 1 MiB at 4e12 B/s per chip. W = 768 KiB (384 x 1024 bf16) fits only
# the aggregate: homed in smem, time = 786,432 B / 4e12 = 1.96608e-7 s (compute 6e-9 s).
# (Per instance only, W would go to hbm: 786,432 / 1e12 = 7.86432e-7 s.)
def test_per_unit_level_is_aggregated_over_the_unit_count():
    hw = HardwareSpec(
        name="golden_per_unit",
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=4, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5})],
        memory=[
            MemoryLevel(name="smem", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=256 * KiB, bandwidth_bytes_per_s=1e12,
                        energy_pj_per_bit=0.25, stream_efficiency=1.0, scope="per_unit"),
            MemoryLevel(name="hbm", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=64 * MiB, bandwidth_bytes_per_s=1e12,
                        energy_pj_per_bit=4.0, stream_efficiency=1.0),
        ],
        package=PackageSpec(area_mm2=100.0),
    ).validate()
    W = Tensor("W", "weight", 768 * KiB, "bf16")
    r = evaluate(hw, wl_of(gemv_op("gemv", W, 384, 1024)), mapper="ideal")
    assert homes(r) == {"W": "smem"}
    assert r.ops[0].time_s == exact(1.96608e-7)
