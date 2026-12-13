"""Golden fusion tests: FlashAttention-style fused attention vs the unfused kernels.

Contract: transient tensors inside a fused group (whose pattern HardwareSpec.fusion allows)
are charged only at the nearest level and take no capacity; unfused, they round-trip to
their home level. Workload fusion groups with no fusion spec are an error.

Hardware ("golden_fusion")
--------------------------
mxu : systolic 1 x 128 x 128 @ 1 GHz, bf16 1 MAC/PE/cycle (1.6384e13 MAC/s), 0.5 pJ/MAC
vpu : vector 1 unit @ 1 GHz, rates compare/exp/add/div 64 per cycle, 0.1 pJ per element-op
sram: 4 KiB (smaller than any tensor here), 8e12 B/s, 0.25 pJ/bit, no link, on_die
hbm : 1 GiB, 1e12 B/s, 4.0 pJ/bit, through hbm_phy (1.5 pJ/bit), package_25d
both levels stream_efficiency 1.0; fusion.patterns given per test, with fusion.overlap
{attn: true} whenever patterns are given (spec.py requires it for fused patterns; no fused
kernel *time* is asserted here, so no expected value depends on it).

Workload: one head, 256 queries x 256 keys, head dim 128, bf16, fusion_group "L0.attn"
  Q, O (activation)  256*128*2 = 65,536 B each
  K, V (kv_cache)    65,536 B each
  S = QK^T  (activation, transient) 256*256*2 = 131,072 B
  P = softmax(S) (activation, transient)        131,072 B
  qk      : matmul m=256 n=256 k=128, reads Q, K, writes S
  softmax : vector 65,536 elements x {compare, exp, add, div}, reads S, writes P
  pv      : matmul m=256 n=128 k=256, reads P, V, writes O
Each transient is written once and read once, so its round trip is 2 x its size:
  RT = 2 * 131,072 (S) + 2 * 131,072 (P) = 524,288 B
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import EvaluationError, evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, FusionSpec, HardwareSpec, LinkModel, MemoryLevel, PackageSpec

KiB = 2**10
GiB = 2**30


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def fusion_hw(patterns, launch_overhead_us=None) -> HardwareSpec:
    # spec.py: ComputeUnit.launch_overhead_us = fixed cost per kernel launch on that unit (a fused
    # group is one kernel). Passed only when a test states it, the same on both units, so the
    # traffic/energy tests do not depend on that (newer) field.
    launch = {} if launch_overhead_us is None else {"launch_overhead_us": launch_overhead_us}
    return HardwareSpec(
        name="golden_fusion",
        compute=[
            ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                        macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5}, **launch),
            ComputeUnit(name="vpu", kind="vector", count=1, freq_ghz=1.0,
                        vector_rates={"compare": 64.0, "exp": 64.0, "add": 64.0, "div": 64.0},
                        energy_pj_per_vector_op={"compare": 0.1, "exp": 0.1, "add": 0.1, "div": 0.1}, **launch),
        ],
        memory=[
            MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=4 * KiB, bandwidth_bytes_per_s=8e12,
                        energy_pj_per_bit=0.25, stream_efficiency=1.0, location="on_die"),
            MemoryLevel(name="hbm", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=1 * GiB, bandwidth_bytes_per_s=1e12,
                        energy_pj_per_bit=4.0, link="hbm_phy", stream_efficiency=1.0,
                        location="package_25d"),
        ],
        links={"hbm_phy": LinkModel(name="hbm_phy", latency_ns=0.0, kind="interposer_25d",
                                    energy_pj_per_bit=1.5, activity=0.5)},
        package=PackageSpec(area_mm2=100.0),
        # spec.py: FusionSpec.overlap is required for each fused pattern, never assumed.
        # FlashAttention overlaps memory and compute. The fused tests check bytes and energy,
        # not time, so this choice does not enter any expected value.
        fusion=FusionSpec(patterns=patterns, source="golden: fusion policy",
                          **({} if patterns is None else {"overlap": {"attn": True}})),
        meta={"thermal_attribution": {"link_die_fraction": 0.0, "source": "golden: unused, no thermal limit"}},
    ).validate()


def attention_wl(group="L0.attn") -> Workload:
    Q = Tensor("Q", "activation", 65_536, "bf16", shared_across_batch=False)
    K = Tensor("K", "kv_cache", 65_536, "bf16", shared_across_batch=False)
    V = Tensor("V", "kv_cache", 65_536, "bf16", shared_across_batch=False)
    O = Tensor("O", "activation", 65_536, "bf16", shared_across_batch=False)
    S = Tensor("S", "activation", 131_072, "bf16", shared_across_batch=False, transient=True)
    P = Tensor("P", "activation", 131_072, "bf16", shared_across_batch=False, transient=True)
    n = 256 * 256
    ops = [
        Op("qk", "matmul", "prefill", flops=2 * 256 * 256 * 128, compute_fmt="bf16",
           accesses=(Access(Q, read_bytes=Q.bytes), Access(K, read_bytes=K.bytes), Access(S, write_bytes=S.bytes)),
           m=256, n=256, k=128, layer=0, fusion_group=group),
        Op("softmax", "vector", "prefill", flops=4 * n, compute_fmt="bf16",
           accesses=(Access(S, read_bytes=S.bytes), Access(P, write_bytes=P.bytes)),
           vector_ops={"compare": n, "exp": n, "add": n, "div": n}, m=256, n=256, layer=0, fusion_group=group),
        Op("pv", "matmul", "prefill", flops=2 * 256 * 128 * 256, compute_fmt="bf16",
           accesses=(Access(P, read_bytes=P.bytes), Access(V, read_bytes=V.bytes), Access(O, write_bytes=O.bytes)),
           m=256, n=128, k=256, layer=0, fusion_group=group),
    ]
    return Workload("golden_attention", "prefill", batch=1, seq_len=256, tokens_per_step=256, ops=ops)


def level_bytes(r) -> dict:
    out = {}
    for o in r.ops:
        for lvl, b in o.bytes_by_level.items():
            out[lvl] = out.get(lvl, 0.0) + b
    return out


RT = 524_288
# Unfused: everything is homed in hbm (nothing fits the 4 KiB sram):
#   hbm = Q 65,536 + K 65,536 + S 2*131,072 + P 2*131,072 + V 65,536 + O 65,536 = 786,432 B; sram 0
# Fused: S and P stay in sram, the rest in hbm:
#   hbm = 4 * 65,536 = 262,144 B ; sram = RT = 524,288 B
# Energy:
#   compute (same both ways): mxu 2 * 8,388,608 MAC * 0.5 pJ = 8.388608e-6 J
#                             vpu 4 * 65,536 * 0.1 pJ       = 2.62144e-8 J
#   unfused memory: 786,432 B * 8 * (4.0 + 1.5) pJ = 3.4603008e-5 J -> total 4.30178304e-5 J
#   fused memory  : 262,144 B * 8 * 5.5 pJ = 1.1534336e-5 J
#                 + 524,288 B * 8 * 0.25 pJ = 1.048576e-6 J        -> total 2.09977344e-5 J
#   difference = RT * 8 * (5.5 - 0.25) pJ = 524,288 * 8 * 5.25 pJ = 2.2020096e-5 J


def test_fused_vs_unfused_traffic_differs_by_exactly_the_transient_round_trip():
    unf = evaluate(fusion_hw(("none",)), attention_wl(), mapper="ideal")
    fus = evaluate(fusion_hw(("attn",)), attention_wl(), mapper="ideal")
    bu, bf = level_bytes(unf), level_bytes(fus)
    assert bu.get("hbm", 0.0) == exact(786_432)
    assert bu.get("sram", 0.0) == 0.0
    assert bf.get("hbm", 0.0) == exact(262_144)
    assert bf.get("sram", 0.0) == exact(RT)
    assert bu["hbm"] - bf["hbm"] == exact(RT)
    # Report.levels agrees with the per-op table.
    lu = {l.name: l.bytes_moved for l in unf.levels}
    lf = {l.name: l.bytes_moved for l in fus.levels}
    assert lu["hbm"] - lf["hbm"] == exact(RT)
    assert lf["sram"] - lu["sram"] == exact(RT)


def test_fused_vs_unfused_energy_differs_by_the_round_trip_priced_at_hbm_minus_sram():
    unf = evaluate(fusion_hw(("none",)), attention_wl(), mapper="ideal")
    fus = evaluate(fusion_hw(("attn",)), attention_wl(), mapper="ideal")
    assert unf.chip_energy_j == exact(4.30178304e-5)
    assert fus.chip_energy_j == exact(2.09977344e-5)
    assert unf.chip_energy_j - fus.chip_energy_j == exact(2.2020096e-5)


def test_transients_take_no_capacity_when_fused_and_are_homed_when_not():
    unf = evaluate(fusion_hw(("none",)), attention_wl(), mapper="ideal")
    fus = evaluate(fusion_hw(("attn",)), attention_wl(), mapper="ideal")
    hu = {rec.tensor: rec.level for rec in unf.residency}
    hf = {rec.tensor: rec.level for rec in fus.residency}
    assert hu["S"] == hu["P"] == "hbm"
    assert hf.get("S") != "hbm" and hf.get("P") != "hbm"
    used_u = {l.name: l.used_bytes for l in unf.levels}
    used_f = {l.name: l.used_bytes for l in fus.levels}
    # hbm holds Q, K, V, O (262,144 B) when fused, plus S, P (262,144 B) when not.
    assert used_f["hbm"] == exact(262_144)
    assert used_u["hbm"] == exact(524_288)
    assert used_f["sram"] == 0.0                 # the 4 KiB sram "holds" S and P at no capacity


def test_unfused_attention_time_is_the_serial_sum_of_its_kernels():
    # qk     : max(8,388,608 MAC / 1.6384e13 = 5.12e-7, 262,144 B / 1e12 = 2.62144e-7) = 5.12e-7 s
    # softmax: max(4 * 65,536 / (64 * 1e9) = 4.096e-6, 262,144 / 1e12)              = 4.096e-6 s
    # pv     : max(5.12e-7, 262,144 / 1e12)                                           = 5.12e-7 s
    # in list order (no deps given), no concurrency declared: 5.12e-6 s
    unf = evaluate(fusion_hw(("none",)), attention_wl(), mapper="ideal")
    t = {o.name: o.time_s for o in unf.ops}
    assert t == {"qk": exact(5.12e-7), "softmax": exact(4.096e-6), "pv": exact(5.12e-7)}
    assert unf.step_time_s == exact(5.12e-6)
    assert sum(unf.time_by_component.values()) == exact(unf.step_time_s)


def test_group_whose_pattern_is_not_listed_is_not_fused():
    # patterns ("mlp",) do not include "attn": identical to ("none",).
    unf = evaluate(fusion_hw(("none",)), attention_wl(), mapper="ideal")
    other = evaluate(fusion_hw(("mlp",)), attention_wl(), mapper="ideal")
    assert level_bytes(other).get("hbm", 0.0) == exact(786_432)
    assert other.chip_energy_j == exact(unf.chip_energy_j)


def test_fusion_groups_without_a_fusion_spec_are_an_error():
    with pytest.raises(EvaluationError):
        evaluate(fusion_hw(None), attention_wl(), mapper="ideal")


# --------------------------------------------------------------------------------------
# spec.py: ComputeUnit.launch_overhead_us ("a fused group is one kernel"; None = not stated);
# evaluate(launch_mode="graph") = one launch per step.
# --------------------------------------------------------------------------------------
def test_unstated_launch_overhead_is_reported_not_charged():
    # No silent fallbacks -> not modelling it must show in the result
    # (Report.warnings or Report.excludes).
    r = evaluate(fusion_hw(("none",)), attention_wl(), mapper="ideal")
    assert r.launch_overhead_s == 0.0
    assert any("launch" in w.lower() for w in list(r.warnings) + list(r.excludes)), (r.warnings, r.excludes)


@pytest.mark.parametrize("patterns, mode", [
    (("attn",), "eager"),     # one fused kernel -> one launch
    (("none",), "graph"),     # CUDA-graph style -> one launch per step
], ids=["fused-eager", "unfused-graph"])
def test_one_launch_costs_exactly_one_overhead(patterns, mode):
    # 5 us per launch, one launch per step, nothing before it to hide behind -> 5e-6 s
    r = evaluate(fusion_hw(patterns, launch_overhead_us=5.0), attention_wl(), mapper="ideal", launch_mode=mode)
    assert r.launch_overhead_s == exact(5e-6)


def test_unfused_eager_pays_more_launch_overhead_than_fused():
    # Three launches: more than one launch (5 us), at most three (15 us), and more than fused.
    unf = evaluate(fusion_hw(("none",), launch_overhead_us=5.0), attention_wl(), mapper="ideal", launch_mode="eager")
    fus = evaluate(fusion_hw(("attn",), launch_overhead_us=5.0), attention_wl(), mapper="ideal", launch_mode="eager")
    assert 5e-6 < unf.launch_overhead_s <= 15e-6 * (1 + 1e-12)
    assert unf.launch_overhead_s > fus.launch_overhead_s


def test_unfused_eager_launch_overhead_is_asynchronous():
    # Contract: launches are issued
    # back to back by the host and overlap the previous kernel's execution, so launch i > 1
    # exposes only max(0, launch - t_kernel(i-1)). Kernel times here (ideal mapper, by hand in
    # attention_wl): 0.512 us and 4.096 us for the first two kernels. Exposed launch time:
    #   5 + max(0, 5 - 0.512) + max(0, 5 - 4.096) = 5 + 4.488 + 0.904 = 10.392 us.
    r = evaluate(fusion_hw(("none",), launch_overhead_us=5.0), attention_wl(), mapper="ideal", launch_mode="eager")
    assert r.launch_overhead_s == exact(10.392e-6)
