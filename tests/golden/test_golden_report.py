"""Golden report tests: provenance, validation labels, and the analytic systolic mapper.

Contract
--------
* Report carries provenance: every ``source`` string used, the git SHA, the config and
  the tool versions;
* every op is labelled validated / calibrated / first-order-unvalidated;
* mapper "analytic", systolic R x C, weight-stationary: ceil(K/R) * ceil(N/C) tiles, each
  ~ M + R + C cycles (M rows streamed, R + C fill/drain), plus a weight load of R cycles
  per tile unless double-buffered. How tiles follow each other is now a stated unit property,
  ``ComputeUnit.fold_pipelining`` (spec.py: required by the analytic mapper).
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import (ComputeUnit, HardwareSpec, Interconnect, LinkModel, MemoryLevel, PackageSpec,
                             SystemSpec, ThermalSpec)

MiB = 2**20
GiB = 2**30
LABELS = {"validated", "calibrated", "first-order-unvalidated"}
REPO = Path(__file__).resolve().parents[2]


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


SOURCES = {
    "unit": "golden-src: mxu datasheet table 3",
    "vpu": "golden-src: vpu datasheet table 4",
    "sram": "golden-src: sram compiler run 17",
    "hbm": "golden-src: hbm3 datasheet p.12",
    "link": "golden-src: interposer phy paper",
    "package": "golden-src: package drawing rev B",
    "thermal": "golden-src: cooling solution spec",
    "attribution": "golden-src: PHY dissipation split",
    "interconnect": "golden-src: ring link datasheet",
}


def report_hw(efficiency=None) -> HardwareSpec:
    return HardwareSpec(
        name="golden_report",
        compute=[
            ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                        macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5},
                        efficiency=dict(efficiency or {}), source=SOURCES["unit"]),
            ComputeUnit(name="vpu", kind="vector", count=1, freq_ghz=1.0, vector_rates={"add": 64.0},
                        energy_pj_per_vector_op={"add": 0.1}, source=SOURCES["vpu"]),
        ],
        memory=[
            MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=1 * MiB, bandwidth_bytes_per_s=8e12,
                        energy_pj_per_bit=0.25,
                        stream_efficiency=1.0, access_granularity_bytes=4.0, random_access_efficiency=1.0,
                        location="on_die", source=SOURCES["sram"]),
            MemoryLevel(name="hbm", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=16 * GiB, bandwidth_bytes_per_s=1e12,
                        energy_pj_per_bit=4.0,
                        link="hbm_phy", stream_efficiency=1.0, access_granularity_bytes=64.0,
                        random_access_efficiency=0.5, location="package_25d", source=SOURCES["hbm"]),
        ],
        links={"hbm_phy": LinkModel(name="hbm_phy", latency_ns=0.0, kind="interposer_25d", energy_pj_per_bit=1.5,
                                    activity=0.5, leakage_w_per_lane=0.0,
                                    source=SOURCES["link"])},
        package=PackageSpec(kind="2.5d", area_mm2=100.0, source=SOURCES["package"]),
        thermal=ThermalSpec(max_w_per_mm2=10.0, policy="throttle", source=SOURCES["thermal"]),
        system=SystemSpec(chips=2, interconnect=Interconnect(
            topology="ring", link_bandwidth_bytes_per_s=1e11, links_per_chip=1, energy_pj_per_bit=5.0,
            latency_us=1.0, idle_w_per_port=0.0, source=SOURCES["interconnect"])),
        meta={"validation": "algebraic roofline fixture", "thermal_attribution": {"link_die_fraction": 0.5, "source": SOURCES["attribution"]}},
    ).validate()


def gemv_op(K=4096, N=4096) -> Op:
    W = Tensor("W", "weight", K * N * 2, "bf16")
    x = Tensor("x", "activation", K * 2, "bf16", shared_across_batch=False)
    y = Tensor("y", "activation", N * 2, "bf16", shared_across_batch=False)
    return Op("gemv", "matmul", "decode", flops=2 * K * N, compute_fmt="bf16",
              accesses=(Access(x, read_bytes=x.bytes), Access(W, read_bytes=W.bytes), Access(y, write_bytes=y.bytes)),
              m=1, n=N, k=K)


def mixed_wl() -> Workload:
    """A matmul, a vector op, a gather and a collective: one of each kind."""
    y = Tensor("y", "activation", 4096 * 2, "bf16", shared_across_batch=False)
    z = Tensor("z", "activation", 4096 * 2, "bf16", shared_across_batch=False)
    table = Tensor("table", "embedding_table", 50_000 * 8192, "bf16")
    h = Tensor("h", "activation", 8192, "bf16", shared_across_batch=False)
    ops = [
        Op("embed", "gather", "decode", flops=0.0, compute_fmt="bf16",
           accesses=(Access(table, read_bytes=8192), Access(h, write_bytes=8192)),
           gather_rows=1, gather_row_bytes=8192),
        gemv_op(),
        Op("residual", "vector", "decode", flops=4096, compute_fmt="bf16",
           accesses=(Access(y, read_bytes=y.bytes), Access(z, write_bytes=z.bytes)), vector_ops={"add": 4096},
           m=1, n=4096),
        Op("tp_allreduce", "collective", "decode", flops=0.0, compute_fmt="bf16",
           collective="all_reduce", collective_bytes=2 * (2 - 1) / 2 * 8192),
    ]
    return Workload("golden_mixed", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=ops,
                    meta={"chips": 2, "hf_repo": "golden/no-such-model", "revision": "golden-rev-42",
                          "collectives": {"tp_allreduce": {"group_size": 2, "payload_bytes": 8192, "axis": "tp"}}})


# --------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------
def test_provenance_carries_every_spec_source_string_used():
    # Sources on the spec's own objects: units, levels, link, package, thermal, interconnect.
    r = evaluate(report_hw(), mixed_wl(), mapper="ideal")
    dumped = json.dumps(r.provenance, default=str)
    missing = [k for k, s in SOURCES.items() if k != "attribution" and s not in dumped]
    assert not missing, f"sources missing from Report.provenance: {missing}"


def test_provenance_carries_the_thermal_attribution_source():
    r = evaluate(report_hw(), mixed_wl(), mapper="ideal")
    assert r.options.get("link_die_fraction") == 0.5
    assert SOURCES["attribution"] in json.dumps(r.provenance, default=str)


def test_provenance_has_git_sha_config_and_tool_versions():
    r = evaluate(report_hw(), mixed_wl(), mapper="ideal")
    dumped = json.dumps(r.provenance, default=str)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    assert sha and sha[:7] in dumped, "git SHA not in provenance"
    assert platform.python_version() in dumped, "python version not in provenance"
    assert "golden_report" in json.dumps(r.provenance.get("hardware"), default=str)
    assert "golden-rev-42" in dumped                                   # workload config provenance
    # and it survives serialization of the whole report
    assert SOURCES["hbm"] in r.to_json()


# --------------------------------------------------------------------------------------
# Validation labels
# --------------------------------------------------------------------------------------
def statuses(models) -> set:
    return {v["status"] for v in models.values() if isinstance(v, dict) and "status" in v}


def test_every_op_carries_a_validation_label():
    r = evaluate(report_hw(), mixed_wl(), mapper="ideal")
    assert {o.name for o in r.ops} == {"embed", "gemv", "residual", "tp_allreduce"}
    for o in r.ops:
        s = statuses(o.models)
        assert s, f"op {o.name} has no validation label"
        assert s <= LABELS, (o.name, s)
    assert statuses(r.model_status) <= LABELS


def test_ideal_mapper_is_labelled_first_order_unvalidated():
    r = evaluate(report_hw(), Workload("g", "decode", 1, 1, 1, ops=[gemv_op()]), mapper="ideal")
    o = r.ops[0]
    mapping = [v for k, v in o.models.items() if k.startswith("mapping")]
    assert mapping and all(m["status"] == "first-order-unvalidated" for m in mapping), o.models


def test_calibrated_mapper_is_labelled_calibrated():
    # Efficiency 0.5 fitted for bf16 matmuls (key "<op kind>.<format>" per the mapper's docstring).
    # GEMM 4096^3, everything in hbm: ideal roofline = max(4.194304e-3, 1.00663296e-4) s
    # -> 4.194304e-3 / 0.5 = 8.388608e-3 s
    A = Tensor("A", "activation", 4096 * 4096 * 2, "bf16", shared_across_batch=False)
    B = Tensor("B", "weight", 4096 * 4096 * 2, "bf16")
    C = Tensor("C", "activation", 4096 * 4096 * 2, "bf16", shared_across_batch=False)
    op = Op("gemm", "matmul", "prefill", flops=2 * 4096**3, compute_fmt="bf16",
            accesses=(Access(A, read_bytes=A.bytes), Access(B, read_bytes=B.bytes), Access(C, write_bytes=C.bytes)),
            m=4096, n=4096, k=4096)
    wl = Workload("g", "prefill", 1, 4096, 4096, ops=[op])
    r = evaluate(report_hw(efficiency={"matmul.bf16": 0.5}), wl, mapper="calibrated", thermal_policy="ignore")
    o = r.ops[0]
    mapping = [v for k, v in o.models.items() if k.startswith("mapping")]
    assert mapping and all(m["status"] == "calibrated" for m in mapping), o.models
    assert o.time_s == exact(8.388608e-3)


# --------------------------------------------------------------------------------------
# Analytic systolic mapper
# --------------------------------------------------------------------------------------
# mxu 1 x 128 x 128 @ 1 GHz, bf16 1 MAC/PE/cycle, weight-stationary; one 8 MiB sram at
# 1e14 B/s so that memory never binds (bytes here <= 1.2 MB -> <= 1.2e-8 s).
def analytic_hw(fold_pipelining: str = "double_buffered") -> HardwareSpec:
    return HardwareSpec(
        name="golden_analytic",
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5},
                             dataflow="weight_stationary", fold_pipelining=fold_pipelining)],
        memory=[MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                            capacity_bytes=8 * MiB, bandwidth_bytes_per_s=1e14,
                            energy_pj_per_bit=0.25, stream_efficiency=1.0)],
        package=PackageSpec(area_mm2=100.0),
    ).validate()


def gemm(M, K, N) -> Workload:
    A = Tensor("A", "activation", M * K * 2, "bf16", shared_across_batch=False)
    B = Tensor("B", "weight", K * N * 2, "bf16")
    C = Tensor("C", "activation", M * N * 2, "bf16", shared_across_batch=False)
    op = Op("gemm", "matmul", "prefill", flops=2 * M * N * K, compute_fmt="bf16",
            accesses=(Access(A, read_bytes=A.bytes), Access(B, read_bytes=B.bytes), Access(C, write_bytes=C.bytes)),
            m=M, n=N, k=K)
    return Workload("g", "prefill", 1, M, M, ops=[op])


def test_analytic_tile_quantization_one_extra_k_row_doubles_the_tiles():
    # M = 1024, N = 128: K = 128 -> ceil(128/128) * 1 = 1 tile ; K = 129 -> 2 tiles.
    # Per-tile cost (M + R + C) does not depend on K, so analytic time doubles exactly,
    # while the ideal (peak-rate) time grows only by 129/128.
    a128 = evaluate(analytic_hw(), gemm(1024, 128, 128), mapper="analytic").ops[0].time_s
    a129 = evaluate(analytic_hw(), gemm(1024, 129, 128), mapper="analytic").ops[0].time_s
    i128 = evaluate(analytic_hw(), gemm(1024, 128, 128), mapper="ideal").ops[0].time_s
    i129 = evaluate(analytic_hw(), gemm(1024, 129, 128), mapper="ideal").ops[0].time_s
    assert a129 / a128 == exact(2.0)
    assert i129 / i128 == exact(129 / 128)


def test_analytic_cycles_per_tile_and_utilization():
    # M = 1024, K = N = 256: ceil(256/128) * ceil(256/128) = 4 tiles,
    # 4 * (1024 + 128 + 128) = 5,120 cycles = 5.12e-6 s at 1 GHz (double-buffered default).
    # The contract says "~M+R+C": allow +-2 cycles per tile (rel 2/1280 ~ 1.6e-3).
    # ideal: 1024 * 256 * 256 / 16,384 = 4,096 cycles -> utilization 4,096 / 5,120 = 0.8
    r = evaluate(analytic_hw(), gemm(1024, 256, 256), mapper="analytic")
    o = r.ops[0]
    assert o.bound_by == "compute:mxu"
    assert o.time_s == pytest.approx(5.12e-6, rel=1.6e-3)
    assert o.utilization == pytest.approx(0.8, rel=1.6e-3)


def test_analytic_weight_load_costs_r_cycles_per_tile_unless_double_buffered():
    # Loading a 128-row weight tile takes R = 128 cycles; 4 tiles -> 512 cycles = 5.12e-7 s
    # more when the next tile cannot be loaded behind the current one.
    db = evaluate(analytic_hw("double_buffered"), gemm(1024, 256, 256), mapper="analytic").ops[0].time_s
    sb = evaluate(analytic_hw("none"), gemm(1024, 256, 256), mapper="analytic").ops[0].time_s
    assert sb - db == exact(5.12e-7)


# --------------------------------------------------------------------------------------
# No silent fallbacks: a gap is an error or a warning that names it
# --------------------------------------------------------------------------------------
def test_missing_compute_energy_is_an_error_or_a_named_warning():
    hw = report_hw()
    no_energy = HardwareSpec(
        name=hw.name, compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                                           macs_per_pe_per_cycle={"bf16": 1.0})],
        memory=hw.memory, links=hw.links, package=hw.package, thermal=hw.thermal, meta=hw.meta).validate()
    from noblewoods.evaluate import EvaluationError
    try:
        r = evaluate(no_energy, Workload("g", "decode", 1, 1, 1, ops=[gemv_op()]), mapper="ideal")
    except EvaluationError:
        return
    assert any("mxu" in w and "energy" in w.lower() for w in r.warnings), r.warnings


def test_inferred_collective_group_size_is_an_error_or_a_named_warning():
    op = Op("tp_allreduce", "collective", "decode", flops=0.0, compute_fmt="bf16",
            collective="all_reduce", collective_bytes=8192.0)
    wl = Workload("g", "decode", 1, 1, 1, ops=[op], meta={"parallelism": {"tp": 2}})
    from noblewoods.evaluate import EvaluationError
    try:
        r = evaluate(report_hw(), wl, mapper="ideal")
    except EvaluationError:
        return
    assert any("tp_allreduce" in w or "group" in w.lower() for w in r.warnings), r.warnings


# --------------------------------------------------------------------------------------
# fe1ba19: "reports will list each assumption a run used and its sensitivity"
# --------------------------------------------------------------------------------------
# GEMV 4096^2 (as in test_golden_roofline) with the 32 MiB weight in hbm, hbm stream_efficiency
# 0.8 declared as an assumption. Memory-bound on hbm for any efficiency near 0.8 (hbm >= 3.8e-5 s
# vs compute 1.024e-6 s), so step time = W / (bw * eff):
#   tokens/s is proportional to eff  -> d log(tokens/s) / d log(eff) = 1 exactly
#   energy does not depend on eff    -> d log(tokens/J) / d log(eff) = 0 exactly
# sram's random_access_efficiency is also declared an assumption, but nothing gathers: unused.
def test_assumptions_used_are_listed_with_exact_elasticities():
    import dataclasses
    W = Tensor("W", "weight", 4096 * 4096 * 2, "bf16")
    x = Tensor("x", "activation", 8192, "bf16", shared_across_batch=False)
    y = Tensor("y", "activation", 8192, "bf16", shared_across_batch=False)
    op = Op("gemv", "matmul", "decode", flops=2 * 4096 * 4096, compute_fmt="bf16",
            accesses=(Access(x, read_bytes=x.bytes), Access(W, read_bytes=W.bytes), Access(y, write_bytes=y.bytes)),
            m=1, n=4096, k=4096)
    hw = report_hw()
    sram = dataclasses.replace(hw.memory[0], assumptions={"random_access_efficiency": "golden: unused here"})
    hbm = dataclasses.replace(hw.memory[1], stream_efficiency=0.8,
                              assumptions={"stream_efficiency": "golden: assumed copy efficiency"})
    hw = dataclasses.replace(hw, memory=[sram, hbm])
    # Bandwidth and compute service alone: the exact elasticity is the stream rate's.
    r = evaluate(hw, Workload("g", "decode", 1, 1, 1, ops=[op]), mapper="ideal", thermal_policy="ignore",
                 assumption_sensitivity=True, include_latency=False)
    by_path = {a["path"]: a for a in r.assumptions_used}
    a = by_path["memory.hbm.stream_efficiency"]
    assert a["value"] == 0.8
    assert a["justification"] == "golden: assumed copy efficiency"
    assert a["d_log_toks"] == pytest.approx(1.0, rel=1e-9)
    assert a["d_log_tokj"] == pytest.approx(0.0, abs=1e-9)
    # Not used by this run (nothing gathers): it need not be listed; if it is, perturbing it
    # changes nothing, so both elasticities are exactly 0 (or were not computed).
    u = by_path.get("memory.sram.random_access_efficiency")
    if u is not None:
        assert u["d_log_toks"] in (None, 0.0) and u["d_log_tokj"] in (None, 0.0), u



def test_report_identifies_uncomputed_and_requested_assumption_sensitivity():
    import dataclasses
    hw = report_hw()
    hbm = dataclasses.replace(hw.memory[1], stream_efficiency=0.8,
                              assumptions={"stream_efficiency": "golden: assumed copy efficiency"})
    hw = dataclasses.replace(hw, memory=[hw.memory[0], hbm])
    workload = Workload("g", "decode", 1, 1, 1, ops=[gemv_op()])
    default = evaluate(hw, workload, mapper="ideal", thermal_policy="ignore", include_latency=False)
    a = {x["path"]: x for x in default.assumptions_used}["memory.hbm.stream_efficiency"]
    assert a["value"] == 0.8
    assert a["justification"] == "golden: assumed copy efficiency"
    assert a["d_log_toks"] == a["d_log_tokj"] == "not computed (pass --sensitivity)"
    assert a["exercised"] is None
    requested = evaluate(hw, workload, mapper="ideal", thermal_policy="ignore", include_latency=False,
                         assumption_sensitivity=True)
    a = {x["path"]: x for x in requested.assumptions_used}["memory.hbm.stream_efficiency"]
    assert a["d_log_toks"] == pytest.approx(1.0, rel=1e-9)        # as hand-derived above
    assert a["d_log_tokj"] == pytest.approx(0.0, abs=1e-9)

    # Missing port standby withholds energy while leaving the bandwidth derivative available.
    network = dataclasses.replace(hw.system.interconnect, idle_w_per_port=None)
    partial = dataclasses.replace(hw, system=dataclasses.replace(hw.system, interconnect=network))
    report = evaluate(partial, workload, mapper="ideal", thermal_policy="ignore", include_latency=False,
                      assumption_sensitivity=True)
    entry = {x["path"]: x for x in report.assumptions_used}["memory.hbm.stream_efficiency"]
    assert entry["d_log_toks"] == pytest.approx(1.0, rel=1e-9)
    assert entry["d_log_tokj"] == "not computable: energy unavailable"
