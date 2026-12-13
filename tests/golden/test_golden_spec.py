"""Golden spec tests: validate() refuses incomplete hardware; YAML unit strings parse exactly.

Contract (noblewoods/spec.py): ``HardwareSpec.validate()`` rejects specs that leave an
essential number unstated (no silent defaults): no compute units; a unit without
freq_ghz; a systolic/tensor-core unit without shape or MACs/PE/cycle; a vector/scalar
unit without flops_per_cycle or vector_rates; a memory level without capacity or
bandwidth; a level naming an unknown link; a link without the activity its energy was
characterized at. YAML may write sizes as "128MiB"/"16GiB" (binary) or "1.5KB" (decimal)
and bandwidths as "3.35TB/s"/"900GB/s"; Python gets SI floats (bytes, bytes/s).
"""

from __future__ import annotations

import dataclasses
import textwrap

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import (ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, hardware_from_dict,
                             load_hardware, parse_bandwidth, parse_bytes)


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


MXU = ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                  macs_per_pe_per_cycle={"bf16": 1.0})
VPU = ComputeUnit(name="vpu", kind="vector", count=1, freq_ghz=1.0, flops_per_cycle=64.0)
SRAM = MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                   capacity_bytes=2**20, bandwidth_bytes_per_s=1e12,
                   energy_pj_per_bit=0.25)
HBM = MemoryLevel(name="hbm", latency_ns=0.0, staged_through=(), io_included=False,
                  capacity_bytes=2**34, bandwidth_bytes_per_s=1e12, energy_pj_per_bit=4.0,
                  link="hbm_phy")
PHY = LinkModel(name="hbm_phy", latency_ns=0.0, kind="interposer_25d", energy_pj_per_bit=1.5, activity=0.5)


def spec(compute=None, memory=None, links=None) -> HardwareSpec:
    return HardwareSpec(name="golden_spec",
                        compute=[MXU, VPU] if compute is None else compute,
                        memory=[SRAM, HBM] if memory is None else memory,
                        links={"hbm_phy": PHY} if links is None else links)


def test_complete_spec_validates_and_returns_itself():
    hw = spec()
    assert hw.validate() is hw


def test_serialized_interconnect_keeps_explicit_absence_of_optional_charge_inputs():
    fields = spec().to_dict()["system"]["interconnect"]
    assert fields["endpoint_energy_split"] is None
    assert fields["switch_forwarding"] is None


@pytest.mark.parametrize("hw, message", [
    (spec(compute=[]), "no compute units"),
    (spec(compute=[dataclasses.replace(MXU, freq_ghz=0.0)]), "freq_ghz"),
    (spec(compute=[dataclasses.replace(MXU, shape=())]), "shape and macs_per_pe_per_cycle"),
    (spec(compute=[dataclasses.replace(MXU, macs_per_pe_per_cycle={})]), "shape and macs_per_pe_per_cycle"),
    (spec(compute=[MXU, dataclasses.replace(VPU, flops_per_cycle=0.0)]), "flops_per_cycle or vector_rates"),
    (spec(memory=[dataclasses.replace(SRAM, capacity_bytes=0.0), HBM]), "capacity and bandwidth"),
    (spec(memory=[dataclasses.replace(SRAM, bandwidth_bytes_per_s=0.0), HBM]), "capacity and bandwidth"),
    (spec(memory=[SRAM, dataclasses.replace(HBM, link="no_such_link")]), "unknown link"),
    (spec(links={"hbm_phy": dataclasses.replace(PHY, activity=None)}), "activity"),
    (spec(memory=[SRAM, dataclasses.replace(HBM, staged_through=None)]), "staged_through is required"),
    (spec(memory=[SRAM, dataclasses.replace(HBM, staged_through=("hbm",))]), "not a nearer level"),
], ids=["no-compute", "no-freq", "no-shape", "no-macs", "vector-no-rate", "no-capacity",
        "no-bandwidth", "unknown-link", "link-no-activity", "no-staged-through", "staged-through-not-nearer"])
def test_validate_rejects_missing_required_fields(hw, message):
    with pytest.raises(ValueError) as ei:
        hw.validate()
    assert message in str(ei.value)
    assert "golden_spec" in str(ei.value)


def test_vector_unit_with_only_vector_rates_is_complete():
    vpu = dataclasses.replace(VPU, flops_per_cycle=0.0, vector_rates={"exp": 4.0})
    spec(compute=[MXU, vpu]).validate()


def test_validate_lists_every_problem_at_once():
    hw = spec(compute=[dataclasses.replace(MXU, freq_ghz=0.0)],
              memory=[dataclasses.replace(SRAM, capacity_bytes=0.0), HBM],
              links={"hbm_phy": dataclasses.replace(PHY, activity=None)})
    with pytest.raises(ValueError) as ei:
        hw.validate()
    msg = str(ei.value)
    assert "freq_ghz" in msg and "capacity and bandwidth" in msg and "activity" in msg


def test_from_dict_rejects_unknown_fields_and_missing_numbers():
    base = {"name": "golden_dict",
            "compute": [{"name": "mxu", "kind": "systolic", "freq_ghz": 1.0, "shape": [128, 128],
                         "macs_per_pe_per_cycle": {"bf16": 1}}],
            "memory": [{"name": "sram", "capacity": "1MiB", "bandwidth": "1TB/s", "energy_pj_per_bit": 0.25}]}
    hardware_from_dict(base)                                   # complete: fine
    typo = {**base, "memory": [{**base["memory"][0], "bandwith": "1TB/s"}]}
    with pytest.raises(ValueError, match="unknown fields"):
        hardware_from_dict(typo)
    no_freq = {**base, "compute": [{k: v for k, v in base["compute"][0].items() if k != "freq_ghz"}]}
    with pytest.raises(ValueError, match="freq_ghz"):
        hardware_from_dict(no_freq)


# --------------------------------------------------------------------------------------
# Unit strings
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, value", [
    ("128MiB", 134_217_728.0),       # 128 * 2^20
    ("16GiB", 17_179_869_184.0),     # 16 * 2^30
    ("4KiB", 4_096.0),
    ("1.5KB", 1_500.0),              # decimal kilo
    ("2MB", 2_000_000.0),
    ("1TiB", 1_099_511_627_776.0),
    ("512", 512.0),
    (1024, 1024.0),
    ("64Gb", 8e9),                   # d7c04fa: case-sensitive, b = bits -> 64e9 / 8
    ("1Kib", 128.0),                 # 1024 bits
])
def test_parse_bytes_exact(text, value):
    assert parse_bytes(text) == value


@pytest.mark.parametrize("text, value", [
    ("3.35TB/s", 3.35e12),
    ("900GB/s", 9.0e11),
    ("0.82TB/s", 8.2e11),
    ("20TB/s", 2.0e13),
    ("64GiB/s", 68_719_476_736.0),
    ("1600Gb/s", 2e11),              # bits: 1.6e12 / 8
    ("400Gb/s", 5e10),
])
def test_parse_bandwidth_exact(text, value):
    assert parse_bandwidth(text) == value


def test_bandwidth_without_per_second_is_rejected():
    with pytest.raises(ValueError):
        parse_bandwidth("3.35TB")


YAML = textwrap.dedent("""\
    name: golden_yaml
    compute:
      - {name: mxu, kind: systolic, count: 2, shape: [128, 128], freq_ghz: 1.5,
         macs_per_pe_per_cycle: {bf16: 1}, energy_pj_per_mac: {bf16: 0.5}, dataflow: weight_stationary,
         source: "golden yaml: mxu"}
    memory:
      - {name: vmem, capacity: 128MiB, bandwidth: 20TB/s, energy_pj_per_bit: 0.3, link: sram_bus,
         stream_efficiency: 1.0, latency_ns: 0, io_included: false, location: on_die}
      - {name: hbm, capacity: 16GiB, bandwidth: 3.35TB/s, energy_pj_per_bit: 4.0, link: hbm_phy,
         stream_efficiency: 1.0, latency_ns: 0, staged_through: [], io_included: false, location: package_25d,
         source: "golden yaml: hbm"}
    links:
      sram_bus: {kind: wire_2d, energy_pj_per_bit: 0.1, activity: 0.5, latency_ns: 0}
      hbm_phy: {kind: interposer_25d, energy_pj_per_bit: 1.2, activity: 0.5, lane_rate_gbps: 6.4, latency_ns: 0}
    package: {area_mm2: 300}
    thermal: {max_w_per_mm2: 0.85, policy: throttle}
    system: {chips: 8, interconnect: {topology: ring, link_bandwidth: 900GB/s, links_per_chip: 1,
                                      energy_pj_per_bit: 5, latency_us: 1.0}}
    meta:
      thermal_attribution: {link_die_fraction: 0.0, source: "golden yaml: PHY heat off-die"}
    """)


def test_yaml_unit_strings_parse_exactly(tmp_path):
    path = tmp_path / "golden.yaml"
    path.write_text(YAML)
    hw = load_hardware(path)
    vmem, hbm = hw.memory
    assert vmem.capacity_bytes == 134_217_728.0          # 128MiB
    assert vmem.bandwidth_bytes_per_s == 2.0e13          # 20TB/s
    assert hbm.capacity_bytes == 17_179_869_184.0        # 16GiB
    assert hbm.bandwidth_bytes_per_s == 3.35e12          # 3.35TB/s
    assert hw.system.chips == 8
    assert hw.system.interconnect.link_bandwidth_bytes_per_s == 9.0e11     # 900GB/s
    assert hw.unit("mxu").shape == (128, 128)
    assert hw.thermal.max_w_per_mm2 == 0.85
    # A lane rate without a lane count does not rate-limit the link.
    assert hw.link("hbm_phy").bandwidth_bytes_per_s == 0.0


def test_yaml_parsed_bandwidth_drives_the_evaluator_exactly(tmp_path):
    # GEMV K = 8192, N = 16384, bf16: W = 268,435,456 B (256 MiB) > 128 MiB vmem -> hbm
    #   hbm  : 268,435,456 / 3.35e12 = 8.012998686567164e-5 s       <- max
    #   mxu  : 134,217,728 MAC / (2 * 16384 * 1 * 1.5e9 = 4.9152e13) = 2.7306666e-6 s
    #   vmem : (16,384 + 32,768) B / 2e13 = 2.4576e-9 s
    # energy: hbm 268,435,456 * 8 * (4.0 + 1.2) pJ = 1.1166914969...e-2 J
    #         vmem 49,152 * 8 * (0.3 + 0.1) pJ = 1.572864e-7 J ; mxu 134,217,728 * 0.5 pJ = 6.7108864e-5 J
    #         total = 1.1166914969600e-2 + 1.572864e-7 + 6.7108864e-5 = 1.12341811200e-2 J
    path = tmp_path / "golden.yaml"
    path.write_text(YAML)
    hw = load_hardware(path)
    K, N = 8192, 16384
    W = Tensor("W", "weight", K * N * 2, "bf16")
    x = Tensor("x", "activation", K * 2, "bf16", shared_across_batch=False)
    y = Tensor("y", "activation", N * 2, "bf16", shared_across_batch=False)
    op = Op("gemv", "matmul", "decode", flops=2 * K * N, compute_fmt="bf16",
            accesses=(Access(x, read_bytes=x.bytes), Access(W, read_bytes=W.bytes), Access(y, write_bytes=y.bytes)),
            m=1, n=N, k=K)
    wl = Workload("golden_yaml_gemv", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op])
    r = evaluate(hw, wl, mapper="ideal")
    assert r.ops[0].bound_by == "memory:hbm"
    assert r.step_time_s == exact(8.012998686567164e-5)
    assert r.chip_energy_j == exact(1.12341811200e-2)


def test_ambiguous_interconnect_bandwidth_is_rejected(tmp_path):
    # spec.py: "`bandwidth` is ambiguous; give `link_bandwidth` (one link, one direction) and
    # `links_per_chip`".
    path = tmp_path / "ambiguous.yaml"
    path.write_text(YAML.replace("link_bandwidth: 900GB/s, links_per_chip: 1", "bandwidth: 900GB/s"))
    with pytest.raises(ValueError, match="ambiguous"):
        load_hardware(path)


@pytest.mark.parametrize("text", ["16gib", "128mib", "3.35tb"])
def test_unit_prefixes_are_case_sensitive(text):
    # d7c04fa: "Units are case-sensitive". A lower-case prefix is not silently read as
    # the upper-case one.
    with pytest.raises(ValueError):
        parse_bytes(text)
