"""Golden gather tests: access granularity rounding and random-access efficiency.

Contract: a gather of ``rows`` rows of ``row_bytes`` each costs
    rows * ceil(row_bytes / granularity) * granularity
bytes at the home level of the gathered tensor, moved at
    bandwidth * random_access_efficiency
(and those bytes are what energy is charged on). A level a gather touches that does not
state its granularity or its random-access efficiency is an error.

Hardware ("golden_gather")
--------------------------
vpu : vector 1 unit @ 1 GHz, flops_per_cycle 64 (runs gathers by kind), no energy per flop
sram: 256 KiB, 4e12 B/s, 0.25 pJ/bit, no link, granularity 4 B, random eff 1.0, stream eff 1.0
dram: 1 GiB, 1e11 B/s, 8.0 pJ/bit, through ddr_phy (2.0 pJ/bit, not rate-limited),
      granularity 64 B, random_access_efficiency 0.5, stream eff 1.0, off_package
The gathered table (100 MB) only fits dram; the gathered output (activation) goes to sram.
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import EvaluationError, evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, PackageSpec

KiB = 2**10
GiB = 2**30
_UNSET = object()


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def gather_hw(dram_granularity=64.0, dram_random_eff=0.5, dram_stream_eff=1.0) -> HardwareSpec:
    return HardwareSpec(
        name="golden_gather",
        compute=[ComputeUnit(name="vpu", kind="vector", count=1, freq_ghz=1.0, flops_per_cycle=64.0)],
        memory=[
            MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=256 * KiB, bandwidth_bytes_per_s=4e12,
                        energy_pj_per_bit=0.25, access_granularity_bytes=4.0,
                        random_access_efficiency=1.0, stream_efficiency=1.0, location="on_die"),
            MemoryLevel(name="dram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=1 * GiB, bandwidth_bytes_per_s=1e11,
                        energy_pj_per_bit=8.0, link="ddr_phy",
                        access_granularity_bytes=dram_granularity,
                        random_access_efficiency=dram_random_eff, stream_efficiency=dram_stream_eff,
                        location="off_package"),
        ],
        links={"ddr_phy": LinkModel(name="ddr_phy", latency_ns=0.0, kind="offchip", energy_pj_per_bit=2.0,
                                    activity=0.5)},
        package=PackageSpec(area_mm2=100.0),
        meta={"thermal_attribution": {"link_die_fraction": 0.0, "source": "golden: unused, no thermal limit"}},
    ).validate()


def gather_wl(rows: int = 1000, row_bytes: int = 100) -> Workload:
    table = Tensor("table", "embedding_table", 1_000_000 * row_bytes, "bf16")
    out = Tensor("rows_out", "activation", rows * row_bytes, "bf16", shared_across_batch=False)
    op = Op("lookup", "gather", "decode", flops=0.0, compute_fmt="bf16",
            accesses=(Access(table, read_bytes=rows * row_bytes), Access(out, write_bytes=rows * row_bytes)),
            gather_rows=rows, gather_row_bytes=row_bytes)
    return Workload("golden_gather", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op])


# 1000 rows of 100 B, dram granule 64 B: ceil(100/64) = 2 granules = 128 B per row
#   dram bytes = 1000 * 128 = 128,000 B (not the 100,000 B declared)
#   dram time  = 128,000 / (1e11 * 0.5) = 2.56e-6 s
#   sram       = 100,000 B written (100/4 = 25 whole granules, eff 1.0): 100,000 / 4e12 = 2.5e-8 s
#   => 2.56e-6 s, bound by memory:dram
# energy:
#   memory:dram  128,000 B * 8 = 1,024,000 b * 8.0 pJ = 8,192,000 pJ = 8.192e-6 J
#   link:ddr_phy 1,024,000 b * 2.0 pJ                 = 2,048,000 pJ = 2.048e-6 J
#   memory:sram  100,000 B * 8 = 800,000 b * 0.25 pJ  = 200,000 pJ   = 2.0e-7 J
#   total                                                            = 1.044e-5 J
def test_gather_pays_whole_granules_at_random_access_bandwidth():
    r = evaluate(gather_hw(), gather_wl(), mapper="ideal", include_latency=False)
    op = r.ops[0]
    assert {rec.tensor: rec.level for rec in r.residency} == {"table": "dram", "rows_out": "sram"}
    assert op.bytes_by_level.get("dram", 0.0) == exact(128_000)
    assert op.bytes_by_level.get("sram", 0.0) == exact(100_000)
    assert op.terms_s["memory:dram"] == exact(2.56e-6)
    assert op.time_s == exact(2.56e-6)
    assert op.bound_by == "memory:dram"


def test_gather_energy_is_charged_on_the_rounded_bytes():
    r = evaluate(gather_hw(), gather_wl(), mapper="ideal")
    e = r.energy_by_component
    assert e.get("memory:dram", 0.0) == exact(8.192e-6)
    assert e.get("link:ddr_phy", 0.0) == exact(2.048e-6)
    assert e.get("memory:sram", 0.0) == exact(2.0e-7)
    assert r.chip_energy_j == exact(1.044e-5)


@pytest.mark.parametrize("row_bytes, dram_bytes", [
    (1, 64_000),       # a 1-byte row still costs one 64 B granule
    (64, 64_000),      # exactly one granule
    (65, 128_000),     # one byte over -> two granules
    (100, 128_000),
    (128, 128_000),
    (129, 192_000),    # three granules
])
def test_gather_granule_step_function(row_bytes, dram_bytes):
    r = evaluate(gather_hw(), gather_wl(rows=1000, row_bytes=row_bytes), mapper="ideal")
    assert r.ops[0].bytes_by_level.get("dram", 0.0) == exact(dram_bytes)


@pytest.mark.parametrize("eff, t", [
    (1.0, 1.28e-6),    # 128,000 / 1e11
    (0.5, 2.56e-6),    # 128,000 / 5e10
    (0.25, 5.12e-6),   # 128,000 / 2.5e10
])
def test_gather_time_scales_with_random_access_efficiency(eff, t):
    # The rate contract is checked on bandwidth service alone. Causal path
    # timing would add the final output granule's sram write after the rows.
    r = evaluate(gather_hw(dram_random_eff=eff), gather_wl(), mapper="ideal", include_latency=False)
    assert r.ops[0].terms_s["memory:dram"] == exact(t)
    assert r.ops[0].time_s == exact(t)
    assert r.chip_energy_j == exact(1.044e-5)          # efficiency is a rate, not an energy


def test_gather_on_level_without_granularity_is_an_error():
    with pytest.raises(EvaluationError):
        evaluate(gather_hw(dram_granularity=None), gather_wl(), mapper="ideal")


def test_gather_on_level_without_random_access_efficiency_is_an_error():
    with pytest.raises(EvaluationError):
        evaluate(gather_hw(dram_random_eff=None), gather_wl(), mapper="ideal")


def test_random_access_efficiency_is_a_fraction_of_peak_not_of_streaming():
    # Contract: gathers move at bandwidth * random_access_efficiency; spec.py defines
    # random_access_efficiency as a "fraction of peak bandwidth". So halving the dram's
    # streaming efficiency must not change the gather: still 128,000 / (1e11 * 0.5) = 2.56e-6 s
    # (5.12e-6 s would mean the two efficiencies were multiplied).
    r = evaluate(gather_hw(dram_stream_eff=0.5), gather_wl(), mapper="ideal", include_latency=False)
    assert r.ops[0].time_s == exact(2.56e-6)
