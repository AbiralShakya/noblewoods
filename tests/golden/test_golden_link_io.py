"""Golden link I/O test: a read from a memory level whose energy already includes its own I/O
charges the path link only the host-side share it states.

Every expected number is worked out by hand from the contract (noblewoods/spec.py MemoryLevel.io_included,
LinkModel.read_host_share). None is copied from the implementation. If one fails, the disagreement is a
finding: don't edit the number.

Contract used here
------------------
* hbm: drives_link true (its pJ/bit counts the DRAM-side driver that charges the channel on reads).
* hbm_phy: 1.5 pJ/bit; read_host_share 0.073 (the host receiver and the host's share of the channel):
  a read is charged 0.073 x 1.5 pJ/bit on the link; a write (the host drives) the full 1.5.
* read_host_share not stated, or drives_link false (an SRAM whose energy stops at its port): the full 1.5
  pJ/bit on reads too.
Workload: one op reads 1,000,000 B of w from hbm and writes 500,000 B of y to hbm (ideal mapper).
  link energy, share stated : (1e6 x 0.073 + 5e5) x 8 x 1.5e-12 = 6.876e-6 J
  link energy, not stated   : 1.5e6 x 8 x 1.5e-12 = 1.8e-5 J
  hbm energy either way     : 1.5e6 x 8 x 4.0e-12 = 4.8e-5 J
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def hw(share, drives=True):
    return HardwareSpec(
        name="golden_link_io",
        compute=[ComputeUnit(name="vpu", kind="vector", count=1, freq_ghz=1.0, flops_per_cycle=256,
                             vector_rates={"add": 256}, energy_pj_per_flop=0.0, source="golden: vpu")],
        memory=[MemoryLevel(name="sram", capacity_bytes=2**20, bandwidth_bytes_per_s=1e13, energy_pj_per_bit=0.0,
                            stream_efficiency=1.0, source="golden: sram"),
                MemoryLevel(name="hbm", capacity_bytes=2**34, bandwidth_bytes_per_s=1e12, energy_pj_per_bit=4.0,
                            stream_efficiency=1.0, location="package_25d", link="hbm_phy", io_included=True, drives_link=drives,
                            staged_through=(), source="golden: hbm")],
        links={"hbm_phy": LinkModel(name="hbm_phy", kind="interposer_25d", energy_pj_per_bit=1.5, activity=0.5,
                                    wires_per_bit=1, read_host_share=share, source="golden: phy")},
    ).validate()


def wl() -> Workload:
    w = Tensor("w", "weight", 1e6, "bf16")
    y = Tensor("y", "activation", 5e5, "bf16", False)
    op = Op("add", "vector", "decode", 2.5e5, "bf16", (Access(w, 1e6), Access(y, 0.0, 5e5)), vector_ops={"add": 2.5e5})
    return Workload("golden_link_io", "decode", 1, 1, 1, [op])


def run(share, drives=True):
    return evaluate(hw(share, drives), wl(), pin={"w": "hbm", "y": "hbm"},
                    exclude_terms=("static_power", "launch", "thermal", "staging")).energy_by_component


def test_reads_from_an_io_included_level_charge_the_host_share():
    e = run(0.073)
    assert e["link:hbm_phy"] == exact((1e6 * 0.073 + 5e5) * 8 * 1.5e-12)
    assert e["memory:hbm"] == exact(1.5e6 * 8 * 4.0e-12)


def test_no_stated_share_charges_the_full_link():
    e = run(None)
    assert e["link:hbm_phy"] == exact(1.5e6 * 8 * 1.5e-12)
    assert e["memory:hbm"] == exact(1.5e6 * 8 * 4.0e-12)


def test_a_level_that_does_not_drive_its_link_pays_the_full_link():
    e = run(0.073, drives=False)
    assert e["link:hbm_phy"] == exact(1.5e6 * 8 * 1.5e-12)
