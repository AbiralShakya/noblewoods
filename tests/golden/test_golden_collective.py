"""Golden collective tests: ring all-reduce under the alpha-beta model.

Contract
--------
* ring all-reduce of a payload M over p chips: time = 2(p-1)/p * M / bw + 2(p-1) * alpha
  (bw = interconnect bandwidth per chip per direction, since d7c04fa
  Interconnect.chip_bandwidth_bytes_per_s = links_per_chip x link_bandwidth; alpha =
  interconnect latency_us, per hop: one ring step = one hop);
* energy = bytes on the wire * pJ/bit * hops (ring neighbours: 1 hop);
* IR (ir.py since d7c04fa): ``Op.collective_bytes`` is the per-participant buffer size in
  nccl-tests' convention: all_reduce = the buffer M, all_to_all = the send buffer M. (Before
  d7c04fa it was the bytes each participant sends, 2(p-1)/p * M for an all-reduce; the hand
  formulas below are in M either way.) Group size and payload are in
  ``Workload.meta["collectives"][op.name]`` (workloads/builders.py convention);
* system energy = chips x per-chip energy.

Hardware ("golden_ring")
------------------------
mxu  : systolic 1 x 128 x 128 @ 1 GHz (unused; a chip needs a compute unit)
hbm  : 16 GiB, 1e12 B/s, 4.0 pJ/bit, stream_efficiency 1.0 (unused: the collective
       declares no memory accesses)
system: 8 chips, ring, one link per chip of 100 GB/s = 1e11 B/s per direction (so the chip
        aggregate per direction is also 1e11 B/s), 5 pJ/bit, latency (alpha, per hop) 2 us
        unless a test says otherwise

Payload M = 64 MiB = 67,108,864 B.
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.ir import Op, Workload
from noblewoods.spec import (ComputeUnit, HardwareSpec, Interconnect, MemoryLevel, PackageSpec,
                             SystemSpec)

GiB = 2**30
M = 2**26


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def ring_hw(latency_us: float = 2.0) -> HardwareSpec:
    return HardwareSpec(
        name="golden_ring",
        compute=[ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5})],
        memory=[MemoryLevel(name="hbm", latency_ns=0.0, staged_through=(), io_included=False,
                            capacity_bytes=16 * GiB, bandwidth_bytes_per_s=1e12,
                            energy_pj_per_bit=4.0, stream_efficiency=1.0)],
        package=PackageSpec(area_mm2=100.0),
        system=SystemSpec(chips=8, interconnect=Interconnect(
            # spec.py: chip_bandwidth = links_per_chip x link_bandwidth (per chip, per direction) is the
            # bw of the alpha-beta formula. One 100 GB/s link per chip keeps bw = 1e11 B/s under
            # either reading (one link, or the chip aggregate).
            topology="ring", link_bandwidth_bytes_per_s=1e11, links_per_chip=1, energy_pj_per_bit=5.0,
            latency_us=latency_us, source="golden: ring interconnect")),
        meta={"thermal_attribution": {"link_die_fraction": 0.0, "source": "golden: unused, no thermal limit"}},
    ).validate()


def allreduce_wl(p: int, chips: int = 8) -> Workload:
    op = Op("grad_allreduce", "collective", "decode", flops=0.0, compute_fmt="bf16",
            collective="all_reduce", collective_bytes=M)      # nccl-tests size: the buffer
    return Workload("golden_allreduce", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op],
                    meta={"chips": chips,
                          "collectives": {"grad_allreduce": {"group_size": p, "payload_bytes": M, "axis": "tp"}}})


# p = 8: each chip sends 2*7/8 * 67,108,864 = 117,440,512 B
#   beta  = 117,440,512 / 1e11      = 1.17440512e-3 s
#   alpha = 2 * (8-1) * 2e-6 s      = 2.8e-5 s
#   time  =                           1.20240512e-3 s
#   energy per chip = 117,440,512 B * 8 * 5 pJ * 1 hop = 4,697,620,480 pJ = 4.69762048e-3 J
#   system (8 chips) = 3.758096384e-2 J
def test_ring_allreduce_p8_exact_alpha_beta_time():
    r = evaluate(ring_hw(), allreduce_wl(8), mapper="ideal")
    op = r.ops[0]
    assert op.time_s == exact(1.20240512e-3)
    assert r.step_time_s == exact(1.20240512e-3)


def test_ring_allreduce_p8_alpha_and_beta_separately():
    with_alpha = evaluate(ring_hw(latency_us=2.0), allreduce_wl(8), mapper="ideal")
    no_alpha = evaluate(ring_hw(latency_us=0.0), allreduce_wl(8), mapper="ideal")
    assert no_alpha.ops[0].time_s == exact(1.17440512e-3)                      # beta only
    assert with_alpha.ops[0].time_s - no_alpha.ops[0].time_s == exact(2.8e-5)  # 2(p-1) alpha


def test_ring_allreduce_p8_energy_per_chip_and_system():
    r = evaluate(ring_hw(), allreduce_wl(8), mapper="ideal")
    assert r.chips == 8
    assert r.ops[0].energy_j == exact(4.69762048e-3)
    assert r.chip_energy_j == exact(4.69762048e-3)
    assert r.system_energy_j == exact(3.758096384e-2)
    # 1 token per step for the whole 8-chip system: tokens/J = 1 / 3.758096384e-2 J = 48828125/1835008
    assert r.tokens_per_j == exact(26.6092164175851)


# p = 2 (a 2-chip group inside the same 8-chip system): each chip sends 2*1/2 * M = 67,108,864 B
#   beta = 6.7108864e-4 s ; alpha = 2 * 1 * 2e-6 = 4e-6 s ; time = 6.7508864e-4 s
#   energy per chip = 67,108,864 * 8 * 5 pJ = 2.68435456e-3 J
def test_ring_allreduce_p2_group():
    r = evaluate(ring_hw(), allreduce_wl(2), mapper="ideal")
    assert r.ops[0].time_s == exact(6.7508864e-4)
    assert r.ops[0].energy_j == exact(2.68435456e-3)


# All-to-all on the 8-chip ring: each chip's send buffer is M (collective_bytes = M, the
# nccl-tests size), M/8 for each of the 8 ranks, so it sends M/8 to each of the 7 others
# ((p-1)/p * M = 58,720,256 B on the wire). With shortest-path routing on a
# bidirectional ring, the message to the chip at offset d crosses min(d, 8-d) links:
#   d = 1..7 -> 1, 2, 3, 4, 3, 2, 1 ; sum = 16
# bytes on the wire x hops per chip = (M/8) * 16 = 2M = 134,217,728 B
# energy per chip = 134,217,728 * 8 * 5 pJ = 5,368,709,120 pJ = 5.36870912e-3 J
# (the time model of all-to-all is not part of the contract; only energy is checked)
def test_ring_all_to_all_energy_counts_hops():
    op = Op("moe_dispatch", "collective", "decode", flops=0.0, compute_fmt="bf16",
            collective="all_to_all", collective_bytes=M)
    wl = Workload("golden_a2a", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op],
                  meta={"chips": 8,
                        "collectives": {"moe_dispatch": {"group_size": 8, "payload_bytes": M, "axis": "ep"}}})
    r = evaluate(ring_hw(), wl, mapper="ideal")
    assert r.ops[0].energy_j == exact(5.36870912e-3)
