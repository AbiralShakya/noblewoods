"""Golden staging test: in a non-overlapped kernel a staging copy pipelines with the stream it
stages; independent levels still add.

Every expected number below is worked out by hand from the contract (noblewoods/spec.py
MemoryLevel.staged_through; docs/GOLDEN_TESTS.md). None is copied from the implementation. If one
of these fails, the disagreement is a finding: don't edit the number.

Contract used here
------------------
* overlap=False: time = compute + the memory streams one after another. A level's own stream
  (tensors that live there) adds. Data read from a level with ``staged_through: [S]`` is also
  written into S and read from it (bytes x 2 at S): that staging copy runs alongside the stream it
  stages, so the pair takes max(home time, staging time), not the sum. Which traffic is staging
  comes only from the declared path (the home level's staged_through), never from level names.
* Energy is unchanged by the time rule: every access is priced (bytes x 8 x pJ/bit).
* mapper "ideal": compute = MACs / (128 x 128 MACs per cycle) at 1 GHz.

Hardware ("golden_staging")
---------------------------
mxu : systolic 128 x 128, 1.0 GHz, bf16 1 MAC/PE/cycle, 0.5 pJ/MAC
sram: 8 MiB, 8e12 B/s, 0.25 pJ/bit, stream_efficiency 1.0
hbm : 16 GiB, 1e12 B/s, 4.0 pJ/bit, stream_efficiency 1.0, staged_through [sram] (staged case) or [] (unstaged)
Workload: one GEMV 1 x 1024 x 1024 bf16: w 2,097,152 B (in hbm), x 2048 B and y 2048 B (in sram).
  compute     = 1,048,576 MACs / 16,384 = 64 cycles = 6.4e-8 s
  hbm stream  = 2,097,152 / 1e12 = 2.097152e-6 s
  staging     = 2 x 2,097,152 / 8e12 = 5.24288e-7 s (into sram and out again)
  x, y        = 4096 / 8e12 = 5.12e-10 s
  staged      : 6.4e-8 + max(2.097152e-6, 5.24288e-7) + 5.12e-10 = 2.161664e-6 s
  energy      : MACs 5.24288e-7 J + hbm 2,097,152 x 8 x 4e-12 = 6.7108864e-5 J
                + sram (4,194,304 + 4096) x 8 x 0.25e-12 = 8.3968e-6 J
Unstaged case, an independent 4 MiB stream w2 read from sram instead of the staging copy:
  6.4e-8 + 2.097152e-6 + (4,194,304 + 4096) / 8e12 = 2.685952e-6 s (the two levels add)
"""

from __future__ import annotations

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel

MiB = 2**20
EXCL = ("static_power", "launch", "thermal")


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def staging_hw(staged: bool) -> HardwareSpec:
    return HardwareSpec(
        name="golden_staging",
        compute=[ComputeUnit(name="mxu", kind="systolic", count=1, freq_ghz=1.0, shape=(128, 128),
                             macs_per_pe_per_cycle={"bf16": 1.0}, energy_pj_per_mac={"bf16": 0.5},
                             accumulator_fmt={"bf16": "fp32"}, dataflow="weight_stationary",
                             fold_pipelining="pipelined", source="golden: mxu")],
        memory=[MemoryLevel(name="sram", capacity_bytes=8 * MiB, bandwidth_bytes_per_s=8e12, energy_pj_per_bit=0.25,
                            stream_efficiency=1.0, latency_ns=0.0, source="golden: sram"),
                MemoryLevel(name="hbm", capacity_bytes=16 * 2**30, bandwidth_bytes_per_s=1e12, energy_pj_per_bit=4.0,
                            stream_efficiency=1.0, latency_ns=0.0, location="package_25d",
                            staged_through=("sram",) if staged else (), source="golden: hbm")],
    ).validate()


def gemv(extra_sram_stream: bool) -> Workload:
    w = Tensor("w", "weight", 1024 * 1024 * 2, "bf16")
    x = Tensor("x", "activation", 2048, "bf16", False)
    y = Tensor("y", "activation", 2048, "bf16", False)
    acc = [Access(w, w.bytes), Access(x, x.bytes), Access(y, 0.0, y.bytes)]
    if extra_sram_stream:
        w2 = Tensor("w2", "weight", 4 * MiB, "bf16")
        acc.append(Access(w2, w2.bytes))
    op = Op("v", "matmul", "decode", 2.0 * 1024 * 1024, "bf16", tuple(acc), m=1, n=1024, k=1024)
    return Workload("golden_staging", "decode", 1, 1, 1, [op])


def run(staged: bool, extra: bool):
    pin = {"w": "hbm", "x": "sram", "y": "sram"}
    if extra:
        pin["w2"] = "sram"
    return evaluate(staging_hw(staged), gemv(extra), mapper="ideal", overlap=False, pin=pin, exclude_terms=EXCL)


def test_staging_copy_pipelines_with_the_stream_it_stages():
    r = run(staged=True, extra=False)
    assert r.ops[0].time_s == exact(6.4e-8 + 2.097152e-6 + 5.12e-10)
    assert r.ops[0].pipelined_staging == {"sram": "hbm"}


def test_independent_levels_still_add():
    r = run(staged=False, extra=True)
    assert r.ops[0].time_s == exact(6.4e-8 + 2.097152e-6 + (4 * MiB + 4096) / 8e12)
    assert r.ops[0].pipelined_staging == {}


def test_energy_prices_every_access():
    e = run(staged=True, extra=False).energy_by_component
    assert e["compute:mxu"] == exact(1024 * 1024 * 0.5e-12)
    assert e["memory:hbm"] == exact(2 * MiB * 8 * 4e-12)
    assert e["memory:sram"] == exact((2 * 2 * MiB + 4096) * 8 * 0.25e-12)
