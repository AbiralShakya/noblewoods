"""Timeloop mapper (noblewoods/mappers/timeloop.py): translation, validation, cross-check.

Translation tests run everywhere. Tests that run Timeloop skip cleanly when ``timeloop-mapper``
is not installed (scripts/install_timeloop.sh). They use a private cache directory so they
measure real runs, except the 20-shape cross-check, which uses the user cache
(~/.cache/noblewoods/timeloop) so that re-runs are fast.

Regenerate results/mapper_crosscheck.json (with the sensitivity runs) with::

    python tests/test_mapper_timeloop.py            # or NOBLEWOODS_WRITE_CROSSCHECK=1 pytest -k crosscheck
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from noblewoods.ir import Access, Op, Tensor, format_bytes  # noqa: E402
from noblewoods.mappers import make_mapper  # noqa: E402
from noblewoods.mappers import timeloop as tl  # noqa: E402
from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel  # noqa: E402

needs_timeloop = pytest.mark.skipif(not tl.timeloop_available(),
                                    reason="timeloop-mapper not installed (scripts/install_timeloop.sh)")
CROSSCHECK_JSON = REPO / "results" / "mapper_crosscheck.json"


# ======================================================================================
# Hardware and ops used by the tests (test inputs, not presets)
# ======================================================================================

def systolic_hw(R: int, C: int, count: int = 1, dataflow: str = "weight_stationary",
                fold_pipelining: str = "double_buffered", sram_bytes: float = 16 * 2**20,
                sram_bw: float = 4.096e12, sram_link_lanes: int = 0, hbm_bw: float = 819.2e9,
                hbm_staged_through: Tuple[str, ...] = ()) -> HardwareSpec:
    """A study-tile-like chip: R x C systolic array(s), one SRAM, one HBM stack (explicit test hardware)."""
    mxu = ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=count, shape=(R, C), freq_ghz=1.0, dataflow=dataflow,
                      fold_pipelining=fold_pipelining, macs_per_pe_per_cycle={"int8": 1, "bf16": 0.5},
                      energy_pj_per_mac={"int8": 0.3, "bf16": 2.0})
    mem = [MemoryLevel("sram", sram_bytes, sram_bw, 0.3125, link="sram_bus", stream_efficiency=1.0),
           MemoryLevel("hbm", 16 * 2**30, hbm_bw, 3.62, link="hbm_phy", location="package_25d", stream_efficiency=1.0,
                       staged_through=hbm_staged_through)]
    links = {"sram_bus": LinkModel("sram_bus", "wire_2d", 1.49, activity=0.5, wires_per_bit=1.0, lanes=sram_link_lanes,
                                   lane_rate_gbps=1.0 if sram_link_lanes else 0.0),
             "hbm_phy": LinkModel("hbm_phy", "interposer_25d", 0.30, activity=0.5, wires_per_bit=1.0, lanes=1024,
                                  lane_rate_gbps=6.4)}
    return HardwareSpec(name=f"test_systolic_{count}x{R}x{C}", compute=[mxu], memory=mem, links=links, tech="45nm")


def tpu_like_hw() -> HardwareSpec:
    """TPU-v5e-like: 4 MXUs of 128x128 (bf16 1 MAC/PE/cycle), 128 MiB VMEM, HBM staged through VMEM."""
    mxu = ComputeUnit(name="mxu", kind="systolic", accumulator_fmt={"bf16": "fp32", "fp16": "fp32", "fp8_e4m3": "fp32", "int8": "int32"}, count=4, shape=(128, 128), freq_ghz=1.5,
                      dataflow="weight_stationary", fold_pipelining="double_buffered",
                      macs_per_pe_per_cycle={"bf16": 1, "int8": 2}, energy_pj_per_mac={"bf16": 1.18, "int8": 0.338})
    mem = [MemoryLevel("vmem", 128 * 2**20, 18e12, 0.3, stream_efficiency=1.0),
           MemoryLevel("hbm", 16 * 2**30, 819e9, 3.62, link="hbm_phy", location="package_25d", stream_efficiency=1.0,
                       staged_through=("vmem",))]
    links = {"hbm_phy": LinkModel("hbm_phy", "interposer_25d", 0.30, activity=0.5)}
    return HardwareSpec(name="test_tpu_like", compute=[mxu], memory=mem, links=links)


def with_unit(hw: HardwareSpec, **changes: Any) -> HardwareSpec:
    return dataclasses.replace(hw, compute=[dataclasses.replace(hw.compute[0], **changes)] + hw.compute[1:])


def gemm(M: int, N: int, K: int, fmt: str = "int8", count: int = 1, b_cls: str = "weight",
         names: Tuple[str, str, str] = ("x", "w", "y")) -> Op:
    xn, wn, yn = names
    x = Tensor(xn, "activation", format_bytes(count * M * K, fmt), fmt, shared_across_batch=False)
    w = Tensor(wn, b_cls, format_bytes(count * K * N, fmt), fmt)
    y = Tensor(yn, "activation", format_bytes(count * M * N, fmt), fmt, shared_across_batch=False)
    return Op(f"gemm{M}x{N}x{K}", "matmul", "prefill", 2.0 * M * N * K * count, fmt,
              (Access(w, read_bytes=w.bytes), Access(x, read_bytes=x.bytes), Access(y, write_bytes=y.bytes)),
              m=M, n=N, k=K, count=count)


def homes(hw: HardwareSpec, op: Op, b: str = "hbm", a: str = "sram", z: str = "sram") -> Dict[str, MemoryLevel]:
    lv = {m.name: m for m in hw.memory}
    a_, b_, z_ = (lv[x] for x in (a, b, z))
    out = {}
    for acc in op.accesses:
        if acc.write_bytes:
            out[acc.tensor.name] = z_
        elif acc.tensor.cls in ("weight", "kv_cache"):
            out[acc.tensor.name] = b_
        else:
            out[acc.tensor.name] = a_
    return out


def mapper(tmp_cache: Optional[Path] = None, **kw):
    if tmp_cache is not None:
        kw.setdefault("timeloop_cache_dir", str(tmp_cache))
    return make_mapper("timeloop", **kw)


def total_bytes(r) -> float:
    return sum(t.bytes for d in r.accesses.values() for t in d.values())


@pytest.fixture(scope="module")
def tmp_cache(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("timeloop_cache")


# ======================================================================================
# Translation (no Timeloop needed)
# ======================================================================================

def _opts(**kw) -> tl.TimeloopOptions:
    return tl.TimeloopOptions.from_mapper_options(**{f"timeloop_{k}": v for k, v in kw.items()})


def test_search_budget_is_a_sourced_input():
    b = tl.load_search_budget()
    assert str(b["source"]).strip()
    o = _opts()
    for f in tl._BUDGET_FIELDS:
        assert getattr(o, f) == b[f]
    assert _opts(victory_condition=7).victory_condition == 7
    with pytest.raises(Exception):
        tl.TimeloopOptions.from_mapper_options(timeloop_not_an_option=1)
    # options of other mappers are ignored, not misread
    assert tl.TimeloopOptions.from_mapper_options(reuse_traffic=False) == o


def test_operand_binding_uses_direction_class_and_size():
    op = gemm(64, 256, 128)
    b = tl.bind_operands(op)
    assert [t for t, _ in b.roles["A"]] == ["x"]
    assert [t for t, _ in b.roles["B"]] == ["w"]
    assert [t for t, _ in b.roles["Z"]] == ["y"]
    # attention QK^T: no weight; Q (m x k) and the K cache (k x n) are told apart by size
    q = Tensor("q", "activation", format_bytes(8 * 2 * 128, "bf16"), "bf16", shared_across_batch=False)
    kc = Tensor("kc", "kv_cache", format_bytes(8 * 4096 * 128, "bf16"), "bf16", shared_across_batch=False)
    s = Tensor("s", "activation", format_bytes(8 * 2 * 4096, "bf16"), "bf16", transient=True)
    qk = Op("qk", "matmul", "decode", 2.0 * 8 * 2 * 4096 * 128, "bf16",
            (Access(kc, read_bytes=kc.bytes), Access(q, read_bytes=q.bytes), Access(s, write_bytes=s.bytes)),
            m=2, n=4096, k=128, count=8)
    b = tl.bind_operands(qk)
    assert [t for t, _ in b.roles["A"]] == ["q"] and [t for t, _ in b.roles["B"]] == ["kc"]


def test_output_that_is_also_read_is_z_with_its_initial_read_kept():
    st = Tensor("state", "recurrent_state", format_bytes(16 * 128 * 128, "fp32"), "fp32", shared_across_batch=False)
    kv = Tensor("kv", "activation", format_bytes(16 * 128, "bf16"), "bf16", shared_across_batch=False)
    op = Op("upd", "matmul", "decode", 2.0 * 16 * 128 * 128, "bf16",
            (Access(st, read_bytes=st.bytes), Access(kv, read_bytes=kv.bytes), Access(st, write_bytes=st.bytes)),
            m=128, n=128, k=1, count=16)
    b = tl.bind_operands(op)
    assert [t for t, _ in b.roles["Z"]] == ["state"]
    assert b.z_initial_reads == {"state": st.bytes}
    assert "state" not in [t for t, _ in b.roles["A"] + b.roles["B"]]


def test_translation_respects_home_levels_and_formats():
    hw = systolic_hw(256, 256)
    op = gemm(1024, 1024, 1024, fmt="bf16")
    spec = tl.build_timeloop_inputs(op, hw.compute[0], hw, homes(hw, op), _opts())
    # the backing store is a virtual 'home'; each operand is reported at its own home level
    assert spec.home_of == {"A": "sram", "B": "hbm", "Z": "sram"}
    assert spec.levels[0].name == tl.HOME and "DRAM" not in [lv.nw_level for lv in spec.levels]
    # bf16 operands, 32-bit partial sums: capacity in 32-bit words; C_eff = 256 * 0.5 = 128 MAC columns
    assert spec.bits == {"A": 16, "B": 16, "Z": 32} and spec.out_bits == 16 and spec.psum_bits == 32
    assert spec.word_bits == 32 and spec.array == (256, 128)
    # sram stages only operands homed farther (B); A and Z live in sram and never go farther
    sram = next(lv for lv in spec.levels if lv.nw_level == "sram")
    assert set(sram.bypass) == {"A", "Z"} and sram.keep == ()
    # capacity excludes this op's resident tensors; double_buffered folds -> two buffers
    resident = op.accesses[1].tensor.bytes + op.accesses[2].tensor.bytes
    free_words = (16 * 2**20 - resident) * 8 / 32
    assert sram.attrs["multiple_buffering"] == 2
    assert free_words - 2 < sram.attrs["depth"] <= free_words
    # weight-stationary: the PE register keeps only B and loads it in R cycles; K on rows, N on columns
    pe = next(lv for lv in spec.levels if lv.name == "mxu_pe")
    assert pe.keep == ("B",) and pe.attrs["write_bandwidth"] == pytest.approx(1 / 256)
    assert "split: 0" in spec.text and "permutation: K" in spec.text and "permutation: N" in spec.text
    # the streamed M is never tiled above the array
    assert "target: home\n    type: temporal\n    factors: M=1" in spec.text
    # home bandwidth: operands homed in sram consume sram bandwidth (scaled against hbm's)
    scale = spec.levels[0].attrs["per_dataspace_bandwidth_consumption_scale"]
    assert scale["B"] == pytest.approx(16 / 32)
    assert scale["A"] == pytest.approx(16 / 32 * 819.2e9 / 4.096e12)


def test_fold_pipelining_comes_from_the_spec():
    op = gemm(64, 64, 64)
    hw = systolic_hw(16, 16, fold_pipelining="none")
    spec = tl.build_timeloop_inputs(op, hw.compute[0], hw, homes(hw, op), _opts())
    pe = next(lv for lv in spec.levels if lv.name == "mxu_pe")
    assert "write_bandwidth" not in pe.attrs           # serialized load is added after Timeloop
    assert next(lv for lv in spec.levels if lv.nw_level == "sram").attrs["multiple_buffering"] == 1
    with pytest.raises(Exception, match="fold_pipelining"):
        bad = with_unit(hw, fold_pipelining=None)
        tl.build_timeloop_inputs(op, bad.compute[0], bad, homes(bad, op), _opts())


def test_padding_to_whole_tiles_and_across_arrays():
    hw = tpu_like_hw()
    op = gemm(1, 1664, 1000, fmt="bf16")                 # 13 column tiles, 8 row tiles on 4 x 128x128
    spec = tl.build_timeloop_inputs(op, hw.compute[0], hw, homes(hw, op, a="vmem", z="vmem"), _opts())
    assert spec.key["padded_shape"] == {"G": 1, "M": 1, "N": 2048, "K": 1024}   # 13 -> 16 tiles: 4 rounds of 4
    assert "factors: G=1 M=1 N=4 K=1" in spec.text                               # spread over the 4 arrays
    assert spec.pad_scale["B"] == pytest.approx(1664 * 1000 / (2048 * 1024))


def test_translation_is_a_cache_key():
    hw = systolic_hw(16, 16)
    op = gemm(64, 64, 64)
    k1 = tl.cache_key(tl.build_timeloop_inputs(op, hw.compute[0], hw, homes(hw, op), _opts()))
    k2 = tl.cache_key(tl.build_timeloop_inputs(op, hw.compute[0], hw, homes(hw, op, b="sram"), _opts()))
    k3 = tl.cache_key(tl.build_timeloop_inputs(op, hw.compute[0], hw, homes(hw, op), _opts(victory_condition=3)))
    hw2 = systolic_hw(16, 16, dataflow="output_stationary")
    k4 = tl.cache_key(tl.build_timeloop_inputs(op, hw2.compute[0], hw2, homes(hw2, op), _opts()))
    k5 = tl.cache_key(tl.build_timeloop_inputs(gemm(64, 64, 64, fmt="bf16"), hw.compute[0], hw, homes(hw, op), _opts()))
    assert len({k1, k2, k3, k4, k5}) == 5


def test_tensor_core_translation():
    tc = ComputeUnit(name="tc", kind="tensor_core", count=132, shape=(64, 8, 16), freq_ghz=1.83,
                     macs_per_pe_per_cycle={"bf16": 32}, accumulator_fmt={"bf16": "fp32"})
    hw = HardwareSpec(name="t", compute=[tc], memory=[MemoryLevel("l2", 50e6, 7.85e12, 0.5, stream_efficiency=1.0),
                                                     MemoryLevel("hbm", 80e9, 3.35e12, 3.62, stream_efficiency=1.0,
                                                                 staged_through=("l2",))])
    op = gemm(4096, 4096, 4096, fmt="bf16")
    spec = tl.build_timeloop_inputs(op, tc, hw, homes(hw, op, a="hbm", z="hbm"), _opts())
    assert "tc_acc[1..132]" in spec.text and "tc_mac[1..270336]" in spec.text   # 132 x 64 x 8 x 4
    assert "M=64" in spec.text and "N=8 K=4" in spec.text
    assert any("no per_unit memory level" in n for n in spec.notes)


def test_staged_through_is_a_forced_keep():
    op = gemm(1, 4096, 4096)
    direct = systolic_hw(256, 256)
    staged = systolic_hw(256, 256, hbm_staged_through=("sram",))
    s0 = tl.build_timeloop_inputs(op, direct.compute[0], direct, homes(direct, op), _opts())
    s1 = tl.build_timeloop_inputs(op, staged.compute[0], staged, homes(staged, op), _opts())
    sram0 = next(lv for lv in s0.levels if lv.nw_level == "sram")
    sram1 = next(lv for lv in s1.levels if lv.nw_level == "sram")
    assert sram0.keep == () and set(sram0.bypass) == {"A", "Z"}      # optional staging of B
    assert sram1.keep == ("B",) and set(sram1.bypass) == {"A", "Z"}  # B must pass through sram


def test_stats_parser_reads_levels_and_summary():
    text = """Buffer and Arithmetic Levels
----------------------------
Level 0
-------
=== u_mac ===

    SPECS
    -----
    Word bits             : 8

    STATS
    -----
    Utilized instances      : 256
    Computes (total)        : 1024
    Cycles                  : 4

Level 1
-------
=== home ===

    STATS
    -----
    Cycles               : 10
    Bandwidth throttling : 0.40
    A:
        Utilized instances (max)                 : 1
        Scalar reads (per-instance)              : 64
        Scalar fills (per-instance)              : 0
        Scalar updates (per-instance)            : 0
    Z:
        Scalar reads (per-instance)              : 3
        Scalar updates (per-instance)            : 4

Operational Intensity Stats
---------------------------
=== home ===
    Total scalar accesses                   : 3145728

Summary Stats
-------------
GFLOPs (@1GHz): 511.00
Utilization: 40.00%
Cycles: 10
"""
    st = tl.parse_stats(text)
    assert st["summary"]["Cycles"] == 10 and st["summary"]["Utilization"] == 40
    assert st["levels"]["u_mac"]["level"]["stats:Cycles"] == 4
    assert st["levels"]["home"]["level"]["stats:Cycles"] == 10
    assert st["levels"]["home"]["ds"]["A"]["Scalar reads (per-instance)"] == 64
    assert st["levels"]["home"]["ds"]["Z"]["Scalar updates (per-instance)"] == 4
    assert "Total scalar accesses" not in st["levels"]["home"]["level"]


def test_folds_from_mapping():
    text = """home [ A:6400 (6400) B:20000 (20000) Z:12800 (12800) ]
------------------------------------------------------------
| for K in [0:7)
|   for N in [0:13)
|     for N in [0:4) (Spatial-X)

mxu_pe [ B:1 (1) ]
------------------
|       for M in [0:64)
"""
    assert tl.folds_from_mapping(text, "mxu_pe") == 91


def test_non_matmul_ops_go_to_analytic():
    hw = systolic_hw(16, 16)
    op = Op("v", "vector", "decode", 100.0, "bf16", vector_ops={"add": 100.0})
    vpu = ComputeUnit(name="vpu", kind="vector", freq_ghz=1.0, flops_per_cycle=64, vector_rates={"add": 64})
    r = tl.TimeloopMapper().map(op, vpu, hw, {})
    a = make_mapper("analytic").map(op, vpu, hw, {})
    assert r.cycles == a.cycles


# ======================================================================================
# Validation against Timeloop
# ======================================================================================

@needs_timeloop
def test_a_big_square_gemm_on_16x16_ws_is_near_full_utilization(tmp_cache):
    hw = systolic_hw(16, 16)
    op = gemm(1024, 1024, 1024)
    r = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
    # 64 x 64 folds, each streams M=1024 rows + (16-1)+(16-1) cycles fill/drain -> 1024/1054
    assert r.utilization > 0.95
    assert r.timeloop["bound"] == "compute"
    assert r.timeloop["folds_per_array"] == 64 * 64
    an = make_mapper("analytic").map(op, hw.compute[0], hw, homes(hw, op))
    assert r.cycles == pytest.approx(an.cycles, rel=1e-6)


@needs_timeloop
def test_b_decode_gemv_on_256x256_is_memory_bound_at_1_over_256(tmp_cache):
    op = gemm(1, 4096, 4096)
    # Folds pipelined back to back: each 256x256 weight tile takes R=256 cycles to shift into the
    # array and is used for one cycle -> utilization ~1/256, bound by moving weights, not by MACs
    hw = systolic_hw(256, 256, fold_pipelining="pipelined")
    r = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
    assert r.utilization == pytest.approx(1 / 256, rel=0.02)
    assert r.timeloop["bound"].startswith("mxu_pe")
    assert r.timeloop["compute_cycles"] == pytest.approx(256)
    # with a free weight load the same GEMV is bound by HBM: 16 MiB / 819.2 B per cycle
    r2 = mapper(tmp_cache, timeloop_stationary_load="free").map(op, hw.compute[0], hw, homes(hw, op))
    assert r2.timeloop["bound"].startswith("home (hbm")
    assert r2.timeloop["cycles"] == pytest.approx(4096 * 4096 / 819.2, rel=0.01)
    assert r2.utilization == pytest.approx(256 / (4096 * 4096 / 819.2 + 510), rel=0.01)
    # double-buffered folds pay fill/drain per fold, as the analytic mapper: 256 x (1 + 255 + 255)
    hw3 = systolic_hw(256, 256)
    r3 = mapper(tmp_cache).map(op, hw3.compute[0], hw3, homes(hw3, op))
    assert r3.cycles == pytest.approx(256 * (1 + 510))
    # traffic: every weight byte read once from HBM, the vector from SRAM once per column tile
    assert r3.accesses["hbm"]["w"].read_bytes == pytest.approx(4096 * 4096)
    assert r3.accesses["sram"]["x"].read_bytes == pytest.approx(4096 * 16)


@needs_timeloop
def test_c_gemm_that_fits_on_chip_reads_each_backing_byte_once(tmp_cache):
    hw = systolic_hw(64, 64, sram_bytes=4 * 2**20)
    op = gemm(512, 512, 512)
    h = homes(hw, op, a="hbm", b="hbm", z="hbm")       # everything homed off chip, all fits in SRAM
    r = mapper(tmp_cache).map(op, hw.compute[0], hw, h)
    hbm = r.accesses["hbm"]
    assert hbm["x"].read_bytes == pytest.approx(512 * 512)
    assert hbm["w"].read_bytes == pytest.approx(512 * 512)
    assert hbm["y"].write_bytes == pytest.approx(512 * 512)
    assert hbm["y"].read_bytes == pytest.approx(0)
    # the re-reads (A per column tile, 32-bit partial sums per K fold) happen in SRAM, not HBM
    assert r.accesses["sram"]["x"].read_bytes > 512 * 512


@needs_timeloop
def test_tensor_homed_in_sram_is_never_kept_farther_and_reported_at_home(tmp_cache):
    hw = systolic_hw(64, 64)
    op = gemm(256, 512, 512)
    r = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
    assert set(r.accesses["hbm"]) == {"w"}
    assert set(r.accesses["sram"]) >= {"x", "y"}


@needs_timeloop
def test_partial_sums_are_32_bit_and_the_final_output_is_in_its_format(tmp_cache):
    hw = systolic_hw(64, 64)
    op = gemm(256, 512, 512)                           # int8 output, K = 8 folds of 64
    r = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
    y = r.accesses["sram"]["y"]
    E = 256 * 512
    assert y.write_bytes == pytest.approx(E * 1 + 7 * E * 4)       # 1 final int8 write + 7 fp32 partials
    assert y.read_bytes == pytest.approx(7 * E * 4)
    r8 = mapper(tmp_cache, timeloop_partial_sum_fmt="output").map(op, hw.compute[0], hw, homes(hw, op))
    assert r8.accesses["sram"]["y"].write_bytes == pytest.approx(8 * E)


@needs_timeloop
def test_staged_through_traffic_is_counted_by_timeloop(tmp_cache):
    hw = systolic_hw(256, 256, hbm_staged_through=("sram",))
    op = gemm(1, 4096, 4096)
    r = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
    assert r.includes_staging
    w = r.accesses["sram"]["w"]
    assert w.staged and w.write_bytes == pytest.approx(4096 * 4096) and w.read_bytes == pytest.approx(4096 * 4096)
    assert r.accesses["hbm"]["w"].read_bytes == pytest.approx(4096 * 4096)


@needs_timeloop
def test_deterministic_and_cached(tmp_path):
    hw = systolic_hw(32, 32)
    op = gemm(300, 200, 100)
    runs = []
    for i in range(2):
        tl.clear_memory_cache()
        runs.append(mapper(tmp_path / f"c{i}").map(op, hw.compute[0], hw, homes(hw, op)))
    assert runs[0].cycles == runs[1].cycles
    assert runs[0].timeloop["mapping"] == runs[1].timeloop["mapping"]
    assert runs[0].timeloop["source"] == runs[1].timeloop["source"] == "run"
    tl.clear_memory_cache()
    again = mapper(tmp_path / "c0").map(op, hw.compute[0], hw, homes(hw, op))
    assert again.timeloop["source"] == "disk" and again.cycles == runs[0].cycles
    # renamed tensors reuse the shape's Timeloop result
    op2 = gemm(300, 200, 100, names=("a", "b", "c"))
    r2 = mapper(tmp_path / "c0").map(op2, hw.compute[0], hw, homes(hw, op2))
    assert r2.timeloop["source"] == "memory" and {"a", "c"} <= set(r2.accesses["sram"])
    assert set(r2.accesses["hbm"]) == {"b"}


@needs_timeloop
def test_stepped_fanout_gives_identical_counts(tmp_cache):
    hw = systolic_hw(16, 16)
    op = gemm(64, 200, 100)
    a = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
    b = mapper(tmp_cache, timeloop_stepped_fanout=False).map(op, hw.compute[0], hw, homes(hw, op))
    assert a.cycles == b.cycles
    for lvl in ("sram", "hbm"):
        for t in a.accesses[lvl]:
            assert a.accesses[lvl][t].read_bytes == pytest.approx(b.accesses[lvl][t].read_bytes)
            assert a.accesses[lvl][t].write_bytes == pytest.approx(b.accesses[lvl][t].write_bytes)
    # padding is removed exactly: the 100x200 weight is read once from HBM
    assert a.accesses["hbm"]["w"].read_bytes == pytest.approx(100 * 200)


@needs_timeloop
def test_every_dataflow_and_fold_pipelining_matches_the_analytic_folds(tmp_cache):
    op = gemm(200, 300, 100)
    for df in ("weight_stationary", "output_stationary", "input_stationary"):
        for fp in ("none", "double_buffered", "pipelined"):
            hw = systolic_hw(16, 16, dataflow=df, fold_pipelining=fp)
            r = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
            an = make_mapper("analytic").map(op, hw.compute[0], hw, homes(hw, op))
            assert r.cycles == pytest.approx(an.cycles, rel=1e-6), (df, fp, r.timeloop["mapping"])


@needs_timeloop
def test_multi_array_unit_spreads_folds_and_never_splits_the_reduction(tmp_cache):
    hw = tpu_like_hw()
    op = gemm(1024, 1024, 1024, fmt="bf16")
    h = homes(hw, op, a="vmem", z="vmem")
    r = mapper(tmp_cache).map(op, hw.compute[0], hw, h)
    an = make_mapper("analytic").map(op, hw.compute[0], hw, h)
    assert r.cycles == pytest.approx(an.cycles, rel=1e-6)          # 64 folds over 4 arrays, full M each
    assert r.timeloop["folds_per_array"] == 16
    assert "K in [0:4) (Spatial" not in r.timeloop["mapping"]
    # weights are homed in HBM, which is staged through VMEM: VMEM sees them written and read
    assert r.accesses["vmem"]["w"].staged


@needs_timeloop
def test_search_mapspace_frees_the_dataflow(tmp_cache):
    hw = systolic_hw(16, 16)                           # declared weight-stationary
    op = gemm(1, 4096, 4096, fmt="bf16")
    ws = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
    free = mapper(tmp_cache, timeloop_mapspace="search").map(op, hw.compute[0], hw, homes(hw, op))
    assert free.cycles < ws.cycles                     # a GEMV is better output-stationary on 16x16
    assert "best of" in free.notes[-1] and "output_stationary" in free.notes[-1]


@needs_timeloop
def test_search_budget_converged(tmp_cache):
    """10x the default budget changes neither cycles nor bytes on a few representative shapes."""
    hw = systolic_hw(256, 256)
    big = dict(SENSITIVITY["budget_x10"][0])
    for M, N, K, fmt, cnt in [(1024, 1024, 1024, "int8", 1), (8, 2048, 768, "bf16", 1), (64, 1024, 2048, "bf16", 16)]:
        op = gemm(M, N, K, fmt, cnt)
        a = mapper(tmp_cache).map(op, hw.compute[0], hw, homes(hw, op))
        b = mapper(tmp_cache, **big).map(op, hw.compute[0], hw, homes(hw, op))
        assert a.cycles == b.cycles
        assert total_bytes(a) == pytest.approx(total_bytes(b))


@needs_timeloop
def test_evaluator_uses_timeloop_counts(tmp_cache):
    from noblewoods.evaluate import evaluate
    from noblewoods.ir import Workload

    hw = systolic_hw(64, 64)
    op = gemm(256, 512, 512)
    wl = Workload(name="one_gemm", phase="prefill", batch=1, seq_len=256, tokens_per_step=256, ops=[op])
    rep = evaluate(hw, wl, mapper="timeloop", mapper_options={"timeloop_cache_dir": str(tmp_cache)},
                   backends={"thermal": "w_per_mm2"})
    rec = rep.ops[0]
    # everything fits in SRAM, so the planner homes it there. On a 64x64 WS array the activations are
    # re-read once per 64-column tile (8x), the weights once, and the 256x512 output gets 7 fp32
    # partial-sum read-modify-writes plus its final int8 write: the evaluator prices Timeloop's counts
    E = 256 * 512
    assert set(rec.bytes_by_level) == {"sram"}
    assert rec.bytes_by_level["sram"] == pytest.approx(256 * 512 * 8 + 512 * 512 + E + 2 * 7 * E * 4)


# ======================================================================================
# Cross-check against the analytic formula on LLM shapes
# ======================================================================================

def _cfg(name: str) -> dict:
    c = json.loads((REPO / "tests" / "fixtures" / "hf_configs" / name / "config.json").read_text())
    return c.get("text_config", c)


def llm_shapes(prefill_tokens: int = 2048, context: int = 4096) -> List[dict]:
    """20 representative matmuls of Qwen3-0.6B and Qwen4-35B-A3B (from the HF config fixtures).

    Decode is batch 1 at ``context`` tokens; prefill is ``prefill_tokens`` tokens. MoE experts at
    prefill see ``tokens * top_k / n_experts`` rows each (uniform routing). Attention shapes are per
    KV head with the GQA group as M (``count`` = KV heads).
    """
    q3, q4 = _cfg("qwen3_0p6b"), _cfg("qwen4_35b_a3b")
    out: List[dict] = []

    def add(model, name, m, n, k, count=1, kind="proj"):
        out.append({"model": model, "op": name, "m": int(m), "n": int(n), "k": int(k), "count": int(count),
                    "kind": kind})

    d, f = q3["hidden_size"], q3["intermediate_size"]
    h, kv, hd, V = q3["num_attention_heads"], q3["num_key_value_heads"], q3["head_dim"], q3["vocab_size"]
    T = prefill_tokens
    add("Qwen3-0.6B", "decode.q_proj", 1, h * hd, d)
    add("Qwen3-0.6B", "decode.k_proj", 1, kv * hd, d)
    add("Qwen3-0.6B", "decode.gate_up", 1, 2 * f, d)
    add("Qwen3-0.6B", "decode.down", 1, d, f)
    add("Qwen3-0.6B", "decode.lm_head", 1, V, d)
    add("Qwen3-0.6B", "decode.attn_qk", h // kv, context, hd, kv, kind="attn")
    add("Qwen3-0.6B", "decode.attn_pv", h // kv, hd, context, kv, kind="attn")
    add("Qwen3-0.6B", "prefill.q_proj", T, h * hd, d)
    add("Qwen3-0.6B", "prefill.gate_up", T, 2 * f, d)
    add("Qwen3-0.6B", "prefill.down", T, d, f)
    add("Qwen3-0.6B", "prefill.attn_qk", (h // kv) * T, T, hd, kv, kind="attn")

    d4 = q4["hidden_size"]
    h4, kv4, hd4 = q4["num_attention_heads"], q4["num_key_value_heads"], q4["head_dim"]
    E, topk, fe = q4["num_experts"], q4["num_experts_per_tok"], q4["moe_intermediate_size"]
    add("Qwen4-35B-A3B", "decode.q_proj", 1, h4 * hd4, d4)
    add("Qwen4-35B-A3B", "decode.router", 1, E, d4)
    add("Qwen4-35B-A3B", "decode.experts.gate_up", 1, 2 * fe, d4, topk, kind="moe")
    add("Qwen4-35B-A3B", "decode.experts.down", 1, d4, fe, topk, kind="moe")
    add("Qwen4-35B-A3B", "decode.attn_qk", h4 // kv4, context, hd4, kv4, kind="attn")
    add("Qwen4-35B-A3B", "decode.attn_pv", h4 // kv4, hd4, context, kv4, kind="attn")
    add("Qwen4-35B-A3B", "prefill.experts.gate_up", T * topk // E, 2 * fe, d4, E, kind="moe")
    add("Qwen4-35B-A3B", "prefill.experts.down", T * topk // E, d4, fe, E, kind="moe")
    add("Qwen4-35B-A3B", "prefill.o_proj", T, d4, h4 * hd4)
    return out


def _shape_op(s: dict, fmt: str) -> Op:
    if s["kind"] == "attn":
        return gemm(s["m"], s["n"], s["k"], fmt, s["count"], b_cls="kv_cache")
    return gemm(s["m"], s["n"], s["k"], fmt, s["count"])


def crosscheck_hardware() -> Tuple[HardwareSpec, str]:
    """A deterministic systolic test configuration with an explicit SRAM bus."""
    return systolic_hw(256, 256, sram_link_lanes=8192), "256x256 systolic mapper fixture"


def formula_cycles(s: dict, R: int, C_eff: int, C: int) -> float:
    """folds = ceil(K/R) * ceil(N/C_eff) (x count); M + (R-1) + (C-1) cycles per fold (double-buffered)."""
    folds = math.ceil(s["k"] / R) * math.ceil(s["n"] / C_eff) * s["count"]
    return folds * (s["m"] + (R - 1) + (C - 1))


SENSITIVITY: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], str]] = {
    # name: (mapper options, unit changes, what it changes)
    "budget_x10": ({"timeloop_victory_condition": 1000, "timeloop_search_timeout": 10000}, {},
                   "10x the search budget of noblewoods/mappers/timeloop_search.yaml"),
    "stationary_load_free": ({"timeloop_stationary_load": "free"}, {},
                             "weight tiles load without the R-cycle column shift"),
    "partial_sums_output_format": ({"timeloop_partial_sum_fmt": "output"}, {},
                                   "partial sums leave the array in the output format, not 32-bit"),
    "fold_pipelining_none": ({}, {"fold_pipelining": "none"}, "folds serialized: stream + fill/drain + load"),
    "fold_pipelining_pipelined": ({}, {"fold_pipelining": "pipelined"},
                                  "folds back to back: max(stream, load) per fold, one fill/drain"),
}


def _homes_by_fit(hw: HardwareSpec, op: Op) -> Dict[str, MemoryLevel]:
    """Weights and KV in the farthest level; the op's activations in the nearest level that may hold
    activations (``meta.residency.allowed_classes``) and fits them all, else the farthest."""
    far = hw.memory[-1]
    allowed = (hw.meta.get("residency") or {}).get("allowed_classes") or {}
    act = sum(a.tensor.bytes for a in op.accesses if a.tensor.cls == "activation")
    where = next((m for m in hw.memory if ("activation" in allowed[m.name] if m.name in allowed else True)
                  and act <= m.capacity_bytes), far)
    return homes(hw, op, a=where.name, b=far.name, z=where.name)


def run_crosscheck(fmt: str = "bf16", cache_dir: Optional[str] = None, sensitivity: bool = True) -> dict:
    """Timeloop vs the fold formula and the analytic mapper on the 20 LLM shapes.

    The formula charges ``(M) + (R-1) + (C-1)`` per fold, i.e. folds whose weight load is hidden but
    whose pipeline fill/drain is not (``fold_pipelining: double_buffered``), so the comparison runs the
    preset's array with that setting. The preset as declared is reported alongside.
    """
    hw_decl, hw_desc = crosscheck_hardware()
    unit_decl = next(u for u in hw_decl.compute if u.kind == "systolic")
    hw = with_unit(hw_decl, fold_pipelining="double_buffered") if unit_decl is hw_decl.compute[0] else hw_decl
    unit = next(u for u in hw.compute if u.kind == "systolic")
    R, C = int(unit.shape[0]), int(unit.shape[1])
    C_eff = int(round(C * unit.macs_per_pe_per_cycle[fmt]))
    opts = {} if cache_dir is None else {"timeloop_cache_dir": cache_dir}
    rows = []
    for s in llm_shapes():
        op = _shape_op(s, fmt)
        h = _homes_by_fit(hw, op)
        tl.clear_memory_cache()
        t0 = time.monotonic()
        r = make_mapper("timeloop", **opts).map(op, unit, hw, h)
        first = time.monotonic() - t0
        src = r.timeloop["source"]
        tl.clear_memory_cache()
        t0 = time.monotonic()
        make_mapper("timeloop", **opts).map(op, unit, hw, h)
        cached = time.monotonic() - t0
        an = make_mapper("analytic").map(op, unit, hw, h)
        r_decl = make_mapper("timeloop", **opts).map(op, unit_decl, hw_decl, h)
        an_decl = make_mapper("analytic").map(op, unit_decl, hw_decl, h)
        fc = formula_cycles(s, R, C_eff, C)
        row = {
            **s, "fmt": fmt, "homes": {t: l.name for t, l in h.items()},
            "timeloop_cycles": r.cycles, "timeloop_raw_cycles": r.timeloop["cycles"],
            "timeloop_compute_cycles": r.timeloop["compute_cycles"], "timeloop_bound": r.timeloop["bound"],
            "timeloop_folds_per_array": r.timeloop["folds_per_array"], "timeloop_utilization": r.utilization,
            "analytic_cycles": an.cycles, "analytic_utilization": an.utilization, "formula_cycles": fc,
            "error_vs_formula": r.cycles / fc - 1.0, "error_vs_analytic": r.cycles / an.cycles - 1.0,
            "as_declared": {"fold_pipelining": unit_decl.fold_pipelining, "timeloop_cycles": r_decl.cycles,
                            "analytic_cycles": an_decl.cycles, "timeloop_bound": r_decl.timeloop["bound"],
                            "timeloop_utilization": r_decl.utilization,
                            "error_vs_analytic": r_decl.cycles / an_decl.cycles - 1.0},
            "timeloop_bytes": {l: {t: tr.read_bytes + tr.write_bytes for t, tr in d.items()}
                               for l, d in r.accesses.items()},
            "analytic_bytes": {l: {t: tr.read_bytes + tr.write_bytes for t, tr in d.items()}
                               for l, d in an.accesses.items()},
            "timeloop_mapping": r.timeloop["mapping"],
            "runtime_s": {"first": first, "first_source": src, "cached_memory_cleared": cached},
        }
        if sensitivity:
            row["sensitivity"] = {}
            base = total_bytes(r)
            for name, (o, uc) in ((n, v[:2]) for n, v in SENSITIVITY.items()):
                hv = with_unit(hw, **uc) if uc else hw
                uv = next(u for u in hv.compute if u.kind == "systolic")
                rv = make_mapper("timeloop", **opts, **o).map(op, uv, hv, h)
                row["sensitivity"][name] = {"cycles": rv.cycles, "cycles_change": rv.cycles / r.cycles - 1.0,
                                            "bytes_change": (total_bytes(rv) / base - 1.0) if base else 0.0}
        rows.append(row)
    errs = [abs(x["error_vs_formula"]) for x in rows]
    summ: Dict[str, Any] = {
        "n": len(rows), "max_abs_error_vs_formula": max(errs),
        "median_abs_error_vs_formula": sorted(errs)[len(errs) // 2],
        "n_within_1pct_of_formula": sum(e <= 0.01 for e in errs),
        "max_abs_error_vs_analytic": max(abs(x["error_vs_analytic"]) for x in rows),
        "max_abs_error_vs_analytic_as_declared": max(abs(x["as_declared"]["error_vs_analytic"]) for x in rows),
        "runtime_first_s": {"max": max(x["runtime_s"]["first"] for x in rows),
                            "median": sorted(x["runtime_s"]["first"] for x in rows)[len(rows) // 2]},
        "runtime_cached_s_max": max(x["runtime_s"]["cached_memory_cleared"] for x in rows)}
    if sensitivity:
        summ["sensitivity_max_abs_cycles_change"] = {
            n: max(abs(x["sensitivity"][n]["cycles_change"]) for x in rows) for n in SENSITIVITY}
        summ["sensitivity_max_abs_bytes_change"] = {
            n: max(abs(x["sensitivity"][n]["bytes_change"]) for x in rows) for n in SENSITIVITY}
    return {
        "what": "Timeloop mapper cycles vs the analytic systolic formula folds*(M+(R-1)+(C-1)), "
                "folds=ceil(K/R)*ceil(N/C_eff)*count, and vs the 'analytic' mapper, on 20 Qwen3-0.6B / "
                "Qwen4-35B-A3B matmuls (array run with fold_pipelining double_buffered, the formula's "
                "assumption; 'as_declared' repeats both mappers with the preset's own fold_pipelining)",
        "hardware": hw_desc, "unit": {"R": R, "C": C, "C_eff": C_eff, "count": unit.count, "fmt": fmt,
                                      "dataflow": unit.dataflow, "fold_pipelining": unit.fold_pipelining,
                                      "declared_fold_pipelining": unit_decl.fold_pipelining},
        "homes_rule": "weights and KV cache in the farthest level; activations in the nearest level whose "
                      "meta.residency.allowed_classes admits activations and that holds all of the op's "
                      "activations, else the farthest",
        "timeloop": tl.timeloop_version(), "options": tl.TimeloopOptions.from_mapper_options(**opts).search_key(),
        "sensitivity_variants": {k: v[2] for k, v in SENSITIVITY.items()},
        "summary": summ, "shapes": rows,
    }


@needs_timeloop
def test_d_crosscheck_llm_shapes_against_analytic_formula():
    write = bool(os.environ.get("NOBLEWOODS_WRITE_CROSSCHECK"))
    res = run_crosscheck(sensitivity=write)
    if write:
        CROSSCHECK_JSON.write_text(json.dumps(res, indent=1, default=str) + "\n")
    rows = res["shapes"]
    assert len(rows) == 20
    for x in rows:
        # Timeloop never beats the fold formula: it can only add bandwidth stalls
        assert x["timeloop_cycles"] >= x["formula_cycles"] * (1 - 1e-9), x["op"]
        # unless a memory level is the bottleneck, the two agree exactly
        if x["timeloop_bound"] in ("compute", "mxu_pe"):
            assert abs(x["error_vs_formula"]) < 1e-6, x["op"]
        # the analytic mapper and Timeloop agree on the preset as declared where Timeloop is not memory-bound
        if x["as_declared"]["timeloop_bound"] in ("compute", "mxu_pe"):
            assert abs(x["as_declared"]["error_vs_analytic"]) < 1e-6, x["op"]
    if "sensitivity_max_abs_cycles_change" in res["summary"]:
        # the default search budget is converged: 10x the budget changes no cycle count
        assert res["summary"]["sensitivity_max_abs_cycles_change"]["budget_x10"] < 1e-9


if __name__ == "__main__":
    res = run_crosscheck()
    CROSSCHECK_JSON.write_text(json.dumps(res, indent=1, default=str) + "\n")
    for x in res["shapes"]:
        print(f"{x['model']:14s} {x['op']:26s} {x['count']:4d}x({x['m']:5d},{x['n']:6d},{x['k']:5d}) "
              f"tl={x['timeloop_cycles']:12.0f} formula={x['formula_cycles']:12.0f} "
              f"err={x['error_vs_formula'] * 100:+7.1f}% bound={x['timeloop_bound']:22s} "
              f"t={x['runtime_s']['first']:.1f}s/{x['runtime_s']['cached_memory_cleared'] * 1e3:.0f}ms")
    print(json.dumps(res["summary"], indent=1))


def test_wall_clock_limit_is_a_hang_guard_that_publishes_no_mapping(tmp_path, monkeypatch):
    # A search still running at the guard would hand back whatever its host speed reached.
    mapper = tmp_path / "timeloop-mapper"
    mapper.write_text("#!/bin/sh\necho 'Summary Stats' > timeloop-mapper.stats.txt\nexec sleep 30\n")
    mapper.chmod(0o755)
    monkeypatch.setenv("NOBLEWOODS_TIMELOOP_BIN", str(mapper))
    with pytest.raises(tl.TimeloopHostTimeout, match="host hang guard after 0.5 seconds") as caught:
        tl._run_timeloop("mapper: {}\n", _opts(wall_timeout_s=0.5))
    assert not isinstance(caught.value, tl.EvaluationError)
