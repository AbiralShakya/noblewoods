"""Tests for noblewoods/derivations/dram_efficiency.py and the ``ramulator`` memory backend adapter.

Fast: cached Ramulator tables, the measured stream file and data/derivations inputs only."""

from __future__ import annotations

import hashlib
import json
import math

import pytest

from noblewoods.backends import ramulator as ram
from noblewoods.derivations import dram_efficiency as de
from noblewoods.mappers.base import EvaluationError


def test_measured_points_read_from_sources():
    pts = de.measured_points()
    h200 = {p["read_fraction"]: p["fraction"] for p in pts if p["chip"] == "H200"}
    assert h200[1.0] == pytest.approx(4520.4 / 4800, rel=1e-4)
    assert h200[0.5] == pytest.approx(3977.5 / 4800, rel=1e-6)
    measured = [p for p in pts if "memory_stream.copy" in p["source"]][0]
    assert measured["fraction"] == pytest.approx(0.8532, abs=1e-4)
    # excluded points carry a reason
    assert all(p.get("why_not_used") for p in pts if not p["use"])


def test_measured_stream_mean_of_chip_means_and_loo():
    m05 = de.measured_stream(0.5)
    assert m05["chips"] == ["A100", "H100", "H200"]
    a100 = ((1748027.292e6 / 2.039e12) + 0.85324) / 2
    assert m05["fraction"] == pytest.approx((a100 + 0.91445 + 3977.5 / 4800) / 3, rel=1e-3)
    loo = de.measured_stream(0.5, exclude_chip="H100")
    assert loo["chips"] == ["A100", "H200"]
    # piecewise linear between measured read fractions
    mid = de.measured_stream(0.75)["fraction"]
    lo, hi = de.measured_stream(2 / 3)["fraction"], de.measured_stream(1.0)["fraction"]
    assert min(lo, hi) - 1e-9 <= mid <= max(lo, hi) + 1e-9


def test_stream_validation_ranks_variants():
    s = de.validate_stream()["summary"]
    # the recommendation rests on this ordering of held-out errors
    assert s["measured_loo"]["mean_abs"] < s["anchored_held_out"]["mean_abs"] < s["raw"]["mean_abs"]
    assert s["measured_loo"]["max_abs"] < 0.11
    assert s["raw"]["max_abs"] > 0.15


def test_anchor_is_exact_in_sample_and_off_on_h100():
    rows = de.validate_stream()["rows"]
    h200 = [r for r in rows if r["chip"] == "H200" and r["anchored"] is not None]
    assert all(abs(r["err_anchored"]) < 1e-9 for r in h200)
    h100_copy = [r for r in rows if r["chip"] == "H100" and r["read_fraction"] == 0.5][0]
    assert h100_copy["err_anchored"] == pytest.approx(0.829 / 0.9144 - 1, abs=0.005)


def test_gather_ratio_validated_on_measured_large_rows():
    g = de.validate_gather()
    assert all(r["row_bytes"] >= 1024 for r in g["rows"] if not r["issue_bound"])
    assert all(r["issue_bound"] for r in g["rows"] if r["row_bytes"] <= 512)
    for il in (512, 1024, 2048):
        assert g["summary_measured_copy_x_ratio"][il]["max_abs"] < 0.015
        assert g["summary_loo_copy_x_ratio"][il]["max_abs"] < 0.04
    assert g["summary_measured_copy_x_ratio"][256]["mean_abs"] > 0.4      # a 256 B per-channel chunk is rejected
    assert g["summary_raw_gather"][1024]["mean_abs"] > 0.15
    assert g["a100_dram_read_bytes_per_row_ncu"][16] == pytest.approx(64, abs=1)


def test_random_efficiency_is_stream_times_ratio():
    s1 = de.measured_stream(1.0)["fraction"]
    r = ram.access_profile("hbm3", "gather", row_bytes=256)["simulated_fraction"]
    s = ram.access_profile("hbm3", "stream_read")["simulated_fraction"]
    assert de.random_access_efficiency("hbm3", 2048, 256) == pytest.approx(s1 * r / s)
    assert de.random_access_efficiency("lpddr5x", 2048, 2048) == pytest.approx(
        ram.access_profile("lpddr5x", "gather", row_bytes=2048)["simulated_fraction"])


def test_hbm_idle_vs_h200():
    h = de.hbm_idle()
    assert h["ayna_w_per_stack"] == pytest.approx(16 * 0.328798, rel=1e-4)
    assert h["measured_w_per_stack"] == pytest.approx((44.95 + 35.55 + 34.75) / 3 / 6, rel=1e-6)
    assert h["ayna_err_vs_measured"] == pytest.approx(-0.178, abs=0.002)
    assert h["preset_err_vs_measured"] < -0.5


def test_energy_decomposition_closes():
    for s in ("hbm3", "lpddr5x"):
        d = de.energy_decomposition(s)
        assert d["column_read_pj_per_bit"] + d["act_pj_per_bit_in_run"] < d["incremental_pj_per_bit"] * 1.05
    assert de.energy_decomposition("hbm3")["pj_per_activate"] == pytest.approx(1713.13, rel=1e-4)
    lp = de.energy_decomposition("lpddr5x")
    assert lp["page_bits"] == 16384 and lp["pj_per_activate"] == pytest.approx(598.6, rel=1e-3)


def test_sedram_closed_form():
    se = de.sedram_efficiency()
    t = se["timing_ns"]
    d = 128 * 3.76
    expect = d / (t["tRCD"] + d + t["tRTP"] - 3.76 + t["tRP"]) * (1 - se["refresh_busy"])
    assert se["stream"](1.0) == pytest.approx(expect)
    assert se["refresh_busy"] == pytest.approx(8192 * t["tRC"] / t["tREFW"])
    g64 = se["gather"](64)
    assert g64 == pytest.approx(4 * 3.76 / t["tRC"] * (1 - se["refresh_busy"]))      # tRAS + tRP bound
    assert se["stream"](0.0) < se["stream"](0.5) < se["stream"](1.0)
    e = de.sedram_energy()
    assert e["low"] < 0.66 < e["high"] < e["old_total_pj_per_bit"]
    assert e["recommended_split"]["sedram_if.energy_pj_per_bit"] + e["recommended_split"][
        "dram3d.energy_pj_per_bit"] == pytest.approx(e["central"])
    i = de.sedram_idle()
    assert i["floor_w"] < i["preset_w"] < i["lpddr5x_per_gbit_w"] < i["high_w_2x_refresh"]
    assert i["lpddr5x_per_gbit_w"] == pytest.approx(2 * i["preset_w"], rel=0.01)


def test_published_json_in_sync():
    with open(de.JSON_PATH) as f:
        pub = json.load(f)
    fresh = de.build()
    assert pub["preset_values"] == fresh["preset_values"]
    assert pub["validation"]["stream"]["summary"] == fresh["validation"]["stream"]["summary"]
    for rel, sha in {**pub["provenance"]["tables"], **pub["provenance"]["inputs"]}.items():
        assert hashlib.sha256((de.REPO / rel).read_bytes()).hexdigest() == sha, rel


# ---- ramulator memory backend adapter ------------------------------------------------

def _lvl(**kw):
    base = {"name": "hbm", "technology": "hbm3", "energy_pj_per_bit": 4.5, "stream_efficiency": 0.9,
            "random_access_efficiency": 0.5}
    base.update(kw)
    return base


def test_adapter_follows_pattern():
    be = ram.RamulatorMemory(channel_interleave_bytes={"hbm": 2048})
    f1, e1 = be.access_efficiency(_lvl(), "stream", read_fraction=1.0)
    f5, e5 = be.access_efficiency(_lvl(), "stream", read_fraction=0.5)
    assert f1 == pytest.approx(de.measured_stream(1.0)["fraction"]) and e1 == pytest.approx(4.5)
    assert f5 == pytest.approx(de.measured_stream(0.5)["fraction"]) and e5 > e1
    g64, eg = be.access_efficiency(_lvl(), "random", row_bytes=64)
    g2k, _ = be.access_efficiency(_lvl(), "random", row_bytes=2048)
    assert g64 < g2k < f1 and eg > e1
    raw = ram.RamulatorMemory(variant="raw", channel_interleave_bytes={"hbm": 2048})
    assert raw.access_efficiency(_lvl(), "stream", read_fraction=1.0)[0] == pytest.approx(0.99342, abs=1e-4)


def test_adapter_no_silent_fallback():
    be = ram.RamulatorMemory()
    with pytest.raises(EvaluationError):
        be.access_efficiency(_lvl(), "stream")                       # no read fraction
    with pytest.raises(EvaluationError):
        be.access_efficiency(_lvl(), "random", row_bytes=256)        # no interleave
    with pytest.raises(EvaluationError):
        ram.RamulatorMemory(variant="raw").access_efficiency(_lvl(), "stream", read_fraction=0.2)
    with pytest.raises(EvaluationError):
        ram.RamulatorMemory(variant="guess")


def test_adapter_sram_uses_fields_and_sedram_adds_activation():
    from noblewoods.spec import MemoryLevel
    be = ram.RamulatorMemory(channel_interleave_bytes={"d3": 2048})
    sram = MemoryLevel(name="s", capacity_bytes=1e6, bandwidth_bytes_per_s=1e12, energy_pj_per_bit=0.3,
                       stream_efficiency=1.0, technology="sram")
    assert be.access_efficiency(sram, "stream", read_fraction=0.5) == (1.0, 0.3)
    d3 = _lvl(name="d3", technology="sedram", energy_pj_per_bit=0.7)
    f, e = be.access_efficiency(d3, "stream", read_fraction=1.0)
    assert f == pytest.approx(de.sedram_efficiency()["stream"](1.0)) and e == pytest.approx(0.7)
    f, e = be.access_efficiency(d3, "random", row_bytes=64)
    assert e == pytest.approx(0.7 + de.sedram_energy()["activate_extra_pj_per_bit"](64))
    assert math.isclose(f, de.sedram_efficiency()["gather"](64))
