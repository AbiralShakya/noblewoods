"""Each circuit-options function reproduces the report's own numbers for the report's own inputs."""
import math

import pytest

from noblewoods import circuit_options as C


@pytest.fixture(scope="module")
def lib():
    return C.load_library()


def test_router_spacing_law(lib):
    # one ungated hop equals 4.3 mm of bus; gated 2.5 mm; across the die at the tile pitch (30 hops) 7.9 pJ/bit, ~10x the bus
    assert round(236 / C.E_WIRE_FJ_PER_MM, 1) == 4.3 and round(136 / C.E_WIRE_FJ_PER_MM, 1) == 2.5
    assert round(C.router_path_pj_per_bit(30, 14.49, lib=lib), 1) == 7.9
    assert round(C.router_path_pj_per_bit(30, 14.49, lib=lib) / (14.49 * C.E_WIRE_FJ_PER_MM / 1000), 0) == 10
    assert C.router_vs_bus(1.0, lib=lib) == pytest.approx(1 + 236 / 55)


def test_on_die_link_report_inputs(lib):
    r = C.on_die_link(1.0, 14.49, lib=lib)
    assert round(r["bus.fullswing.resized"]["fj_per_bit"]) == 797          # 55 fJ/bit/mm x 14.49 mm (measured 799)
    assert r["bus.lowswing.shielded"]["ok"] and r["bus.lowswing.shielded"]["hops"] == 2
    assert round(r["bus.lowswing.shielded"]["fj_per_bit"]) == 305
    assert not r["bus.fullswing.typ_sized"]["ok"]
    assert not C.on_die_link(1, 14.49, shields_available=False, lib=lib)["bus.lowswing.shielded"]["ok"]
    assert not C.on_die_link(1, 1.0, lib=lib)["bus.lowswing.shielded"]["ok"]          # below the 1.4 mm crossover
    assert round(C.on_die_link(1, 14.49, a_vt_mv_um=3.0, lib=lib)["bus.lowswing.shielded"]["fj_per_bit"]) == 364


def test_vertical_io_bandwidth(lib):
    assert round(C.vertical_io("bond", 9, 1.0, lib=lib)["tbps_per_mm2"], 3) == 3.886
    assert round(C.vertical_io("bond", 4.5, 1.0, lib=lib)["tbps_per_mm2"], 2) == 15.54
    assert round(C.vertical_io("bump", 40, 1.0, lib=lib)["tbps_per_mm2"], 3) == 0.174
    assert round(C.vertical_io("bond", 9, 100.0, lib=lib)["tbps"] / 8, 0) == 49          # 49 TB/s per 100 mm^2 (48.6 after P/G)
    assert C.bounce_ok("bond", 9, 160, lib=lib)["ok"] and not C.bounce_ok("bump", 55, 60, lib=lib)["ok"]


def test_feed_from_above(lib):
    assert not C.feed_tile_from_above("bump", lib=lib)["ok"]
    assert C.feed_tile_from_above("bond", lib=lib)["period_ns"] == 3.51


def test_stacked_sram_wash(lib):
    assert C.stacked_sram(11.9, 1, lib=lib)["delta_pct"] == pytest.approx(7.65)
    assert C.stacked_sram(0.01, 2, lib=lib)["verdict"] == "wash"
    assert C.stacked_sram(0.0019 * 1e0, 1, lib=lib)["verdict"] == "wash"                  # published 1.9 pW/bit cell


def test_interposer(lib):
    r = C.interposer_link(4.0, 8, lib=lib)
    assert r["unterminated"]["fj_per_bit"] == 246 and r["low_swing_300mV"]["fj_per_bit"] == 137
    assert not r["series"]["ok"] and not r["far_end_parallel"]["ok"]
    assert r["model"]["transmission_line"] and not r["model"]["rc_ladder_valid"]
    assert not C.interposer_link(12.0, 8, lib=lib)["unterminated"]["ok"]


def test_clock_and_gating(lib):
    assert C.clock_tree_max_sinks() == 26 or C.clock_tree_max_sinks() == 27          # 100/(2.2*1.17*1.44) = 26.98
    assert math.isclose(100 / (2.2 * 1.17 * 1.44), 26.98, abs_tol=0.01)
    assert C.array_clock("never_gated", 16, lib=lib)["j_per_token_pct"] == -22.1
    assert C.array_clock("coarse_gated", 16, lib=lib)["j_per_token_pct"] == -3.7
    assert C.power_gate(105, lib=lib)["ok"] and not C.power_gate(80, lib=lib)["ok"]
    assert C.simultaneous_wake(42, lib=lib)["ok"] and not C.simultaneous_wake(43, lib=lib)["ok"]
    assert C.simultaneous_wake(8, lib=lib)["droop_mv_est"] < 55


def test_two_die_and_pipeline(lib):
    assert C.two_die_clocking(lib=lib)["choice"] == "shared_opposite_edge"
    assert C.two_die_clocking(period_ps=900, lib=lib)["choice"] == "forwarded_strobe"
    assert not C.pipeline_stage_helps(4, 5)["ok"] and C.pipeline_stage_helps(6, 5)["ok"]


def test_state_schemes(lib):
    rows = {r["scheme"].split(" (")[0]: r for r in C.state_schemes(lib=lib)}
    assert rows["bf16 RTN"]["total_pj_per_element"] == 161.5
    lo = [r for r in C.state_schemes(lib=lib) if r["scheme"].startswith("LoReS")][0]
    assert not lo["ok"] and lo["total_pj_per_element"] == 146.1
    assert [r for r in C.state_schemes(hbm_bound=True, lib=lib) if r["scheme"].startswith("LoReS")][0]["ok"]


def test_every_bottleneck_has_options(lib):
    for b in ("link_energy", "link_bandwidth", "array_clock_energy", "idle_leakage", "slow_unit", "state_precision",
              "vertical_io_count", "supply_noise"):
        assert C.options_for(b, lib)
    rec = C.recommend("link_energy", bits_per_token=1e9, length_mm=14.49)
    assert any(r["id"] == "bus.lowswing.shielded" and r["costs"]["ok"] for r in rec)
