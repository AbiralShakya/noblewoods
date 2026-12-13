"""noblewoods.derivations.link_power_split: where link energy is dissipated (fast; no evaluator runs)."""

import json
import math
import shutil

import pytest

from noblewoods.derivations import link_power_split as lps
from silicon.links import Channel


def _line(r_ohm, c_ff):
    return Channel("wire", (("RC", r_ohm, c_ff, 0.0),), 1.0, "test line", repeatable=True)


def test_lumped_rc_splits_by_resistance():
    # one capacitor charged through R1 + R2 in series: same current, energy in proportion to R
    caps = [1.0, 2.0]
    res = [(-1, 0, 300.0), (0, 1, 100.0)]
    e = lps.rc_dissipation(caps, res)
    assert sum(e) == pytest.approx(0.5 * sum(caps), rel=1e-9)
    ch = Channel("bond", (("R", 100.0), ("C", 2.0, 0.0)), 1.0, "lumped")
    sp = lps.channel_split(300.0, ch, c_near_ff=0.0, c_far_ff=0.0)
    assert sp["driver"] == pytest.approx(0.75, rel=1e-9)
    assert sum(x["f"] for x in sp["elems"]) == pytest.approx(0.25, rel=1e-9)


def test_distributed_line_limits():
    # weak driver on a short line: the line charges almost uniformly, current (1 - x) I -> wire share R_w / (3 R_d)
    sp = lps.channel_split(10000.0, _line(100.0, 100.0), c_near_ff=1e-3)
    assert sum(x["f"] for x in sp["elems"]) == pytest.approx(100.0 / (3 * 10000.0), rel=0.02)
    # strong driver: nearly everything in the line (the ladder's near-end half-section, 1/(2 N_SUB) of the line
    # capacitance, charges through the driver alone: an O(1/N) discretisation share); shares always sum to 1
    sp = lps.channel_split(1.0, _line(1000.0, 100.0), c_near_ff=1e-3)
    assert sp["driver"] < 1.0 / lps.N_SUB
    assert sp["driver"] + sum(x["f"] for x in sp["elems"]) == pytest.approx(1.0, rel=1e-9)
    # energy is front-loaded along the line (the near end carries the whole charging current)
    f = [x["f"] for x in sp["elems"]]
    assert f[0] > f[len(f) // 2] > f[-1]


def test_hybrid_bond_channel_energy_on_tx_die():
    ls = lps.link_sites("45nm", "hybrid_bond_3d", {"pitch_um": 4.0}, driver="linear")
    bw = lps.by_where(ls["sites"], 0.5)
    assert sum(bw.values()) == pytest.approx(1.0)
    assert bw["bond"] < 1e-4 and bw["off"] == 0.0 and bw["route"] == 0.0
    ch = [s for s in ls["sites"] if "resistance" in s["what"]]
    e_ch = sum(s["e_toggle_pj"] for s in ch)
    assert sum(s["e_toggle_pj"] for s in ch if s["where"] == "tx") / e_ch > 0.9999
    # per-site energies add up to the LinkDesign's (checked inside link_sites too)
    assert sum(s["e_toggle_pj"] for s in ls["sites"]) == pytest.approx(ls["e_toggle_pj"], rel=1e-6)


def test_interposer_rdl_is_off_die_and_driver_dominates():
    ls = lps.link_sites("45nm", "interposer_25d", {"length_mm": 4.0}, driver="linear")
    bw = lps.by_where(ls["sites"], 0.5)
    assert 0.0 < bw["off"] < 0.1 < bw["rx"] + 0.9 and bw["tx"] > 0.85
    assert sum(bw.values()) == pytest.approx(1.0)


def test_symmetric_repeated_wire_splits_by_length():
    ls = lps.link_sites("45nm", "wire_2d", {"layer": "M8", "length_mm": 10.0}, driver="linear")
    assert ls["n_repeaters"] % 2 == 0, "test assumes an even repeater count (mid-placed repeater)"
    route = [("a", 5.0), ("b", 5.0)]
    read = lps.place(ls["sites"], "a", "b", route, 0.5)
    write = lps.place(ls["sites"], "b", "a", route[::-1], 0.5)
    assert sum(read.values()) == pytest.approx(1.0)
    assert read["a"] == pytest.approx(write["b"], rel=1e-12)
    assert lps.mix(read, write, 0.5)["a"] == pytest.approx(0.5, abs=1e-12)
    assert read["a"] == pytest.approx(0.5, abs=0.08)        # end effects: driver at a, receiver at b
    # an unequal route moves the split with the length
    r2 = lps.place(ls["sites"], "a", "b", [("a", 3.0), ("b", 7.0)], 0.5)
    assert r2["a"] < read["a"] - 0.1


def test_place_off_die_and_bond_rules():
    sites = [lps._site("tx", toggle=1.0), lps._site("rx", toggle=1.0), lps._site("off", toggle=2.0),
             lps._site("bond", toggle=4.0)]
    on = lps.place(sites, "m", "s", activity=1.0)
    assert on == pytest.approx({"m": 4.0 / 8, "s": 4.0 / 8})
    sep = lps.place(sites, "m", "s", activity=1.0, off="pkg")
    assert sep == pytest.approx({"m": 3.0 / 8, "s": 3.0 / 8, "pkg": 2.0 / 8})


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not installed")
def test_iv_driver_matches_linear_where_it_must():
    iv = lps.driver_iv("45nm")
    assert iv["i_pu"][0] > 0 and iv["i_pd"][-1] > 0 and abs(iv["i_pu"][-1]) < 1e-6
    # no channel resistance: the driver dissipates everything, whatever its I-V
    ch = Channel("bond", (("C", 50.0, 0.0),), 1.0, "lumped")
    sp = lps.channel_split(1000.0, ch, c_near_ff=1.0, iv=iv, size=4.0)
    assert sp["driver"] == pytest.approx(1.0, abs=1e-9)
    # a velocity-saturated driver is a current source over most of the swing: more energy in the line than the
    # delay-equivalent resistance predicts (ngspice: 1.4x on the tile benches, data/derivations/link_power_split.json)
    line = _line(100.0, 600.0)
    lin = lps.channel_split(300.0, line, c_near_ff=5.0)
    ivs = lps.channel_split(300.0, line, c_near_ff=5.0, iv=iv, size=1726.37 / 300.0)
    f_lin, f_iv = (sum(x["f"] for x in s["elems"]) for s in (lin, ivs))
    assert 1.2 * f_lin < f_iv < 2.0 * f_lin


def test_published_json_is_consistent():
    p = lps.JSON_PATH
    if not p.exists():
        pytest.skip("recorded SPICE comparison is unavailable")
    d = json.loads(p.read_text())
    for preset, blk in d["recommended_yaml"].items():
        assert 0.0 <= blk["link_die_fraction"] <= 1.0
        for ln, rule in blk["power_keys"].items():
            if isinstance(rule, dict):
                assert math.isclose(sum(rule.values()), 1.0, abs_tol=1e-9), (preset, ln, rule)
                assert all(v >= 0 for v in rule.values())
    for name, chk in d["spice_check"].items():          # the I-V driver model against ngspice, per-bin shares
        assert chk["max_abs_share_error"]["iv"] < 0.03, name
