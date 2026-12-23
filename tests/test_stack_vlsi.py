"""The lowswing, clock and gating steps: their stored ngspice runs, against reruns, hand formulas, other decks and published parts."""
import base64
import math
import shutil

import numpy as np
import pytest

from vlsr.stack.steps import _vlsi_spice as S
from vlsr.stack.steps import clock, gating, lowswing

ngspice = pytest.mark.skipif(shutil.which(S.NG) is None, reason="ngspice is not installed")


@pytest.fixture(scope="module")
def ls():
    return lowswing.data()


@pytest.fixture(scope="module")
def ck():
    return clock.data()


@pytest.fixture(scope="module")
def gt():
    return gating.data()


def link(d, node, hop, vs, m):
    return next(x for x in d["links"] if x["node"] == node and abs(x["hop"] - hop) < 1e-3 and x["vs"] == vs and x["m"] == m)


def energy(x, a=.5):
    return sum(x[k][0] + a * x[k][1] for k in ("wire", "driver", "latch", "clock", "sr"))


def unpack(text, rows):
    return np.frombuffer(base64.b64decode(text), "<i2").reshape(rows, -1) / 1000


# ---------------------------------------------------------------- low swing
@ngspice
def test_a_low_swing_run_repeats(ls):
    """One stored case, run again: same deck, same energy, same decisions."""
    x = link(ls, 45, 0, .3, 2.5)
    deck, keep, bits, v = S.lowswing_deck(45, "typical", 0, .3, 2.5)
    assert S.digest(deck) == x["deck"]
    r = S.run(deck)
    t, per = r["time"], S.PERIOD
    q = -np.interp([S.T0 + 2 * per, S.T0 + 10 * per], t, np.concatenate([[0], np.cumsum((r["i(vcb)"][1:] + r["i(vcb)"][:-1]) / 2 * np.diff(t))]))
    assert (q[1] - q[0]) / 8 * v * 1e3 == pytest.approx(x["clock"][0], rel=.02)
    assert [int(np.interp(S.T0 + (k + 1.8) * per, t, r["v(qb)"]) > v / 2) for k in range(1, len(bits))] == bits[1:]


def test_every_stored_45nm_deck_is_the_one_in_the_code(ls):
    for x in ls["links"]:
        if x["node"] == 45:
            assert S.digest(S.lowswing_deck(45, "typical", x["hop"], x["vs"], x["m"])[0]) == x["deck"]


def test_low_swing_energy_against_the_earlier_sign_off_decks(ls):
    """Both designs were signed off with a full 127-bit random pattern in other decks: 427.8 fJ/bit at 45 nm (two stages of
    7.245 mm) and 235.5 fJ/bit at 7 nm (nine of 1.61 mm)."""
    assert 2 * energy(link(ls, 45, 7.25, .3, 2.5)) == pytest.approx(427.8, rel=.03)
    assert 9 * energy(link(ls, 7, 1.61111, .3, 28)) == pytest.approx(235.5, rel=.03)


def test_wire_charge_by_hand(ls):
    """Energy per flip = c L V V_sw / 2, plus what the driver and comparator hang on the line (under 10 %)."""
    for node, hop, m in ((45, 3.625, 1), (7, .90625, 7)):
        w, V = ls["wire"][str(node)], ls["supply"][str(node)]
        hand = (w["cg"] + 2 * w["cc"]) * hop * V * .3 / 2
        assert hand < link(ls, node, hop, .3, m)["wire"][1] < 1.1 * hand


def test_full_swing_energy_against_the_repeater_study(ls):
    """844 fJ/bit over 14.49 mm at 45 nm (eight repeaters of size six); 281.1 fJ/bit at 7 nm with four flops of 1.43 fJ."""
    f = {(x["node"], x["length"]): x for x in ls["full"]}
    assert f[45, 14.5]["toggle_fj"] / 2 == pytest.approx(844, rel=.02)
    assert f[7, 14.5]["toggle_fj"] / 2 + 4 * ls["flop_fj"]["7"] == pytest.approx(281.1, rel=.05)


def test_break_even_formula_against_the_solved_crossing(ls):
    """L* = E_clk / ((a/2) c V (V (1+o) - V_sw)) is within 15 % of where the 45 nm curves cross."""
    a, V, vs, w = .5, 1.1, .3, ls["wire"]["45"]
    c = w["cg"] + 2 * w["cc"]
    f = {x["length"]: x for x in ls["full"] if x["node"] == 45}
    gap = lambda L: energy(link(ls, 45, L, vs, 2.5)) - a * f[L]["toggle_fj"] - f[L]["leak_fj"] - ls["flop_fj"]["45"]
    solved = 1.8125 + 1.8125 * gap(1.8125) / (gap(1.8125) - gap(3.625))
    x, over = link(ls, 45, 1.8125, vs, 2.5), f[7.25]["toggle_fj"] / (.5 * c * 7.25 * V * V) - 1
    fixed = sum(x[k][0] for k in ("wire", "driver", "latch", "clock", "sr")) - ls["flop_fj"]["45"]
    assert fixed / (a / 2 * c * V * (V * (1 + over) - vs)) == pytest.approx(solved, rel=.15)


def test_low_swing_wins_on_a_long_wire_and_loses_on_a_bond(ls):
    f = {(x["node"], x["length"]): x for x in ls["full"]}
    assert energy(link(ls, 45, 7.25, .3, 2.5)) < .55 * f[45, 7.25]["toggle_fj"] / 2
    assert energy(link(ls, 45, 0, .3, 2.5)) > 5 * (f[45, 0]["toggle_fj"] / 2 + ls["flop_fj"]["45"])


def test_low_swing_against_published_links(ls):
    """45 nm: 29.7 fJ/bit/mm against 28 (Twente, 90 nm) and 40.4 (MIT, 45 nm SOI). 7 nm: 16.1 inside NVIDIA's 6.5 to 23.3 at 16 nm."""
    a = {x["label"]: x["fj_per_bit_mm"] for x in ls["art"] if "fj_per_bit_mm" in x}
    here = energy(link(ls, 45, 7.25, .3, 2.5)) / 7.25
    twente, mit, nvidia = list(a.values())
    assert .9 * twente < here < mit
    assert nvidia[0] < 9 * energy(link(ls, 7, 1.61111, .3, 28)) / 14.5 < nvidia[1]


def test_comparator_offset(ls):
    """Pelgrom's law sets each threshold shift. An input device's shift must read one for one at the input. The 7 nm sum matches
    the ASAP7 port's Monte Carlo (19.8 mV at 28 x, 33.5 mV at 7 x and 0.2 V)."""
    for o in ls["offsets"]:
        d = S.SA[o["node"]]
        w = d["inp"] * o["m"]
        assert o["parts"]["inp"][0] == pytest.approx(S.A_VT[o["node"]] / math.sqrt(S.AREA[o["node"]](w)), rel=.01)
        assert o["parts"]["inp"][1] == pytest.approx(o["parts"]["inp"][0], abs=.4)
    s = {(o["node"], o["vs"], o["m"]): o["sigma_mv"] for o in ls["offsets"]}
    assert s[7, .3, 28] == pytest.approx(19.8, rel=.05) and s[7, .2, 7] == pytest.approx(33.5, rel=.05)
    # 45 nm: below the earlier Monte Carlo's 21.1 and 13.3 mV, whose delvto setting overstates a threshold shift
    assert .7 * 21.1 < s[45, .3, 1] < 21.1 and .7 * 13.3 < s[45, .3, 2.5] < 13.3


def test_comparator_against_a_published_one(ls):
    """Energy x offset^2 is the size-free figure. The Twente double-tail latch is 92 fJ x (8 mV)^2 = 5.9 pJ mV^2; ours at the slow
    corner's offset is about twice as much, so it is not optimistic."""
    x, o = link(ls, 45, 7.25, .3, 2.5), next(o for o in ls["offsets"] if (o["node"], o["vs"], o["m"]) == (45, .3, 2.5))
    ratio = (x["latch"][0] + x["clock"][0]) * o["sigma_mv"] ** 2 / (92 * 64)
    assert 1 < ratio < 3


# ---------------------------------------------------------------- clock
@ngspice
def test_a_flip_flop_run_repeats(ck):
    from vlsr.stack.steps import _vlsi_build as B
    f = next(x for x in ck["flops"] if (x["node"], x["corner"]) == (45, "typical"))
    assert B.settle(45, "typical", "rise", lead=400) == pytest.approx(f["rise"]["c2q_ps"], rel=.01)
    assert B.settle(45, "typical", "rise", lead=f["rise"]["captured_until_ps"] - 3) is None


def test_flip_flop_against_the_calibration_bench(ck):
    """silicon.calibrate measures the same cell in its own bench: clock to output 3.354 FO4 of 10.4 ps = 34.9 ps, with a lighter load."""
    f = next(x for x in ck["flops"] if (x["node"], x["corner"]) == (45, "typical"))
    assert 34.9 < f["rise"]["c2q_ps"] < 1.25 * 34.9
    slow, fast = (next(x for x in ck["flops"] if (x["node"], x["corner"]) == (45, c))["rise"]["c2q_ps"] for c in ("slow", "fast"))
    assert fast < f["rise"]["c2q_ps"] < slow


def test_flip_flop_gets_slower_near_setup_and_then_misses(ck):
    for f in ck["flops"]:
        got = [e["c2q_ps"] for e in f["edges"]]
        k = got.index(None)
        assert all(x is None for x in got[k:]) and got[k - 1] > got[0]


def test_clock_gate_ignores_an_enable_that_moves_while_the_clock_is_high(ck):
    for c in (x for x in ck["cells"] if x["cell"] == "gate"):
        w = dict(zip(c["keys"], unpack(c["wave"], len(c["keys"]))))
        V = 1.1 if c["node"] == 45 else .7
        clk, out, en = w["ck"] > V / 2, w["q"] > V / 2, w["d"] > V / 2
        assert np.any(np.diff(en.astype(int))[clk[1:]])                          # the test does move it
        runs = lambda x: [len(r) for r in "".join("1" if b else "0" for b in x).split("0") if r]
        assert min(runs(out)) >= min(runs(clk)) - 3                              # and every output pulse is whole


def test_clock_tree_is_the_layouts(ck):
    """26,975 buffers at depth 124, and our arrival times within 8 % of OpenSTA's 19.6 to 80.9 ns."""
    t = ck["tree"]
    assert (t["buffers"], t["depth"], t["sinks"]) == (26975, 124, 4892)
    assert t["ours_ns"] == pytest.approx(t["sta_ns"], rel=.08)
    assert len(base64.b64decode(t["xy"])) == 4 * t["buffers"]


# ---------------------------------------------------------------- gating
@ngspice
def test_leakage_against_the_card(gt):
    r = S.run(S.leak_deck(45, "VTL", 25))
    x = next(q for q in gt["leak"] if (q["node"], q["flavour"], q["temp"]) == (45, "VTL", 25))
    assert abs(r["i(vs)"][-1]) == pytest.approx(x["channel"], rel=.01)
    # the inverter with its input low is this device at 0.415 um plus a little gate current: 67.1 nW (logic_temperature_leakage.json)
    assert .8 < x["channel"] * .415 * 1.1 / 67.06e-9 < 1


def test_seven_nm_leakage_against_the_paper(gt):
    """ASAP7 paper, off current per fin at 25 C: 0.019 nA (regular), 0.242 (low), 2.444 (super low)."""
    for flavour, paper in (("rvt", .019), ("lvt", .242), ("slvt", 2.444)):
        x = next(q for q in gt["leak"] if (q["node"], q["flavour"], q["temp"]) == (7, flavour, 25))
        assert .5 < (x["channel"] + x["body"]) * 1e9 / paper < 1.1


def test_power_gate_break_even(gt):
    """E_wake / (P_on - P_gated), and the earlier study's 8.51 nJ and 104 cycles."""
    x = next(q for q in gt["wake"] if q["temp"] == 27)
    assert x["breakeven_ns"] == pytest.approx(x["wake_j"] / (x["p_on_w"] - x["p_off_w"]) * 1e9, rel=1e-6)
    assert x["wake_j"] == pytest.approx(8.514e-9, rel=.01) and x["breakeven_ns"] / 3.138 == pytest.approx(104.2, rel=.01)
    # refilling the rail from where it settled costs C V dV at least
    assert x["wake_j"] > .7 * gt["gate"]["c_rail"] * 1.1 * (x["rail_on"] - x["rail"][59])


def test_supply_law_against_the_engine_fit(gt):
    """Our solved delays follow the engine's V / (V - 0.40)^1.01 within 1.5 % from 0.7 to 1.2 V, and its delay and energy sweep."""
    r = {q["v"]: q for q in gt["supply"] if q["node"] == 45 and q["temp"] == 25}
    law = lambda v: v / (v - .40) ** 1.01
    for v in (.7, .8, .9, 1.0, 1.2):
        assert r[v]["fo4_ps"] / r[1.1]["fo4_ps"] == pytest.approx(law(v) / law(1.1), rel=.015)
    assert r[1.1]["fo4_ps"] == pytest.approx(10.4, rel=.02)
    assert r[.7]["energy_j"] / r[1.1]["energy_j"] == pytest.approx(.349, rel=.05)


def test_every_published_figure_has_a_source():
    for a in lowswing.ART + clock.ART + gating.ART:
        assert a["value"] and a["conditions"] and any(y in a["source"] for y in map(str, range(2004, 2027)))
