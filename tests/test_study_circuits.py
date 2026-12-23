"""The circuits study: bit lines, HBM data, clocks and macros of a machine, mismatch, whole interfaces. Hand counts, not snapshots."""
import math

import pytest

import test_engine_fixes as fixes
from vlsr import dram_published_energy as dram
from vlsr import hbm_phy, node_scaling, sram_bitline
from vlsr.accuracy import scope
from vlsr.ideas.characterize import Corner, Mismatch
from vlsr.ideas.circuits import Part, as_is
from vlsr.ideas.library import study_circuits_hbm as hbm
from vlsr.ideas.library import study_circuits_questions as questions
from vlsr.ideas.library import study_circuits_sram as silicon
from vlsr.ideas.library.circuits_links import HBM_INTERFACES
from vlsr.ideas.links import INTERFACES, Driver, Line, Receiver, interface, link, solve
from vlsr.ideas.machine import EVERYTHING, MachineError, array, machine, parts_table, simd, sram


def level(name, **options):
    return next(m for m in fixes.hardware(**options).memory if m.name == name)


# ---- bit lines ----

def test_drain_charge_is_the_integral_of_its_junction():
    length, width = sram_bitline.DRAIN_UM
    c = lambda v: length * width * 0.5 / (1 + v) ** 0.5 + (2 * length + width) * 0.5 / (1 + v) ** 0.33
    n = 2000
    for swing in (1.0, 0.2):
        by_sum = sum(c(1 - swing * (k + 0.5) / n) for k in range(n)) * swing / n
        assert sram_bitline.drain_fc(swing) == pytest.approx(by_sum, rel=1e-6)


def test_drawn_and_sensed_by_hand():
    """257 lines of 131 cells; word line and three control nets once an access."""
    wires = 13.55 + 3 * 19.0
    drain = 131 * sram_bitline.drain_fc()
    assert sram_bitline.added_pj("drawn") == pytest.approx((257 * (14.69 + drain) + wires) / 1e3)
    line = (13.79 + 14.69) * 0.2 + 131 * sram_bitline.drain_fc(0.2)
    assert sram_bitline.added_pj("sensed") == pytest.approx((257 * (line - 13.79) + wires) / 1e3)
    whole = 13.79 + 14.69 + drain
    assert sram_bitline.added_pj("sensed", write=True) == pytest.approx((193 * line + 64 * whole - 257 * 13.79 + wires) / 1e3)


def test_bitline_option_moves_the_macros_and_nothing_else():
    for name in ("sram", "local"):
        plain, drawn, sensed = level(name), level(name, sram_bitline="drawn"), level(name, sram_bitline="sensed")
        assert drawn.energy_pj_per_bit - plain.energy_pj_per_bit == pytest.approx(sram_bitline.added_pj("drawn") / 64)
        assert sensed.energy_pj_per_bit - plain.energy_pj_per_bit == pytest.approx(sram_bitline.added_pj("sensed") / 64)
        assert (drawn.area_mm2, drawn.leakage_w) == (plain.area_mm2, plain.leakage_w)
        assert drawn.bandwidth_bytes_per_s == pytest.approx(plain.bandwidth_bytes_per_s * 2.0 / 2.5)          # 0.5 ns more a cycle of 2
        assert sensed.bandwidth_bytes_per_s == plain.bandwidth_bytes_per_s


def test_silicon_table():
    kushida = next(r for r in silicon.ENERGY if r["id"] == "Kushida 2009")
    assert silicon.home(kushida) == pytest.approx(35 * 45 / 65 / 0.81)
    rows = silicon.compared()
    assert len({r["id"] for r in rows}) >= 18 and len({r["nm"] for r in rows}) >= 8 and all(r["source"] for r in rows)
    mean, spread = silicon.middle([r["ours_over_silicon"] for r in rows])
    assert 0.7 < mean < 1.0 and 1.8 < spread < 2.6                      # not 15 to 50% low, and one number for "SRAM energy" is worth a factor of two
    mean, spread = silicon.middle([r["ours_over_silicon"] for r in rows if r["word"] >= 64])
    assert 0.9 < mean < 1.2 and spread < 1.7


# ---- HBM ----

def test_hbm_data_by_hand():
    off, random, boards = hbm.ours(), hbm.ours("random"), hbm.ours("h200")
    more = 1 + 0.5 * (1.04 + 1.4875 + 1.41) / 3.1798
    for way in ("read", "write"):
        assert random[way] - random["row"] == pytest.approx((off[way] - off["row"]) * more)
        assert boards[way] == pytest.approx(dram.H200_PJ[way])            # a stream that opens a row for every page draws what the boards drew
    seen = hbm.measured()
    reads = [v for k, v in seen.items() if k.startswith("read, random")]
    assert dram.H200_PJ["read"] == pytest.approx(sum(reads) / 3, abs=0.01)
    writes = 2 * seen["copy, random"] - reads[0], 3 * seen["triad, random"] - 2 * reads[0]
    assert dram.H200_PJ["write"] == pytest.approx(sum(writes) / 2, abs=0.01)
    assert off["read"] < 0.6 * min(seen["read, all zeros"], seen["read, random"])      # the finding: even all-zero data costs the boards 1.8 times our price


def test_hbm_data_reaches_the_chip():
    plain, random = level("hbm"), level("hbm", hbm_data="random")
    assert random.energy_pj_per_bit / plain.energy_pj_per_bit == pytest.approx(1.619, abs=0.002)
    assert random.activation_energy_pj_per_page == plain.activation_energy_pj_per_page and random.leakage_w == plain.leakage_w


# ---- a machine ----

def small(node=45, ghz=0.5, units=None, **memory):
    return machine("m", node=node, clock_ghz=ghz, parts=[*(units or [simd("core", lanes=4)]), sram("s", "1MiB", bytes_per_clock=8, resident=EVERYTHING, **memory)])


def test_wires_of_a_memory_are_scaled_to_the_node_once():
    from vlsr.backends import openram
    for node in (7, 5, 3):
        bit = parts_table(small(node))[1]
        with node_scaling.use(node, chain=True) as scaling:
            macro = openram.macro("freepdk45", 512, 64, 1, "1rw")["read_pj_per_bit"]
            factor = scaling.wire(1.0)
        same_wire = openram.htree_distribution(bit["area_mm2"], 64, 2 ** 20, silicon_tech="45nm", clock_ghz=0.5, activity=0.5, vdd=1.0)["distribution_pj_per_bit"]
        assert bit["energy_pj"] - macro == pytest.approx(same_wire * factor, rel=1e-6)


def test_nodes_below_seven_start_from_the_routed_blocks():
    """Every factor at 5 nm is the 7 nm measurement times the rule's own ratio of 5 to 7."""
    seven, five, rule = node_scaling.anchored(), node_scaling.chained(5), lambda n: node_scaling.scaling(n).factors
    for k, like in (("sram_area", "sram_area"), ("sram_leakage", "leakage"), ("logic_idle", "logic_energy"), ("wire_full_swing", "wire_energy")):
        assert five.factors[k] == pytest.approx(seven.factors[k] * rule(5)[like] / rule(7)[like])
    assert five.unit("mxu").f("logic_energy") == pytest.approx(seven.unit("mxu").f("logic_energy") * rule(5)["logic_energy"] / rule(7)["logic_energy"])
    area = {n: parts_table(small(n))[1]["area_mm2"] for n in (45, 7, 5, 3)}
    assert area[45] > area[7] > area[5] > area[3]
    with node_scaling.use(5) as plain:                                    # a chip file that does not ask gets what it always got
        assert plain is node_scaling.scaling(5)
    with scope({"node_chain": "from_7nm"}), node_scaling.use(5) as asked:
        assert asked is five


def test_units_pay_for_their_clocks():
    from vlsr.logic import logic_profile
    profile = logic_profile("banked_45nm", array_count=1, matrix_rows=32, matrix_columns={"int8": 16}, formats=("int8",))
    rows = {r["part"]: r for r in parts_table(small(units=[array("mac", 32, 16, count=3), simd("core", lanes=8, count=5)]))}
    idle = profile["powered_idle_w"]["mxu"] / profile["compute"][0]["freq_ghz"]
    assert rows["mac"]["clock_w"] == pytest.approx(3 * idle * 0.5)
    assert rows["core"]["clock_w"] == pytest.approx(5 * 2 * 54.67337708e-3 * 0.5, rel=1e-6)           # two banks of four lanes, pJ a clock with still data


def test_a_measured_macro_in_a_machine():
    part = Part("mine", 45, "freepdk45_vtg", "a test", {"energy_pj": 0.1, "period_ns": {"typical": 0.5}, "leakage_w": 1e-12, "area_um2": 0.3})
    plain, mine = parts_table(small())[1], parts_table(small(ghz=2.0, macro=part))[1]
    bits = 2 ** 23
    assert mine["area_mm2"] == pytest.approx(0.3e-6 * bits) and mine["leakage_w"] == pytest.approx(1e-12 * bits)
    tree = mine["energy_pj"] - 0.1
    assert 0 < tree < plain["energy_pj"] and tree == pytest.approx((plain["energy_pj"] - 7.734787636718751 / 64) * math.sqrt(mine["area_mm2"] / plain["area_mm2"]), rel=0.15)
    with pytest.raises(MachineError, match="need 4 macros at once"):
        machine("m", node=45, clock_ghz=2.0, parts=[simd("core", lanes=4), sram("s", "8KiB", bytes_per_clock=8, resident=EVERYTHING)])
    with pytest.raises(MachineError, match="is a 28 nm part in a 45 nm machine"):
        small(macro=Part("other", 28, "x", "a test", {"energy_pj": 0.1}))
    with pytest.raises(MachineError, match="sram"):
        small(macro=Part("wrong", 45, "freepdk45_vtg", "a test", {"gbps": 1.0}))


# ---- mismatch ----

def test_dopants_and_gate_share_the_variance():
    deck = "* t\nM1 d g 0 0 NMOS W=0.2u L=0.05u\n.end\n"
    corner = Corner(1.0, 25)
    one, both = Mismatch(deck, lambda m: 0.0, corner, sigma_mv_um=2.0), Mismatch(deck, lambda m: 0.0, corner, sigma_mv_um=2.0, shift=0.36)
    assert one.names == ["M1"] and both.names == ["M1", "M1 gate"] and both.gates == [False, True]
    assert both.sigma_v[0] == pytest.approx(0.6 * one.sigma_v[0]) and math.hypot(*both.sigma_v) == pytest.approx(one.sigma_v[0]) == pytest.approx(0.002 / math.sqrt(0.01))
    assert Mismatch(deck, lambda m: 0.0, corner, shift="gate").names == ["M1"]
    with pytest.raises(ValueError, match="share"):
        Mismatch(deck, lambda m: 0.0, corner, shift="drain")


# ---- interfaces ----

def test_interfaces_by_name():
    assert {k: p["fixed_pj"] for k, p in HBM_INTERFACES.items()} == hbm_phy.PJ_PER_BIT
    for i in INTERFACES.values():
        assert i.pj > 0 and i.includes and i.leaves_out and i.source and i.evidence in ("measured", "vendor") and str(i).startswith(i.name)
    with pytest.raises(KeyError, match="die to die: lipincon_7nm"):
        interface("ucie")
    assert interface("ucie_a_3nm").link("d2d", "1TB/s")["pj_per_bit"] == 0.29


def test_a_solved_link_says_what_it_is():
    line, d, r = Line(1.0, 40, 200), Driver(50, 0.8), Receiver(5)
    assert "no serializer" in solve(line, d, r, 8.0).covers
    how = dict(node=45, library="freepdk45_vtl", source="a test", pitch_um=1.0)
    bare = link("wire", line, {"typical": d}, {"typical": r}, **how)
    given = link("wire", line, {"typical": d}, {"typical": r}, serializing=(0.01, 0.01), **how)
    assert "serializer, sampling clock" in bare.assumes[-1] and "and the serializer it was given" in given.assumes[-1]


# ---- questions ----

def test_a_lower_supply_can_cost_energy():
    part = Part("m", 45, "x", "a test", {"energy_pj": 2.0, "idle_pj": 0.5, "leakage_w": 1e-3, "period_ns": {"typical": 4.0}})
    assert part.busy_pj() == pytest.approx(2.5 + 4.0) and part.busy_pj(used=2, standing=3) == pytest.approx(5.0 + 12.0)
    seen = questions.sram_supply()
    before, after = ("pJ with leakage, busy at its own speed, before", "after")
    assert seen["a typical cell"][after] < seen["a typical cell"][before] and seen["the slowest cell"][after] > 2 * seen["the slowest cell"][before]


def test_the_study_runs():
    arrays, wider = questions.mac_array(), questions.formats()
    assert arrays["8 x 8 dot-product tiles"]["TOPS/W"] > arrays["systolic cells"]["TOPS/W"] and wider["4-bit floats, both"] > 2
    rows = questions.between_dies()
    assert all(r["open"] for r in rows) and rows[0]["all VLSR has, pJ/b"] < 0.5 * interface("lipincon_7nm").pj
