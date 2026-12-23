"""The circuits study: bit lines, HBM data, clocks and macros of a machine, mismatch, whole interfaces. Hand counts, not snapshots."""
import math

import pytest

import test_engine_fixes as fixes
from vlsr import dram_published_energy as dram
from vlsr import hbm_phy, node_scaling, sram_bitline, sram_cell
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


def test_leakage_option_by_hand():
    """131 x 257 cells in a macro of 32,768 bits, each 8.125 nW and then 0.3226; the periphery stays."""
    for name in ("sram", "local"):
        plain, high, low = level(name), level(name, sram_leakage="high_threshold"), level(name, sram_leakage="low_power_40nm")
        bits = plain.leakage_w / 11034.2e-12
        assert plain.leakage_w - high.leakage_w == pytest.approx(bits * 131 * 257 / 32768 * (8.125 - 0.3226) * 1e-9, rel=1e-5)
        assert low.leakage_w == pytest.approx(bits * 86e-6 / 262144, rel=1e-5)
        assert high.energy_pj_per_bit == low.energy_pj_per_bit == plain.energy_pj_per_bit
        # 13.79 fF through half a volt at 46.88 and at 88.56 uA, on a cycle of 2 ns
        assert plain.bandwidth_bytes_per_s / high.bandwidth_bytes_per_s == pytest.approx((2 + 6.895 / 46.88 - 6.895 / 88.56) / 2)
        assert low.bandwidth_bytes_per_s == pytest.approx(plain.bandwidth_bytes_per_s * 0.454 / 0.5)
        # a line written at -0.1 V: a tenth of its charge again, and a ninth in the capacitor that pushes it
        assert high.write_energy_pj_per_bit - plain.write_energy_pj_per_bit == pytest.approx(13.79e-3 * (0.1 + 1 / 9))
    with pytest.raises(ValueError, match="no accuracy.sram_cell"):
        level("sram", sram_leakage="high_threshold", sram_cell="wide")
    with pytest.raises(ValueError, match="at 45 nm"), node_scaling.use(7):
        level("sram", sram_leakage="low_power_40nm")


def test_a_bit_line_with_its_loads_takes_as_long_as_ngspice_said():
    """0.21 ns more than the netlist's own line, to half the supply (SLOWER_NS)."""
    assert sram_bitline.pull_ns(sram_cell.READ_UA["as built"], "drawn") - sram_bitline.pull_ns(sram_cell.READ_UA["as built"]) == pytest.approx(0.21, abs=0.02)


def test_sram_leaks_less_when_it_is_colder():
    """The highest of the three macros whose leakage rises with temperature, each over its own 50 C: 146.96 / 181.05 uW, 1.1 V."""
    from vlsr.thermal_leakage import at_temperature, sram_curve
    curve, _ = sram_curve(50.0)
    assert at_temperature(curve, 25.0) == pytest.approx(146.96 / 181.05, rel=1e-3) and at_temperature(curve, 50.0) == 1.0
    assert at_temperature(curve, 85.0) == pytest.approx(1.5283, rel=1e-3)          # as it was above 50 C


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

def test_hbm_energy_is_the_sum_of_its_parts():
    """Static transfer from the currents, random data from one H200, a row from the same currents. Each by hand."""
    p = hbm.parts()
    static = {"read": (560.7 - 73.3) * 1.1 / 204.8, "write": (389.5 - 73.3) * 1.1 / 204.8}
    data = (255.22 - 44.95) / (4523.3 * 8e-3) - (226.70 - 44.95) / (4519.9 * 8e-3)
    pins = 1.04 / (1.04 + 1.4875 + 1.41)
    for way in ("read", "write"):                                         # our link pays for the pins
        assert p[way] == pytest.approx(static[way] + data * (1 - pins), rel=1e-6)
        assert hbm.parts("zeros")[way] == pytest.approx(static[way], rel=1e-6)
        assert hbm.parts("hbm2_pattern")[way] == pytest.approx(static[way] * (1 + 0.5 * (1.4875 + 1.41) / 3.1798), rel=1e-6)
    assert p["pins of a read"] == pytest.approx(data * pins)
    assert p["row_pj"] == pytest.approx(((106.1 - 71.2) * 45 + (106.1 - 70.5) * 26) * 0.625 * 1.1, rel=1e-6)
    row = p["row_pj"] / 8192
    assert hbm.parts("h200")["read"] + data * pins + row == pytest.approx(dram.h200()["read, random"])


def test_what_the_boards_draw_beyond_the_parts_is_the_same_for_any_data_and_direction():
    """Reads of zeros and of random data agree by construction. A write of zeros and a copy of random data do not enter the parts and are tests."""
    left = {r["point"]: r["remainder"] for r in hbm.beside_the_boards(32)}
    assert left["read, zeros"] == pytest.approx(left["read, random"], abs=0.001) == pytest.approx(2.20, abs=0.01)
    assert left["write, zeros"] == pytest.approx(left["read, zeros"], abs=0.1) and left["copy, random"] == pytest.approx(left["read, zeros"], abs=0.1)
    assert 0 < min(r["remainder"] for r in hbm.beside_the_boards(3))       # not even the most rows tFAW allows explain all of it
    assert hbm.beside_the_boards(32)[1]["sum"] == pytest.approx(hbm.SK_HYNIX["HBM3E"], rel=0.06)


def test_random_data_are_the_default_and_zeros_an_option():
    default, zeros = level("hbm"), level("hbm", hbm_data="zeros")
    more = dram.random_data("hbm3", "write", 0.0)
    assert default.energy_pj_per_bit - zeros.energy_pj_per_bit == pytest.approx(more) == pytest.approx(default.write_energy_pj_per_bit - zeros.write_energy_pj_per_bit)
    assert zeros.energy_pj_per_bit == pytest.approx(2.61787, abs=1e-5)
    assert default.activation_energy_pj_per_page == zeros.activation_energy_pj_per_page and default.leakage_w == zeros.leakage_w


@pytest.mark.parametrize("name, fill, rows", [("nvidia_h100_sxm", 0.0, True), ("nvidia_b200", 1.59, True), ("amd_mi300x", 0.0, False)])
def test_published_chips_carry_the_same_parts(name, fill, rows):
    """The pins of a read are in these files: their PHY link is the host's end. MI300X has the row of a streamed page in the energy of a bit."""
    from vlsr.presets import resolve_hardware_path
    from vlsr.spec import load_yaml
    hw = load_yaml(resolve_hardware_path(name))
    part = hw["meta"]["hbm_random_data"]
    m = next(m for m in hw["memory"] if m["name"] == part["memory"])
    static, p = {w: hbm.parts()[f"{w}, static"] for w in ("read", "write")}, hbm.parts()
    row = 0.0 if rows else p["row_pj"] / 8192
    assert part["read_pj_per_bit"] == pytest.approx(dram.random_data("hbm3", "read", static["read"]), abs=1e-5) and part["write_pj_per_bit"] == pytest.approx(dram.random_data("hbm3", "write", static["write"]), abs=1e-5)
    assert m["energy_pj_per_bit"] == pytest.approx(static["read"] + part["read_pj_per_bit"] + fill + row, abs=1e-4)
    assert m["write_energy_pj_per_bit"] == pytest.approx(static["write"] + part["write_pj_per_bit"] + fill + row, abs=1e-4)
    assert (m.get("activation_energy_pj_per_page") == pytest.approx(p["row_pj"], abs=0.01) and m["activation_page_bytes"] == 1024) if rows else "activation_energy_pj_per_page" not in m
    message = dram.on_a_published_chip(hw, "zeros")
    assert "zeros" in message and m["energy_pj_per_bit"] == pytest.approx(static["read"] + fill + row, abs=1e-4)
    with pytest.raises(ValueError, match="takes zeros"):
        dram.on_a_published_chip(hw, "h200")


def test_a_measured_hbm_energy_has_no_zeros_to_take():
    from vlsr.presets import resolve_hardware_path
    from vlsr.spec import load_yaml
    with pytest.raises(ValueError, match="measured or published as a whole"):
        dram.on_a_published_chip(load_yaml(resolve_hardware_path("nvidia_a100_sxm4_80gb")), "zeros")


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
