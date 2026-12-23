"""Circuits as parts (vlsr/ideas/circuits.py, links.py, characterize.py, vlsr/circuit_parts.py): the books balance by hand, wrong uses are refused, and what is solved agrees with closed forms."""
import copy
import math
import shutil

import pytest

from vlsr import bundled, cli_input
from vlsr.circuit_parts import PartError
from vlsr.ideas import Idea, compare
from vlsr.ideas import circuits as c
from vlsr.ideas.characterize import Corner, Liberty, failure, from_liberty, from_points, from_spice, spread, transistors
from vlsr.ideas.circuits import Law, Part, among, as_is, by_pitch, carried, clock, compiled, fit_law, inside, installed, runs, slowed_to, supply, swap, tail
from vlsr.ideas.links import Driver, Line, Receiver, devices, fastest, inverter, link, repeated, serializer, solve, wire_on_die

CHIP = "nw45_vlsr_realistic"
POINT = dict(phase="decode", batch=1, context=512)
MODEL = "smollm2_135m"
WHY = "a test, not a circuit"


@pytest.fixture(scope="module")
def spec():
    return c._spec(CHIP)


@pytest.fixture(scope="module")
def have():
    return installed(CHIP)


@pytest.fixture(scope="module")
def model():
    return cli_input.check_model(bundled.model(MODEL))


# The section in the chip file ------------------------------------------------------------------------------------------------------------------------------

def test_our_own_blocks_put_back_change_nothing(spec, have, model):
    back = spec
    for block in ("mac:int8", "mac:bf16", "lane", "sram"):
        back = swap(back, block, have[block])
    (plain, _), (empty, _), (same, _), (wires, why) = runs([(model, chip, None, POINT) for chip in (
        spec, {**spec, "circuits": {}}, back, swap(swap(spec, "bus", c._bus_as_it_is(have["bus"], compiled(spec))), "hbm_phy", have["hbm_phy"]))])
    assert why is None
    for key in ("step_time_s", "step_energy_j"):
        assert empty[key] == plain[key]
        assert same[key] == pytest.approx(plain[key], rel=1e-12)
    # A wire stated as a part is no longer re-sized for the correlation of its data: 0.1% of the step at most.
    assert wires["step_energy_j"] == pytest.approx(plain["step_energy_j"], rel=1e-3)
    assert wires["step_time_s"] == pytest.approx(plain["step_time_s"], rel=1e-3)


def test_a_cheaper_cell_saves_its_own_multiply_adds_and_nothing_else(have, model):
    less = 0.5
    idea = Idea("half", chip=lambda s: swap(s, "mac:int8", have["mac:int8"].but("half", source=WHY, energy_pj=have["mac:int8"]["energy_pj"] - less)))
    with c._without_ranges():
        found = compare(idea, MODEL, CHIP, **POINT)
    ops = [op for op in found.before.result["report"]["ops"] if op.get("compute_fmt") in ("int8", "bf16/int8") and op.get("flops")]
    # The gate of an MLP is fused with its product: its element work is in the kernel's FLOPs and not done in the array. Leave that kernel to its own line.
    pure = {op["name"]: op["flops"] / 2 for op in ops if op["compute_fmt"] == "int8"}
    after = {op["name"]: op for op in found.after.result["report"]["ops"]}
    assert pure
    for op in ops:
        if op["name"] in pure:
            saved = op["energy_by_component"]["compute:mxu"] - after[op["name"]]["energy_by_component"]["compute:mxu"]
            assert saved == pytest.approx(pure[op["name"]] * less * 1e-12, rel=1e-9)
    same = {r["part"] for r in found.rows() if r["ratio"] is not None and abs(r["ratio"] - 1) < 1e-9}
    assert {"hbm", "sram", "local", "vpu", "logic_controller_to_bank", "hbm_attachment"} <= same


def test_the_slowest_block_sets_the_clock(spec, have):
    assert clock(spec).set_by == "mac:bf16"
    faster = clock(swap(spec, "mac:bf16", have["mac:bf16"].scaled("fast", source=WHY, period_ns=0.5)))
    assert faster.set_by == "lane" and faster.period_ns == pytest.approx(2.564 * 1.92)
    chip = spec
    for block in ("mac:bf16", "mac:int8", "lane"):
        chip = swap(chip, block, have[block].scaled("very fast", source=WHY, period_ns=0.1))
    # Then our own bus: two bits a clock, each 1,178 ps of wire and 282 of flop, skew and jitter at the slow corner (vlsr/bus_clock.py).
    assert clock(chip).set_by == "bus" and clock(chip).period_ns == pytest.approx(2 * (1.178 + 0.282))


def test_parts_pile_up(spec, have):
    first = swap(spec, "mac:bf16", Part("fast", 45, "nangate45", WHY, {"period_ns": {"typical": 2.0}}))
    there = installed(first)["mac:bf16"]
    assert there["period_ns"] == {"typical": 2.0} and there["energy_pj"] == pytest.approx(have["mac:bf16"]["energy_pj"])
    both = compiled(swap(first, "mac:bf16", there.scaled("fast and frugal", source=WHY, energy_pj=0.5)))["parts"]["mac:bf16"]
    assert both["period_ns"] == {"typical": 2.0} and both["energy_pj"] == pytest.approx(0.5 * have["mac:bf16"]["energy_pj"])
    idea = Idea("a", chip=lambda s: swap(s, "sram", have["sram"])) + Idea("b", chip=lambda s: swap(s, "lane", have["lane"]))
    assert set(idea.chip(spec)["circuits"]["parts"]) == {"sram", "lane"}


def test_area_is_paid_for(spec, have):
    cell = have["mac:bf16"]
    bigger = cell.scaled("bigger", source=WHY, area_um2=1.1)
    with pytest.raises(ValueError, match="only 840.0 mm² available"):
        compiled(swap(spec, "mac:bf16", bigger))
    smaller = compiled(swap(spec, "mac:bf16", cell.scaled("smaller", source=WHY, area_um2=0.9), die="fit"))
    mesh = compiled(spec)["blocks"]["mac:bf16"]
    gone = 0.1 * cell["area_um2"] * 8 * 64 * 32 / mesh["density"] / 1e6
    assert smaller["area_added_mm2"] == pytest.approx(-gone, rel=1e-9)
    assert smaller["route_scale"] == pytest.approx(math.sqrt((840 - gone) / 840), rel=1e-9)
    assert smaller["blocks"]["bus"]["length_mm"] == pytest.approx(7.25 * smaller["route_scale"], rel=1e-9)
    assert smaller["blocks"]["bus"]["copies"] < compiled(spec)["blocks"]["bus"]["copies"]           # a shorter die side, fewer tracks


def test_parts_agree_with_the_corrections_the_engine_has(spec, have, model):
    """SRAM cell and HBM interface: the same circuit through accuracy: and through circuits:."""
    from vlsr import hbm_phy, sram_cell
    wide, phy, smaller = copy.deepcopy(spec), copy.deepcopy(spec), copy.deepcopy(spec)
    wide["accuracy"] = {"use": "corrected", "sram_cell": "wide"}
    phy["accuracy"] = {"use": "corrected", "hbm_phy": "soi32"}
    phy["overrides"] = smaller["overrides"] = {"hardware.tiers.sram.size": "15MiB"}
    s, more = have["sram"], sram_cell.MACRO_PJ_PER_BIT * (sram_cell.TALLER - 1) + sram_cell.SHIFTER_PJ
    cell = s.but("wide cell", source=WHY, energy_pj=s["energy_pj"] + more, write_pj=s["write_pj"] + more, leakage_w=s["leakage_w"] * sram_cell.LEAK["wide"])
    lane = have["hbm_phy"].but("soi32", source=WHY, fixed_pj=1.4, area_um2=hbm_phy.LANE_MM2 * 1e6)
    seen = runs([(model, chip, None, POINT) for chip in (wide, swap(spec, "sram", cell), phy, swap(smaller, "hbm_phy", lane))])
    assert [why for _, why in seen] == [None] * 4
    for k in (0, 2):
        for key in ("step_time_s", "step_energy_j"):
            assert seen[k + 1][0][key] == pytest.approx(seen[k][0][key], rel=1e-3)


def test_a_part_from_elsewhere_is_refused_until_it_is_carried(spec, have):
    foreign = have["mac:bf16"].but("theirs", source=WHY)
    foreign = Part(foreign.name, 28, "silicon 28 nm", foreign.source, foreign.values)
    with pytest.raises(PartError, match="characterized at 28 nm"):
        compiled(swap(spec, "mac:bf16", foreign))
    with pytest.raises(PartError, match="freepdk45_vtl"):
        compiled(swap(spec, "mac:bf16", Part("low threshold", 45, "freepdk45_vtl", WHY, {"period_ns": {"typical": 1.5}})))
    allowed = as_is(foreign, "mac:bf16", "to see what it would do")
    assert compiled(swap(spec, "mac:bf16", allowed))["parts"]["mac:bf16"]["assumes"][-1].endswith("to see what it would do")
    slow_chip = copy.deepcopy(spec)
    slow_chip["accuracy"] = {"use": "corrected", "corner": "library"}
    slow_chip["compute"]["arrays"]["count"] = 7
    with pytest.raises(PartError, match="give the part's slow value"):
        compiled(swap(slow_chip, "mac:bf16", have["mac:bf16"]))


@pytest.mark.parametrize("block, values, message", [
    ("mac:bf61", {"energy_pj": 1.0}, "no block 'mac:bf61'"),
    ("mac:bf16", {"energy": 1.0}, "has no such quantity"),
    ("mac:bf16", {"energy_pj": -1.0}, "nonnegative"),
    ("mac:bf16", {"period_ns": 3.0}, "give {typical"),
    ("mac:bf16", {}, "states no quantity"),
    ("bus", {"fixed_pj": 0.1}, "together"),
    ("sram", {"idle_pj": 1.0}, "has no such quantity"),
])
def test_wrong_parts_say_what_was_expected(spec, block, values, message):
    with pytest.raises(PartError, match=message):
        swap(spec, block, Part("x", 45, "nangate45", WHY, values))


def test_a_published_chip_takes_an_energy_and_refuses_a_slower_cell():
    theirs = {"hardware": {"extends": "nvidia_a100_sxm4_80gb"}}
    cell = Part("a cell", 7, "TSMC 7 nm", WHY, {"energy_pj": 0.7})
    units = swap(theirs, "mac:bf16", cell)["hardware"]["compute"]
    assert next(u for u in units if u["name"] == "sm_tensor")["energy_pj_per_mac"]["bf16"] == 0.7
    with pytest.raises(PartError, match="Which path sets a product's clock is not published"):
        swap(theirs, "mac:bf16", Part("a slow cell", 7, "TSMC 7 nm", WHY, {"energy_pj": 0.7, "period_ns": {"typical": 1.0}}))
    with pytest.raises(PartError, match="states no such block"):
        swap(theirs, "sram", Part("a macro", 7, "TSMC 7 nm", WHY, {"energy_pj": 0.7}))


# Parts from parts --------------------------------------------------------------------------------------------------------------------------------------------

def test_inside_counts_by_difference(have):
    old = Part("old", 45, "nangate45", WHY, {"period_ns": {"typical": 0.2}, "energy_pj": 0.01, "area_um2": 4.0}, {"energy_pj": 0.1})
    new = Part("new", 45, "nangate45", WHY, {"period_ns": {"typical": 0.15}, "energy_pj": 0.004, "area_um2": 5.0}, {"energy_pj": 0.1})
    cell = have["mac:bf16"]
    got = inside(cell, old, new, count=100, on_path=2)
    assert got["period_ns"]["typical"] == pytest.approx(cell["period_ns"]["typical"] - 2 * 0.05)
    assert got["energy_pj"] == pytest.approx(cell["energy_pj"] - 100 * 0.006)
    assert got["area_um2"] == pytest.approx(cell["area_um2"] + 100)
    assert got["leakage_w"] == cell["leakage_w"]
    assert got.error["energy_pj"] == pytest.approx(math.hypot(0.1, 0.04) / got["energy_pj"])
    with pytest.raises(PartError, match="cannot hold that many"):
        inside(cell, old, new, count=1e4, on_path=0)
    with pytest.raises(PartError, match="carry it over first"):
        inside(cell, Part("old", 45, "freepdk45_vtl", WHY, old.values), new, count=1, on_path=0)


def test_carried_moves_by_the_yardstick():
    there, here = (Part("yardstick", n, l, WHY, {"period_ns": {"typical": t}, "energy_pj": e}, {"energy_pj": 0.03}) for n, l, t, e in ((28, "a", 0.010, 1.0), (45, "nangate45", 0.022, 2.4)))
    got = carried(Part("p", 28, "a", WHY, {"period_ns": {"typical": 1.0}, "energy_pj": 5.0}, {"energy_pj": 0.04}), here=here, there=there, spread=0.1)
    assert (got.node, got.library) == (45, "nangate45")
    assert got["period_ns"]["typical"] == pytest.approx(2.2) and got["energy_pj"] == pytest.approx(12.0)
    assert got.error["energy_pj"] == pytest.approx(math.sqrt(0.04 ** 2 + 2 * 0.03 ** 2 + 0.1 ** 2))
    with pytest.raises(PartError, match="states no area_um2"):
        carried(Part("p", 28, "a", WHY, {"area_um2": 5.0}), here=here, there=there)


def test_the_supply_law_has_its_two_limits():
    law = Law(vt=0.35, a=1.3, n=1.5, dibl=0.1)
    swing = law.current(0.10) / law.current(0.10 - law.nkt)
    assert swing == pytest.approx(math.e, rel=0.01)                                     # exponential far below threshold
    assert law.current(1.35) / law.current(0.95) == pytest.approx((1.0 / 0.6) ** 1.3, rel=0.02)      # a power of the overdrive above
    points = [(v, law.delay(v, 1.1)) for v in (0.35, 0.45, 0.6, 0.8, 1.1)]
    fitted = fit_law(points)
    assert fitted.delay(0.5, 1.1) == pytest.approx(law.delay(0.5, 1.1), rel=0.03)


def test_supply_trades_along_the_curve(have):
    part = c.replace(have["mac:int8"], volts=1.1, law=c.VTL)
    low = supply(part, 0.8)
    assert low["energy_pj"] == pytest.approx(part["energy_pj"] * (0.8 / 1.1) ** 2)
    assert low["period_ns"]["typical"] == pytest.approx(part["period_ns"]["typical"] * c.VTL.delay(0.8, 1.1))
    slowed = slowed_to(part, 3.0)
    assert slowed["period_ns"]["typical"] == pytest.approx(3.0, rel=1e-3) and slowed.volts < 0.8
    with pytest.raises(PartError, match="cannot be slowed"):
        slowed_to(part, 1.0)
    with pytest.raises(PartError, match="the law holds"):
        supply(part, 0.1)
    with pytest.raises(PartError, match="give volts and a law"):
        supply(have["mac:int8"], 0.8)


def test_the_worst_of_many():
    assert tail(1, 0.99) == pytest.approx(2.326, abs=1e-3)
    assert tail(27168, 0.99) == pytest.approx(4.952, abs=2e-3)
    part = Part("latch", 45, "nangate45", WHY, {"period_ns": {"typical": 1.0}})
    assert among(part, 27168, 0.02)["period_ns"]["typical"] == pytest.approx(1 + 0.02 * tail(27168))


def test_random_operands_are_not_a_models(have):
    from vlsr.ideas.circuits import on_real_data
    assert on_real_data(have["mac:int8"], "mac:int8")["energy_pj"] / have["mac:int8"]["energy_pj"] == pytest.approx(1.13632 / 1.216, rel=2e-3)
    with pytest.raises(PartError, match="were compared for"):
        on_real_data(have["lane"], "lane")


def test_by_pitch_is_the_rule_of_node_scaling():
    from vlsr import node_scaling
    part = Part("p", 45, "nangate45", WHY, {"energy_pj": 1.0}, volts=1.1)
    assert by_pitch(part, node=7, library="asap7", gate_nm=54, metal_nm=36, volts=0.7)["energy_pj"] == pytest.approx(node_scaling._rule(7)["logic_energy"], rel=1e-9)


# Links -------------------------------------------------------------------------------------------------------------------------------------------------------

def test_a_solved_line_has_its_closed_forms():
    lumped = solve(Line(1, 1e-3, 100), Driver(1000, 1.0), Receiver(1e-6), 0.5)
    assert lumped.arrival_ps == pytest.approx(math.log(2) * 100, rel=0.02)
    assert lumped.toggle_pj == pytest.approx(0.05, rel=1e-3)                            # C V^2 / 2
    spread_out = solve(Line(10, 100, 100), Driver(0.01, 1.0), Receiver(1e-6), 0.2)
    assert spread_out.arrival_ps == pytest.approx(0.379 * 1000, rel=0.03)               # half of a step at the end of an open RC line
    wave = solve(Line(10, 0.01, 100, eps_r=4.0), Driver(66.7, 1.0), Receiver(1e-6), 2.0)
    assert wave.arrival_ps == pytest.approx(66.7, rel=0.04)                             # 10 mm at half the speed of light, matched at the source
    held = solve(Line(1, 10, 100), Driver(50, 1.0), Receiver(1e-6, ohm=50), 0.5)
    assert held.fixed_pj == pytest.approx(0.5 * 1.0 / (50 + 10 + 50) * 2e-9 * 1e12, rel=1e-2)       # a termination draws V^2 / R half of the time
    assert held.swing_mv == pytest.approx(1e3 * 50 / 110, rel=1e-3)


def test_a_reduced_swing_draws_its_charge_from_the_full_supply():
    line = Line(1, 1, 200)
    full, low = solve(line, Driver(100, 1.0), Receiver(1), 0.5), solve(line, Driver(100, 0.3, supply=1.0), Receiver(1), 0.5)
    assert low.toggle_pj / full.toggle_pj == pytest.approx(0.3, rel=1e-6)
    assert solve(line, Driver(100, 0.3), Receiver(1), 0.5).toggle_pj / full.toggle_pj == pytest.approx(0.09, rel=1e-6)


def test_mensink_2010():
    """90 nm, 10 mm, 2 Gb/s: the inputs of the paper, its own calculated rates, and its measured energy (docs/results/ideas_circuits.md, S6)."""
    pair, through = Line(10, 200, 280), Driver(233, 1.2, series_ff=311)
    assert fastest(pair, Driver(100, 1.2), Receiver(10, needs_mv=24), wires=2) == pytest.approx(0.5, rel=0.05)
    assert fastest(pair, through, Receiver(10, needs_mv=24), wires=2) == pytest.approx(1.25, rel=0.05)
    assert 0.5 * solve(pair, through, Receiver(10), 2.0, wires=2).toggle_pj == pytest.approx(0.17, rel=0.05)


@pytest.mark.parametrize("mm, gbps", [(1, 8), (4, 8), (4, 16), (15, 8)])
def test_three_coupled_lines_agree_with_the_closed_form(mm, gbps):
    """An HBM-like lane between two others: the sections here against vlsr.stack.steps.interposer, which was checked against ngspice (tests/test_stack_links.py)."""
    from vlsr.stack.steps import interposer
    lane = {"r_drv_ohm": 40.0, "c_drv_ff": 60.0, "c_rx_ff": 5.0, "edge_ps": 0.5, "c_pad_ff": 60.0, "c_esd_ff": 0.0, "r_ohm_per_mm": 7.1, "c_ff_per_mm": 151.0, "coupling": 0.5325, "width_um": 2.0,
            "thickness_um": 1.0, "eps_r": 3.9, "rho_ohm_m": 1.678e-8}
    t, own, both = interposer.solve(lane, mm, skin=False)
    eye = interposer.eye(own, both, gbps)
    line, driver, receiver = Line(mm, 7.1, 151.0, coupling=0.5325, eps_r=3.9, near_ff=60, far_ff=60), Driver(40.0, 1.0, own_ff=60), Receiver(5.0)
    ours, quiet = solve(line, driver, receiver, gbps), solve(line, driver, receiver, gbps, neighbours="quiet")
    assert ours.arrival_ps == pytest.approx(interposer.crossing(t, own) - 0.25, rel=0.03)
    assert ours.eye_mv / 1e3 == pytest.approx(eye["height"], abs=0.04)
    assert quiet.eye_mv / 1e3 == pytest.approx(eye["height_quiet"], abs=0.04)


def test_neighbours_and_repeaters():
    line = wire_on_die("M8", 2.0)
    d = devices()
    quiet, worst = (repeated(line, d, 32, 2.0, neighbours=n) for n in ("quiet", "worst"))
    assert worst["delay_ps"] > 1.5 * quiet["delay_ps"] and worst["toggle_pj"] == quiet["toggle_pj"]
    assert solve(line, inverter(d, 32), Receiver(50), 5.0).eye_mv < solve(line, inverter(d, 32), Receiver(50), 5.0, neighbours="quiet").eye_mv
    assert serializer(d, 1) == (2 * d.flop_clock_pj, 2 * d.flop_data_pj)
    assert serializer(d, 8)[0] == pytest.approx(8 * d.flop_clock_pj)
    with pytest.raises(ValueError, match="power of two"):
        serializer(d, 6)


def test_a_link_takes_the_tracks_it_needs(spec, have):
    bus = compiled(spec)["blocks"]["bus"]
    part = c._bus_as_it_is(have["bus"], compiled(spec))
    pairs = compiled(swap(spec, "bus", part.but("pairs", source=WHY, pitch_um=1.6)))["blocks"]["bus"]
    assert pairs["copies"] == bus["copies"] // 2
    faster = compiled(swap(spec, "bus", part.but("pairs at twice the rate", source=WHY, pitch_um=1.6, bits_a_clock=4, gbps={"slow": 1.0})))["blocks"]["bus"]
    assert faster["bits_per_clock"] == 4 and faster["bytes_per_s"] == pytest.approx(compiled(swap(spec, "bus", part))["blocks"]["bus"]["bytes_per_s"], rel=1e-9)
    late = clock(swap(spec, "bus", part.but("a slow lane", source=WHY, gbps={"slow": 0.25})))                  # two bits a clock at 0.25 Gb/s: the arrays wait
    assert late.set_by == "bus" and late.period_ns == pytest.approx(8.0)
    rest = {k: v for k, v in part.values.items() if k != "bits_a_clock"}
    free = compiled(swap(spec, "bus", Part("no bits stated", 45, "freepdk45_vtl", WHY, {**rest, "gbps": {"slow": 0.25}})))      # or the lane carries one bit a clock and the arrays do not wait
    assert free["blocks"]["bus"]["bits_per_clock"] == 1 and free["clock_set_by"] == "mac:bf16"
    with pytest.raises(PartError, match="was solved at 5 mm"):
        compiled(swap(spec, "bus", part.but("short", source=WHY, length_mm=5.0, repeated=False)))
    with pytest.raises(PartError, match="the memory's pins run at 8"):
        compiled(swap(spec, "hbm_phy", have["hbm_phy"].but("slow", source=WHY, gbps={"slow": 2.0})))


STACKED = {"chip": "stacked", "base": "design:hybrid_bond_3d", "thermal": {"mode": "fixed", "junction_c": 25}}


def test_a_bond_pitch_sets_the_lanes_that_fit():
    ours = compiled(STACKED)["blocks"]["bond"]
    part = Part("a bond", 45, "any", WHY, {"fixed_pj": 0.02, "toggle_pj": 0.0, "activity": 0.5, "pitch_um": 5.76})
    fine = compiled(swap(STACKED, "bond", part))["blocks"]["bond"]
    assert fine["energy_pj_per_bit"] == 0.02 and fine["pitch_um"] == 5.76
    assert fine["copies"] == ours["copies"]                                       # what the arrays ask for sets the lanes, not the window
    coarse = compiled(swap(STACKED, "bond", part.but("coarse", source=WHY, pitch_um=300.0)))["blocks"]["bond"]
    assert coarse["copies"] < 100e6 / 300 ** 2 < ours["copies"]                   # 100 mm2 of window at 300 um


# Characterizing ---------------------------------------------------------------------------------------------------------------------------------------------

LIB = """library (tiny) { time_unit : "1ns"; leakage_power_unit : "1nW"; capacitive_load_unit (1,ff); nom_voltage : 1.0; nom_temperature : 25;
 lu_table_template (t) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("0.01, 0.03"); index_2 ("1, 3"); }
 cell (INV) { area : 0.5; cell_leakage_power : 10;
  pin (A) { direction : input; capacitance : 1.5; }
  pin (Z) { direction : output;
   timing () { related_pin : "A"; cell_rise (t) { values ("0.010, 0.030", "0.020, 0.040"); } cell_fall (t) { values ("0.008, 0.020", "0.012, 0.030"); } }
   internal_power () { related_pin : "A"; rise_power (t) { values ("1, 1", "1, 1"); } fall_power (t) { values ("3, 3", "3, 3"); } } } } }
"""


def test_a_liberty_file(tmp_path):
    path = tmp_path / "tiny.lib"
    path.write_text(LIB)
    cell = Liberty(path).cell("INV")
    assert cell.delay_ns("A", "Z", 0.02, 2.0) == {"rise": pytest.approx(0.025), "fall": pytest.approx(0.0175)}
    part = from_liberty("INV", {"typical": path}, load_ff=2.0, slew_ns=0.02, node=45, library="tiny", activity=0.5)
    assert part["energy_pj"] == pytest.approx(0.5 * (2 + 0.5 * 2.0) * 1e-3)              # internal mean of 1 and 3 fJ, load C V^2 / 2
    assert part["leakage_w"] == pytest.approx(1e-8)
    with pytest.raises(ValueError, match="outside the table"):
        cell.delay_ns("A", "Z", 0.02, 9.0)
    with pytest.raises(KeyError, match="near: INV"):
        Liberty(path).cell("INVX")


def test_measured_points():
    part = from_points("fma", [dict(volts=1.05, ghz=1.45, watts=0.056, leak_w=0.00044), dict(volts=1.2, ghz=1.8, watts=0.096)], node=32, library="silicon", source=WHY)
    assert part["energy_pj"] == pytest.approx((0.056 - 0.00044) / 1.45e9 * 1e12)
    assert supply(part, 1.2)["period_ns"]["typical"] == pytest.approx(1 / 1.8, rel=0.02)
    with pytest.raises(ValueError, match="ghz or ns"):
        from_points("x", [dict(volts=1.0)], node=32, library="s", source=WHY)


INVERTERS = """* two inverters
.include {cards}/NMOS_VTL_{process}.inc
.include {cards}/PMOS_VTL_{process}.inc
.include {cards}/nangate45_cells.sp
.temp {celsius}
Vdd vdd 0 {volts}
Vin a 0 pulse(0 {volts} 0.1n 20p 20p 0.4n 1n)
X1 a b vdd 0 INV_X1
X2 b z vdd 0 INV_X1
Cl z 0 {load_ff}f
.tran 1p 0.9n
.meas tran d trig v(a) val='{volts}/2' rise=1 targ v(z) val='{volts}/2' rise=1
.meas tran q integ i(Vdd) from=0 to=0.9n
.end
"""


def test_writing_out_subcircuits_names_every_transistor():
    from vlsr.ideas.characterize import fill
    flat, found = transistors(fill(INVERTERS, {"process": "nom", "celsius": 25, "volts": 1.1, "load_ff": 4}))
    assert [round(w * 1e6, 3) for _, w, _ in found] == [0.415, 0.63, 0.415, 0.63] or sorted(round(w * 1e6, 3) for _, w, _ in found) == [0.415, 0.415, 0.63, 0.63]
    assert len({name for name, _, _ in found}) == 4 and "X1" in flat


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="needs ngspice")
def test_a_deck_becomes_a_part_and_mismatch_is_what_it_should_be():
    corners = {"typical": Corner(1.1, 25), "slow": Corner(0.99, 125, "ss")}
    part = from_spice("buffer", INVERTERS, corners=corners, node=45, library="freepdk45_vtl", source=WHY, load_ff=4,
                      reads={"period_ns": lambda m: m["d"] * 1e9, "energy_pj": lambda m: -m["q"] * 1.1 * 1e12})
    assert 1.7 < part["period_ns"]["slow"] / part["period_ns"]["typical"] < 2.3
    d = devices()
    assert part["energy_pj"] == pytest.approx((4 + 2 * d.own_ff + d.in_ff) * 1.1 ** 2 * 1e-3, rel=0.1)       # one full cycle: the load, both drains and the gate between
    s = spread(INVERTERS, lambda m: m["d"] * 1e12, corners["typical"], samples=80, load_ff=4)
    assert s.sampled == pytest.approx(s.sigma, rel=0.3)
    assert sum(share for _, share in s.by_transistor) == pytest.approx(1)
    late = failure(INVERTERS, lambda m: s.mean + 4 * s.sigma - m["d"] * 1e12, corners["typical"], samples=120, load_ff=4)
    assert 3.3 < late.sigmas < 4.7 and 1e-6 < late.probability < 1e-3
    with pytest.raises(RuntimeError, match="did not measure"):
        from_spice("broken", INVERTERS.replace("rise=1 targ", "rise=9 targ"), corners=corners, node=45, library="x", source=WHY, load_ff=4, reads={})
