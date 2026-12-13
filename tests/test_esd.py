"""ESD capacitance on off-die links (silicon.esd, the `esd` link setting, noblewoods.derivations.esd_links)."""

import math
import shutil

import pytest

from silicon import esd
from silicon.links import characterize_link_detailed, link_channel, resolve_params, validate_link_inputs
from silicon.tech import load_tech

TECH = "45nm"
OFF_DIE = (("hybrid_bond_3d", {"pitch_um": 4.0}), ("microbump_3d", {"pitch_um": 50.0}),
           ("interposer_25d", {"length_mm": 4.0}), ("serdes", {"pitch_um": 4.0, "mux_ratio": 4}))


@pytest.fixture(scope="module")
def tech():
    return load_tech(TECH)


def test_peak_currents_follow_the_standards():
    assert esd.peak_current_ma({"model": "hbm", "target_v": 2000.0}) == pytest.approx(2000.0 / 1.5)
    assert esd.peak_current_ma({"model": "cdm", "target_v": 5.0}) == pytest.approx(76.0)
    assert esd.peak_current_ma({"model": "cdm", "target_v": 5.0, "cdm_die": "large"}) == pytest.approx(120.0)
    # JEP196 Table 1 rows are linear in V within 1 %: 30 V -> 455 mA, 3 V -> 46 mA for the small die
    assert esd.peak_current_ma({"model": "cdm", "target_v": 30.0}) == pytest.approx(455.0, rel=0.01)
    assert esd.peak_current_ma({"model": "cdm", "target_v": 3.0}) == pytest.approx(46.0, rel=0.01)


def test_junction_charge_hand_case_and_small_signal_limit():
    j = esd.Junction(cj=5e-4, mj=0.5, pb=1.0, cjsw=0.0, mjsw=0.33, pbsw=1.0, source="hand")
    # m = 1/2, pb = 1 V: Q = 2 C0 (sqrt(1 + V) - 1); C0 = 5e-4 F/m2 x 2 um2 = 1 fF
    assert j.charge_fc(2.0, 0.0, 1.1) == pytest.approx(2.0 * (math.sqrt(2.1) - 1.0))
    assert j.c_eff_ff(2.0, 0.0, 1e-6) == pytest.approx(j.c0_ff(2.0, 0.0), rel=1e-6)
    # reverse bias only depletes: the swing-average capacitance is below the zero-bias value
    assert j.c_eff_ff(2.0, 0.0, 1.1) < j.c0_ff(2.0, 0.0)


def test_card_junction_is_read_from_the_device_card(tech):
    n = esd.card_junction(tech, "n")
    assert (n.cj, n.mj, n.pb, n.cjsw, n.mjsw, n.pbsw) == (5e-4, 0.5, 1.0, 5e-10, 0.33, 1.0)


def test_capacitance_scales_with_peak_current_above_the_minimum_diode(tech):
    a = esd.esd_cell(tech, {"model": "cdm", "target_v": 30.0}, tech.vdd_nom)
    b = esd.esd_cell(tech, {"model": "cdm", "target_v": 60.0}, tech.vdd_nom)
    assert b.perimeter_um == pytest.approx(2 * a.perimeter_um)
    assert b.c_eff_ff == pytest.approx(2 * a.c_eff_ff)
    assert b.footprint_um2 == pytest.approx(2 * a.footprint_um2)
    tiny = esd.esd_cell(tech, {"model": "cdm", "target_v": 0.01}, tech.vdd_nom)
    assert tiny.perimeter_um == pytest.approx(esd.min_perimeter_um())
    # a more robust diode technology (larger failure current per um) needs a smaller, lower-C diode
    c = esd.esd_cell(tech, {"model": "cdm", "target_v": 30.0, "it2_ma_per_um": 2 * esd.IT2_MA_PER_UM}, tech.vdd_nom)
    assert c.c_eff_ff == pytest.approx(0.5 * a.c_eff_ff)


@pytest.mark.parametrize("kind,geom", OFF_DIE)
def test_without_esd_the_link_is_unchanged(kind, geom):
    lm0, d0 = characterize_link_detailed("x", TECH, kind, **geom)
    lm1, d1 = characterize_link_detailed("x", TECH, kind, esd={"model": "none"}, **geom)
    assert (lm1.energy_pj_per_bit, lm1.lane_rate_gbps, lm1.lane_area_um2) == (
        lm0.energy_pj_per_bit, lm0.lane_rate_gbps, lm0.lane_area_um2)
    assert "esd" not in lm0.derived_from and "silicon.esd" not in lm0.assumptions
    assert d0.c_esd_ff == 0.0 and "c_esd_ff" not in d0.breakdown()


@pytest.mark.parametrize("kind,geom", OFF_DIE)
def test_esd_costs_energy_rate_and_area_monotonically(kind, geom):
    rows = []
    for v in (None, 5.0, 30.0, 250.0):
        kw = dict(geom, **({"esd": {"model": "cdm", "target_v": v}} if v else {}))
        lm, d = characterize_link_detailed("x", TECH, kind, **kw)
        _, fast = characterize_link_detailed("x", TECH, kind, sizing="delay_optimal", **kw)
        rows.append((lm.energy_pj_per_bit, fast.link_rate_gbps, d.cell_area_um2, d.c_esd_ff))
    for lo, hi in zip(rows, rows[1:]):
        assert hi[0] > lo[0] and hi[1] < lo[1] and hi[2] >= lo[2] and hi[3] > lo[3]


def test_channel_carries_the_esd_capacitance_on_both_pads(tech):
    p0 = resolve_params(tech, "hybrid_bond_3d", {"pitch_um": 4.0})
    p1 = resolve_params(tech, "hybrid_bond_3d", {"pitch_um": 4.0, "esd": {"model": "cdm", "target_v": 5.0}})
    c = esd.esd_cell(tech, p1["esd"], tech.vdd_nom).c_eff_ff
    assert link_channel(tech, "hybrid_bond_3d", p1).c_gnd_ff == pytest.approx(
        link_channel(tech, "hybrid_bond_3d", p0).c_gnd_ff + 2 * c)
    # at one driver size the wire term grows by exactly a/2 (2 C_ESD) Vdd^2
    from silicon.links import design_link
    d0, d1 = design_link(tech, "hybrid_bond_3d", p0), design_link(tech, "hybrid_bond_3d", p1)
    if d0.repeater_size == d1.repeater_size:
        assert d1.e_wire_pj - d0.e_wire_pj == pytest.approx(0.5 * 0.5 * 2 * c * 1e-3 * tech.vdd_nom ** 2)


def test_asserted_capacitance_is_used_and_labelled(tech):
    a = {"value": 0.0, "source": "process assessment shows no ESD exposure after bonding", "scope": "link"}
    lm_none, _ = characterize_link_detailed("x", TECH, "hybrid_bond_3d", pitch_um=4.0)
    lm, d = characterize_link_detailed("x", TECH, "hybrid_bond_3d", pitch_um=4.0,
                                       esd={"model": "cdm", "target_v": 5.0, "c_esd_ff": dict(a, value=3.0)})
    assert d.c_esd_ff == 3.0
    text = lm.assumptions["silicon.esd"]
    assert "asserted (user)" in text and "derived value" in text and "sensitivity" in text
    cell = esd.esd_cell(tech, esd.validate_esd({"model": "none", "c_esd_ff": a}, "esd"), tech.vdd_nom)
    assert cell.c_eff_ff == 0.0 and cell.classification == "asserted (user)"
    lm0, _ = characterize_link_detailed("x", TECH, "hybrid_bond_3d", pitch_um=4.0, esd={"model": "none", "c_esd_ff": a})
    assert lm0.energy_pj_per_bit == lm_none.energy_pj_per_bit


def test_asserted_peak_current_sizes_the_diode(tech):
    spec = esd.validate_esd({"model": "cdm", "ipeak_ma": {"value": 152.0, "source": "measured", "scope": "design"}},
                            "esd")
    cell = esd.esd_cell(tech, spec, tech.vdd_nom)
    ref = esd.esd_cell(tech, {"model": "cdm", "target_v": 10.0}, tech.vdd_nom)
    assert cell.ipeak_ma == 152.0 and cell.c_eff_ff == pytest.approx(ref.c_eff_ff)


@pytest.mark.parametrize("bad,match", [
    ({"model": "mm", "target_v": 100}, r"esd\.model"),
    ({"model": "cdm"}, r"esd\.target_v"),
    ({"model": "cdm", "target_v": -5}, r"esd\.target_v"),
    ({"model": "hbm", "target_v": 1000, "cdm_die": "small"}, r"esd\.cdm_die"),
    ({"model": "cdm", "target_v": 5, "c_esd_ff": {"value": 1, "source": "x", "scope": "chip"}}, r"esd\.c_esd_ff\.scope"),
    ({"model": "cdm", "target_v": 5, "c_esd_ff": 3.0}, r"esd\.c_esd_ff"),
    ({"model": "cdm", "target_v": 5, "pad_c": 1}, r"unknown field"),
])
def test_invalid_esd_settings_name_the_field(bad, match):
    with pytest.raises(ValueError, match=match):
        validate_link_inputs({"kind": "hybrid_bond_3d", "pitch_um": 4.0, "esd": bad}, "hardware.links.d2d.derive")


def test_esd_is_not_a_setting_of_on_die_wires():
    with pytest.raises(ValueError, match="esd"):
        validate_link_inputs({"kind": "wire_2d", "length_mm": 1.0, "esd": {"model": "cdm", "target_v": 5}},
                             "hardware.links.w.derive")


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not installed")
def test_junction_capacitance_matches_bsim4_in_ngspice():
    from noblewoods.derivations.esd_links import spice_junction_check

    for row in spice_junction_check(ramps_ps=(10.0, 1000.0), settles_ps=(200.0,)):
        assert abs(row["error_rel"]) < 0.03
        assert row["stimulus_spread_rel"] < 1e-3
