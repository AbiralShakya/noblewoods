"""SerDes transceiver (silicon.serdes): opt-in, exact linear channel, peak-distortion eye, PLL, defaults unchanged."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from silicon.links import characterize_link_detailed, link_channel, resolve_params
from silicon.serdes import (RCNetwork, best_eye, eye_by_phase, fom_bound_db, pll_power_w, pulse_response, q_of_ber,
                            rc_network, ring_oscillator, ring_stage_delay_ps, step_response)
from silicon.tech import load_tech

pytestmark = pytest.mark.usefixtures("hotspot_default")

TECH = "45nm"
FIXTURE = Path(__file__).parent / "fixtures" / "serdes_identity_base.json"


def test_links_without_transceiver_are_unchanged():
    """Ordinary links retain their full identity when temperature repricing is available."""
    import dataclasses

    from vlsr.thermal_links import reprice
    from vlsr.thermal_stack import COPPER_TEMPERATURE

    for row in json.loads(FIXTURE.read_text()):
        kind, kw = row["case"]
        lm, d = characterize_link_detailed("x", TECH, kind, **kw)
        got = json.loads(json.dumps(dataclasses.asdict(lm), sort_keys=True, default=str))
        # The bus clock knob (vlsr.bus_clock) adds this field to every link; a link that does not ask for it reads 1.0.
        assert got.pop("clock_ratio", 1.0) == 1.0
        assert got == row["link"], (kind, kw)
        assert json.loads(json.dumps(d.breakdown(), sort_keys=True, default=str)) == row["design"], (kind, kw)
        if kind == "interposer_25d":
            tech = load_tech(TECH)
            reference_c = tech.corner(lm.derived_from["corner"]).temp_c
            cold, _ = reprice(lm, reference_c)
            hot, receipt = reprice(lm, reference_c + 20)
            assert cold == lm
            assert d.n_repeaters == 1
            ip = tech.interposer
            length_um = kw["length_mm"] * 1000
            resistance = ip.r_ohm_per_um * length_um
            coefficient = COPPER_TEMPERATURE["tcr_per_k"]
            delta_r = resistance * coefficient * 20 / (
                1 + coefficient * (reference_c - COPPER_TEMPERATURE["reference_c"]))
            # The two bump resistors are lumped in series and carry no copper coefficient.
            bonds = receipt["lumped_resistance_ohm"]
            assert len(bonds) == 2 and all(bond["material"] == "nominal" for bond in bonds)
            assert all(bond["resistance_ohm"] == bond["reference_ohm"] > 0 for bond in bonds)
            bond_ohm = math.fsum(bond["reference_ohm"] for bond in bonds)
            assert receipt["reference_ohm"] == pytest.approx(resistance + bond_ohm)
            assert receipt["resistance_ohm"] == pytest.approx(resistance + delta_r + bond_ohm)
            # An RDL resistor sees half the distributed wire capacitance, the
            # far bump and the receiver gate. This fixture uses unit Miller.
            assert lm.derived_from["miller"] == 1
            bump = tech.microbump.parasitics(ip.bump_pitch_um).c_total_quiet_ff
            gate = tech.circuit("full_swing")["rx_mult"] * tech.units.c_in_ff
            delta_ns = math.log(2) * delta_r * (ip.c_ff_per_um * length_um / 2 + bump + gate) * 1e-6
            assert hot.latency_ns - lm.latency_ns == pytest.approx(delta_ns, rel=1e-9, abs=0)
            assert hot.lane_rate_gbps == lm.lane_rate_gbps
            assert hot.energy_pj_per_bit > lm.energy_pj_per_bit


def test_q_of_ber():
    assert q_of_ber(1e-12) == pytest.approx(7.0345, abs=1e-3)
    assert q_of_ber(1e-15) == pytest.approx(7.9413, abs=1e-3)


def test_step_response_of_one_rc_is_exact():
    net = RCNetwork(1000.0, (100.0,), (), 0)            # 1 kohm into 100 fF: tau = 100 ps
    t = np.array([0.0, 50.0, 100.0, 300.0])
    assert step_response(net, t) == pytest.approx(1.0 - np.exp(-t / 100.0), rel=1e-9, abs=1e-12)


def test_eye_of_a_settled_channel_is_full_and_of_a_slow_one_closes():
    fast = RCNetwork(100.0, (10.0,), (), 0)             # tau 1 ps
    assert best_eye(fast, 100.0, 0.0)[0] == pytest.approx(1.0, abs=1e-3)
    slow = RCNetwork(1000.0, (1000.0,), (), 0)          # tau 1 ns at a 100 ps UI
    assert best_eye(slow, 100.0, 0.0)[0] < 0.0


def test_peak_distortion_matches_brute_force_patterns():
    net = RCNetwork(500.0, (60.0, 60.0), ((0, 1, 300.0),), 1)
    ui, n = 40.0, 20
    p = pulse_response(net, ui, ui / n, 600.0)
    eyes = eye_by_phase(p, n)
    i = int(np.argmax(eyes))
    h = p[i % n::n]                                      # every cursor of this phase
    main = (i - i % n) // n
    # every 0/1 pattern of the cursors: worst 1 minus worst 0 is the PDA eye for non-negative cursors
    lo1 = h[main] + sum(min(0.0, x) for j, x in enumerate(h) if j != main)
    hi0 = sum(max(0.0, x) for j, x in enumerate(h) if j != main)
    assert eyes[i] == pytest.approx(lo1 - hi0, abs=1e-9)


def test_ring_oscillator_hand_formula():
    t = load_tech(TECH)
    td = ring_stage_delay_ps(t, t.vdd_nom)
    u = t.units
    assert td == pytest.approx(u.fo4_ps * (1.0 + u.gamma) / (4.0 + u.gamma), rel=1e-9)   # the FO1 delay
    r = ring_oscillator(t, t.vdd_nom, 10.0)
    assert r["stages"] % 2 == 1 and r["f_free_ghz"] >= 10.0
    assert r["p_w"] == pytest.approx(r["stages"] * (1 + u.gamma) * u.c_in_ff * 1e-15 * t.vdd_nom ** 2 * 10e9)


def test_pll_jitter_bound_scales_as_one_over_sigma_squared():
    t = load_tech(TECH)
    a = pll_power_w(t, 1.1, 10.0, 1.0, 1.0, -165.2, 0.1)["p_jitter_bound_w"]
    b = pll_power_w(t, 1.1, 10.0, 1.0, 0.5, -165.2, 0.1)["p_jitter_bound_w"]
    assert b == pytest.approx(4.0 * a)
    assert fom_bound_db(300.0) == pytest.approx(-165.2, abs=0.05)


def _tr(**kw):
    return characterize_link_detailed("x", TECH, "serdes", pitch_um=50.0, mux_ratio=8, medium="interposer",
                                      length_mm=kw.pop("length_mm", 4.0), transceiver=kw)


def test_transceiver_contract_and_eye():
    lm, d = _tr()
    tr = d.transceiver
    assert tr["eye_v"] >= tr["eye_min_v"]
    assert lm.energy_pj_per_bit == pytest.approx(lm.fixed_pj_per_bit + lm.activity * lm.switching_pj_per_toggle)
    assert lm.fixed_pj_per_bit == pytest.approx(sum(tr["energy_fixed_pj"].values()))
    assert "silicon.serdes.transceiver" in lm.assumptions


def test_cdr_costs_more_than_a_forwarded_clock_and_more_lanes_share_it():
    assert _tr(clocking="cdr")[0].energy_pj_per_bit > _tr()[0].energy_pj_per_bit
    assert _tr(lanes_per_clock=64)[0].energy_pj_per_bit < _tr(lanes_per_clock=4)[0].energy_pj_per_bit


def test_rate_is_capped_by_the_serializer_flops():
    lm, d = characterize_link_detailed("x", TECH, "serdes", pitch_um=50.0, mux_ratio=16, medium="interposer",
                                       length_mm=1.0, transceiver={})
    lim = d.transceiver["rate_limits_gbps"]
    assert lm.lane_rate_gbps == pytest.approx(min(lim.values()))
    assert d.transceiver["rate_limited_by"] == "serializer"


def test_ffe_fight_is_charged_as_fixed_minus_activity():
    """(1 - a) x fight = fight - a x fight: the fight appears in the fixed part and, negated, in the toggle part."""
    tr = _tr(ffe_post=0.3)[1].transceiver
    fight = tr["energy_fixed_pj"]["ffe_fight"]
    assert fight > 0 and tr["energy_toggle_pj"]["ffe_fight"] == pytest.approx(-fight)
    for a in (0.2, 0.8):
        lm, _ = characterize_link_detailed("x", TECH, "serdes", pitch_um=50.0, mux_ratio=8, medium="interposer",
                                           length_mm=4.0, activity=a, transceiver={"ffe_post": 0.3})
        assert lm.energy_pj_per_bit == pytest.approx(lm.fixed_pj_per_bit + a * lm.switching_pj_per_toggle)


def test_inputs_are_validated():
    with pytest.raises(ValueError, match="unknown settings"):
        _tr(bogus=1)
    with pytest.raises(ValueError, match="clocking"):
        _tr(clocking="optical")
    with pytest.raises(ValueError, match="dfe_taps"):
        _tr(dfe_taps=3)
    with pytest.raises(ValueError, match="length_mm"):
        characterize_link_detailed("x", TECH, "serdes", pitch_um=10.0, mux_ratio=4, length_mm=1.0)
    with pytest.raises(ValueError, match="analytical only"):
        characterize_link_detailed("x", TECH, "serdes", pitch_um=10.0, mux_ratio=4, transceiver={}, calibrate="spice")


def test_interposer_medium_uses_the_interposer_channel():
    t = load_tech(TECH)
    p = resolve_params(t, "serdes", {"pitch_um": 50.0, "mux_ratio": 4, "medium": "interposer", "length_mm": 2.0})
    ch = link_channel(t, "serdes", p)
    assert ch.kind == "interposer" and "2000 um" in ch.describe
