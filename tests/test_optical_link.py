"""Device-up optical link budget: hand derivations with stated tolerances."""

from __future__ import annotations

import math

import pytest

from vlsr import optical_link as ol


def test_sensitivity_scales_with_sqrt_bandwidth():
    """-8.2 dBm at 112 Gb/s; noise current ~ sqrt(B): at 224 Gb/s +10 log10(sqrt 2) = +1.505 dB -> -6.695 dBm. Tol 1e-3 dB."""
    assert ol.sensitivity_dbm(112.0) == pytest.approx(-8.2, abs=1e-9)
    assert ol.sensitivity_dbm(224.0) == pytest.approx(-6.695, abs=1e-3)


def test_ring_dfb_loss_budget_by_hand():
    """Laser-to-fiber -10 log10(0.774) = 1.113; couplers 3 x 0.87 = 2.61; waveguide 2 x 1.1 = 2.2; ring 2.0; connectors
    2 x 1.0; fiber 0.05 km x 0.4 = 0.02; demux 2.0; margin 2.0. Sum 13.943 dB. Tol 1e-3 dB."""
    assert sum(ol.loss_budget("ring", "dfb").values()) == pytest.approx(13.943, abs=1e-3)


def test_laser_energy_per_bit_by_hand():
    """112 Gb/s ring + DFB: optical power 10^((-8.2 + 13.943)/10) = 3.752 mW; electrical 3.752 / 0.203 = 18.48 mW;
    per bit 18.48 mW / 112 Gb/s = 0.1650 pJ/b. Tol 1e-3."""
    x = ol.link(112.0, "ring", "dfb")
    assert x["laser_optical_mw"] == pytest.approx(3.752, abs=2e-3)
    assert x["parts_pj_per_bit"]["laser"] == pytest.approx(0.1650, abs=1e-3)


def test_ring_heater_energy_per_bit_by_hand():
    """19.5 mW per pi (half an FSR); mean offset half an FSR -> 19.5 mW per ring; at 212.5 Gb/s 0.0918 pJ/b. Tol 1e-4."""
    assert ol.link(212.5, "ring", "dfb")["parts_pj_per_bit"]["ring_heater"] == pytest.approx(19.5 / 212.5, abs=1e-4)


def test_comb_lines_supported():
    """Comb: 270 mW usable; one 212.5 Gb/s ring lane needs 10^((-6.809 + 14.078)/10) = 5.33 mW at the laser ->
    floor(270 / 5.33) = 50 lines (of the comb's 89)."""
    assert ol.link(212.5, "ring", "comb")["comb_lines_supported"] == 50


def test_every_source_has_doi_and_sentence():
    for k, s in ol.SOURCES.items():
        assert s["doi"].startswith("10.") and s["sentence"].strip(), k
    for k, a in ol.ASSUMPTIONS.items():
        assert a["why"].strip(), k


def test_engine_from_parts_adds_the_serdes_fit_by_hand():
    """MZM engine at 112 Gb/s: MZM + driver 0.78 + TIA 47 mW / 112 Gb/s = 0.4196 + SerDes fit at 3 dB
    (0.6438 + 0.0551 x 3 = 0.8091) = 2.009 pJ/b. Tol 2e-3."""
    assert ol.engine_from_parts(112.0, "mzm")["total_pj_per_bit"] == pytest.approx(2.009, abs=2e-3)
