"""Layer 1 (IEEE channels) and layer 3 (layered energy) checks against hand derivations and the contributors' own
published losses. Each test states its derivation and tolerance."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from vlsr import serdes_channels as sc
from vlsr import serdes_energy as se

ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_s4p(path: Path, f_hz: np.ndarray, s21: np.ndarray) -> None:
    """4-port with single-ended throughs 1->2 and 3->4 (both s21), no reflection, no coupling."""
    s = np.zeros((len(f_hz), 4, 4), dtype=complex)
    s[:, 1, 0] = s[:, 0, 1] = s21
    s[:, 3, 2] = s[:, 2, 3] = s21
    sc.write_touchstone_s4p(path, f_hz, s, [0, 1, 2, 3], 50.0)


# --- insertion loss -----------------------------------------------------------------------------------------------

def test_insertion_loss_of_a_loss_linear_in_frequency(tmp_path):
    """|S21| = 10^(-a f / 20) with a = 0.5 dB/GHz: IL(f) = 0.5 f[GHz] dB exactly, and linear interpolation in dB is
    exact between file points. The differential pair of two identical throughs has SDD21 = S21. At 26.5625 GHz
    (between the 26.5 and 26.75 GHz points): 13.28125 dB. Tolerance 1e-6 dB (file stores 9 significant digits)."""
    f = np.arange(0.0, 50.0001e9, 0.25e9)
    s21 = 10.0 ** (-0.5 * f / 1e9 / 20.0) * np.exp(-1j * 2 * np.pi * f * 1e-9)
    p = tmp_path / "lin.s4p"
    _write_synthetic_s4p(p, f, s21)
    ff, s, _ = sc.read_touchstone(p)
    order = sc.differential_order(s, ff)
    assert order == (0, 2, 1, 3)
    h = sc.sdd21(s, order)
    assert sc.insertion_loss_db(ff, h, 26.5625e9) == pytest.approx(13.28125, abs=1e-6)
    assert sc.insertion_loss_db(ff, h, 10e9) == pytest.approx(5.0, abs=1e-6)


def test_differential_through_rejects_common_mode_coupling(tmp_path):
    """Add equal coupling c from port 1 to 4 and 3 to 2: SDD21 = (S21 - S23 - S41 + S43)/2 = s21 - c.
    With s21 = 0.5 and c = 0.1 the differential loss is -20 log10(0.4) = 7.9588 dB. Tolerance 1e-6 dB."""
    f = np.linspace(0.0, 10e9, 11)
    s = np.zeros((len(f), 4, 4), dtype=complex)
    s[:, 1, 0] = s[:, 0, 1] = s[:, 3, 2] = s[:, 2, 3] = 0.5
    s[:, 3, 0] = s[:, 0, 3] = s[:, 1, 2] = s[:, 2, 1] = 0.1
    h = sc.sdd21(s, sc.differential_order(s, f))
    assert sc.insertion_loss_db(f, h, 5e9) == pytest.approx(-20 * math.log10(0.4), abs=1e-6)


# --- pulse response -----------------------------------------------------------------------------------------------

def test_pulse_energy_of_an_ideal_band_limited_channel(tmp_path):
    """H = 1 up to F = 8/T (file to 8x the baud), 0 above. Energy of the 1 V, 1 UI pulse through it is
    T * integral_{|x|<8} sinc^2(x) dx = T (1 - 2 * integral_8^inf sinc^2) and integral_X^inf sinc^2(x) dx ~ 1/(2 pi^2 X)
    (the sin^2 averages to 1/2), so energy / T ~ 1 - 1/(8 pi^2) = 0.98734. Tolerance 0.3% (the tail approximation).
    The main cursor is the pulse's peak sample, which a band-limited rectangle reaches at its Gibbs overshoot next to
    an edge: 1 V + 0.0895 x (1 V jump) = 1.0895 V (Gibbs constant), within 0.01 V (the other edge's ripple, of order
    1/(2 pi^2 F T) = 0.006 V). One UI later the same phase sits just outside the opposite edge, in the Gibbs
    undershoot of -0.0895 V, so sum |ISI| = 0.0895 V within 0.012 V (the remaining ripple samples)."""
    baud = 50e9
    f = np.arange(0.0, 8 * baud + 1, 0.1e9)
    p = tmp_path / "ideal.s4p"
    _write_synthetic_s4p(p, f, np.ones_like(f, dtype=complex))
    ff, s, _ = sc.read_touchstone(p)
    pr = sc.pulse_response(ff, sc.sdd21(s, sc.differential_order(s, ff)), baud, samples_per_ui=64, n_ui=512)
    t = 1.0 / baud
    assert pr["energy_v2s"] / t == pytest.approx(1 - 1 / (8 * math.pi ** 2), rel=3e-3)
    assert pr["main_cursor_v"] == pytest.approx(1.0895, abs=0.01)
    assert pr["sum_abs_isi_v"] == pytest.approx(0.0895, abs=0.012)


def test_pulse_energy_scales_with_flat_gain_squared(tmp_path):
    """A flat gain g = 0.5 (6.02 dB) scales every sample by g, so the energy by g^2 = 0.25. Tolerance 1e-6 relative."""
    baud = 50e9
    f = np.arange(0.0, 8 * baud + 1, 0.1e9)
    p1, p2 = tmp_path / "a.s4p", tmp_path / "b.s4p"
    _write_synthetic_s4p(p1, f, np.ones_like(f, dtype=complex))
    _write_synthetic_s4p(p2, f, 0.5 * np.ones_like(f, dtype=complex))
    e = []
    for p in (p1, p2):
        ff, s, _ = sc.read_touchstone(p)
        e.append(sc.pulse_response(ff, sc.sdd21(s, sc.differential_order(s, ff)), baud, n_ui=256)["energy_v2s"])
    assert e[1] / e[0] == pytest.approx(0.25, rel=1e-6)


# --- SNR, ENOB, equalizer -----------------------------------------------------------------------------------------

def test_gaussian_tail_inverse():
    """Q(4.7534) = 1e-6 and Q(7.0345) = 1e-12 (standard normal tail). Tolerance 1e-3."""
    assert sc.q_inv(1e-6) == pytest.approx(4.7534, abs=1e-3)
    assert sc.q_inv(1e-12) == pytest.approx(7.0345, abs=1e-3)


def test_required_sndr_of_an_ideal_channel_pam4():
    """Channel h = [1]: a one-tap MMSE equalizer leaves the noise as it is (error sigma_n^2 after normalizing the gain).
    PAM-4 at BER 1e-6: SER = 2e-6 = 1.5 Q(d/sigma), d = 1/3, so sigma = (1/3) / Q^-1(1.3333e-6) = (1/3) / 4.69495.
    Full scale = sum |h| = 1, sine power 1/2: SNDR = 10 log10(0.5 / sigma^2) = 19.965 dB. Tolerance 0.01 dB."""
    v = sc.required_adc_sndr_db(np.array([1.0]), 0, 4, 1e-6, n_pre=0, n_post=0)
    assert v == pytest.approx(19.965, abs=0.01)


def test_enob_from_sndr():
    """ENOB = (SNDR - 1.76) / 6.02: an ideal N-bit quantizer's full-scale sine SNDR is 6.02 N + 1.76 dB.
    SNDR 37.88 dB -> 6.0 bits; the energy model's quantizer term is FOM_W * 2^ENOB per conversion."""
    row = {"id": "x", "rate_gbps": 112.0, "modulation": "PAM-4", "loss": {"value_db": 30.0}, "node_nm": 7,
           "title": "DSP-based", "quotes": ["BER 1e-6"]}
    p = se.predict(row)
    sndr = p["sndr_req"]["sndr_db"] + se.SOURCES["adc_noise_share_db"]["value"]
    assert p["enob"] == pytest.approx((sndr - 1.76) / 6.02, abs=1e-9)
    fom = se.walden_fom_fj(7)["median_fj"]
    assert p["parts_pj_per_bit"]["quantizer"] == pytest.approx(fom * 1e-3 * 2 ** p["enob"] / 2, rel=1e-9)


def test_dfe_removes_the_first_post_cursor_without_noise():
    """h = [1, 0.5]: a 1-tap DFE cancels the 0.5 post cursor exactly, leaving the ideal-channel case: the error is
    sigma_n^2 / (1 + 0 ...) -> with a single FFE tap the MMSE gain is w = sa2 / (sa2 + sigma^2) and the normalized
    error is sigma^2 (noise only). Without the DFE the same one tap also carries 0.5^2 sa2 of ISI.
    PAM-4 sa2 = 5/9; sigma^2 = 1e-3: with DFE 1e-3, without 1e-3 + 0.25 * 5/9 = 0.139889. Tolerance 1e-9."""
    sa2 = sc.pam_sigma_a2(4)
    assert sa2 == pytest.approx(5 / 9)
    h = np.array([1.0, 0.5])
    assert sc.mmse_ffe_error(h, 0, 0, 0, 4, 1e-3, n_dfe=1) == pytest.approx(1e-3, rel=1e-9)
    assert sc.mmse_ffe_error(h, 0, 0, 0, 4, 1e-3, n_dfe=0) == pytest.approx(1e-3 + 0.25 * sa2, rel=1e-9)


def test_com_ctle_dc_and_high_frequency_gain():
    """COM CTLE at DC: 10^(g/20) * 10^(g_hp/20); g = -12, g_hp = -3 -> -15 dB (tolerance 0.01 dB). With
    f_z = f_p1 = 42.5 GHz, f_p2 = 106.25 GHz, f_HP = 1.328125 GHz,
    at f = 0.6 f_p1 = 25.5 GHz the main stage is |10^(-12/20) + j 0.6| / |(1 + j 0.6)(1 + j 0.24)|
    = sqrt(0.063096 + 0.36) / (1.16619 * 1.02840) = 0.65046 / 1.19931 = 0.54236 (-5.315 dB), and the low stage
    |0.70795 + j 19.200| / |1 + j 19.200| = 0.99932 (-0.006 dB): -5.321 dB. Tolerance 0.01 dB."""
    h = sc.com_ctle(106.25e9, -12.0, -3.0)
    assert 20 * math.log10(abs(h(0.0))) == pytest.approx(-15.0, abs=0.01)
    v = 20 * math.log10(abs(h(0.6 * 42.5e9)))
    assert v == pytest.approx(-5.321, abs=0.01)


def test_tx_driver_energy_from_com_swing():
    """CML driver: differential peak A_v = I * (R_d / 2) -> I = 0.385 / 23.125 = 16.649 mA; at 0.9 V that is 14.98 mW.
    At 106.25 Gb/s PAM-4 (53.125 GBd, 2 b/symbol) the energy is 14.98 mW / 106.25 Gb/s = 0.1410 pJ/b. Tolerance 1e-3."""
    row = {"id": "x", "rate_gbps": 106.25, "modulation": "PAM-4", "loss": {"value_db": 20.0}, "node_nm": 7,
           "title": "x", "quotes": []}
    assert se.predict(row)["parts_pj_per_bit"]["tx_driver"] == pytest.approx(0.1410, abs=1e-3)


def test_mac_energy_is_the_routed_asap7_mesh_value():
    """0.322 pJ/MAC = active_dynamic_pj_per_cycle 5.15508 / 16 useful MACs per cycle of the routed 4x4 Gemmini INT8 mesh
    (first real-operand activity entry). Tolerance 1e-6."""
    assert se.mac_pj() == pytest.approx(5.15508 / 16, rel=1e-6)


# --- stored data --------------------------------------------------------------------------------------------------

def _channels():
    return json.loads((ROOT / "data" / "serdes" / "ieee_channels.json").read_text())


def test_channel_losses_match_the_contributors_published_figures():
    """Each contributor states the loss of their file at Nyquist (slide tables or file names). Our SDD21 from the same
    file must agree within 0.5 dB (interpolation, port pairing, rounding in the statement)."""
    for row in _channels()["rows"]:
        q = row["contributor_il"]
        if not q:
            continue
        key = f"{q['at_ghz'] * 2:g}"
        assert row["rates"][key]["il_nyquist_db"] == pytest.approx(q["il_db"], abs=0.5), row["id"]


def test_every_channel_names_its_archive_and_hash():
    d = _channels()
    for row in d["rows"]:
        a = d["archives"][row["archive"]]
        assert a["url"].startswith("https://www.ieee802.org/3/") and len(a["sha256"]) == 64
        assert len(row["file_sha256"]) == 64


def test_survey_extract_keeps_only_high_speed_rows():
    d = json.loads((ROOT / "data" / "serdes" / "adc_survey_highspeed.json").read_text())
    assert d["rows"] and all(r["fsnyq_hz"] >= 10e9 for r in d["rows"])
    assert "github.com/bmurmann/ADC-survey" in d["source"]
