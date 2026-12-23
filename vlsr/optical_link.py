"""Optical link energy per bit from the devices up: link budget -> laser power, heater, modulator, receiver, host hops.

Every number below is in SOURCES with the paper and the sentence it comes from (abstracts read through the OpenAlex
record of each DOI on 2026-12-20), or is an ASSUMPTION with a range. The optical engines' own electronics (driver,
serializer, TIA, CDR) are taken from measured engines in data/serdes/sourced_links.json whose abstracts do not say
whether the laser is included; this module supplies the laser and heater terms those rows leave out.
Prediction written before the first run: docs/predictions/optical_link_budget.md.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from vlsr import serdes_links as sl
from vlsr.accuracy import choice


def _src(doi, title, authors, venue, year, sentence):
    return {"doi": doi, "url": f"https://doi.org/{doi}", "title": title, "authors": authors, "venue": venue,
            "year": year, "sentence": sentence}


SOURCES: Dict[str, Dict[str, object]] = {
    "rx_sensitivity_112g_dbm": {"value": -8.2, **_src(
        "10.1109/JSSC.2022.3218558", "A 112-Gb/s -8.2-dBm Sensitivity 4-PAM Linear TIA in 16-nm CMOS With Co-Packaged Photodiodes",
        ["Dhruv Patel", "Alireza Sharif-Bakhtiar", "Anthony Chan Carusone"], "IEEE JSSC", 2022,
        "... demonstrating 112-Gb/s four-level pulse-amplitude modulation (4-PAM) with -8.2-dBm sensitivity ... meeting pre-forward "
        "error correction (FEC) symbol error rate (SER) of 4.8 x 10^-4 without any post-equalization.")},
    "tia_power_112g_w": {"value": 0.047, **_src(
        "10.1109/JSSC.2022.3218558", "(same paper)", ["Dhruv Patel"], "IEEE JSSC", 2022,
        "while operating at 0.9-V supply and consuming 47-mW power.")},
    "laser_dfb": {"value": {"wpe": 0.203, "fiber_coupling": 0.774}, **_src(
        "10.1109/JLT.2026.3755645", "High-Power Narrow-Linewidth O-Band InP-based Photonic-Crystal Surface-Emitting Lasers for "
        "Scalable Multi-Channel Light Sources in Co-Packaged Optics", ["Yuhki Itoh", "Makoto Ogasawara", "Takeshi Aoki"], "IEEE JLT", 2026,
        "achieve 500 mW continuous-wave output power and 20.3% wall-plug efficiency at 50 C ... An average coupling efficiency of "
        "77.4% is demonstrated using only a focusing lens.")},
    "laser_comb": {"value": {"wpe": 0.30, "fiber_coupling": 0.75, "usable_mw": 270.0, "lines": 89}, **_src(
        "10.1038/s41598-024-53609-9", "Efficient, high-power, narrow-linewidth, continuous-wave quantum-dot semiconductor comb laser",
        ["Mikhail S. Buyalo", "Alexey E. Gubenko", "S. S. Mikhrin"], "Scientific Reports", 2024,
        "up to 89 comb wavelengths spaced at 25 GHz, over 30% peak ex-facet electrical-to-optical power conversion efficiency, up to "
        "270 mW of usable laser power ... 75% coupling efficiency to PM fiber in a butterfly package.")},
    "edge_coupler_db": {"value": 0.87, **_src(
        "10.1364/OE.583573", "Sub-1 dB loss and polarization-insensitive O-band edge coupler for standard single-mode fiber on a 300 mm "
        "silicon photonics platform", ["Qingshuai Su", "Xiao Hu", "Fang Wei"], "Optics Express", 2026,
        "TE/TM mode insertion losses below 0.87 dB/1.0 dB and a polarization-dependent loss (PDL) below 0.14 dB across the "
        "1260-1360 nm wavelength range.")},
    "waveguide_db_per_cm": {"value": 1.1, **_src(
        "10.1109/JLT.2020.3030123", "A Complete Si Photonics Platform Embedding Ultra-Low Loss Waveguides for O- and C-Band",
        ["Quentin Wilmart", "Stephane Brision", "Jean-Michel Hartmann"], "IEEE JLT", 2020,
        "We show median losses in C-band (O-band) as low as 0.1 dB/cm and 0.7 dB/cm (0.14 dB/cm and 1.1 dB/cm) in monomode rib "
        "and strip waveguides, respectively")},
    "demux_db": {"value": 2.0, "range": [1.7, 2.4], **_src(
        "10.1364/OE.590225", "O-band 4x32 Gbit/s CWDM receiver on a silicon nitride photonic platform with micro-transfer printed "
        "InGaAs/InP photodiodes", ["Senbiao Qin", "Laurens Bogaert", "Jasper De Witte"], "Optics Express", 2026,
        "The demultiplexer achieves low insertion loss (1.7-2.4 dB) and crosstalk below -14 dB across the 1270-1330 nm grid.")},
    "connector_db": {"value": 1.0, **_src(
        "10.1109/OIC.2015.7115714", "Single-mode 32-fiber connector with GI fiber lens array",
        ["Hajime Arao", "Osamu Shimakawa", "Nobuhiro Matsushita"], "IEEE Optical Interconnects Conference", 2015,
        "Insertion loss of 1.0 dB on average was achieved by MT connector based structure.")},
    "ring_heater_mw_per_pi": {"value": 19.5, **_src(
        "10.1109/JLT.2018.2878327", "A 128 Gb/s PAM4 Silicon Microring Modulator With Integrated Thermo-Optic Resonance Tuning",
        ["Jie Sun", "Ranjeet Kumar", "Meer Sakib"], "IEEE JLT", 2018,
        "the resonant wavelength of the microring modulator can be tuned across a full free spectral range using an integrated "
        "heater with a thermo-optic phase efficiency of 19.5 mW/pi-phase shift.")},
    "ring_modulator_fj_per_bit": {"value": 10.0, "bound": "lt", **_src(
        "10.1038/s41467-024-45301-3", "A 5 x 200 Gbps microring modulator silicon chip empowered by two-segment Z-shape junctions",
        ["Yuan Yuan", "Yiwei Peng", "Wayne Victor Sorin"], "Nature Communications", 2024,
        "allowing for higher-speed modulation with energy consumption of sub-ten fJ/bit.")},
    "mzm_driver_pj_per_bit": {"value": 0.78, **_src(
        "10.1109/JSTQE.2025.3640645", "High-Efficiency Compact Optical Transmitter With a Total Bit Energy of 0.78 pJ/Bit Including "
        "Silicon Slow-Light Modulator and Open-Collector Current-Mode Driver", ["Keisuke Kawahara", "Tai Tsuchizawa", "Noritsugu Yamamoto"],
        "IEEE JSTQE", 2025, "Co-packaging these dramatically reduces the power consumption to 50 mW and a bit energy to 0.78 pJ/bit at 64-Gbaud")},
    "mzm_insertion_db": {"value": 3.6, **_src(
        "10.1364/OE.25.011217", "Low voltage 25Gbps silicon Mach-Zehnder modulator in the O-band",
        ["Diego Perez-Galacho", "Charles Baudot", "Tifenn Hirtzlin"], "Optics Express", 2017,
        "An extinction ratio of 5 dB and an on-chip insertion losses of 3.6 dB were then demonstrated at 25 Gb ps.")},
}

ASSUMPTIONS: Dict[str, Dict[str, object]] = {
    "ring_insertion_db": {"value": 2.0, "range": [1.0, 3.0], "why": "no measured microring-modulator insertion loss in the abstracts read"},
    "waveguide_cm_per_pic": {"value": 1.0, "range": [0.5, 2.0], "why": "routing length on each PIC"},
    "connectors": {"value": 2, "range": [2, 4], "why": "connector count between the two engines"},
    "fiber_db_per_km": {"value": 0.4, "range": [0.3, 0.5], "why": "O-band SMF attenuation not sourced; negligible below 1 km"},
    "fiber_m": {"value": 50.0, "range": [1.0, 500.0], "why": "in-row link length"},
    "margin_db": {"value": 2.0, "range": [1.0, 3.0], "why": "aging, temperature, polarization"},
    "sensitivity_rate_scaling": {"value": "sqrt(bandwidth)", "why": "TIA input noise current ~ sqrt(B): +10 log10(sqrt(R/112)) dB; derived, not measured"},
    "heater_mean_offset_fsr": {"value": 0.5, "range": [0.25, 1.0], "why": "fabrication offsets uniform over one FSR; 19.5 mW per pi = per half FSR"},
    "host_hops": {"value": 2, "range": [1, 2], "why": "ASIC->engine and engine->ASIC, each one XSR link (gangasani2025 <1.1 pJ/b per link)"},
    "tia_energy_rate_scaling": {"value": "constant pJ/b", "why": "47 mW at 112 Gb/s used per bit at other rates"},
}


# accuracy: {optics: measured_ring}. The ring of Yuan et al. 2024 (SOURCES["ring_modulator_fj_per_bit"]): 0.9 dB lost off resonance and 6 dB more at the
# bias it modulates at; 73 pm/mW over a 5.7 nm free spectral range is 39 mW per pi. TeraPHY's own breakdown gives what an engine built from parts leaves
# out: C. Sun et al., IEEE VLSI Technology 2020, figure 2g, doi 10.1109/VLSITECHNOLOGY18217.2020.9265012, at 25 Gb/s a ring in 45 nm SOI.
MEASURED_RING = {"insertion_db": 0.9 + 6.0, "heater_mw_per_pi": 39.0}
# accuracy: {optics: modulation_amplitude}. The sensitivity is an optical modulation amplitude (Patel et al. 2022, section VI: "the sensitivity of
# -8.2-dBm OMA at the pre-FEC SER limit of 4.8 x 10^-4"), P (T_high - T_low). ``range_db``: the ring paper's -6 dB point read as the mean of the two
# levels, or as the upper one, with its measured outer extinction ratio of 3.6 dB. The ring's levels come from its measured dip and give 3.55 dB.
RING_SPECTRUM = {"fsr_nm": 5.7, "fwhm_nm": 0.35, "extinction_db": 16.0, "detuning_nm": 0.1, "shift_nm_per_v": 0.0273, "swing_v": 1.6, "off_resonance_db": 0.9,
                 "outer_er_db": 3.6, "range_db": [8.0, 9.4]}
MZM_EXTINCTION_DB = 5.0          # Perez-Galacho et al. 2017 (SOURCES["mzm_insertion_db"]): "An extinction ratio of 5 dB"
CLOCK_AND_DIGITAL_PJ = {"clock_generation": 2.21, "digital": 0.75 + 0.34}


def ring_levels() -> tuple:
    """Power an all-pass ring passes at its two drive levels, against the light off resonance (Bogaerts et al., Laser & Photonics Reviews 2012, equation 2)."""
    s = RING_SPECTRUM
    k = math.pi * s["fwhm_nm"] / s["fsr_nm"]
    ar = ((-k + math.sqrt(k * k + 4)) / 2) ** 2                      # width of the dip: FSR (1 - ar) / (pi sqrt(ar))
    d = 10 ** (-s["extinction_db"] / 20) * (1 - ar)                  # floor of the dip: ((a - r) / (1 - ar))^2
    a = (d + math.sqrt(d * d + 4 * ar)) / 2
    r = ar / a

    def passed(nm):
        c = math.cos(2 * math.pi * nm / s["fsr_nm"])
        return (a * a - 2 * r * a * c + r * r) / (1 - 2 * a * r * c + ar * ar)
    return passed(s["detuning_nm"]), passed(s["detuning_nm"] - s["shift_nm_per_v"] * s["swing_v"])


def amplitude_loss_db(modulator: str) -> float:
    """Laser power over the outer modulation amplitude that leaves the modulator, in dB."""
    if modulator == "ring":
        high, low = ring_levels()
        return RING_SPECTRUM["off_resonance_db"] - 10 * math.log10(high - low)
    return SOURCES["mzm_insertion_db"]["value"] - 10 * math.log10(1 - 10 ** (-MZM_EXTINCTION_DB / 10))


def _heater_mw_per_pi() -> float:
    return MEASURED_RING["heater_mw_per_pi"] if choice("optics") else SOURCES["ring_heater_mw_per_pi"]["value"]


MODULATORS = ("ring", "mzm")
LASERS = ("dfb", "comb")


def _check(rate_gbps: float, modulator: str = "ring", laser: str = "dfb") -> None:
    """Refuse what the budget has no device for: it would otherwise be priced as another device, or as NaN."""
    if not (math.isfinite(rate_gbps) and rate_gbps > 0):
        raise ValueError(f"rate_gbps: a finite rate above 0 (got {rate_gbps!r})")
    if modulator not in MODULATORS:
        raise ValueError(f"modulator: one of {', '.join(MODULATORS)} (got {modulator!r})")
    if laser not in LASERS:
        raise ValueError(f"laser: one of {', '.join(LASERS)} (got {laser!r})")


def sensitivity_dbm(rate_gbps: float) -> float:
    _check(rate_gbps)
    return SOURCES["rx_sensitivity_112g_dbm"]["value"] + 10.0 * math.log10(math.sqrt(rate_gbps / 112.0))


def loss_budget(modulator: str, laser: str) -> Dict[str, float]:
    """dB from laser facet to photodiode, by element."""
    a = {k: v["value"] for k, v in ASSUMPTIONS.items()}
    lz = SOURCES["laser_dfb" if laser == "dfb" else "laser_comb"]["value"]
    wg = SOURCES["waveguide_db_per_cm"]["value"] * a["waveguide_cm_per_pic"]
    ec = SOURCES["edge_coupler_db"]["value"]
    ring = MEASURED_RING["insertion_db"] if choice("optics") else a["ring_insertion_db"]
    mod = ring if modulator == "ring" else SOURCES["mzm_insertion_db"]["value"]
    if choice("optics") == "modulation_amplitude":
        mod = amplitude_loss_db(modulator)
    return {
        "laser_to_fiber": -10.0 * math.log10(lz["fiber_coupling"]),
        "fiber_to_tx_pic": ec, "tx_waveguide": wg, "modulator": mod, "tx_pic_to_fiber": ec,
        "connectors": a["connectors"] * SOURCES["connector_db"]["value"],
        "fiber": a["fiber_db_per_km"] * a["fiber_m"] / 1000.0,
        "fiber_to_rx_pic": ec, "demux": SOURCES["demux_db"]["value"], "rx_waveguide": wg, "margin": a["margin_db"],
    }


def link(rate_gbps: float, modulator: str = "ring", laser: str = "dfb",
         engine_pj_per_bit: Optional[float] = None) -> Dict[str, object]:
    """Energy per bit of one optical lane. engine_pj_per_bit: a measured engine (driver, serializer, TIA, CDR) figure;
    when None the engine is assembled from the sourced parts (modulator + driver + TIA), which leaves out the serializer,
    CDR and clocking (no source)."""
    _check(rate_gbps, modulator, laser)
    if engine_pj_per_bit is not None and not (math.isfinite(engine_pj_per_bit) and engine_pj_per_bit >= 0):
        raise ValueError(f"engine_pj_per_bit: a finite energy, 0 or more (got {engine_pj_per_bit!r})")
    losses = loss_budget(modulator, laser)
    total_db = sum(losses.values())
    p_rx_dbm = sensitivity_dbm(rate_gbps)
    p_laser_mw = 10.0 ** ((p_rx_dbm + total_db) / 10.0)
    lz = SOURCES["laser_dfb" if laser == "dfb" else "laser_comb"]["value"]
    p_laser_elec_mw = p_laser_mw / lz["wpe"]
    parts = {"laser": p_laser_elec_mw / rate_gbps}  # mW / (Gb/s) = pJ/b
    if modulator == "ring":
        heater_mw = _heater_mw_per_pi() * 2.0 * ASSUMPTIONS["heater_mean_offset_fsr"]["value"]
        parts["ring_heater"] = heater_mw / rate_gbps
    if engine_pj_per_bit is not None:
        parts["engine_measured"] = engine_pj_per_bit
    else:
        parts["modulator_and_driver"] = (SOURCES["ring_modulator_fj_per_bit"]["value"] * 1e-3 if modulator == "ring"
                                         else SOURCES["mzm_driver_pj_per_bit"]["value"])
        parts["tia"] = SOURCES["tia_power_112g_w"]["value"] * 1e3 / 112.0
        if choice("optics"):
            parts.update(CLOCK_AND_DIGITAL_PJ)
    hop = 1.1  # gangasani2025_lssc, <1.1 pJ/b per XSR link (bound)
    parts["host_xsr_hops"] = ASSUMPTIONS["host_hops"]["value"] * hop
    out = {"rate_gbps": rate_gbps, "modulator": modulator, "laser": laser, "sensitivity_dbm": p_rx_dbm,
           "losses_db": losses, "total_loss_db": total_db, "laser_optical_mw": p_laser_mw,
           "laser_electrical_mw": p_laser_elec_mw, "parts_pj_per_bit": parts, "total_pj_per_bit": sum(parts.values())}
    if laser == "comb":
        lz = SOURCES["laser_comb"]["value"]
        out["comb_lines_supported"] = int(lz["usable_mw"] // p_laser_mw)
    return out


def engines() -> List[Dict[str, object]]:
    """Measured optical engines from the sourced set (laser not stated in their abstracts)."""
    rows = {r["id"]: r for r in sl.load_rows()}
    return [{"id": i, "pj_per_bit": sl.energy_pj_per_bit(rows[i]), "rate_gbps": rows[i]["rate_gbps"]}
            for i in ("li2025_oe", "liu2025_vlsi", "qi2025_jssc")]


ASSUMPTIONS["engine_serdes_loss_db"] = {
    "value": 3.0, "range": [0.0, 6.0],
    "why": "loss of the optical engine's own electrical channel, not stated by any engine paper (XSR class)"}


def engine_from_parts(rate_gbps: float, modulator: str, loss_db: Optional[float] = None) -> Dict[str, object]:
    """Optical engine (no laser) assembled from sourced device terms plus the engine's electrical SerDes per lane,
    priced with the primary SerDes model (two-constant fit, data/serdes/loss_energy_fit.json) at loss_db."""
    _check(rate_gbps, modulator)
    l = ASSUMPTIONS["engine_serdes_loss_db"]["value"] if loss_db is None else loss_db
    parts: Dict[str, float] = {}
    if modulator == "ring":
        parts["ring_modulator"] = SOURCES["ring_modulator_fj_per_bit"]["value"] * 1e-3
        parts["ring_heater"] = _heater_mw_per_pi() * 2.0 * ASSUMPTIONS["heater_mean_offset_fsr"]["value"] / rate_gbps
    else:
        parts["mzm_and_driver"] = SOURCES["mzm_driver_pj_per_bit"]["value"]
    parts["tia"] = SOURCES["tia_power_112g_w"]["value"] * 1e3 / 112.0
    parts["engine_serdes_fit"] = sl.predict(l)
    return {"rate_gbps": rate_gbps, "modulator": modulator, "serdes_loss_db": l, "parts_pj_per_bit": parts,
            "total_pj_per_bit": sum(parts.values())}
