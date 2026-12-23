"""Optical link: the engine's budget (vlsr.optical_link), a microring from its measured spectrum, and published engines beside it."""
from __future__ import annotations

import cmath
import json
import math

RATES = (100, 112, 200, 224)

# Y. Yuan et al., "A 5 x 200 Gbps microring modulator silicon chip empowered by two-segment Z-shape junctions", Nature Communications 15 (2024),
# https://doi.org/10.1038/s41467-024-45301-3, open access, read 2026-12-22. Each value is the sentence's own.
RING = {
    "radius_um": 12.0, "fsr_nm": 5.7, "fwhm_nm": 0.35, "extinction_db": 16.0, "q": 3700, "off_resonance_loss_db": 0.9, "heater_pm_per_mw": 73.0, "heater_mw_per_pi": 39.0,
    "shift_pm_per_v": 11.0 + 16.3, "swing_v": 1.6, "bias_nm": 0.1, "bias_loss_db": 6.0,
    "fsr_ghz": 1000.0,
}
DN_DT = 1.8e-4                  # per kelvin at 300 K and 1550 nm: J. Komma et al., Applied Physics Letters 101 (2012), https://doi.org/10.1063/1.4738989
C0 = 299792458.0

CITED = [
    {"maker": "Broadcom", "part": "Bailly 51.2T, co-packaged", "year": 2024, "pj_per_bit": 5.0 / 0.8, "stated": "5 W per 800 Gb/s", "kind": "co-packaged", "laser": True,
     "title": "Broadcom's journey to CPO at scale: performance KPIs and fiber reliability", "authors": "M. Mehta, Broadcom", "venue": "Broadcom article, 24 October 2024",
     "url": "https://www.broadcom.com/company/news/articles/ai-infrastructure/broadcom-s-journey-to-cpo-at-scale-performance-kpis-fiber-reliability",
     "sentence": "We have delivered 5W optical interconnect power consumption per 800 Gbps of traffic including the laser power."},
    {"maker": "Broadcom", "part": "pluggable module it compares with", "year": 2023, "pj_per_bit": 14.0 / 0.8, "stated": "14 W per 800 Gb/s", "kind": "pluggable", "laser": True,
     "title": "TH5 51.2T Bailly CPO (Co-Packaged Optics)", "authors": "Broadcom Optical Systems Division", "venue": "Broadcom slides, March 2023, slide 8", "url": "https://docs.broadcom.com/doc/th5-51.2t-bailly-cpo",
     "sentence": "Current Pluggables ... 14W/800G"},
    {"maker": "Ayar Labs", "part": "TeraPHY, 25 Gb/s ring engine", "year": 2020, "pj_per_bit": 4.91, "stated": "4.9 pJ/bit", "kind": "co-packaged", "laser": False,
     "title": "TeraPHY: An O-band WDM Electro-optic Platform for Low Power, Terabit/s Optical I/O", "authors": "C. Sun, D. Jeong, M. Zhang et al.", "venue": "IEEE Symposium on VLSI Technology 2020, figure 2g",
     "url": "https://doi.org/10.1109/VLSITECHNOLOGY18217.2020.9265012", "sentence": "Fig. 2g shows a breakdown of the 4.9pJ/bit energy efficiency."},
]
TERAPHY_PARTS = {"Clock generation (PLL)": 2.21, "Receiver, analog": 1.37, "Receiver, digital": 0.75, "Transmitter, digital": 0.34, "Transmitter, analog": 0.24}

# B. Buscaino et al., "External vs. Integrated Light Sources for Intra-Data Center Co-Packaged Optical Interfaces", J. Lightwave Technology 39 (2021) 1984,
# Table VII, 4-PAM column: a design study for a 51.2 Tb/s co-packaged switch at 100 Gb/s per lane, not a measurement. One laser feeds two lanes.
STANFORD = {"laser_dbm": 17.8, "split_db": 3.1, "crossing_db": 0.2, "losses_db": [1, 1, 2, 3, 2.6, 3, 1, 3, 1, 3], "received_dbm": -6.1, "sensitivity_dbm": -14.5, "margin_db": 8.4, "rate_gbps": 100,
            "source": "B. Buscaino, E. Chen, J. W. Stewart, T. Pham, J. M. Kahn, IEEE/OSA J. Lightwave Technology 39 (7), 2021, Table VII. https://ee.stanford.edu/~jmk/pubs/ext.vs.integ.light.sources.jlt.4-21.pdf"}
# K. Umeta et al., IEEE CPMT Symposium Japan 2023, https://doi.org/10.1109/ICSJ59341.2023.10339634: "record fiber-coupled optical power of 22 dBm per channel ... power consumption and a PCE are 10.3 W and 12.3%".
LASER_MODULE = {"fibre_dbm": 22.0, "power_w": 10.3, "efficiency": 0.123, "source": "K. Umeta, T. Sawamura, K. Nagai et al., IEEE CPMT Symposium Japan 2023. https://doi.org/10.1109/ICSJ59341.2023.10339634"}


def ring_coefficients(extinction_db=RING["extinction_db"], fsr=RING["fsr_nm"], fwhm=RING["fwhm_nm"]):
    """Field kept per round trip (a) and field passed by the coupler (r) of an all-pass ring, from its measured dip.
    The dip's floor is ((a - r) / (1 - a r))^2 and its width is FSR (1 - a r) / (pi sqrt(a r)).
    Swapping a and r gives the same power curve, so the dip alone does not say which is larger; a > r is taken here."""
    k = math.pi * fwhm / fsr
    x = (-k + math.sqrt(k * k + 4)) / 2                                        # x = sqrt(a r)
    ar, floor = x * x, 10 ** (-extinction_db / 20)
    d = floor * (1 - ar)                                                       # a - r
    a = (d + math.sqrt(d * d + 4 * ar)) / 2
    return a, ar / a


def ring_through(detune_nm, a, r, fsr=RING["fsr_nm"]):
    """Power passed by an all-pass ring: W. Bogaerts et al., Laser & Photonics Reviews 6 (2012) 47, equation 2."""
    c = math.cos(2 * math.pi * detune_nm / fsr)
    return (a * a - 2 * r * a * c + r * r) / (1 - 2 * a * r * c + (r * a) ** 2)


def ring_by_round_trips(detune_nm, a, r, trips=4000, fsr=RING["fsr_nm"]):
    """The same from first principles: add the light that leaves after each trip round the ring."""
    phase = a * cmath.exp(2j * math.pi * detune_nm / fsr)
    out, inside = complex(r), 1j * math.sqrt(1 - r * r)
    for _ in range(trips):
        inside *= phase
        out += 1j * math.sqrt(1 - r * r) * inside
        inside *= r
    return abs(out) ** 2


def data():
    from vlsr import optical_link as ol
    from vlsr._resources import resource_path

    budgets = {f"{m}/{l}/{r}": ol.link(r, m, l) for m in ol.MODULATORS for l in ol.LASERS for r in RATES}
    a, r = ring_coefficients()
    lam = math.sqrt(RING["fsr_nm"] * 1e-9 * C0 / (RING["fsr_ghz"] * 1e9))
    length = 2 * math.pi * RING["radius_um"] * 1e-6
    ng = lam ** 2 / (RING["fsr_nm"] * 1e-9 * length)
    seen = json.loads(resource_path("data", "serdes", "optical_validation.json").read_text())["rows"]
    lz = ol.SOURCES["laser_dfb"]["value"]
    return {
        "optics": budgets, "fiber_db_per_m": ol.ASSUMPTIONS["fiber_db_per_km"]["value"] / 1000, "assumed": {k: ol.ASSUMPTIONS[k]["value"] for k in ("ring_insertion_db", "margin_db", "connectors")},
        "ring": {**RING, "a": a, "r": r, "wavelength_nm": lam * 1e9, "group_index": ng, "drift_nm_per_k": lam * 1e9 * DN_DT / ng, "source": "Y. Yuan, Y. Peng, W. V. Sorin et al., Nature Communications 15 (2024). https://doi.org/10.1038/s41467-024-45301-3"},
        "engine_heater_mw_per_pi": ol.SOURCES["ring_heater_mw_per_pi"]["value"],
        "published": [{"id": x["id"], "doi": x["doi"], "pj_per_bit": x["published_pj_per_bit"], "ours": x["predicted_pj_per_bit"], "share": x["predicted_pj_per_bit"] / x["published_pj_per_bit"], "missing": x["missing_terms"], "scope": x["scope"]} for x in seen],
        "cited": CITED, "teraphy": TERAPHY_PARTS, "stanford": STANFORD, "laser_module": {**LASER_MODULE, "ours": lz["wpe"] * lz["fiber_coupling"]},
        "sources": {k: f"{v['authors'][0]} et al., {v['title']}, {v['venue']} {v['year']}. {v['url']}" for k, v in ol.SOURCES.items()},
    }
