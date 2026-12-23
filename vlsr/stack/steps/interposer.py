"""Wires in the package: the engine's own lane on each package technology, solved as three coupled lossy lines.

The engine (silicon.links) sizes a driver for each wire and closes timing with an Elmore delay. Here the same wire, with the
same driver, pads and ESD cells, is solved exactly: the victim and its two neighbours are lines with series resistance and
inductance and shunt capacitance. By symmetry the pair of neighbours acts as one line, so the set splits into two independent
modes, each with a closed form in frequency. The time response is the inverse Fourier transform of that closed form.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

KEYS = ("derived", "si_interposer", "si_interposer_hbm", "rdl_interposer", "si_bridge", "organic_c4")
LENGTHS = {"organic_c4": (2, 4, 8, 15)}
RATES = (4, 8, 12, 16, 32)
ENGINE_LINK = {"clock_ghz": 8, "rdl_resistivity_ohm_m": 1.678e-08, "esd": {"model": "cdm", "target_v": 30, "cdm_die": "small"}}  # the reference design's HBM route
C0 = 299792458.0
MU0 = 4e-7 * math.pi
DT, N = 1e-12, 16384            # 1 ps over 16.4 ns: the line is driven high for the first half and low for the second
KEEP, STEP = 2500, 5            # the page gets 2.5 ns at 5 ps

HBM_SIGNALS = 2048              # data lanes of one HBM4 stack (JESD270-4), as in data/packaging/hbm_route.json


def solve(p, length_mm, neighbours=True, skin=True, r_drv=None, edge_ps=None, freq=False):
    """Far-end response of the victim to its own step, and to a step on both neighbours together. Volts per volt."""
    f = np.fft.rfftfreq(N, DT)
    w = 2 * np.pi * f
    x = length_mm * 1e-3
    r0 = p["r_ohm_per_mm"] * 1e3
    per = 2 * (p["width_um"] + p["thickness_um"]) * 1e-6
    rs = math.sqrt(math.pi * MU0 * p["rho_ohm_m"]) / per if skin else 0.0        # surface resistance per root hertz and metre
    ct, cc = p["c_ff_per_mm"] * 1e-12, p["c_ff_per_mm"] * p["coupling"] * 1e-12  # F/m: total with quiet neighbours, and the coupled part
    near, far = (p["c_pad_ff"] + p["c_esd_ff"] + p["c_drv_ff"]) * 1e-15, (p["c_pad_ff"] + p["c_esd_ff"] + p["c_rx_ff"]) * 1e-15
    rd = p["r_drv_ohm"] if r_drv is None else r_drv
    out = []
    for c in ((ct - cc / math.sqrt(2), ct + cc / math.sqrt(2)) if neighbours else (ct, ct)):
        l = p["eps_r"] / C0 ** 2 / c                                             # one dielectric around the wires: L C = eps_r / c0^2
        z = np.sqrt(r0 ** 2 + 2j * rs ** 2 * f) + 1j * w * l                     # resistance at low, skin effect at high frequency
        y = 1j * w * c
        y[0] = 1e-15
        g, zc = np.sqrt(z * y) * x, np.sqrt(z / y)
        ch, sh = np.cosh(g), np.sinh(g)
        yn, yf = 1j * w * near, 1j * w * far
        out.append(1 / ((1 + rd * yn) * (ch + zc * sh * yf) + rd * (sh / zc + ch * yf)))
    own, cross = (out[0] + out[1]) / 2, (out[0] - out[1]) / math.sqrt(2)         # cross: both neighbours step together
    if freq:
        return f, own, cross
    t = np.arange(N) * DT * 1e12
    e = p["edge_ps"] if edge_ps is None else edge_ps
    src = np.clip(t / e, 0, 1) - np.clip((t - N / 2) / e, 0, 1)
    s = np.fft.rfft(src)
    return t, np.fft.irfft(s * own, N), np.fft.irfft(s * cross, N)


def crossing(t, v, level=.5):
    k = int(np.argmax(v >= level))
    return float(t[k - 1] + (level - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1]))


def eye(own, both, rate_gbps, dt_ps=1.0):
    """Worst-case eye height and width as shares of the swing and of a bit, by peak distortion analysis: every past and future
    bit, and every bit on both neighbours, takes its worst value at once."""
    ui = 1000 / rate_gbps / dt_ps
    n = len(own) // 2
    t = np.arange(n)
    at = lambda v, k: np.interp(k, t, v[:n], left=0.0)
    phase = np.arange(0, ui, ui / 200)
    bits = int(n // ui) - 1
    k = phase[:, None] + ui * np.arange(bits)
    pulse, noise = at(own, k) - at(own, k - ui), at(both, k) - at(both, k - ui)
    # both neighbours carry their own data, so each contributes half of `both`; the two worst cases add to all of it
    main = pulse.argmax(1)
    total = np.abs(pulse).sum(1)
    h = pulse[np.arange(len(phase)), main]
    quiet, full = 2 * h - total, 2 * h - total - np.abs(noise).sum(1)
    best = int(full.argmax())
    return {"height": round(float(full[best]), 4), "height_quiet": round(float(quiet.max()), 4), "width_ui": round(float((full > 0).mean()), 3),
            "delay_ps": round(float((phase[best] + ui * main[best]) * dt_ps), 1), "phase_ui": round(float(phase[best] / ui), 3)}


def engine_lane(key, length_mm):
    """The lane silicon.links builds for this technology: the numbers the engine prices and times."""
    from silicon.links import characterize_link_detailed
    from silicon.tech import load_tech
    from vlsr import package_technology as pt
    with pt.active(None if key == "derived" else key):
        tech = load_tech("45nm")
        ip = tech.interposer
        link, d = characterize_link_detailed("step", tech, "interposer_25d", length_mm=length_mm, bump_pitch_um=ip.bump_pitch_um, **ENGINE_LINK)
        cap = d.passive_channel.elems[0][1] - d.c_esd_ff
        fo4 = tech.fo4_at(d.vdd)
        flop = (tech.timing.t_cq_fo4 + tech.timing.t_setup_fo4) * fo4
        unit = tech.units
        k = d.repeater_size
        wire = next(e for e in d.passive_channel.elems if e[0] == "RC")
        return {
            "vdd": d.vdd, "driver": k, "r_drv_ohm": tech.r_unit_at(d.vdd) / k, "c_drv_ff": unit.gamma * k * unit.c_in_ff, "c_rx_ff": unit.c_in_ff, "edge_ps": fo4,
            "c_pad_ff": cap, "c_esd_ff": d.c_esd_ff, "r_ohm_per_mm": wire[1] / length_mm, "c_ff_per_mm": (wire[2] + wire[3]) / length_mm, "coupling": wire[3] / (wire[2] + wire[3]),
            "width_um": ip.rdl["width_um"], "thickness_um": ip.rdl["thickness_um"], "height_um": ip.rdl["height_um"],
            "eps_r": 3.9 if ip.rdl["dielectric"] == "SiO2" else float(ip.rdl["dielectric"]), "rho_ohm_m": ENGINE_LINK["rdl_resistivity_ohm_m"],
            "delay_ps": d.delay_ps, "guard_ps": d.delay_ps * d.guard_frac, "flop_ps": flop, "rate_gbps": d.link_rate_gbps, "energy_pj": link.energy_pj_per_bit,
            "energy_parts_pj": {"wire and pads": d.e_wire_pj, "driver": d.e_driver_pj, "receiver": d.e_receiver_pj + d.e_leak_pj},
        }


def far_delay_ps(p, length_mm, miller):
    """Elmore delay times ln 2 of the last driver and the wire with a chosen Miller factor: the engine's formula for this part."""
    c = p["c_ff_per_mm"] * length_mm * (1 - p["coupling"] + miller * p["coupling"])
    r, end = p["r_ohm_per_mm"] * length_mm, p["c_pad_ff"] + p["c_esd_ff"] + p["c_rx_ff"]
    return math.log(2) * 1e-3 * (p["r_drv_ohm"] * (p["c_drv_ff"] + p["c_pad_ff"] + p["c_esd_ff"] + c + end) + r * (c / 2 + end))


@lru_cache(maxsize=1)
def lanes():
    from silicon.tech import load_tech
    from vlsr import package_technology as pt
    from vlsr.design_attachments import edge_signals_per_mm
    out = {}
    for key in KEYS:
        with pt.active(None if key == "derived" else key):
            ip = load_tech("45nm").interposer
            wires, detail = edge_signals_per_mm("45nm", "step", bump_pitch_um=ip.bump_pitch_um)
        row = {
            "edge": {"wires_per_mm": wires, "binding": detail["binding"], "bumps_per_mm": detail["signal_bumps_per_mm"], "tracks_per_mm": detail["rdl_tracks_per_mm"],
                     "signal_share": detail["signal_bump_fraction"], "bump_pitch_um": ip.bump_pitch_um, "field_mm": ip.shoreline_depth_um / 1000, "layers": ip.rdl_layers,
                     "trace_pitch_um": ip.trace_pitch_um, "hbm_edge_mm": HBM_SIGNALS / wires},
            "lengths": {},
        }
        for mm in LENGTHS.get(key, (1, 2, 4, 6, 8)):
            p = engine_lane(key, mm)
            t, own, both = solve(p, mm)
            f, h, _ = solve(p, mm, freq=True)
            row["lengths"][str(mm)] = {
                **p, "eyes": {str(r): eye(own, both, r) for r in RATES},
                "own": [round(float(v), 4) for v in own[:KEEP:STEP]], "both": [round(float(v), 4) for v in both[:KEEP:STEP]],
                "delays_ps": {name: {"solved": crossing(t, own + k * both) - p["edge_ps"] / 2, "elmore": far_delay_ps(p, mm, m)} for name, k, m in (("same", 1, 0), ("quiet", 0, 1), ("opposite", -1, 2))},
                "z0_ohm": math.sqrt(p["eps_r"]) / C0 / (p["c_ff_per_mm"] * 1e-12), "l_nh_per_mm": p["eps_r"] / C0 ** 2 / (p["c_ff_per_mm"] * 1e-12) * 1e6,
            }
        out[key] = row
    return out


def line_loss_db_per_mm(p, f_hz):
    """Attenuation of the bare line, matched at both ends."""
    rs = math.sqrt(math.pi * MU0 * p["rho_ohm_m"]) / (2 * (p["width_um"] + p["thickness_um"]) * 1e-6)
    c = p["c_ff_per_mm"] * 1e-12
    z = np.sqrt((p["r_ohm_per_mm"] * 1e3) ** 2 + 2j * rs ** 2 * f_hz) + 2j * np.pi * f_hz * p["eps_r"] / C0 ** 2 / c
    return float(np.real(np.sqrt(z * 2j * np.pi * f_hz * c))) * 8.685889638 / 1000


# A bare lane is a driver, a wire and a receiver. A PHY adds clocking, serialisers, training, spare lanes and a link layer.
PHYS = [
    {"maker": "Cadence", "part": "UCIe on CoWoS, 3 nm", "year": 2026, "gbps": 16, "pj_per_bit": 0.29, "tbps_per_mm": 5.27, "compare": "si_interposer", "title": "A 0.29 pJ/b 5.27 Tb/s/mm UCIe Advanced Package Link With 2.5-D CoWoS Interposer and a 0.52 pJ/b 0.448 Tb/s/mm UCIe Standard Package Link With Organic Substrate in 3 nm FinFET",
     "authors": "D. Turker Melek, J. Vandersand, R. Navin Kumar et al.", "venue": "IEEE JSSC 2026", "url": "https://doi.org/10.1109/JSSC.2026.3651425", "sentence": "exhibit 0.29 pJ/bit power efficiency with 5.27Tb/s/mm bandwidth density"},
    {"maker": "Cadence", "part": "UCIe on organic substrate, 3 nm", "year": 2026, "gbps": 16, "pj_per_bit": 0.52, "tbps_per_mm": 0.448, "compare": "organic_c4", "title": "the same paper", "authors": "D. Turker Melek et al.", "venue": "IEEE JSSC 2026",
     "url": "https://doi.org/10.1109/JSSC.2026.3651425", "sentence": "yields a 0.448Tb/s/mm beachfront bandwidth density while only consuming 0.52 pJ/bit"},
    {"maker": "Gu et al.", "part": "chiplet I/O on CoWoS, 3 nm", "year": 2025, "gbps": 32, "pj_per_bit": 0.36, "tbps_per_mm": 3.84, "compare": "si_interposer", "title": "A 32 Gb/s 0.36 pJ/bit 3 nm Chiplet IO Using 2.5-D CoWoS Package With Real-Time and Per-Lane CDR and Bathtub Monitoring",
     "authors": "J. Gu, J. Ma, A. A. Chowdhury et al.", "venue": "IEEE JSSC 2025", "url": "https://doi.org/10.1109/JSSC.2025.3545483", "sentence": "the physical layer (PHY) achieves a density of 3.84 Tb/s/mm and operates with a power consumption of 0.36 pJ/bit"},
    {"maker": "Intel", "part": "AIB on EMIB", "year": 2018, "gbps": 2, "pj_per_bit": 0.85, "tbps_per_mm": 0.256, "compare": "si_bridge", "title": "Accelerating Innovation Through A Standard Chiplet Interface: The Advanced Interface Bus (AIB)", "authors": "D. Kehlet",
     "venue": "Intel white paper 2018, Table 2 (quote kept in data/packaging/technologies.json)", "url": "https://www.intel.com/content/dam/www/public/us/en/documents/white-papers/accelerating-innovation-through-aib-whitepaper.pdf", "sentence": "Energy/bit 0.85 picojoule"},
]
# Published channel measurements this line model is compared with (tests/test_stack_links.py).
CHANNELS = {
    "cowos_r": {"db_per_mm": 0.38, "at_ghz": 4.6, "source": "S.-F. Yang et al., Signal Integrity Designs at Organic Interposer CoWoS-R for HBM3-9.2Gbps, IEEE ECTC 2024. https://doi.org/10.1109/ECTC51529.2024.00176",
                "sentence": "this interconnects' insertion loss can be suppressed to 0.38dB/mm, and near-end crosstalk to -37.6dB at 4.6GHz"},
    "hbm_edge": {"signals": 192, "um": 380, "source": "Ilamparidhi I. et al. (Alphawave Semi), Innovative Interposer Solutions for HBM3/4: A Path to 12.8Gbps, DesignCon 2025",
                 "sentence": "resulting in 192 signals (8 x 24) within a 380 um width"},
}


def find(tree, key):
    """The first number under `key` in a nested mapping."""
    if isinstance(tree, dict):
        if isinstance(tree.get(key), (int, float)):
            return tree[key]
        return next((v for v in (find(x, key) for x in tree.values()) if v is not None), None)
    return None


def data():
    import json

    from vlsr._resources import resource_path
    from vlsr.fabric import catalog
    delay = json.loads(resource_path("data", "derivations", "link_coupling.json").read_text())
    rdl = lanes()["rdl_interposer"]["lengths"]["4"]
    return {"lanes": lanes(), "edge_share": find(catalog(), "edge_fraction"), "phys": PHYS, "channels": {**CHANNELS, "ours_cowos_r_db_per_mm": line_loss_db_per_mm(rdl, 4.6e9)},
            "miller": {"energy": delay["evaluator"]["by_class_fmt_topology"]["weight"]["int8"]["line"], "delay": delay["delay"]["weight"]["int8"]["line"]}}
