"""The circuit verbs against measured silicon. Predictions: docs/predictions/ideas_circuits.md, written first. Results: docs/results/ideas_circuits.md.

    python repro/ideas_circuits/against_silicon.py [OUT.json]          about 20 seconds; no network

Every published number carries where it was read. No constant here was chosen by looking at the number it is compared with; inputs a paper does not give are marked and spanned.
"""
import json
import math
import sys
from pathlib import Path

from vlsr.ideas.circuits import VTL, by_pitch, installed, tail
from vlsr.ideas.characterize import from_points
from vlsr.ideas.links import Driver, Line, Receiver, devices, fastest, inverter, repeated, serializer, solve

ROWS = []


def row(case, what, predicted, published, source, low=None, high=None, note=""):
    ROWS.append({"case": case, "what": what, "predicted": predicted, "low": low, "high": high, "published": published, "off": predicted / published - 1 if published else None, "source": source, "note": note})


KAUL = "Kaul et al., ISSCC 2012, 10.3 (text)"
FPMAX = "FPMax, arXiv 1606.07852, Table I"
MENSINK = "Mensink et al., JSSC 45(2), 2010"
QAZI = "Qazi et al., JSSC 46(1), 2011 (abstract)"


def multiply_adds():
    """S1, S2: our routed FP32 multiply-add moved to 32 and 28 nm by gate pitch, metal pitch and supply."""
    lane = installed("nw45_vlsr_realistic")["lane"]
    # The multiply-add alone: a third of the lane's cells and a quarter of its clock energy (docs/results/one_corner.md). Zero-delay activity leaves glitches out; SPICE keeps 1.56 times for BF16.
    clock, still = lane["idle_pj"] / 4, lane["energy_pj"]["fma"]
    ours = lane.but("our FP32 multiply-add", source="routed, NanGate45", energy_pj=still * 1.56 + clock, idle_pj=None, area_um2=lane["area_um2"] / 3)
    for case, node, gate, metal, volts, pj, area, source in (("S1", 32, 112.5, 112.5, 1.05, (56 - 0.44) / 1.45, 45000 / 1.12, KAUL), ("S2", 28, 113.4, 90.0, 0.9, (17 - 1.6) / 0.91, 8100, FPMAX)):
        moved = by_pitch(ours, node=node, library=f"silicon {node} nm", gate_nm=gate, metal_nm=metal, volts=volts)
        without = moved["energy_pj"] * (still + clock) / (still * 1.56 + clock)
        row(case, f"FP32 multiply-add, {node} nm, pJ without leakage", moved["energy_pj"], pj, source, without, moved["energy_pj"], "low end: no glitches")
        row(case, f"the same, area um2", moved["area_um2"], area, source, note="ours is three registers at 3.1 ns; theirs three cycles at 0.69 ns, or four at 1.1")


def supplies():
    """S3 to S5: a circuit against its supply, with the law of our own transistors and nothing fitted; then with two points fitted and the rest held out."""
    points = [dict(volts=1.05, ghz=1.45, watts=0.056, leak_w=0.00044), dict(volts=1.2, ghz=1.8, watts=0.096), dict(volts=0.325, ghz=0.003125, pj=None), dict(volts=0.3, ghz=0.00175, watts=11e-6)]
    f0, v0 = 1.45, 1.05
    for p in points[1:]:
        row("S3", f"32 nm FMA, GHz at {p['volts']} V from 1.05 V, our 45 nm law", f0 / VTL.delay(p["volts"], v0), p["ghz"], KAUL)
    from vlsr.ideas.circuits import fit_law
    held = fit_law([(1.2, 1 / 1.8), (1.05, 1 / 1.45), (0.325, 1 / 0.003125)], source="three measured points")
    row("S3", "the same at 0.3 V, law fitted to the other three points", f0 / held.delay(0.3, v0), 0.00175, KAUL, note=f"vt {held.vt:.3f}, a {held.a:.2f}")
    e0 = 55.56 / 1.45
    row("S3", "32 nm FMA, pJ at 1.2 V, V^2", e0 * (1.2 / 1.05) ** 2, 96 / 1.8, KAUL, note="published includes leakage, not stated at 1.2 V")
    row("S3", "32 nm FMA, pJ at 0.3 V, V^2 and our leakage law", e0 * (0.3 / 1.05) ** 2 + 0.44 * VTL.leakage(0.3, 1.05) / 0.00175, 11e-3 / 0.00175, KAUL)
    # The slowest of the cells sets an access. The read transistor's size is not published: 0.1 to 0.2 um wide, 40 nm long.
    cells = 512 * 1024
    cases = {w: VTL.worst_of(cells, 3.5 / math.sqrt(w * 0.04)).delay(0.57, 1.2) for w in (0.1, 0.2)}
    typical = VTL.delay(0.57, 1.2)
    row("S4", "45 nm SOI SRAM, access at 0.57 V over 1.2 V, slowest cell", math.sqrt(cases[0.1] * cases[0.2]), 3.4 / 0.4, QAZI, cases[0.2], cases[0.1], "span: read transistor 0.2 to 0.1 um wide")
    row("S4", "the same, typical cell", typical, 3.4 / 0.4, QAZI)
    row("S5", "40 nm SRAM, energy at 0.81 V over 1.21 V", (0.81 / 1.21) ** 2, 11.84 / 25.03, "TCAS-I 2026, 10.1109/tcsi.2025.3649044 (abstract)")


def macro():
    """S13, added after the predictions: 256 kb of our OpenRAM macros, eight of them and their H-tree, against a 40 nm chip of that size, both at 1.21 V."""
    from vlsr.presets import tile_derivations as td
    d, source = td.sram(True, capacity_bytes=32768, port_bits_per_cycle=64), "TCAS-I 2026, 10.1109/tcsi.2025.3649044 (abstract)"
    row("S13", "256 kb SRAM, access ns at 1.21 V", d["fields"]["latency_ns"] * VTL.delay(1.21, 1.0), 0.523, source)
    pj = (d["macro_pj_per_bit"]["read"] + d["htree"]["distribution_pj_per_bit"]) * 1.21 ** 2
    row("S13", "the same, pJ an access of 64 bits", 64 * pj, 25.03, source, 32 * pj, 128 * pj, "the abstract gives no word width: span is 32 to 128 bits")


def mensink():
    """S6: 90 nm, 10 mm, everything as the paper states it: 0.20 kohm/mm, 0.28 pF/mm, 100 ohm driver, 10 fF load, 1.2 V; 311 fF in series behind 233 ohm."""
    pair, load = Line(10, 200, 280), Receiver(10)
    hard, cap = Driver(100, 1.2), Driver(233, 1.2, series_ff=311)
    one_percent = lambda d, dfe=0: fastest(pair, d, Receiver(10, needs_mv=0.01 * 2400), wires=2, dfe=dfe)
    row("S6", "Gb/s at a 1% eye, driven hard", one_percent(hard), 0.5, f"{MENSINK}, Fig. 4 (their calculation)")
    row("S6", "Gb/s at a 1% eye, through the capacitor", one_percent(cap), 1.25, f"{MENSINK}, Fig. 8 (their calculation)")
    best = fastest(pair, cap, Receiver(10, needs_mv=11), wires=2)
    sure = fastest(pair, cap, Receiver(10, needs_mv=33), wires=2)
    row("S6", "Gb/s without DFE, one sigma of offset (11 mV)", best, 1.35, f"{MENSINK}, section VI: the best of 20 samples")
    row("S6", "Gb/s without DFE, three sigma (33 mV)", sure, 1.0, f"{MENSINK}, section VI: every sample")
    for gbps, still, moving in ((0.25, 0.150, 0.405), (0.5, 0.135, 0.375), (1.0, 0.125, 0.340), (1.25, 0.120, 0.325), (2.0, 0.110, 0.280)):
        seen = solve(pair, cap, load, gbps, wires=2)
        row("S6", f"pJ a bit of random data over still data at {gbps} Gb/s", 0.5 * seen.toggle_pj, moving - still, f"{MENSINK}, Fig. 16, read to 0.005")


def pulses():
    """S7: 45 nm SOI, 10 mm, a repeater each mm, one low-swing pulse for a 1 and nothing for a 0. 0.6 um a wire (4.1 Gb/s over 6.83 Gb/s/um)."""
    c = 1e3 * 0.157                                    # our field solution of a 45 nm line as wide as its space: 157 to 173 fF/mm on four layers; the paper gives no C
    seen = {swing: solve(Line(1, 400, c), Driver(300, swing, supply=0.8), Receiver(5), 8.2, bits=[b for x in _random(128) for b in (x, 0)]) for swing in (0.25, 0.35, 0.45)}
    ones = 0.5
    per_bit = {s: v.toggle_pj * 2 * ones for s, v in seen.items()}                      # a pulse is two transitions
    gates = 47.9 / 0.8 * 0.5 * 2 * ones * (1.7591386 + 1.5589) * 0.64e-3 * 0.25         # 47.9 um2 of repeater, a quarter of its gates switching: not published
    row("S7", "fJ a bit a mm, wire and repeater", 1e3 * (per_bit[0.35] + gates), 40.4, "Park et al., DATE 2013, Table I and section IV", 1e3 * per_bit[0.25], 1e3 * (per_bit[0.45] + gates),
        "swing not published: 0.25 to 0.45 V")


def _random(n):
    import numpy as np
    return [int(b) for b in np.random.default_rng(3).integers(0, 2, n)]


def recycled():
    """S8: 16 nm, two repeated links stacked between the rails: each wire swings half the supply, and each unit of charge serves two wires."""
    from dataclasses import replace
    d = replace(devices(), volts=0.4, name="16 nm at half supply", in_ff=0.9, own_ff=0.8, ohm=9000)        # size-1 gate and its resistance at 0.4 V: placeholders, they set 0.3 of the wire's load
    out = {}
    for supply_v, c in ((0.8, 180), (0.95, 198), (0.7, 160)):
        dd = replace(d, volts=supply_v / 2)
        r = repeated(Line(1, 400, c), dd, size=30, every_mm=0.25, neighbours="quiet")
        out[supply_v] = 1e3 * 0.5 * r["toggle_pj"]
    row("S8", "fJ a bit a mm, random data, 0.8 V", out[0.8], None, "Wilson et al., ISSCC 2016 (abstract): 6.5 to 23.3 over supply and activity", out[0.7], out[0.95], "inside the published range; supply and wire are not in the abstract")


def in_package():
    """S9: 16 nm, InFO, 0.3 V unterminated, 0.55 mm of trace at 10 um pitch."""
    c = {"low": 80, "mid": 120, "high": 160}             # fF/mm of a 5 um line over a plane in polymer: not published
    pad = {"low": 50, "mid": 100, "high": 200}           # bump, probe pad and ESD at each end: not published
    seen = {k: solve(Line(0.55, 10, c[k], coupling=0.3, eps_r=3.2, near_ff=pad[k], far_ff=pad[k]), Driver(50, 0.3), Receiver(5), 2.8) for k in c}
    source = "Lin et al., Hot Chips 28 (2016), slides 26 to 28"
    row("S9", "eye, mV of 300", seen["mid"].eye_mv, 225, source, seen["high"].eye_mv, seen["low"].eye_mv, "no supply noise, jitter or offset in ours")
    row("S9", "line energy, fJ a bit", 1e3 * seen["mid"].random_pj, 62, source, 1e3 * seen["low"].random_pj, 1e3 * seen["high"].random_pj, "theirs is the whole 0.8 V/0.3 V I/O cell")


def bonds():
    """S10: 12 nm, face to face, 5.76 um."""
    from silicon.links import characterize_link_detailed
    from silicon.tech import load_tech
    sites = 1e6 / 5.76 ** 2
    source = "Sinha et al., IEDM 2020, 10.1109/iedm13553.2020.9372120 (abstract)"
    row("S10", "TB/s a mm2: 13.5 of 33.5 million bonds carry signals, one bit a clock at 2.4 GHz", sites * 13.5 / 33.5 * 2.4e9 / 8 / 1e12, 3.4, source)
    link, _ = characterize_link_detailed("bond", load_tech("45nm_freepdk45_vtl"), "hybrid_bond_3d", pitch_um=5.76, activity=0.5, clock_ghz=2.4)
    row("S10", "fJ a bit, our 45 nm driver at 0.8 V", 1e3 * link.energy_pj_per_bit * (0.8 / 1.1) ** 2, 20, source, note="ours is driver, pads and one receiver gate; what theirs includes is not in the abstract")


def interposer():
    """S11: 45 nm SOI, 10 Gb/s a lane, up to 4 cm of silicon interposer, 8 lanes and a clock."""
    d = devices(volts=1.0)
    line = Line(40, 5.0, 150, eps_r=3.9, near_ff=200, far_ff=200)
    tx = inverter(d, 100)
    tx = Driver(50, 1.0, own_ff=tx.own_ff, gate_pj=tx.gate_pj)
    seen = solve(line, tx, Receiver(20, ohm=50), 10.0)
    fixed, toggle = serializer(d, 8, lanes_per_clock=8, clock_ff=line.ff_per_mm * line.mm)
    row("S11", "pJ a bit: 1 V driver, terminated line, serializer, forwarded clock", seen.random_pj + fixed + 0.5 * toggle, 5.3, "Dickson et al., JSSC 47(4), 2012, 10.1109/jssc.2012.2185184",
        note="no equalizer, sampler, phase rotators or bias in ours")


if __name__ == "__main__":
    for case in (multiply_adds, supplies, macro, mensink, pulses, recycled, in_package, bonds, interposer):
        case()
    for r in ROWS:
        span = f" ({r['low']:.3g} to {r['high']:.3g})" if r["low"] is not None else ""
        print(f"{r['case']:4s}{r['what'][:86]:88s}{r['predicted']:9.4g}{span:20s}" + (f"{r['published']:9.4g}  {r['off']:+7.1%}" if r["published"] else "        -        "))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(ROWS, indent=1) + "\n")
