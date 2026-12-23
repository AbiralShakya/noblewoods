"""Read and write margin of OpenRAM's FreePDK45 6T cell with assists and wider pull-downs, with threshold mismatch, in ngspice.

    python sram_assist.py CARD_DIR OUT.json [VTH]     CARD_DIR: {N,P}MOS_VTG_{nom,ss,ff}.inc of FreePDK45 1.4, or VTH, the high-threshold transistors

Read margin: largest square in the butterfly curve, bit lines at the bit-line supply, word line on. Write margin: how far the word line can be lowered below its
write level before a write with the bit line at 0 V fails, from the static write trip. Both are taken as linear in the six threshold shifts
(sigma = A_VT / sqrt(W L)), so margin over sigma is a z score. Read current: pass gate in series with pull-down, bit line at the supply.
"""
import json, math, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

CARDS = Path(sys.argv[1]).resolve(); KIND = sys.argv[3] if len(sys.argv) > 3 else "VTG"; L = 50e-9; BITS = 18 * 2**20 * 8
MIX = {"tt": ("nom", "nom"), "fs": ("ff", "ss"), "sf": ("ss", "ff"), "ss": ("ss", "ss")}      # n, p


def ngspice(lines, dc, out):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.cir"; p.write_text("\n".join(lines + [dc, ".control", "set wr_singlescale", "set wr_vecnames", "run", f"wrdata {d}/o.txt " + " ".join(out), "quit", ".endc", ".end"]))
        subprocess.run(["ngspice", "-b", str(p)], capture_output=True, text=True, timeout=90)
        t = Path(d, "o.txt").read_text().splitlines()[1:]
    a = np.array([[float(x) for x in l.split()] for l in t if l.strip()]); return a[:, 0], a[:, 1:].T


def head(mix, temp, vcell):
    n, p = MIX[mix]; return ["* cell", f".include {CARDS}/NMOS_{KIND}_{n}.inc", f".include {CARDS}/PMOS_{KIND}_{p}.inc", f".temp {temp}", f"Vc vc 0 {vcell}"]


def half(i, W, s, vbl, vwl, bl="bl"):
    pd, pu, pg = s
    return [f"Epd{i} gd{i} 0 vol='v(in)-({pd})'", f"Epu{i} gu{i} 0 vol='v(in)+({pu})'", f"Epg{i} gp{i} 0 vol='v(wl)-({pg})'",
            f"Mpd{i} o{i} gd{i} 0 0 NMOS_{KIND} W={W['pd']} L={L}", f"Mpu{i} o{i} gu{i} vc vc PMOS_{KIND} W={W['pu']} L={L}", f"Mpg{i} {bl} gp{i} o{i} 0 NMOS_{KIND} W={W['pg']} L={L}"]


def lobe(x, f, g, v):
    b = np.linspace(-v, v, 4001); x1 = np.interp(-b, x - f, x); x2 = np.interp(b, x - g, x) - b; d = x1 - x2
    return float(d[b > 0].max())


D = .02; SH = [(0, 0, 0)] + [tuple(s if j == k else 0 for j in range(3)) for k in range(3) for s in (D, -D)]


def evaluate(name, W, mix, temp, vdd, vwl, vcell, avt, nbl=0.0):
    sig = [avt * 1e-9 / math.sqrt(W[k] * L) for k in ("pd", "pu", "pg")]
    # read: both halves see the bit line at vdd
    x, c = ngspice(head(mix, temp, vcell) + ["Vin in 0 0", f"Vbl bl 0 {vdd}", f"Vwl wl 0 {vwl}"] + sum((half(i, W, s, vdd, vwl) for i, s in enumerate(SH)), []),
                   f".dc Vin 0 {vcell} {vcell / 200}", [f"v(o{i})" for i in range(7)])
    rsnm = lobe(x, c[0], c[0], vcell); var = 0
    for k in range(3):
        for side in (0, 1):
            m = [lobe(x, *((c[j], c[0]) if side == 0 else (c[0], c[j])), vcell) for j in (1 + 2 * k, 2 + 2 * k)]
            var += ((m[0] - m[1]) / (2 * D) * sig[k]) ** 2
    # write a 0 into the node held at 1: lower the word line until the half cell with its input low (pull-up on) no longer falls below the other side's trip point
    wl, o = ngspice(head(mix, temp, vcell) + ["Vin in 0 0", f"Vbl bl 0 {-nbl}", f"Vwl wl 0 0"] + sum((half(i, W, s, 0, 0) for i, s in enumerate(SH)), []),
                    f".dc Vwl 0 {vdd} {vdd / 200}", [f"v(o{i})" for i in range(7)])
    xt, t = ngspice(head(mix, temp, vcell) + ["Vin in 0 0", f"Vbl bl 0 {vdd}", f"Vwl wl 0 {vwl}"] + sum((half(i, W, s, vdd, vwl) for i, s in enumerate(SH)), []),
                    f".dc Vin 0 {vcell} {vcell / 200}", [f"v(o{i})" for i in range(7)])
    trip = [np.interp(0, xt - t[i], xt) for i in range(7)]                 # input equal to output
    need = lambda out, tr: np.interp(-tr, -o[out], wl)                     # word line at which the written node reaches the trip point
    wm = vwl - need(0, trip[0]); wv = 0
    for k in range(3):
        wv += ((need(1 + 2 * k, trip[0]) - need(2 + 2 * k, trip[0])) / (2 * D) * sig[k]) ** 2 + ((need(0, trip[1 + 2 * k]) - need(0, trip[2 + 2 * k])) / (2 * D) * sig[k]) ** 2
    _, i = ngspice(head(mix, temp, vcell) + [f"Vin in 0 {vcell}", f"Vbl bl 0 {vdd}", f"Vwl wl 0 {vwl}"] + half(0, W, SH[0], vdd, vwl), f".dc Vbl {vdd * .999} {vdd} {vdd * .001}", ["i(Vbl)"])
    q = lambda z: .5 * math.erfc(z / math.sqrt(2)); zr, zw = rsnm / math.sqrt(var), wm / math.sqrt(wv)
    return {"cell": name, "mix": mix, "temp_c": temp, "vdd": vdd, "word_line": vwl, "cell_supply": vcell, "write_bit_line": -nbl, "avt": avt, "read_mv": rsnm * 1e3, "read_z": zr, "write_mv": wm * 1e3, "write_z": zw,
            "read_ua": -float(i[0][-1]) * 1e6, "read_fails": 2 * q(zr) * BITS, "write_fails": 2 * q(zw) * BITS}


if __name__ == "__main__":
    B = {"pd": 205e-9, "pu": 90e-9, "pg": 135e-9}; W15 = {**B, "pd": 300e-9}; V = 1.0
    cells = [("as built", B, V, V), ("word line -0.1 V", B, V - .1, V), ("word line -0.15 V", B, V - .15, V), ("cell supply +0.1 V", B, V, V + .1), ("pull-down 300 nm", W15, V, V), ("pull-down 300, word line -0.05", W15, V - .05, V),
             ("as built, 1.1 V everywhere", B, None, None), ("pull-down 300, 1.1 V everywhere", W15, None, None)]
    jobs = [(n, w, m, t, V if wl else 1.1, wl or 1.1, vc or 1.1, a) for a in (3.5, 2.5) for n, w, wl, vc in cells for m, t in (("fs", 85), ("sf", 0), ("tt", 25))]
    jobs += [(n, w, m, t, V, V, V, a, .1) for n, w in (("as built, write bit line -0.1", B), ("pull-down 300, write bit line -0.1", W15)) for a in (3.5, 2.5) for m, t in (("fs", 85), ("sf", 0), ("tt", 25))]
    with ThreadPoolExecutor(2) as ex: rows = list(ex.map(lambda a: evaluate(*a), jobs))
    for r in rows: print(f"A_VT {r['avt']} {r['cell']:34s} {r['mix']} {r['temp_c']:3d} C  read {r['read_mv']:.0f} mV z {r['read_z']:.1f} ({r['read_fails']:.2g} bits)  write {r['write_mv']:.0f} mV z {r['write_z']:.1f} ({r['write_fails']:.2g})  {r['read_ua']:.1f} uA")
    Path(sys.argv[2]).write_text(json.dumps(rows, indent=1))
