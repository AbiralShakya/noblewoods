"""Which transistors does the NanGate library hold? Extracted cells in ngspice with FreePDK45 cards, against the library's own tables.

    python library_models.py LPE.spi CARD_DIR typ.lib slow.lib fast.lib OUT.json

LPE.spi: stdcells-lpe.spi of mflowgen/freepdk-45nm (NanGate cells with layout parasitics). CARD_DIR: FreePDK45 1.4 cards, {N,P}MOS_{VTL,VTG,VTH}_{nom,ss,ff}.inc.
Each cell is driven by a ramp of the library's own input slew into the library's own load, so both see the same test.
"""
import json, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

LPE, CARDS = Path(sys.argv[1]).read_text(), Path(sys.argv[2]).resolve()
LIBS = dict(zip(("typ", "slow", "fast"), (Path(p).read_text() for p in sys.argv[3:6])))
POINT = {"typ": ("nom", 1.1, 25), "slow": ("ss", .95, 125), "fast": ("ff", 1.25, 0)}
CELLS = {"INV_X1": ("A", "ZN", {}), "NAND2_X1": ("A1", "ZN", {"A2": 1}), "FA_X1": ("CI", "CO", {"A": 1, "B": 0}), "BUF_X2": ("A", "Z", {})}
LOAD = 8.0       # fF


def block(text, start):
    i = text.index("{", start); d = 0
    for j in range(i, len(text)):
        d += (text[j] == "{") - (text[j] == "}")
        if d == 0: return text[i:j + 1]


def table(lib, cell, pin, out, kind):
    c = block(lib, re.search(rf"cell\s*\({cell}\)", lib).start()); o = block(c, re.search(rf"pin\s*\({out}\)", c).start())
    best = []
    for m in re.finditer(r"timing\s*\(\)", o):
        t = block(o, m.start())
        if re.search(rf'related_pin\s*:\s*"{pin}"', t) and kind in t:
            b = block(t, t.index(kind)); num = lambda s: [float(x) for x in re.findall(r"[-0-9.e]+", s)]
            x, y = num(re.search(r"index_1\s*\((.*?)\)", b, re.S)[1]), num(re.search(r"index_2\s*\((.*?)\)", b, re.S)[1])
            z = np.array(num(re.search(r"values\s*\((.*?)\);", b, re.S)[1].replace("\\", ""))).reshape(len(x), len(y))
            best.append((x, y, z))
    x, y, z = best[0]; k = 2                     # third slew of the table
    return x[k], np.interp(LOAD, y, z[k])


def spice(cell, flavour, corner, v, temp, slew_ns):
    pin, out, tie = CELLS[cell]; sub = re.search(rf"^\.SUBCKT {cell} .*?^\.ENDS", LPE, re.S | re.M)[0].replace("_VTL", "_" + flavour)
    ports = sub.splitlines()[0].split()[2:]; node = {"VDD": "vdd", "VSS": "0", pin: "in", out: "out", **{k: ("vdd" if b else "0") for k, b in tie.items()}}
    ramp = slew_ns / .4                          # NanGate slews are 30 to 70% of the supply
    deck = f"""* {cell}
.include {CARDS}/NMOS_{flavour}_{corner}.inc
.include {CARDS}/PMOS_{flavour}_{corner}.inc
{sub}
.temp {temp}
Vdd vdd 0 {v}
Vin in 0 pulse(0 {v} 0.3n {ramp}n {ramp}n 2.5n 6n)
X1 {" ".join(node.get(p, "nc_" + p) for p in ports)} {cell}
Cl out 0 {LOAD}f
.tran 2p 5.8n
.meas tran d1 trig v(in) val={v / 2} rise=1 targ v(out) val={v / 2} {"fall" if out == "ZN" else "rise"}=1
.meas tran d2 trig v(in) val={v / 2} fall=1 targ v(out) val={v / 2} {"rise" if out == "ZN" else "fall"}=1
.end
"""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.cir"; p.write_text(deck); r = subprocess.run(["ngspice", "-b", str(p)], capture_output=True, text=True, timeout=60)
    a, b = (float(re.search(rf"^{k}\s*=\s*(\S+)", r.stdout, re.M)[1]) * 1e12 for k in ("d1", "d2"))
    return (a, b) if out == "Z" or out == "CO" else (b, a)       # output rise, output fall


rows = []
for cell, (pin, out, _) in CELLS.items():
    for lib in ("typ", "slow", "fast"):
        slew, rise = table(LIBS[lib], cell, pin, out, "cell_rise"); _, fall = table(LIBS[lib], cell, pin, out, "cell_fall")
        row = {"cell": cell, "point": lib, "library_ps": (rise + fall) / 2 * 1e3}
        for f in ("VTL", "VTG", "VTH"):
            c, v, t = POINT[lib]; s = spice(cell, f, c, v, t, slew); row[f] = sum(s) / 2
        rows.append(row)
    t = rows[-3]
    for r in rows[-3:]:
        print(f"{cell:9s}{r['point']:5s} library {r['library_ps']:6.1f} ps (x{r['library_ps'] / t['library_ps']:.2f})  " + "  ".join(f"{f} {r[f]:6.1f} (x{r[f] / t[f]:.2f})" for f in ("VTL", "VTG", "VTH")), flush=True)
Path(sys.argv[6]).write_text(json.dumps(rows, indent=1))
