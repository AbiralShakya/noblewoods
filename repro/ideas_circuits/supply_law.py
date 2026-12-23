"""Delay and leakage of the 45 nm low-threshold inverter against its supply, in ngspice, and the law of vlsr.ideas.circuits fitted to it.

    python repro/ideas_circuits/supply_law.py [OUT.json]       about 20 seconds

FreePDK45 cards in silicon/cards, NanGate INV_X1, fanout 4, third stage of five, 25 C.
"""
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vlsr.ideas.circuits import fit_law

CARDS = Path(__file__).resolve().parents[2] / "silicon" / "cards" / "freepdk45"
VOLTS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10)


def run(v, corner="nom", celsius=25):
    """Shorter and shorter windows until the delay is a tenth of the edge spacing or more, so that a step of the solver is under 1% of it."""
    t = 60e-12 * (1.0 if v > 0.55 else 2.0 ** ((0.55 - v) / 0.03))
    for _ in range(12):
        row = window(v, t, corner, celsius)
        if row and 0.05 * t < row["ps"] * 1e-12 < 0.5 * t:
            return row
        t = t * 3 if not row or row["ps"] * 1e-12 >= 0.5 * t else t / 3
    raise RuntimeError(f"no window at {v} V")


def window(v, t, corner, celsius):
    chain = "\n".join(f"X{k} n{k} n{k + 1} vdd 0 INV_X1\nC{k} dummy{k} 0 1a\n" + f"XL{k} n{k + 1} dummy{k} vdd 0 INV_X1 m=3" for k in range(5))
    deck = f"""* fanout 4
.include {CARDS}/NMOS_VTL_{corner}.inc
.include {CARDS}/PMOS_VTL_{corner}.inc
.include {CARDS}/nangate45_cells.sp
.temp {celsius}
Vdd vdd 0 {v}
Vleak vl 0 {v}
XK1 vl nl1 vl 0 INV_X1
Vz z 0 0
XK2 z nl2 vl 0 INV_X1
Vin n0 0 pulse(0 {v} {t} {t / 5} {t / 5} {10 * t} {40 * t})
{chain}
.tran {t / 200} {22 * t}
.meas tran up trig v(n2) val={v / 2} rise=1 targ v(n3) val={v / 2} fall=1
.meas tran dn trig v(n2) val={v / 2} fall=1 targ v(n3) val={v / 2} rise=1
.meas tran leak avg i(Vleak) from=0 to={t / 2}
.end
"""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "c.cir"
        path.write_text(deck)
        out = subprocess.run(["ngspice", "-b", str(path)], capture_output=True, text=True, timeout=120).stdout
    got = {k: float(m[1]) for k in ("up", "dn", "leak") if (m := re.search(rf"^{k}\s*=\s*(\S+)", out, re.M))}
    if len(got) < 3 or min(got["up"], got["dn"]) <= 0:
        return None
    return {"volts": v, "ps": (got["up"] + got["dn"]) / 2 * 1e12, "leak_nw": -got["leak"] / 2 * v * 1e9}


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(run, VOLTS))
    import math
    a, b = rows[-1], next(r for r in rows if r["volts"] == 0.7)
    slope = math.log(a["leak_nw"] / b["leak_nw"] * b["volts"] / a["volts"]) / (a["volts"] - b["volts"])        # leakage ~ V exp(slope V)
    law = fit_law([(r["volts"], r["ps"]) for r in rows], source="ngspice, FreePDK45 low-threshold cards, fanout 4")
    law = type(law)(**{**law.__dict__, "dibl": slope * law.nkt})
    for r in rows:
        print(f"{r['volts']:.2f} V  {r['ps']:10.2f} ps  law {law.delay(r['volts'], 1.1) * a['ps']:10.2f}  leak {r['leak_nw']:.2f} nW  law {law.leakage(r['volts'], 1.1) * a['leak_nw']:.2f}")
    print(law)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({"rows": rows, "law": law.__dict__}, indent=1) + "\n")
