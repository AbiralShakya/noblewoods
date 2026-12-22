"""Supply-voltage sweep of NanGate45 cells at 25 C in ngspice (FreePDK45 VTL nominal card): delay, clock and switching
energy, leakage, relative to 1.1 V. The voltage-frequency-energy law the operating-point study uses.

Cells: INV_X1 and DFF_X1 transistor netlists (silicon/cards/freepdk45/nangate45_cells.sp, from the NanGate45 CDL).
* FO4 delay: a chain of INV_X1, each driving the next plus 3 more INV_X1; the 4th stage's mean rise/fall delay.
* Switching energy: supply energy of one FO4 stage (its input pin load included) per full cycle, at a 4 ns period.
* Clock energy: DFF_X1 with D held at 0, clocked at 3.138 ns: supply energy per cycle (the idle-clock term).
* Leakage: INV_X1 (mean of input 0 and 1) and DFF_X1 (clock low, D 0) static supply current x V.

    python vdd_sweep.py OUT.json
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CARDS = REPO / "silicon/cards/freepdk45"
VOLTS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25]


def run(text):
    with tempfile.TemporaryDirectory(prefix="vdd_") as d:
        p = Path(d) / "c.cir"; p.write_text(text)
        r = subprocess.run(["ngspice", "-b", str(p)], capture_output=True, text=True, timeout=600)
    return r.stdout + r.stderr


def meas(out, names):
    res = {}
    for k in names:
        m = re.search(rf"^{k}\s*=\s*([-+0-9.eE]+)", out, re.M)
        res[k] = float(m.group(1)) if m else None
    return res


def head(v):
    return "\n".join([f"* vdd {v}", f".include {CARDS}/NMOS_VTL_nom.inc", f".include {CARDS}/PMOS_VTL_nom.inc",
                      f".include {CARDS}/nangate45_cells.sp", ".temp 25", f"Vdd vdd 0 {v}", "Vss vss 0 0"])


def fo4(v):
    n = 6
    lines = [head(v), f"Vin n0 0 pulse(0 {v} 0.2n 20p 20p 2n 4n)"]
    for i in range(n):
        lines.append(f"Xs{i} n{i} n{i + 1} vdd vss INV_X1")
        for j in range(3):
            lines.append(f"Xl{i}_{j} n{i + 1} d{i}_{j} vdd vss INV_X1")
    # stage 4 on its own supply to read its switching energy
    lines = [l.replace("Xs3 n3 n4 vdd vss INV_X1", "Xs3 n3 n4 vdds vss INV_X1") for l in lines]
    lines += [f"Vdds vdds 0 {v}", ".tran 1p 8.2n",
              f".meas tran tr trig v(n3) val={v / 2} rise=1 targ v(n4) val={v / 2} fall=1",
              f".meas tran tf trig v(n3) val={v / 2} fall=1 targ v(n4) val={v / 2} rise=1",
              ".meas tran qs integ i(Vdds) from=4.2n to=8.2n", ".end"]
    m = meas(run("\n".join(lines)), ["tr", "tf", "qs"])
    return {"fo4_s": (m["tr"] + m["tf"]) / 2, "stage_j_per_cycle": -m["qs"] * v}


def dff_clock(v, period=3.138e-9):
    t = [head(v), "Vd d 0 0", f"Vck ck 0 pulse(0 {v} 0.5n 30p 30p {period / 2 - 30e-12} {period})",
         "Xf d ck q qn vddf vss DFF_X1", f"Vddf vddf 0 {v}", "Cq q 0 2f", "Cqn qn 0 2f",
         f".tran 1p {12 * period}", f".meas tran qf integ i(Vddf) from={2 * period} to={12 * period}", ".end"]
    m = meas(run("\n".join(t)), ["qf"])
    return -m["qf"] * v / 10


def leakage(v):
    out = {}
    for name, body in (("inv_in0", "Vi a 0 0\nXi a z vddl vss INV_X1"), (f"inv_in1", f"Vi a 0 {v}\nXi a z vddl vss INV_X1"),
                       ("dff", "Vd d 0 0\nVck ck 0 0\nXf d ck q qn vddl vss DFF_X1")):
        t = [head(v), body, f"Vddl vddl 0 {v}", ".op", ".print op i(Vddl)", ".end"]
        o = run("\n".join(t))
        m = re.search(r"i\(vddl\)\s*=?\s*([-+0-9.eE]+)", o, re.I) or re.search(r"vddl#branch\s*=?\s*([-+0-9.eE]+)", o, re.I)
        out[name] = abs(float(m.group(1))) * v if m else None
    return {"inv_w": (out["inv_in0"] + out["inv_in1"]) / 2, "dff_w": out["dff"]}


def main(path):
    rows = []
    for v in VOLTS:
        r = {"vdd": v, **fo4(v), "dff_clock_j_per_cycle": dff_clock(v), **leakage(v)}
        rows.append(r); print(r, flush=True)
    nom = next(r for r in rows if r["vdd"] == 1.10)
    for r in rows:
        r["rel"] = {k: r[k] / nom[k] for k in ("fo4_s", "stage_j_per_cycle", "dff_clock_j_per_cycle", "inv_w", "dff_w")}
        r["rel"]["fmax"] = nom["fo4_s"] / r["fo4_s"]
    Path(path).write_text(json.dumps({"card": "FreePDK45 VTL nominal, 25 C", "rows": rows}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
