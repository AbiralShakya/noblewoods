"""Builds _wire_tables.py: inverter currents for the wire step's browser solver, and ngspice runs that check it.

    PYTHONPATH=. python -m vlsr.stack.steps._wire_spice [ASAP7_MODELS_DIR BSIMCMG_OSDI]

45 nm uses the FreePDK45 cards in silicon/cards/freepdk45 and the NanGate45 INV_X1 widths. 7 nm uses the ASAP7 r1p7
RVT cards as BSIM-CMG 110 (not in this repository: give their folder and the compiled model). Without them the 7 nm rows
of the present file are kept. Corners: tt is nominal supply and 25 C (7 nm: 27 C); ss is the slow card, nominal supply
less 10 %, 125 C, the sign-off corner of docs/results/bus_floor.md.
"""
import math
import pprint
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from vlsr._resources import resource_path

N = 23                                                       # grid points on each voltage axis
CORNER = {"45tt": (1.1, 25, "nom"), "45ss": (0.99, 125, "ss"), "7tt": (0.7, 27, "TT"), "7ss": (0.63, 125, "SS")}
# r in ohm/mm, c in fF/mm. Both nodes: the engine's bus wires. n segments of a size-k repeater.
CASES = [
    {"id": "45 nm M8, 4 repeaters x2", "corner": "45tt", "r": 187.5, "c": 157.2, "mm": 7.25, "n": 4, "k": 2},
    {"id": "45 nm M8, 4 repeaters x4", "corner": "45tt", "r": 187.5, "c": 157.2, "mm": 7.25, "n": 4, "k": 4},
    {"id": "45 nm M8, no repeaters, driver x4", "corner": "45tt", "r": 187.5, "c": 157.2, "mm": 7.25, "n": 1, "k": 4},
    {"id": "45 nm M8, no repeaters, driver x32", "corner": "45tt", "r": 187.5, "c": 157.2, "mm": 7.25, "n": 1, "k": 32, "hold_ps": 6e3},
    {"id": "45 nm M8, 12 repeaters x28, the fastest", "corner": "45tt", "r": 187.5, "c": 157.2, "mm": 7.25, "n": 12, "k": 28, "hold_ps": 1.5e3},
    {"id": "45 nm M8 at sign-off, 4 repeaters x4", "corner": "45ss", "r": 187.5 * 1.393, "c": 272.1, "mm": 7.25, "n": 4, "k": 4},
    {"id": "7 nm M9 0.16 um wide, 24 repeaters x26", "corner": "7tt", "r": 2250.0, "c": 143.2, "mm": 7.25, "n": 24, "k": 26},
    {"id": "7 nm M9 0.16 um wide, no repeaters, driver x26", "corner": "7tt", "r": 2250.0, "c": 143.2, "mm": 7.25, "n": 1, "k": 26, "hold_ps": 40e3},
]
EDGE_PS = 20.0


def head(corner, asap7):
    v, temp, card = CORNER[corner]
    if corner.startswith("45"):
        d = resource_path("silicon", "cards", "freepdk45")
        return (f".include {d}/NMOS_VTL_{card}.inc\n.include {d}/PMOS_VTL_{card}.inc\n.temp {temp}\n.subckt rep in out vdd vss mult=1\n"
                "Mp out in vdd vdd PMOS_VTL l=0.05u w='mult*0.63u' nf='max(1,ceil(mult))'\n"
                "Mn out in vss vss NMOS_VTL l=0.05u w='mult*0.415u' nf='max(1,ceil(mult))'\n.ends\n")
    # 3 fins a side, and the extracted INVx1 cell's own wiring lumped at its pins
    return (f".include {asap7}/asap7_{card}_110.mod\n.temp {temp}\n.subckt rep in out vdd vss mult=1\n"
            "Nn out in vss vss nmos_rvt l=20n nfin={3*mult}\nNp out in vdd vdd pmos_rvt l=20n nfin={3*mult}\n"
            "Ci in 0 {0.24836f*mult}\nCo out 0 {0.19f*mult}\n.ends\n")


def spice(text, osdi):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / ".spiceinit").write_text((f"osdi {osdi}\n" if osdi else "") + "set ngbehavior=hsa\nset num_threads=1\n")
        (Path(d) / "a.cir").write_text(text)
        r = subprocess.run(["ngspice", "-b", "a.cir"], cwd=d, capture_output=True, text=True, timeout=300)
    return r.stdout + r.stderr


def measures(out):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-+\d.eE]+)", out, re.M)}


def currents(corner, asap7, osdi):
    """Pull-down and pull-up current (uA) of one unit inverter on a grid of gate and drain voltage, each measured from its source."""
    v, step, grid = CORNER[corner][0], CORNER[corner][0] / (N - 1), {}
    for which in ("n", "p"):
        other = "Np" if which == "n" else "Nn"
        sub = "\n".join(line for line in head(corner, asap7).splitlines() if not line.startswith((other, other.replace("N", "M"), "Ci", "Co")))
        # drain sweeps inside, gate outside
        text = (f"* {which}\n{sub}\nVdd vdd 0 {v}\nVg g 0 0\nVo o 0 0\nXa g o vdd 0 rep mult=1\n"
                f".dc Vo 0 {v} {step} Vg 0 {v} {step}\n.print dc i(Vo)\n.end\n")
        rows = [float(m[2]) for m in re.finditer(r"^\d+\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s*$", spice(text, osdi), re.M)]
        assert len(rows) == N * N, (corner, which, len(rows))
        table = [[rows[g * N + o] for o in range(N)] for g in range(N)]
        if which == "p":
            table = [[-table[N - 1 - g][N - 1 - o] for o in range(N)] for g in range(N)]
        sign = 1 if which == "n" else -1
        grid[which] = [[round(-sign * x * 1e6 * (1 if which == "n" else -1), 3) + 0.0 for x in row] for row in table]
    return grid


def capacitance(corner, asap7, osdi):
    """(gate, drain) capacitance of a unit inverter in fF: gate charge over an edge, and the fanout-0 intercept of delay."""
    v, rows = CORNER[corner][0], []
    for h in (1, 2, 3, 4, 6, 8):
        text = f"* fanout\n{head(corner, asap7)}Vdd vdd 0 {v}\nVin i0 0 PWL(0 0 200p 0 210p {v} 1000p {v} 1010p 0 2000p 0)\n"
        for i in range(5):
            text += f"Xa{i} i{i} o{i} vdd 0 rep mult=1\nVm{i} o{i} i{i + 1} 0\n" + (f"Xl{i} o{i} l{i} vdd 0 rep mult={h - 1}\n" if h > 1 else "")
        m = measures(spice(text + f"Xe i5 oe vdd 0 rep mult=1\n.tran 0.1p 2000p\n.meas tran a TRIG v(i2) VAL={v / 2} RISE=1 TARG v(i3) VAL={v / 2} FALL=1\n"
                           f".meas tran b TRIG v(i2) VAL={v / 2} FALL=1 TARG v(i3) VAL={v / 2} RISE=1\n.meas tran q INTEG i(Vm2) FROM=150p TO=990p\n.end\n", osdi))
        rows.append((h, (m["a"] + m["b"]) / 2 * 1e12, abs(m["q"]) / v * 1e15))
    mx, my = sum(r[0] for r in rows) / len(rows), sum(r[1] for r in rows) / len(rows)
    slope = sum((r[0] - mx) * (r[1] - my) for r in rows) / sum((r[0] - mx) ** 2 for r in rows)
    gate = rows[3][2]
    return {"c_gate_ff": round(gate, 4), "c_drain_ff": round(gate * (my - slope * mx) / slope, 4), "fo4_ps": round(rows[3][1], 3)}


def wire(case, asap7, osdi, sections=16):
    """Delay (ps, mean of both edges) and supply energy (fJ per random bit) of one repeated wire, transistor level."""
    v, n, k = CORNER[case["corner"]][0], case["n"], case["k"]
    rs, cs = case["r"] * case["mm"] / n / sections, case["c"] * case["mm"] / n / sections
    hold = case.get("hold_ps", 12e3)                         # ps per level: long enough for every node to settle, short enough to keep leakage small
    text = [f"* {case['id']}", head(case["corner"], asap7), f"Vdd vdd 0 {v}", f"Vrx vrx 0 {v}",
            f"Vin s0 0 PWL(0 0 100p 0 {100 + EDGE_PS}p {v} {hold}p {v} {hold + EDGE_PS}p 0 {2 * hold}p 0)"]
    for i in range(n):
        text += [f"Xr{i} s{i} w{i}_0 vdd 0 rep mult={k}", f"C{i}_0 w{i}_0 0 {cs / 2}f"]
        for j in range(sections):
            nxt = f"w{i}_{j + 1}" if j < sections - 1 else f"s{i + 1}"
            text += [f"R{i}_{j} w{i}_{j} {nxt} {rs}", f"C{i}_{j}b {nxt} 0 {cs if j < sections - 1 else cs / 2}f"]
    text += [f"Xrx s{n} out vrx 0 rep mult=1", f".tran {hold / 12000}p {2 * hold}p",
             f".meas tran r TRIG v(s0) VAL={v / 2} RISE=1 TARG v(s{n}) VAL={v / 2} CROSS=1",
             f".meas tran f TRIG v(s0) VAL={v / 2} FALL=1 TARG v(s{n}) VAL={v / 2} CROSS=2",
             f".meas tran q INTEG i(Vdd) FROM=90p TO={2 * hold}p", ".end"]
    m = measures(spice("\n".join(text) + "\n", osdi))
    return {"delay_ps": round((m["r"] + m["f"]) / 2 * 1e12, 2), "fj_per_bit": round(abs(m["q"]) * v / 4 * 1e15, 2)}


def coupled(asap7=None, osdi=None, *, n=4, k=4, mm=7.25, r=187.5 * 1.393, ground=42.27, each=57.47, sections=16):
    """The sign-off case with three real lines: the middle one switches against both neighbours, whose own outer
    neighbours are quiet. Counting coupling twice instead (every wire against the next) is the bus's worst pattern. Delay in ps."""
    v, rs, cg, cc = CORNER["45ss"][0], r * mm / n / sections, ground * mm / n / sections, each * mm / n / sections
    text = ["* three coupled lines", head("45ss", asap7), f"Vdd vdd 0 {v}"]
    for q, (lo, hi) in {"v": (0, v), "a": (v, 0), "b": (v, 0)}.items():
        text.append(f"V{q} {q}s0 0 PWL(0 {lo} 100p {lo} {100 + EDGE_PS}p {hi} 12000p {hi} {12000 + EDGE_PS}p {lo} 24000p {lo})")
        for i in range(n):
            text.append(f"X{q}r{i} {q}s{i} {q}w{i}_0 vdd 0 rep mult={k}")
            for j in range(sections):
                nxt = f"w{i}_{j + 1}" if j < sections - 1 else f"s{i + 1}"
                text += [f"R{q}{i}_{j} {q}w{i}_{j} {q}{nxt} {rs}"]
                for tag, node in (("l", f"w{i}_{j}"), ("r", nxt)):
                    text.append(f"C{q}{i}_{j}{tag} {q}{node} 0 {(cg if q == 'v' else cg + cc) / 2}f")
                    if q != "v":
                        text.append(f"K{q}{i}_{j}{tag} v{node} {q}{node} {cc / 2}f".replace("K", "CK", 1))
        text.append(f"X{q}rx {q}s{n} {q}out vdd 0 rep mult=1")
    text += [".tran 1p 24000p", f".meas tran r TRIG v(vs0) VAL={v / 2} RISE=1 TARG v(vs{n}) VAL={v / 2} CROSS=1",
             f".meas tran f TRIG v(vs0) VAL={v / 2} FALL=1 TARG v(vs{n}) VAL={v / 2} CROSS=2", ".end"]
    m = measures(spice("\n".join(text) + "\n", osdi))
    return round((m["r"] + m["f"]) / 2 * 1e12, 2)


def main():
    asap7, osdi = (sys.argv[1:] + [None, None])[:2]
    try:
        from vlsr.stack.steps._wire_tables import CASES as old_cases, INVERTER as old
    except ImportError:
        old, old_cases = {}, []
    inverter, cases = {}, []
    for corner, (v, temp, card) in CORNER.items():
        if corner.startswith("7") and not asap7:
            inverter[corner] = old[corner]
            continue
        model = osdi if corner.startswith("7") else None
        inverter[corner] = {"vdd": v, "temp_c": temp, "card": card, **capacitance(corner, asap7, model), **currents(corner, asap7, model)}
    for case in CASES:
        if case["corner"].startswith("7") and not asap7:
            cases += [c for c in old_cases if c["id"] == case["id"]]
        else:
            cases.append({**case, "ngspice": wire(case, asap7, osdi if case["corner"].startswith("7") else None)})
    text = '"""Generated by _wire_spice.py (ngspice). Do not edit. Currents in uA per unit inverter: [gate][drain], 0 to vdd."""\n'
    three = {f"4 repeaters x{k}": coupled(k=k) for k in (2, 4, 6)}
    text += "INVERTER = " + pprint.pformat(inverter, width=150, compact=True, sort_dicts=False) + "\n\nCASES = " + pprint.pformat(cases, width=150, sort_dicts=False) + f"\n\n# three coupled 45 nm M8 lines at sign-off, neighbours switching the other way, 7.25 mm, ps\nCOUPLED = {three}\n"
    Path(__file__).with_name("_wire_tables.py").write_text(text)
    print(three)
    for c in cases:
        print(c["id"], c["ngspice"])
    print({k: {f: x[f] for f in ("c_gate_ff", "c_drain_ff", "fo4_ps")} | {"ion_n": x["n"][-1][-1], "ion_p": x["p"][-1][-1]} for k, x in inverter.items()})


if __name__ == "__main__":
    main()
