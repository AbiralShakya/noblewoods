"""Four cells (inverter, NAND2, NOR2, flip-flop) of the open predictive kits ASAP7 and ASAP5, simulated from their transistor models and written as Liberty files.

    python repro/split_by_node/cells.py --kits DIR --ngspice ngspice --osdi bsimcmg110.osdi --out DIR

ASAP5 is released with four cell layouts and no cell library, so its timing has to be made. The same bench runs on ASAP7, whose published library says how far the bench is off. Twice each: the schematic alone, and
with the wires inside a cell as lumped capacitance, fitted on ASAP7's published library and shrunk by the cell's height for ASAP5 (an estimate).
A "fin" of ASAP5 is two stacked wires and the model counts wires, so nfin is doubled; 12 nm drawn (the card adds 4) is the one length at which the transistor gives the on-currents of the paper's Tables 8 and 9:
43.8 and 35.4 uA a fin against 42.9 and 37.2. ASAP7's gives 35.9 and 31.9 at its drawn 20 nm.
DIR holds asap7/cards/7nm_TT.pm (asap7_pdk_r1p7), asap5/src (The-OpenROAD-Project/asap5, commit 97962f34) and, for the check, ASAP7's Liberty files. Fins and widths of ASAP5's cells are read off its layouts."""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VDD = 0.70
SLEWS = (5.0, 20.0, 80.0)                      # ps, 10 to 90%
LOADS = (0.36, 1.44, 5.76, 23.0)               # fF
# (N fins, P fins) and the cell's area. ASAP7: its CDL and LEF. ASAP5: layout.oa and its thumbnail; gate pitch 44 nm, height 6.5 x 26 nm.
KITS = {"asap7": {"length": 20, "cells": {"INV": (3, 3, 0.162 * 0.27), "NAND2": (3, 2, 0.216 * 0.27), "NOR2": (1, 2, 0.216 * 0.27), "DFF": (0, 0, 1.08 * 0.27)}},
        "asap5": {"length": 12, "wires": 2, "cells": {"INV": (2, 2, 0.088 * 0.169), "NAND2": (2, 2, 0.132 * 0.169), "NOR2": (1, 2, 0.132 * 0.169), "DFF": (0, 0, 0.572 * 0.169)}}}
SHRINK = {"asap7": 1.0, "asap5": 0.169 / 0.27}         # a cell's wires, by its height: an estimate, since ASAP5 comes without extracted cells
PINS = {"INV": ("A",), "NAND2": ("A", "B"), "NOR2": ("A", "B")}


def cards(kits, kit):
    """The kit's level-72 cards as ngspice takes them with a compiled BSIM-CMG (level and version dropped)."""
    if kit == "asap7":
        files = [kits / "asap7/cards/7nm_TT.pm"]
    else:
        at = kits / "asap5/src/asap5PDK_r0p4/models/hspice/allvt_cgp44_210623a/nwfet"
        files = [at / f"{t}_rvt_tt_hc_nwfet_asap5_210623a.pm" for t in ("nmos", "pmos")]
    out = []
    for f in files:
        for line in f.read_text(errors="replace").splitlines():
            if line.startswith("*"):
                continue
            head = re.match(r"\s*\.model\s+(\S+)\s+(nmos|pmos)", line, re.I)
            if head:
                out.append([f".model {head[1]} bsimcmg", f"+ ( type = {int(head[2].lower() == 'nmos')}"])
            elif line.lstrip().startswith("+") and out:
                out[-1] += [f"+ {k} = {v}" for k, v in re.findall(r"([A-Za-z_0-9]+)\s*=\s*([-+0-9.eE]+)", line) if k.lower() not in ("level", "version")]
    text = "\n".join("\n".join(m) + " )" for m in out if "_rvt" in m[0])
    # Version 110 of the model refuses zeros that version 107's cards carry. DROUT multiplies terms the ASAP5 card has at zero, and LRSD (16 nm, the paper's) enters only modes it has off.
    return re.sub(r"(?i)\+ lrsd = 0\S*", "+ lrsd = 1.6e-08", re.sub(r"(?i)\+ drout = 0(\.0*)?$", "+ drout = 1.06", text, flags=re.M))


def netlist(cell, n, p, length, wires=1):
    n, p = n * wires, p * wires
    d = lambda i, dr, g, s, kind, fins: f"N{i} {dr} {g} {s} {'vss' if kind == 'n' else 'vdd'} {kind}mos_rvt l={length}n nfin={fins}"
    body = {"INV": [d(1, "y", "a", "vss", "n", n), d(2, "y", "a", "vdd", "p", p)],
            "NAND2": [d(1, "x", "a", "vss", "n", n), d(2, "y", "b", "x", "n", n), d(3, "y", "a", "vdd", "p", p), d(4, "y", "b", "vdd", "p", p)],
            "NOR2": [d(1, "y", "a", "vss", "n", n), d(2, "y", "b", "vss", "n", n), d(3, "x", "a", "vdd", "p", p), d(4, "y", "b", "x", "p", p)]}[cell]
    return "\n".join([f".subckt {cell} a b y vdd vss", *body, ".ends"])


def one(job):
    """One cell, input edge and load: {rise, fall, rise_slew, fall_slew in ps, pin in fF}. Tried with coarser steps where the simulator loses its way."""
    kit, cell, pin, model, ngspice, osdi, s, load = job
    n, p, _ = KITS[kit]["cells"][cell]
    ramp, h, lo, hi = s / 0.8, VDD / 2, 0.1 * VDD, 0.9 * VDD
    end = 200 + ramp + 40 * load
    other = "vdd" if cell == "NAND2" else "0"
    a, b = ("in", other) if pin == "A" else (other, "in")
    meas = [f"meas tran fall trig v(in) val={h} rise=1 targ v(y) val={h} fall=1", f"meas tran rise trig v(in) val={h} fall=1 targ v(y) val={h} rise=1",
            f"meas tran fall_slew trig v(y) val={hi} fall=1 targ v(y) val={lo} fall=1", f"meas tran rise_slew trig v(y) val={lo} rise=1 targ v(y) val={hi} rise=1",
            f"meas tran pin integ i(Vin) from=20p to={end - 5}p"]
    for step, more in ((0.25, ""), (0.5, ".option method=gear"), (1.0, ".option method=gear cshunt=1e-18 reltol=3e-3"), (0.4, ".option cshunt=2e-18 abstol=1e-10 chgtol=1e-16")):
        deck = "\n".join([f"* {kit} {cell} {pin}", model, netlist(cell, n, p, KITS[kit]["length"], KITS[kit].get("wires", 1)), f"Vdd vdd 0 {VDD}",
                          f"Vin in 0 PWL(0 0 30p 0 {30 + ramp}p {VDD} {end}p {VDD} {end + ramp}p 0)", f"X1 {a} {b} y vdd 0 {cell}", f"C1 y 0 {load}f", ".temp 25", more, ".control", f"pre_osdi {osdi}",
                          f"tran {step}p {2 * end}p", *meas, "quit", ".endc", ".end"])
        with tempfile.TemporaryDirectory() as tmp:
            at = Path(tmp) / "deck.cir"
            at.write_text(deck + "\n")
            out = subprocess.run([ngspice, "-b", str(at)], capture_output=True, text=True, cwd=tmp)
        got = {k: float(v) for k, v in re.findall(r"^(rise_slew|fall_slew|rise|fall|pin)\s*=\s*([-+0-9.eE]+)", out.stdout, re.M)}
        if len(got) == 5:
            return {**{k: v * 1e12 for k, v in got.items() if k != "pin"}, "pin": abs(got["pin"]) / VDD * 1e15}
    raise RuntimeError(f"{kit} {cell} {pin} {s} ps {load} fF: {sorted(got)}\n{out.stderr[-600:]}")


def measure(kit, cell, pin, model, ngspice, osdi, wires=(0.0, 0.0)):
    """{(slew, load): {rise, fall, rise_slew, fall_slew in ps}} and the pin's capacitance in fF, at the second load. ``wires``: fF added at the pin and at the output."""
    at = [(s, c) for s in SLEWS for c in LOADS]
    with ThreadPoolExecutor(2) as pool:
        got = dict(zip(at, pool.map(one, [(kit, cell, pin, model, ngspice, osdi, s, c + wires[1]) for s, c in at])))
    return got, wires[0] + sum(got[(s, LOADS[1])]["pin"] for s in SLEWS) / len(SLEWS)


def missing(found, published):
    """{(cell, pin): (fF at the pin, fF at the output)} that the wires inside ASAP7's cells add: the published pin less the simulated one, and the load that makes the simulated delay the published one."""
    import synth
    out = {}
    for c, name in zip(("INV", "NAND2", "NOR2"), synth.FOUR["asap7"]):
        caps, arcs = next(r for r in (synth.timing_of(str(f), name) for f in published) if r)
        for q in PINS[c]:
            t, cap = found[c][q]
            mean = lambda at: (t[at]["rise"] + t[at]["fall"]) / 2
            real = [sum(synth.look(got[e][0], 20.0, 1.44) for e in "rf") / 2 for source, _, _, got in arcs if source == q]
            out[(c, q)] = (max(caps[q] - cap, 0.0), max((sum(real) / len(real) - mean((20.0, 1.44))) / ((mean((20.0, 5.76)) - mean((20.0, 1.44))) / 4.32), 0.0))
    return out


def liberty(kit, found, flop):
    """A Liberty file of the four cells, picoseconds and femtofarads. ``flop``: (setup ps, clock to output ps, data pin fF), used for its area and named, not timed here."""
    grid = lambda t, w: ", ".join('"' + ", ".join(f"{t[(s, c)][w]:.4f}" for c in LOADS) + '"' for s in SLEWS)
    idx = f'index_1 ("{", ".join(map(str, SLEWS))}"); index_2 ("{", ".join(map(str, LOADS))}");'
    out = [f'library ({kit}_four) {{ delay_model : table_lookup; time_unit : "1ps"; voltage_unit : "1V"; current_unit : "1mA"; leakage_power_unit : "1pW"; pulling_resistance_unit : "1kohm"; capacitive_load_unit (1, ff);',
           'nom_voltage : 0.7; nom_temperature : 25; nom_process : 1; slew_lower_threshold_pct_rise : 10; slew_upper_threshold_pct_rise : 90; slew_lower_threshold_pct_fall : 10; slew_upper_threshold_pct_fall : 90;',
           'input_threshold_pct_rise : 50; input_threshold_pct_fall : 50; output_threshold_pct_rise : 50; output_threshold_pct_fall : 50; default_max_transition : 320;',
           f'lu_table_template (t) {{ variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; {idx} }}']
    for cell, how in (("INV", "(!A)"), ("NAND2", "(!(A&B))"), ("NOR2", "(!(A|B))")):
        pins = PINS[cell]
        out.append(f"cell ({cell}) {{ area : {KITS[kit]['cells'][cell][2]:.5f};")
        out += [f"pin ({q}) {{ direction : input; capacitance : {found[cell][q][1]:.4f}; }}" for q in pins]
        out.append(f'pin (Y) {{ direction : output; function : "{how}"; max_capacitance : {LOADS[-1]};')
        for q in pins:
            t = found[cell][q][0]
            out.append(f'timing () {{ related_pin : "{q}"; timing_sense : negative_unate;' + "".join(f" {name} (t) {{ values ({grid(t, w)}); }}" for name, w in
                       (("cell_rise", "rise"), ("rise_transition", "rise_slew"), ("cell_fall", "fall"), ("fall_transition", "fall_slew"))) + " }")
        out.append("} }")
    out.append(f'cell (DFF) {{ area : {KITS[kit]["cells"]["DFF"][2]:.5f}; ff (IQ, IQN) {{ clocked_on : "CLK"; next_state : "D"; }} pin (CLK) {{ direction : input; clock : true; capacitance : {flop:.4f}; }} '
               f'pin (D) {{ direction : input; capacitance : {flop:.4f}; }} pin (QN) {{ direction : output; function : "IQN"; }} }} }}')
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("--kits", "--osdi", "--out"):
        ap.add_argument(k, required=True, type=Path)
    ap.add_argument("--ngspice", default="ngspice")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    added = {}
    for kit in KITS:
        model = cards(a.kits, kit)
        for wired in (False, True):
            at = {k: tuple(v * SHRINK[kit] for v in w) for k, w in added.items()} if wired else {}
            found = {c: {q: measure(kit, c, q, model, a.ngspice, a.osdi.resolve(), at.get((c, q), (0.0, 0.0))) for q in PINS[c]} for c in PINS}
            if kit == "asap7" and not wired:
                added = missing(found, sorted((a.kits / "asap7").glob("*_RVT_TT_nldm_*.lib")))
                print("fF at the pin and at the output that ASAP7's published cells have over the schematic:", {" ".join(k): tuple(round(x, 2) for x in v) for k, v in added.items()})
            (a.out / f"{kit}_four{'_wired' if wired else ''}.lib").write_text(liberty(kit, found, found["INV"]["A"][1]))
            for c in PINS:
                t, cap = found[c]["A"]
                print(f"{kit}{', wires in the cell' if wired else ''} {c}: pin {cap:.3f} fF; at 20 ps and 1.44 fF rise {t[(20.0, 1.44)]['rise']:.2f} fall {t[(20.0, 1.44)]['fall']:.2f} ps; area {KITS[kit]['cells'][c][2]:.5f} um2")


if __name__ == "__main__":
    main()
