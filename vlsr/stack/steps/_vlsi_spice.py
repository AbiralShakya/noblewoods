"""The ngspice decks behind the lowswing, clock and gating steps, and a small runner. 45 nm is FreePDK45 VTL (cards in
silicon/cards/freepdk45); 7 nm is ASAP7 (BSIM-CMG through OSDI), whose cards are not in this repository: set VLSR_ASAP7
to the port's folder and VLSR_OSDI to the compiled model to rebuild it. Not imported by the workbench: it reads the
JSON files that _vlsi_build.py writes with these decks. Lengths in um, capacitance in fF, time in ps unless named."""
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
CARDS = REPO / "silicon/cards/freepdk45"
A7 = Path(os.environ.get("VLSR_ASAP7", Path.home() / "noblewoods-report/asap7_port"))
OSDI = Path(os.environ.get("VLSR_OSDI", Path.home() / "noblewoods-report/tools/osdi/bsimcmg110.osdi"))
NG = os.environ.get("VLSR_NGSPICE", "ngspice")
PERIOD = 3138.0                      # the reference chip's clock, 0.3187 GHz
# corner: card, supply, temperature. Slow = nominal less 10 % and 125 C, as in the sign-off runs these decks come from.
CORNERS = {45: {"typical": ("nom", 1.10, 27), "slow": ("ss", 0.99, 125), "fast": ("ff", 1.21, 0)},
           7: {"typical": ("TT", 0.70, 27), "slow": ("SS", 0.63, 125), "fast": ("FF", 0.77, 0)}}
# wire per mm at 25 C: resistance (ohm), its slope per K, capacitance to ground, to each neighbour (fF)
WIRE = {45: dict(layer="M8, 0.4 um wide", r=187.5, tc=3.93e-3, cg=42.27, cc=57.465),
        7: dict(layer="M9, 0.16 um wide", r=2250.0, tc=None, cg=None, cc=None)}


def wire(node):
    w = dict(WIRE[node])
    if node == 7:
        import json
        h = json.loads((A7 / "hand/item2_hand.json").read_text())["wires"]["M9 w0.16"]
        w.update(r=h["r_ohm_mm_25C"], tc=h["tcr_eff"], cg=h["c_ground"], cc=h["c_coup_each"])
    return w


def run(deck, node=45, timeout=600):
    """Run one deck and return {vector: array}, time in ps. Raises if the transient stops early."""
    with tempfile.TemporaryDirectory(prefix="vlsi_") as d:
        d = Path(d)
        init = "set num_threads=1\n"
        if node == 7:
            init = f"osdi {OSDI}\nset ngbehavior=hsa\n" + init
        (d / ".spiceinit").write_text(init)
        (d / "a.cir").write_text(deck)
        p = subprocess.run([NG, "-b", "-r", "a.raw", "a.cir"], cwd=d, capture_output=True, text=True, timeout=timeout)
        if not (d / "a.raw").exists():
            raise RuntimeError((p.stdout + p.stderr)[-1500:])
        raw = (d / "a.raw").read_bytes()
    head, body = raw.split(b"Binary:\n", 1)
    h = head.decode(errors="replace")
    nv, npt = int(re.search(r"No\. Variables:\s*(\d+)", h)[1]), int(re.search(r"No\. Points:\s*(\d+)", h)[1])
    names = [x.split()[1].lower() for x in h.split("Variables:\n")[1].strip().splitlines()[:nv]]
    a = np.frombuffer(body[:nv * npt * 8], float).reshape(npt, nv)
    out = {n: a[:, i] for i, n in enumerate(names)}
    if "time" in out:
        out["time"] = out["time"] * 1e12
        want = re.search(r"\.tran \S+ ([\d.]+)p", deck)
        if want and out["time"][-1] < float(want[1]) * .999:
            raise RuntimeError("the transient stopped early at %.0f ps" % out["time"][-1])
    return out


def digest(deck):
    """Hash of a deck without its include paths, so it is the same on every computer."""
    return hashlib.sha256(re.sub(r"(?m)^\.include .*/", ".include ", deck).encode()).hexdigest()[:16]


# NanGate45 cells the repository does not already hold, verbatim from NangateOpenCellLibrary.cdl (Apache 2.0, see
# silicon/cards/freepdk45/LICENSE-NanGate45-Apache-2.0.txt).
NG45_CELLS = """.SUBCKT DLH_X1 D G Q VDD VSS
M_i_0 VSS G net_000 VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_41_11 Q net_003 VSS VSS NMOS_VTL W=0.415000U L=0.050000U
M_i_7 net_001 net_000 VSS VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_13 net_002 D VSS VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_18 net_003 net_001 net_002 VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_24 net_004 net_000 net_003 VSS NMOS_VTL W=0.090000U L=0.050000U
M_i_28 VSS net_005 net_004 VSS NMOS_VTL W=0.090000U L=0.050000U
M_i_34 VSS net_003 net_005 VSS NMOS_VTL W=0.090000U L=0.050000U
M_i_48 VDD G net_000 VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_89_4 Q net_003 VDD VDD PMOS_VTL W=0.630000U L=0.050000U
M_i_55 net_001 net_000 VDD VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_61 net_006 D VDD VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_66 net_003 net_000 net_006 VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_72 net_007 net_001 net_003 VDD PMOS_VTL W=0.090000U L=0.050000U
M_i_76 VDD net_005 net_007 VDD PMOS_VTL W=0.090000U L=0.050000U
M_i_82 VDD net_003 net_005 VDD PMOS_VTL W=0.090000U L=0.050000U
.ENDS
.SUBCKT CLKGATETST_X1 CK E SE GCK VDD VSS
M_i_0 net_000 SE VSS VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_7 VSS E net_000 VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_13 net_001 net_000 VSS VSS NMOS_VTL W=0.275000U L=0.050000U
M_i_17 net_002 net_006 net_001 VSS NMOS_VTL W=0.275000U L=0.050000U
M_i_23 net_003 net_005 net_002 VSS NMOS_VTL W=0.090000U L=0.050000U
M_i_27 VSS net_004 net_003 VSS NMOS_VTL W=0.090000U L=0.050000U
M_i_39 VSS net_006 net_005 VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_33 net_004 net_002 VSS VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_46 net_006 CK VSS VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_52 net_008 CK net_007 VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_57 VSS net_002 net_008 VSS NMOS_VTL W=0.210000U L=0.050000U
M_i_63 GCK net_007 VSS VSS NMOS_VTL W=0.195000U L=0.050000U
M_i_69 net_009 SE net_000 VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_74 VDD E net_009 VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_80 net_010 net_000 VDD VDD PMOS_VTL W=0.420000U L=0.050000U
M_i_85 net_002 net_005 net_010 VDD PMOS_VTL W=0.420000U L=0.050000U
M_i_91 net_011 net_006 net_002 VDD PMOS_VTL W=0.090000U L=0.050000U
M_i_95 VDD net_004 net_011 VDD PMOS_VTL W=0.090000U L=0.050000U
M_i_107 VDD net_006 net_005 VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_101 net_004 net_002 VDD VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_114 net_006 CK VDD VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_120 net_007 CK VDD VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_127 VDD net_002 net_007 VDD PMOS_VTL W=0.315000U L=0.050000U
M_i_133 GCK net_007 VDD VDD PMOS_VTL W=0.630000U L=0.050000U
.ENDS
"""


def head(node, corner, cells=False, supply=None, temp=None):
    card, v, t = CORNERS[node][corner]
    v, t = supply or v, t if temp is None else temp
    if node == 45:
        s = f"* {node} nm {corner}\n.include {CARDS}/NMOS_VTL_{card}.inc\n.include {CARDS}/PMOS_VTL_{card}.inc\n"
        s += (".subckt inv a y vdd vss mult=1\nMp y a vdd vdd PMOS_VTL W={0.63u*mult} L=0.05u\n"
              "Mn y a vss vss NMOS_VTL W={0.415u*mult} L=0.05u\n.ends\n"
              ".subckt nor2 a b y vdd vss\nMp1 x a vdd vdd PMOS_VTL W=1.26u L=0.05u\nMp2 y b x vdd PMOS_VTL W=1.26u L=0.05u\n"
              "Mn1 y a vss vss NMOS_VTL W=0.415u L=0.05u\nMn2 y b vss vss NMOS_VTL W=0.415u L=0.05u\n.ends\n")
        if cells:
            s += f".include {CARDS}/nangate45_cells.sp\n" + NG45_CELLS
    else:
        s = f"* {node} nm {corner}\n.include {A7}/models/asap7_{card}_110.mod\n"
        # the extracted cells' own wiring, lumped at the pins as in the port's compact repeater (0.294 and 0.19 fF per unit)
        s += (".subckt inv a y vdd vss mult=1\nNp y a vdd vdd pmos_rvt l=20n nfin={3*mult}\nNn y a vss vss nmos_rvt l=20n nfin={3*mult}\n"
              "Ci a 0 {0.294f*mult}\nCo y 0 {0.19f*mult}\n.ends\n"
              ".subckt nor2 a b y vdd vss\nNp1 x a vdd vdd pmos_rvt l=20n nfin=2\nNp2 y b x vdd pmos_rvt l=20n nfin=2\n"
              "Nn1 y a vss vss nmos_rvt l=20n nfin=1\nNn2 y b vss vss nmos_rvt l=20n nfin=1\n.ends\n")
        if cells:
            s += f".include {A7}/models/cells_R_used.sp\n"
    return s + f".temp {t}\n", v, t


def fet(node, name, d, g, s, b, kind, w):
    """w: um at 45 nm, fins at 7 nm."""
    if node == 45:
        return f"M{name} {d} {g} {s} {b} {'NMOS' if kind == 'n' else 'PMOS'}_VTL W={w:.4g}u L=0.05u"
    return f"N{name} {d} {g} {s} {b} {'nmos' if kind == 'n' else 'pmos'}_rvt l=20n nfin={max(1, round(w))}"


# StrongARM at size 1: 45 nm widths in um (silicon/spice_gen.py), 7 nm fins (the ASAP7 port). The four reset devices do not grow.
SA = {45: dict(tail=3.2, inp=2.0, ccp=1.2, ccn=0.8, pre=0.8, buf=4), 7: dict(tail=6, inp=4, ccp=2, ccn=2, pre=1, buf=2)}   # strobe buffer: grows with the latch at 45 nm, fixed at 7 nm, as in the sign-off decks
TX = {45: dict(up=0.415 * 4, gate=1), 7: dict(up=18, gate=2)}            # each transmitter NMOS, and its gate drivers
A_VT = {45: 2.0, 7: 1.5}             # mV um, assumed: neither PDK gives mismatch
AREA = {45: lambda w: w * 0.05, 7: lambda f: f * 0.0705 * 0.020}          # gate area, um2 (fin: 2 H + T = 70.5 nm)


def strongarm(node, m, inp, ref, rail, shift=None):
    """Comparator lines. shift: {device: V} threshold shifts, as a source in series with the gate."""
    d, out = SA[node], []

    def dev(name, dr, g, s, b, k, w):
        if shift and name in shift:
            out.append(f"Vm{name} g_{name} {g} {shift[name] * (1 if k == 'p' else -1):.6f}")      # |Vt| up: the gate drives less
            g = f"g_{name}"
        out.append(fet(node, name, dr, g, s, b, k, w))
    dev("tail", "tail", "clkb", rail, rail, "p", d["tail"] * m)
    dev("inp", "dp", inp, "tail", rail, "p", d["inp"] * m); dev("inn", "dn", ref, "tail", rail, "p", d["inp"] * m)
    dev("ccpp", "op", "on", "dp", rail, "p", d["ccp"] * m); dev("ccpn", "on", "op", "dn", rail, "p", d["ccp"] * m)
    dev("ccnp", "op", "on", "0", "0", "n", d["ccn"] * m); dev("ccnn", "on", "op", "0", "0", "n", d["ccn"] * m)
    for nd in ("dp", "dn", "op", "on"):
        dev(f"r{nd}", nd, "clkb", "0", "0", "n", d["pre"])
    return out


def pwl(bits, v, t0, per, late, edge):
    pts, lvl = ["0 0"], 0
    for i, b in enumerate(bits):
        if b != lvl:
            t = t0 + i * per + late
            pts += [f"{t:.1f}p {lvl * v:g}", f"{t + edge:.1f}p {b * v:g}"]
            lvl = b
    return "PWL(" + " ".join(pts) + ")"


LAUNCH = {45: 100.0, 7: 60.0}        # clock edge to data edge at the transmitter, one flop's clock-to-output
T0 = PERIOD
BITS = [0, 0, 1, 0, 1, 1, 1, 0, 0]   # two rises, two falls, four quiet cycles
AGG = ([0, 1, 1, 0, 0, 1, 0, 1, 1], [1, 1, 0, 0, 1, 0, 1, 1, 0])
WORST = [1, 1, 1, 0, 0, 0, 1, 0]
BOND_FF = 1.06 + 0.152 * 9 + 2 * 4.15            # 9 um hybrid bond and an ESD cell at each pad (5 V CDM), fF


def lowswing_deck(node, corner, length_mm, vs, m, pattern="mixed"):
    """One hop: victim between two grounded shields, an active low-swing line beyond each. length 0 is a hybrid bond."""
    h, v, t = head(node, corner)
    w, per = wire(node), PERIOD
    bits = BITS if pattern == "mixed" else WORST
    agg = AGG if pattern == "mixed" else ([1 - b for b in bits],) * 2
    L = [h.rstrip(), f"Vsw vs_i 0 {vs}", "Rsw vs_i vsw 1", "Csw vsw 0 2p", f"Vtx vtx 0 {v}", f"Vsa vsa 0 {v}", f"Vcb vcb 0 {v}",
         f"Vlat vlat 0 {v}", f"Vref vref 0 {vs / 2}", f"Vagg vagg 0 {v}", f"Vsa2 vs_a 0 {vs}", "Rsa2 vs_a vswa 1", "Csa2 vswa 0 2p",
         f"Vck clk 0 PULSE(0 {v} {T0 + per:.1f}p 15p 15p {per / 2 - 15:.1f}p {per:.1f}p)", f"Vd din 0 {pwl(bits, v, T0, per, LAUNCH[node], 15)}"]

    def tx(j, d, line, sup, rail, up):
        g = TX[node]["gate"] if up == TX[node]["up"] else 1
        return [f"Xa{j} {d} {d}_b {sup} 0 inv mult={g}", f"Xu{j} {d}_b {d}_up {sup} 0 inv mult={g}", f"Xd{j} {d} {d}_dn {sup} 0 inv mult={g}",
                fet(node, f"u{j}", line, f"{d}_up", rail, "0", "n", up), fet(node, f"d{j}", line, f"{d}_dn", "0", "0", "n", up)]
    if length_mm:
        n = max(8, round(6 * length_mm)) if node == 7 else max(10, round(2.75 * length_mm))
        r = w["r"] * (1 + w["tc"] * (t - 25)) * length_mm / n
        cg, cc = w["cg"] * length_mm / n, w["cc"] * length_mm / n
        names = ["la", "ls", "lv", "lt", "lb"]
        for j, nm in enumerate(names):
            for i in range(n):
                L += [f"R{nm}{i} {nm}{i} {nm}{i + 1} {r:.5g}", f"C{nm}{i} {nm}{i + 1} 0 {cg:.5g}f"]
            if j in (1, 3):
                L += [f"V{nm}0 {nm}0 0 0", f"V{nm}1 {nm}{n} 0 0"]
        for i in range(1, n + 1):
            L += [f"Cc{a}{i} {names[a]}{i} {names[a + 1]}{i} {cc:.5g}f" for a in range(4)]
            L += [f"Cx{nm}{i} {nm}{i} 0 {cc:.5g}f" for nm in ("la", "lb")]
        near, mid, far, up = "lv0", f"lv{n // 2}", f"lv{n}", TX[node]["up"]
        for j, (line, b, late) in enumerate((("la0", agg[0], 3), ("lb0", agg[1], 7))):
            L += [f"Vg{j} ag{j} 0 {pwl(b, v, T0, per, LAUNCH[node] + late, 15)}"] + tx(f"g{j}", f"ag{j}", line, "vagg", "vswa", up)
    else:
        near = mid = far = "lv0"
        up = 0.415 if node == 45 else 3
        L.append(f"Cbond lv0 0 {BOND_FF:.4g}f")
    L += tx("v", "din", near, "vtx", "vsw", up)
    L += [f"Xcb clk clkb vcb 0 inv mult={SA[node]['buf'] * (m if node == 45 else 1):g}"] + strongarm(node, m, far, "vref", "vsa")
    L += ["Xl1 on qb q vlat 0 nor2", "Xl2 op q qb vlat 0 nor2"]
    keep = ["din", "din_up", "din_dn", near, mid, far, "vref", "clk", "clkb", "tail", "dp", "dn", "op", "on", "qb"]
    stop = T0 + (len(bits) + 1) * per
    L += [".save " + " ".join(f"v({x})" for x in dict.fromkeys(keep)) + " " + " ".join(f"i({x})" for x in ("vsw", "vtx", "vsa", "vcb", "vlat", "vck")),
          f".tran 2p {stop:.0f}p", ".end", ""]
    return "\n".join(L), keep, bits, v


def offset_deck(node, corner, vs, m, shift, diff):
    """One comparison with still inputs: which way does it fall? (op - on at 1 ns)"""
    h, v, _ = head(node, corner)
    L = [h.rstrip(), f"Vsa vsa 0 {v}", f"Va a 0 {vs / 2 + diff / 2:.6f}", f"Vb b 0 {vs / 2 - diff / 2:.6f}", f"Vc clkb 0 PWL(0 {v} 200p {v} 215p 0)"]
    # equal capacitors stand for the SR latch: its two inputs load the outputs by its last state, which is not mismatch
    L += strongarm(node, m, "a", "b", "vsa", shift) + [f"C{x} {x} 0 {2 if node == 45 else 0.3}f" for x in ("op", "on")]
    return "\n".join(L + [".save v(op) v(on)", ".tran 1p 1100p", ".end", ""])


def fullswing_deck(node, corner, length_mm):
    """The repeated full-swing wire: a repeater every 1.81 mm, six unit inverters wide, quiet neighbours."""
    h, v, t = head(node, corner)
    w, per, k = wire(node), PERIOD, 6
    L = [h.rstrip(), f"Vaux va 0 {v}", f"Vdr vdr 0 {v}", f"Vd din 0 {pwl(BITS, v, T0, per, LAUNCH[node], 15)}", "Xp din a va 0 inv mult=2"]
    keep = ["din"]
    if length_mm:
        n = max(1, round(length_mm / 1.8125)); pi = 6
        r = w["r"] * (1 + w["tc"] * (t - 25)) * length_mm / n / pi
        c = (w["cg"] + 2 * w["cc"]) * length_mm / n / pi
        node_in = "a"
        for i in range(n):
            L.append(f"Xr{i} {node_in} r{i}_0 vdr 0 inv mult={k}")
            for j in range(pi):
                L += [f"R{i}_{j} r{i}_{j} r{i}_{j + 1} {r:.5g}", f"Ca{i}_{j} r{i}_{j} 0 {c / 2:.5g}f", f"Cb{i}_{j} r{i}_{j + 1} 0 {c / 2:.5g}f"]
            node_in = f"r{i}_{pi}"
            keep += [f"r{i}_0", node_in]
    else:
        n, node_in = 1, "r0_0"
        L += ["Xr0 a r0_0 vdr 0 inv mult=2", f"Cbond r0_0 0 {BOND_FF:.4g}f"]
        keep.append("r0_0")
    L += [f"Xrx {node_in} out vdr 0 inv mult=1", "Cq out 0 1f", ".save " + " ".join(f"v({x})" for x in keep + ["out"]) + " i(vdr)",
          f".tran 2p {T0 + (len(BITS) + 1) * per:.0f}p", ".end", ""]
    return "\n".join(L), keep + ["out"], v, n


# ------------------------------------------------------------------------------------------------ clock cells
# The storage cells, and the nodes of each that the drawing colours, in one order for both nodes (nm):
# data, clock, inverted clock, buffered clock, master input stack, master, master inverted, slave, slave inverted, output.
CELLS = {
    (45, "flop"): ("Xc D CK Q QN vdd 0 DFF_X1", dict(d="D", ck="CK", cn="xc.cni", cp="xc.ci", m="xc.z3", mb="xc.z4", s="xc.z9", sb="xc.z10", q="Q")),
    (7, "flop"): ("Xc CK D QN vdd 0 DFFHQNx1_ASAP7_75t_R", dict(d="D", ck="CK", cn="xc.clkn", cp="xc.clkb", m="xc.mh", mb="xc.ms", s="xc.sh", sb="xc.ss", q="QN")),
    (45, "latch"): ("Xc D CK Q vdd 0 DLH_X1", dict(d="D", ck="CK", cn="xc.net_000", cp="xc.net_001", m="xc.net_003", mb="xc.net_005", q="Q")),
    (45, "gate"): ("Xc CK D 0 Q vdd 0 CLKGATETST_X1", dict(d="D", ck="CK", cn="xc.net_006", cp="xc.net_005", m="xc.net_002", mb="xc.net_004", s="xc.net_007", q="Q")),
    (7, "gate"): ("Xc CK D Q 0 vdd 0 ICGx1_ASAP7_75t_R", dict(d="D", ck="CK", cn="xc.clkn", cp="CK", m="xc.mh", mb="xc.ms", s="xc.gclkn", q="Q")),
}
CK_T = 1600.0                       # the clock edge under study
LOAD = {45: 4.0, 7: 1.0}            # fF on the output


def level(points, v):
    return "PWL(" + " ".join(f"{t:.2f}p {x * v:g}" for t, x in points) + ")"


def steps(start, moves, edge=20.0):
    """A line that starts at `start` and flips at each time in moves (50 % crossing)."""
    pts, x = [(0, start)], start
    for t in moves:
        pts += [(t - edge / 2, x), (t + edge / 2, 1 - x)]
        x = 1 - x
    return pts


def cell_deck(node, corner, cell, data, clock, stop, supply=None, temp=None):
    """data and clock: (first level, [flip times in ps])."""
    h, v, t = head(node, corner, cells=True, supply=supply, temp=temp)
    line, nodes = CELLS[(node, cell)]
    q = nodes["q"]
    L = [h.rstrip(), f"Vdd vdd 0 {v}", f"Vd D 0 {level(steps(*data), v)}", f"Vc CK 0 {level(steps(*clock), v)}", line, f"Cq {q} 0 {LOAD[node]}f",
         ".save " + " ".join(f"v({x})" for x in dict.fromkeys(nodes.values())) + " i(vdd)", f".tran 1p {stop:.0f}p", ".end", ""]
    return "\n".join(L), nodes, v


# ------------------------------------------------------------------------------------------------ leakage, supply, power gate
VTGH = Path(os.environ.get("VLSR_FREEPDK45", Path.home() / "nw-pickup/memdepth-tools/venv/lib/python3.12/site-packages/openram/technology/freepdk45/models/tran_models/models_nom"))
FLAVOURS = {45: ("VTL", "VTG", "VTH"), 7: ("slvt", "lvt", "rvt", "sram")}


def one_fet(node, flavour, kind="n"):
    """Include lines and an instance format for one device of 1 um of width (45 nm) or one fin (7 nm)."""
    if node == 45:
        d = CARDS / f"{kind.upper()}MOS_VTL_nom.inc" if flavour == "VTL" else VTGH / f"{kind.upper()}MOS_{flavour}.inc"
        text = d.read_text()
        if flavour != "VTL":
            text = re.sub(r"(?m)^(\+version\s*=\s*)4\.8", r"\g<1>4.0", text)       # the repository's VTL cards say 4.0; keep one model version
        return text, f"M1 d g s b {kind.upper()}MOS_{flavour} W=1u L=0.05u"
    return f".include {A7}/models/asap7_TT_110.mod\n", f"N1 d g s b {kind}mos_{flavour} l=20n nfin=1"


def leak_deck(node, flavour, temp, on=False):
    """Terminal currents of one still n-type device: off with the drain at the supply, or on with drain and source at ground."""
    v = CORNERS[node]["typical"][1]
    inc, dev = one_fet(node, flavour)
    return "\n".join(["* leakage", inc, f".temp {temp}", f"Vd d 0 {0 if on else v}", f"Vg g 0 {v if on else 0}", "Vs s 0 0", "Vb b 0 0", dev,
                      ".options gmin=1e-16 abstol=1e-16", ".save i(vd) i(vg) i(vs) i(vb)", ".tran 1p 20p", ".end", ""])


def idvg_deck(node, flavour, temp):
    v = CORNERS[node]["typical"][1]
    inc, dev = one_fet(node, flavour)
    return "\n".join(["* id-vg", inc, f".temp {temp}", f"Vd d 0 {v}", "Vg g 0 0", "Vs s 0 0", "Vb b 0 0", dev, ".options gmin=1e-16 abstol=1e-16",
                      ".save v(g) i(vs)", f".dc Vg 0 {v} {v / 44:.6f}", ".end", ""])


def fo4_deck(node, v, temp, edge):
    """Five fanout-of-4 inverters; the third is measured."""
    h, _, _ = head(node, "typical", supply=v, temp=temp)
    per = 60 * edge
    if node == 45:                       # copies of the unit inverter, not one wide device: a wide gate has a lower threshold on this card
        h += ".subckt invm a y vdd vss k=1\nMp y a vdd vdd PMOS_VTL W=0.63u L=0.05u m={k}\nMn y a vss vss NMOS_VTL W=0.415u L=0.05u m={k}\n.ends\n"
    L = [h.rstrip(), f"Vdd vdd 0 {v}", f"Vm vm 0 {v}", f"Va n0 0 PULSE(0 {v} {5 * edge:.2f}p {edge:.2f}p {edge:.2f}p {per / 2 - edge:.2f}p {per:.2f}p)"]
    for i, m in enumerate((1, 4, 16, 64, 256)):
        L.append(f"X{i} n{i} n{i + 1} {'vm' if i == 2 else 'vdd'} 0 {'invm k' if node == 45 else 'inv mult'}={m}")
    return "\n".join(L + [".save v(n2) v(n3) i(vm)", f".tran {edge / 20:.3f}p {2 * per:.0f}p", ".end", ""]), per


GATE = dict(w_header=159.29554761669382, c_rail=1.0075008e-08, load=670084.2468366475)      # ppa_levers/power_gate.json: one 64 x 64 int8 array, header sized for a 5 % drop


def power_gate_deck(temp, off_ns=2000.0, ramp_ns=20.0):
    """A p-type header over an array modelled as leaking inverters and its rail capacitance: asleep, then woken."""
    h, v, _ = head(45, "typical", temp=temp)
    half = GATE["load"] / 2
    stop = off_ns + ramp_ns + 400
    return "\n".join([h.rstrip(), f"Vdd vdd 0 {v}", f"Vg g 0 PWL(0 {v} {off_ns}n {v} {off_ns + ramp_ns}n 0)", f"Mh rail g vdd vdd PMOS_VTL W={GATE['w_header']}u L=0.05u",
                      f"Cr rail 0 {GATE['c_rail']}", "Va1 a1 0 0", f"Va2 a2 0 {v}",
                      f"Mp1 y1 a1 rail rail PMOS_VTL W=0.63u L=0.05u m={half:.1f}", f"Mn1 y1 a1 0 0 NMOS_VTL W=0.415u L=0.05u m={half:.1f}",
                      f"Mp2 y2 a2 rail rail PMOS_VTL W=0.63u L=0.05u m={half:.1f}", f"Mn2 y2 a2 0 0 NMOS_VTL W=0.415u L=0.05u m={half:.1f}",
                      f".ic v(rail)={v}", ".save v(rail) v(g) i(vdd)", f".tran 0.1n {stop:.0f}n uic", ".end", ""]), v, off_ns, stop
