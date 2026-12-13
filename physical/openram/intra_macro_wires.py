#!/usr/bin/env python3
"""Intra-macro wiring of an OpenRAM macro: bitline, wordline and control-net wire RC, and a SPICE check.

OpenRAM's FreePDK45 netlists carry no wire parasitics (docs/backends/OPENRAM.md, "What is modelled"), so the
ngspice energies in data/openram/freepdk45.json are lower bounds. This script

1. reads the bitcell's placement pitch (the GDS ``boundary`` layer OpenRAM itself uses to tile the array) and the
   layers of its ``bl``/``br`` and ``wl`` pins from OpenRAM's own FreePDK45 cell library;
2. counts, in a generated netlist, the physical rows on a bitline and the cells on a wordline (array + replica +
   dummy rows/columns) and the column-spanning control nets of the bank;
3. ``--geometry-only``: writes those counts and lengths as JSON (``noblewoods.derivations.memory_depth`` prices
   them with the silicon tech's per-um wire R and C);
4. otherwise: builds one bench and simulates the netlist as generated (``--variant base``) or with the wires
   inserted (``--variant wire``: a distributed RC ladder of one segment per cell on every bitline, the replica
   bitline and every wordline; the rows/cells outside the main array lumped at the port node; each column-spanning
   control net's wire lumped at the bank level; ``--variant wire_bl``: the bitline ladders alone), and reports the
   supply energy of every cycle, clk->dout and the bitline minimum of each read;
5. ``--cell-current``: sweeps the bitcell's DC read current (access NMOS in series with the pull-down, the cell's
   own devices from the netlist) as the bitline falls from VDD to VDD/2.

Stimulus (both netlists identical): ideal supply, clock period T with 50 % duty and edge ``--edge-ps``,
address/data/control changed at the falling edge before the rising edge that registers them. Cycles: idle, idle,
write a1<-P, write a2<-~P, read a1, read a2, read a1, read a2, write a1<-~P, write a2<-P, read a1, read a2, idle.
a1 = the highest address (top row, farthest from the sense amplifiers), a2 = 0. P alternates 0101... so every
data bit flips between consecutive reads. Window: the supply charge of cycle k is integrated from its registering
rising edge to the next one (``--window-shift`` moves both ends by a fraction of T). Strobe: none for energy;
read-zero delay uses the first falling 50 % crossing of dout[0] in the read half-cycle. The bitline probes are
column-zero minima observed over each read. Repeat each base and wired arm at matched settings.

Needs only the standard library and ngspice on PATH; ``--openram-tech`` is OpenRAM 1.2.48's
``openram/technology/freepdk45`` directory (cell GDS, tech.py, BSIM4 cards).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

# -------------------------------------------------------------------------------------------------------------
# GDS: the cell's boundary and pin labels (minimal GDSII reader; record types per the GDSII stream format)
# -------------------------------------------------------------------------------------------------------------

_REC = {0x0800: "BOUNDARY", 0x0C00: "TEXT", 0x0D02: "LAYER", 0x1003: "XY", 0x1906: "STRING", 0x1100: "ENDEL",
        0x0305: "UNITS"}


def _real8(b: bytes) -> float:
    sign = -1 if b[0] & 0x80 else 1
    exp = (b[0] & 0x7F) - 64
    mant = int.from_bytes(b[1:8], "big") / float(1 << 56)
    return sign * mant * 16.0 ** exp


def read_gds_cell(path: Path) -> dict:
    data = path.read_bytes()
    i, units, cur, shapes, labels = 0, None, None, [], []
    while i + 4 <= len(data):
        n, rt = struct.unpack(">HH", data[i:i + 4])
        if n < 4:
            break
        body = data[i + 4:i + n]
        name = _REC.get(rt)
        if name == "UNITS":
            units = _real8(body[8:16])  # metres per database unit
        elif name in ("BOUNDARY", "TEXT"):
            cur = {"kind": name}
        elif name == "LAYER" and cur is not None:
            cur["layer"] = struct.unpack(">h", body[:2])[0]
        elif name == "XY" and cur is not None:
            v = struct.unpack(">" + "i" * (len(body) // 4), body)
            cur["xy"] = [(v[k] * units * 1e6, v[k + 1] * units * 1e6) for k in range(0, len(v), 2)]
        elif name == "STRING" and cur is not None:
            cur["text"] = body.rstrip(b"\0").decode()
        elif name == "ENDEL" and cur is not None:
            (shapes if cur["kind"] == "BOUNDARY" else labels).append(cur)
            cur = None
        i += n
    return {"shapes": shapes, "labels": labels}


def freepdk45_layers(tech_py: Path) -> dict:
    """layer["name"] = (gds, datatype) entries of OpenRAM's FreePDK45 tech.py, as name -> gds layer number."""
    return {m.group(1): int(m.group(2))
            for m in re.finditer(r'layer\["(\w+)"\]\s*=\s*\((\d+),\s*(\d+)\)', tech_py.read_text())}


def cell_geometry(cell_gds: Path, layer_map: dict) -> dict:
    g = read_gds_cell(cell_gds)
    if "boundary" not in layer_map:
        raise ValueError("--openram-tech: technology layer map missing boundary")
    bnd = [s for s in g["shapes"] if s.get("layer") == layer_map["boundary"]]
    if len(bnd) != 1:
        raise ValueError(f"{cell_gds}: expected one boundary shape, found {len(bnd)}")
    xs = [p[0] for p in bnd[0]["xy"]]
    ys = [p[1] for p in bnd[0]["xy"]]
    inv = {}
    for k, v in layer_map.items():
        inv.setdefault(v, k)
    pins = {lab["text"]: inv.get(lab["layer"], str(lab["layer"])) for lab in g["labels"]}
    if not {"bl", "br", "wl"}.issubset(pins):
        raise ValueError("--openram-tech: bitcell GDS missing bitline or wordline labels")
    return {"width_um": round(max(xs) - min(xs), 6), "height_um": round(max(ys) - min(ys), 6),
            "pin_layers": {k: pins[k] for k in ("bl", "br", "wl") if k in pins},
            "source": f"OpenRAM 1.2.48 freepdk45 gds_lib/{cell_gds.name}: boundary layer {layer_map['boundary']} "
                      "(the pitch OpenRAM tiles the array at); pin labels' layers",
            "sha256": hashlib.sha256(cell_gds.read_bytes()).hexdigest()}


# -------------------------------------------------------------------------------------------------------------
# Netlist
# -------------------------------------------------------------------------------------------------------------

def _subckts(text: str) -> dict:
    return {m.group(1): m.group(0) for m in re.finditer(r"^\.SUBCKT (\S+)\n.*?^\.ENDS[^\n]*", text, re.S | re.M)}


def _instances(body: str):
    """(name, nodes, master, first line, end line) of each X instance (OpenRAM writes '+ ' continuation lines)."""
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("X"):
            toks, j = lines[i].split(), i + 1
            name, toks = toks[0], toks[1:]
            while j < len(lines) and lines[j].startswith("+"):
                toks += lines[j][1:].split()
                j += 1
            if len(toks) < 2:
                raise ValueError(f"--netlist: incomplete instance {name!r}")
            yield name, toks[:-1], toks[-1], i, j
            i = j
        else:
            i += 1


CELLS = ("cell_1rw", "dummy_cell_1rw", "replica_cell_1rw")
MODEL_CARDS = ("PMOS_VTG.inc", "NMOS_VTG.inc")


def netlist_counts(text: str, top: str) -> dict:
    sub = _subckts(text)
    array_name, bank_name = f"{top}_bitcell_array", f"{top}_bank"
    for name in (array_name, bank_name):
        if name not in sub:
            raise ValueError(f"--netlist/--top: expected subcircuit {name!r}")
    instances = {name: list(_instances(body)) for name, body in sub.items()}
    matches = [re.fullmatch(r"Xbit_r(\d+)_c(\d+)", name) for name, *_ in instances[array_name]]
    if not matches or any(m is None for m in matches):
        raise ValueError(f"--netlist.{array_name}: expected cell instance names Xbit_r<row>_c<column>")
    coords = {(int(m[1]), int(m[2])) for m in matches}
    rows, cols = max(r for r, _ in coords) + 1, max(c for _, c in coords) + 1
    if len(matches) != len(coords) or len(coords) != rows * cols:
        raise ValueError(f"--netlist.{array_name}: expected one cell per row and column")
    extra_rows, extra_cols = [], []
    uses = Counter(x[2] for body in instances.values() for x in body)
    for name, body in instances.items():
        cells = [x for x in body if x[2] in CELLS]
        if any(len(x[1]) < 3 for x in cells):
            raise ValueError(f"--netlist.{name}: cell instances require bitline and wordline ports")
        if name == array_name or len(cells) < 2:
            continue
        if len({x[1][2] for x in cells}) == 1:
            extra_rows.append(name)
        elif len({x[1][0] for x in cells}) == 1:
            extra_cols.append(name)

    ctrl = sorted({n for _, nodes, master, *_ in instances[bank_name] if master.endswith("_port_data")
                   for n in nodes if re.fullmatch(r"(s_en0|p_en_bar0|w_en0|sel0_\d+)", n)})
    return {"rows": rows, "cols": cols, "cells_per_bitline": rows + sum(uses[s] for s in extra_rows),
            "cells_per_wordline": cols + sum(uses[s] for s in extra_cols), "extra_row_subckts": extra_rows,
            "extra_col_subckts": extra_cols, "column_spanning_control_nets": ctrl}


def _rewrite(body: str, cell_re: str, row_of, col_of, wl_ladder: bool) -> str:
    lines, out, k = body.splitlines(), [], 0
    for name, nodes, master, i0, i1 in _instances(body):
        out.extend(lines[k:i0])
        m = re.match(cell_re, name)
        if m and master in ("cell_1rw", "replica_cell_1rw"):
            r, c = row_of(m), col_of(m)
            nodes = [f"{nodes[0]}_w{r}", f"{nodes[1]}_w{r}", (f"{nodes[2]}_w{c}" if wl_ladder else nodes[2])] + nodes[3:]
        out += [name, "+ " + " ".join(nodes), "+ " + master]
        k = i1
    out.extend(lines[k:])
    return "\n".join(out)


def _ladder(net: str, n: int, r_ohm: float, c_ff: float, lumped_cells: int) -> list:
    out, prev = [], net
    for i in range(n):
        node = f"{net}_w{i}"
        out += [f"Rw_{node} {prev} {node} {r_ohm:.6g}", f"Cw_{node} {node} gnd {c_ff * 1e-15:.6g}"]
        prev = node
    if lumped_cells > 0:
        out.append(f"Cx_{net} {net} gnd {lumped_cells * c_ff * 1e-15:.6g}")
    return out


def insert_wires(text: str, top: str, seg: dict, counts: dict, bitlines_only: bool = False) -> str:
    """Distributed bitline/wordline RC in the main array and the replica column; the rest lumped (module doc).
    ``bitlines_only``: the bitline and replica-bitline ladders alone (no wordline ladder, no control-net load), to
    split the wire variant's increment between the bitlines and the rest."""
    sub = _subckts(text)
    rows, cols = counts["rows"], counts["cols"]
    rb, cb, rw, cw = seg["bl_r_ohm"], seg["bl_c_ff"], seg["wl_r_ohm"], seg["wl_c_ff"]
    arr = f"{top}_bitcell_array"
    body = _rewrite(sub[arr], r"Xbit_r(\d+)_c(\d+)", lambda m: int(m.group(1)), lambda m: int(m.group(2)),
                    not bitlines_only)
    lad = []
    for c in range(cols):
        for net in (f"bl_0_{c}", f"br_0_{c}"):
            lad += _ladder(net, rows, rb, cb, counts["cells_per_bitline"] - rows)
    for r in range(rows):
        lad += _ladder(f"wl_0_{r}", cols, rw, cw, counts["cells_per_wordline"] - cols) if not bitlines_only else []
    text = text.replace(sub[arr], body.replace(f".ENDS {arr}", "\n".join(lad) + f"\n.ENDS {arr}"))
    rep = f"{top}_replica_column"
    if rep in sub:
        n_rep = sum(1 for x in _instances(sub[rep]) if x[2] == "replica_cell_1rw")
        rbody = _rewrite(sub[rep], r"Xrbc_(\d+)", lambda m: int(m.group(1)), lambda m: 0, False)
        lad = []
        for net in ("bl_0_0", "br_0_0"):
            lad += _ladder(net, n_rep, rb, cb, counts["cells_per_bitline"] - n_rep)
        text = text.replace(sub[rep], rbody.replace(f".ENDS {rep}", "\n".join(lad) + f"\n.ENDS {rep}"))
    if bitlines_only:
        return text
    bank = f"{top}_bank"
    bbody = _subckts(text)[bank]
    caps = [f"Cctl_{n} {n} gnd {seg['ctrl_c_ff'] * 1e-15:.6g}" for n in counts["column_spanning_control_nets"]]
    return text.replace(bbody, bbody.replace(f".ENDS {bank}", "\n".join(caps) + f"\n.ENDS {bank}"))


def top_ports(text: str, top: str) -> list:
    m = re.search(rf"^\.SUBCKT {re.escape(top)}\n((?:\+.*\n)+)", text, re.M)
    if not m:
        raise ValueError(f"--netlist.{top}: expected a continued top-level port list")
    ports = " ".join(l[1:] for l in m.group(1).splitlines()).split()
    groups = {prefix: [p for p in ports if p.startswith(prefix)] for prefix in ("addr0", "din0", "dout0")}
    for prefix, group in groups.items():
        if not group or any(p != f"{prefix}[{i}]" for i, p in enumerate(group)):
            raise ValueError(f"--netlist.{top}.{prefix}: expected contiguous vector ports starting at index 0")
    if (len(ports) != len(set(ports)) or not {"clk0", "csb0", "web0", "vdd", "gnd"}.issubset(ports)
            or len(groups["din0"]) != len(groups["dout0"])):
        raise ValueError(f"--netlist.{top}: expected a single-port read/write SRAM interface")
    return ports


# -------------------------------------------------------------------------------------------------------------
# Bench
# -------------------------------------------------------------------------------------------------------------

SEQ = [("idle", None, None), ("idle", None, None), ("w", "a1", "P"), ("w", "a2", "nP"), ("r", "a1", None),
       ("r", "a2", None), ("r", "a1", None), ("r", "a2", None), ("w", "a1", "nP"), ("w", "a2", "P"),
       ("r", "a1", None), ("r", "a2", None), ("idle", None, None)]


def bench(netlist: Path, top: str, ports: list, models: list, period_ns: float, edge_ps: float, vdd: float,
          window_shift: float, temp_c: float, dout_load_ff: float) -> tuple:
    din = [p for p in ports if p.startswith("din0")]
    addr = [p for p in ports if p.startswith("addr0")]
    dout = [p for p in ports if p.startswith("dout0")]
    W, A = len(din), len(addr)
    a_val = {"a1": (1 << A) - 1, "a2": 0}
    pat = {"P": [b % 2 for b in range(W)], "nP": [1 - b % 2 for b in range(W)]}
    T, e, n = period_ns, edge_ps / 1000.0, len(SEQ)
    t_rise = [(k + 1) * T for k in range(n)]           # rising edge that registers cycle k
    t_set = [t - T / 2 for t in t_rise]                 # its inputs change at the falling edge before it

    def pwl(values):
        pts, cur = [(0.0, values[0])], values[0]
        for k, v in enumerate(values):
            if v != cur:
                pts += [(t_set[k], cur), (t_set[k] + e, v)]
                cur = v
        return "PWL(" + " ".join(f"{t:.6g}n {v * vdd:.6g}" for t, v in pts) + ")"

    av, dv, la, ld = [], [], 0, pat["P"]
    for op, a, d in SEQ:
        la = a_val[a] if a else la
        ld = pat[d] if d else ld
        av.append(la)
        dv.append(ld)
    sig = {p: pwl([(x >> b) & 1 for x in av]) for b, p in enumerate(addr)}
    sig.update({p: pwl([d[b] for d in dv]) for b, p in enumerate(din)})
    sig["csb0"] = pwl([1 if op == "idle" else 0 for op, _, _ in SEQ])
    sig["web0"] = pwl([0 if op == "w" else 1 for op, _, _ in SEQ])
    t_end = (n + 1 + max(0.0, window_shift + 0.25)) * T + e
    clk = f"PULSE(0 {vdd} {T - e / 2:.6g}n {e:.6g}n {e:.6g}n {T / 2 - e:.6g}n {T:.6g}n)"
    L = [f"* intra-macro wire bench: T={T}n edge={edge_ps}ps window_shift={window_shift}T", f".TEMP {temp_c:g}"]
    L += [f'.include "{m}"' for m in models] + [f'.include "{netlist}"', f"Vvdd vdd 0 {vdd}"]
    L.append("Xsram " + " ".join(re.sub(r"[\[\]]", "_", p).rstrip("_") for p in ports) + f" {top}")
    nm = {p: re.sub(r"[\[\]]", "_", p).rstrip("_") for p in ports}
    for p in ports:
        if p in sig:
            L.append(f"V{nm[p]} {nm[p]} 0 {sig[p]}")
    L.append(f"Vclk0 clk0 0 {clk}")
    for p in dout:
        L.append(f"CL_{nm[p]} {nm[p]} 0 {dout_load_ff}f")
    meas, mem, exp = {}, {}, {}
    for k, (op, a, d) in enumerate(SEQ):
        t0, t1 = t_rise[k] + window_shift * T, t_rise[k] + T + window_shift * T
        L.append(f".meas tran q{k} INTEG i(vvdd) from={t0:.6g}n to={t1:.6g}n")
        # A second integration window moved by T/4 on the same waveform.
        L.append(f".meas tran qs{k} INTEG i(vvdd) from={t0 + T / 4:.6g}n to={t1 + T / 4:.6g}n")
        meas[f"q{k}"] = {"cycle": k, "op": op, "addr": a, "data": d, "from_ns": t0, "to_ns": t1}
        if op == "w":
            mem[a] = pat[d][0]
        elif op == "r":
            exp[k] = mem[a]
            if exp[k] == 0:
                fall_ns = t_rise[k] + T / 2
                L.append(f".meas tran d{k} TRIG v(clk0) VAL={vdd / 2} FALL=1 TD={t_rise[k]:.9g}n "
                         f"TARG v({nm[dout[0]]}) VAL={vdd / 2} FALL=1 TD={fall_ns:.9g}n")
                L.append(f".meas tran pre{k} FIND v({nm[dout[0]]}) AT={fall_ns:.9g}n")
            L.append(f".meas tran v{k} FIND v({nm[dout[0]]}) AT={t_rise[k] + 0.95 * T:.6g}n")
            for net in ("bl_0_0", "br_0_0"):
                L.append(f".meas tran {net}_min{k} MIN v(xsram.xbank0.{net}) from={t_rise[k]:.6g}n "
                         f"to={t_rise[k] + T:.6g}n")
    L += [".options klu", ".OPTIONS POST=1 RELTOL=0.001 method=gear", f".TRAN 10p {t_end:.6g}n 0n 10p UIC", ".end"]
    return "\n".join(L) + "\n", {"t_rise_ns": t_rise, "meas": meas, "expected_dout0": exp, "end_ns": t_end, "delay_reference": "falling_edge"}


def ngspice_version() -> str:
    out = subprocess.run(["ngspice", "-v"], capture_output=True, text=True, timeout=30).stdout
    return next((l.strip("* ").split(" :")[0] for l in out.splitlines() if "ngspice-" in l), "")


def cell_read_current(openram_tech: Path, netlist_text: str, vdd: float, temp_c: float) -> dict:
    """DC read current of the bitcell: its access NMOS in series with the pull-down of the side storing 0, the other
    storage node held at VDD and the wordline at VDD, swept over the bitline voltage from VDD to VDD/2 (the
    discharge a replica bitline makes before the sense-enable inverter trips). Devices and sizes are the cell's own
    (the cell_1rw subcircuit of the generated netlist)."""
    match = re.search(r"^\.SUBCKT cell_1rw\b.*?^\.ENDS", netlist_text, re.S | re.M)
    if not match:
        raise ValueError("--netlist: expected cell_1rw subcircuit")
    sub = match.group(0)
    dev = {m.group(1): (m.group(2), m.group(3), m.group(4)) for m in
           re.finditer(r"^(M\w+) .*? (NMOS_VTG|PMOS_VTG) W=([0-9.]+)n L=([0-9.]+)n", sub, re.M)}
    acc = next((v for k, v in dev.items() if re.search(rf"^{k} bl wl Q ", sub, re.M)), None)
    pd = next((v for k, v in dev.items() if re.search(rf"^{k} Q Q_bar gnd ", sub, re.M)), None)
    if acc is None or pd is None:
        raise ValueError("--netlist.cell_1rw: expected access and pull-down MOS devices")
    models = [openram_tech / "models" / "tran_models" / "models_nom" / f for f in ("NMOS_VTG.inc", "PMOS_VTG.inc")]
    steps = 10
    cir = "\n".join(["* bitcell read current", f".TEMP {temp_c:g}"] + [f'.include "{m}"' for m in models] + [
        f"Vbl bl 0 {vdd}", f"Vwl wl 0 {vdd}", f"Vqb qb 0 {vdd}",
        f"Macc bl wl q 0 {acc[0]} W={acc[1]}n L={acc[2]}n", f"Mpd q qb 0 0 {pd[0]} W={pd[1]}n L={pd[2]}n",
        f".dc Vbl {vdd} {vdd / 2} {-vdd / 2 / steps}", ".control", "run", "print -i(vbl) v(q)", ".endc", ".end"]) + "\n"
    p = subprocess.run(["ngspice", "-b"], input=cir, capture_output=True, text=True, timeout=120)
    pts = [(float(a), float(b), float(c)) for a, b, c in
           re.findall(r"^\d+\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", p.stdout, re.M)]
    if p.returncode or len(pts) != steps + 1:
        raise RuntimeError(f"ngspice cell-current sweep returned {len(pts)} points:\n{p.stdout[-2000:]}")
    i = [b for _, b, _ in pts]
    # Record arithmetic current for the archive. Delay uses the integral of reciprocal current.
    mean = (sum(i) - (i[0] + i[-1]) / 2) / steps
    return {"vdd": vdd, "temp_c": temp_c, "access": {"model": acc[0], "w_nm": float(acc[1]), "l_nm": float(acc[2])},
            "pull_down": {"model": pd[0], "w_nm": float(pd[1]), "l_nm": float(pd[2])},
            "sweep": [{"v_bl": a, "i_ua": b * 1e6, "v_q": c} for a, b, c in pts], "i_mean_ua": mean * 1e6,
            "ngspice_version": ngspice_version(),
            "netlist": cir.replace(str(models[0].parent) + "/", "<openram freepdk45 models_nom>/")}


def parse_meas(log: str) -> dict:
    return {m.group(1).lower(): float(m.group(2)) for m in re.finditer(r"^(\w+)\s*=\s*([-+0-9.eE]+)", log, re.M)}


def measurements_complete(cycles, period_ns, vdd):
    def finite(row, *fields):
        return all(type(row.get(k)) in (float, int) and math.isfinite(row[k]) for k in fields)

    for row in cycles:
        if not finite(row, "energy_pj", "energy_pj_window_plus_quarter"):
            return False
        if row["op"] == "r":
            if not row.get("correct") or not finite(row, "bl_min", "br_min"):
                return False
            if row["expected"] == 0 and (not finite(row, "clk_to_dout_ns", "dout0_at_fall")
                                         or not 0 < row["clk_to_dout_ns"] < period_ns / 2
                                         or row["dout0_at_fall"] <= vdd / 2):
                return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--openram-tech", type=Path, required=True,
                    help="OpenRAM 1.2.48's openram/technology/freepdk45 directory (gds_lib, tech/tech.py, models)")
    ap.add_argument("--netlist", type=Path, required=True, help="OpenRAM netlist (<name>.sp)")
    ap.add_argument("--top", required=True)
    ap.add_argument("--macro", help="the macro's name in data/openram/freepdk45.json (default: from --top, 1rw)")
    ap.add_argument("--out", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--geometry-only", action="store_true")
    mode.add_argument("--cell-current", action="store_true", help="write the bitcell's DC read current sweep")
    ap.add_argument("--segments", type=Path, help="per-cell wire R and C (memory_depth.py --segments)")
    ap.add_argument("--variant", choices=["base", "wire", "wire_bl"], default="wire")
    ap.add_argument("--period-ns", type=float)
    ap.add_argument("--edge-ps", type=float, default=5.0)
    ap.add_argument("--window-shift", type=float, default=0.0)
    ap.add_argument("--vdd", type=float, default=1.0)
    ap.add_argument("--temp-c", type=float, default=25.0)
    ap.add_argument("--dout-load-ff", type=float, default=0.2091, help="bench output load in fF (default: %(default)s)")
    ap.add_argument("--timeout-s", type=int, default=10800, help="maximum transient wall time in seconds")
    ap.add_argument("--prepare-only", action="store_true", help="write inputs without running the transient")
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        ap.exit(2, f"intra-macro wiring: {exc}\n")


def _run(a):
    if not a.geometry_only:
        if not math.isfinite(a.vdd) or a.vdd <= 0:
            raise ValueError("--vdd: expected a positive finite voltage")
        if not math.isfinite(a.temp_c) or a.temp_c <= -273.15:
            raise ValueError("--temp-c: expected a finite temperature above absolute zero")
    seg = None
    if not (a.geometry_only or a.cell_current):
        if a.period_ns is None or not math.isfinite(a.period_ns) or a.period_ns <= 0:
            raise ValueError("--period-ns: a positive finite period is required for transient analysis")
        if not 0 < a.edge_ps < a.period_ns * 500:
            raise ValueError("--edge-ps: expected a positive edge shorter than half the clock period")
        if not -1 <= a.window_shift <= 0.75:
            raise ValueError("--window-shift: use a fraction from -1 to 0.75 so active windows fit the transient")
        if not math.isfinite(a.dout_load_ff) or a.dout_load_ff < 0:
            raise ValueError("--dout-load-ff: expected a nonnegative finite capacitance")
        if a.variant != "base":
            if a.segments is None:
                raise ValueError("--segments: required for wire and wire_bl variants")
            seg = json.loads(a.segments.read_text())
            for key in ("bl_r_ohm", "bl_c_ff", "wl_r_ohm", "wl_c_ff", "ctrl_c_ff"):
                value = seg.get(key) if isinstance(seg, dict) else None
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"--segments.{key}: expected a positive finite value")
    if not (a.geometry_only or a.prepare_only) and not shutil.which("ngspice"):
        raise ValueError("ngspice: executable is required on PATH for simulation")
    if a.timeout_s <= 0:
        raise ValueError("--timeout-s: expected a positive number of seconds")
    if a.prepare_only and (a.cell_current or a.geometry_only):
        raise ValueError("--prepare-only: requires transient analysis")
    a.out.mkdir(parents=True, exist_ok=True)
    text = a.netlist.read_text()
    subcircuits = _subckts(text)
    for name in (a.top, f"{a.top}_bitcell_array"):
        if name not in subcircuits:
            raise ValueError(f"--netlist/--top: expected subcircuit {name!r}")
    geo = cell_geometry(a.openram_tech / "gds_lib" / "cell_1rw.gds", freepdk45_layers(a.openram_tech / "tech" / "tech.py"))
    macro = a.macro or ("freepdk45_" + a.top.removeprefix("sram_") + "_b1_1rw")
    record = {"macro": macro, "netlist": a.netlist.name, "netlist_sha256": hashlib.sha256(text.encode()).hexdigest(), "top": a.top,
              "cell": geo, "counts": netlist_counts(text, a.top)}
    if a.cell_current:
        rec = cell_read_current(a.openram_tech, text, a.vdd, a.temp_c)
        (a.out / "cell_read_current.json").write_text(json.dumps(rec, indent=1))
        print(f"mean read current {rec['i_mean_ua']:.2f} uA over {a.vdd} -> {a.vdd / 2} V")
        return 0
    if a.geometry_only:
        (a.out / "geometry.json").write_text(json.dumps(record, indent=1))
        print(json.dumps(record, indent=1))
        return 0
    ports = top_ports(text, a.top)
    model_dir = a.openram_tech / "models" / "tran_models" / "models_nom"
    models = [(model_dir / name).resolve() for name in MODEL_CARDS]
    card_sha256 = {model.name: hashlib.sha256(model.read_bytes()).hexdigest() for model in models}
    tool_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stimulus_id, info = bench(Path("sram.sp"), a.top, ports, [model.name for model in models],
                              a.period_ns, a.edge_ps, a.vdd, a.window_shift, a.temp_c, a.dout_load_ff)
    setup = {"period_ns": a.period_ns, "edge_ps": a.edge_ps, "window_shift": a.window_shift, "vdd": a.vdd,
             "temp_c": a.temp_c, "dout_load_ff": a.dout_load_ff, "card_sha256": card_sha256,
             "bench_sha256": hashlib.sha256(stimulus_id.encode()).hexdigest(), "tool_sha256": tool_sha256,
             "timeout_s": a.timeout_s}
    provenance = {**record, **setup, "variant": a.variant, "segments": seg}
    run_id = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    directory = (a.out / f"{a.variant}-{run_id}").resolve()
    directory.mkdir(exist_ok=False)
    nl = directory / "sram.sp"
    nl.write_text(insert_wires(text, a.top, seg, record["counts"], a.variant == "wire_bl") if seg else text)
    for model in models:
        model_copy = directory / model.name
        shutil.copyfile(model, model_copy)
        if hashlib.sha256(model_copy.read_bytes()).hexdigest() != card_sha256[model.name]:
            raise ValueError(f"model card changed while staging: {model.name}")
    deck = directory / "bench.cir"
    deck.write_text(stimulus_id)
    provenance.update(deck_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(), run_id=run_id,
                      inserted_netlist_sha256=hashlib.sha256(nl.read_bytes()).hexdigest(), stimulus=info,
                      command=["ngspice", "-b", deck.name])
    receipt = directory / "receipt.json"
    receipt.write_text(json.dumps({**provenance, "status": "prepared"}, indent=1) + "\n")
    if a.prepare_only:
        print(directory)
        return 0
    t0 = time.time()
    try:
        p = subprocess.run(provenance["command"], cwd=directory, capture_output=True, text=True, timeout=a.timeout_s)
    except subprocess.TimeoutExpired:
        receipt.write_text(json.dumps({**provenance, "status": "timed out", "bench_ok": False}, indent=1) + "\n")
        raise
    (directory / "bench.log").write_text(p.stdout + p.stderr)
    m = parse_meas(p.stdout)
    cyc = []
    for key, mm in info["meas"].items():
        k, q = mm["cycle"], m.get(key)
        qs = m.get(f"qs{k}")
        row = {**mm, "energy_pj": (-q * a.vdd * 1e12 if q is not None else None),
               "energy_pj_window_plus_quarter": (-qs * a.vdd * 1e12 if qs is not None else None)}
        if mm["op"] == "r":
            d = m.get(f"d{k}")
            row.update(clk_to_dout_ns=(d * 1e9 if d is not None else None), dout0=m.get(f"v{k}"),
                       expected=info["expected_dout0"][k], dout0_at_fall=m.get(f"pre{k}"), bl_min=m.get(f"bl_0_0_min{k}"), br_min=m.get(f"br_0_0_min{k}"))
            row["correct"] = row["dout0"] is not None and abs(row["dout0"] - a.vdd * row["expected"]) < 0.25 * a.vdd
        cyc.append(row)
    bench_ok = p.returncode == 0 and measurements_complete(cyc, a.period_ns, a.vdd)
    res = {**provenance, "wall_s": round(time.time() - t0, 1), "returncode": p.returncode,
           "bench_ok": bench_ok, "status": "complete" if bench_ok else "failed",
           "ngspice_version": ngspice_version(), "cycles": cyc, "raw": m}
    receipt.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("variant", "period_ns", "wall_s", "returncode", "bench_ok")}))
    for r in cyc:
        print(r["cycle"], r["op"], r["addr"], r["energy_pj"], r.get("clk_to_dout_ns"), r.get("correct"))
    return 0 if bench_ok else 1


if __name__ == "__main__":
    sys.exit(main())
