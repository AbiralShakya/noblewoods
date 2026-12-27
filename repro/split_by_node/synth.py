"""The INT8 and the BF16 multiply-add (mac.v) mapped by yosys to NanGate45, ASAP7 and ASAP5 (docs/results/split_by_node.md).

    python repro/split_by_node/synth.py --kits DIR --nangate FILE.lib --four DIR      about a minute; writes synth.json

"library": every cell the flow may use, full adders kept. "four": inverter, NAND2, NOR2 and flip-flop alone, which is all ASAP5 is released with. Synthesis without placement or wires. ``slowest`` times the
mapped netlist from the Liberty tables (typical, 25 C; pins only, register times left out), the same way for each library: abc's own timer stops with a fault on a library without a buffer. DIR/asap7 holds the kit's Liberty files, --four the files cells.py writes."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOUR = {"nangate45": ("INV_X1", "NAND2_X1", "NOR2_X1", "DFF_X1"), "asap7": ("INVx1_ASAP7_75t_R", "NAND2xp5_ASAP7_75t_R", "NOR2xp33_ASAP7_75t_R", "DFFHQNx1_ASAP7_75t_R")}


def only(text, cells):
    """A Liberty text with these cells and no others."""
    out, at, seen = [], 0, set()
    for m in re.finditer(r"^\s*cell\s*\(\s*\"?([\w]+)\"?\s*\)\s*\{", text, re.M):
        if m.start() < at:
            continue
        depth, i = 1, m.end()
        while depth:
            j = re.compile(r"[{}]").search(text, i)
            depth += 1 if j[0] == "{" else -1
            i = j.end()
        out.append(text[at:m.start()])
        if m[1] in cells:
            out.append(text[m.start():i])
            seen.add(m[1])
        at = i
    return "".join(out) + text[at:], seen


def merged(files, cells):
    """One Liberty file with these cells, from a kit that spreads its library over several."""
    first, body = None, []
    for f in files:
        text, seen = only(f.read_text(), cells)
        if not seen:
            continue
        if first is None:
            first = text
        else:
            body.append("\n".join(cell(f.read_text(), c) for c in seen))
    end = first.rstrip().rfind("}")
    return first[:end] + "\n".join(body) + "\n}\n"


def cell(text, name):
    m = re.search(rf"^\s*cell\s*\(\s*\"?{name}\"?\s*\)\s*\{{", text, re.M)
    depth, i = 1, m.end()
    while depth:
        j = re.compile(r"[{}]").search(text, i)
        depth += 1 if j[0] == "{" else -1
        i = j.end()
    return text[m.start():i]


def group(text, start):
    """The text between the braces that open at or after ``start``, and where they close."""
    i = text.index("{", start) + 1
    at, depth = i, 1
    while depth:
        j = re.compile(r"[{}]").search(text, i)
        depth += 1 if j[0] == "{" else -1
        i = j.end()
    return text[at:i - 1], i


def groups(text, kind):
    at = 0
    while m := re.compile(rf"\b{kind}\s*\(\s*\"?([^()\"]*?)\"?\s*\)\s*\{{").search(text, at):
        body, at = group(text, m.start())
        yield m[1], body


@lru_cache(None)
def opened(path):
    """A Liberty file's text, the cells in it, and where the first one starts."""
    text = Path(path).read_text()
    found = list(re.finditer(r"^\s*cell\s*\(\s*\"?(\w+)", text, re.M))
    return text, {m[1] for m in found}, found[0].start()


@lru_cache(None)
def timing_of(path, name):
    """A cell's pin capacitances in fF and its arcs in ps: [(from, to, sense, {edge: (delay table, slew table)})]."""
    text, names, first = opened(path)
    if name not in names:
        return None
    unit = {"1ns": 1e3, "1ps": 1.0, "10ps": 10.0, "100ps": 100.0}[re.search(r"time_unit\s*:\s*\"?(\w+)", text)[1]]
    q, what = re.search(r"capacitive_load_unit\s*\(\s*([\d.]+)\s*,\s*\"?(\w+)", text).groups()
    farad = float(q) * {"ff": 1.0, "pf": 1e3}[what.lower()]
    templates = {n: b for n, b in groups(text[:first], "lu_table_template")}
    nums = lambda t: [float(x) for x in re.findall(r"[-+\d.eE]+", t)]

    def table(body, template):
        axis = lambda k: nums(re.search(rf"index_{k}\s*\(\s*\"([^\"]*)", body if f"index_{k}" in body else templates[template])[1])
        load_first = "output_net" in (re.search(r"variable_1\s*:\s*(\w+)", templates.get(template, "")) or [0, ""])[1]
        x, y = axis(1), axis(2)
        v = nums(re.search(r"values\s*\((.*?)\)\s*;", body, re.S)[1].replace("\\", " "))
        rows = [v[i * len(y):(i + 1) * len(y)] for i in range(len(x))]
        if load_first:
            x, y, rows = y, x, [list(r) for r in zip(*rows)]
        return [a * unit for a in x], [b * farad for b in y], [[c * unit for c in r] for r in rows]
    caps, arcs = {}, []
    for pin, body in groups(cell(text, name), "pin"):
        c = re.search(r"^\s*capacitance\s*:\s*([\d.eE+-]+)", body, re.M) or re.search(r"\bcapacitance\s*:\s*([\d.eE+-]+)", body)
        caps[pin] = float(c[1]) * farad if c else 0.0
        for _, t in groups(body, "timing"):
            source = re.search(r"related_pin\s*:\s*\"?(\w+)", t)[1]
            sense = (re.search(r"timing_sense\s*:\s*\"?(\w+)", t) or [0, "non_unate"])[1]
            got = {}
            for edge, d, sl in (("r", "cell_rise", "rise_transition"), ("f", "cell_fall", "fall_transition")):
                pair = [next(((n, b) for n, b in groups(t, k)), None) for k in (d, sl)]
                if all(pair):
                    got[edge] = tuple(table(b, n) for n, b in pair)
            if got:
                arcs.append((source, pin, sense, got))
    return caps, arcs



def look(t, slew, load):
    """Straight between the table's points and straight on past its ends."""
    x, y, v = t
    i, j = min(max(sum(a <= slew for a in x) - 1, 0), len(x) - 2), min(max(sum(b <= load for b in y) - 1, 0), len(y) - 2)
    p, q = (slew - x[i]) / (x[i + 1] - x[i]), (load - y[j]) / (y[j + 1] - y[j])
    return (1 - p) * ((1 - q) * v[i][j] + q * v[i][j + 1]) + p * ((1 - q) * v[i + 1][j] + q * v[i + 1][j + 1])


def slowest(netlist, libs, top, slew=20.0, load=1.0):
    """Longest path between registers, ps, in a yosys JSON netlist, and its cells. Every operand edge arrives with ``slew``; a result drives ``load`` fF and its register."""
    sys.setrecursionlimit(20000)
    cells = netlist["modules"][top]["cells"]
    lib = lambda kind: next(r for r in (timing_of(str(l), kind) for l in libs) if r)
    pins, drive, ends = {}, {}, set()
    for c in cells.values():
        caps, arcs = lib(c["type"])
        flop = "DFF" in c["type"]
        for pin, (bit,) in c["connections"].items():
            pins[bit] = pins.get(bit, 0.0) + caps.get(pin, 0.0)
            if flop and pin == "D":
                ends.add(bit)
        if not flop:
            for source, out, sense, got in arcs:
                if out in c["connections"] and source in c["connections"]:
                    drive.setdefault(c["connections"][out][0], []).append((c["connections"][source][0], sense, got))
    held = {}

    def arrival(bit):
        if bit in held:
            return held[bit]
        best = {"r": (0.0, slew, 0), "f": (0.0, slew, 0)} if bit not in drive else {"r": (-1.0, slew, 0), "f": (-1.0, slew, 0)}
        for source, sense, got in drive.get(bit, ()):
            come = arrival(source)
            for edge, (d, s) in got.items():
                other = "f" if edge == "r" else "r"
                for e in ((other,) if sense == "negative_unate" else (edge,) if sense == "positive_unate" else ("r", "f")):
                    t0, s0, n = come[e]
                    c = pins.get(bit, 0.0) + (load if bit in ends else 0.0)
                    t = t0 + look(d, s0, c)
                    if t > best[edge][0]:
                        best[edge] = (t, max(look(s, s0, c), 1.0), n + 1)
        held[bit] = best
        return best
    return max((v for b in ends for v in arrival(b).values()), key=lambda v: v[0])


def synth(job):
    name, libs, top, adders, dont, drive, load, target = job
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "c.txt").write_text(f"set_driving_cell {drive}\nset_load {load}\n")
        size = (f"upsize -D {target}; dnsize -D {target}" if target == 1 else "") if "library" in name else ""
        (Path(tmp) / "abc.script").write_text(f"strash; ifraig; scorr; dc2; dc2; strash; dch -f; map {'-a' if target > 1 else '-B 0.9'}; topo; {size}\n")
        l = " ".join(f"-liberty {x}" for x in libs)
        dn = " ".join(f"-dont_use {d}" for d in dont)
        fa = f"extract_fa -fa; techmap -map {adders}; " if adders else ""
        flop = next((x for x in libs if "SEQ" in str(x)), libs[0])
        run = (f"read_verilog -sv {HERE / 'mac.v'}; synth -top {top} -noabc; flatten; opt -full; {fa}techmap; opt -fast -purge; dfflibmap -liberty {flop} {dn}; "
               f"abc -script {tmp}/abc.script -constr {tmp}/c.txt {l} {dn}; opt_clean -purge; stat {l}; write_json {tmp}/n.json")
        out = subprocess.run(["nice", "-n", "10", "yosys", "-p", run], capture_output=True, text=True)
        area = re.findall(r"Chip area for (?:top )?module.*?:\s*([\d.]+)", out.stdout)
        if out.returncode or not area:
            raise RuntimeError(f"{name} {top}\n{out.stdout[-1500:]}\n{out.stderr[-800:]}")
        net = json.loads((Path(tmp) / "n.json").read_text())
    kinds = [c["type"] for c in net["modules"][top]["cells"].values()]
    delay, _, depth = slowest(net, libs, top)
    one = {k: next(float(re.search(r"\barea\s*:\s*([\d.]+)", cell(opened(str(x))[0], k))[1]) for x in libs if timing_of(str(x), k)) for k in set(kinds) if "DFF" in k}
    return {"library": name, "block": top, "asked": "fast" if target == 1 else "small", "area_um2": float(area[-1]), "register_um2": sum(one.get(k, 0.0) for k in kinds), "delay_ps": delay, "cells_on_path": depth,
            "cells": len(kinds), "registers": sum("DFF" in k for k in kinds)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kits", required=True, type=Path); ap.add_argument("--nangate", required=True, type=Path); ap.add_argument("--four", required=True, type=Path)
    a = ap.parse_args()
    seven = sorted((a.kits / "asap7").glob("*_RVT_TT_nldm_*.lib"))
    ng, a7 = a.four / "nangate45_four.lib", a.four / "asap7_four_published.lib"
    ng.write_text(only(a.nangate.read_text(), FOUR["nangate45"])[0])
    a7.write_text(merged(seven, FOUR["asap7"]))
    kinds = [("nangate45 library", [a.nangate], a.nangate.parents[1] / "cells_adders.v", ("TAPCELL*", "FILLCELL*", "AOI211_X1", "OAI211_X1"), "INV_X1", 3.0),
             ("asap7 library", seven, a.kits / "asap7/cells_adders_R.v", ("*x1p*", "*xp*", "SDF*", "ICG*", "DFFASRHQN*"), "INVx1_ASAP7_75t_R", 1.0),
             ("nangate45 four", [ng], None, (), "INV_X1", 3.0), ("asap7 four", [a7], None, (), "INVx1_ASAP7_75t_R", 1.0), ("asap7 four, simulated", [a.four / "asap7_four.lib"], None, (), "INV", 1.0),
             ("asap5 four, simulated", [a.four / "asap5_four.lib"], None, (), "INV", 1.0), ("asap7 four, simulated, wires in cells", [a.four / "asap7_four_wired.lib"], None, (), "INV", 1.0),
             ("asap5 four, simulated, wires in cells", [a.four / "asap5_four_wired.lib"], None, (), "INV", 1.0)]
    jobs = [(n, l, top, fa, dn, d, c, t) for n, l, fa, dn, d, c in kinds if all(Path(x).exists() for x in l) for top in ("int8_mac", "bf16_mac") for t in (1, 100000)]
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(synth, jobs))
    for r in rows:
        print(f"{r['library']:40s}{r['block']:10s}{r['asked']:6s}{r['area_um2']:10.3f} um2, registers {r['register_um2']:8.3f}{r['delay_ps']:9.1f} ps over {r['cells_on_path']} cells, {r['cells']} in all")
    (HERE / "synth.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
