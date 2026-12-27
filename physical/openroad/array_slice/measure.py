"""python3 measure.py FOLDER [routed]: area, wire and registers of a slice by what they belong to, from the netlist's own names (dump.tcl). Repeaters count to the net they repeat."""
import json, sys
from collections import defaultdict
out, stage = sys.argv[1], (sys.argv[2:] or ["routed"])[0]
PARTS = (("g_r[", "cell"), ("feed/", "activation skew"), ("g_ws[", "weight skew"), ("g_s[", "sums"), ("clkbuf", "clock"), ("clkload", "clock"), ("delaybuf", "clock"), ("TAPCELL", "tap"), ("PHY", "tap"), ("FILL", "fill"))
insts, nets, core = {}, [], None
routed = {x[1].replace("\\", ""): float(x[2]) for x in (line.split() for line in open(f"{out}/{stage}.len")) if x and x[0] == "drt:"}
for line in open(f"{out}/{stage}.tsv"):
    x = line.rstrip("\n").split("\t")
    if x[0] == "C": core = [float(v) for v in x[1:]]
    elif x[0] == "I": insts[x[1]] = (x[2], float(x[3]), x[4] == "1")
    else: nets.append((x[1], x[2], routed.get(x[1].replace("\\", ""), 0.0), x[4], [s for s in x[5:] if s]))


def owner(name):
    n = name.replace("\\", "")
    return next((g for start, g in PARTS if n.startswith(start)), "control")


repeater = lambda i: insts[i][0].startswith(("BUF_", "CLKBUF_", "INV_")) and "/" not in i and owner(i) == "control"
into, drives = {}, {}
for k, (_, _, _, d, sinks) in enumerate(nets):
    drives[d] = k
    for s in sinks:
        if repeater(s): into[s] = k
memo = {}
def source(k):
    """(part, driver's name) at the start of net k, through repeaters."""
    way = []
    while k not in memo:
        way.append(k); d = nets[k][3]
        if not d: memo[k] = ("pins", nets[k][0])
        elif repeater(d) and d in into and into[d] not in way: k = into[d]
        else: memo[k] = (owner(d), d)
    for w in way: memo[w] = memo[k]
    return memo[k]
def ends(k, seen=None):
    """Parts a net reaches, through repeaters."""
    r = set()
    for s in nets[k][4]: r |= ends(drives[s]) if repeater(s) and s in drives else {owner(s)}
    return r


def part(i):
    """What an instance belongs to; a repeater, to the part that drives it."""
    g = owner(i)
    return "repeaters, " + (source(drives[i])[0] if i in drives else g) if g == "control" and repeater(i) else g


area, count, flops, gates, wire = (defaultdict(float) for _ in range(5)); macros = 0.0
for i, (m, a, block) in insts.items():
    if block: macros += a; continue
    g = part(i)
    area[g] += a; count[g] += 1
    if m.startswith("DFF"): flops[g] += 1
    if m.startswith("CLKGATE"): gates[g] += 1
for k, (name, kind, length, d, sinks) in enumerate(nets):
    g, first = source(k)
    if kind == "CLOCK" or g == "clock" or (d and insts[d][0].startswith("CLKGATE")): where = "clock"
    else:
        to = ends(k); where = g
        if g == "weight skew": where = "weight bus" if "cell" in to else "weight skew"
        if g == "sums": where = "sum return" if ("cell" in to or "u_top" in first or "u_hold" in first) else "sums"
        if ".mem" in first: where = "sums, read lanes"
        if g == "cell" and "sums" in to: where = "sums, write lanes"
        if g == "sums" and "u_wd" in first: where = "sums, write lanes"
    wire[where] += length
show = lambda d, n=1: {k: round(v, n) for k, v in sorted(d.items())}
r = {"core_um": core, "core_mm2": core[0] * core[1] / 1e6, "macro_mm2": macros / 1e6, "cells_um2": round(sum(v for k, v in area.items() if k not in ("fill", "tap")), 1), "area_um2": show(area), "instances": show(count, 0),
     "flip_flops": show(flops, 0), "clock_gates": show(gates, 0), "wire_mm": {k: round(v / 1000, 2) for k, v in sorted(wire.items())}, "wire_mm_all": round(sum(wire.values()) / 1000, 1)}
json.dump({i: part(i) for i, x in insts.items() if not x[0].startswith(("FILL", "TAP"))}, open(f"{out}/parts.json", "w"))
json.dump(r, open(f"{out}/measure_{stage}.json", "w"), indent=1); print(json.dumps(r, indent=1))
