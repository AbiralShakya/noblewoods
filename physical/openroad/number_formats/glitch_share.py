"""How much of the glitches of gate-level simulation is left when the same logic is simulated as transistors.

    python glitch_share.py WORK STAGES [--clocks 8] [--first 40] [--jobs 4]      WORK: the --work folder of vlsr circuit --rtl; STAGES: clocks a sum takes through a cell

Takes one cell of the routed block: the gates that lead to the sums at the bottom of its last column, back over STAGES registers. Each stretch between registers is one ngspice deck: the library's own
transistor netlists (from the openroad/orfs image), FreePDK45 low-threshold cards (silicon/cards/freepdk45), 1.1 V, 25 C, every net with its extracted wire capacitance to ground, and the register outputs of the
gate-level run as sources with an edge of 30 ps. A net counts with its capacitance, wires and pins. Written to WORK/glitch_share.json.
Limits: the transistors are faster than the library's (docs/results/one_corner.md); wires have no resistance and do not couple; the netlists have no junction areas, so 0.11 um of drain and source is assumed."""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "physical/openroad/sim"))
from lib2verilog import _attr, _groups, _strip_comments  # noqa: E402

VDD, EDGE, LEAD = 1.1, 30, 400            # V; ps: an edge, and the time for the nodes inside the gates to find their levels
CDL = "/OpenROAD-flow-scripts/flow/platforms/nangate45/cdl/NangateOpenCellLibrary.cdl"


def netlist(path):
    """[(cell, {pin: net})] of a routed flat module."""
    text = re.sub(r"//.*", "", path.read_text())
    out = []
    for kind, name, body in re.findall(r"^\s*(\w+_X\d+)\s+(\\\S+ |\w+)\s*\((.*?)\);", text, re.M | re.S):
        out.append((kind, {pin: net.strip().lstrip("\\").strip() for pin, net in re.findall(r"\.(\w+)\s*\(([^()]*)\)", body)}))
    return out


def library(path):
    """cell -> ({input pin: fF}, [outputs], is it a register)"""
    out = {}
    for _, lib in _groups(_strip_comments(path.read_text()), "library"):
        for name, body in _groups(lib, "cell"):
            pins = {p: (_attr(b, "direction"), float(_attr(b, "capacitance") or 0)) for p, b in _groups(body, "pin")}
            out[name] = {p: c for p, (d, c) in pins.items() if d == "input"}, [p for p, (d, _) in pins.items() if d == "output"], bool(list(_groups(body, "ff")))
    return out


def wires(path):
    """net -> fF of wire"""
    names, out = {}, {}
    with open(path) as f:
        for line in f:
            if line.startswith("*D_NET"):
                _, net, pf = line.split()
                out[names.get(net, net)] = 1000 * float(pf)
            elif m := re.match(r"(\*\d+) (\S+)$", line):
                names[m[1]] = m[2].replace("\\", "")
    return out


def waves(path, nets, clock):
    """net -> [(ps, 0 or 1)] and the rising edges of the clock."""
    ids, out, scope, now = defaultdict(list), {n: [] for n in nets}, [], 0
    out.setdefault(clock, [])
    with open(path) as f:
        for line in f:
            if line.startswith("$scope"):
                scope.append(line.split()[2])
            elif line.startswith("$upscope"):
                scope.pop()
            elif line.startswith("$var") and scope == ["tb", "u", "u"]:
                w = line.split()
                name = " ".join(w[4:-1]).lstrip("\\").replace(" ", "")
                if name in out and w[2] == "1":
                    ids[w[3]].append(name)
            elif line[0] == "#":
                now = int(line[1:])
            elif line[0] in "01xz" and (key := line[1:].strip()) in ids:
                for n in ids[key]:
                    if not out[n] or out[n][-1][1] != line[0]:
                        out[n].append((now, line[0]))
    return {n: [(t, int(v == "1")) for t, v in ev] for n, ev in out.items()}, [t for t, v in out[clock] if v == "1"]


def stretches(gates, lib, stages):
    """The combinational gates of one cell, stage by stage from the last, as lists of gate indices."""
    driver = {net: i for i, (kind, pins) in enumerate(gates) for p, net in pins.items() if kind in lib and p in lib[kind][1]}
    register = lambda i: lib[gates[i][0]][2]
    inputs = lambda i: [net for p, net in gates[i][1].items() if p in lib[gates[i][0]][0]]
    ends, out = [], []
    port = "q" if "q[0]" in driver else "y"                          # a mesh, or a lane
    columns = 1 + max(int(m[1]) for n in driver if (m := re.fullmatch(port + r"\[(\d+)\]", n))) // 32
    for bit in range(32 * columns - 32, 32 * columns):              # the sums of the last column, whose inputs all come from registers, back through any output buffer
        i = driver[f"{port}[{bit}]"]
        while not register(i):
            i = driver[inputs(i)[0]]
        ends.append(i)
    for _ in range(stages):
        found, todo, before = set(), [driver.get(gates[i][1]["D"]) for i in ends], set()
        while todo:
            i = todo.pop()
            if i is None or i in found:
                continue
            if register(i):
                before.add(i)
                continue
            found.add(i)
            todo += [driver.get(n) for n in inputs(i)]
        out.append(sorted(found))
        ends = sorted(before)
    return out


def swing(v):
    """Volts moved in all, leaving out turns smaller than SMALL."""
    turns, total, last = v[np.concatenate(([True], np.diff(np.sign(np.diff(v))) != 0, [True, True]))[:len(v)]], 0.0, v[0]
    for x in turns:
        if abs(x - last) >= SMALL:
            total, last = total + abs(x - last), x
    return total


def one(work, k, gates, lib, wire, events, edges, clocks):
    """One stretch: sums over its nets of capacitance times transitions, settled, at gate level, and in SPICE."""
    made = sorted({net for kind, pins in gates for p, net in pins.items() if p in lib[kind][1]})
    given = sorted({net for kind, pins in gates for p, net in pins.items() if p in lib[kind][0]} - set(made))
    cap = {n: wire.get(n, 0.0) + sum(REG_PINS.get(n, [])) for n in made}
    for kind, pins in gates:
        for p, net in pins.items():
            if net in cap and p in lib[kind][0]:
                cap[net] += lib[kind][0][p]
    node = {n: f"n{i}" for i, n in enumerate([*made, *given])}
    at = lambda ev, t: next((v for u, v in reversed(ev) if u <= t), 0)
    starts = edges[:clocks + 1]
    last = max((t - max(s for s in starts if s <= t) for n in [*made, *given] for t, _ in events[n] if starts[0] <= t < starts[-1]), default=0)
    span = int(np.ceil((last + 500) / 100) * 100)                    # a clock in SPICE: until everything has settled, and half a nanosecond
    deck = [f"glitches {k}", ".include cards_n.inc", ".include cards_p.inc", ".include cells.sp", ".temp 25", f"vdd vdd 0 {VDD}", ".option method=gear reltol=0.005 abstol=1e-9 vntol=1e-4 chgtol=1e-16 itl4=50 klu"]
    for n in given:
        value, points = at(events[n], starts[0] - 1), []
        points.append((0.0, value))
        for c, s in enumerate(starts[:-1]):
            for t, v in events[n]:
                if s <= t < starts[c + 1] and v != value:
                    x = max(c * span + LEAD + t - s, points[-1][0] + 0.1)
                    points += [(x, value), (x + EDGE, v)]
                    value = v
        deck.append(f"v{node[n]} {node[n]} 0 pwl(" + " ".join(f"{t:.1f}p {v * VDD}" for t, v in points) + ")")
    for i, (kind, pins) in enumerate(gates):
        order = SUBCKT[kind]
        deck.append(f"x{i} " + " ".join({"VDD": "vdd", "VSS": "0"}.get(p) or (node[pins[p]] if p in pins else f"open{i}_{p}") for p in order) + f" {kind}")
    deck += [f"c{node[n]} {node[n]} 0 {wire.get(n, 0.0) + sum(REG_PINS.get(n, [])):.4f}f" for n in made]
    deck += [f".ic v({node[n]})={at(events[n], starts[0] - 1) * VDD}" for n in made]
    names = [node[n] for n in made]
    deck += [".save " + " ".join(f"v({x})" for x in names[i:i + 40]) for i in range(0, len(names), 40)]
    deck += [f".tran 5p {clocks * span + LEAD}p 0 10p uic", ".end"]
    folder = work / f"spice/{k}"
    folder.mkdir(parents=True, exist_ok=True)
    for f in ("cards_n.inc", "cards_p.inc", "cells.sp"):
        (folder / f).write_text((work / "spice" / f).read_text())
    (folder / "a.cir").write_text("\n".join(deck) + "\n")
    (folder / ".spiceinit").write_text("set num_threads=1\n")
    log = "" if REUSE else subprocess.run(["ngspice", "-b", "-r", "a.raw", "a.cir"], cwd=folder, capture_output=True, text=True).stderr
    raw = (folder / "a.raw").read_bytes()
    head, body = raw.split(b"Binary:\n", 1)
    count, points = (int(re.search(rf"No\. {w}:\s*(\d+)", head.decode())[1]) for w in ("Variables", "Points"))
    data = np.frombuffer(body[:count * points * 8]).reshape(points, count)
    order = [x.split()[1].lower() for x in head.decode().split("Variables:\n")[1].strip().splitlines()]
    time = data[:, 0] * 1e12
    if time[-1] < clocks * span:
        raise SystemExit(f"stretch {k}: ngspice stopped at {time[-1]:.0f} ps. {log[-300:]}")
    settled = gate = spice = 0.0
    wrong = 0
    for n in made:
        v = data[:, order.index(f"v({node[n]})")]
        ends = [at(events[n], s - 1) for s in starts]
        settled += cap[n] * sum(a != b for a, b in zip(ends, ends[1:]))
        gate += cap[n] * sum(starts[0] <= t < starts[-1] for t, _ in events[n])
        spice += cap[n] * swing(v[time >= LEAD - 20]) / VDD
        wrong += sum(abs(np.interp((c + 1) * span + LEAD - 20, time, v) / VDD - e) > 0.1 for c, e in enumerate(ends[1:]))
    return {"gates": len(gates), "nets": len(made), "clocks": clocks, "span_ps": span, "settled_ff": settled / clocks, "gate_level_ff": gate / clocks, "spice_ff": spice / clocks, "settled_values_that_differ": int(wrong)}


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("work", type=Path)
    a.add_argument("stages", type=int)
    a.add_argument("--clocks", type=int, default=8)
    a.add_argument("--first", type=int, default=40, help="clock of the gate-level record to begin at")
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--small", type=float, default=0.02, help="smallest move that counts, of the supply")
    a.add_argument("--reuse", action="store_true", help="read the waveforms of the last run again")
    a = a.parse_args()
    SMALL, REUSE = a.small * VDD, a.reuse
    work, out = a.work, a.work / "out/yours"
    (work / "spice").mkdir(exist_ok=True)
    cdl = subprocess.run(["docker", "run", "--rm", os.environ.get("ORFS", "openroad/orfs"), "cat", CDL], capture_output=True, text=True, check=True).stdout
    area = lambda m: f"{m[0]} AD={float(m[1]) * 0.11:.5f}P AS={float(m[1]) * 0.11:.5f}P PD={2 * float(m[1]) + 0.22:.4f}U PS={2 * float(m[1]) + 0.22:.4f}U"
    (work / "spice/cells.sp").write_text(re.sub(r"W=([\d.]+)U L=[\d.]+U", area, cdl))
    SUBCKT = {m[1]: m[2].split() for m in re.finditer(r"^\.SUBCKT (\S+) (.*)$", cdl, re.M)}
    for kind, name in (("n", "NMOS"), ("p", "PMOS")):
        (work / f"spice/cards_{kind}.inc").write_text((REPO / f"silicon/cards/freepdk45/{name}_VTL_nom.inc").read_text())
    lib, all_gates = library(work / "typ.lib"), netlist(out / "routed.v")
    all_gates = [g for g in all_gates if g[0] in lib and lib[g[0]][1]]
    parts = [[all_gates[i] for i in part] for part in stretches(all_gates, lib, a.stages)]
    REG_PINS = defaultdict(list)
    chosen = {id(g) for part in parts for g in part}
    for g in all_gates:                                             # pins of what a stretch drives but does not hold: registers, and logic of other cells
        for p, net in g[1].items():
            if id(g) not in chosen and p in lib[g[0]][0]:
                REG_PINS[net].append(lib[g[0]][0][p])
    vcd = next(p for p in (out / "act.vcd", work / "w/yours/g/act.vcd") if p.is_file())
    events, edges = waves(vcd, {n for part in parts for _, pins in part for n in pins.values()}, "clk")
    edges = edges[a.first:]
    wire = wires(out / "routed.spef")
    with ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(lambda k: one(work, k, parts[k], lib, wire, events, edges, a.clocks), [k for k in range(len(parts)) if parts[k]]))
    total = {q: sum(r[q] for r in rows) for q in ("settled_ff", "gate_level_ff", "spice_ff")}
    total["share"] = (total["spice_ff"] - total["settled_ff"]) / (total["gate_level_ff"] - total["settled_ff"])
    found = {**total, "stretches_from_the_last": rows}
    (work / "glitch_share.json").write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1))
