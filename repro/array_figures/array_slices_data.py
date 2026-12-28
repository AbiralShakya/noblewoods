"""data/slice_NAME.npz from a routed slice's DEF (export_def.tcl) and the parts that array_slice/measure.py found: every standard cell but fillers and
well taps as a box with its part, the macros, and the wires of the partial sums longer than 5 um.

usage: python repro/array_figures/array_slices_data.py NAME slice.def slice.masters parts.json"""
import io
import json
import lzma
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARTS = ["cell", "activation skew", "weight skew", "sums", "clock", "control"]
KINDS = ["read out of the macros", "back into the mesh", "from the mesh into the macros", "finished sums, out"]
SITE, ROW, LEAST = 0.19, 1.4, 5.0               # um: width of a placement site, height of a row, shortest wire kept
PLACE = re.compile(r"\s*- (\S+) (\S+) .*?(?:PLACED|FIXED|FIRM) \( (-?\d+) (-?\d+) \) (\S+)")
POINT = re.compile(r"\( (\S+) (\S+)(?: \d+)? \)")


OUT = {"Z", "ZN", "Q", "QN", "CO", "S", "GCK"}   # output pins


def repeats(i, masters):
    return masters.get(i, "").startswith(("BUF_", "CLKBUF_", "INV_")) and "/" not in i and not i.startswith(("g_", "clk", "delaybuf"))


def plain(name):
    return name.replace("\\", "")


def segments(text, unit):
    """(x0, y0, x1, y1, metal) of the centre lines of a DEF net's wires."""
    for piece in re.split(r"\bNEW\b|\+ ROUTED", text)[1:]:
        layer = piece.split(None, 1)[0]
        points = POINT.findall(piece.split("RECT")[0])
        if len(points) < 2:
            continue
        x = y = None
        for px, py in points:
            nx, ny = x if px == "*" else int(px) / unit, y if py == "*" else int(py) / unit
            if x is not None and (nx, ny) != (x, y):
                yield x, y, nx, ny, int(layer[5:])
            x, y = nx, ny


def nets(lines):
    """(name, pins, text) of each signal net."""
    name = None
    for line in lines:
        if line.startswith("END NETS"):
            return
        s = line.strip()
        if s.startswith("- "):
            name, text = s.split()[1], []
        if name is None:
            continue
        text.append(s)
        if s.endswith(";"):
            whole = " ".join(text)
            head = whole.split("+", 1)[0]
            yield name, re.findall(r"\( (\S+) (\S+) \)", head), whole
            name = None


def main(name, def_file, masters, parts_file):
    size = {}
    for line in open(masters):
        m, w, h, block = line.split("\t")
        size[m] = (float(w), float(h), block.strip() == "1")
    part = {plain(k): v.removeprefix("repeaters, ").replace("pins", "control").replace("tap", "control") for k, v in json.load(open(parts_file)).items()}
    boxes, macros, found, wires, length = [], [], {}, [], [0.0] * 4
    with open(def_file) as f:
        for line in f:
            if line.startswith("UNITS"):
                unit = float(line.split()[3])
            elif line.startswith("DIEAREA"):
                die = [int(v) / unit for v in re.findall(r"\d+", line)][2:4]
            elif line.startswith("COMPONENTS"):
                break
        for line in f:
            if line.startswith("END COMPONENTS"):
                break
            m = PLACE.match(line)
            if not m or m[2].startswith(("TAP", "FILL")):
                continue
            i, (w, h, block), x, y = plain(m[1]), size[m[2]], int(m[3]) / unit, int(m[4]) / unit
            if block:
                macros.append((i, x, y, w, h, m[5]))
            else:
                found[i] = m[2]
                boxes.append((round(y / ROW * 2), round(x / SITE), round(w / SITE), i))
        for line in f:
            if line.startswith("NETS"):
                break
        everything, texts = [], []
        for n, pins, t in nets(f):
            everything.append((n, [(plain(i), p) for i, p in pins], None, "USE CLOCK" in t))
            texts.append(t)
    # a net belongs to what drives it through any repeaters, and reaches what lies behind its own
    into, out_of = {}, {}
    for k, (_, pins, _, _) in enumerate(everything):
        for i, p in pins:
            if p in OUT or p.startswith("dout"):
                out_of[i] = k
            elif repeats(i, found):
                into[i] = k
    def source(k):
        for _ in range(50):
            d = next((i for i, p in everything[k][1] if p in OUT or p.startswith("dout")), "")
            if d not in into:
                return d
            k = into[d]
    def ends(k, depth=0):
        r = set()
        for i, p in everything[k][1]:
            if not (p in OUT or p.startswith("dout")):
                r |= (ends(out_of[i], depth + 1) if i in out_of and depth < 50 else set()) if repeats(i, found) else {"macro" if ".mem" in i else part.get(i, "pin")}
        return r
    # synthesis put some bank multiplexers outside the sums' modules: what a macro's outputs reach is theirs
    select = {i for k, net in enumerate(everything) if ".mem" in source(k) for i, _ in net[1] if part.get(i) == "control" and not repeats(i, found)}
    part.update(dict.fromkeys(select, "sums"))
    boxes = [(y, x, w, PARTS.index(part[i])) for y, x, w, i in boxes]
    for k, (n, pins, _, clock) in enumerate(everything):
        d = source(k)
        if clock or not (".mem" in d or d in select or part.get(d) in ("sums", "cell")):
            continue
        text = texts[k]
        reach = ends(k)
        if ".mem" in d or "mux/" in d or d in select:
            kind = 0
        elif d.startswith("g_s[") and "cell" in reach:
            kind = 1
        elif reach & {"macro", "sums"} and (part.get(d) == "cell" or part.get(d) == "sums"):
            kind = 2
        elif d.startswith("g_s["):
            kind = 3
        else:
            continue
        for x0, y0, x1, y1, metal in segments(text, unit):
            length[kind] += abs(x1 - x0) + abs(y1 - y0)
            if abs(x1 - x0) + abs(y1 - y0) >= LEAST:
                wires.append((kind, metal, *(round(v * 10) for v in (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))))
    b = np.array(sorted(boxes), dtype=np.int32)
    first = np.flatnonzero(np.diff(b[:, 0], prepend=-1))
    dx = np.diff(b[:, 1], prepend=0)
    dx[first] = b[first, 1]
    w = np.array(sorted(wires), dtype=np.int32)
    area = {p: float((b[b[:, 3] == k, 2] * SITE * ROW).sum()) for k, p in enumerate(PARTS)}
    about = {"name": name, "kind": "layout, routed in detail", "die_um": die, "site_um": SITE, "row_um": ROW, "parts": PARTS, "wire_kinds": KINDS, "least_wire_um": LEAST,
             "cell_area_um2": {k: round(v, 1) for k, v in area.items()}, "sum_wire_mm": dict(zip(KINDS, [round(v / 1000, 1) for v in length])),
             "gates_behind_the_macros_counted_as_sums": len(select), "macros": [dict(zip(("name", "x", "y", "w", "h", "orientation"), m)) for m in macros]}
    buffer = io.BytesIO()
    np.savez(buffer, about=json.dumps(about), rows=b[first, 0].astype(np.uint16), cells_in_row=np.diff(first, append=len(b)).astype(np.uint16), step=dx.astype(np.uint16),
             width=b[:, 2].astype(np.uint8), part=b[:, 3].astype(np.uint8), wire_kind=w[:, 0].astype(np.uint8), wire_metal=w[:, 1].astype(np.uint8),
             wire_from=np.diff(w[:, 2:4], axis=0, prepend=0).astype(np.int32), wire_size=(w[:, 4:] - w[:, 2:4]).astype(np.uint16))
    path = HERE / f"data/slice_{name}.npz.xz"
    path.write_bytes(lzma.compress(buffer.getvalue(), preset=9 | lzma.PRESET_EXTREME))
    print(name, len(select), "multiplexers,", len(b), "cells", len(w), "wires", path.stat().st_size, "bytes", json.dumps({k: about[k] for k in ("die_um", "cell_area_um2", "sum_wire_mm")}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
