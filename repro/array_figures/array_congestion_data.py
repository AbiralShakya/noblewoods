"""data/congestion_NAME.npz.xz: tracks and tracks taken in every cell of the global router's grid on the vertical metals, and the macros, from the table that global_route.tcl writes.

usage: python repro/array_figures/array_congestion_data.py NAME gcells.tsv ROUTER_LOG MACROS_DEF"""
import io
import json
import lzma
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METALS = ("metal2", "metal4", "metal6")


def report(log):
    """{metal: [tracks, demand, over]} of the router's last congestion report."""
    text = open(log).read()
    text = text[text.rfind("Final congestion report"):]
    return {m[1]: [int(m[2]), int(m[3]), int(m[4])] for m in re.finditer(r"^(metal\d|Total)\s+(\d+)\s+(\d+)\s+[\d.]+%\s+\d+ /\s+\d+ /\s+(\d+)", text, re.M)}


def main(name, table, log, macros):
    grid, tracks = {}, {m: [] for m in METALS}
    for line in open(table):
        k, *rest = line.rstrip("\n").split("\t")
        if k in "XY":
            grid[k] = np.array(rest[0].split(), dtype=np.int32)
        elif k in tracks:
            tracks[k].append([[float(v) for v in c.split("/")] for c in rest[1].split()])
    t = np.array([tracks[m] for m in METALS])
    assert np.abs(t - np.rint(t)).max() < 1e-6 and t.max() < 256
    t = t.astype(np.uint8)
    over = {m: int(np.clip(t[i, :, :, 1].astype(int) - t[i, :, :, 0], 0, None).sum()) for i, m in enumerate(METALS)}
    found = report(log)
    boxes = [[json.loads(v) for v in line.split("\t")] for line in open(macros)]
    about = {"name": name, "kind": "layout, routed globally", "metals": METALS, "router_report": found, "over_in_this_map": over, "macros": boxes, "die_um": json.loads(open(table).readline().split("\t")[2])}
    b = io.BytesIO()
    np.savez(b, about=json.dumps(about), x=grid["X"], y=grid["Y"], tracks=t[..., 0], taken=t[..., 1])
    path = HERE / f"data/congestion_{name}.npz.xz"
    path.write_bytes(lzma.compress(b.getvalue(), preset=9 | lzma.PRESET_EXTREME))
    print(name, t.shape, path.stat().st_size, "bytes", "over", over, "report", {k: v[2] for k, v in found.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
