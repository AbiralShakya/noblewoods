"""python3 array_area_bf16.py MEASURE_A.json MEASURE_D.json [UTIL]: area of a whole 64 x 32 BF16 mesh with its feeding, from the routed slices of 4 columns, beside what the engine charges. An analytical estimate.

Grows with the columns: cells, sums, clock, control's part of a column. Does not: the activation skew. The loader's skew is counted in bits (column c of LR lanes holds LR (c + 1) + 3 LR (LR - 1) / 2 weights)
at the slice's own um2 a bit. Macros are left out, since the chip has them already. ``engine``: mesh, loader skew and activation skew of vlsr (matrix_mesh, weight_arrival, array_feeding), run in the repository's root."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
H, C0, C = 3, 4, 32
util = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6


def bits(LR, C):
    return 16 * (LR * C * (C + 1) // 2 + H * C * LR * (LR - 1) // 2)


def mesh(path, LR):
    a = json.load(open(path))["area_um2"]
    get = lambda *k: sum(v for n, v in a.items() if n in k or n.removeprefix("repeaters, ") in k)
    skew = get("weight skew")
    p = {"cells": get("cell") / C0 * C, "activation skew": get("activation skew"), "loader skew": skew / bits(LR, C0) * bits(LR, C), "sums": get("sums") / C0 * C, "control and clock": get("control", "clock", "tap") / C0 * C}
    return {**{k: round(v / 1e6, 3) for k, v in p.items()}, "um2_a_cell": round(get("cell") / 64 / C0, 1), "cells_mm2": round(sum(p.values()) / 1e6, 2), "mesh_mm2": round(sum(p.values()) / util / 1e6, 2)}


def engine(LR):
    from vlsr import array_feeding, weight_arrival
    from vlsr.backends import openroad
    m = openroad.matrix_mesh("bf16", 64, C, mac_pipeline_stages=2)["area_mm2"]
    return {"mesh": round(m, 2), "loader skew": round(weight_arrival.registers("bf16", C, LR, H)["area_mm2"], 2), "activation skew": round(array_feeding.edge("bf16", 64, C, H)["area_mm2"], 2)}


for name, path, LR in (("A", sys.argv[1], 8), ("D", sys.argv[2], 16)):
    ours, theirs = mesh(path, LR), engine(LR)
    print(json.dumps({"name": name, "at_util": util, "laid_out": ours, "engine": theirs, "engine_over_laid_out": round(sum(theirs.values()) / ours["mesh_mm2"], 2)}))
