"""python3 array_area.py [UTIL]: area of a whole 64x64 INT8 array with its feeding and macros, from slices of 8 columns. An analytical estimate: the parts that do not grow with the width are kept apart.

Cells, activation skew, sums: A as routed (results/a67c8.json). Loader skew: bits counted from slice.v (column c holds LR (c + 1) + LR (LR - 1) / 2 bytes) at A's measured um2 a bit. 
Sums of two ports: A's plus the 894 um2 that synthesis adds at 8 columns. Macros: 205.96 by 232.4 um with 14 um beside and 21 um above each, the same total for facing macros (28 and 14)."""
import json, os, sys
a = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "a67c8.json"))); a = a[0] if isinstance(a, list) else a
u, f, R, C = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6, a["area_um2"], 64, 64
bits = lambda LR, C: 8 * (LR * C * (C + 1) // 2 + C * LR * (LR - 1) // 2)
bit = (f["weight skew"] + f["repeaters, weight skew"]) / bits(8, 8)
for name, LR, extra, macros in (("A, today", 8, 0, 64), ("D", 16, 894, 64)):
    parts = {"cells": f["cell"] / 8 * C, "activation": f["activation skew"], "loader skew": bit * bits(LR, C), "sums": (f["sums"] + extra) / 8 * C, "control and clock": (f["control"] + f["clock"] + f["tap"]) / 8 * C}
    m = macros * (205.96 + 14) * (232.4 + 21); s = sum(parts.values())
    print(name, {k: round(v / 1e6, 3) for k, v in parts.items()}, f"cells {s/1e6:.2f} mm2, at {u:.0%} {s/u/1e6:.2f}, macros {m/1e6:.2f}, array {(s/u + m)/1e6:.2f} mm2")
