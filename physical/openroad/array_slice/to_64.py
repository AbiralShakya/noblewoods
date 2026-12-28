"""python3 to_64.py: slices of 4 and 8 columns to 64, by part. The activation skew is there once whatever the width; the loader's skew follows its count of registers, which grows with the square of the width; everything else goes with the columns.
A width that was not fitted checks nothing here: B has two widths, A one, so A's split rests on the parts' names alone."""
import json, pathlib
F = pathlib.Path(__file__).parent / "results"
rec = lambda n: json.loads((F / f"{n}.json").read_text())[0]
words = lambda C, LR: LR * C * (C + 1) // 2 + C * LR * (LR - 1) // 2


def parts(r):
    """fixed, loader skew, per column"""
    a = r["area_um2"]; w = r["wire_mm"]
    fixed = (a["activation skew"], w["activation skew"]); skew = (a["weight skew"] + a.get("repeaters, weight skew", 0), w["weight skew"])
    whole = (r["cells_um2"], r["wire_mm_all"])
    return fixed, skew, tuple(t - f - s for t, f, s in zip(whole, fixed, skew))


def at(r, C):
    f, s, c = parts(r); k = words(C, r["load_rows"]) / words(r["columns"], r["load_rows"]); n = C / r["columns"]
    return tuple(x + y * k + z * n for x, y, z in zip(f, s, c))


for n in ("a_wide30", "c_facing", "b131c4", "b131c8"):
    r = rec(n); m = r["rows"] * r["columns"]; M = r["rows"] * 64; g = at(r, 64)
    print(f"{n:9s} {r['rows']}x{r['columns']}: {r['cells_um2'] / m:6.0f} um2 {r['wire_mm_all'] / m:5.2f} mm a multiplier; at 64 columns {g[0] / M:6.0f} um2 {g[1] / M:5.2f} mm; clock buffers {r['area_um2']['clock']:.0f} um2")
b4, b8 = rec("b131c4"), rec("b131c8"); g = at(b4, 8)
print(f"check: B at 8 columns from 4: cells {g[0]:.0f} against {b8['cells_um2']:.0f} ({g[0] / b8['cells_um2'] - 1:+.1%}), wire {g[1]:.0f} against {b8['wire_mm_all']:.0f} mm ({g[1] / b8['wire_mm_all'] - 1:+.1%})")
