"""python3 width_forms.py RECORDS.json [OUT.json]: fit each quantity of a slice on 4 and 8 columns, test it on 16, extend it to 64. The forms are docs/predictions/array_width.md's, written before the runs.

RECORDS: a list of width_record.py's records, one a slice. Two points fit two constants exactly, so the only test is 16."""
import json, math, sys

bits = lambda LR, C: 8 * (LR * C * (C + 1) // 2 + C * LR * (LR - 1) // 2)          # the loader's skew registers, counted from slice.v
one = lambda f: ("one", f)            # y = a f(slice): the mean of the two points' a
two = lambda f: ("two", f)            # y = a + b f(slice)
COLUMNS, SPAN, WIDTH = (lambda s: s["columns"]), (lambda s: sum(s["core_um"]) / 1000), (lambda s: s["core_um"][0] / 1000)
CONST, BITS, EDGE, LOG = (lambda s: 1.0), (lambda s: bits(s["load_rows"], s["columns"])), (lambda s: 1 / s["columns"]), (lambda s: math.log2(s["columns"]))
HEIGHT = lambda s: s["mesh_height_um"] / 1000
BUS = lambda s: s["columns"] * s["mesh_height_um"] / 1000
wire = lambda *names: lambda s: sum(s["wire_mm"].get(n, 0.0) for n in names)
path = lambda k: lambda s: s["slow"]["period_by_path_ns"].get(k)
# "W" is A in D's shape: one height at every width, so D's forms
FORMS = {
    "wire: mesh cells, mm": (wire("cell"), two(COLUMNS)),
    "wire: weight bus, mm": (wire("weight bus"), {"A": one(BUS), "D": two(COLUMNS)}),
    "wire: activation skew, mm": (wire("activation skew"), one(CONST)),
    "wire: loader skew, mm": (wire("weight skew"), one(BITS)),
    "wire: clock, mm": (wire("clock"), two(COLUMNS)),
    "wire: the rest, mm": (wire("control", "pins", "sum return", "sums", "sums, read lanes", "sums, write lanes"), two(COLUMNS)),
    "metal 4 in use, %": (lambda s: s["tracks"]["metal4"], two(EDGE)),
    "metal 6 in use, %": (lambda s: s["tracks"]["metal6"], two(EDGE)),
    "fullest cut, metal 4 and 6, %": (lambda s: s["congestion"]["worst_cut_percent"], one(CONST)),
    "fullest 42 um window, metal 4 and 6, %": (lambda s: s["congestion"]["worst_window_percent"], one(CONST)),
    "period, slow, ns": (lambda s: s["slow"]["period_ns"], two(LOG)),
    "weight bus, slow, ns": (path("weight_bus"), {"A": one(HEIGHT), "D": one(CONST)}),
    "activation path, slow, ns": (path("activation"), one(CONST)),
    "sums' return, slow, ns": (path("sum_return"), {"A": one(HEIGHT), "D": one(CONST)}),
    "loader's enable, slow, ns": (path("into_loader"), two(WIDTH)),
    "clock skew, slow, ns": (lambda s: s["slow"]["skew_ns"], two(SPAN)),
}


def shape64(s):
    """The 64-column block by the slices' own rules: the counted area, D's column of 55.5 um or A's of the 16-column slice, macros as many across as fit."""
    a, C = s["fit"], 64
    cells = a[0] + a[1] * C + a[2] * bits(s["load_rows"], C); macros = C // 2 * s["sum_accesses"]
    width = (s["core_um"][0] - s["triangle_um"]) / s["columns"] * C + s["triangle_um"]
    height = (cells / 0.6 + macros * 219.96 * 253.4) / width
    return {"columns": C, "load_rows": s["load_rows"], "core_um": [width, height], "mesh_height_um": cells / 0.6 / width}


def fit(form, y, f, points):
    v = [(f(s), y(s)) for s in points]
    if any(q is None for _, q in v): return None
    if form == "one": a = sum(q / x for x, q in v) / len(v); return lambda s: a * f(s), [round(a, 6)]
    (x1, q1), (x2, q2) = v; b = (q2 - q1) / (x2 - x1); a = q1 - b * x1
    return lambda s: a + b * f(s), [round(a, 5), round(b, 5)]


FLOORPLANS = {"W": {"columns": 16, "load_rows": 8, "core_um": [957.0, 2310.0], "mesh_height_um": 1845.3}, "A": {"columns": 16, "load_rows": 8, "core_um": [694.0, 3208.8], "mesh_height_um": 2544.7}, "D": {"columns": 16, "load_rows": 16, "core_um": [952.0, 2962.4], "mesh_height_um": 2021.3}}     # of the 16-column slices, known before their runs


def study(records):
    out = []
    for kind in "AWD":
        s = {r["columns"]: r for r in records if r["design"] == kind and r.get("margin", 20) == 20}
        if 4 not in s or 8 not in s: continue
        per_bit = (s[8]["area_um2"]["weight skew"] + s[8]["area_um2"].get("repeaters, weight skew", 0)) / BITS(s[8])
        rest = {C: s[C]["cells_um2"] - per_bit * BITS(s[C]) for C in s}; b = (rest[8] - rest[4]) / 4; a = rest[4] - 4 * b
        area = lambda C, LR: a + b * C + per_bit * bits(LR, C)
        big = s.get(16, s[8]); far = shape64({**big, "fit": (a, b, per_bit)})
        at = s.get(16, FLOORPLANS[kind])
        row = lambda name, y, p, constants, last: out.append({"design": kind, "quantity": name, "at_4": y(s[4]), "at_8": y(s[8]), "constants": constants, "predicted_16": p and round(p(at), 3),
              "found_16": y(s[16]) if 16 in s else None, "residual_16_percent": round(100 * (y(s[16]) / p(s[16]) - 1), 1) if 16 in s and p and y(s[16]) is not None else None, "at_64": round(last, 3) if last is not None else None})
        row("cells, um2", lambda r: r["cells_um2"], lambda r: area(r["columns"], r["load_rows"]), [round(a), round(b), round(per_bit, 3)], area(64, s[8]["load_rows"]))
        for name, (y, form) in FORMS.items():
            shape, f = form["A" if kind == "A" else "D"] if isinstance(form, dict) else form
            r = fit(shape, y, f, (s[4], s[8]))
            if r: row(name, y, r[0], r[1], r[0](far))
    return out


if __name__ == "__main__":
    rows = study(json.load(open(sys.argv[1])))
    print("| Design | Quantity | 4 | 8 | Fit at 16 | Found at 16 | Residual | Fit at 64 |\n|---|---|---:|---:|---:|---:|---:|---:|")
    show = lambda v: "" if v is None else f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}"
    for r in rows: print(f"| {r['design']} | {r['quantity']} | {show(r['at_4'])} | {show(r['at_8'])} | {show(r['predicted_16'])} | {show(r['found_16'])} | {'' if r['residual_16_percent'] is None else format(r['residual_16_percent'], '+.1f') + '%'} | {show(r['at_64'])} |")
    if len(sys.argv) > 2: json.dump(rows, open(sys.argv[2], "w"), indent=1)
