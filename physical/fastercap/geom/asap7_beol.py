"""Solve coupled ASAP7 lines between two fully filled adjacent metal planes."""

import argparse
import json
from pathlib import Path
from subprocess import TimeoutExpired
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vlsr.backends import fastercap as fc  # noqa: E402


SOURCE = "https://pages.hmc.edu/harris/research/asap7.pdf"
# Clark et al., §III and Table II. The width follows from the 2:1 aspect ratio.
METALS = ((36, 1.2, 17.2),) * 3 + ((48, 0.77, 11.8),) * 2 + ((64, 0.50, 8.2),) * 2 + ((80, 0.36, 6.3),) * 2
LOW_K = 2.9
HARD_MASK_K = 42
# Vashishtha, §3.2 Fig. 3.2 and Table 3.1. HM thickness is the via extension above the ILD.
HARD_MASK_RATIO = 0.10


def stripline(layer, tracks, lines, margin):
    lower_nm, _, lower_via_ohm = METALS[layer - 2]
    pitch_nm, sheet_ohm, upper_via_ohm = METALS[layer - 1]
    pitch = pitch_nm / 1000
    width = pitch / 2
    lo, hi = lower_nm / 1000, lower_nm / 1000 + pitch
    roof = hi + pitch
    edges = (0.0, lower_nm * HARD_MASK_RATIO / 1000, hi, hi + pitch * HARD_MASK_RATIO, roof)
    eps = (HARD_MASK_K, LOW_K, HARD_MASK_K, LOW_K)
    centers = [(i - (lines - 1) / 2) * pitch * tracks for i in range(lines)]
    intervals = [(x - width / 2, x + width / 2) for x in centers]
    side = intervals[-1][1] + margin * roof
    params = dict(layer=f"M{layer}", width_um=width, spacing_um=pitch * tracks - width,
                  thickness_um=pitch, ground_planes_um=[0, roof], dielectric_interfaces_um=edges[1:-1],
                  relative_permittivities=eps, r_ohm_per_um=sheet_ohm / width,
                  adjacent_via_ohm=[lower_via_ohm, upper_via_ohm], plane_halfwidth_um=side)
    geom = fc.Geometry2D(f"asap7_m{layer}", params=params, reference="gnd")
    for i, (left, right) in enumerate(intervals):
        name = f"l{i}"
        geom.add(name, (left, lo), (right, lo), LOW_K)
        geom.add(name, (right, lo), (right, hi), LOW_K)
        geom.add(name, (right, hi), (left, hi), HARD_MASK_K)
        geom.add(name, (left, hi), (left, lo), LOW_K)

    geom.add("gnd", (-side, 0), (side, 0), eps[0])
    geom.add("gnd", (side, roof), (-side, roof), eps[-1])
    for bottom, top, k in zip(edges, edges[1:], eps):
        geom.add("gnd", (side, bottom), (side, top), k)
        geom.add("gnd", (-side, top), (-side, bottom), k)
    for i, height in enumerate(edges[1:-1], 1):
        # The upper metal hard mask occupies the slots between conductors.
        cuts = [-side, *(x for slot in intervals for x in slot), side] if height == hi else [-side, side]
        for left, right in zip(cuts[::2], cuts[1::2]):
            geom.add_dielectric((left, height), (right, height), eps[i], eps[i - 1],
                                ((left + right) / 2, (height + edges[i + 1]) / 2))
    return geom


def solve_point(layer, tracks, lines, margin, accuracy, artifacts):
    geometry = stripline(layer, tracks, lines, margin)
    result = fc.run(geometry, accuracy=accuracy, timeout_s=300, max_memory_mb=6144,
                    keep_dir=artifacts / f"m{layer}-{tracks}track-{margin}margin")
    summary = fc.summarize_lines(result, lines)
    return {"geometry": geometry.params, "input_sha256": result["input"]["sha256"],
            "solver": result["solver"], "matrix_fF_per_mm": result["matrix"], **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, choices=range(2, 9), nargs="+", default=(6, 7, 8))
    args = parser.parse_args()
    points = []
    failures = []
    for layer in args.layers:
        for tracks in (1, 2):
            print(f"M{layer}, {tracks} track pitch", flush=True)
            try:
                base = solve_point(layer, tracks, 3, 3, 0.02, args.output.parent)
                check = solve_point(layer, tracks, 3, 6, 0.01, args.output.parent)
            except (fc.FasterCapRunError, TimeoutExpired) as error:
                failures.append({"layer": layer, "tracks": tracks, "error": str(error)})
                print(f"M{layer}, {tracks} track pitch failed: {error}", flush=True)
                continue
            variation = {}
            for name in ("c_total_fF_per_mm", "c_ground_fF_per_mm"):
                variation[name] = abs(base[name] - check[name]) / abs(check[name])
            adjacent = "c_neighbors_fF_per_mm"
            variation["adjacent"] = abs(base[adjacent]["adjacent"] / check[adjacent]["adjacent"] - 1)
            positive = min(check["c_ground_fF_per_mm"], check[adjacent]["adjacent"]) > 0
            points.append({"nominal": check, "convergence": variation,
                           "passed": positive and max(variation.values()) <= 0.05})
    args.output.write_text(json.dumps({"schema": "vlsr.beol.extract/1", "node": "asap7",
                                      "source": SOURCE, "scope": "Upper-metal stripline at nominal geometry",
                                      "points": points, "failed": failures}, indent=2) + "\n")
    if failures or not all(row["passed"] for row in points):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
