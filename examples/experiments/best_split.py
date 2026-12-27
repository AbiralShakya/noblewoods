"""How to split 840 mm2 of a 45 nm die, asked twice: with the engine's own arrays, and with arrays at the area of our laid-out slices.

    python examples/experiments/best_split.py [ours | slices]          two to four minutes each the first time; needs a checkout (repro/array_area)
"""
import sys

import vlsr

KNOBS = ["arrays", "array.rows", "array.columns", "array.load_rows", "array.ports", "lanes"]
WORKS = [{"users": 16}, {"users": 1}, {"users": 64}]


def slices():
    """One array of each shape at the area and leakage of our slices (docs/results/array_area.md): the table a layout group would bring."""
    sys.path.insert(0, str(vlsr.ROOT / "repro/array_area"))
    import array_area_split as laid
    shapes = [{"rows": r, "columns": c, "load_rows": n, "area_mm2": laid.slice_mm2(r, c, n), "leakage_w": sum(laid.slice_cells(r, c, n).values()) * laid.LEAK} for r, c in laid.SHAPES for n in laid.LOADS if n <= r]
    return {"name": "slices of 8 columns, 60% cell use", "source": "docs/results/array_area.md", "kind": "estimate", "shapes": shapes}


def main(arrays="slices"):
    base = vlsr.study("nw45_vlsr_realistic", "qwen4_35b_a3b").change(chip={"array.feeding": "laid_out", "hbm.buffer": 768, "shared_sram.size": "2MiB"})
    if arrays == "slices":
        base = base.replace("array", slices())
    print(base.best("area", over=KNOBS, among=WORKS))


if __name__ == "__main__":
    main(*sys.argv[1:])
