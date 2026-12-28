"""docs/figures/split_changes.svg: time of one decode step by group of operations as each of the four changes from Baseline to Fed is made, from repro/fixed_area/points.json.

usage: python repro/array_figures/draw_split_changes.py [FOLDER]"""
import json
import sys

from matplotlib.patches import Rectangle

from array_look import ACCENT, DARK, HERE, INK, LIGHT, WIDE, save, start

WORK = "qwen4_35b_a3b|decode|16|accelforge"
ROWS = (("base", "Baseline"), ("1 ports", "local SRAM ports\n256 to 512\n= Ports"), ("2 shared SRAM to 2 MiB", "shared SRAM\n16 to 2 MiB"), ("3 loader, 16 rows", "weight rows a clock\n8 to 16"), ("4 lanes x2.5", "vector lanes x 2.5\n= Fed"))
GROUPS = (("experts", "experts"), ("dense products", "dense\nproducts"), ("attention", "attention"), ("mixing of residual streams", "residual\nmixing"), ("recurrent state, on lanes", "recurrent\nstate"), ("the rest, on lanes", "rest, on\nlanes"))


def main(out=None):
    plt = start()
    points = json.loads((HERE.parent / "fixed_area/points.json").read_text())["points"]
    steps = [points[f"{name}|{WORK}"] for name, _ in ROWS]
    fig = plt.figure(figsize=(WIDE, 3.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WIDE); ax.set_ylim(3.5, 0); ax.axis("off")
    a_ms, room = 0.041, 0.34                                        # inches a millisecond, the same in every column; inches for the number
    x, top, pitch, thick = 1.42, 0.62, 0.5, 0.26
    for group, says in GROUPS:
        values = [s["ms_by_kind"][group] for s in steps]
        ax.text(x, top - 0.12, says, va="bottom", linespacing=1.1)
        ax.plot([x, x], [top - 0.04, top + pitch * len(ROWS) - 0.1], color=DARK, linewidth=0.7)
        for i, v in enumerate(values):
            y = top + 0.05 + i * pitch
            less = i > 0 and values[i - 1] - v > 0.05
            if less:
                ax.add_patch(Rectangle((x, y), values[i - 1] * a_ms, thick, facecolor="none", edgecolor=ACCENT, linewidth=0.7, linestyle=(0, (2, 1.5))))
            ax.add_patch(Rectangle((x, y), v * a_ms, thick, facecolor=ACCENT if less else LIGHT, edgecolor="none"))
            ax.text(x + (values[i - 1] if less else v) * a_ms + 0.04, y + thick / 2, f"{v:.1f}", va="center")
        x += max(max(values) * a_ms + room, 0.64)
    ax.text(x + 0.3, top - 0.12, "step,\nms", va="bottom", ha="right", linespacing=1.1, weight="bold")
    ax.text(x + 0.98, top - 0.12, "tokens/s", va="bottom", ha="right", weight="bold")
    for i, (s, (_, says)) in enumerate(zip(steps, ROWS)):
        y = top + 0.05 + i * pitch + thick / 2
        ax.text(0.08, y, says, va="center", linespacing=1.1)
        ax.text(x + 0.3, y, f"{s['step_ms']:.1f}", va="center", ha="right"); ax.text(x + 0.98, y, f"{s['tokens_per_s']:.1f}", va="center", ha="right")
    y = 3.3
    ax.plot([1.42, 1.42 + 10 * a_ms], [y, y], color=INK, linewidth=2, solid_capstyle="butt"); ax.text(1.42 + 10 * a_ms + 0.06, y, "10 ms", va="center")
    ax.add_patch(Rectangle((2.6, y - 0.06), 0.2, 0.12, facecolor=ACCENT)); ax.text(2.86, y, "shorter by more than 0.05 ms than in the row above; dashed: before", va="center")
    print("right edge", x + 0.98)
    return [save(fig, "split_changes.svg", out)]


if __name__ == "__main__":
    main(*sys.argv[1:2])
