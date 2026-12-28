"""docs/figures/array_slices.png and array_slices_sums.svg: the slices of Baseline and Fed as routed, at one scale, from data/slice_{a,d}.npz.xz.

usage: python repro/array_figures/draw_array_slices.py [FOLDER]"""
import sys

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path

from array_look import ACCENT, DARK, INK, LIGHT, MID, TINT, WIDE, save, slice_of, start

COLOURS = {"cell": "#dcdcdc", "activation skew": "#9a9a9a", "weight skew": ACCENT, "sums": "#000000", "clock": TINT, "control": TINT}
SAYS = {"cell": "multiply-add cells", "activation skew": "activation skew", "weight skew": "weight loader", "sums": "partial sums' logic", "clock": "clock tree, control"}
NAMES = {"a": "Baseline", "d": "Fed"}
WHAT = {"a": "Baseline: 8 weight rows a clock,\n1 sum access a column pair,\ncore {:.0f} µm wide", "d": "Fed: 16 weight rows a clock,\n2 sum accesses a column pair,\ncore {:.0f} µm wide"}
EDGE = 5.6                                      # um from the die's edge to its core
FINE = (0.38, 0.7)                              # um a pixel of the picture, x and y, before it is scaled down


def core(about):
    """Width of the core, um: whole sites between the die's edges."""
    site = about["site_um"]
    return (int((about["die_um"][0] - EDGE) / site) - int(EDGE / site) - 1) * site


def picture(about, boxes):
    w, h = about["die_um"]
    image = np.ones((round(h / FINE[1]), round(w / FINE[0]), 3))
    x0, x1 = np.rint(boxes[:, 0] / FINE[0]).astype(int), np.rint((boxes[:, 0] + boxes[:, 2]) / FINE[0]).astype(int)
    y0 = np.rint(boxes[:, 1] / FINE[1]).astype(int)
    colours = [to_rgb(COLOURS[p]) for p in about["parts"]]
    for a, b, y, p in zip(x0, x1, y0, boxes[:, 3].astype(int)):
        image[y:y + 2, a:b] = colours[p]
    return image


def frame(ax, about, low, high, step):
    ax.set_xlim(0, about["die_um"][0]); ax.set_ylim(low, high)
    ax.set_xticks(range(0, int(about["die_um"][0]), 200)); ax.set_yticks(np.arange(low, high, step))
    ax.tick_params(length=2.5, width=0.6)
    ax.set_xlabel("µm")


def whole(out):
    plt = start()
    slices = {n: slice_of(n) for n in "ad"}
    scale, bottom, left, gap = 0.0034, 0.45, 0.6, 0.6             # inches a um; inches
    tall = max(s[0]["die_um"][1] for s in slices.values())
    height = bottom + tall * scale + 0.65
    fig = plt.figure(figsize=(WIDE, height))
    x = left
    for n, (about, boxes, _) in slices.items():
        w, h = about["die_um"]
        ax = fig.add_axes([x / WIDE, bottom / height, w * scale / WIDE, h * scale / height])
        ax.imshow(picture(about, boxes), extent=(0, w, 0, h), origin="lower", interpolation="antialiased", interpolation_stage="rgba", aspect="auto")
        for m in about["macros"]:
            ax.add_patch(Rectangle((m["x"], m["y"]), m["w"], m["h"], fill=False, edgecolor=INK, linewidth=0.8))
            ax.text(m["x"] + m["w"] / 2, m["y"] + m["h"] / 2, "SRAM\n4 KiB", ha="center", va="center", fontsize=8)
        frame(ax, about, 0, h, 500)
        ax.set_title(WHAT[n].format(core(about)), loc="left", pad=5)
        x += w * scale + gap
    x -= gap - 0.25
    handles = [Patch(facecolor=COLOURS[k], edgecolor="none", label=v) for k, v in SAYS.items()] + [Patch(facecolor="white", edgecolor=INK, linewidth=0.8, label="SRAM macro")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x / WIDE, 1 - 0.45 / height), borderaxespad=0, handlelength=1.2, handleheight=1.1, labelspacing=0.7)
    y = height - 2.35
    fig.text((x + 0.05) / WIDE, y / height, "Area, µm²", weight="bold")
    columns = (x + 1.42, x + 1.96)
    for c, n in zip(columns, NAMES.values()):
        fig.text(c / WIDE, (y - 0.2) / height, n, ha="right", weight="bold")
    for i, (k, says) in enumerate(SAYS.items()):
        fig.text((x + 0.05) / WIDE, (y - 0.4 - 0.2 * i) / height, {"cell": "multiply-add", "sums": "sums' logic", "clock": "clock, control"}.get(k, says))
        for c, (about, _, _) in zip(columns, slices.values()):
            a = about["cell_area_um2"]
            fig.text(c / WIDE, (y - 0.4 - 0.2 * i) / height, f"{a[k] + (a['control'] if k == 'clock' else 0):,.0f}", ha="right")
    fig.text((x + 0.05) / WIDE, (y - 0.4 - 0.2 * len(SAYS)) / height, "SRAM macros")
    for c, (about, _, _) in zip(columns, slices.values()):
        fig.text(c / WIDE, (y - 0.4 - 0.2 * len(SAYS)) / height, f"{sum(m['w'] * m['h'] for m in about['macros']):,.0f}", ha="right")
    bar = fig.add_axes([(x + 0.05) / WIDE, bottom / height, 200 * scale / WIDE, 0.06 / height])
    bar.set_facecolor(INK); bar.set_xticks([]); bar.set_yticks([])
    fig.text((x + 0.05) / WIDE, (bottom + 0.12) / height, "200 µm")
    return save(fig, "array_slices.png", out)


def sums(out):
    plt = start()
    slices = {n: slice_of(n) for n in "ad"}
    high, scale, bottom, left, gap = 1150, 0.0055, 0.45, 0.58, 0.6
    height = bottom + high * scale + 1.5
    fig = plt.figure(figsize=(WIDE, height))
    look = ((0, ACCENT, 0.5), (1, INK, 0.5), (2, MID, 0.4), (3, LIGHT, 0.4))
    x = left
    for n, (about, boxes, wires) in slices.items():
        w = about["die_um"][0]
        ax = fig.add_axes([x / WIDE, bottom / height, w * scale / WIDE, high * scale / height])
        for m in about["macros"]:
            ax.add_patch(Rectangle((m["x"], m["y"]), m["w"], m["h"], facecolor="#f3f3f3", edgecolor=DARK, linewidth=0.7, zorder=0))
        for kind, colour, thick in reversed(look):
            t = wires[(wires[:, 0] == kind) & (wires[:, 3] < high)]
            path = Path(np.round(t[:, 2:].reshape(-1, 2), 1), np.tile([Path.MOVETO, Path.LINETO], len(t)))        # one path a kind keeps the file small
            ax.add_patch(PathPatch(path, fill=False, edgecolor=colour, linewidth=thick, zorder=2 + (kind == 0), capstyle="butt"))
        b = boxes[(boxes[:, 3] == about["parts"].index("sums")) & (boxes[:, 1] < high)]
        ax.add_patch(PathPatch(Path(np.column_stack([b[:, 0], b[:, 1] + 0.7, b[:, 0] + b[:, 2], b[:, 1] + 0.7]).reshape(-1, 2), np.tile([Path.MOVETO, Path.LINETO], len(b))),
                               fill=False, edgecolor=INK, linewidth=1.1, zorder=4, capstyle="butt"))
        frame(ax, about, 0, high, 200)
        ax.set_title(WHAT[n].format(core(about)), loc="left", pad=5)
        x += w * scale + gap
    names = ["read out of the macros", "back into the mesh", "from the mesh into the macros", "finished sums, out"]
    for i, (kind, colour, _) in enumerate(look):
        y = height - 0.16 - 0.16 * i
        fig.add_artist(plt.Line2D([left / WIDE, (left + 0.25) / WIDE], [(y + 0.04) / height] * 2, color=colour, linewidth=2))
        lengths = ", ".join(f"{NAMES[n]} {s[0]['sum_wire_mm'][names[kind]]:.0f} mm" for n, s in slices.items())
        fig.text((left + 0.33) / WIDE, y / height, f"{names[kind]}: {lengths}")
    y = height - 0.16 - 0.16 * 4
    fig.add_artist(plt.Line2D([(left + 0.125) / WIDE], [(y + 0.04) / height], color=INK, marker="s", markersize=2.5, linewidth=0))
    fig.text((left + 0.33) / WIDE, y / height, "registers and gates of the sums")
    fig.add_artist(plt.Line2D([(left + 3.75) / WIDE, (left + 3.75 + 200 * scale) / WIDE], [(height - 0.3) / height] * 2, color=INK, linewidth=3, solid_capstyle="butt"))
    fig.text((left + 3.75) / WIDE, (height - 0.22) / height, "200 µm")
    return save(fig, "array_slices_sums.svg", out)


def main(out=None):
    return [whole(out), sums(out)]


if __name__ == "__main__":
    main(*sys.argv[1:2])
