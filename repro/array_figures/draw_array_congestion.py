"""docs/figures/array_congestion.png: how full the vertical metals are in each cell of the global router's grid, the failed floorplan of Ports beside those of Ports and Fed that route, one scale of length and of colour, from data/congestion_*.npz.xz.

usage: python repro/array_figures/draw_array_congestion.py [FOLDER]"""
import sys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from array_look import ACCENT, DARK, INK, WIDE, packed, save, start

DESIGNS = (("c_failed", "Ports, 370 µm"), ("c_routed", "Ports, 431 µm"), ("d", "Fed, 509 µm"))
GREYS = LinearSegmentedColormap.from_list("fill", ["#ffffff", "#dcdcdc", "#a6a6a6", "#3c3c3c"])
LOW, HIGH = 0.4, 1.0


def full(d):
    """Part of the tracks of metal 4 and metal 6 taken, and where any vertical metal has more wires than tracks."""
    tracks, taken = d["tracks"].astype(float), d["taken"].astype(float)
    return taken[1:].sum(0) / np.maximum(tracks[1:].sum(0), 1), np.clip(taken - tracks, 0, None).sum(0)


def foot(about):
    """The foot of the macros nearest to the mesh, um."""
    return max(m[1] for m in about["macros"])


def paint(ax, d, dot):
    part, over = full(d)
    u = 2000.0
    x, y = np.append(d["x"], 2 * d["x"][-1] - d["x"][-2]) / u, np.append(d["y"], 2 * d["y"][-1] - d["y"][-2]) / u
    mesh = ax.pcolormesh(x, y, part, cmap=GREYS, vmin=LOW, vmax=HIGH, rasterized=True, linewidth=0)
    for x0, y0, x1, y1 in d["about"]["macros"]:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK, linewidth=0.6))
    j, i = np.nonzero(over)
    ax.scatter((x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2, s=dot, marker="s", color=ACCENT, linewidths=0, zorder=5)
    ax.tick_params(length=2.5, width=0.6)
    return mesh


def main(out=None):
    plt = start()
    data = [(packed(f"congestion_{n}.npz.xz"), says) for n, says in DESIGNS]
    scale, left, gap, bottom = 0.00205, 0.55, 0.16, 0.42
    height = bottom + 3770 * scale + 0.62
    fig = plt.figure(figsize=(WIDE, height))
    x = left
    for k, (d, says) in enumerate(data):
        w, h = d["about"]["die_um"]
        ax = fig.add_axes([x / WIDE, bottom / height, w * scale / WIDE, h * scale / height])
        mesh = paint(ax, d, 1.5)
        ax.set_xlim(0, w); ax.set_ylim(0, h)
        ax.set_xticks([0, 300]); ax.set_yticks(range(0, int(h), 500), range(0, int(h), 500) if k == 0 else [""] * len(range(0, int(h), 500)))
        ax.set_xlabel("µm")
        over = d["about"]["router_report"]["Total"][2]
        ax.set_title(f"{says}\n{over} over", loc="left", pad=4)
        x += w * scale + gap
    x += 0.5
    near, tall = (WIDE - 0.08 - x) / max(d["about"]["die_um"][0] for d, _ in data), 300
    y = height - 0.62 - tall * near
    for d, says in data:
        w, f = d["about"]["die_um"][0], foot(d["about"])
        ax = fig.add_axes([x / WIDE, y / height, w * near / WIDE, tall * near / height])
        paint(ax, d, 2.2)
        ax.set_xlim(0, w); ax.set_ylim(f - 100, f + 200)
        ax.set_xticks(range(0, int(w), 100)); ax.set_yticks(range(int(np.ceil((f - 100) / 100) * 100), int(f + 200), 100))
        ax.set_title(f"{says}: foot of the top macro", loc="left", pad=4)
        y -= tall * near + 0.52
    bar = fig.add_axes([x / WIDE, (bottom + 0.42) / height, 1.7 / WIDE, 0.12 / height])
    c = fig.colorbar(mesh, cax=bar, orientation="horizontal", ticks=[0.4, 0.6, 0.8, 1.0])
    c.ax.set_xticklabels(["40%", "60%", "80%", "100%"]); c.outline.set_linewidth(0.5)
    fig.text(x / WIDE, (bottom + 0.6) / height, "tracks of metal 4 and 6 taken")
    fig.add_artist(plt.Line2D([(x + 0.05) / WIDE], [(bottom + 0.02) / height], color=ACCENT, marker="s", markersize=5, linewidth=0))
    fig.text((x + 0.18) / WIDE, (bottom - 0.02) / height, "more wires than tracks")
    return [save(fig, "array_congestion.png", out)]


if __name__ == "__main__":
    main(*sys.argv[1:2])
