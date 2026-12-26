"""docs/figures/tile_schedule.svg from the CSV tables: one expert tile on 128 rows, one clock = one unit of the axis.

usage: python repro/tile_schedule/figure.py"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INK, SOFT, OTHER = "#191919", "#666666", "#d9d9d9"
LANES = (("weight bus", "#257de0"), ("old sum read", "#f47230"), ("new sum written", "#00b894"))
PANELS = (("expert_128_read_too_early", "16 blocks in turn (one whole expert): fold 1 reads at 136, the sum can be read from 138. All 1,024 sums wrong."),
          ("expert_128_one_more_block", "17 blocks in turn: fold 1 reads at 144. All sums right, no stall."),
          ("expert_128_shortest_stall", "16 blocks, fold 1 held for 2 clocks, weight groups sent by their last possible clock: reads at 138. All sums right."))


def rows(name):
    return list(csv.DictReader(open(HERE / "schedules" / f"{name}.csv", newline="")))


def draw(ax, table, first, last, label):
    for lane, (name, colour) in enumerate(LANES):
        y = len(LANES) - 1 - lane
        for r in table:
            t = int(r["clock"])
            if not first <= t < last:
                continue
            if lane == 0:
                tile, on, mark = r["weight_tile"], r["weight_group"] != "", r["weight_group"]
            elif lane == 1:
                tile, on, mark = r["vector_tile"], r["read_enable"] == "1" and r["vector"] != "", ""
            else:
                tile, on, mark = r["write_tile"], r["write_enable"] == "1", ""
            if not on:
                continue
            ours = tile in ("0.0", "0.1")
            ax.bar(t, 0.62, width=1, bottom=y - 0.31, align="edge", color=colour if ours else OTHER, edgecolor="white", linewidth=0.3 if last - first > 100 else 1)
            if label and (lane or ours):
                ax.text(t + 0.5, y, (f"g{mark}" if lane == 0 else tile), ha="center", va="center", fontsize=6.5, color=INK if not ours or lane else "white")
            elif ours and not label and lane:
                late = t > last - 40
                ax.text(t + (-0.8 if late else 1.6), y + 0.40, f"tile {tile}, {t}", ha="right" if late else "left", va="bottom", fontsize=6.5, color=INK)
        ax.axhline(y - 0.5, color="#eeeeee", linewidth=0.6, zorder=0)
    ax.set_xlim(first, last)
    ax.set_ylim(-0.55, len(LANES) - 0.25)
    ax.set_yticks([2, 1, 0], [n for n, _ in LANES] if not label else [""] * 3, fontsize=7.5, color=INK)
    ax.tick_params(axis="both", length=2, colors=SOFT, labelsize=7)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")


def main():
    plt.rcParams["svg.hashsalt"], plt.rcParams["svg.fonttype"] = "vlsr", "none"
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(3, 2, figsize=(11, 6.3), width_ratios=(1.75, 1), gridspec_kw=dict(hspace=0.62, wspace=0.05, left=0.095, right=0.99, top=0.90, bottom=0.08))
    for (name, says), (whole, near) in zip(PANELS, axes):
        table = rows(name)
        draw(whole, table, 0, 276, False)
        draw(near, table, 130, 154, True)
        whole.set_title(says, loc="left", fontsize=8.5, color=INK, pad=9)
        near.axvline(138, color=INK, linewidth=0.9, linestyle=(0, (3, 2)))
        near.set_xticks(range(130, 155, 4))
        for r in table:
            if r["stall"] == "1":
                near.axvspan(int(r["clock"]), int(r["clock"]) + 1, color="#f2f2f2", zorder=-1)
    axes[0][1].text(138.15, 2.42, "tile 0.0's sum can be read", fontsize=6.5, color=INK, va="bottom")
    axes[2][1].text(136.95, 2.42, "stall", fontsize=6.5, color=INK, va="bottom", ha="center")
    for ax in axes[-1]:
        ax.set_xlabel("clock (column 0)", fontsize=7.5, color=SOFT)
    fig.suptitle("Expert tile, 1 token, 128 rows, 16 rows of weights a clock. Colour: tile 0.0 (block 0, fold 0) and tile 0.1. Grey: other blocks. Right: clocks 130 to 154.",
                 x=0.012, y=0.975, ha="left", fontsize=8.5, color=SOFT)
    out = ROOT / "docs/figures/tile_schedule.svg"
    fig.savefig(out, metadata={"Date": None})
    fig.savefig("/tmp/tile_schedule.png", dpi=130)


if __name__ == "__main__":
    main()
