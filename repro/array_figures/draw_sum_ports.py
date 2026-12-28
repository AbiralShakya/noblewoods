"""docs/figures/sum_port_timing.svg: the ports of the two sum macros of columns 0 and 1, clock by clock, from data/sum_port_trace.json (trace_sum_ports.py).

usage: python repro/array_figures/draw_sum_ports.py [FOLDER]"""
import json
import sys

from matplotlib.patches import Polygon, Rectangle

from array_look import ACCENT, DARK, HERE, INK, LIGHT, PALE, WIDE, save, start

FIRST, LAST = 78, 100                           # clocks drawn
LANES = ("sum read, token", "sum written, token", "macro 0, port", "macro 1, port")


def token(bank, address):
    """The token whose sum lies there: bank = its lowest bit, the rest in the address (sum_ports.py)."""
    return 2 * (address & 15) + bank


def cell(ax, t, y, text, face, ink=INK, bus=False):
    h = 0.34
    if bus:                                     # the usual sign for a value on a bus
        ax.add_patch(Polygon([(t, y), (t + 0.12, y + h), (t + 0.88, y + h), (t + 1, y), (t + 0.88, y - h), (t + 0.12, y - h)], facecolor=face, edgecolor=DARK, linewidth=0.7))
    else:
        ax.add_patch(Rectangle((t, y - h), 1, 2 * h, facecolor=face, edgecolor=DARK, linewidth=0.7))
    ax.text(t + 0.5, y - 0.02, text, ha="center", va="center_baseline", color=ink, fontsize=8)


def draw(ax, case):
    latency = case["latency"]
    for t, pair, rd, rb, ra, _, wr, wb, wa, e0, w0, e1, w1 in case["trace"]:
        if pair or not FIRST <= t < LAST:
            continue
        if rd:
            cell(ax, t, 3, token(rb, ra), "white", bus=True)
        if wr:
            cell(ax, t, 2, token(wb, wa), PALE, bus=True)
        for bank, (on, write) in enumerate(((e0, w0), (e1, w1))):
            asked_read, asked_write = rd and rb == bank, wr and wb == bank
            assert on == (asked_read or asked_write) and write == asked_write       # the macro's own pins agree: where both ask, the write is done and the read is lost
            if asked_read and asked_write:
                cell(ax, t, 1 - bank, "R W", ACCENT, "white")
            elif on:
                cell(ax, t, 1 - bank, "W" if write else "R", PALE if write else "white")
            else:
                ax.plot([t, t + 1], [1 - bank] * 2, color=DARK, linewidth=0.7)
    for t in range(FIRST, LAST + 1):
        ax.axvline(t, color=LIGHT, linewidth=0.5, zorder=0)
    ax.set_xlim(FIRST, LAST + 0.05); ax.set_ylim(-0.55, 3.55)
    ax.set_yticks([3, 2, 1, 0], LANES); ax.set_xticks([t + 0.5 for t in range(FIRST, LAST, 2)], range(FIRST, LAST, 2))
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    start_ = 16                                 # token 0 of the first tile is read in clock 16
    ax.text(-0.185, 1.03, f"Written back {latency} clocks after the read: token 0, read in clock {start_}, is written in {start_ + latency}. Whole run:\n"
            f"{case['clocks_with_a_conflict']} of {case['clocks_with_a_read_and_a_write']} clocks with a read and a write ask one macro for both; {case['wrong']:,} of {case['checked']:,} sums wrong.", transform=ax.transAxes, va="bottom", fontsize=8.5, linespacing=1.3)


def main(out=None):
    plt = start()
    cases = json.loads((HERE / "data/sum_port_trace.json").read_text())["cases"]
    fig, axes = plt.subplots(2, 1, figsize=(WIDE, 5.2), gridspec_kw=dict(left=0.165, right=0.98, top=0.83, bottom=0.095, hspace=0.5))
    for ax, name in zip(axes, ("collides", "works")):
        draw(ax, cases[name])
    axes[1].set_xlabel("time, clocks")
    for x, text, face, ink, says in ((0.012, "R", "white", INK, "read"), (0.115, "W", PALE, INK, "write"), (0.225, "R W", ACCENT, "white", "both asked: the write is done, the read is lost")):
        fig.text(x + 0.016, 0.965, text, color=ink, ha="center", va="center", bbox=dict(boxstyle="square,pad=0.3", facecolor=face, edgecolor=DARK, linewidth=0.7))
        fig.text(x + 0.045, 0.965, says, va="center")
    return [save(fig, "sum_port_timing.svg", out)]


if __name__ == "__main__":
    main(*sys.argv[1:2])
