"""The table and the figure of docs/studies/recurrent_state.md, from points.json. ``main`` writes both; the test compares the page with ``table``."""
from __future__ import annotations

import statistics

import recurrent_state_study as study

PAGE = study.ROOT / "docs/studies/recurrent_state.md"
FIGURE = study.ROOT / "docs/figures/recurrent_state_balance.svg"
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768, 131072)
LIMIT = {"memory:hbm": "memory", "compute:vpu": "lanes"}


def point(held, **job):
    return held[study.key(job)]


def ms(p, kind="state"):
    return 1e3 * p["kinds"][kind]["time_s"]


def layer(p, recurrent):
    """Seconds of one layer's mixer, projections included: the median over the layers of that kind (every fourth layer is attention)."""
    return statistics.median(t for name, t in p["layer_mixer_s"].items() if name[1:].isdigit() and (not recurrent or (int(name[1:]) + 1) % 4))


def crossover(held, machine, variant, users):
    """Tokens of context at which a grouped-query layer takes as long as the recurrent one, between simulated lengths by a straight line."""
    target = layer(point(held, machine=machine, variant=variant, users=users, how=True), True)
    rows = [(c, layer(point(held, machine=machine, variant=None, mixer="gqa", users=users, context=c), False)) for c in CONTEXTS]
    for (a, t), (b, u) in zip(rows, rows[1:]):
        if t <= target <= u:
            return a + (b - a) * (target - t) / (u - t)
    return None


def table(held):
    out = ["| 16 users | The update waits for | Update, ms a step: equation | simulated | Its share of the step | Tokens/s, 32 of 256 | 16 of 256 | 64 of 128 | Better kernel at 256, tokens/s | Attention as dear at, tokens |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, facts in study.MACHINES.items():
        p = {v: point(held, machine=m, variant=v, users=16, how=True) for v in study.VARIANTS}
        old, new, base = p["released"], p["wide"], p["released"]["tokens_per_s"]
        written = {h: point(held, machine=m, variant="wide", mixer=f"written:{h}")["tokens_per_s"] for h in ("fused", "deferred_arrays")}
        bound = max(new["state"]["bound"], key=new["state"]["bound"].get)
        hand = [1e3 * max(study.floor(m, v)) for v in ("released", "wide")]
        out.append(f"| {facts['name']} | {LIMIT[bound]} | {hand[0]:.2f}, {hand[1]:.1f} | {ms(old):.2f}, {ms(new):.1f} | {100 * ms(old) / 1e3 / old['step_s']:.0f}%, {100 * ms(new) / 1e3 / new['step_s']:.0f}% | "
                   + " | ".join(f"x {p[v]['tokens_per_s'] / base:.2f}" for v in ("wide", "wide_half", "heads64"))
                   + f" | x {written['deferred_arrays'] / written['fused']:.2f} | " + ", ".join(f"{crossover(held, m, v, 16):,.0f}" for v in ("released", "wide")) + " |")
    return "\n".join(out)


def splice(text, name, body):
    start, end = f"<!-- table:{name} -->", "<!-- end -->"
    i = text.index(start) + len(start)
    return text[:i] + "\n\n" + body + "\n\n" + text[text.index(end, i):]


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "path", "svg.hashsalt": "recurrent_state"})
    ink, soft = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    x = np.logspace(-1.1, 1.4, 400)
    for how, colour, label in (("fused", "#257de0", "as kernels do it now: 4 operations, 8 bytes"), ("scaled", "#f47230", "decay kept beside the state: 3, 8"),
                               ("deferred", "#00b894", "and written once in 16 steps: 3.2, 4.5")):
        ax.plot(x, np.maximum(study.lane_ops("wide", how) / x, study.bytes_a_cell("wide", how)), color=colour, lw=2, label=label)
    for m, f in study.MACHINES.items():
        b = f["lane_ops"] / f["memory"]
        ax.axvline(b, color=soft, lw=0.7, ls=(0, (3, 3)), zorder=0)
        ax.text(b, 71, f["name"], rotation=0, ha="center", va="bottom", color=ink, fontsize=8)
    ax.set(xscale="log", yscale="log", xlim=(x[0], x[-1]), ylim=(3, 68), xlabel="Lane operations the machine does while its memory moves one byte", ylabel="Cost of one state cell, in bytes' worth\nof the machine's memory time")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20], ["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.set_yticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    ax.minorticks_off()
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.text(0.088, 5.2, "the lanes bind", color=soft)
    ax.text(3.6, 3.35, "the memory binds", color=soft)
    ax.legend(frameon=True, loc="upper right", bbox_to_anchor=(1.0, 0.97), fontsize=8.5, framealpha=1, facecolor="white", edgecolor="white")
    fig.tight_layout()
    fig.savefig(FIGURE, metadata={"Date": None})
    return fig


def main():
    held = study.load()
    if PAGE.exists():
        PAGE.write_text(splice(PAGE.read_text(), "machines", table(held)))
    figure().savefig("/tmp/recurrent_state_balance.png", dpi=130)
    print(table(held))


if __name__ == "__main__":
    main()
