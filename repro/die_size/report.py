"""Tables, yield, cost and the plot of docs/results/die_size.md, from rows_one.json, four.json and, for every chip whose bus the count of accuracy.bus_edge changed, repro/edge_wires/sizes.json. Seconds; no step is priced.

    python repro/die_size/report.py"""
from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT)]
from vlsr.cost import gross_dies_per_wafer, negative_binomial_yield  # noqa: E402

MODELS = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B"}
WAYS = ("plain", "rebalanced")
DENSITIES = (0.05, 0.1, 0.2, 0.3, 0.5)          # defects a cm2: an assumption, swept
CLUSTER = 2.0                                   # negative binomial; 1 and 5 are shown beside it
WAFER = 294.0                                   # mm, 300 less a 3 mm edge
BUS = 1127310388782.664 / sqrt(840) * 6.025e-9  # bytes a clock for each mm of side: 27,168 wires through 29.0 mm, the engine's


SHAPE = ("model", "die", "way", "arrays", "stacks", "ports", "load", "lanes", "regions")


def rows(name="one"):
    """``one``: as first run, the bus counted along one whole side. ``now``: the same with the chips priced again on wires counted from their stacks. ``printed``: those on a die of stated outline."""
    if name in ("now", "printed"):
        again = json.loads((ROOT / "repro/edge_wires/sizes.json").read_text())
        if name == "printed":
            return [r for r in again if r["outline"]]
        fresh = {tuple(r.get(k) for k in SHAPE): r for r in again if not r["outline"]}
        return [fresh.get(tuple(r.get(k) for k in SHAPE), r) for r in rows()]
    path = HERE / f"rows_{name}.json"
    return json.loads(path.read_text()) if path.exists() else []


def edge_mm(row):
    """The mm of edge a square die's bus starts along (vlsr/bus_edge.py), 20.7 mm2 of controllers a stack."""
    from vlsr.bus_edge import along
    return sum(along(sqrt(row["die"]), row["stacks"], 12.8, 0.5, 20.7 * row["stacks"], 8.0))


STACKS = {"qwen4_35b_a3b": 2, "qwen3_8b": 1}    # the fewest that hold the model


def best(found, model, way, die, stacks=None):
    """The fastest chip of that size filled that way with that many stacks, or None."""
    fits = [r for r in found if r.get("model") == model and r["way"] == way and r["die"] == die and "tokens_per_s" in r and r["stacks"] == (stacks or STACKS[model])]
    return max(fits, key=lambda r: r["tokens_per_s"]) if fits else None


def takeover(load, per_array, fixed, extra=1.25, stacks=2):
    """The same in mm2 with the bus counted from the stacks: the smallest square die at which its arrays ask for more."""
    return next((s for s in range(210, 859) if extra * 64 * load * (s - fixed) / per_array > BUS * edge_mm({"die": s, "stacks": stacks})), None)


def crossing(load, per_array, fixed, sides=1, extra=1.25):
    """Side in mm at which ``n = (S^2 - fixed) / per_array`` arrays that load ``load`` rows ask for more than the bus brings in."""
    k = sides * BUS / (extra * 64 * load) * per_array
    return (k + sqrt(k * k + 4 * fixed)) / 2


def spare(area, fixed, arrays, density, cluster=CLUSTER, steps=4000):
    """Chance that all of a die works but for at most one array and its lanes and SRAM (defects Poisson, their rate gamma distributed)."""
    from math import exp, gamma
    a, d, total, weight = (area - fixed) / arrays / 100, density, 0.0, 0.0
    for i in range(steps):
        g = (i + 0.5) * 12 / steps
        w = g ** (cluster - 1) * exp(-cluster * g) * cluster ** cluster / gamma(cluster)
        one = exp(-g * d * a)
        total += w * exp(-g * d * fixed / 100) * (one ** arrays + arrays * (1 - one) * one ** (arrays - 1))
        weight += w
    return total / weight


def good_dies(area, density, cluster=CLUSTER):
    return gross_dies_per_wafer(area, WAFER) * negative_binomial_yield(area, density, cluster)


def price(area, dies, stacks, density):
    """Dollars for a good package at 45 nm, vlsr/dollar_model.py's central inputs: (package, its good logic dies). Interposer: dies and stacks and a fifth more, an estimate."""
    from vlsr.dollar_model import Die, Package, package_cost
    found = package_cost(Package("package", (Die("logic", area, 45, count=dies),), hbm_stacks=stacks, hbm_gb_per_stack=48 * 2 ** 30 / 1e9,
                                 interposer_mm2=1.2 * (area * dies + stacks * 156.2), overrides={"defect_density_per_cm2": density}))
    return found["usd"], found["silicon"]


def plot(found, printed, sizes, path):
    """Tokens a second for each mm2 against die size, as SVG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "die_size", "font.family": "sans-serif", "font.size": 10})
    ink, grey, accent = "#2b2b2b", "#8a8a8a", "#6d28d9"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, constrained_layout=True)
    for ax, (model, title) in zip(axes, MODELS.items()):
        for way, colour, marker in (("plain", grey, "s"), ("rebalanced", accent, "o")):
            line = [r for r in (best(found, model, way, s) for s in sizes) if r]
            x, y = [r["die"] for r in line], [r["tokens_per_s"] / r["die"] for r in line]
            ax.plot(x, y, color=colour, lw=2)
            for r, a, b in zip(line, x, y):
                ax.plot(a, b, marker, ms=7, mec=colour, mew=1.8, mfc=colour if r["edge_share"] > 0.05 else "white")
            at, shift = (1, (12, -4)) if (model, way) == ("qwen4_35b_a3b", "rebalanced") else (4, (0, 13 if way == "rebalanced" else -20))
            ax.annotate(way, (x[at], y[at]), xytext=shift, textcoords="offset points", ha="left" if at == 1 else "center", color=colour)
        line = [r for r in (best(printed, model, "rebalanced", s) for s in sizes) if r] if model == "qwen4_35b_a3b" else []
        if line:
            ax.plot([r["die"] for r in line], [r["tokens_per_s"] / r["die"] for r in line], "o:", color=accent, lw=1.5, ms=5)
            ax.annotate("26.0 mm wide,\nHBM on two sides", (line[0]["die"], line[0]["tokens_per_s"] / line[0]["die"]), xytext=(8, 10), textcoords="offset points", ha="center", color=accent, fontsize=8.5)
        ax.axvline(858, color=ink, lw=1)
        ax.text(850, 0.02, "scanner's field\n858 mm\u00b2", ha="right", va="bottom", color=ink, fontsize=8.5)
        if model == "qwen4_35b_a3b":
            at = takeover(16, 81.3, 60)
            ax.axvline(at, color=accent, lw=1, ls="--")
            ax.text(at - 6, 0.02, f"edge takes over\n{at:.0f} mm\u00b2, by hand", ha="right", va="bottom", color=accent, fontsize=8.5)
        ax.set(title=title, xlabel="Die, mm\u00b2", xlim=(80, 900), ylim=(0, 0.8))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Tokens a second for each mm\u00b2")
    fig.supxlabel("Filled: more than a twentieth of the step waits for the die's edge. Hollow: it does not. 45 nm, 16 users, simulation.", fontsize=8.5, color=ink)
    fig.savefig(path, metadata={"Date": None})


def main():
    found, printed = rows("now"), rows("printed")
    sizes = sorted({r["die"] for r in found})
    for model, title in MODELS.items():
        chosen = {(w, s): best(found, model, w, s) for w in WAYS for s in sizes}
        density = min(r["tokens_per_s"] / r["die"] for r in chosen.values() if r)
        print(f"\n### {title}; same traffic: {density:.3f} tokens a second a mm2\n")
        print("| Die, mm2 | Way | Arrays, stacks, lanes | Used, mm2 | Tokens/s | a mm2 | mJ a token, busy | same traffic | Waits for its edge, % of step |\n|---:|---|---|---:|---:|---:|---:|---:|---:|")
        for s in sizes:
            for w in WAYS:
                r = chosen[w, s]
                if not r:
                    print(f"| {s} | {w} | none | | | | | | |")
                    continue
                same = r["mj_per_token"] + 1e3 * r["idle_w"] * (1 / (density * s) - 1 / r["tokens_per_s"])
                print(f"| {s} | {w} | {r['arrays']}, {r['stacks']}, x{r.get('lanes', 1.0):g} | {r['area']['used']:.0f} | {r['tokens_per_s']:.1f} | {r['tokens_per_s'] / s:.3f} | {r['mj_per_token']:.0f} | {same:.0f} | {100 * r['edge_share']:.0f} |")
        print("\nPrinted outlines:", [(r["outline"], r["way"], r["arrays"], r.get("lanes"), round(r["tokens_per_s"], 1), round(r["edge_share"], 2)) for r in printed if r.get("model") == model and "tokens_per_s" in r])
        print("\nTwo stacks where one holds the model:", [(s, w, round(r["tokens_per_s"], 1), round(r["mj_per_token"])) for s in sizes for w in WAYS if STACKS[model] == 1 and (r := best(found, model, w, s, 2))])
        print("\nTokens a second from one wafer's good dies, thousands\n\n| Die | Way |", " | ".join(f"{d:g}" for d in DENSITIES), "|")
        for s in sizes:
            for w in WAYS:
                if chosen[w, s]:
                    print(f"| {s} | {w} |", " | ".join(f"{good_dies(s, d) * chosen[w, s]['tokens_per_s'] / 1e3:.1f}" for d in DENSITIES), "|")
    print("\n### Yield\n")
    for s in (*sizes, 210):
        print(s, gross_dies_per_wafer(s, WAFER), [f"{negative_binomial_yield(s, d, CLUSTER):.2f} {good_dies(s, d):.0f}" for d in DENSITIES], "cluster 1, 5 at 0.1:", [round(negative_binomial_yield(s, 0.1, c), 2) for c in (1.0, 5.0)])
    print("one spare array at 840, plain:", [round(spare(797, 60, 10, d), 2) for d in DENSITIES])
    print("\n### Dollars for a good package (its good logic dies)")
    for d in DENSITIES:
        print(d, "one of 840, two stacks", [round(x) for x in price(840, 1, 2, d)], "four of 210, four stacks", [round(x) for x in price(210, 4, 4, d)], "four of 210, two stacks", [round(x) for x in price(210, 4, 2, d)], "a 210 alone, one stack", [round(x) for x in price(210, 1, 1, d)])
    print("\n### One of 840 against four of 210 that share the step: tokens/s; thousands a wafer by defect density; dollars of package for each token a second at 0.1")
    four = json.loads((HERE / "four.json").read_text())
    for model in MODELS:
        for way in WAYS:
            one, parts = best(found, model, way, 840)["tokens_per_s"], four[f"{model} {way}"]["tokens_per_s"]
            each = best(found, model, way, 210)["tokens_per_s"]
            print(model, way, f"one {one:.1f}, four {parts:.1f} ({parts / one - 1:+.0%}), a 210 alone {each:.1f}",
                  "one", [round(good_dies(840, d) * one / 1e3, 1) for d in DENSITIES], "four", [round(good_dies(210, d) / 4 * parts / 1e3, 1) for d in DENSITIES],
                  "alone", [round(good_dies(210, d) * each / 1e3, 1) for d in DENSITIES],
                  f"$ {price(840, 1, STACKS[model], 0.1)[0] / one:.2f}, {price(210, 4, 4, 0.1)[0] / parts:.2f}, two shared stacks {price(210, 4, 2, 0.1)[0] / parts:.2f}, alone {price(210, 1, STACKS[model], 0.1)[0] / each:.2f}",
                  "even at", next((d / 1000 for d in range(0, 500) if good_dies(210, d / 1000) / 4 * parts > good_dies(840, d / 1000) * one), None))
    eight = best(found, "qwen4_35b_a3b", "rebalanced", 720)["tokens_per_s"]
    print("one spare array, rebalanced, all sold with eight:", [round(gross_dies_per_wafer(840, WAFER) * spare(831, 60, 9, d) * eight / 1e3, 1) for d in DENSITIES])
    plot(found, printed, sizes, ROOT / "docs/results/die_size.svg")
    print("\n### Where the edge takes over: side mm, area mm2")
    for name, load, a, fixed in (("plain, 2 stacks", 8, 73.6, 60), ("rebalanced x1.5, 2 stacks", 16, 81.3, 60), ("rebalanced x2, 2 stacks", 16, 85.6, 60)):
        print(name, "as first counted", round(crossing(load, a, fixed) ** 2), "counted from the stacks", takeover(load, a, fixed))


if __name__ == "__main__":
    main()
