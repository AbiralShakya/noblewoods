"""Figures of docs/sections/MEMORY.md, drawn from data/derivations/memory_depth.json.

``python -m noblewoods.derivations.memory_depth --write-docs`` calls :func:`write_figures`; each figure is an SVG
under docs/figures/memory/ whose title is its one-line takeaway, computed from the same JSON as the tables.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from noblewoods.derivations.figure_style import SERIES, TEXT, TEXT2, save as _save, style, subplots

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "docs" / "figures" / "memory"


def _short(name: str) -> str:
    w, d = name.replace("freepdk45_", "").split("_b1")[0].split("_")
    return f"{d[1:]}x{w[1:]}"


def fig_intra(d: Dict[str, Any], out: Path) -> Path:
    rows = sorted(d["intra_macro"].values(), key=lambda r: r["rows"] * r["cols"])
    bits = [r["rows"] * r["cols"] for r in rows]
    lo = min(r["added_over_read"] for r in rows)
    hi = max(r["added_over_read"] for r in rows)
    fig, ax = subplots(figsize=(6.4, 3.6))
    ax.plot(bits, [r["read_pj_table"] for r in rows], "o", color=SERIES[0], label="table read energy (no wires)")
    ax.plot(bits, [r["e_added_pj"] for r in rows], "s", color=SERIES[1], label="wire energy, hand estimate")
    meas = [s for s in d["spice_check"] if s.get("predicted_added_pj")]
    nominal = {}
    for s in meas:                                     # the nominal setting of each macro: its shortest period
        k = s["macro"]
        if k not in nominal or (s["period_ns"], s["edge_ps"]) < (nominal[k]["period_ns"], nominal[k]["edge_ps"]):
            nominal[k] = s
    for i, s in enumerate(nominal.values()):
        r = d["intra_macro"][s["macro"]]
        x = r["rows"] * r["cols"]
        ax.plot([x], [s["primary_window"]["d_read_pj"]], "D", color=SERIES[2], mfc="white", mew=2,
                label="wire energy, ngspice (read)" if i == 0 else None)
    seen: Dict[int, int] = {}
    for r, x in sorted(zip(rows, bits), key=lambda t: (t[1], t[0]["read_pj_table"])):
        k = seen[x] = seen.get(x, -1) + 1             # stack the labels of shapes with the same bit count
        ax.annotate(_short(r["macro"]), (x, r["read_pj_table"]), textcoords="offset points", xytext=(6, -10 + 9 * k),
                    fontsize=7, color=TEXT2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("bits in the macro's array")
    ax.set_ylabel("energy per access (pJ)")
    ax.set_title(f"The bitline and wordline wire the netlists leave out adds {100 * lo:.0f}-{100 * hi:.0f}% "
                 "to a macro's read energy", loc="left", color=TEXT)
    ax.legend(loc="upper left", fontsize=8)
    return _save(fig, "intra_macro_wires", out)


def fig_spice(d: Dict[str, Any], out: Path) -> Path:
    meas = [s for s in d["spice_check"] if s.get("predicted_added_pj")]
    labels, rd, wr, pred = [], [], [], []
    for s in sorted(meas, key=lambda s: (s["macro"], s["period_ns"], s["edge_ps"])):
        for win in ("primary_window", "shifted_quarter"):
            offset = s[win]["offset_cycles"]
            labels.append(f"{_short(s['macro'])}  T={s['period_ns']:g} ns  edge {s['edge_ps']:g} ps"
                          f"  window {offset:+g}T")
            rd.append(s[win]["d_read_pj"])
            wr.append(s[win]["d_write_pj"])
            pred.append(s["predicted_added_pj"])
    fig, ax = subplots(figsize=(6.4, 0.45 * len(labels) + 1.2))
    y = list(range(len(labels)))[::-1]
    ax.plot(pred, y, "|", color=TEXT, ms=14, mew=2, label="hand estimate")
    ax.plot(rd, y, "o", color=SERIES[0], label="ngspice, read")
    ax.plot(wr, y, "s", color=SERIES[1], label="ngspice, write")
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlabel("energy the wires add per access (pJ)")
    ax.set_xlim(0, max(rd + wr + pred) * 1.15)
    ratio = [a / p for a, p in zip(rd, pred)]
    ax.set_title(f"ngspice puts the read increment at {min(ratio):.2f}-{max(ratio):.2f}x the hand estimate "
                 "across the paired integration windows", loc="left", color=TEXT)
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "intra_macro_spice", out)


def fig_htree(d: Dict[str, Any], out: Path) -> Path:
    h = d["htree"]["regions"]
    R = [r["regions"] for r in h]
    fig, (a1, a2) = subplots(1, 2, figsize=(7.2, 3.2))
    a1.plot(R, [r["distribution_pj_per_bit"] for r in h], "o-", color=SERIES[0], label="H-tree")
    a1.plot(R, [r["energy_pj_per_bit_total"] - r["distribution_pj_per_bit"] for r in h], "s-", color=SERIES[1],
            label="macro read")
    a1.set_xscale("log", base=4)
    a1.set_yscale("log")
    a1.set_xlabel("H-tree regions (each with its own port)")
    a1.set_ylabel("pJ per bit read")
    a1.legend(fontsize=8)
    a2.plot(R, [100 * r["layer_pair_fraction"] for r in h], "o-", color=SERIES[0])
    a2.set_xscale("log", base=4)
    a2.set_xlabel("H-tree regions")
    a2.set_ylabel("% of ideal layer pair, balanced words")
    r1 = h[0]
    fig.suptitle(f"One 16 MiB H-tree costs {r1['distribution_pj_per_bit'] / (r1['energy_pj_per_bit_total'] - r1['distribution_pj_per_bit']):.0f}x "
                 f"the macro per bit and uses {100 * r1['layer_pair_fraction']:.0f}% of two ideal layers; "
                 "smaller regions reduce both", x=0.02, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    return _save(fig, "htree_regions", out)


def fig_htree_real(d: Dict[str, Any], out: Path) -> Path:
    blocks = d["htree_real_data"]["regions"]
    fig, axes = subplots(1, len(blocks), figsize=(3.6 * len(blocks), 2.9), sharey=True)
    for ax, b in zip(axes, blocks):
        rows = b["rows"]
        names = [("random bits" if r["class"].startswith("random") else f"{r['class']} {r['format']}") for r in rows]
        names.append("random bits, timed for m=2")
        vals = [r["distribution_pj_per_bit"] for r in rows] + [b["worst_case_timing"]["distribution_pj_per_bit"]]
        cols = [TEXT2] + [SERIES[0]] * (len(rows) - 1) + [SERIES[1]]
        y = list(range(len(vals)))[::-1]
        ax.barh(y, vals, color=cols, height=0.6)
        ax.set_yticks(y, names, fontsize=7)
        ax.set_title(f"{b['regions']} region{'s' if b['regions'] > 1 else ''}", fontsize=9, color=TEXT)
        ax.set_xlabel("distribution pJ/bit")
        ax.grid(axis="y", visible=False)
    b0 = blocks[0]
    real = [r["over_control"] for r in b0["rows"][1:]]
    fig.suptitle(f"Sampled tensor streams cost {100 * (1 - max(real)):.0f}-{100 * (1 - min(real)):.0f}% less on the tree "
                 f"than random bits; timing for the worst-case neighbour costs "
                 f"{100 * (b0['worst_case_timing']['over_control'] - 1):.0f}% more", x=0.02, ha="left", fontsize=10,
                 color=TEXT)
    fig.tight_layout()
    return _save(fig, "htree_real_data", out)


def fig_tiling(d: Dict[str, Any], out: Path) -> Path:
    t = d["bank_tiling"]
    ok = sorted([r for r in t["shapes"] if "excluded" not in r], key=lambda r: r["total_pj_per_bit"])
    names = [_short(r["macro"]) + f"  ({100 * (r['array_efficiency'] or 0):.0f}% cells)" for r in ok]
    y = list(range(len(ok)))[::-1]
    fig, ax = subplots(figsize=(6.4, 0.5 * len(ok) + 1.3))
    m = [r["macro_pj_per_bit"] for r in ok]
    w = [r["intra_wire_pj_per_bit"] or 0.0 for r in ok]
    h = [r["htree_pj_per_bit"] for r in ok]
    ax.barh(y, m, color=SERIES[1], height=0.6, label="macro (table)", edgecolor="white", linewidth=1)
    ax.barh(y, w, left=m, color=SERIES[3], height=0.6, label="intra-macro wires", edgecolor="white", linewidth=1)
    ax.barh(y, h, left=[a + b for a, b in zip(m, w)], color=SERIES[0], height=0.6, label="H-tree",
            edgecolor="white", linewidth=1)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("pJ per bit read from the 16 MiB pool (one H-tree region)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    ax.set_title(f"The H-tree dominates estimated read energy across the screened macro shapes", loc="left", color=TEXT)
    return _save(fig, "tiling", out)


def fig_tags(d: Dict[str, Any], out: Path) -> Path:
    x = d["tags"]["example"]
    lg = x["derived_logic"]["energy_pj"]
    items = [("tag/state array read + write", x["state_read_write_pj"], SERIES[0]),
             ("declared control budget", x["control_budget_pj"], TEXT2),
             ("derived compare + encode + LRU logic", sum(lg.values()), SERIES[2]),
             ("one line read from the data array", x["line_read_pj"], SERIES[1])]
    fig, ax = subplots(figsize=(6.4, 2.4))
    y = list(range(len(items)))[::-1]
    ax.barh(y, [v for _, v, _ in items], color=[c for *_, c in items], height=0.6)
    for yy, (_, v, _) in zip(y, items):
        ax.text(v, yy, f" {v:.3g} pJ", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [n for n, *_ in items], fontsize=8)
    ax.set_xlabel("pJ per lookup")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"State array and counted gates for the {x['ways']}-way cache example", loc="left", color=TEXT)
    return _save(fig, "tags", out)


def write_figures(d: Dict[str, Any], out: Path = FIG_DIR) -> List[Path]:
    with style():
        figs = [fig_intra, fig_htree, fig_htree_real, fig_tiling, fig_tags]
        if any(s.get("predicted_added_pj") for s in d["spice_check"]):
            figs.insert(1, fig_spice)
        return [f(d, out) for f in figs]
