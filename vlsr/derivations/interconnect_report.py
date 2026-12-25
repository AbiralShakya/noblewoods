"""Figures and docs/INTERCONNECT.md for the interconnect study (vlsr.derivations.interconnect).

Every number the document shows is read from data/derivations/interconnect.json and interconnect_spice.json here;
the prose around them is fixed text. Regenerate with ``python -m vlsr.derivations.interconnect figures doc``
(or ``all`` to rerun the studies and ngspice first).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Sequence

# Categorical palette (fixed order; validated light-mode series of the repository's chart style).
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 6,
        "savefig.dpi": 160, "figure.dpi": 160, "axes.titlesize": 11, "axes.titleweight": "bold",
    })
    return plt


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png")
    import matplotlib.pyplot as plt

    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
# Derived views of the data
# ----------------------------------------------------------------------------------------------------------

def wires(s, layer="M6", rx="full_swing", clock=None):
    return [r for r in s["wires"] if r["layer"] == layer and r["receiver"] == rx
            and (clock is None or r["clock_ghz"] == clock)]


# ----------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------

def figures(data: Dict[str, Any], out: Path) -> None:
    plt = _plt()
    s = data["study"]

    # 1. on-die wires: energy vs length
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, f in enumerate((0.5, 1.8, 3.0)):
        rs = wires(s, clock=f)
        ax.plot([r["length_mm"] for r in rs], [r["e_pj"] for r in rs], "-o", color=C[i], label=f"full swing, {f:g} GHz")
    rs = wires(s, rx="strongarm", clock=1.8)
    ax.plot([r["length_mm"] for r in rs], [r["e_pj"] for r in rs], "--s", color=C[3], label="low swing + StrongARM, 1.8 GHz")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("wire length (mm), M6"), ax.set_ylabel("energy (pJ/bit, random data)")
    ax.set_title("On-die wire: energy grows with length; low swing wins past ~1 mm")
    ax.legend(fontsize=8)
    _save(fig, out, "wire_energy_vs_length")

    # 2. on-die wires: lane rate vs length (the clock is the ceiling)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, (layer, f) in enumerate((("M6", 3.0), ("M8", 3.0), ("M6", 1.8))):
        rs = wires(s, layer=layer, clock=f)
        ax.plot([r["length_mm"] for r in rs], [r["rate_gbps"] for r in rs], "-o", color=C[i], label=f"{layer}, clock {f:g} GHz")
    rs = wires(s, rx="strongarm", clock=1.8)
    ax.plot([r["length_mm"] for r in rs], [r["rate_gbps"] for r in rs], "--s", color=C[3], label="M6 low swing, 1.8 GHz")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("wire length (mm)"), ax.set_ylabel("lane rate (Gb/s)")
    ax.set_title("Single-bit-in-flight lanes fall off the clock at a few mm")
    ax.legend(fontsize=8)
    _save(fig, out, "wire_rate_vs_length")

    # 2b. parallel links: energy vs rate (the clock)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    names = []
    for r in s["rate"]:
        if r["name"] not in names:
            names.append(r["name"])
    for i, n in enumerate(names):
        rs = [r for r in s["rate"] if r["name"] == n]
        ax.plot([r["rate_gbps"] for r in rs], [r["e_pj"] for r in rs], "-o", color=C[i], label=n)
    ax.set_yscale("log")
    ax.set_xlabel("lane rate (Gb/s) = clock, one bit per cycle"), ax.set_ylabel("energy (pJ/bit, random data)")
    ax.set_title("Parallel links: a faster clock costs energy only through bigger drivers")
    ax.legend(fontsize=8)
    _save(fig, out, "parallel_energy_vs_rate")

    # 3. vertical: bandwidth density vs pitch, ESD on/off
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    v = s["vertical"]
    for i, (kind, lab) in enumerate((("hybrid_bond_3d", "hybrid bond"), ("microbump_3d", "microbump"))):
        for j, esd in enumerate(("none", "cdm")):
            rs = [r for r in v[kind] if r["esd"] == esd]
            ax.plot([r["pitch_um"] for r in rs], [r["gbps_per_mm2"] / 1000 for r in rs], "-o" if esd == "none" else "--o",
                    color=C[i], alpha=1.0 if esd == "none" else 0.7,
                    label=f"{lab}, {'no ESD' if esd == 'none' else 'CDM 5 V ESD'}")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("pad pitch (µm)"), ax.set_ylabel("bandwidth density (Tb/s/mm², 1.8 GHz)")
    ax.set_title("Density follows 1/p² until the I/O cell no longer fits under the pad")
    ax.legend(fontsize=8)
    _save(fig, out, "vertical_density_vs_pitch")

    # 4. the map: energy vs density, all link types + standards
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    pts = [(r["gbps_per_mm2"] / 8, r["e_pj"]) for r in v["hybrid_bond_3d"] if r["esd"] == "cdm"]
    ax.plot(*zip(*pts), "o", color=C[0], label="hybrid bond 1–20 µm (CDM 5 V)")
    pts = [(r["gbps_per_mm2"] / 8, r["e_pj"]) for r in v["microbump_3d"] if r["esd"] == "cdm"]
    ax.plot(*zip(*pts), "o", color=C[1], label="microbump 40–55 µm")
    pts = [(r["gbps_per_mm2"] / 8, r["e_pj"]) for r in v["interposer_25d"] if r["esd"] == "cdm"]
    ax.plot(*zip(*pts), "o", color=C[2], label="interposer 0.5–8 mm, parallel")
    st = s["standards"]["targets"]
    for i, key in enumerate(("ucie_s", "ucie_a", "ucie_3d")):
        t = st[key]
        lo, hi = t["gbyte_s_per_mm2"]
        if lo == hi:
            ax.plot([lo], [t["pj_per_bit"]], "D", color=C[7], markersize=9, label=f"{t['label']} target (upper bound)")
        else:
            ax.plot([lo, hi], [t["pj_per_bit"]] * 2, "-", color=C[4 + i], linewidth=4, alpha=0.6,
                    label=f"{t['label']} target")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("bandwidth density (GB/s per mm² of pad field)"), ax.set_ylabel("energy (pJ/bit)")
    ax.set_title("Every link on one map: energy per bit against bandwidth per area")
    ax.legend(fontsize=7, loc="upper right")
    _save(fig, out, "energy_vs_density_map")


# ----------------------------------------------------------------------------------------------------------
# Document
# ----------------------------------------------------------------------------------------------------------

def _f(x: float, d: int = 3) -> str:
    if x is None:
        return "–"
    if x == 0:
        return "0"
    mag = math.floor(math.log10(abs(x)))
    if mag >= d:
        return f"{x:,.0f}"
    return f"{x:.{max(0, d - 1 - mag)}f}"


def _pct(x: float) -> str:
    return f"{x * 100:+.0f} %"


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def package_link() -> Dict[str, Any]:
    """The published link behind the package_serdes attachment: the catalog's record with its row of sourced_links.json."""
    from vlsr.fabric import catalog
    from vlsr.serdes_links import load_rows

    medium = catalog()["attachments"]["package_serdes"]
    row = next(r for r in load_rows() if r["id"] == medium["published_link"]["row"])
    return {**row, **medium["published_link"], "gbps_per_lane": medium["gbps_per_lane"]}


def write_doc(data: Dict[str, Any], spice: Dict[str, Any]) -> str:
    from vlsr.derivations import interconnect_text as T

    s = data["study"]
    return T.render(s, spice, sys.modules[__name__])


import sys  # noqa: E402  (write_doc passes this module to the text template)
