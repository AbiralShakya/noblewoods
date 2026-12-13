"""Figures and docs/INTERCONNECT.md for the interconnect study (noblewoods.derivations.interconnect).

Every number the document shows is read from data/derivations/interconnect.json and interconnect_spice.json here;
the prose around them is fixed text. Regenerate with ``python -m noblewoods.derivations.interconnect figures doc``
(or ``all`` to rerun the studies and ngspice first).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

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


def grid(s, **match):
    return [r for r in s["serdes"]["grid"] if all(r.get(k) == v for k, v in match.items())]


def breakdown_rows(s):
    pick = (("0.5 mm, forwarded clock", dict(length_mm=0.5, eq="none", clocking="forwarded")),
            ("4 mm, forwarded clock", dict(length_mm=4.0, eq="none", clocking="forwarded")),
            ("8 mm, forwarded clock", dict(length_mm=8.0, eq="none", clocking="forwarded")),
            ("8 mm, forwarded + TX FIR", dict(length_mm=8.0, eq="ffe", clocking="forwarded")),
            ("4 mm, CDR", dict(length_mm=4.0, eq="none", clocking="cdr")))
    return [(name, grid(s, mux=8, **m)[0]) for name, m in pick]


TX_PARTS = ("driver", "line", "ffe_fight", "ffe_flop", "tx_pll", "tx_clock_spine", "fwd_clock_lane")
RX_PARTS = ("samplers", "dfe_mux", "rx_pll", "rx_clock_spine", "phase_interpolator", "bang_bang_pd", "cdr_loop_filter")


def die_split(row: Dict[str, Any]) -> Dict[str, float]:
    """pJ/bit dissipated on the transmitting and the receiving die (the serializer on one, the deserializer on the
    other: half of the shift-register energy each). The line's CV^2 is drawn from the TX supply and burnt in the TX
    driver and the channel; it is charged to the TX die."""
    tr = row["transceiver"]
    a = row["activity"]
    tx = rx = 0.0
    for part, e in tr["energy_fixed_pj"].items():
        if part == "ser_des_flops":
            tx += e / 2
            rx += e / 2
        elif part in TX_PARTS:
            tx += e
        else:
            rx += e
    for part, e in tr["energy_toggle_pj"].items():
        if part == "ser_des_flops":
            tx += a * e / 2
            rx += a * e / 2
        elif part in TX_PARTS:
            tx += a * e
        else:
            rx += a * e
    return {"tx": tx, "rx": rx}


def components(row: Dict[str, Any]) -> Dict[str, float]:
    """pJ/bit by circuit block at the row's activity."""
    tr = row["transceiver"]
    a = row["activity"]
    out: Dict[str, float] = {}
    for part, e in tr["energy_fixed_pj"].items():
        out[part] = out.get(part, 0.0) + e
    for part, e in tr["energy_toggle_pj"].items():
        out[part] = out.get(part, 0.0) + a * e
    group = {"driver": "TX driver", "line": "channel CV²", "ffe_fight": "TX FIR", "ffe_flop": "TX FIR",
             "samplers": "samplers", "dfe_mux": "samplers", "ser_des_flops": "SER/DES flops",
             "tx_pll": "PLLs", "rx_pll": "PLLs", "tx_clock_spine": "clock spines + lane",
             "rx_clock_spine": "clock spines + lane", "fwd_clock_lane": "clock spines + lane",
             "phase_interpolator": "CDR", "bang_bang_pd": "CDR", "cdr_loop_filter": "CDR"}
    g: Dict[str, float] = {}
    for k, v in out.items():
        g[group[k]] = g.get(group[k], 0.0) + v
    return g


# ----------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------

def figures(data: Dict[str, Any], spice: Dict[str, Any], out: Path) -> None:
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
    pts = [(r["gbps_per_mm2"] / 8, r["e_pj"]) for r in grid(s, eq="none", clocking="forwarded")]
    ax.plot(*zip(*pts), "o", color=C[6], label="SerDes over interposer (forwarded clock)")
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
    ax.legend(fontsize=7, loc="lower left")
    _save(fig, out, "energy_vs_density_map")

    # 5. SerDes energy vs rate for each reach
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, L in enumerate(sorted({r["length_mm"] for r in s["serdes"]["grid"]})):
        rs = sorted((r for r in grid(s, length_mm=L, eq="none", clocking="forwarded")
                     if abs(r["rate_gbps"] - r["target_gbps"]) < 1e-9), key=lambda r: r["rate_gbps"])
        ax.plot([r["rate_gbps"] for r in rs], [r["e_pj"] for r in rs], "-o", color=C[i], label=f"{L:g} mm")
    ax.axvline(s["serdes"]["grid"][0]["transceiver"]["rate_limits_gbps"]["serializer"], color=INK2, linestyle=":",
               linewidth=1.2)
    ax.text(s["serdes"]["grid"][0]["transceiver"]["rate_limits_gbps"]["serializer"], ax.get_ylim()[1] * 0.97,
            " serializer flop limit", color=INK2, fontsize=8, va="top")
    ax.set_xlabel("lane rate (Gb/s)"), ax.set_ylabel("energy (pJ/bit, random data)")
    ax.set_title("SerDes over an interposer: pJ/bit rises with rate and with reach")
    ax.legend(title="interposer length", fontsize=8, title_fontsize=8)
    _save(fig, out, "serdes_energy_vs_rate_reach")

    # 6. SerDes breakdown, 4 mm 8:1
    rows = breakdown_rows(s)
    parts = ["channel CV²", "TX driver", "TX FIR", "SER/DES flops", "samplers", "CDR", "PLLs", "clock spines + lane"]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    left = np.zeros(len(rows))
    for i, part in enumerate(parts):
        vals = np.array([components(r).get(part, 0.0) for _, r in rows])
        ax.barh(range(len(rows)), vals, left=left, color=C[i % len(C)], edgecolor="white", linewidth=2, label=part)
        left += vals
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel("energy (pJ/bit) at 14.4 Gb/s (8:1 at 1.8 GHz), random data")
    ax.set_title("Where a SerDes bit's energy goes")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, out, "serdes_breakdown")

    # 7. eye check
    if spice:
        e = spice["eyes"]["rows"]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        x = np.arange(len(e))
        w = 0.26
        ax.bar(x - w, [r["eye_an_reff_v"] * 1e3 for r in e], w, color=C[0], label="linear model, R_eff (design value)")
        ax.bar(x, [r["eye_spice_v"] * 1e3 for r in e], w, color=INK2, label="ngspice, PRBS7")
        ax.bar(x + w, [r["eye_an_ron_v"] * 1e3 for r in e], w, color=C[1], label="linear model, R_on (bound)")
        ax.set_xticks(x, [f"{r['length_mm']:g} mm\n{r['rate_gbps']:.3g} Gb/s" for r in e])
        ax.set_ylabel("worst-case eye height (mV)")
        ax.set_title("The linear eye brackets ngspice: R_eff below, R_on above")
        ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        _save(fig, out, "serdes_eye_check")

    # 8. serialized activity, real vs random
    act = data.get("activity")
    if act:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for i, fmt in enumerate(("bf16", "fp8_e4m3", "int8")):
            r = act["formats"][fmt]
            ms = sorted(int(m) for m in r)
            ax.plot(ms, [r[str(m)]["real_serial"] for m in ms], "-o", color=C[i], label=f"{fmt} serialized (Qwen3-0.6B)")
            ax.axhline(r[str(ms[0])]["real_parallel"], color=C[i], linestyle=":", linewidth=1.2)
        ax.axhline(0.5, color=INK2, linestyle="--", linewidth=1.2, label="random-bit control (both)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16], ["2:1", "4:1", "8:1", "16:1"])
        ax.set_xlabel("serializer ratio"), ax.set_ylabel("toggle probability per UI")
        ax.set_title("Serializing real weights moves activity (dotted: parallel lanes)")
        ax.legend(fontsize=8)
        _save(fig, out, "serdes_activity_real_vs_random")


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


def write_doc(data: Dict[str, Any], spice: Dict[str, Any]) -> str:
    from noblewoods.derivations import interconnect_text as T

    s = data["study"]
    return T.render(s, data.get("activity", {}), spice, sys.modules[__name__])


import sys  # noqa: E402  (write_doc passes this module to the text template)
