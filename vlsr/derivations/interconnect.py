"""Interconnect circuits in depth: one study per link type, from the circuit to energy/bit vs rate vs reach.

``python -m vlsr.derivations.interconnect all`` regenerates everything docs/INTERCONNECT.md shows:

  study    analytical sweeps (silicon.links)                       -> data/derivations/interconnect.json ["study"]
  spice    ngspice checks (held-out link points) with window sensitivity
                                                                     -> data/derivations/interconnect_spice.json
  figures  docs/figures/interconnect/*.png from the two JSON files
  doc      docs/INTERCONNECT.md from the two JSON files (every number in it is read from them)

Every study point is a minimum-energy design that meets its clock (``sizing: meet_clock``), so options are compared at
one sizing objective. Links with a serializer are not derived here: their energies are published measurements
(data/serdes/sourced_links.json). Tech: the repository's default 45 nm preset (FreePDK45 VTL devices, NanGate45 metal), 1.1 V.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = REPO / "data" / "derivations" / "interconnect.json"
SPICE_PATH = REPO / "data" / "derivations" / "interconnect_spice.json"
FIG_DIR = REPO / "docs" / "figures" / "interconnect"
DOC_PATH = REPO / "docs" / "INTERCONNECT.md"

TECH = "45nm"
VDD = 1.1
CLOCK_GHZ = 1.8                       # the tech's nominal clock (silicon/presets/45nm_ptm.yaml timing.f_clk_ghz)

WIRE_LENGTHS_MM = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0)
WIRE_CLOCKS_GHZ = (0.5, 1.0, 1.8, 3.0)
BOND_PITCHES_UM = (1.0, 2.0, 4.0, 6.0, 10.0, 20.0)
BUMP_PITCHES_UM = (40.0, 45.0, 50.0, 55.0)
INTERPOSER_MM = (0.5, 1.0, 2.0, 4.0, 8.0)
ESD_CDM = {"model": "cdm", "target_v": 5}   # UCIe 2.0 white paper Table 1 (p. 5): 5 V CDM for UCIe-S/A die-to-die pads

# Measured activity of real weights (data/derivations/link_activity.json, evaluator.by_class_fmt.weight; Qwen3-0.6B
# per-model values) next to the random-bit control (0.5).
ACTIVITY_SOURCE = "data/derivations/link_activity.json evaluator.by_class_fmt.weight.<fmt>.per_model['Qwen/Qwen3-0.6B']"

def _tech():
    from silicon.tech import load_tech

    return load_tech(TECH)


def _link(kind: str, **kw: Any):
    from silicon.links import characterize_link_detailed

    lm, d = characterize_link_detailed("x", TECH, kind, **kw)
    return lm, d


def _row(kind: str, lm: Any, d: Any, **extra: Any) -> Dict[str, Any]:
    """One design: energy split (pJ/bit at its activity), rate, bandwidth densities, area, TX/RX-die power split."""
    rate = d.lane_rate_gbps
    row = {
        "kind": kind, **extra, "rate_gbps": rate, "e_pj": lm.energy_pj_per_bit, "e_fixed_pj": d.e_clock_pj,
        "e_toggle_pj": d.e_toggle_pj, "activity": d.activity, "latency_ps": d.delay_ps, "leak_uw": d.p_leak_uw,
        "lane_area_um2": d.lane_area_um2, "lane_pitch_um": d.lane_pitch_um, "cell_area_um2": d.cell_area_um2,
        "n_rep": d.n_repeaters, "k": d.repeater_size, "e_wire_pj": d.e_wire_pj, "e_driver_pj": d.e_driver_pj,
        "e_receiver_pj": d.e_receiver_pj, "e_clock_pj": d.e_clock_pj, "e_ff_pj": d.e_ff_pj,
        "c_esd_ff": d.c_esd_ff, "notes": list(d.notes),
    }
    if kind in ("hybrid_bond_3d", "microbump_3d"):
        row["gbps_per_mm2"] = rate / (d.lane_area_um2 * 1e-6)
    elif kind == "interposer_25d":
        row["gbps_per_mm_edge"] = rate / (d.lane_pitch_um * 1e-3)
        row["gbps_per_mm2"] = rate / (d.lane_area_um2 * 1e-6)
    else:
        row["gbps_per_mm_edge"] = rate / (d.lane_pitch_um * 1e-3)
    return row


# ----------------------------------------------------------------------------------------------------------
# Analytical studies
# ----------------------------------------------------------------------------------------------------------

def repeater_hand(tech: Any, layer: str) -> Dict[str, Any]:
    """Bakoglu's repeater optimum for a layer next to the searched delay-optimal design at 8 mm."""
    from silicon.links import design_link, resolve_params

    u, lay = tech.units, tech.layer(layer)
    R = tech.r_unit_at(VDD)
    c_w = lay.c_gnd_ff_per_um + 2.0 * lay.c_coup_each_ff_per_um          # quiet neighbours (Miller 1)
    r_w = lay.r_ohm_per_um
    l_opt = math.sqrt(2.0 * R * u.c_in_ff * (1.0 + u.gamma) / (r_w * c_w))
    k_opt = math.sqrt(R * c_w / (r_w * u.c_in_ff))
    # per mm at the optimum: ln2 x [2 sqrt(R C (1 + g) r c / 2) + 2 sqrt(R C r c)] (ohm fF / um = ps / mm)
    t_per_mm = ELMORE_() * 2.0 * math.sqrt(R * u.c_in_ff * r_w * c_w) * (math.sqrt((1.0 + u.gamma) / 2.0) + 1.0)
    p = resolve_params(tech, "wire_2d", {"length_mm": 8.0, "layer": layer, "sizing": "delay_optimal"})
    d = design_link(tech, "wire_2d", p)
    return {"layer": layer, "r_ohm_per_um": r_w, "c_ff_per_um": c_w, "l_opt_um": l_opt, "k_opt": k_opt,
            "searched_8mm": {"n_rep": d.n_repeaters, "k": d.repeater_size, "segment_um": 8000.0 / d.n_repeaters,
                             "delay_ps_per_mm": d.delay_ps / 8.0},
            "hand_delay_ps_per_mm": t_per_mm}


def ELMORE_() -> float:
    from silicon.tech import ELMORE

    return ELMORE


def study_wires() -> List[Dict[str, Any]]:
    rows = []
    for layer in ("M6", "M8"):
        for f in WIRE_CLOCKS_GHZ:
            for L in WIRE_LENGTHS_MM:
                lm, d = _link("wire_2d", length_mm=L, layer=layer, clock_ghz=f)
                rows.append(_row("wire_2d", lm, d, layer=layer, length_mm=L, clock_ghz=f, receiver="full_swing"))
    for L in WIRE_LENGTHS_MM:
        for f in (1.0, CLOCK_GHZ):
            lm, d = _link("wire_2d", length_mm=L, layer="M6", clock_ghz=f, receiver="strongarm")
            rows.append(_row("wire_2d", lm, d, layer="M6", length_mm=L, clock_ghz=f, receiver="strongarm"))
    return rows


def lowswing_breakeven(tech: Any, wires: Sequence[Dict[str, Any]], clock: float = CLOCK_GHZ) -> Dict[str, Any]:
    """Hand break-even length of the low-swing StrongARM link against repeated full swing, and the model's.

    Full swing: E_fs = a/2 c L V^2 (1 + o), o = repeater device capacitance / wire capacitance, which lies between 0 (no
    repeaters) and the delay-optimal o* = k_opt (1 + gamma) C_in / (l_opt c) (Bakoglu). Low swing: E_ls = a/2 c L V Vsw
    + E_clk (the StrongARM strobe, every bit). Equal at L* = E_clk / (a/2 c V (V (1 + o) - Vsw)): a bracket for o in
    [0, o*]."""
    from silicon.links import strongarm_swing

    u, lay = tech.units, tech.layer("M6")
    c_um = lay.c_gnd_ff_per_um + 2.0 * lay.c_coup_each_ff_per_um
    R = tech.r_unit_at(VDD)
    l_opt = math.sqrt(2.0 * R * u.c_in_ff * (1.0 + u.gamma) / (lay.r_ohm_per_um * c_um))
    k_opt = math.sqrt(R * c_um / (lay.r_ohm_per_um * u.c_in_ff))
    o_star = k_opt * (1.0 + u.gamma) * u.c_in_ff / (l_opt * c_um)
    c_w = c_um * 1e3                                                     # fF/mm
    v_sw, _ = strongarm_swing(tech, VDD)
    e_clk = tech.circuit("strongarm")["e_clk_pj"]
    a = 0.5

    def l_star(o: float) -> float:
        return e_clk / (a * 0.5 * c_w * 1e-3 * VDD * (VDD * (1.0 + o) - v_sw))

    fs = {r["length_mm"]: r for r in wires if r["receiver"] == "full_swing" and r["layer"] == "M6"
          and r["clock_ghz"] == clock}
    ls = {r["length_mm"]: r for r in wires if r["receiver"] == "strongarm" and r["clock_ghz"] == clock}
    rows = [{"length_mm": L, "fs_pj": fs[L]["e_pj"], "ls_pj": ls[L]["e_pj"], "fs_rate": fs[L]["rate_gbps"],
             "ls_rate": ls[L]["rate_gbps"]} for L in sorted(fs) if L in ls]
    model_cross = None
    for x, y in zip(rows, rows[1:]):
        dx, dy = x["ls_pj"] - x["fs_pj"], y["ls_pj"] - y["fs_pj"]
        if dx > 0 >= dy:                                                 # log-linear interpolation of the sign change
            model_cross = x["length_mm"] * (y["length_mm"] / x["length_mm"]) ** (dx / (dx - dy))
    return {"c_ff_per_mm": c_w, "v_swing": v_sw, "e_clk_pj": e_clk, "o_star": o_star, "activity": a,
            "l_star_hand_mm_no_repeaters": l_star(0.0), "l_star_hand_mm_delay_optimal": l_star(o_star),
            "l_star_model_mm": model_cross, "rows": rows}


def study_vertical() -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {"hybrid_bond_3d": [], "microbump_3d": [], "interposer_25d": []}
    for esd in (None, ESD_CDM):
        tag = {"esd": "cdm" if esd else "none"}
        kw = {"esd": esd} if esd else {}
        for p in BOND_PITCHES_UM:
            lm, d = _link("hybrid_bond_3d", pitch_um=p, **kw)
            out["hybrid_bond_3d"].append(_row("hybrid_bond_3d", lm, d, pitch_um=p, **tag))
        for p in BUMP_PITCHES_UM:
            lm, d = _link("microbump_3d", pitch_um=p, **kw)
            out["microbump_3d"].append(_row("microbump_3d", lm, d, pitch_um=p, **tag))
        for L in INTERPOSER_MM:
            lm, d = _link("interposer_25d", length_mm=L, **kw)
            out["interposer_25d"].append(_row("interposer_25d", lm, d, length_mm=L, **tag))
    return out


RATE_CLOCKS_GHZ = (0.5, 1.0, 1.8, 2.5, 3.0, 4.0)
RATE_DESIGNS = (("on-die M6, 2 mm", "wire_2d", {"length_mm": 2.0, "layer": "M6"}),
                ("hybrid bond, 4 µm", "hybrid_bond_3d", {"pitch_um": 4.0}),
                ("microbump, 45 µm", "microbump_3d", {"pitch_um": 45.0}),
                ("interposer, 2 mm", "interposer_25d", {"length_mm": 2.0}))


def study_rate() -> List[Dict[str, Any]]:
    """Energy per bit of each parallel link against its clock (one bit per wire per cycle; meet-clock sizing)."""
    rows = []
    for name, kind, kw in RATE_DESIGNS:
        for f in RATE_CLOCKS_GHZ:
            lm, d = _link(kind, clock_ghz=f, **kw)
            rows.append(_row(kind, lm, d, name=name, clock_ghz=f, **kw))
    return rows


def study_terminated_floor() -> Dict[str, Any]:
    """Derived floor of a terminated long-reach transmitter (PCIe class): a differential source-series-terminated
    driver, 50 ohm per leg into a 100 ohm differential termination, draws Vdd / (50 + 100 + 50 ohm) whatever the
    data, so its energy per bit is Vdd^2 / (200 ohm x rate)."""
    rows = []
    for gen, rate in ((3, 8.0), (4, 16.0), (5, 32.0), (6, 64.0)):
        sym = rate / 2.0 if gen == 6 else rate             # PCIe 6.0: PAM4, two bits per symbol
        rows.append({"generation": gen, "gt_per_s": rate, "symbol_rate_gbaud": sym,
                     "tx_floor_pj": VDD ** 2 / 200.0 / (rate * 1e9) * 1e12})
    return {"vdd": VDD, "r_total_ohm": 200.0, "rows": rows}


# Standard and published operating points, as the standard states them (docs/INTERCONNECT.md cites each).
STANDARDS = {
    "ucie_s": {"label": "UCIe-S (standard package)", "pitch_um": [100, 130], "reach_mm": 25, "gt_s": [4, 32],
               "gbyte_s_per_mm": [28, 224], "gbyte_s_per_mm2": [22, 125], "pj_per_bit": 0.5,
               "source": "UCIe 1.0 white paper, Table 1 (p. 6)"},
    "ucie_a": {"label": "UCIe-A (advanced package)", "pitch_um": [25, 55], "reach_mm": 2, "gt_s": [4, 32],
               "gbyte_s_per_mm": [165, 1317], "gbyte_s_per_mm2": [188, 1350], "pj_per_bit": 0.25,
               "source": "UCIe 1.0 white paper, Table 1 (p. 6)"},
    "ucie_3d": {"label": "UCIe-3D (hybrid bond, 9 um)", "pitch_um": [9, 9], "reach_mm": 0, "gt_s": [4, 4],
                "gbyte_s_per_mm2": [4000, 4000], "pj_per_bit": 0.05,
                "source": "UCIe 2.0 white paper, Table 1 (p. 5): 4000 GB/s/mm2 and < 0.05 pJ/b at 9 um, up to 4 GT/s"},
}
MEASURED = (
    {"name": "TSMC LIPINCON (7 nm, CoWoS, 0.5 mm)", "pj_per_bit": 0.56, "gbps_per_lane": 8.0,
     "tbps_per_mm2": 1.6, "source": "Lin et al., IEEE JSSC 55(4):956-966, 2020 (abstract)"},
    {"name": "TSMC 3D die-to-die (5/6 nm, 9 um bond)", "pj_per_bit": 0.296, "gbps_per_lane": 16.0,
     "tbps_per_mm2": 17.9, "source": "Lin et al., VLSI Symp. 2024 (title and abstract)"},
    {"name": "Intel 47x10 Gb/s parallel I/O (45 nm)", "pj_per_bit": 1.4, "gbps_per_lane": 10.0,
     "source": "O'Mahony et al., IEEE JSSC 45(12):2828-2837, 2010 (abstract: 1.4 mW/Gb/s)"},
    {"name": "IBM 16 Gb/s backplane SerDes (45 nm SOI, 32 dB)", "pj_per_bit": 27.5, "gbps_per_lane": 14.025,
     "source": "Gangasani et al., IEEE JSSC 47(8):1828-1841, 2012"},
    {"name": "TI 16 Gb/s SerDes (40 nm, 34 dB)", "pj_per_bit": 235.0 / 16.0, "gbps_per_lane": 16.0,
     "source": "Joy et al., ISSCC 2011, pp. 350-351 (235 mW per lane at 16 Gb/s)"},
    {"name": "Broadcom 4x28 Gb/s (40 nm, 20 dB)", "pj_per_bit": 780.0 / (4 * 28.0), "gbps_per_lane": 28.0,
     "source": "Singh et al., IEEE JSSC 49(12):3116-3129, 2014 (780 mW for 4 x 28 Gb/s)"},
)


def standards_points() -> List[Dict[str, Any]]:
    """Our 45 nm designs at the standards' operating points (same pitch, rate and reach where the model covers it)."""
    rows = []
    for name, kind, kw in (
        ("UCIe-3D analogue: 9 um hybrid bond at 4 GT/s", "hybrid_bond_3d",
         {"pitch_um": 9.0, "clock_ghz": 4.0, "include_boundary_ff": True, "esd": {"model": "cdm", "target_v": 3}}),
        ("UCIe-3D analogue: 3 um hybrid bond at 4 GT/s", "hybrid_bond_3d",
         {"pitch_um": 3.0, "clock_ghz": 4.0, "include_boundary_ff": True, "esd": {"model": "cdm", "target_v": 3}}),
        ("UCIe-A analogue: 45 um microbump, 2 mm interposer, parallel at 1.8 GHz", "interposer_25d",
         {"length_mm": 2.0, "bump_pitch_um": 45.0, "esd": {"model": "cdm", "target_v": 5}}),
    ):
        lm, d = _link(kind, **kw)
        r = _row(kind, lm, d, name=name, **{k: v for k, v in kw.items() if k != "esd"})
        rows.append(r)
    return rows


def run_study() -> Dict[str, Any]:
    tech = _tech()
    t0 = time.time()
    wires = study_wires()
    out = {
        "tech": TECH, "vdd": VDD, "clock_ghz": CLOCK_GHZ,
        "wires": wires,
        "repeater_hand": [repeater_hand(tech, "M6"), repeater_hand(tech, "M8")],
        "lowswing": lowswing_breakeven(tech, wires),
        "vertical": study_vertical(),
        "rate": study_rate(),
        "terminated_floor": study_terminated_floor(),
        "real_activity": real_activity_energy(),
        "standards": {"targets": STANDARDS, "measured": list(MEASURED), "ours": standards_points()},
    }
    print(f"  study sweeps: {time.time() - t0:.1f} s")
    return out


def real_activity_energy() -> Dict[str, Any]:
    """Energy per bit of the headline designs at the measured activity of Qwen3-0.6B weights vs the random control."""
    la = json.loads((REPO / "data" / "derivations" / "link_activity.json").read_text())
    acts = {f: la["evaluator"]["by_class_fmt"]["weight"][f]["per_model"]["Qwen/Qwen3-0.6B"]
            for f in ("int8", "fp8_e4m3", "bf16")}
    designs = {"wire_2d M6 4 mm": ("wire_2d", {"length_mm": 4.0, "layer": "M6"}),
               "hybrid_bond_3d 4 um": ("hybrid_bond_3d", {"pitch_um": 4.0}),
               "microbump_3d 45 um": ("microbump_3d", {"pitch_um": 45.0}),
               "interposer_25d 4 mm": ("interposer_25d", {"length_mm": 4.0})}
    rows = []
    for name, (kind, kw) in designs.items():
        r = {"design": name, "random_0.5": _link(kind, **kw)[0].energy_pj_per_bit}
        for f, a in acts.items():
            r[f] = _link(kind, activity=a, **kw)[0].energy_pj_per_bit
        rows.append(r)
    return {"activity": acts, "source": ACTIVITY_SOURCE, "rows": rows}


# ----------------------------------------------------------------------------------------------------------
# ngspice checks
# ----------------------------------------------------------------------------------------------------------

HELD_OUT = (                          # analytical-vs-SPICE points outside silicon.validation's sweep grid
    ("wire_2d", {"length_mm": 3.0, "layer": "M6"}),
    ("wire_2d", {"length_mm": 7.0, "layer": "M8"}),
    ("hybrid_bond_3d", {"pitch_um": 3.0}),
    ("microbump_3d", {"pitch_um": 47.0}),
    ("interposer_25d", {"length_mm": 3.0}),
)


def spice_held_out(tech: Any) -> List[Dict[str, Any]]:
    from silicon.links import design_link, resolve_params
    from silicon.spice_gen import link_bench
    from silicon.spice_runner import simulate_bench

    rows = []
    for kind, kw in HELD_OUT:
        p = resolve_params(tech, kind, dict(kw))
        d = design_link(tech, kind, p)
        r = simulate_bench(link_bench(tech, kind, kw, d))
        # analytical energy of one 0 -> 1 -> 0 cycle (two toggles), leakage excluded, as the bench's e_dyn_cycle
        e_an = 2.0 * d.e_toggle_pj
        row = {"kind": kind, **kw, "n_rep": d.n_repeaters, "k": d.repeater_size,
               "delay_an_ps": d.delay_ps, "delay_spice_ps": r.delay_ps, "delay_err": d.delay_ps / r.delay_ps - 1.0,
               "e_cycle_an_pj": e_an, "e_cycle_spice_pj": r.e_dyn_cycle_pj, "e_err": e_an / r.e_dyn_cycle_pj - 1.0}
        rows.append(row)
    return rows


def spice_window_sensitivity(tech: Any) -> List[Dict[str, Any]]:
    """The held-out 3 mm M6 wire with the bench clock (hold time and every window) x1, x2 and the ladder's pi
    sections 4 -> 8: delay and switching energy should not move."""
    from silicon.links import design_link, full_swing_design, link_channel, resolve_params
    from silicon.spice_gen import fullswing_bench
    from silicon.spice_runner import simulate_bench

    kw = {"length_mm": 3.0, "layer": "M6"}
    p = resolve_params(tech, "wire_2d", dict(kw))
    d = design_link(tech, "wire_2d", p)
    ch = link_channel(tech, "wire_2d", p)
    fs = tech.circuit("full_swing")
    fd = full_swing_design(tech, ch, VDD, d.n_repeaters, d.repeater_size, fs["rx_mult"], fs["rx_load_ff"])
    T = 1000.0 / CLOCK_GHZ
    rows = []
    for t_clk, n_pi in ((T, 4), (2.0 * T, 4), (T, 8)):
        r = simulate_bench(fullswing_bench(tech, ch, fd, VDD, "TT", t_clk, "quiet", n_pi))
        rows.append({"t_clk_ps": t_clk, "n_pi": n_pi, "delay_ps": r.delay_ps, "e_cycle_pj": r.e_dyn_cycle_pj})
    return rows


def run_spice() -> Dict[str, Any]:
    from silicon.spice_runner import ngspice_version

    tech = _tech()
    t0 = time.time()
    out = {"tech": TECH, "vdd": VDD, "simulator": ngspice_version(),
           "held_out": spice_held_out(tech), "window_sensitivity": spice_window_sensitivity(tech)}
    print(f"  ngspice checks: {time.time() - t0:.1f} s")
    return out


# ----------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------

def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def _save(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True, default=float) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("study", "spice", "figures", "doc", "all"))
    a = ap.parse_args(argv)
    steps = ("study", "spice", "figures", "doc") if a.step == "all" else (a.step,)
    for step in steps:
        t = time.time()
        if step == "study":
            data = _load(JSON_PATH)
            data["study"] = run_study()
            _save(JSON_PATH, data)
        elif step == "spice":
            _save(SPICE_PATH, run_spice())
        elif step == "figures":
            from vlsr.derivations.interconnect_report import figures

            figures(_load(JSON_PATH), FIG_DIR)
        elif step == "doc":
            from vlsr.derivations.interconnect_report import write_doc

            DOC_PATH.write_text(write_doc(_load(JSON_PATH), _load(SPICE_PATH)))
        print(f"{step}: {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
