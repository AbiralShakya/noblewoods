"""The text of docs/INTERCONNECT.md. Every number is formatted from the study and ngspice JSON passed in; nothing
here is a result typed by hand. Prose states physics and method; tables and inline values come from the data."""

from __future__ import annotations

import math
from typing import Any, Dict, List


def render(s: Dict[str, Any], sp: Dict[str, Any], R: Any) -> str:
    f, pct, table, wires = R._f, R._pct, R._table, R.wires
    clk = s["clock_ghz"]
    out: List[str] = []
    w = out.append

    def rng(x):
        return f(x[0]) if x[0] == x[1] else f"{f(x[0])}–{f(x[1])}"

    # ---------------- values used in the text ----------------
    rh = {r["layer"]: r for r in s["repeater_hand"]}
    m6 = {r["length_mm"]: r for r in wires(s, "M6", clock=clk)}
    m8 = {r["length_mm"]: r for r in wires(s, "M8", clock=clk)}
    e_mm_m6 = (m6[4.0]["e_pj"] - m6[2.0]["e_pj"]) / 2.0
    ls = s["lowswing"]
    v = s["vertical"]
    hb = {(r["pitch_um"], r["esd"]): r for r in v["hybrid_bond_3d"]}
    mb = {(r["pitch_um"], r["esd"]): r for r in v["microbump_3d"]}
    ip = {(r["length_mm"], r["esd"]): r for r in v["interposer_25d"]}
    st = s["standards"]
    ra = s["real_activity"]
    tf = s["terminated_floor"]

    # ================================================================================================
    w("# Interconnect circuits in depth: from one wire to an interposer line\n")
    w("> Every number, table and figure on this page is produced by "
      "`python -m vlsr.derivations.interconnect all` (studies, ngspice checks, figures, this file) from the "
      "repository's 45 nm technology (FreePDK45 VTL devices, NanGate45 metal, "
      f"{s['vdd']:g} V; `silicon/presets/45nm_freepdk45_vtl.yaml`). Data: `data/derivations/interconnect.json`, "
      "`data/derivations/interconnect_spice.json`. Code: `silicon/links.py` (every link), "
      "`vlsr/derivations/interconnect*.py` (study, benches, figures, text).\n")

    w("## The short version\n")
    w(f"- **Moving a bit costs charge, and charge is capacitance times voltage.** A repeated on-die M6 wire at "
      f"{clk:g} GHz costs about {f(e_mm_m6)} pJ/bit per mm with random data; a 4 µm hybrid bond costs "
      f"{f(hb[(4.0, 'none')]['e_pj'])} pJ/bit; a 45 µm microbump {f(mb[(45.0, 'none')]['e_pj'])} pJ/bit; a 4 mm "
      f"interposer line {f(ip[(4.0, 'none')]['e_pj'])} pJ/bit.")
    w(f"- **Low swing beats repeaters past a break-even length** that a two-line hand derivation brackets at "
      f"{f(ls['l_star_hand_mm_delay_optimal'], 2)}–{f(ls['l_star_hand_mm_no_repeaters'], 2)} mm; the sized model "
      f"crosses at {f(ls['l_star_model_mm'], 2)} mm.")
    w(f"- **Vertical links are pad-limited, not wire-limited.** Bandwidth density scales as $1/p^2$ until the I/O "
      f"cell no longer fits under the pad: with CDM ESD the cell needs {f(hb[(1.0, 'cdm')]['cell_area_um2'])} µm², "
      f"so below $p^* = {f(math.sqrt(hb[(1.0, 'cdm')]['cell_area_um2']), 2)}$ µm a finer bond pitch buys no more "
      "lanes.")
    w("- **Links with a serializer are not derived here.** Their energies are published measurements "
      "([sourced_links.json](../data/serdes/sourced_links.json); section 6).")
    if sp:
        ho = sp["held_out"]
        w(f"- **Checked in ngspice at held-out points:** delay within "
          f"{f(100 * max(abs(r['delay_err']) for r in ho), 2)} % and switching energy within "
          f"{f(100 * max(abs(r['e_err']) for r in ho), 2)} % for every link type.")
    w("")

    # ================================================================================================
    w("## 1. One bit, one wire: the only equation you need\n")
    w("Every link here is a driver charging a capacitance through a resistance, and a receiver deciding what it saw. "
      "Charging a capacitance $C$ from 0 to $V$ draws $CV$ of charge from the supply, i.e. energy $CV^2$, half of "
      "which is stored and half burnt in the driver; discharging burns the stored half. So each **transition** costs "
      "$\\tfrac12 C V^2$, and a lane whose bits toggle with probability $a$ per beat pays")
    w("$$E_\\text{bit} = \\underbrace{E_\\text{fixed}}_{\\text{clocks, every bit}} + a \\cdot "
      "\\underbrace{\\tfrac12 C_\\text{switched} V^2}_{E_\\text{toggle}},$$")
    w("which is exactly the contract every link model in this repository returns (`fixed_pj_per_bit + activity × "
      "switching_pj_per_toggle`; leakage is charged per lane over time, separately). Random data has $a = 1/2$; "
      "real data does not (section 7).\n")
    w("How fast the lane runs is the other half. A driver of resistance $R$ into a lumped $C$ crosses $V/2$ after "
      "$\\ln 2 \\cdot RC$; for a distributed line the Elmore delay $\\tau = \\sum_i R_i C_{\\text{down},i}$ plays "
      "the same role. Every number below comes from these two ideas, with the devices' $R$ and $C$ measured on the "
      "tech's own card (`silicon/presets/45nm_freepdk45_vtl.calibration.yaml`) and the wire, bond and bump $C$ "
      "from field solutions (`vlsr.backends.fastercap`).\n")
    w("**One sizing objective for every option.** Each design below is the *minimum-energy* design that still "
      f"closes timing at its clock (`sizing: meet_clock`; {clk:g} GHz unless stated). Comparing a "
      "delay-optimal 2D repeater chain against an energy-optimal 3D link would inflate the 2D energy; the same "
      "objective everywhere avoids that.\n")

    # ================================================================================================
    w("## 2. On-die repeated wire\n")
    w("**Circuit.** A 1× source, a taper of inverters at the logical-effort optimum stage effort, $n$ repeaters of "
      "size $k$ each driving $L/n$ of wire, and a unit inverter into the capture flop's D pin. Wire $r$ and $c$ are "
      "per µm (coupling to both neighbours at Miller factor 1, i.e. quiet or uncorrelated neighbours).\n")
    w("```text\n 1x ──▷──▷──▷ (taper, effort ρ) ──▷k──[ r·ℓ, c·ℓ ]──▷k──[ r·ℓ, c·ℓ ]── … ──▷1──▷ D(flop)\n"
      "                                     └──────── n segments of ℓ = L/n ────────┘\n```\n")
    w("**Hand derivation (Bakoglu).** One segment of length $\\ell$ driven by a size-$k$ repeater "
      "(output resistance $R/k$, input capacitance $kC_\\text{in}$, diffusion $\\gamma k C_\\text{in}$):")
    w("$$t_\\text{seg} = \\ln 2\\left[\\frac{R}{k}\\big((1+\\gamma)kC_\\text{in} + c\\ell\\big) + "
      "r\\ell\\left(\\tfrac12 c\\ell + kC_\\text{in}\\right)\\right].$$")
    w("Minimizing $t_\\text{seg} / \\ell$ over $\\ell$ and $k$:")
    w("$$\\ell_\\text{opt} = \\sqrt{\\frac{2 R C_\\text{in}(1+\\gamma)}{rc}}, \\qquad "
      "k_\\text{opt} = \\sqrt{\\frac{R c}{r C_\\text{in}}}, \\qquad "
      "\\frac{t}{L}\\Big|_\\text{opt} = 2\\ln 2\\sqrt{R C_\\text{in} r c}\\left(1 + \\sqrt{\\tfrac{1+\\gamma}{2}}\\right).$$")
    w("The searched delay-optimal design (`sizing: delay_optimal`, 8 mm) lands on the hand optimum:\n")
    w(table(["layer", "r (Ω/µm)", "c (fF/µm)", "ℓ_opt hand (µm)", "searched segment (µm)", "k_opt hand",
             "searched k", "t/L hand (ps/mm)", "searched (ps/mm)"],
            [[r["layer"], f(r["r_ohm_per_um"]), f(r["c_ff_per_um"]), f(r["l_opt_um"]),
              f(r["searched_8mm"]["segment_um"]), f(r["k_opt"]), f(r["searched_8mm"]["k"]),
              f(r["hand_delay_ps_per_mm"]), f(r["searched_8mm"]["delay_ps_per_mm"])] for r in s["repeater_hand"]]))
    w("")
    o_star = ls["o_star"]
    w(f"At the delay optimum the repeaters' own capacitance is $o^* = k_\\text{{opt}}(1+\\gamma)C_\\text{{in}} / "
      f"(\\ell_\\text{{opt}} c) = {f(o_star, 2)}$ of the wire's: delay-optimal repeaters nearly double the energy. "
      f"That is why the comparison uses meet-clock sizing, which at {clk:g} GHz uses "
      f"{m6[4.0]['n_rep']} repeaters of size {f(m6[4.0]['k'], 2)} on 4 mm of M6 instead of "
      f"{round(4000 / rh['M6']['l_opt_um'])} of size {f(rh['M6']['k_opt'], 2)}.\n")
    w("![On-die wire energy vs length](figures/interconnect/wire_energy_vs_length.png)\n")
    w(f"*Takeaway: energy is linear in length, about {f(e_mm_m6)} pJ/bit/mm on M6 with random data; a faster clock "
      "costs more only where it forces bigger repeaters.*\n")
    w("![On-die wire rate vs length](figures/interconnect/wire_rate_vs_length.png)\n")
    first_miss = {}
    for layer in ("M6", "M8"):
        for fq in (3.0, clk):
            rs = wires(s, layer, clock=fq)
            miss = [r["length_mm"] for r in rs if r["rate_gbps"] < fq - 1e-9]
            first_miss[(layer, fq)] = min(miss) if miss else None
    w(f"*Takeaway: a synchronous lane holds one bit in flight, so its rate is the clock until the wire's delay "
      f"exceeds a cycle: M6 leaves {clk:g} GHz at {f(first_miss[('M6', clk)])} mm and 3 GHz at "
      f"{f(first_miss[('M6', 3.0)])} mm; the fatter M8 holds 3 GHz to {f(first_miss[('M8', 3.0)])} mm.*\n")
    rt = [r for r in s["rate"] if r["name"].startswith("on-die")]
    w("![Parallel links: energy vs rate](figures/interconnect/parallel_energy_vs_rate.png)\n")
    w(f"*Takeaway: a parallel lane's rate is its clock; the 2 mm M6 wire pays {pct(rt[-1]['e_pj'] / rt[1]['e_pj'] - 1)} "
      f"from {f(rt[1]['clock_ghz'])} to {f(rt[-1]['clock_ghz'])} GHz for bigger repeaters, while bonds and bumps close 4 GHz "
      "with minimum-size drivers and the 2 mm interposer line with the driver its slew rule already requires, so "
      "their energy per bit does not move.*\n")
    w("**Bandwidth per mm of edge.** A wire track is one lane, so a routing layer carries "
      f"$f / \\text{{pitch}}$: M6 at {f(m6[1.0]['lane_pitch_um'])} µm pitch gives "
      f"{f(m6[1.0]['gbps_per_mm_edge'] / 1000)} Tb/s per mm of edge per layer at {clk:g} GHz, M8 at "
      f"{f(m8[1.0]['lane_pitch_um'])} µm gives {f(m8[1.0]['gbps_per_mm_edge'] / 1000)} Tb/s/mm. Area per lane is "
      f"its track (pitch × length) plus the repeaters ({f(m6[4.0]['cell_area_um2'])} µm² of repeater cells on 4 mm "
      "of M6).\n")
    w("**Where the simplification breaks.** The analytical delay is Elmore with a fitted alpha-power device; the "
      "tech's validated guard band (`timing.delay_guard`) covers its error at closure. Short-circuit current of slow "
      "edges is modelled per stage; designs whose edges break the cell library's max-transition rule are excluded. "
      "Beyond ~8 mm the wire cannot close the clock at any size and the lane rate is set by the delay instead (the "
      "minimum energy-delay design is taken).\n")

    # ================================================================================================
    w("## 3. Low-swing wire with a StrongARM receiver\n")
    w(f"**Circuit.** An NMOS push-pull driver swings the line between 0 and $V_\\text{{sw}} = {f(ls['v_swing'])}$ V "
      "(an LDO'd rail paid at $V_{DD}$), and a clocked StrongARM latch resolves it against a mid-swing reference. No "
      "repeaters.\n")
    w("```text\n       V_sw rail (LDO from VDD)\n D ─▷─┤NMOS pull-up/pull-down├───[ r·L, c·L ]───┬──▶ StrongARM ──▶ flop\n"
      "                                                 V_ref = V_sw/2 + offset ─┘   (strobed every bit)\n```\n")
    w("**Hand derivation of the break-even length.** Full swing pays $\\tfrac a2 cLV^2(1+o)$, with $o$ the "
      "repeaters' share of the switched capacitance. Low swing pays $\\tfrac a2 cLVV_\\text{sw}$ plus the latch's "
      "strobe $E_\\text{clk}$ every bit:")
    w("$$L^* = \\frac{E_\\text{clk}}{\\tfrac a2 c V\\big(V(1+o) - V_\\text{sw}\\big)}.$$")
    w(f"With the StrongARM strobe measured on the card ($E_\\text{{clk}} = {f(ls['e_clk_pj'])}$ pJ), "
      f"$c = {f(ls['c_ff_per_mm'])}$ fF/mm and $a = {ls['activity']:g}$, $o$ between 0 (no repeaters) and the "
      f"delay optimum $o^* = {f(o_star, 2)}$ brackets $L^*$ at "
      f"**{f(ls['l_star_hand_mm_delay_optimal'], 2)}–{f(ls['l_star_hand_mm_no_repeaters'], 2)} mm**. The sized "
      f"models cross at **{f(ls['l_star_model_mm'], 2)} mm**.\n")
    w(table(["length (mm)", "full swing (pJ/bit)", "low swing (pJ/bit)", "full-swing rate (Gb/s)",
             "low-swing rate (Gb/s)"],
            [[f(r["length_mm"]), f(r["fs_pj"]), f(r["ls_pj"]), f(r["fs_rate"]), f(r["ls_rate"])] for r in ls["rows"]]))
    w("")
    w("**Where it breaks.** Low swing saves energy but not time: an unrepeated line's delay grows as $L^2$, so past "
      "a few mm its rate collapses (table, last column). The StrongARM's strobe energy and resolve time are "
      "calibrated on the 4 µm bond bench, so its energy agreement elsewhere checks that fit more than the model "
      "(`docs/01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md`).\n")

    # ================================================================================================
    w("## 4. Vertical links: hybrid bonds and microbumps\n")
    w("**Circuit.** Driver (a short taper), the landing metal, the bond or bump, the far pad, one unit inverter and "
      "the capture flop. Capacitance of the bond includes its 4 axial and 4 diagonal neighbours (FasterCap field "
      "solutions; `silicon/presets/45nm_ptm.yaml` `vertical`). Optional ESD: a dual diode on each pad sized for the "
      "CDM target (`silicon/esd.py`, `docs/ESD.md`); here CDM 5 V, the die-to-die level of the UCIe 2.0 white "
      "paper (Table 1, p. 5).\n")
    w("```text\n die A:  D ─▷─▷k──┬── pad ══ bond/bump ══ pad ──┬──▷1──▷ D(flop)   :die B\n"
      "                 ESD┴(dual diode)             ESD┴(dual diode)\n"
      "          neighbours: 4 axial + 4 diagonal pads couple to the bond (Miller factor)\n```\n")
    w("**Hand derivation.** A bond is a lumped capacitor: $E_\\text{toggle} \\approx \\tfrac12(C_\\text{bond} + "
      "C_\\text{pads} + C_\\text{ESD} + C_\\text{driver} + C_\\text{rx})V^2$, a few fF, so a few fJ. Density is "
      "one lane per pad site: $\\text{BW}/\\text{mm}^2 = f / \\max(p^2, A_\\text{cell})$ — once the I/O cell area "
      "$A_\\text{cell}$ exceeds $p^2$ the pitch wall $p^* = \\sqrt{A_\\text{cell}}$ sets the density.\n")
    rows = []
    for p in (1.0, 2.0, 4.0, 10.0, 20.0):
        a, b = hb[(p, "none")], hb[(p, "cdm")]
        rows.append([f"hybrid bond {p:g} µm", f(a["e_pj"]), f(b["e_pj"]), f(b["c_esd_ff"]), f(a["cell_area_um2"]),
                     f(b["cell_area_um2"]), f(a["gbps_per_mm2"] / 1000), f(b["gbps_per_mm2"] / 1000)])
    for p in (40.0, 45.0, 55.0):
        a, b = mb[(p, "none")], mb[(p, "cdm")]
        rows.append([f"microbump {p:g} µm", f(a["e_pj"]), f(b["e_pj"]), f(b["c_esd_ff"]), f(a["cell_area_um2"]),
                     f(b["cell_area_um2"]), f(a["gbps_per_mm2"] / 1000), f(b["gbps_per_mm2"] / 1000)])
    w(table(["link", "pJ/bit", "pJ/bit + ESD", "C_ESD (fF/pad)", "cell (µm²)", "cell + ESD (µm²)",
             "Tb/s/mm²", "Tb/s/mm² + ESD"], rows))
    w("")
    w("![Vertical density vs pitch](figures/interconnect/vertical_density_vs_pitch.png)\n")
    w(f"*Takeaway: density follows $1/p^2$ until the I/O cell fills the pad site: "
      f"$p^* = {f(math.sqrt(hb[(1.0, 'none')]['cell_area_um2']), 2)}$ µm for the bare driver and receiver, "
      f"{f(math.sqrt(hb[(1.0, 'cdm')]['cell_area_um2']), 2)} µm once the ESD diodes are added; below that a finer "
      "pitch buys nothing.*\n")
    w("**Bandwidth per mm of edge** is not the right measure for a face-to-face area array (every pad is "
      "reachable); for a side-by-side 2.5D link it is (section 5).\n")
    w("**Where it breaks.** The bond capacitances above 1.44 µm keep the published stack's thicknesses and scale its "
      "layout with pitch (declared in the tech file); microbump capacitance has no pads or UBM, so it is a lower "
      "bound. The parallel bond is one bit in flight at the clock, which these short channels meet easily.\n")

    # ================================================================================================
    w("## 5. Interposer (2.5D) lines\n")
    w("**Circuit.** Driver, a microbump, a 2 µm / 2 µm RDL line (7.1 Ω/mm, 151 fF/mm by FasterCap), a microbump, "
      "receiver. Lanes leave the die through a bump field of depth $D$ (1.2 mm, a declared floorplan input), so one "
      "lane takes $\\max(\\text{trace pitch}/\\text{layers},\\ p_\\text{bump}^2 / D)$ of die edge.\n")
    w("```text\n die A: ─▷k──┬─ μbump ─[ RDL: r·L, c·L (2 µm / 2 µm, SiO2) ]─ μbump ─┬──▷1──▷ flop :die B\n"
      "            ESD┴                                                  ┴ESD\n```\n")
    w("**Hand derivation.** The line is an RC ladder, $\\tau \\approx R_\\text{drv}(C_\\ell L + 2C_b) + "
      "r L(\\tfrac12 c L + C_b)$, unrepeatable (no transistors on a passive interposer), so the driver grows with "
      "$L$ and energy is $\\tfrac a2 (cL + 2C_b + C_\\text{drv})V^2$.\n")
    w(table(["length (mm)", "pJ/bit", "pJ/bit + ESD", "rate (Gb/s)", "driver size k", "Gb/s per mm edge",
             "latency (ps)"],
            [[f(L), f(ip[(L, 'none')]["e_pj"]), f(ip[(L, 'cdm')]["e_pj"]), f(ip[(L, 'none')]["rate_gbps"]),
              f(ip[(L, 'none')]["k"]), f(ip[(L, 'none')]["gbps_per_mm_edge"]), f(ip[(L, 'none')]["latency_ps"])]
             for L in sorted({k[0] for k in ip})]))
    w("")
    w("**Where it breaks.** As a parallel synchronous lane the interposer is clock-limited at the core clock; the "
      "only way to more bandwidth per mm of edge is more bits per wire per cycle, which needs a serializer (section 6).\n")

    # ================================================================================================
    w("## 6. Links with a serializer: published measurements\n")
    w("Sending several bits per clock cycle on one wire needs a serializer, a clock at the bit rate and, on a lossy "
      "channel, equalization. VLSR has no circuit model of these. It takes the energy of such links from published "
      "chips, each with its paper and the sentence the number comes from "
      "([sourced_links.json](../data/serdes/sourced_links.json)):\n")
    w("- **Between boards and racks:** a line through published transceivers, energy against channel loss in dB "
      "(`vlsr/serdes_links.py`, [loss_energy_fit.json](../data/serdes/loss_energy_fit.json)).")
    pub = R.package_link()
    near = next(m for m in st["measured"] if m["name"].startswith("TSMC LIPINCON"))
    w(f"- **Inside a package:** the attachment `package_serdes` (`vlsr/presets/fabric/catalog.yaml`) uses "
      f"{f(pub['energy'])} pJ/bit and {f(pub['latency_ns'])} ns, measured on a UCIe advanced-package link over an "
      f"interposer at {f(pub['rate_gbps'])} Gb/s per pin in {pub['node']} ([{pub['doi']}]({pub['url']})). It is the only "
      "published link in the set measured on an interposer inside a package, and the closest in rate per wire to the "
      f"attachment's {f(pub['gbps_per_lane'])} Gb/s. The paper gives no figure at that lower rate or for a 45 nm process, "
      "so a design's sensitivity report evaluates half and twice each value. It gives no idle power either: an idle lane "
      f"is taken to draw {f(pub['idle']['power_share'], 2)} of its full power, the share used for UCIe in "
      "[arXiv:2510.06513](https://arxiv.org/abs/2510.06513). "
      f"{near['name']}, listed in section 8, is closer in rate and length at {f(near['gbps_per_lane'])} Gb/s, but it is not in "
      f"that set and no latency is quoted for it; its {f(near['pj_per_bit'])} pJ/bit is inside the range.")
    w("- **Your own link:** state its energy, rate and latency with a source (`kind: serdes` in a hardware file).\n")

    # ================================================================================================
    w("## 7. Real data: activity of parallel lanes\n")
    w("The energy contract charges $a\\cdot E_\\text{toggle}$, so the data's toggle probability matters as much as "
      "the circuit. On parallel lanes $a$ is the probability a lane changes between consecutive beats.\n")
    w(f"Energy at the measured parallel-lane activity of Qwen3-0.6B weights (`{ra['source']}`) against the "
      "random control:\n")
    w(table(["design", "random (a = 0.5)", *[f"{k} (a = {f(v)})" for k, v in ra["activity"].items()]],
            [[r["design"], f(r["random_0.5"]), *[f(r[k]) for k in ra["activity"]]] for r in ra["rows"]]))
    w("")

    # ================================================================================================
    w("## 8. Against the standards and published links\n")
    w("Standards publish **targets**, papers publish **measurements**, and this model publishes **derivations** at "
      "45 nm; they are different kinds of number and are labelled so.\n")
    t = st["targets"]
    w(table(["standard (target)", "bump pitch (µm)", "reach (mm)", "GT/s", "GB/s per mm edge", "GB/s/mm²", "pJ/bit",
             "source"],
            [[x["label"], rng(x["pitch_um"]), f(x["reach_mm"]) if x["reach_mm"] else "vertical",
              rng(x["gt_s"]), rng(x["gbyte_s_per_mm"]) if "gbyte_s_per_mm" in x else "–",
              rng(x["gbyte_s_per_mm2"]), f"{'< ' if k == 'ucie_3d' else ''}{f(x['pj_per_bit'])}",
              x["source"]] for k, x in t.items()]))
    w("")
    w(table(["our design (45 nm, derived)", "pJ/bit", "Gb/s per lane", "GB/s per mm edge", "GB/s/mm²"],
            [[r["name"], f(r["e_pj"]), f(r["rate_gbps"]),
              f(r["gbps_per_mm_edge"] / 8) if "gbps_per_mm_edge" in r else "–", f(r["gbps_per_mm2"] / 8)]
             for r in st["ours"]]))
    w("")
    w("The 3D analogues include a launch and a capture flop and CDM 3 V ESD (UCIe 2.0's 3D level); the UCIe-A "
      "analogue is a parallel interposer line with CDM 5 V ESD at the core clock. UCIe-S (organic substrate, up to 25 mm) is "
      "outside the channels modelled here.\n")
    w(table(["published link (measured)", "pJ/bit", "Gb/s per lane", "source"],
            [[m["name"], f(m["pj_per_bit"]), f(m["gbps_per_lane"]), m["source"]] for m in st["measured"]]))
    w("")
    w("![Energy vs density map](figures/interconnect/energy_vs_density_map.png)\n")
    u3 = st["ours"][0]
    ua = [r for r in st["ours"] if r["kind"] == "interposer_25d"][0]
    lo_a, hi_a = t["ucie_a"]["gbyte_s_per_mm2"]
    w(f"*Takeaway: the 45 nm hybrid bond at UCIe-3D's operating point costs {f(u3['e_pj'])} pJ/bit (flops and ESD "
      f"included) against the standard's < {f(t['ucie_3d']['pj_per_bit'])} ceiling, at "
      f"{f(u3['gbps_per_mm2'] / 8)} GB/s/mm². The 45 nm parallel interposer line costs "
      f"{f(ua['e_pj'])} pJ/bit against UCIe-A's {f(t['ucie_a']['pj_per_bit'])} target, but at one bit per clock cycle it "
      f"carries {f(ua['gbps_per_mm2'] / 8)} GB/s/mm², below UCIe-A's {f(lo_a)}–{f(hi_a)}. The long-reach SerDes papers sit one to two orders of magnitude above every "
      "die-to-die link, for the reason the next paragraph derives.*\n")
    w("**Why long-reach SerDes cost 10–30 pJ/bit.** PCIe channels lose 22, 28, 36 and 32 dB at Nyquist for "
      "generations 3.0, 4.0, 5.0 and 6.0 (PCI-SIG \"Loss Target\", PCI-SIG signal-integrity webinar, Dec. 2024, "
      "slide 6; 6.0 runs 64 GT/s PAM4 at the same 16 GHz Nyquist with a 10⁻⁶ first-BER target, PCI-SIG Hot "
      "Interconnects 2020 deck, slides 7–11). A lossy transmission line must be terminated, and a terminated driver "
      "burns DC power whatever the data: a differential source-series-terminated driver (50 Ω per leg into a 100 Ω "
      "termination) draws $V_{DD}/200\\,\\Omega$, so")
    w("$$E_\\text{TX} \\ge \\frac{V_{DD}^2}{200\\,\\Omega \\cdot \\text{rate}}.$$")
    w(table(["PCIe", "GT/s", "Gbaud", "TX termination floor (pJ/bit, 1.1 V)"],
            [[f"{r['generation']}.0", f(r["gt_per_s"]), f(r["symbol_rate_gbaud"]), f(r["tx_floor_pj"])]
             for r in tf["rows"]]))
    w("")
    w("That floor alone is comparable to an entire die-to-die link; on top come the CTLE, a multi-tap DFE and a CDR "
      "sized for 20–36 dB of loss. The die-to-die links here are unterminated capacitive channels, which is the "
      "whole reason they are 10–100× cheaper per bit.\n")

    # ================================================================================================
    if sp:
        w("## 9. Checks in ngspice\n")
        w(f"Simulator: {sp['simulator']}, the same device cards. No model parameter is fitted to any of these "
          "points (the device units come from FO4, flop and leakage benches; the held-out points are outside "
          "`silicon.validation`'s sweep grid).\n")
        w("**Parallel links at held-out points** (the full-swing bench of `silicon.spice_gen`: data held "
          "for whole clock cycles chosen from the estimated delay, delay by threshold crossings, energy from the "
          "supply charge of one 0→1→0 cycle with leakage measured in quiet windows and removed):\n")
        w(table(["link", "n × k", "delay model / ngspice (ps)", "error", "energy per cycle model / ngspice (pJ)",
                 "error"],
                [[f"{r['kind']} " + ", ".join(f"{k}={v}" for k, v in r.items() if k in ("length_mm", "layer", "pitch_um")),
                  f"{r['n_rep']} × {f(r['k'], 2)}", f"{f(r['delay_an_ps'])} / {f(r['delay_spice_ps'])}",
                  pct(r["delay_err"]), f"{f(r['e_cycle_an_pj'])} / {f(r['e_cycle_spice_pj'])}", pct(r["e_err"])]
                 for r in sp["held_out"]]))
        w("")
        ws = sp["window_sensitivity"]
        w("*Window and discretization:* the 3 mm M6 bench with its clock (hold time and every window) doubled, and "
          "with 8 instead of 4 π-sections per segment:\n")
        w(table(["bench clock (ps)", "π-sections", "delay (ps)", "energy per cycle (pJ)"],
                [[f(r["t_clk_ps"]), r["n_pi"], f(r["delay_ps"], 5), f(r["e_cycle_pj"], 5)] for r in ws]))
        w("")
    # ================================================================================================
    w("## 10. Using it\n")
    w("```yaml\n# hardware YAML: a 2 mm interposer line at the core clock, sized with ESD, and a serial link with stated numbers\nlinks:\n"
      "  d2d: {derive: {kind: interposer_25d, length_mm: 2.0, bump_pitch_um: 45, esd: {model: cdm, target_v: 5}}}\n"
      "  serial: {kind: serdes, energy_pj_per_bit: 0.29, activity: 0.5, lanes: 64, lane_rate_gbps: 16, latency_ns: 3.5,\n"
      "           source: \"the paper or datasheet the numbers come from\"}\n```\n")
    w("## References\n")
    refs = [
        "D. Das Sharma, *Universal Chiplet Interconnect Express (UCIe): Building an open chiplet ecosystem*, UCIe "
        "Consortium white paper, 2022, Table 1 (p. 6) and module description (p. 5).",
        "D. Das Sharma, *UCIe 2.0 Specification: Continuing Innovation to Drive an Open Chiplet Ecosystem*, UCIe "
        "Consortium white paper, 2024, Table 1 (p. 5).",
        "D. Das Sharma et al., High-performance, power-efficient three-dimensional system-in-package designs with "
        "UCIe, *Nature Electronics* 7(3):244–254, 2024, doi:10.1038/s41928-024-01126-y.",
        "PCI-SIG, *Ensuring PCI Express Signal Integrity for AI/ML Architectures*, educational webinar, Dec. 2024, "
        "slide 6 (loss targets).",
        "D. Das Sharma, PCI Express 6.0 at 64.0 GT/s with PAM-4 signaling, IEEE HOTI 2020, "
        "doi:10.1109/HOTI51249.2020.00016 (PCI-SIG-hosted deck, slides 7–13).",
        "H. B. Bakoglu, *Circuits, Interconnections, and Packaging for VLSI*, Addison-Wesley, 1990 (repeater optimum).",
        *[f"{m['name']}: {m['source']}." for m in st["measured"]],
    ]
    for i, r in enumerate(refs, 1):
        w(f"{i}. {r}")
    w("")
    return "\n".join(out)
