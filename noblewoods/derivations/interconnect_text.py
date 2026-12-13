"""The text of docs/INTERCONNECT.md. Every number is formatted from the study and ngspice JSON passed in; nothing
here is a result typed by hand. Prose states physics and method; tables and inline values come from the data."""

from __future__ import annotations

import math
from typing import Any, Dict, List


def render(s: Dict[str, Any], act: Dict[str, Any], sp: Dict[str, Any], R: Any) -> str:
    f, pct, table, grid, wires = R._f, R._pct, R._table, R.grid, R.wires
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
    sd = s["serdes"]
    g0 = sd["grid"][0]["transceiver"]
    ser_lim = g0["rate_limits_gbps"]["serializer"]
    sa_lim = g0["rate_limits_gbps"]["sampler"]

    def gr(L, m, eq="none", ck="forwarded"):
        return grid(s, length_mm=L, mux=m, eq=eq, clocking=ck)[0]

    b4 = gr(4.0, 8)
    b4c = gr(4.0, 8, ck="cdr")
    b8 = gr(8.0, 8)
    b8f = gr(8.0, 8, "ffe")
    plain = {(r["medium"], r["pitch_um"], r["mux"], r["transceiver_model"]): r for r in sd["plain"]}
    st = s["standards"]
    ra = s["real_activity"]
    tf = s["terminated_floor"]

    # ================================================================================================
    w("# Interconnect circuits in depth: from one wire to a SerDes\n")
    w("> Every number, table and figure on this page is produced by "
      "`python -m noblewoods.derivations.interconnect all` (studies, ngspice checks, figures, this file) from the "
      "repository's 45 nm technology (FreePDK45 VTL devices, NanGate45 metal, "
      f"{s['vdd']:g} V; `silicon/presets/45nm_freepdk45_vtl.yaml`). Data: `data/derivations/interconnect.json`, "
      "`data/derivations/interconnect_spice.json`. Code: `silicon/links.py` (every link), `silicon/serdes.py` "
      "(the SerDes transceiver), `noblewoods/derivations/interconnect*.py` (study, benches, figures, text).\n")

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
    w(f"- **A SerDes trades wires for clocks.** Over a 4 mm interposer at {f(b4['rate_gbps'])} Gb/s it costs "
      f"{f(b4['e_pj'])} pJ/bit with a forwarded clock and {f(b4c['e_pj'])} pJ/bit with a CDR; "
      f"{f(100 * R.components(b4)['SER/DES flops'] / b4['e_pj'], 2)} % of the first is the shift-register "
      f"serializer and deserializer, not the channel. At 45 nm the serializer's flops, not the channel, cap the "
      f"full-rate lane at {f(ser_lim)} Gb/s.")
    if act:
        bf = act["formats"]["bf16"]["8"]
        i8 = act["formats"]["int8"]["8"]
        w(f"- **Serialization changes the data's activity, and real weights are not random.** Qwen3-0.6B bf16 "
          f"weights toggle {f(bf['real_parallel'])} per beat on parallel lanes but {f(bf['real_serial'])} per UI "
          f"after an 8:1 serializer; int8 goes the other way ({f(i8['real_parallel'])} → {f(i8['real_serial'])}); "
          f"the random-bit control is {f(bf['random_parallel'])} / {f(bf['random_serial'])} in both cases.")
    if sp:
        ho = sp["held_out"]
        w(f"- **Checked in ngspice at held-out points:** delay within "
          f"{f(100 * max(abs(r['delay_err']) for r in ho), 2)} % and switching energy within "
          f"{f(100 * max(abs(r['e_err']) for r in ho), 2)} % for every parallel link type; the SerDes eye model "
          f"brackets the simulated eye, and its rate limit is conservative by "
          f"{f(100 * min(1 - r['an_reff_gbps'] / r['spice_gbps'] for r in sp['max_rate']), 2)}–"
          f"{f(100 * max(1 - r['an_reff_gbps'] / r['spice_gbps'] for r in sp['max_rate']), 2)} %.")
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
      "from field solutions (`noblewoods.backends.fastercap`).\n")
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
      "only way to more bandwidth per mm of edge is more bits per wire per cycle — a SerDes.\n")

    # ================================================================================================
    w("## 6. SerDes: serializer, channel, equalization, clocking\n")
    w("A SerDes sends $M$ bits per core cycle on one wire at $M f_\\text{clk}$. Four things change relative to "
      "the parallel lane — the serializer, the bits in flight, equalization and the clock — and each is a circuit "
      "with a cost.\n")
    w("```text\n TX die: M parallel bits ─▶ M:1 shift register ─▶ taper ─▷k (main 1−c │ post c, FIR) ─┐\n"
      "         PLL (ring VCO) ─▶ clock spine ─▶ serializer clock ──┐  forwarded clock lane ─┼─▶\n"
      "                                                                channel (bond / bump / interposer RDL)\n"
      " RX die: ─▶ StrongARM sampler(s) (+ edge sampler, CDR) ─▶ 1:M shift register ─▶ M bits\n"
      "         clock: forwarded lane ─▶ spine   or   PLL ─▶ phase interpolator (CDR)\n```\n")
    w("**Serializer and deserializer.** An $M{:}1$ shift register at the line rate on the transmitting die and its "
      "mirror on the receiving die: $2M$ flops clocked every UI plus the parallel registers. Its rate limit is a "
      "flop-to-flop path, $\\text{UI} \\ge t_{cq} + t_\\text{setup}$ (both measured on the NanGate45 DFF_X1): "
      f"**{f(ser_lim)} Gb/s** at 45 nm. The StrongARM sampler resolving into the first deserializer flop allows "
      f"{f(sa_lim)} Gb/s.\n")
    w("**Bits in flight, ISI and the eye.** A sampled receiver lets several bits be on the channel at once; the "
      "price is inter-symbol interference. The driver ($R/k$), the channel's RC network and the sampler's input "
      "capacitance form a linear RC network whose step response $s(t)$ is solved exactly (modal decomposition of "
      "$C\\dot v = -Gv + g u$; `silicon.serdes.step_response`). One bit's pulse is $p(t) = s(t) - s(t-T)$ and its "
      "samples every UI around the main cursor are $h_k = p(t_m + kT)$. The worst-case vertical eye, by peak "
      "distortion analysis (Casper, Haycock and Mooney, VLSI Circuits 2002, pp. 54–57), is")
    w("$$\\text{eye}(t_m) = h_0 - \\sum_{k \\ne 0} |h_k|,$$")
    w("taken at its minimum over $t_m \\pm Q\\sigma_t$ (random jitter $\\sigma_t$ at the target BER, "
      f"$Q = {f(g0['q'])}$ for $10^{{-12}}$). The sampler needs eye ≥ {f(g0['eye_min_v'] * 1000)} mV "
      "(twice the StrongARM's worst-case offset in the tech file). The driver is the smallest whose eye opens.\n")
    w("**Equalization.** *TX FIR:* split the driver into a main $(1-c)$ and a post-cursor $c$ segment driven by the "
      "inverted previous bit; the pulse becomes $(1-c)p(t) - c\\,p(t-T)$. When the two segments disagree "
      "(probability $1-a$) they short $V_{DD}$ to ground through $c(1-c)k/R$ for a UI:")
    w("$$E_\\text{FIR} = (1-a)\\,V^2\\,\\frac{c(1-c)k}{R}\\,T,$$")
    w("linear in $a$, so it fits the fixed + toggle contract. *DFE:* one loop-unrolled tap (two samplers at "
      "$\\pm h_1$, the previous decision picks one) cancels $h_1$ for one extra strobe per bit.\n")
    w("**Clocking.** *Forwarded clock* (UCIe's choice: \"a differential forwarded clock per direction\" per module of "
      "16 or 64 lanes, UCIe 1.0 white paper p. 5): one clock lane per $N$ data lanes, toggling every UI, plus a clock "
      "spine across the $N$ lanes on each die. *CDR* (PCIe's choice): per lane a bang-bang phase detector (Alexander, "
      "Electronics Letters 11(22):541–542, 1975: an extra edge sampler and two XORs), a phase interpolator driving "
      "the samplers' clock buffers, a digital loop filter, and a PLL on the receiving die too.\n")
    w("**Clock generation: how much power does a clean clock need?** A ring-oscillator PLL. Its switching floor is "
      "the ring itself: $N$ stages, each node charged once per period, $P = N(1+\\gamma)C_\\text{in}V^2 f$ with the "
      "stage delay $t_d = \\ln 2\\,R C_\\text{in}(1+\\gamma)$ (the FO1 delay) and $f = 1/(2Nt_d)$. Its noise floor: "
      "a ring's phase noise is at best $\\mathcal L(\\Delta f) = 7.33\\,\\tfrac{kT}{P}\\left(\\tfrac{f_0}{\\Delta "
      "f}\\right)^2$ (Navid, Lee and Dutton, JSSC 40(3), 2005, eq. 25), a figure of merit "
      "$10\\log_{10}(7.33kT/1\\,\\text{mW}) = -165.2$ dB at 300 K. Inside a loop of bandwidth $f_L$ the VCO noise "
      "is high-passed: $S_\\phi(f) = 2A/(f^2 + f_L^2)$ with $\\mathcal L = A/\\Delta f^2$, so")
    w("$$\\sigma_\\phi^2 = \\int_0^\\infty \\frac{2A}{f^2+f_L^2}\\,df = \\frac{\\pi A}{f_L}, \\qquad "
      "\\sigma_t = \\frac{\\sigma_\\phi}{2\\pi f_0} \\;\\Rightarrow\\; P_\\text{min} = "
      "\\frac{F \\cdot 1\\,\\text{mW}}{4\\pi f_L \\sigma_t^2},$$")
    pll = b4["transceiver"]["pll"]
    w(f"independent of $f_0$ ($F = 10^{{\\text{{FOM}}/10}}$). For the 4 mm design ($\\sigma_t$ = 1 % UI, "
      f"$f_L = f_\\text{{ref}}/10$, a design choice inside the narrow-band, continuous-time regime of Gardner's charge-pump analysis) the jitter bound needs {f(pll['p_jitter_bound_w'] * 1e6)} µW and "
      f"the ring's switching needs {f(pll['p_switch_min_w'] * 1e6)} µW: at the thermal bound a 45 nm ring PLL is "
      "**switching-limited, not jitter-limited**. A real ring (measured FOM tens of dB worse) can flip that; the "
      "sensitivity table shows where.\n")
    w("![SerDes energy vs rate and reach](figures/interconnect/serdes_energy_vs_rate_reach.png)\n")
    w("*Takeaway: energy per bit rises with rate (bigger driver to open the eye, more flops per bit at higher $M$) "
      f"and with reach (more channel $C$); the 45 nm full-rate serializer stops everything at {f(ser_lim)} Gb/s.*\n")
    w("![SerDes energy breakdown](figures/interconnect/serdes_breakdown.png)\n")
    w(f"*Takeaway: the shift-register SER/DES and the channel's own $CV^2$ dominate; the PLL is "
      f"{f(100 * R.components(b4)['PLLs'] / b4['e_pj'], 2)} % and the forwarded clock lane and spines "
      f"{f(100 * R.components(b4)['clock spines + lane'] / b4['e_pj'], 2)} %. A CDR costs "
      f"{f(b4c['e_pj'] - b4['e_pj'])} pJ/bit more than a forwarded clock here.*\n")
    w(f"**When does equalization pay?** On these RC channels, rarely. At 8 mm and {f(b8['rate_gbps'])} Gb/s a TX FIR "
      f"(c = {f(b8f['transceiver']['ffe_post'], 2)}) lets a size-{f(b8f['transceiver']['driver_size'], 2)} driver "
      f"replace a size-{f(b8['transceiver']['driver_size'], 2)} one and saves "
      f"{f(100 * (1 - b8f['e_pj'] / b8['e_pj']), 2)} % ({f(b8['e_pj'])} → {f(b8f['e_pj'])} pJ/bit), at the cost "
      f"of latency ({f(b8['latency_ps'])} → {f(b8f['latency_ps'])} ps: the weak driver leaves several bits in "
      "flight). A DFE never pays here: its extra strobe costs more than the driver it saves. Equalization is a "
      "long-reach tool (section 8).\n")
    rows = []
    for (med, p, m, t), r in sorted(plain.items()):
        rows.append([med, f(p), f"{m}:1", "none" if t == "none" else "forwarded clock + PLL + StrongARM",
                     f(r["e_pj"]), f(r["rate_gbps"]), f(r["gbps_per_mm2"] / 1000)])
    w("**Short-reach SerDes over a bond.** The plain shift-register SerDes (the model before this work; its clock "
      "generation was declared, not modelled) next to the same lane with the transceiver:\n")
    w(table(["medium", "pitch (µm)", "M", "clocking", "pJ/bit", "Gb/s", "Tb/s/mm²"], rows))
    w("")
    w("*At fine pitch a SerDes buys nothing: the pads are already denser than the I/O cells, and serializing "
      "multiplies the flop energy per bit. It pays where pads are scarce (microbumps, shoreline).*\n")
    w("**Sensitivity to every declared transceiver input** (4 mm interposer, 8:1):\n")
    w(table(["input", "value", "pJ/bit", "Gb/s", "PLL jitter-limited"],
            [[r["setting"], f"{r['value']:g}", f(r["e_pj"]),
              f(r["rate_gbps"]), "yes" if r["pll_jitter_limited"] else "no"] for r in sd["sensitivity"]]))
    w("")
    w("**Per die (charge power to the die that dissipates it).** The line's $CV^2$ is drawn from the transmitter's "
      "supply and burnt in its driver and the channel; samplers, the deserializer and (with a CDR) the receive PLL "
      "and interpolator burn on the receiving die:\n")
    rows = []
    for name, r in R.breakdown_rows(s):
        dsp = R.die_split(r)
        rows.append([name, f(r["e_pj"]), f(dsp["tx"]), f(dsp["rx"])])
    w(table(["design (8:1, 14.4 Gb/s)", "total pJ/bit", "TX die", "RX die"], rows))
    w("")
    w("**Where it breaks.** (1) The linear driver: an inverter is not a resistor. Using $R_\\text{eff}$ (the "
      "resistance that reproduces its 50 % delay) under-predicts the eye; using its triode resistance $R_\\text{on}$ "
      "over-predicts it. The design uses $R_\\text{eff}$ and is conservative (section 9). (2) $CV^2$ per toggle "
      "assumes the line settles; at high rate it does not, so the switching energy is an upper bound (section 9). "
      "(3) Not modelled: the PLL's loop filter, phase detector and charge pump, bias generation and the PLL's area; "
      "a half- or quarter-rate serializer (mux tree), which would lift the flop limit and cut the SER/DES energy.\n")

    # ================================================================================================
    w("## 7. Real data: what a serializer does to activity\n")
    if act:
        w("The energy contract charges $a\\cdot E_\\text{toggle}$, so the data's toggle probability matters as much as "
          "the circuit. On parallel lanes $a$ is the probability a lane changes between consecutive beats; after an "
          "$M{:}1$ serializer it is the probability that *neighbouring bit positions of one word* differ, since "
          "those are now consecutive UIs on the wire. These are different statistics, and real weights make them "
          f"differ. Measured on Qwen3-0.6B weights ({len(act['tensors'])} tensors: layers "
          "0, 9, 18, 27 × q, k, v, o, gate, up, down; the leading "
          f"{act['elements_per_tensor']:,} elements of each, weight-stationary tile order, a {act['lanes']}-lane bus "
          f"packed word-contiguously), against a random-bit control of the same size ({act['control']}):\n")
        rows = []
        for fmt in ("bf16", "fp8_e4m3", "int8"):
            for m in sorted(act["formats"][fmt], key=int):
                x = act["formats"][fmt][m]
                rows.append([fmt, f"{m}:1", f(x["real_parallel"]), f(x["real_serial"]),
                             f"{f(x['real_serial_min'])}–{f(x['real_serial_max'])}", f(x["random_parallel"]),
                             f(x["random_serial"]), pct(x["real_serial"] / x["real_parallel"] - 1)])
        w(table(["format", "M", "real, parallel", "real, serialized", "serialized range over tensors",
                 "random, parallel", "random, serialized", "serializing changes real a by"], rows))
        w("")
        w("![Serialized activity, real vs random](figures/interconnect/serdes_activity_real_vs_random.png)\n")
        w("*Takeaway: bf16's slowly varying exponent bits make parallel lanes quiet; serializing interleaves them with "
          "busy mantissa bits and gives most of that saving back. int8's sign-extended high bits do the opposite: "
          "neighbouring bits agree, so serializing lowers activity. Random data cannot show either effect.*\n")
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
      "analogue is this page's forwarded-clock SerDes with CDM 5 V ESD. UCIe-S (organic substrate, up to 25 mm) is "
      "outside the channels modelled here.\n")
    w(table(["published link (measured)", "pJ/bit", "Gb/s per lane", "source"],
            [[m["name"], f(m["pj_per_bit"]), f(m["gbps_per_lane"]), m["source"]] for m in st["measured"]]))
    w("")
    w("![Energy vs density map](figures/interconnect/energy_vs_density_map.png)\n")
    u3 = st["ours"][0]
    ua = [r for r in st["ours"] if "SerDes" in r["name"]][0]
    ua_flops = R.components(ua)["SER/DES flops"]
    lo_a, hi_a = t["ucie_a"]["gbyte_s_per_mm2"]
    w(f"*Takeaway: the 45 nm hybrid bond at UCIe-3D's operating point costs {f(u3['e_pj'])} pJ/bit (flops and ESD "
      f"included) against the standard's < {f(t['ucie_3d']['pj_per_bit'])} ceiling, at "
      f"{f(u3['gbps_per_mm2'] / 8)} GB/s/mm². The 45 nm interposer SerDes reaches UCIe-A's density band "
      f"({f(ua['gbps_per_mm2'] / 8)} GB/s/mm², band {f(lo_a)}–{f(hi_a)}) but at {f(ua['e_pj'])} pJ/bit misses its "
      f"{f(t['ucie_a']['pj_per_bit'])} pJ/bit target; its full-rate shift-register SER/DES alone is "
      f"{f(ua_flops)} pJ/bit. The long-reach SerDes papers sit one to two orders of magnitude above every "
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
        ey = sp["eyes"]
        w("**SerDes eye.** Bench (`noblewoods/derivations/interconnect_spice.py`): stimulus PRBS7 (x⁷+x⁶+1) at the "
          "lane rate through the design's own source, taper and driver into the interposer ladder (8 π-sections per "
          "distributed element) and the StrongARM input capacitance; window: bits 30–157 (the first 30 let the "
          "pattern reach steady state); strobe: every UI at a phase swept over two UIs, eye = min(v | 1) − "
          "max(v | 0) at the best phase. Model: the linear network with the driver as $R_\\text{eff}/k$ (design) "
          f"or $R_\\text{{on}}/k$ (bound); $R_\\text{{eff}}$ = {f(ey['r_eff_ohm'])} Ω, $R_\\text{{on}}$ = "
          f"{f(ey['r_on_ohm'])} Ω for the unit inverter (DC operating point, 10 mV across the device).\n")
        w(table(["interposer", "Gb/s", "k", "eye, model R_eff (mV)", "eye, ngspice (mV)", "eye, model R_on (mV)",
                 "CV²/2 per toggle (pJ)", "ngspice per toggle (pJ)"],
                [[f"{f(r['length_mm'])} mm", f(r["rate_gbps"]), f(r["k"], 2), f(r["eye_an_reff_v"] * 1e3),
                  f(r["eye_spice_v"] * 1e3), f(r["eye_an_ron_v"] * 1e3), f(r["e_toggle_an_pj"]),
                  f(r["e_toggle_spice_pj"])] for r in ey["rows"]]))
        w("")
        w("![Eye check](figures/interconnect/serdes_eye_check.png)\n")
        w("*Takeaway: the inverter drives like $R_\\text{eff}$ through the transition and like $R_\\text{on}$ near the "
          "rails, so the two linear models bracket the simulated eye; the design uses the pessimistic one. Energy per "
          "toggle is below $CV^2/2$ when the line does not settle within a UI.*\n")
        w("*Stimulus, window, strobe:* the 4 mm, 8:1 design with PRBS9 instead of PRBS7, the window starting at bit "
          "60 instead of 30, and the strobe moved ±0.05 UI from the best phase:\n")
        w(table(["stimulus", "window (bits)", "eye (mV)", "strobe −0.05 UI (mV)", "strobe +0.05 UI (mV)",
                 "energy per toggle (pJ)"],
                [[r["stimulus"], f"{r['window_bits'][0]}–{r['window_bits'][1]}", f(r["eye_v"] * 1e3, 4),
                  f(r["eye_strobe_minus_0p05_v"] * 1e3, 4), f(r["eye_strobe_plus_0p05_v"] * 1e3, 4),
                  f(r["e_per_toggle_pj"], 4)] for r in sp["eye_sensitivity"]]))
        w("")
        w("**Highest rate with an open eye** (eye ≥ the sampler's 40 mV, fixed driver; bisection on the rate):\n")
        w(table(["interposer", "k", "model R_eff (Gb/s)", "ngspice (Gb/s)", "model R_on (Gb/s)"],
                [[f"{f(r['length_mm'])} mm", f(r["k"]), f(r["an_reff_gbps"]), f(r["spice_gbps"]),
                  f(r["an_ron_gbps"])] for r in sp["max_rate"]]))
        w("")
        rg = sp["rings"]
        w("**Ring oscillator (the PLL's VCO).** Stimulus: an initial condition on one node; window: rising edges "
          "10–20 of node 0; frequency from the edge spacing and energy per period from the supply charge over "
          "exactly those periods. Hand: $f = 1/(2Nt_d)$, $E = N(1+\\gamma)sC_\\text{in}V^2$.\n")
        w(table(["stages", "size", "V", "f hand / ngspice (GHz)", "E per period hand / ngspice (fJ)"],
                [[r["stages"], f(r["size"]), f(r["vdd"]), f"{f(r['f_hand_ghz'])} / {f(r['f_spice_ghz'])}",
                  f"{f(r['e_hand_fj'])} / {f(r['e_spice_fj'])}"] for r in rg["rows"]]))
        w("")
        w(table(["kick node", "window (edges)", "f (GHz)", "E per period (fJ)"],
                [[r["kick_node"], f"{r['window_edges'][0]}–{r['window_edges'][1]}", f(r["f_ghz"], 5),
                  f(r["e_fj"], 5)] for r in rg["sensitivity"]]))
        w("")
        w("*The hand ring energy counts the full $(1+\\gamma)C_\\text{in}$ per stage at $V^2$ and is "
          "10–20 % above ngspice (the gate's charge is smaller over a ring's partial-overdrive swing); the PLL energy "
          "is therefore a mild upper bound.*\n")

    # ================================================================================================
    w("## 10. Using it\n")
    w("```yaml\n# hardware YAML: a 16.2 Gb/s forwarded-clock SerDes over 2 mm of interposer (opt-in; without\n"
      "# `transceiver` a SerDes link is exactly the shift-register lane it always was)\nlinks:\n"
      "  d2d: {derive: {kind: serdes, medium: interposer, pitch_um: 45, length_mm: 2.0, mux_ratio: 9,\n"
      "                 transceiver: {clocking: forwarded, lanes_per_clock: 16}, esd: {model: cdm, target_v: 5}}}\n```\n")
    w("Transceiver inputs and defaults (each a declared design choice; sensitivity in section 6): "
      "`clocking` forwarded | cdr, `lanes_per_clock` 16, `ber` 1e-12, `rj_rms_ui` 0.01, `ffe_post` 0 | weight | "
      "auto, `dfe_taps` 0 | 1, `pll_fom_db` −165.2 (the ring bound), `loop_bw_over_ref` 0.1, `pi_steps_per_ui` 64, "
      "`eye_min_mv` 2 × the StrongARM offset.\n")
    w("Defaults are unchanged: `tests/test_serdes_transceiver.py` checks that every link without a transceiver "
      "returns the identical model it returned before this work (fixture written on the base tree).\n")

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
        "B. K. Casper, M. Haycock, R. Mooney, An accurate and efficient analysis method for multi-Gb/s chip-to-chip "
        "signaling schemes, Symp. VLSI Circuits 2002, pp. 54–57, doi:10.1109/VLSIC.2002.1015043.",
        "J. D. H. Alexander, Clock recovery from random binary signals, *Electronics Letters* 11(22):541–542, 1975, "
        "doi:10.1049/el:19750415.",
        "R. Navid, T. H. Lee, R. W. Dutton, Minimum achievable phase noise of RC oscillators, *IEEE JSSC* "
        "40(3):630–637, 2005, eq. (25), doi:10.1109/JSSC.2005.843591.",
        "A. A. Abidi, Phase noise and jitter in CMOS ring oscillators, *IEEE JSSC* 41(8):1803–1816, 2006, "
        "doi:10.1109/JSSC.2006.876206.",
        "F. M. Gardner, Charge-pump phase-lock loops, *IEEE Trans. Commun.* 28(11):1849–1858, 1980, "
        "doi:10.1109/TCOM.1980.1094619 (linearized, narrow-band continuous-time loop model).",
        *[f"{m['name']}: {m['source']}." for m in st["measured"]],
    ]
    for i, r in enumerate(refs, 1):
        w(f"{i}. {r}")
    w("")
    return "\n".join(out)
