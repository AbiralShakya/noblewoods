"""Transistor-level testbenches, built once as a simulator-neutral Netlist (silicon/netlist.py)
and written for ngspice or Spectre.

Every bench takes a ``TechSpec`` (default: the ``45nm`` preset), so the device card, model names,
unit inverter, metal stack, bond/interposer parasitics and corner all come from data.

Timing comes from a clock period ``t_clk_ps`` (default ``tech.timing``): data edges and every
measurement window sit on clock edges. A bench holds each data value for N clock cycles, with N
chosen from the analytical delay estimate so the line settles; delays are then *measured* by
threshold crossings, never placed. Leakage is measured separately from quiet (settled) intervals
and removed from the dynamic energy, so no energy depends on how long the window is.

Circuit device widths are expressed in unit-inverter multiples or read from the technology card.

Supplies: every rail that the link's own circuits draw from is measured (drivers, repeaters,
receivers, TX gate drivers, sense-amp and its strobe buffer, low-swing rails paid at Vdd through
an LDO). Only the data source's pre-driver, the clock source and aggressor lines use ``vdd_aux``.
The charge into the link's input gate is measured with a 0 V ammeter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

from silicon.links import (
    Channel,
    FullSwingDesign,
    LinkDesign,
    bond_channel,
    design_link,
    full_swing_design,
    interposer_channel,
    link_channel,
    optimal_stage_effort,
    resolve_params,
    size_full_swing,
    spice_only_estimate_ps,
    strongarm_point,
    strongarm_swing,
    wire_channel,
)
from silicon.netlist import (
    Avg,
    Cap,
    Delay,
    Extreme,
    Inst,
    Integ,
    Mos,
    Netlist,
    Pulse,
    Res,
    Subckt,
    VSrc,
    transmission_gate,
    unit_inverter,
)
from silicon.tech import TechSpec, load_tech

CornerKind = str            # a corner name from the tech YAML ("TT", "SS_85C", "FF_0C"; "TT_27C" = "TT")
SeqCaptureTopo = Literal["tg_ff", "tspc_ff", "pulsed_latch", "saff_rx"]     # the one definition (analytical imports it)
NeighborMode = Literal["quiet", "opposite", "same"]

# Bench settings (stimulus/measurement choices, not physics): the ideal source edge is reshaped by two
# unit inverters before the measured stage, and every data value is held for at least SETTLE_FACTOR
# times the estimated delay so the last quarter of each phase is quiet (leakage is measured there).
EDGE_PS = 15.0
SETTLE_FACTOR = 4.0
# A "quiet" window is accepted when the supply current in its first and second halves agrees to this
# fraction (leakage is constant; a still-settling RC line is not). Otherwise the bench is rebuilt with a
# longer hold. Numerical tolerance of the measurement, not a physical constant.
QUIET_TOLERANCE = 0.05
# The crowbar bench shapes its input edge with an external capacitor this many unit-gate capacitances large, so
# the DUT's own (Miller) input capacitance barely perturbs the intended single-pole edge.
CROWBAR_INPUT_CAP_UNITS = 10.0
# Output loads (in unit gates) of the crowbar calibration bench: fanout 4 is the condition under which
# short_circuit_frac is measured (the FO4 stage, the reference edge and load); 16 and 64 span the heavier loads of
# repeaters and wire drivers, whose slower outputs suppress the short-circuit current.
CROWBAR_FANOUTS = (4.0, 16.0, 64.0)


@dataclass
class Bench:
    """A netlist plus the information needed to turn its raw measurements into results."""
    netlist: Netlist
    kind: str
    vdd: float
    t_clk_ps: float
    plan: Dict[str, Any] = field(default_factory=dict)
    # Rebuild the same bench for a longer settle estimate (used when the measured delay shows the
    # analytical estimate was too short for the quiet windows).
    rebuild: Optional[Any] = None

    def ngspice(self) -> str:
        return self.netlist.to_ngspice()


def _tech(tech: Any) -> TechSpec:
    return load_tech(tech if tech is not None else "45nm_legacy")


def _cycles_for(settle_ps: float, t_clk_ps: float) -> int:
    """Clock cycles a data value is held so that the last quarter of the phase is quiet."""
    return max(1, int(math.ceil(SETTLE_FACTOR * settle_ps / t_clk_ps)))


# --------------------------------------------------------------------------------------
# The one RC-ladder builder (channel -> pi sections), with optional coupled aggressor line
# --------------------------------------------------------------------------------------

def rc_ladder(nl: Netlist, ch: Channel, n_in: str, prefix: str, n_pi: int = 4,
              agg_in: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """Add the channel between `n_in` and a new far-end node; return (far node, aggressor far node).

    Coupling capacitance goes to ground (a quiet neighbour, Miller 1) or, if `agg_in` is given,
    to the matching node of an identical aggressor ladder (Miller 0 or 2 depending on its drive).
    """
    v, a = n_in, agg_in
    idx = 0

    def new() -> Tuple[str, Optional[str]]:
        nonlocal idx
        idx += 1
        return f"{prefix}{idx}", (f"{prefix}a{idx}" if agg_in else None)

    def shunt(nv: str, na: Optional[str], cg: float, cc: float, tag: str) -> None:
        if cg > 0:
            nl.add(Cap(f"{prefix}g{tag}", nv, "0", cg))
        if cc > 0:
            nl.add(Cap(f"{prefix}c{tag}", nv, na if na else "0", cc))
        if na:
            if cg > 0:
                nl.add(Cap(f"{prefix}ag{tag}", na, "0", cg))

    k = 0
    for e in ch.elems:
        k += 1
        if e[0] == "C":
            shunt(v, a, e[1], e[2], f"{k}")
        elif e[0] == "R":
            nv, na = new()
            nl.add(Res(f"{prefix}{k}", v, nv, e[1]))
            if a:
                nl.add(Res(f"{prefix}a{k}", a, na, e[1]))
            v, a = nv, na
        elif e[0] == "RC":
            r, cg, cc = e[1] / n_pi, e[2] / n_pi, e[3] / n_pi
            for s in range(n_pi):
                nv, na = new()
                shunt(v, a, 0.5 * cg, 0.5 * cc, f"{k}_{s}l")
                nl.add(Res(f"{prefix}{k}_{s}", v, nv, r))
                if a:
                    nl.add(Res(f"{prefix}a{k}_{s}", a, na, r))
                shunt(nv, na, 0.5 * cg, 0.5 * cc, f"{k}_{s}r")
                v, a = nv, na
        else:
            raise ValueError(f"bad channel element {e!r}")
    return v, a


def _inv(name: str, a: str, y: str, rail: str, mult: float) -> Inst:
    return Inst(name, (a, y, rail, "0"), "inv1x", (("mult", round(max(mult, 0.25), 3)),))


# --------------------------------------------------------------------------------------
# Full-swing link: 1x source -> taper -> repeaters/segments -> receiver
# --------------------------------------------------------------------------------------

def fullswing_bench(tech: Any, ch: Channel, design: FullSwingDesign, vdd: float, corner: str = "TT",
                    t_clk_ps: Optional[float] = None, neighbor_mode: NeighborMode = "quiet", n_pi: int = 4,
                    title: str = "") -> Bench:
    t = _tech(tech)
    T = t_clk_ps or t.timing.t_clk_ps
    N = _cycles_for(design.delay_ps, T)
    t1 = T                                  # one quiet cycle (from the DC operating point) first
    ph = N * T
    stop = t1 + 2 * ph + 20.0
    fs = t.circuit("full_swing")
    nl = Netlist(title or f"full-swing link: {ch.describe}, Vdd={vdd} V, n_rep={design.n_rep}, k={design.k:.2f}",
                 t, corner, tran_step_ps=1.0, tran_stop_ps=stop)
    nl.notes.append(f"clock {T:.1f} ps; data held {N} cycle(s); taper {[round(x, 2) for x in design.taper]}")
    nl.sub(unit_inverter(t))
    nl.add(VSrc("dut", "vdd_dut", "0", vdd), VSrc("aux", "vdd_aux", "0", vdd))
    pulse = Pulse(0.0, vdd, t1 - EDGE_PS / 2, EDGE_PS, EDGE_PS, ph - EDGE_PS, 2 * ph)
    nl.add(VSrc("data", "d_raw", "0", pulse=pulse))
    nl.add(_inv("s1", "d_raw", "d_b", "vdd_aux", 1.0), _inv("s2", "d_b", "v_src", "vdd_aux", 1.0),
           VSrc("amm", "v_src", "v_in", 0.0))
    agg = neighbor_mode != "quiet"
    if agg:
        apulse = pulse if neighbor_mode == "same" else Pulse(vdd, 0.0, *list(pulse.__dict__.values())[2:])
        nl.add(VSrc("adata", "a_raw", "0", pulse=apulse),
               _inv("as1", "a_raw", "a_b", "vdd_aux", 1.0), _inv("as2", "a_b", "a_in", "vdd_aux", 1.0))
    sizes = list(design.taper) + [design.k]
    v, a = "v_in", ("a_in" if agg else None)
    for i, s in enumerate(design.taper):
        nl.add(_inv(f"t{i}", v, f"vt{i}", "vdd_dut", s))
        v = f"vt{i}"
        if agg:
            nl.add(_inv(f"at{i}", a, f"at{i}", "vdd_aux", s))
            a = f"at{i}"
    seg = ch.scaled(1.0 / design.n_rep)
    for r in range(design.n_rep):
        nl.add(_inv(f"r{r}", v, f"vr{r}", "vdd_dut", design.k))
        if agg:
            nl.add(_inv(f"ar{r}", a, f"ar{r}", "vdd_aux", design.k))
        v, a = rc_ladder(nl, seg, f"vr{r}", f"w{r}_", n_pi, f"ar{r}" if agg else None)
    nl.add(_inv("rx", v, "v_out", "vdd_dut", fs["rx_mult"]), Cap("load", "v_out", "0", fs["rx_load_ff"]))
    if agg:
        nl.add(_inv("arx", a, "a_out", "vdd_aux", fs["rx_mult"]))
    # delay is measured from the 1x source's input (d_b), so it includes the source driving the link
    inversions = 1 + len(design.taper) + design.n_rep + 1
    out_r = "fall" if inversions % 2 else "rise"
    out_f = "rise" if inversions % 2 else "fall"
    e, q = 3.0, 0.25 * ph
    h = 0.5 * vdd
    nl.meas(
        Delay("t_r", "v_out", h, out_r, 1, trig="d_b", trig_val=h, trig_edge="rise"),
        Delay("t_f", "v_out", h, out_f, 1, trig="d_b", trig_val=h, trig_edge="fall"),
        Integ("q_dut", "dut", t1 - e, t1 + 2 * ph - e),
        Integ("q_in", "amm", t1 - e, t1 + ph - e),
        Avg("i_lo", "dut", t1 - min(q, t1 - 20.0), t1 - e),
        Avg("i_hi", "dut", t1 + ph - q, t1 + ph - e),
        Avg("i_hi_a", "dut", t1 + ph - q, t1 + ph - q / 2),
        Avg("i_hi_b", "dut", t1 + ph - q / 2, t1 + ph - e),
        Avg("i_lo_a", "dut", t1 + 2 * ph - q, t1 + 2 * ph - q / 2),
        Avg("i_lo_b", "dut", t1 + 2 * ph - q / 2, t1 + 2 * ph - e),
        Extreme("v_far_max", v, "max", t1, t1 + ph),
    )
    nl.supplies = {"dut": vdd, "amm": vdd}
    from dataclasses import replace as _rep

    return Bench(nl, "full_swing", vdd, T, dict(N=N, t1=t1, phase_ps=ph, sizes=sizes, n_rep=design.n_rep,
                                                 inversions=inversions, est_delay_ps=design.delay_ps,
                                                 neighbor_mode=neighbor_mode,
                                                 quiet_pairs=(("i_hi_a", "i_hi_b"), ("i_lo_a", "i_lo_b"))),
                 rebuild=lambda est: fullswing_bench(t, ch, _rep(design, delay_ps=est), vdd, corner, t_clk_ps,
                                                     neighbor_mode, n_pi, title))


# --------------------------------------------------------------------------------------
# Low-swing driver + PMOS-input StrongARM (clocked every cycle at t_clk)
# --------------------------------------------------------------------------------------

def _sa_core(nl: Netlist, tech: TechSpec, inp: str, ref: str, rail: str, prefix: str = "") -> None:
    d = tech.circuit("strongarm")["devices"]
    L = tech.unit_inv.l_um
    p = prefix
    nl.add(
        Mos(f"Mp_tail{p}", f"tail{p}", "clkb", rail, rail, "p", d["w_tail_um"], L),
        Mos(f"Mp_in_p{p}", f"d_p{p}", inp, f"tail{p}", rail, "p", d["w_in_um"], L),
        Mos(f"Mp_in_n{p}", f"d_n{p}", ref, f"tail{p}", rail, "p", d["w_in_um"], L),
        Mos(f"Mp_cc_p{p}", f"out_p{p}", f"out_n{p}", f"d_p{p}", rail, "p", d["w_ccp_um"], L),
        Mos(f"Mp_cc_n{p}", f"out_n{p}", f"out_p{p}", f"d_n{p}", rail, "p", d["w_ccp_um"], L),
        Mos(f"Mn_cc_p{p}", f"out_p{p}", f"out_n{p}", "0", "0", "n", d["w_ccn_um"], L),
        Mos(f"Mn_cc_n{p}", f"out_n{p}", f"out_p{p}", "0", "0", "n", d["w_ccn_um"], L),
        Mos(f"Mn_pre_dp{p}", f"d_p{p}", "clkb", "0", "0", "n", d["w_pre_um"], L),
        Mos(f"Mn_pre_dn{p}", f"d_n{p}", "clkb", "0", "0", "n", d["w_pre_um"], L),
        Mos(f"Mn_pre_op{p}", f"out_p{p}", "clkb", "0", "0", "n", d["w_pre_um"], L),
        Mos(f"Mn_pre_on{p}", f"out_n{p}", "clkb", "0", "0", "n", d["w_pre_um"], L),
        Cap(f"outp{p}", f"out_p{p}", "0", d["out_load_ff"]),
        Cap(f"outn{p}", f"out_n{p}", "0", d["out_load_ff"]),
    )


def strongarm_bench(tech: Any, ch: Channel, vdd: float, k: float, corner: str = "TT", t_clk_ps: Optional[float] = None,
                    est_channel_ps: float = 100.0, n_pi: int = 6, title: str = "") -> Bench:
    """Low-swing NMOS push-pull TX of size k (unit-NMOS widths, as sized by silicon.links) + StrongARM."""
    t = _tech(tech)
    sa = t.circuit("strongarm")
    T = t_clk_ps or t.timing.t_clk_ps
    v_sw, v_ref = strongarm_swing(t, vdd)
    s_g = strongarm_point(t, ch, vdd, k, 0.5)["s_g"]
    # the data must be held over at least one strobe after the launch edge (which still samples the old value)
    N = max(2, _cycles_for(est_channel_ps, T))
    t1 = 3 * T                               # two strobes on static data before the launch
    ph = N * T
    stop = t1 + 2 * ph + 0.5 * T
    w_tx = k * t.unit_inv.wn_um
    nl = Netlist(title or f"low-swing ({v_sw:.3f} V) + StrongARM: {ch.describe}, Vdd={vdd} V", t, corner,
                 tran_step_ps=1.0, tran_stop_ps=stop)
    nl.notes.append(f"strobe on every clock edge ({T:.1f} ps); data held {N} cycle(s); v_ref = Vsw/2 + "
                    f"{sa['v_offset_mv']:g} mV worst-case offset; TX NMOS {w_tx:.3f} um")
    nl.sub(unit_inverter(t))
    L = t.unit_inv.l_um
    nl.add(VSrc("tx", "vdd_tx", "0", vdd), VSrc("sw", "vdd_sw", "0", v_sw), VSrc("sa", "vdd_sa", "0", vdd),
           VSrc("aux", "vdd_aux", "0", vdd), VSrc("ref", "v_ref", "0", v_ref))
    nl.add(VSrc("data", "d_raw", "0", pulse=Pulse(0.0, vdd, t1 - EDGE_PS / 2, EDGE_PS, EDGE_PS, ph - EDGE_PS, 2 * ph)))
    nl.add(_inv("s1", "d_raw", "d_b", "vdd_aux", 1.0),
           _inv("gdn", "d_b", "tx_up", "vdd_tx", s_g),          # tx_up = data
           _inv("gup", "d_raw", "tx_dn", "vdd_tx", s_g))         # tx_dn = !data
    nl.add(Mos("Mn_wup", "w0", "tx_up", "vdd_sw", "0", "n", w_tx, L),
           Mos("Mn_wdn", "w0", "tx_dn", "0", "0", "n", w_tx, L))
    rx, _ = rc_ladder(nl, ch, "w0", "w_", n_pi)
    # SA strobe: clk_raw rises on every clock edge; clkb = !clk_raw is low (evaluate) for the first half-cycle.
    nl.add(VSrc("clk", "clk_raw", "0", pulse=Pulse(0.0, vdd, T - EDGE_PS / 2, EDGE_PS, EDGE_PS, 0.5 * T - EDGE_PS, T)),
           _inv("cbuf", "clk_raw", "clkb", "vdd_sa", sa["devices"]["clk_buf_mult"]))
    _sa_core(nl, t, rx, "v_ref", "vdd_sa")
    h = 0.5 * vdd
    e, q = 3.0, 0.25 * ph
    nl.meas(
        Delay("t_ch", rx, v_ref, "rise", 1, trig="d_raw", trig_val=h, trig_edge="rise"),   # from the source input
        Delay("t_outn", "out_n", h, "rise", 1, trig_at_ps=0.0),
        Delay("t_cbuf", "clkb", h, "fall", 1, trig="clk_raw", trig_val=h, trig_edge="rise"),
        Integ("q_sa_static", "sa", t1 - T, t1),
        Integ("q_sa", "sa", t1, t1 + 2 * ph),
        Integ("q_sw", "sw", t1 - e, t1 + 2 * ph - e),
        Integ("q_tx", "tx", t1 - e, t1 + 2 * ph - e),
        Avg("i_sw_lo", "sw", t1 - min(q, T), t1 - e),
        Avg("i_sw_hi", "sw", t1 + ph - q, t1 + ph - e),
        Avg("i_sw_hi_a", "sw", t1 + ph - q, t1 + ph - q / 2),
        Avg("i_sw_hi_b", "sw", t1 + ph - q / 2, t1 + ph - e),
        Avg("i_tx_lo", "tx", t1 - min(q, T), t1 - e),
        Avg("i_tx_hi", "tx", t1 + ph - q, t1 + ph - e),
        Extreme("v_rx_max", rx, "max", t1, t1 + ph),
    )
    nl.supplies = {"tx": vdd, "sw": vdd, "sa": vdd}     # Vsw charge is paid at Vdd through an LDO
    return Bench(nl, "strongarm", vdd, T, dict(N=N, t1=t1, phase_ps=ph, v_swing=v_sw, v_ref=v_ref, k=k, edge_ps=EDGE_PS,
                                                quiet_pairs=(("i_sw_hi_a", "i_sw_hi_b"),)),
                 rebuild=lambda est: strongarm_bench(t, ch, vdd, k, corner, t_clk_ps, est, n_pi, title))


# --------------------------------------------------------------------------------------
# Hiraki95-style switched-capacitor driver + clocked comparator
# --------------------------------------------------------------------------------------

def hiraki95_bench(tech: Any, ch: Channel, vdd: float, corner: str = "TT", t_clk_ps: Optional[float] = None,
                   n_cs: Optional[int] = None, est_delay_ps: float = 200.0, n_pi: int = 6) -> Bench:
    """One bit per N clock cycles: charge (30%), drive (50%), reset (20%) of the bit period.
    The comparator strobes on the clock edge closest to 3/4 of the bit period; channel time and
    resolve time are measured by crossings."""
    t = _tech(tech)
    hk = t.circuit("hiraki95_cs")
    f = hk["sizing"]
    n = int(n_cs or hk["n_cs"])
    T = t_clk_ps or t.timing.t_clk_ps
    N = max(2, _cycles_for(est_delay_ps, T))
    Tb = N * T
    c_w = ch.c_total_ff
    c_p = max(f["c_p_min_ff"], f["c_p_over_cwire"] * c_w)
    sw = max(1.0, min(f["sw_max"], (c_p / f["sw_ref_ff"]) ** f["sw_exp"]))
    buf = max(1.0, 0.5 * sw)
    v_sw = vdd / (n + 1.0)
    v_ref = 0.5 * v_sw
    v_need = v_ref
    t0 = T
    fr = hk["phases"]
    chg, drv, rst = (t0, fr["chg"] * Tb), (t0 + fr["chg"] * Tb, fr["drv"] * Tb), (t0 + (fr["chg"] + fr["drv"]) * Tb, fr["rst"] * Tb)
    # strobe on the last clock edge inside the drive phase that still leaves a quarter cycle to resolve
    k_strobe = int(math.floor(((fr["chg"] + fr["drv"]) * Tb - 0.25 * T) / T))
    if k_strobe * T <= fr["chg"] * Tb:
        k_strobe = int(math.ceil(fr["chg"] * Tb / T + 1e-9))
    strobe = t0 + k_strobe * T
    stop = t0 + 2 * Tb + 20.0
    L = t.unit_inv.l_um
    nl = Netlist(f"switched-cap ({n} pump caps) + comparator: {ch.describe}, Vdd={vdd} V", t, corner, tran_step_ps=2.0, tran_stop_ps=stop)
    nl.notes.append(f"bit period {N} x {T:.1f} ps; comparator strobe at clock edge {k_strobe} of each bit")
    nl.sub(unit_inverter(t))
    nl.sub(transmission_gate(t))
    nl.add(VSrc("drv", "vdd_drv", "0", vdd), VSrc("rx", "vdd_rx", "0", vdd), VSrc("aux", "vdd_aux", "0", vdd),
           VSrc("ref", "v_ref", "0", v_ref))

    def phase(name, start, width):
        nl.add(VSrc(name, f"{name}_raw", "0", pulse=Pulse(0.0, vdd, start, 10.0, 10.0, width - 20.0, Tb)),
               _inv(f"{name}b", f"{name}_raw", f"{name}_b", "vdd_drv", buf),
               _inv(f"{name}d", f"{name}_b", name, "vdd_drv", buf))

    phase("phi_chg", *chg)
    phase("phi_drv", *drv)
    phase("phi_rst", *rst)
    for i in range(n):
        top, bot = f"cp_top_{i}", f"cp_bot_{i}"
        nl.add(Cap(f"p{i}", top, bot, c_p),
               Mos(f"Mn_pbot_{i}", bot, "phi_drv", "0", "0", "n", 2 * sw * t.unit_inv.wn_um, L),
               Inst(f"tgd{i}", (top, "w0", "phi_drv", "phi_drv_b", "vdd_drv", "0"), "tg_sw", (("mult", round(sw, 3)),)))
    nl.add(Mos("Mp_stop", "cp_top_0", "phi_chg_b", "vdd_drv", "vdd_drv", "p", 1.5 * sw * t.unit_inv.wp_um, L))
    for i in range(n - 1):
        nl.add(Inst(f"tgs{i}", (f"cp_bot_{i}", f"cp_top_{i + 1}", "phi_chg", "phi_chg_b", "vdd_drv", "0"), "tg_sw",
                    (("mult", round(sw, 3)),)))
    nl.add(Mos("Mn_sbot", f"cp_bot_{n - 1}", "phi_chg", "0", "0", "n", 2 * sw * t.unit_inv.wn_um, L),
           Mos("Mn_wrst", "w0", "phi_rst", "0", "0", "n", max(1.0, sw) * 2.8 * t.unit_inv.wn_um, L))
    rx, _ = rc_ladder(nl, ch, "w0", "w_", n_pi)
    nl.add(VSrc("clk", "clk_raw", "0", pulse=Pulse(0.0, vdd, strobe - EDGE_PS / 2, EDGE_PS, EDGE_PS, 0.5 * T - EDGE_PS, Tb)),
           _inv("cbuf", "clk_raw", "clkb", "vdd_rx", 3.0))
    _sa_core(nl, t, rx, "v_ref", "vdd_rx")
    h = 0.5 * vdd
    # Second bit (steady state): integrate one full bit period.
    nl.meas(
        Delay("t_ch", rx, v_need, "rise", 2, trig="phi_drv", trig_val=h, trig_edge="rise", trig_n=2),
        Delay("t_res", "out_n", h, "rise", 2, trig="clkb", trig_val=h, trig_edge="fall", trig_n=2),
        Extreme("v_rx_max", rx, "max", t0 + Tb + fr["chg"] * Tb, t0 + Tb + (fr["chg"] + fr["drv"]) * Tb),
        Integ("q_drv", "drv", t0 + Tb - 5.0, t0 + 2 * Tb - 5.0),
        Integ("q_rx", "rx", t0 + Tb - 5.0, t0 + 2 * Tb - 5.0),
    )
    nl.supplies = {"drv": vdd, "rx": vdd}
    return Bench(nl, "hiraki95_cs", vdd, T, dict(N=N, bit_ps=Tb, strobe_offset_ps=strobe - drv[0], v_swing=v_sw))


# --------------------------------------------------------------------------------------
# Zhang98-style dual-rail pseudo-differential link with skewed-keeper receiver (unclocked)
# --------------------------------------------------------------------------------------

def zhang98_bench(tech: Any, ch: Channel, vdd: float, corner: str = "TT", t_clk_ps: Optional[float] = None,
                  v_swing: Optional[float] = None, est_delay_ps: float = 200.0, n_pi: int = 6,
                  load_ff: Optional[float] = None) -> Bench:
    """`v_swing` is in volts (default: tech zhang98_pd.v_swing_frac * vdd). `load_ff` is what the receiver's
    output buffer drives (default: the tech's link receiver load, full_swing.rx_load_ff)."""
    t = _tech(tech)
    c_load = t.circuit("full_swing")["rx_load_ff"] if load_ff is None else float(load_ff)
    zh = t.circuit("zhang98_pd")
    f = zh["sizing"]
    T = t_clk_ps or t.timing.t_clk_ps
    v_sw = v_swing if v_swing is not None else zh["v_swing_frac"] * vdd
    c_w = ch.c_total_ff
    w_drv = max(f["drv_w_min_um"], min(f["drv_w_max_um"], f["drv_w_min_um"] + c_w * f["drv_w_um_per_ff"]))
    N = _cycles_for(est_delay_ps, T)
    ph = N * T
    t1 = 2 * T
    stop = t1 + 4 * ph + 20.0
    L = t.unit_inv.l_um
    nl = Netlist(f"dual-rail reduced-swing ({v_sw:.3f} V) pseudo-differential: {ch.describe}, Vdd={vdd} V", t, corner,
                 tran_step_ps=2.0, tran_stop_ps=stop)
    nl.notes.append(f"data held {N} cycle(s) of {T:.1f} ps; second 0->1->0 cycle measured")
    nl.sub(unit_inverter(t))
    nl.add(VSrc("rx", "vdd_rx", "0", vdd), VSrc("sw", "vdd_sw", "0", v_sw), VSrc("tx", "vdd_tx", "0", vdd),
           VSrc("aux", "vdd_aux", "0", vdd))
    nl.add(VSrc("data", "d_raw", "0", pulse=Pulse(0.0, vdd, t1 - EDGE_PS / 2, EDGE_PS, EDGE_PS, ph - EDGE_PS, 2 * ph)))
    s_g = max(1.0, (w_drv / (t.unit_inv.wn_um + t.unit_inv.wp_um)) / optimal_stage_effort(t.units.gamma))
    nl.add(_inv("s1", "d_raw", "d_b0", "vdd_aux", 1.0),
           _inv("gb", "d_b0", "din_t", "vdd_tx", s_g), _inv("gt", "d_raw", "din_b", "vdd_tx", s_g))
    nl.add(Mos("Mn_p_up", "wp0", "din_t", "vdd_sw", "0", "n", w_drv, L),
           Mos("Mn_p_dn", "wp0", "din_b", "0", "0", "n", w_drv, L),
           Mos("Mn_n_up", "wn0", "din_b", "vdd_sw", "0", "n", w_drv, L),
           Mos("Mn_n_dn", "wn0", "din_t", "0", "0", "n", w_drv, L))
    rp, _ = rc_ladder(nl, ch, "wp0", "wp_", n_pi)
    rn, _ = rc_ladder(nl, ch, "wn0", "wn_", n_pi)
    d = zh["devices"]
    nl.add(Mos("Mn_rx_p", "out_b", rp, "0", "0", "n", d["w_rx_um"], L),
           Mos("Mn_rx_n", "out_t", rn, "0", "0", "n", d["w_rx_um"], L),
           Mos("Mp_keep_p", "out_b", "out_t", "vdd_rx", "vdd_rx", "p", d["w_keep_um"], d["l_keep_um"]),
           Mos("Mp_keep_n", "out_t", "out_b", "vdd_rx", "vdd_rx", "p", d["w_keep_um"], d["l_keep_um"]),
           _inv("rxbuf", "out_b", "v_out", "vdd_rx", 1.0), Cap("load", "v_out", "0", c_load))
    h = 0.5 * vdd
    c2 = t1 + 2 * ph
    nl.meas(
        Delay("t_r", "v_out", h, "rise", 2, trig="din_t", trig_val=h, trig_edge="rise", trig_n=2),
        Delay("t_f", "v_out", h, "fall", 2, trig="din_t", trig_val=h, trig_edge="fall", trig_n=2),
        Integ("q_rx", "rx", c2 - 3.0, c2 + 2 * ph - 3.0),
        Integ("q_sw", "sw", c2 - 3.0, c2 + 2 * ph - 3.0),
        Integ("q_tx", "tx", c2 - 3.0, c2 + 2 * ph - 3.0),
        Avg("i_rx_lo", "rx", c2 - 0.25 * ph, c2 - 3.0), Avg("i_rx_hi", "rx", c2 + ph - 0.25 * ph, c2 + ph - 3.0),
        Avg("i_sw_lo", "sw", c2 - 0.25 * ph, c2 - 3.0), Avg("i_sw_hi", "sw", c2 + ph - 0.25 * ph, c2 + ph - 3.0),
        Avg("i_tx_lo", "tx", c2 - 0.25 * ph, c2 - 3.0), Avg("i_tx_hi", "tx", c2 + ph - 0.25 * ph, c2 + ph - 3.0),
    )
    nl.supplies = {"rx": vdd, "sw": vdd, "tx": vdd}
    return Bench(nl, "zhang98_pd", vdd, T, dict(N=N, phase_ps=ph, v_swing=v_sw, w_drv_um=w_drv, load_ff=c_load),
                 rebuild=lambda est: zhang98_bench(t, ch, vdd, corner, t_clk_ps, v_swing, est, n_pi, c_load))


# --------------------------------------------------------------------------------------
# Domino receiver noise bench (coupling-induced droop)
# --------------------------------------------------------------------------------------

def domino_bench(tech: Any, ch_quiet: Channel, vdd: float, keeper_ratio: float = 0.15,
                 coupling_aggressors_opp: bool = True, corner: str = "TT", t_clk_ps: Optional[float] = None,
                 inject_dyn_coupling_ff: Optional[float] = None, n_pi: int = 6) -> Bench:
    """Domino receiver on a channel whose victim driver holds 0 while (optionally) an aggressor
    line switches against it. Measures the dynamic-node droop and the output glitch.

    `inject_dyn_coupling_ff` (default None = off) adds an explicit capacitor from the dynamic node
    to an ideal full-swing aggressor. The effective coupling depends on the selected channel. For example, a 2.4 fF load itself produced most of the reported droop (check A1); it is now an opt-in what-if.
    """
    t = _tech(tech)
    T = t_clk_ps or t.timing.t_clk_ps
    L = t.unit_inv.l_um
    c_tot = ch_quiet.c_gnd_ff + ch_quiet.c_coup_ff
    tx_mult = max(1.0, c_tot / (optimal_stage_effort(t.units.gamma) * t.units.c_in_ff))   # driver at stage effort rho
    agg_mult = tx_mult                                                                    # identical aggressor driver
    tau = (t.units.r_unit_ohm / tx_mult + ch_quiet.r_total_ohm) * c_tot * 1e-3
    N = _cycles_for(tau, T)
    t_pre = T                                 # precharge phase: first clock high phase
    t_eval_start = t_pre + 0.5 * N * T if N > 1 else t_pre + 0.5 * T
    t_eval = N * T
    t_agg = t_eval_start + 0.1 * T
    stop = t_eval_start + t_eval + 20.0
    nl = Netlist(f"Domino receiver coupling noise: {ch_quiet.describe}, Vdd={vdd} V, keeper={keeper_ratio}", t, corner,
                 tran_step_ps=1.0, tran_stop_ps=stop)
    nl.notes.append("victim driver holds 0; aggressor switches 0->Vdd at eval start" if coupling_aggressors_opp
                    else "victim driver holds 0; neighbours quiet")
    if inject_dyn_coupling_ff:
        nl.notes.append(f"WHAT-IF: {inject_dyn_coupling_ff:g} fF injected from the dynamic node to an ideal aggressor")
    nl.sub(unit_inverter(t))
    u = t.unit_inv
    dd0 = t.circuit("domino")["devices"]
    nl.sub(Subckt("inv_hiskew", ("in", "out", "vdd", "vss"), (
        Mos("Mp", "out", "in", "vdd", "vdd", "p", dd0["hiskew_wp_um"], u.l_um, mult_param=True),
        Mos("Mn", "out", "in", "vss", "vss", "n", dd0["hiskew_wn_um"], u.l_um, mult_param=True)), (("mult", 1.0),)))
    nl.add(VSrc("dom", "vdd_dom", "0", vdd), VSrc("aux", "vdd_aux", "0", vdd), VSrc("tx_in", "tx_in", "0", vdd))
    # phi low = precharge, high = evaluate
    nl.add(VSrc("phi", "phi_raw", "0", pulse=Pulse(0.0, vdd, t_eval_start - 6.0, 12.0, 12.0, t_eval, 4 * stop)),
           _inv("phib", "phi_raw", "phi_b", "vdd_dom", 1.0), _inv("phid", "phi_b", "phi", "vdd_dom", 2.0))
    nl.add(_inv("vtx", "tx_in", "v0", "vdd_dom", tx_mult))
    agg = coupling_aggressors_opp
    if agg:
        nl.add(VSrc("agg", "a_raw", "0", pulse=Pulse(0.0, vdd, t_agg, 12.0, 12.0, t_eval, 4 * stop)),
               _inv("apre", "a_raw", "a_b", "vdd_aux", 2.0), _inv("atx", "a_b", "a0", "vdd_aux", agg_mult))
    rx, _ = rc_ladder(nl, ch_quiet, "v0", "w_", n_pi, "a0" if agg else None)
    dd = t.circuit("domino")["devices"]
    w_eval = dd["w_eval_um"]
    w_keep = keeper_ratio * w_eval
    nl.add(Mos("Mp_pre", "dyn", "phi", "vdd_dom", "vdd_dom", "p", dd["w_pre_um"], u.l_um),
           Mos("Mn_eval", "dyn", rx, "foot", "0", "n", w_eval, u.l_um),
           Mos("Mn_foot", "foot", "phi", "0", "0", "n", w_eval, u.l_um),
           Inst("z", ("dyn", "z_out", "vdd_dom", "0"), "inv_hiskew", (("mult", 1.0),)),
           Mos("Mp_keep", "dyn", "z_out", "vdd_dom", "vdd_dom", "p", w_keep, u.l_um),
           Cap("load", "z_out", "0", t.circuit("full_swing")["rx_load_ff"]))
    if inject_dyn_coupling_ff:
        nl.add(VSrc("dyn_agg", "dyn_agg", "0", pulse=Pulse(vdd, 0.0, t_agg, 12.0, 12.0, t_eval, 4 * stop)),
               Cap("dyn_inj", "dyn", "dyn_agg", inject_dyn_coupling_ff))
    w0, w1 = t_eval_start, t_eval_start + t_eval
    nl.meas(Extreme("v_rx_glitch_max", rx, "max", w0, w1), Extreme("v_dyn_min", "dyn", "min", w0, w1),
            Extreme("v_out_glitch_max", "z_out", "max", w0, w1),
            Integ("q_dom", "dom", t_pre, w1))
    nl.supplies = {"dom": vdd}
    return Bench(nl, "domino", vdd, T, dict(N=N, eval_ps=t_eval, tx_mult=tx_mult))


# --------------------------------------------------------------------------------------
# Sequential capture cells (flip-flops / latches / SA flop) at a clock from the timing spec
# --------------------------------------------------------------------------------------

def _seq_subckts(t: TechSpec) -> List[Subckt]:
    u = t.unit_inv
    L = u.l_um

    def M(name, d, g, s, b, pol, w):
        return Mos(name, d, g, s, b, pol, w, L)

    wk_p, wk_n, wtg_n, wtg_p = 1.33 * u.wn_um, u.wn_um, 1.33 * u.wn_um, u.wp_um
    tg_ff = Subckt("tg_ff_cell", ("d", "clk_ext", "q", "vdd", "vss"), (
        _inv("clk1", "clk_ext", "clkb", "vdd", 1.0), _inv("clk2", "clkb", "clk_i", "vdd", 1.0),
        M("Mn_tg1", "d", "clkb", "m_in", "vss", "n", wtg_n), M("Mp_tg1", "d", "clk_i", "m_in", "vdd", "p", wtg_p),
        _inv("m_fwd", "m_in", "mb", "vdd", 1.0),
        M("Mp_k1a", "mk_p", "mb", "vdd", "vdd", "p", wk_p), M("Mp_k1b", "m_in", "clkb", "mk_p", "vdd", "p", wk_p),
        M("Mn_k1a", "m_in", "clk_i", "mk_n", "vss", "n", wk_n), M("Mn_k1b", "mk_n", "mb", "vss", "vss", "n", wk_n),
        M("Mn_tg2", "mb", "clk_i", "s_in", "vss", "n", wtg_n), M("Mp_tg2", "mb", "clkb", "s_in", "vdd", "p", wtg_p),
        _inv("s_fwd", "s_in", "q", "vdd", 2.0),
        M("Mp_k2a", "sk_p", "q", "vdd", "vdd", "p", wk_p), M("Mp_k2b", "s_in", "clk_i", "sk_p", "vdd", "p", wk_p),
        M("Mn_k2a", "s_in", "clkb", "sk_n", "vss", "n", wk_n), M("Mn_k2b", "sk_n", "q", "vss", "vss", "n", wk_n),
    ))
    tspc = Subckt("tspc_ff_cell", ("d", "clk_b_ext", "q", "vdd", "vss"), (
        _inv("clk", "clk_b_ext", "clk_i", "vdd", 0.75),
        M("Mp1", "n1", "d", "vdd", "vdd", "p", wk_p), M("Mp2", "x", "clk_i", "n1", "vdd", "p", wk_p),
        M("Mn1", "x", "d", "vss", "vss", "n", wk_n), M("Mp3", "y", "clk_i", "vdd", "vdd", "p", 1.67 * u.wn_um),
        M("Mn2", "y", "x", "n2", "vss", "n", wtg_n), M("Mn3", "n2", "clk_i", "vss", "vss", "n", wtg_n),
        M("Mp4", "qb", "y", "vdd", "vdd", "p", 1.67 * u.wn_um), M("Mn4", "qb", "clk_i", "n3", "vss", "n", wtg_n),
        M("Mn5", "n3", "y", "vss", "vss", "n", wtg_n), _inv("out", "qb", "q", "vdd", 2.0),
    ))
    nand2 = Subckt("nand2_seq", ("a", "b", "y", "vdd", "vss"), (
        Mos("Mp1", "y", "a", "vdd", "vdd", "p", u.wp_um, L, True), Mos("Mp2", "y", "b", "vdd", "vdd", "p", u.wp_um, L, True),
        Mos("Mn1", "y", "a", "n1", "vss", "n", 2 * u.wn_um, L, True), Mos("Mn2", "n1", "b", "vss", "vss", "n", 2 * u.wn_um, L, True),
    ), (("mult", 1.0),))
    nor2 = Subckt("nor2_seq", ("a", "b", "y", "vdd", "vss"), (
        Mos("Mp1", "n1", "a", "vdd", "vdd", "p", 1.5 * u.wp_um, L, True), Mos("Mp2", "y", "b", "n1", "vdd", "p", 1.5 * u.wp_um, L, True),
        Mos("Mn1", "y", "a", "vss", "vss", "n", 1.33 * u.wn_um, L, True), Mos("Mn2", "y", "b", "vss", "vss", "n", 1.33 * u.wn_um, L, True),
    ), (("mult", 1.0),))
    tg_latch = Subckt("tg_latch_cell", ("d", "pulse", "pulseb", "q", "vdd", "vss"), (
        M("Mn_tg", "d", "pulse", "lat_n", "vss", "n", wtg_n), M("Mp_tg", "d", "pulseb", "lat_n", "vdd", "p", wtg_p),
        _inv("fwd", "lat_n", "lat_b", "vdd", 1.0), _inv("out", "lat_b", "q", "vdd", 2.0),
        M("Mp_ka", "lk_p", "lat_b", "vdd", "vdd", "p", wk_p), M("Mp_kb", "lat_n", "pulse", "lk_p", "vdd", "p", wk_p),
        M("Mn_ka", "lat_n", "pulseb", "lk_n", "vss", "n", wk_n), M("Mn_kb", "lk_n", "lat_b", "vss", "vss", "n", wk_n),
    ))
    d = t.circuit("strongarm")["devices"]
    saff = Subckt("saff_rx_cell", ("in_p", "v_ref", "clk_ext", "q", "vdd", "vss"), (
        _inv("clk_b", "clk_ext", "clkb", "vdd", 2.0),
        M("Mp_tail", "tail", "clkb", "vdd", "vdd", "p", 0.75 * d["w_tail_um"]),
        M("Mp_inp", "d_p", "in_p", "tail", "vdd", "p", 0.8 * d["w_in_um"]),
        M("Mp_inn", "d_n", "v_ref", "tail", "vdd", "p", 0.8 * d["w_in_um"]),
        M("Mp_ccp", "out_p", "out_n", "d_p", "vdd", "p", 0.83 * d["w_ccp_um"]),
        M("Mp_ccn", "out_n", "out_p", "d_n", "vdd", "p", 0.83 * d["w_ccp_um"]),
        M("Mn_ccp", "out_p", "out_n", "vss", "vss", "n", 0.875 * d["w_ccn_um"]),
        M("Mn_ccn", "out_n", "out_p", "vss", "vss", "n", 0.875 * d["w_ccn_um"]),
        M("Mn_pdp", "d_p", "clkb", "vss", "vss", "n", 0.75 * d["w_pre_um"]),
        M("Mn_pdn", "d_n", "clkb", "vss", "vss", "n", 0.75 * d["w_pre_um"]),
        M("Mn_pop", "out_p", "clkb", "vss", "vss", "n", 0.75 * d["w_pre_um"]),
        M("Mn_pon", "out_n", "clkb", "vss", "vss", "n", 0.75 * d["w_pre_um"]),
        Inst("nor_qb", ("out_n", "q_int", "qb_int", "vdd", "vss"), "nor2_seq"),
        Inst("nor_q", ("out_p", "qb_int", "q_int", "vdd", "vss"), "nor2_seq"),
        _inv("out_buf", "qb_int", "q", "vdd", 2.0),
    ))
    return [tg_ff, tspc, nand2, nor2, tg_latch, saff]


def seq_capture_bench(tech: Any, topo: SeqCaptureTopo, vdd: float = 1.0, lane_sharing: int = 1, load_ff: float = 2.0,
                      corner: str = "TT", t_clk_ps: Optional[float] = None) -> Bench:
    """Four matched rails over a clock from the timing spec: `act` (D toggles 0->1->0 one cycle each),
    `id0` (D=0), `id1` (D=1), and `leak` (clock and D held: static leakage only)."""
    t = _tech(tech)
    T = t_clk_ps or t.timing.t_clk_ps
    n_lanes = max(1, int(lane_sharing)) if topo == "pulsed_latch" else 1
    sa = topo == "saff_rx"
    v_sa_in = t.circuit("strongarm")["v_swing_frac"] * vdd if sa else vdd
    v_sa_ref = 0.5 * v_sa_in
    nl = Netlist(f"sequential capture {topo} at {1000.0 / T:.3g} GHz, Vdd={vdd} V, lanes={n_lanes}", t, corner, tran_step_ps=1.0, tran_stop_ps=0.0)
    nl.sub(unit_inverter(t))
    for s in _seq_subckts(t):
        nl.sub(s)
    bff = t.circuit("boundary_ff")
    lib_ff = bff if (topo == "tg_ff" and bff.get("cell")) else None
    if lib_ff:
        nl.includes.append(lib_ff["cell_netlist"])
        nl.notes.append(f"flop = library cell {lib_ff['cell']} from {lib_ff['cell_netlist'].split('/')[-1]}")
    # clock edges (clk_in rising) at k*T for k = 1, 2, 3, 4
    nl.add(VSrc("act", "vdd_act", "0", vdd), VSrc("id0", "vdd_id0", "0", vdd), VSrc("id1", "vdd_id1", "0", vdd),
           VSrc("leak", "vdd_leak", "0", vdd), VSrc("aux", "vdd_aux", "0", vdd), VSrc("ref", "v_ref_node", "0", v_sa_ref))
    nl.add(VSrc("clk", "clk_raw", "0", pulse=Pulse(0.0, vdd, T - 40.0, 12.0, 12.0, 0.5 * T - 12.0, T)),
           _inv("csh1", "clk_raw", "clk_shb", "vdd_aux", 2.0), _inv("csh2", "clk_shb", "clk_in", "vdd_aux", 4.0),
           VSrc("clk_hold", "clk_held", "0", 0.0))
    # D: 0 until mid-cycle 1, 1 for one cycle (captured at edge 2), 0 again (captured at edge 3)
    nl.add(VSrc("d", "d_raw", "0", pulse=Pulse(0.0, v_sa_in, 1.5 * T, 15.0, 15.0, T - 15.0, 100 * T)))
    if sa:
        nl.add(Res("dpass", "d_raw", "d_act", 1.0))
    else:
        nl.add(_inv("dd1", "d_raw", "d_b", "vdd_aux", n_lanes), _inv("dd2", "d_b", "d_act", "vdd_aux", n_lanes))
    nl.add(VSrc("d0", "d_0", "0", 0.0), VSrc("d1", "d_1", "0", v_sa_in))
    rails = (("act", "d_act"), ("id0", "d_0"), ("id1", "d_1")) + ((("leak", "d_0"),) if topo != "tspc_ff" else ())
    for rail, dn in rails:
        v = f"vdd_{rail}"
        q = "q_act" if rail == "act" else f"q_{rail}"
        clk = "clk_held" if rail == "leak" else ("clk_shb" if topo == "tspc_ff" else "clk_in")
        if rail == "id0":
            # 0 V ammeter on the clock pin: the clock tree's charge into this cell's clock input is the cell's cost too
            nl.add(VSrc("camm", clk, f"{clk}_pin", 0.0))
            clk = f"{clk}_pin"
        if topo == "tg_ff" and lib_ff:
            # the tech's library flop (e.g. NanGate45 DFF_X1) from its cell netlist; QN left open
            ports = {pn: f"{rail}_{pn.lower()}" for pn in lib_ff["ports"]}
            ports.update({lib_ff["pin_d"]: dn, lib_ff["pin_clk"]: clk, lib_ff["pin_q"]: q, lib_ff["pin_vdd"]: v,
                          lib_ff["pin_vss"]: "0"})
            nl.add(Inst(f"dut_{rail}", tuple(ports[pn] for pn in lib_ff["ports"]), lib_ff["cell"]),
                   Cap(f"l_{rail}", q, "0", load_ff))
        elif topo == "tg_ff":
            nl.add(Inst(f"dut_{rail}", (dn, clk, q, v, "0"), "tg_ff_cell"), Cap(f"l_{rail}", q, "0", load_ff))
        elif topo == "tspc_ff":
            nl.add(Inst(f"dut_{rail}", (dn, clk, q, v, "0"), "tspc_ff_cell"), Cap(f"l_{rail}", q, "0", load_ff))
        elif topo == "saff_rx":
            nl.add(Inst(f"dut_{rail}", (dn, "v_ref_node", clk, q, v, "0"), "saff_rx_cell"), Cap(f"l_{rail}", q, "0", load_ff))
        elif topo == "pulsed_latch":
            pm_out = max(1.0, 0.35 * n_lanes)
            pm_mid = max(1.0, pm_out ** 0.5)
            r = rail
            nl.add(_inv(f"pg{r}c1", clk, f"{r}_clkb", v, 0.8), _inv(f"pg{r}c2", f"{r}_clkb", f"{r}_ci", v, 1.2))
            prev = f"{r}_ci"
            for k in range(1, 6):
                nl.add(_inv(f"pg{r}d{k}", prev, f"{r}_d{k}", v, 0.5))
                prev = f"{r}_d{k}"
            nl.add(Inst(f"pg{r}nd", (f"{r}_ci", f"{r}_d5", f"{r}_pbr", v, "0"), "nand2_seq"),
                   _inv(f"pg{r}p", f"{r}_pbr", f"{r}_p", v, pm_out), _inv(f"pg{r}pm", f"{r}_pbr", f"{r}_pm", v, pm_mid),
                   _inv(f"pg{r}pb", f"{r}_pm", f"{r}_pb", v, pm_out))
            for i in range(n_lanes):
                qn = q if i == 0 else f"{q}_{i}"
                nl.add(Inst(f"lat{r}{i}", (dn, f"{r}_p", f"{r}_pb", qn, v, "0"), "tg_latch_cell"),
                       Cap(f"l{r}{i}", qn, "0", load_ff))
        else:
            raise ValueError(f"unsupported sequential capture topology {topo!r}")
    h = 0.5 * vdd
    nl.tran_stop_ps = 4.6 * T
    w0, w1 = 1.5 * T - 20.0, 3.5 * T - 20.0              # two full clock cycles containing edges 2 and 3
    nl.meas(
        Delay("t_cq", "q_act", h, "rise", 1, trig="clk_in", trig_val=h, trig_edge="rise", trig_n=2,
              targ_td_ps=1.9 * T),
        Extreme("q_hi", "q_act", "max", 2.0 * T + 100.0, 3.0 * T - 20.0),
        Extreme("q_lo", "q_act", "min", 3.5 * T, 4.5 * T),
        Integ("q_act2", "act", w0, w1), Integ("q_id02", "id0", w0, w1), Integ("q_id12", "id1", w0, w1),
    )
    if topo != "tspc_ff":     # a dynamic flop has floating nodes with its clock stopped: no static state
        nl.meas(Avg("i_leak", "leak", w0, w1))
    # charge into the clock pin around the clock's rising edge (~2 T) and falling edge (~2.5 T); the edge on which
    # the pin is charged (positive) is the one the clock driver pays for
    nl.meas(Integ("q_pin_a", "camm", 1.75 * T, 2.25 * T), Integ("q_pin_b", "camm", 2.25 * T, 2.75 * T))
    if topo == "tg_ff":
        # setup ~ D -> master-latch node delay while the master is transparent (D rises at 1.5 T, clock low)
        node, edge = (lib_ff["master_node"], lib_ff["master_edge"]) if lib_ff else ("mb", "fall")
        nl.meas(Delay("t_d_mb", f"xdut_act.{node}", h, edge, 1, trig="d_act", trig_val=h, trig_edge="rise"))
    nl.supplies = {"act": vdd, "id0": vdd, "id1": vdd}
    return Bench(nl, "seq", vdd, T, dict(n_lanes=n_lanes, window_ps=w1 - w0, topo=topo))


def d_pin_bench(tech: Any, vdd: float, corner: str = "TT") -> Bench:
    """Input capacitance of the tech's capture flop at its D pin (the load a link's receiver drives).

    Two copies of the flop (the library cell of `boundary_ff`, else the tg_ff cell), one with its clock held low
    (master latch transparent: D sees the latch) and one held high (master opaque), have their D pins driven from
    one unit-inverter pair through 0 V ammeters. C_D = charge into the pin over a rising D edge / Vdd for each;
    silicon.calibrate uses their mean (data reaches the capture flop at any point of the clock cycle)."""
    t = _tech(tech)
    hold = 400.0                                 # ps after the edge: internal latch nodes settle well before
    t0 = 100.0
    nl = Netlist(f"capture-flop D-pin capacitance, Vdd={vdd} V", t, corner, tran_step_ps=0.5, tran_stop_ps=t0 + hold)
    nl.sub(unit_inverter(t))
    for sc in _seq_subckts(t):
        nl.sub(sc)
    bff = t.circuit("boundary_ff")
    lib_ff = bff if bff.get("cell") else None
    if lib_ff:
        nl.includes.append(lib_ff["cell_netlist"])
    nl.add(VSrc("dut", "vdd_dut", "0", vdd), VSrc("aux", "vdd_aux", "0", vdd),
           VSrc("ck0", "ck_lo", "0", 0.0), VSrc("ck1", "ck_hi", "0", vdd),
           VSrc("d", "d_raw", "0", pulse=Pulse(0.0, vdd, t0, EDGE_PS, EDGE_PS, 2 * hold, 4 * hold)),
           _inv("dd1", "d_raw", "d_b", "vdd_aux", 1.0), _inv("dd2", "d_b", "d_src", "vdd_aux", 1.0))
    for tag, ck in (("0", "ck_lo"), ("1", "ck_hi")):
        nl.add(VSrc(f"am{tag}", "d_src", f"d_pin{tag}", 0.0))
        if lib_ff:
            ports = {pn: f"f{tag}_{pn.lower()}" for pn in lib_ff["ports"]}
            ports.update({lib_ff["pin_d"]: f"d_pin{tag}", lib_ff["pin_clk"]: ck, lib_ff["pin_vdd"]: "vdd_dut",
                          lib_ff["pin_vss"]: "0"})
            nl.add(Inst(f"ff{tag}", tuple(ports[pn] for pn in lib_ff["ports"]), lib_ff["cell"]))
        else:
            nl.add(Inst(f"ff{tag}", (f"d_pin{tag}", ck, f"q{tag}", "vdd_dut", "0"), "tg_ff_cell"))
    nl.meas(Integ("q_d0", "am0", t0 - 5.0, t0 + hold - 5.0), Integ("q_d1", "am1", t0 - 5.0, t0 + hold - 5.0))
    nl.supplies = {"dut": vdd}
    return Bench(nl, "d_pin", vdd, hold, dict(t0=t0, hold_ps=hold))


# --------------------------------------------------------------------------------------
# Unit-inverter calibration benches (FO4, input capacitance, leakage)
# --------------------------------------------------------------------------------------

def fo4_bench(tech: Any, vdd: float = 1.0, corner: str = "TT", fanout: float = 4.0) -> Bench:
    """1x -> 1x -> [DUT size f^1] -> f^2 -> f^3; DUT supply measured; input charge of a 1x stage measured."""
    t = _tech(tech)
    f = fanout
    per = 2000.0
    nl = Netlist(f"FO{f:g} inverter chain, Vdd={vdd} V", t, corner, tran_step_ps=0.5, tran_stop_ps=per + 200.0)
    nl.sub(unit_inverter(t))
    nl.add(VSrc("src", "vdd", "0", vdd), VSrc("dut", "vdd_dut", "0", vdd),
           VSrc("in", "in", "0", pulse=Pulse(0.0, vdd, 100.0, 15.0, 15.0, 0.5 * per - 15.0, per)),
           _inv("x0", "in", "n1", "vdd", 1.0), _inv("x1", "n1", "n2a", "vdd", 1.0),
           VSrc("amm", "n2a", "n2", 0.0),
           _inv("x2", "n2", "n3", "vdd_dut", f), _inv("x3", "n3", "n4", "vdd", f * f), _inv("x4", "n4", "n5", "vdd", f ** 3))
    h = 0.5 * vdd
    nl.meas(
        Delay("tp_hl", "n3", h, "fall", 1, trig="n2", trig_val=h, trig_edge="rise"),
        Delay("tp_lh", "n3", h, "rise", 1, trig="n2", trig_val=h, trig_edge="fall"),
        Integ("q_dut", "dut", 80.0, 80.0 + per),
        Integ("q_in_rise", "amm", 80.0, 80.0 + 0.5 * per),
        Avg("i_dut_lo", "dut", 20.0, 90.0),
        Avg("i_dut_hi", "dut", 0.5 * per - 100.0, 0.5 * per + 80.0),
    )
    nl.supplies = {"dut": vdd}
    return Bench(nl, "fo4", vdd, per, dict(fanout=f, per_ps=per))


def crowbar_out_tau_ps(tech: Any, vdd: float, fanout: float) -> float:
    """Elmore time constant of the crowbar bench's DUT output: a unit inverter driving `fanout` unit gates."""
    t = _tech(tech)
    return t.r_unit_at(vdd) * (t.units.gamma + fanout) * t.units.c_in_ff * 1e-3


def crowbar_bench(tech: Any, vdd: float, tau: float, corner: str = "TT", fanout: float = CROWBAR_FANOUTS[0]) -> Bench:
    """Unit inverter whose input edge is single-pole (an RC from an ideal step: the same edge shape the analytical
    model assumes) with time constant `tau` ps, driving `fanout` unit gates (default: the FO4 load of the
    short_circuit_frac measurement). Its rail energy per 0->1->0 grows with the edge time by the short-circuit
    (crowbar) current; silicon.calibrate fits that growth above the FO4 edge for several loads."""
    t = _tech(tech)
    if not t.units.c_in_ff == t.units.c_in_ff:
        raise ValueError("crowbar_bench needs the measured unit-inverter input capacitance (units.c_in_ff)")
    c_ext = CROWBAR_INPUT_CAP_UNITS * t.units.c_in_ff
    r_in = 1e3 * tau / c_ext                               # ohm = ps / fF * 1e3
    hold = max(tau, crowbar_out_tau_ps(t, vdd, fanout)) * SETTLE_FACTOR * SETTLE_FACTOR   # input and output settle
    per = 2.0 * hold
    t0 = hold
    nl = Netlist(f"crowbar: unit inverter, RC input edge tau = {tau:g} ps, fanout {fanout:g}, Vdd={vdd} V",
                 t, corner, tran_step_ps=0.5, tran_stop_ps=t0 + per + hold / 2)
    nl.sub(unit_inverter(t))
    nl.add(VSrc("dut", "vdd_dut", "0", vdd), VSrc("aux", "vdd_aux", "0", vdd),
           VSrc("in", "step", "0", pulse=Pulse(0.0, vdd, t0, 1.0, 1.0, hold - 1.0, per)),
           Res("in", "step", "in", r_in), Cap("in", "in", "0", c_ext),
           _inv("dut", "in", "out", "vdd_dut", 1.0), _inv("load", "out", "out2", "vdd_aux", fanout))
    q = 0.25 * hold
    nl.meas(Integ("q_cyc", "dut", t0 - 1.0, t0 + per - 1.0),
            Avg("i_lo", "dut", t0 - q, t0 - 1.0), Avg("i_hi", "dut", t0 + hold - q, t0 + hold - 1.0))
    nl.supplies = {"dut": vdd}
    return Bench(nl, "crowbar", vdd, per, dict(hold_ps=hold, tau_ps=tau, fanout=fanout))


# --------------------------------------------------------------------------------------
# Benches for a characterize_link parameter set (used by calibrate="spice" and the validation sweep)
# --------------------------------------------------------------------------------------

def link_bench(tech: Any, kind: str, params: Dict[str, Any], design: Optional[LinkDesign] = None) -> Bench:
    """Bench for exactly the circuit characterize_link sized for these parameters (sized at TT; simulated at the
    requested corner). The neighbours of the coupled channel are driven as `miller` says (spice_neighbor_mode:
    0 -> switching with the victim, 1 -> quiet, 2 -> switching against it)."""
    from silicon.links import _device_r_scale, spice_neighbor_mode

    t = _tech(tech)
    p = resolve_params(t, kind, dict(params))
    ch = link_channel(t, kind, p)
    vdd = float(p["vdd"])
    mux = int(p["mux_ratio"]) if kind == "serdes" else 1
    T = 1000.0 / (float(p["clock_ghz"]) * mux)
    rx = p["receiver"]
    corner = p["corner"]
    mode = spice_neighbor_mode(p)
    if rx in ("hiraki95_cs", "zhang98_pd"):
        est = spice_only_estimate_ps(t, ch, vdd)
        return (hiraki95_bench(t, ch, vdd, corner, T, est_delay_ps=est) if rx == "hiraki95_cs"
                else zhang98_bench(t, ch, vdd, corner, T, est_delay_ps=est))
    d = design or design_link(t, kind, {**p, "corner": "TT"})
    if rx in ("full_swing", "serdes"):
        fs = t.circuit("full_swing")
        # the corner's drive model only sets the settle-time estimate of the bench windows (checked by simulation)
        fd = full_swing_design(t, ch, vdd, d.n_repeaters, d.repeater_size, fs["rx_mult"], fs["rx_load_ff"],
                               _device_r_scale(t, corner, vdd))
        return fullswing_bench(t, ch, fd, vdd, corner, T, mode)
    if rx == "strongarm":
        return strongarm_bench(t, ch, vdd, d.repeater_size, corner, T, est_channel_ps=d.delay_ps)
    raise ValueError(rx)


# --------------------------------------------------------------------------------------
# Legacy generator names (return ngspice text). Full-swing sizing is delay-optimal, as before.
# --------------------------------------------------------------------------------------

def _legacy_fs_bench(t: TechSpec, ch: Channel, vdd: float, corner: str, neighbor_mode: NeighborMode,
                     t_clk_ps: Optional[float] = None, n_pi: int = 4) -> Bench:
    from silicon.links import _device_r_scale

    fs = t.circuit("full_swing")
    d = size_full_swing(t, ch, vdd, "delay_optimal", None, fs["rx_mult"], fs["rx_load_ff"], lambda x: 0.0,
                        lambda x: True, _device_r_scale(t, corner, vdd))
    return fullswing_bench(t, ch, d, vdd, corner, t_clk_ps, neighbor_mode, n_pi)


def legacy_channel(t: TechSpec, kind: str, param_um: float, layer_name: str = "M6", corner: str = "TT") -> Channel:
    if kind == "2d_wire":
        return wire_channel(t, layer_name, param_um, t.link_defaults["miller"], corner)
    if kind == "3d_bond":
        bk = "microbump" if param_um >= t.hybrid_bond.pitch_max_um else "hybrid_bond"
        return bond_channel(t, bk, param_um, t.link_defaults["miller"], t.link_defaults["bond_scale"], corner)
    raise ValueError(f"unsupported interconnect kind {kind!r} (use '2d_wire' or '3d_bond')")


def legacy_strongarm_bench(t: TechSpec, ch: Channel, vdd: float, corner: str = "TT") -> Bench:
    from silicon.links import _device_r_scale, _strongarm

    T = t.timing.t_clk_ps
    rate = lambda d: 1000.0 / (d + (t.timing.t_cq_fo4 + t.timing.t_setup_fo4) * t.fo4_at(vdd))
    r = _strongarm(t, ch, vdd, 0.5, _device_r_scale(t, corner, vdd), "meet_clock", None,
                   lambda d: 1000.0 / min(rate(d), 1000.0 / T), lambda d: rate(d) >= 1000.0 / T)
    return strongarm_bench(t, ch, vdd, r["k"], corner, T, est_channel_ps=r["delay"])


def gen_fo4_calibration_cir(vdd: float = 1.0, corner: CornerKind = "TT", tech: Any = None) -> str:
    return fo4_bench(tech, vdd, corner).ngspice()


def gen_2d_repeated_wire_cir(length_um: float, vdd: float = 1.0, layer_name: str = "M6",
                             neighbor_mode: NeighborMode = "quiet", pi_sections_per_seg: int = 4,
                             corner: CornerKind = "TT", tech: Any = None) -> str:
    t = _tech(tech)
    return _legacy_fs_bench(t, wire_channel(t, layer_name, length_um, t.link_defaults["miller"], corner), vdd, corner, neighbor_mode,
                            n_pi=pi_sections_per_seg).ngspice()


def gen_3d_bond_grid_cir(pitch_um: float, vdd: float = 1.0, neighbor_mode: NeighborMode = "quiet",
                         bond_scale: float = 1.0, corner: CornerKind = "TT", tech: Any = None) -> str:
    t = _tech(tech)
    kind = "microbump" if pitch_um >= t.hybrid_bond.pitch_max_um else "hybrid_bond"
    return _legacy_fs_bench(t, bond_channel(t, kind, pitch_um, t.link_defaults["miller"], bond_scale, corner), vdd, corner,
                            neighbor_mode).ngspice()


def gen_25d_interposer_cir(length_um: float, vdd: float = 1.0, pi_sections: int = 6, tech: Any = None,
                           corner: CornerKind = "TT") -> str:
    t = _tech(tech)
    return _legacy_fs_bench(t, interposer_channel(t, length_um, t.link_defaults["miller"], corner), vdd, corner, "quiet",
                            n_pi=pi_sections).ngspice()


def gen_low_swing_sa_link_cir(kind: str, param_um: float, vdd: float = 1.0, layer_name: str = "M6",
                              corner: CornerKind = "TT", tech: Any = None) -> str:
    t = _tech(tech)
    return legacy_strongarm_bench(t, legacy_channel(t, kind, param_um, layer_name, corner), vdd, corner).ngspice()


def gen_hiraki95_charge_sharing_cir(kind: str, param_um: float, vdd: float = 1.0, n_cs_stages: Optional[int] = None,
                                    layer_name: str = "M6", corner: CornerKind = "TT", tech: Any = None) -> str:
    t = _tech(tech)
    ch = legacy_channel(t, kind, param_um, layer_name, corner)
    return hiraki95_bench(t, ch, vdd, corner, None, n_cs_stages, spice_only_estimate_ps(t, ch, vdd)).ngspice()


def gen_zhang98_reduced_activity_cir(kind: str, param_um: float, vdd: float = 1.0, v_swing: Optional[float] = None,
                                     layer_name: str = "M6", corner: CornerKind = "TT", tech: Any = None) -> str:
    """`v_swing` is in volts; None = tech default fraction of vdd."""
    t = _tech(tech)
    ch = legacy_channel(t, kind, param_um, layer_name, corner)
    return zhang98_bench(t, ch, vdd, corner, None, v_swing, spice_only_estimate_ps(t, ch, vdd)).ngspice()


def gen_domino_coupling_cir(kind: str, param_um: float, vdd: float = 1.0, keeper_ratio: float = 0.15,
                            coupling_aggressors_opp: bool = True, layer_name: str = "M8", corner: CornerKind = "TT",
                            tech: Any = None, inject_dyn_coupling_ff: Optional[float] = None) -> str:
    t = _tech(tech)
    ch = legacy_channel(t, kind, param_um, layer_name, corner)
    return domino_bench(t, ch, vdd, keeper_ratio, coupling_aggressors_opp, corner, None, inject_dyn_coupling_ff).ngspice()


def gen_seq_capture_cir(topo: SeqCaptureTopo, vdd: float = 1.0, lane_sharing: int = 1, load_ff: float = 2.0,
                        corner: CornerKind = "TT", tech: Any = None, f_clk_ghz: Optional[float] = None) -> str:
    T = 1000.0 / f_clk_ghz if f_clk_ghz else None
    return seq_capture_bench(tech, topo, vdd, lane_sharing, load_ff, corner, T).ngspice()


# --------------------------------------------------------------------------------------
# Spectre export: the same Netlist, written in Spectre syntax
# --------------------------------------------------------------------------------------

def spectre_bench(kind: str, param_um: float, vdd: Optional[float] = None, layer_name: str = "M6",
                  sub_kind: Optional[str] = None, tech: Any = None) -> Bench:
    """The bench export_spectre_scs writes (same object the ngspice runner simulates). vdd: tech nominal if None."""
    t = _tech(tech)
    vdd = t.vdd_nom if vdd is None else vdd
    if kind == "2d_wire":
        return _legacy_fs_bench(t, wire_channel(t, layer_name, param_um, t.link_defaults["miller"]), vdd, "TT", "quiet")
    if kind == "3d_bond":
        return _legacy_fs_bench(t, legacy_channel(t, "3d_bond", param_um), vdd, "TT", "quiet")
    if kind == "25d_interposer":
        return _legacy_fs_bench(t, interposer_channel(t, param_um, t.link_defaults["miller"]), vdd, "TT", "quiet", n_pi=6)
    if sub_kind not in ("2d_wire", "3d_bond"):
        raise ValueError(f"export of {kind!r} needs sub_kind='2d_wire' or '3d_bond'")
    ch = legacy_channel(t, sub_kind, param_um, layer_name)
    if kind == "low_swing_sa":
        return legacy_strongarm_bench(t, ch, vdd)
    if kind == "hiraki95_cs":
        return hiraki95_bench(t, ch, vdd, "TT", est_delay_ps=spice_only_estimate_ps(t, ch, vdd))
    if kind == "zhang98_pd":
        return zhang98_bench(t, ch, vdd, "TT", est_delay_ps=spice_only_estimate_ps(t, ch, vdd))
    if kind == "domino_coupling":
        return domino_bench(t, ch, vdd)
    raise ValueError(f"unsupported Spectre export kind {kind!r}")


def export_spectre_scs(kind: str, param_um: float, vdd: Optional[float] = None, layer_name: str = "M6",
                       sub_kind: Optional[str] = None, tech: Any = None, deck_dir: Any = None,
                       model_include: Optional[str] = None) -> str:
    """Spectre deck generated from the same Netlist as the ngspice bench.

    kind: "2d_wire" | "3d_bond" | "25d_interposer" | "low_swing_sa" | "hiraki95_cs" | "zhang98_pd" | "domino_coupling".
    For receiver kinds, `sub_kind` ("2d_wire" | "3d_bond") picks the channel; it is required.
    """
    from pathlib import Path

    b = spectre_bench(kind, param_um, vdd, layer_name, sub_kind, tech)
    return b.netlist.to_spectre(model_include=model_include, deck_dir=Path(deck_dir) if deck_dir else None)


# Decks shipped in cadence_decks/: (file stem, export kind, param_um, sub_kind)
CADENCE_DECKS = (
    ("wire_2d_m6_1000um", "2d_wire", 1000.0, None),
    ("wire_2d_m6_5000um", "2d_wire", 5000.0, None),
    ("interposer_25d_4000um", "25d_interposer", 4000.0, None),
    ("bond_3d_4um", "3d_bond", 4.0, None),
    ("microbump_3d_40um", "3d_bond", 40.0, None),
    ("low_swing_sa_2d_5000um", "low_swing_sa", 5000.0, "2d_wire"),
    ("low_swing_sa_3d_4um", "low_swing_sa", 4.0, "3d_bond"),
    ("hiraki95_cs_2d_5000um", "hiraki95_cs", 5000.0, "2d_wire"),
    ("zhang98_pd_3d_4um", "zhang98_pd", 4.0, "3d_bond"),
    ("domino_coupling_3d_4um", "domino_coupling", 4.0, "3d_bond"),
)


# FreePDK45 VTL devices (the NanGate45 cells' models): the deck model names match a FreePDK45-based course PDK.
CADENCE_TECH = "45nm_freepdk45_vtl"


def write_cadence_decks(out_dir: Any, tech: Any = CADENCE_TECH) -> List[str]:
    """(Re)write the Spectre decks from the same Netlist objects the ngspice runner simulates."""
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, kind, param, sub in CADENCE_DECKS:
        path = out / f"{stem}.scs"
        path.write_text(export_spectre_scs(kind, param, sub_kind=sub, tech=tech, deck_dir=out))
        written.append(str(path))
    return written
