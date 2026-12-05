"""Closed-form ECE 462 interconnect, repeater, logical effort, and Vdd scaling models.

All equations trace directly to ECE 462 fundamentals:
- Elmore delay + Bakoglu optimal repeater sizing (k_opt) and spacing (l_opt)
- Logical effort multi-stage buffer sizing for 3D hybrid bonds and microbumps
- Alpha-power law Vdd delay-energy (E-D) scaling
- 1D metal bus vs. 2D hybrid-bond spatial coupling energy matrix
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Literal, Optional, Sequence

from silicon.tech_45nm import (
    METAL_LAYERS_45NM,
    BondParasitics,
    MetalLayer,
    Tech45nm,
    hybrid_bond_parasitics,
)

SignalingMode = Literal[
    "full_swing",
    "low_swing_sa",
    "serdes_4to1",
    "hiraki95_cs",
    "zhang98_pd",
]


@dataclass(frozen=True)
class LinkPoint:
    """Measured or predicted electrical properties of one bit-lane."""

    topology: str            # "2d_metal" or "3d_hybrid_bond" or "3d_microbump"
    signaling: SignalingMode
    length_or_pitch_um: float
    vdd_link: float
    delay_ps: float          # 50%-to-50% propagation delay
    max_rate_gbps: float     # usable single-lane bit rate (with cycle margin)
    e_wire_or_bond_pj: float # dynamic energy on wire/bond cap
    e_drv_rx_pj: float       # driver + repeater + receiver/clock energy
    e_leak_pj: float         # static leakage energy per bit-cycle
    n_repeaters: int
    repeater_size_x: float
    io_area_um2: float

    @property
    def e_total_pj(self) -> float:
        return self.e_wire_or_bond_pj + self.e_drv_rx_pj + self.e_leak_pj


def r_eff_at_vdd(tech: Tech45nm, vdd: float) -> float:
    """Effective 1x inverter pull-up/down resistance vs Vdd via alpha-power law."""
    vdd_eff = max(vdd, tech.vth_n + 0.08)
    num = (tech.vdd_nom - tech.vth_n) ** tech.alpha_vel_sat
    den = (vdd_eff - tech.vth_n) ** tech.alpha_vel_sat
    return tech.r_inv_1x_ohm * (vdd_eff / tech.vdd_nom) * (num / den)


def leakage_scale_at_vdd(tech: Tech45nm, vdd: float) -> float:
    """Subthreshold + DIBL leakage scaling factor relative to nominal Vdd."""
    return (vdd / tech.vdd_nom) * math.exp(-1.5 * (tech.vdd_nom - vdd))


def _eval_hiraki95_link(
    c_wire_ff: float,
    r_wire_ohm: float,
    vdd: float,
    alpha_01: float,
    tech: Tech45nm,
    n_cs: int = 3,
) -> tuple[float, float, float, float, float]:
    """Closed-form calibrated ECE 462 model for Hiraki95 switched-cap charge-sharing link."""
    r_inv = r_eff_at_vdd(tech, vdd)
    v_swing = vdd / (n_cs + 1.0)
    c_p_ff = max(12.0, 1.15 * c_wire_ff)
    sw_mult = max(1.0, min(10.0, (c_p_ff / 50.0) ** 0.55))
    r_drv_eff = 0.36 * (r_inv / (n_cs * sw_mult))
    r_scale = r_inv / tech.r_inv_1x_ohm
    tau_rc_ps = (r_drv_eff * c_wire_ff + 0.5 * r_wire_ohm * c_wire_ff * (r_scale ** 1.25)) * 1e-3
    t_rx_ps = 60.0 * (r_scale ** 1.15)
    delay_ps = 1.05 * tau_rc_ps + t_rx_ps

    # Charge-sharing recycling factor (~0.43 at n_cs=3 vs 1.0 for external LDO)
    cs_factor = 0.57 * (n_cs / (n_cs + 1.0))
    e_wire_pj = alpha_01 * cs_factor * (c_wire_ff * 1e-3) * vdd * v_swing
    e_drv_rx_pj = (
        alpha_01 * (0.0130 * (vdd ** 2))
        + (0.0245 + 0.004 * (c_wire_ff * 1e-3)) * (vdd ** 2)
    )
    return delay_ps, e_wire_pj, e_drv_rx_pj, sw_mult, 30.0


def _eval_zhang98_link(
    c_wire_ff: float,
    r_wire_ohm: float,
    vdd: float,
    alpha_01: float,
    tech: Tech45nm,
) -> tuple[float, float, float, float, float]:
    """Closed-form calibrated ECE 462 model for Zhang98 dual-rail skewed-keeper RX link."""
    r_inv = r_eff_at_vdd(tech, vdd)
    v_swing = 0.30 * vdd
    drv_w_um = max(0.8, min(6.0, 0.8 + c_wire_ff / 150.0))
    r_drv = r_inv * (0.18 / drv_w_um) * 0.92
    tau_wire_ps = 0.5 * r_wire_ohm * c_wire_ff * 1e-3
    dv_sub = max(0.0, 0.30 - v_swing)
    t_rx_ps = 24.0 * math.exp(min(6.0, 318.0 * dv_sub * dv_sub))
    ramp_factor = min(1.5, max(0.0, (t_rx_ps / 24.0) ** 0.55 - 1.0))
    ramp_rx_pen_ps = 0.55 * tau_wire_ps * ramp_factor
    delay_ps = 1.10 * (r_drv * c_wire_ff * 1e-3 + tau_wire_ps) + t_rx_ps + ramp_rx_pen_ps

    # Dual-rail reduced-swing wire energy + unclocked keeper crowbar (no clock precharge!)
    e_wire_pj = alpha_01 * 2.0 * (c_wire_ff * 1e-3) * vdd * v_swing
    e_rx_cyc_pj = (
        (0.0165 + 0.000105 * tau_wire_ps) * (vdd ** 2)
        + 0.035 * (vdd ** 1.5) * (t_rx_ps * 1e-3)
    )
    e_drv_rx_pj = alpha_01 * e_rx_cyc_pj
    return delay_ps, e_wire_pj, e_drv_rx_pj, drv_w_um / 0.18, 12.0


def eval_2d_wire_analytical(
    length_um: float,
    vdd: float = 1.0,
    layer_name: str = "M6",
    signaling: SignalingMode = "full_swing",
    alpha_01: float = 0.25,
    coupling_miller: float = 1.0,
    tech: Tech45nm = Tech45nm(),
) -> LinkPoint:
    """Analytical ECE 462 model for an optimally repeated 2D on-chip interconnect.

    Args:
        length_um: Manhattan routing length between SRAM bank and MAC tile (um).
        vdd: Link supply voltage (V).
        layer_name: Metal layer ("M4", "M6", "M8").
        signaling: "full_swing", "low_swing_sa", "hiraki95_cs", "zhang98_pd", or "serdes_4to1".
        alpha_01: 0->1 energy-drawing transition probability per bit-cycle (0.25 for random data,
            0.5 for alternating 0101 toggling, 1.0 for one full 0->1->0 switch cycle).
        coupling_miller: Effective Miller factor on neighbor coupling (1.0 = quiet, 2.0 = worst-case opp switching).
    """
    layer: MetalLayer = METAL_LAYERS_45NM[layer_name]
    r_w = layer.r_ohm_per_um  # ohm/um
    c_w = layer.c_gnd_ff_per_um + 2.0 * coupling_miller * layer.c_coup_each_ff_per_um  # fF/um
    r_inv = r_eff_at_vdd(tech, vdd)
    c_in = tech.c_in_1x_ff

    if signaling == "low_swing_sa":
        # Low-swing bus runs without intermediate CMOS repeaters up to ~4mm;
        # uses larger driver + clocked sense-amp receiver (V_swing = 0.25 * Vdd, min 0.18V)
        v_swing = max(0.18, 0.25 * vdd)
        k_drv = max(4.0, min(40.0, math.sqrt((r_inv * c_w * length_um) / (r_inv * c_in))))
        r_drv = r_inv / k_drv
        c_total_wire = c_w * length_um
        r_total_wire = r_w * length_um
        # Elmore 50% delay for lumped driver + distributed RC line + sense-amp resolve
        tau_elmore_ps = 0.69 * (
            r_drv * (tech.gamma_par * k_drv * c_in + c_total_wire) * 1e-3
            + 0.5 * r_total_wire * c_total_wire * 1e-3
        )
        t_sa_ps = 32.0 * (tech.vdd_nom / max(vdd, 0.45))
        delay_ps = tau_elmore_ps + t_sa_ps

        e_wire_pj = alpha_01 * (c_total_wire * 1e-3) * vdd * v_swing
        e_drv_rx_pj = (
            alpha_01 * ((tech.gamma_par + 1.0) * k_drv * c_in * 1e-3) * (vdd ** 2)
            + 0.032 * (vdd ** 2)  # calibrated to ngspice 45nm PMOS StrongARM latch + clock buffer (~32 fJ @ 1V)
        )
        n_rep = 1
        k_opt = k_drv
        io_area = tech.io_area_sense_amp_um2
    elif signaling == "hiraki95_cs":
        c_total_wire = c_w * length_um
        r_total_wire = r_w * length_um
        delay_ps, e_wire_pj, e_drv_rx_pj, k_opt, io_area = _eval_hiraki95_link(
            c_total_wire, r_total_wire, vdd, alpha_01, tech
        )
        n_rep = 1
    elif signaling == "zhang98_pd":
        c_total_wire = c_w * length_um
        r_total_wire = r_w * length_um
        delay_ps, e_wire_pj, e_drv_rx_pj, k_opt, io_area = _eval_zhang98_link(
            c_total_wire, r_total_wire, vdd, alpha_01, tech
        )
        n_rep = 1
    else:
        # Optimal repeater spacing l_opt and sizing k_opt (Bakoglu / ECE 462)
        # Note units: r_inv [ohm], c_in [fF], r_w [ohm/um], c_w [fF/um] -> l_opt in um
        l_opt = math.sqrt((2.0 * r_inv * c_in * (1.0 + tech.gamma_par)) / (r_w * c_w))
        k_opt = max(1.0, math.sqrt((r_inv * c_w) / (r_w * c_in)))

        n_rep = max(1, round(length_um / l_opt))
        seg_len = length_um / n_rep
        r_seg = r_w * seg_len
        c_seg = c_w * seg_len
        r_drv = r_inv / k_opt
        c_gate = k_opt * c_in
        c_par = tech.gamma_par * c_gate

        # Elmore 50% delay per segment (driver R -> par + wire + next gate, plus distributed 0.5*Rw*Cw)
        t_seg_ps = 0.69 * (
            r_drv * (c_par + c_seg + c_gate) * 1e-3
            + r_seg * (0.5 * c_seg + c_gate) * 1e-3
        )
        delay_ps = n_rep * t_seg_ps

        e_wire_pj = alpha_01 * (c_w * length_um * 1e-3) * (vdd ** 2)
        # Include N_rep repeaters + receiver stage + ~12% short-circuit power on RC ramps
        e_drv_rx_pj = (
            alpha_01
            * 1.12
            * ((n_rep + 1.0) * (1.0 + tech.gamma_par) * c_gate * 1e-3)
            * (vdd ** 2)
        )
        io_area = n_rep * k_opt * 0.45  # repeater silicon footprint (um2)

    # Usable single-wire bit rate for synchronous (non-wave-pipelined) repeated bus:
    # Limited by full end-to-end delay + setup/clock margin (~2.0 * delay_ps) and 4*FO4 floor.
    t_cycle_ps = max(2.0 * delay_ps, 4.0 * 13.0 * (tech.vdd_nom / max(vdd, 0.45)))
    max_rate_gbps = 1000.0 / t_cycle_ps  # bits/ns = Gbps

    p_leak_uw = n_rep * k_opt * tech.i_leak_1x_na * 1e-3 * vdd * leakage_scale_at_vdd(tech, vdd)
    e_leak_pj = p_leak_uw * (t_cycle_ps * 1e-3)  # uW * ns = fJ? wait: 1 uW * 1 ns = 1e-15 J = 0.001 pJ
    e_leak_pj *= 1e-3

    return LinkPoint(
        topology="2d_metal",
        signaling=signaling,
        length_or_pitch_um=length_um,
        vdd_link=vdd,
        delay_ps=delay_ps,
        max_rate_gbps=max_rate_gbps,
        e_wire_or_bond_pj=e_wire_pj,
        e_drv_rx_pj=e_drv_rx_pj,
        e_leak_pj=e_leak_pj,
        n_repeaters=n_rep,
        repeater_size_x=k_opt,
        io_area_um2=io_area,
    )


def eval_3d_bond_analytical(
    pitch_um: float,
    vdd: float = 1.0,
    signaling: SignalingMode = "full_swing",
    alpha_01: float = 0.25,
    coupling_miller: float = 1.0,
    bond_scale: float = 1.0,
    tech: Tech45nm = Tech45nm(),
) -> LinkPoint:
    """Analytical ECE 462 model for a 3D F2F hybrid-bond or microbump die-to-die link.

    Accounts for:
    - Bond R_hb, C_self, 2D neighbor coupling (4 axial + 4 diagonal), and M-top stub
    - Logical-effort driver sizing (1-2 stages for hybrid bond, 3 stages for microbump)
    - Transceiver + clock/sense-amp energy floor and I/O area floor p*
    """
    bond: BondParasitics = hybrid_bond_parasitics(pitch_um, scale=bond_scale)
    m6 = METAL_LAYERS_45NM["M6"]
    c_stub_ff = m6.c_total_ff_per_um * bond.stub_len_um
    r_stub_ohm = m6.r_ohm_per_um * bond.stub_len_um

    c_bond_eff_ff = (
        bond.c_self_ff
        + coupling_miller * (4.0 * bond.c_coup_axial_ff + 4.0 * bond.c_coup_diag_ff)
        + c_stub_ff
    )
    r_inv = r_eff_at_vdd(tech, vdd)
    c_in = tech.c_in_1x_ff

    if signaling == "low_swing_sa":
        v_swing = max(0.18, 0.25 * vdd)
        c_rx_ff = 2.0 * c_in
        c_load_ff = c_bond_eff_ff + c_rx_ff
        k_drv = max(2.0, min(16.0, 0.35 * c_load_ff / c_in))
        tau_ps = 0.69 * (
            (r_inv / k_drv) * (tech.gamma_par * k_drv * c_in + c_load_ff) * 1e-3
            + (bond.r_bond_ohm + r_stub_ohm) * (0.5 * c_bond_eff_ff + c_rx_ff) * 1e-3
        )
        t_sa_ps = 28.0 * (tech.vdd_nom / max(vdd, 0.45))
        delay_ps = tau_ps + t_sa_ps
        e_bond_pj = alpha_01 * (c_bond_eff_ff * 1e-3) * vdd * v_swing
        e_drv_rx_pj = (
            alpha_01 * ((tech.gamma_par * k_drv + 2.0) * c_in * 1e-3) * (vdd ** 2)
            + 0.032 * (vdd ** 2)  # calibrated StrongARM SA + strobe floor dominates 3D link!
        )
        io_area = tech.io_area_sense_amp_um2
        k_total = k_drv
    elif signaling == "serdes_4to1":
        # 4:1 time-multiplexed SerDes over fewer bonds (shares sense-amp/mux area across 4 logical bits)
        c_rx_ff = 3.0 * c_in
        c_load_ff = c_bond_eff_ff + c_rx_ff
        k_drv = max(3.0, min(20.0, 0.35 * c_load_ff / c_in))
        tau_ps = 0.69 * (
            (r_inv / k_drv) * (tech.gamma_par * k_drv * c_in + c_load_ff) * 1e-3
            + (bond.r_bond_ohm + r_stub_ohm) * (0.5 * c_bond_eff_ff + c_rx_ff) * 1e-3
        )
        delay_ps = tau_ps + 18.0 * (tech.vdd_nom / max(vdd, 0.45))
        e_bond_pj = alpha_01 * (c_bond_eff_ff * 1e-3) * (vdd ** 2)
        # Mux + Demux + 4x clock tree overhead per transferred bit (~28 fJ/bit @ 1V)
        e_drv_rx_pj = (
            alpha_01 * ((tech.gamma_par * k_drv * c_in + c_rx_ff) * 1e-3) * (vdd ** 2)
            + 0.028 * (vdd ** 2)
        )
        io_area = tech.io_area_serdes_um2 / 4.0  # effective area per logical lane
        k_total = k_drv
    elif signaling == "hiraki95_cs":
        delay_ps, e_bond_pj, e_drv_rx_pj, k_total, io_area = _eval_hiraki95_link(
            c_bond_eff_ff, bond.r_bond_ohm + r_stub_ohm, vdd, alpha_01, tech
        )
    elif signaling == "zhang98_pd":
        delay_ps, e_bond_pj, e_drv_rx_pj, k_total, io_area = _eval_zhang98_link(
            c_bond_eff_ff, bond.r_bond_ohm + r_stub_ohm, vdd, alpha_01, tech
        )
    else:
        # Full-swing CMOS driver -> hybrid bond -> receiver inverter (no SA overhead!)
        c_rx_ff = 2.0 * c_in
        c_load_ff = c_bond_eff_ff + c_rx_ff
        # Logical effort stage sizing: target stage effort f ~ 3.5 - 4.0
        g_tot = max(1.5, c_load_ff / c_in)
        if g_tot <= 6.0:
            stages = [max(1.0, math.sqrt(g_tot))]
        elif g_tot <= 28.0:
            f = math.sqrt(g_tot)
            stages = [1.0, f]
        else:
            f = g_tot ** (1.0 / 3.0)
            stages = [1.0, f, f * f]

        delay_ps = 0.0
        c_drv_sw = 0.0
        for idx, sz in enumerate(stages):
            c_next = (stages[idx + 1] * c_in) if (idx + 1 < len(stages)) else c_load_ff
            r_s = r_inv / sz
            c_par = tech.gamma_par * sz * c_in
            delay_ps += 0.69 * r_s * (c_par + c_next) * 1e-3
            c_drv_sw += (1.0 + tech.gamma_par) * sz * c_in

        delay_ps += 0.69 * (bond.r_bond_ohm + r_stub_ohm) * (0.5 * c_bond_eff_ff + c_rx_ff) * 1e-3
        # Add receiver stage delay (FO2 inverter)
        delay_ps += 0.69 * (r_inv / 2.0) * (2.0 * tech.gamma_par * c_in + 2.0 * c_in) * 1e-3

        e_bond_pj = alpha_01 * (c_bond_eff_ff * 1e-3) * (vdd ** 2)
        e_drv_rx_pj = alpha_01 * ((c_drv_sw + c_rx_ff + 2.0 * tech.gamma_par * c_in) * 1e-3) * (vdd ** 2)
        io_area = tech.io_area_inv_um2 if pitch_um < 25.0 else tech.io_area_inv_ff_um2
        k_total = sum(stages) + 2.0

    t_cycle_ps = max(2.5 * delay_ps, 4.0 * 13.0 * (tech.vdd_nom / max(vdd, 0.45)))
    if signaling == "serdes_4to1":
        # 4:1 muxed wire runs 4x faster if delay allows, else capped by physical bond RC
        max_rate_gbps = min(1000.0 / max(1.6 * delay_ps, 35.0), 14.0 * (vdd / tech.vdd_nom))
    else:
        max_rate_gbps = 1000.0 / t_cycle_ps

    p_leak_uw = k_total * tech.i_leak_1x_na * 1e-3 * vdd * leakage_scale_at_vdd(tech, vdd)
    e_leak_pj = p_leak_uw * (t_cycle_ps * 1e-3) * 1e-3

    return LinkPoint(
        topology="3d_microbump" if bond.kind == "microbump" else "3d_hybrid_bond",
        signaling=signaling,
        length_or_pitch_um=pitch_um,
        vdd_link=vdd,
        delay_ps=delay_ps,
        max_rate_gbps=max_rate_gbps,
        e_wire_or_bond_pj=e_bond_pj,
        e_drv_rx_pj=e_drv_rx_pj,
        e_leak_pj=e_leak_pj,
        n_repeaters=1,
        repeater_size_x=k_total,
        io_area_um2=io_area,
    )


def eval_25d_interposer_analytical(
    length_um: float,
    vdd: float = 1.0,
    alpha_01: float = 0.25,
    coupling_miller: float = 1.0,
    tech: Tech45nm = Tech45nm(),
) -> LinkPoint:
    """Analytical ECE 462 model for a 2.5D passive silicon interposer link.

    Models: logic TX buffer -> microbump #1 -> unrepeated passive Cu RDL (length_um)
    -> microbump #2 -> receiver inverter. No active repeaters sit inside the passive interposer!
    """
    r_inv = r_eff_at_vdd(tech, vdd)
    c_in = tech.c_in_1x_ff

    c_wire_per_um = tech.interposer_c_ff_per_um * (0.65 + 0.35 * coupling_miller)
    c_int_ff = c_wire_per_um * length_um
    r_int_ohm = tech.interposer_r_ohm_per_um * length_um
    c_bumps_ff = 2.0 * tech.interposer_bump_c_ff
    r_bumps_ohm = 2.0 * tech.interposer_bump_r_ohm
    c_rx_ff = 4.0 * c_in

    c_load_ff = c_bumps_ff + c_int_ff + c_rx_ff
    # 3-stage logical effort TX driver for large off-die microbump + interposer load
    g_tot = max(4.0, c_load_ff / c_in)
    f = g_tot ** (1.0 / 3.0)
    stages = [1.0, f, f * f]

    delay_ps = 0.0
    c_drv_sw = 0.0
    for idx, sz in enumerate(stages):
        c_next = (stages[idx + 1] * c_in) if (idx + 1 < len(stages)) else c_load_ff
        r_s = r_inv / sz
        c_par = tech.gamma_par * sz * c_in
        delay_ps += 0.69 * r_s * (c_par + c_next) * 1e-3
        c_drv_sw += (1.0 + tech.gamma_par) * sz * c_in

    # Unrepeated passive interposer distributed Elmore delay
    c_far = tech.interposer_bump_c_ff + c_rx_ff
    delay_ps += 0.69 * (
        r_bumps_ohm * (0.5 * c_bumps_ff + c_int_ff + c_rx_ff)
        + r_int_ohm * (0.5 * c_int_ff + c_far)
    ) * 1e-3
    # Receiver stage delay
    delay_ps += 0.69 * (r_inv / 4.0) * (4.0 * tech.gamma_par * c_in + 2.0 * c_in) * 1e-3

    e_int_pj = alpha_01 * ((c_bumps_ff + c_int_ff) * 1e-3) * (vdd ** 2)
    e_drv_rx_pj = alpha_01 * 1.10 * ((c_drv_sw + c_rx_ff + 4.0 * tech.gamma_par * c_in) * 1e-3) * (vdd ** 2)

    t_cycle_ps = max(2.2 * delay_ps, 4.0 * 13.0 * (tech.vdd_nom / max(vdd, 0.45)))
    max_rate_gbps = 1000.0 / t_cycle_ps

    k_tot = sum(stages) + 4.0
    p_leak_uw = k_tot * tech.i_leak_1x_na * 1e-3 * vdd * leakage_scale_at_vdd(tech, vdd)
    e_leak_pj = p_leak_uw * (t_cycle_ps * 1e-3) * 1e-3

    return LinkPoint(
        topology="25d_interposer",
        signaling="full_swing",
        length_or_pitch_um=length_um,
        vdd_link=vdd,
        delay_ps=delay_ps,
        max_rate_gbps=max_rate_gbps,
        e_wire_or_bond_pj=e_int_pj,
        e_drv_rx_pj=e_drv_rx_pj,
        e_leak_pj=e_leak_pj,
        n_repeaters=1,
        repeater_size_x=k_tot,
        io_area_um2=tech.io_area_inv_ff_um2,
    )


def _find_crossover_um(
    xs: Sequence[float],
    ys_a: Sequence[float],
    ys_b: Sequence[float],
) -> Optional[float]:
    """Find first length x where ys_b crosses below ys_a (linearly interpolated)."""
    for idx in range(len(xs) - 1):
        d0 = ys_a[idx] - ys_b[idx]
        d1 = ys_a[idx + 1] - ys_b[idx + 1]
        if d0 <= 0.0 and d1 >= 0.0 and (d1 - d0) > 1e-12:
            frac = -d0 / (d1 - d0)
            return xs[idx] + frac * (xs[idx + 1] - xs[idx])
    return None


def sweep_receiver_crossover(
    lengths_um: Sequence[float] = (
        50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0,
        750.0, 1000.0, 1250.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0,
    ),
    vdd: float = 1.0,
    layer_name: str = "M6",
    alpha_01: float = 0.25,
    pitch_3d_um: float = 4.0,
    tech: Tech45nm = Tech45nm(),
) -> Dict[str, Any]:
    """Map exact 2D crossover lengths L_RX* and compare all 4 receiver topologies at 2D and 3D.

    Evaluates `full_swing`, `low_swing_sa`, `hiraki95_cs`, and `zhang98_pd` across
    `lengths_um` on 2D metal (`layer_name`) and at 3D hybrid bond pitch `pitch_3d_um`.
    """
    modes: tuple[SignalingMode, ...] = ("full_swing", "low_swing_sa", "hiraki95_cs", "zhang98_pd")
    layer = METAL_LAYERS_45NM[layer_name]
    c_w = layer.c_total_ff_per_um
    xs = [float(x) for x in lengths_um]

    curves: Dict[str, list[Dict[str, float]]] = {m: [] for m in modes}
    e_by_mode: Dict[str, list[float]] = {m: [] for m in modes}
    for L in xs:
        for m in modes:
            pt = eval_2d_wire_analytical(L, vdd=vdd, layer_name=layer_name, signaling=m, alpha_01=alpha_01, tech=tech)
            curves[m].append({
                "length_um": L,
                "delay_ps": pt.delay_ps,
                "e_total_pj": pt.e_total_pj,
                "e_wire_pj": pt.e_wire_or_bond_pj,
                "e_drv_rx_pj": pt.e_drv_rx_pj,
                "max_rate_gbps": pt.max_rate_gbps,
            })
            e_by_mode[m].append(pt.e_total_pj)

    # Unrepeated tapered short-wire full-swing baseline (for textbook L_RX* crossover below l_opt)
    e_unrep_fs = [alpha_01 * ((c_w * L + 6.0 * tech.c_in_1x_ff) * 1e-3) * (vdd ** 2) for L in xs]

    crossovers_um = {
        "repeated_fs_vs_low_swing_sa": _find_crossover_um(xs, e_by_mode["full_swing"], e_by_mode["low_swing_sa"]),
        "repeated_fs_vs_hiraki95_cs": _find_crossover_um(xs, e_by_mode["full_swing"], e_by_mode["hiraki95_cs"]),
        "repeated_fs_vs_zhang98_pd": _find_crossover_um(xs, e_by_mode["full_swing"], e_by_mode["zhang98_pd"]),
        "unrepeated_fs_vs_low_swing_sa": _find_crossover_um(xs, e_unrep_fs, e_by_mode["low_swing_sa"]),
        "unrepeated_fs_vs_hiraki95_cs": _find_crossover_um(xs, e_unrep_fs, e_by_mode["hiraki95_cs"]),
        "unrepeated_fs_vs_zhang98_pd": _find_crossover_um(xs, e_unrep_fs, e_by_mode["zhang98_pd"]),
        "zhang98_pd_vs_hiraki95_cs": _find_crossover_um(xs, e_by_mode["zhang98_pd"], e_by_mode["hiraki95_cs"]),
        "zhang98_pd_vs_low_swing_sa": _find_crossover_um(xs, e_by_mode["zhang98_pd"], e_by_mode["low_swing_sa"]),
    }

    summary_2d: Dict[float, Dict[str, Any]] = {}
    for L in (200.0, 500.0, 1000.0, 2000.0, 5000.0):
        pts = {
            m: eval_2d_wire_analytical(L, vdd=vdd, layer_name=layer_name, signaling=m, alpha_01=alpha_01, tech=tech)
            for m in modes
        }
        winner = min(modes, key=lambda m: pts[m].e_total_pj)
        summary_2d[L] = {
            "winner": winner,
            "modes": {
                m: {
                    "delay_ps": pts[m].delay_ps,
                    "e_total_pj": pts[m].e_total_pj,
                    "max_rate_gbps": pts[m].max_rate_gbps,
                }
                for m in modes
            },
        }

    pts_3d = {
        m: eval_3d_bond_analytical(pitch_3d_um, vdd=vdd, signaling=m, alpha_01=alpha_01, tech=tech)
        for m in modes
    }
    winner_3d = min(modes, key=lambda m: pts_3d[m].e_total_pj)
    summary_3d = {
        "pitch_um": pitch_3d_um,
        "winner": winner_3d,
        "modes": {
            m: {
                "delay_ps": pts_3d[m].delay_ps,
                "e_total_pj": pts_3d[m].e_total_pj,
                "io_area_um2": pts_3d[m].io_area_um2,
                "max_rate_gbps": pts_3d[m].max_rate_gbps,
            }
            for m in modes
        },
    }

    return {
        "vdd": vdd,
        "layer_name": layer_name,
        "alpha_01": alpha_01,
        "lengths_um": xs,
        "curves_2d": curves,
        "crossovers_um": crossovers_um,
        "summary_2d": summary_2d,
        "summary_3d": summary_3d,
    }
