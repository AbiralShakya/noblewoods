"""Closed-form ECE 462 interconnect, repeater, logical effort, and Vdd scaling models.

All equations trace directly to ECE 462 fundamentals:
- Elmore delay + Bakoglu optimal repeater sizing (k_opt) and spacing (l_opt)
- Logical effort multi-stage buffer sizing for 3D hybrid bonds and microbumps
- Alpha-power law Vdd delay-energy (E-D) scaling
- 1D metal bus vs. 2D hybrid-bond spatial coupling energy matrix
"""

from dataclasses import dataclass
import math
from typing import Literal

from silicon.tech_45nm import (
    METAL_LAYERS_45NM,
    BondParasitics,
    MetalLayer,
    Tech45nm,
    hybrid_bond_parasitics,
)

SignalingMode = Literal["full_swing", "low_swing_sa", "serdes_4to1"]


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
        signaling: "full_swing" (repeated CMOS) or "low_swing_sa" (250 mV swing + clocked SA).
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
