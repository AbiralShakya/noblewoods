"""Parametric SPICE netlist generator for ngspice (open PTM 45nm) and Cadence Spectre (.scs).

Generates transient testbenches for:
1. 45nm 1x inverter FO4 & energy calibration
2. 2D planar repeated metal bus (distributed 5-stage pi-RC per segment + coupled neighbors)
3. 3D face-to-face hybrid-bond 3x3 coupled grid (victim + 4 axial + 4 diagonal neighbors)
4. Reduced-swing driver + clocked StrongARM sense-amp receiver (for both 2D & 3D)
5. Matching Cadence Spectre (.scs) netlists for Princeton server PDK calibration
"""

from typing import Literal, Optional

from silicon.analytical import (
    eval_25d_interposer_analytical,
    eval_2d_wire_analytical,
    eval_3d_bond_analytical,
)
from silicon.tech_45nm import METAL_LAYERS_45NM, Tech45nm, hybrid_bond_parasitics

# Open 45nm BSIM4 (Level 54) PTM-style compact model for ngspice 47
BSIM4_45NM_MODELS = """
* Open 45nm BSIM4 (Level 54) HP/GP-style compact model for reproducible ngspice runs
.model nmos_45 nmos (
+ level=54 version=4.5 binunit=1 paramchk=1 mobmod=0
+ capmod=2 igcmod=0 igbmod=0 geomod=1 diomod=1 rdsmod=0 rbodymod=0 rgatemod=0
+ permod=1 acnqsmod=0 trnqsmod=0
+ toxe=1.25e-9 toxp=0.95e-9 toxm=1.25e-9 dtox=0.3e-9 epsrox=3.9
+ wint=5e-9 lint=4.5e-9 ll=0 wl=0 lln=1 wln=1 lw=0 ww=0 lwn=1 wwn=1
+ vth0=0.34 k1=0.35 k2=0.01 k3=0 k3b=0 w0=2.5e-6 dvt0=1.2 dvt1=0.45 dvt2=-0.03
+ dvt0w=0 dvt1w=0 dvt2w=0 dsub=0.12 minv=0.05 voffl=0 dvtp0=1e-9 dvtp1=0.1
+ lpe0=0 lpeb=0 xj=1.4e-8 ngate=1e20 ndep=3.2e18 nsd=2e20 phin=0
+ cdsc=0 cdscb=0 cdscd=0 cit=0 voff=-0.11 nfactor=1.6 eta0=0.04 etab=0
+ u0=0.042 ua=1.1e-9 ub=1.5e-18 uc=0 vsat=1.25e5 a0=1.0 ags=1e-20 a1=0 a2=1
+ b0=0 b1=0 keta=0.04 dwg=0 dwb=0 pclm=0.08 pdiblc1=0.02 pdiblc2=0.002 pdiblcb=-0.005
+ drout=0.5 pvag=1e-20 delta=0.01 pscbe1=8.14e8 pscbe2=1e-7 fprout=0.2 pdits=0.01
+ rdsw=140 rdswmin=0 rdw=70 rsw=70 prwg=0 prwb=0 wr=1 alpha0=0.074 alpha1=0.005 beta0=30
+ cgso=1.8e-10 cgdo=1.8e-10 cgbo=2e-11 cgdl=2.5e-11 cgsl=2.5e-11 ckappas=0.03 ckappad=0.03
+ cf=1.0e-10 clc=1e-7 cle=0.6 noff=1 voffcv=0 acde=1 moin=15
+ cjs=1.1e-3 cjd=1.1e-3 mjs=0.5 mjd=0.5 pbs=0.9 pbd=0.9
+ cjsws=1.8e-10 cjswd=1.8e-10 mjsws=0.33 mjswd=0.33 pbsws=0.9 pbswd=0.9
+ cjswgs=2.0e-10 cjswgd=2.0e-10 mjswgs=0.33 mjswgd=0.33 pbswgs=0.9 pbswgd=0.9
+ tnom=27 )

.model pmos_45 pmos (
+ level=54 version=4.5 binunit=1 paramchk=1 mobmod=0
+ capmod=2 igcmod=0 igbmod=0 geomod=1 diomod=1 rdsmod=0 rbodymod=0 rgatemod=0
+ permod=1 acnqsmod=0 trnqsmod=0
+ toxe=1.25e-9 toxp=0.95e-9 toxm=1.25e-9 dtox=0.3e-9 epsrox=3.9
+ wint=5e-9 lint=4.5e-9 ll=0 wl=0 lln=1 wln=1 lw=0 ww=0 lwn=1 wwn=1
+ vth0=-0.35 k1=0.36 k2=0.01 k3=0 k3b=0 w0=2.5e-6 dvt0=1.2 dvt1=0.45 dvt2=-0.03
+ dvt0w=0 dvt1w=0 dvt2w=0 dsub=0.12 minv=0.05 voffl=0 dvtp0=1e-9 dvtp1=0.1
+ lpe0=0 lpeb=0 xj=1.4e-8 ngate=1e20 ndep=3.2e18 nsd=2e20 phin=0
+ cdsc=0 cdscb=0 cdscd=0 cit=0 voff=-0.11 nfactor=1.6 eta0=0.04 etab=0
+ u0=0.019 ua=1.3e-9 ub=1.7e-18 uc=0 vsat=1.0e5 a0=1.0 ags=1e-20 a1=0 a2=1
+ b0=0 b1=0 keta=0.04 dwg=0 dwb=0 pclm=0.09 pdiblc1=0.02 pdiblc2=0.002 pdiblcb=-0.005
+ drout=0.5 pvag=1e-20 delta=0.01 pscbe1=8.14e8 pscbe2=1e-7 fprout=0.2 pdits=0.01
+ rdsw=180 rdswmin=0 rdw=90 rsw=90 prwg=0 prwb=0 wr=1 alpha0=0.074 alpha1=0.005 beta0=30
+ cgso=1.8e-10 cgdo=1.8e-10 cgbo=2e-11 cgdl=2.5e-11 cgsl=2.5e-11 ckappas=0.03 ckappad=0.03
+ cf=1.0e-10 clc=1e-7 cle=0.6 noff=1 voffcv=0 acde=1 moin=15
+ cjs=1.1e-3 cjd=1.1e-3 mjs=0.5 mjd=0.5 pbs=0.9 pbd=0.9
+ cjsws=1.8e-10 cjswd=1.8e-10 mjsws=0.33 mjswd=0.33 pbsws=0.9 pbswd=0.9
+ cjswgs=2.0e-10 cjswgd=2.0e-10 mjswgs=0.33 mjswgd=0.33 pbswgs=0.9 pbswgd=0.9
+ tnom=27 )

.subckt inv1x in out vdd vss mult=1
Mp out in vdd vdd pmos_45 l=45n w='mult*360n' ad='mult*360n*120n' as='mult*360n*120n' pd='2*(mult*360n+120n)' ps='2*(mult*360n+120n)'
Mn out in vss vss nmos_45 l=45n w='mult*180n' ad='mult*180n*120n' as='mult*180n*120n' pd='2*(mult*180n+120n)' ps='2*(mult*180n+120n)'
.ends inv1x
"""


def gen_fo4_calibration_cir(vdd: float = 1.0) -> str:
    """5-stage FO4 inverter chain to measure exact 45nm FO4 delay & 1x inverter switching energy."""
    half_vdd = 0.5 * vdd
    return f"""* 45nm FO4 Calibration Testbench (Vdd={vdd}V)
{BSIM4_45NM_MODELS}
Vdd_src vdd 0 DC {vdd}
Vdd_dut vdd_dut 0 DC {vdd}
Vss_src vss 0 DC 0

* Shaping stage -> Stage 1 (1x) -> Stage 2 (4x, measured DUT) -> Stage 3 (16x) -> Stage 4 (64x)
Vin in 0 PULSE(0 {vdd} 100p 15p 15p 1000p 2000p)
X0 in n1 vdd vss inv1x mult=1
X1 n1 n2 vdd vss inv1x mult=1
X2 n2 n3 vdd_dut vss inv1x mult=4
X3 n3 n4 vdd vss inv1x mult=16
X4 n4 n5 vdd vss inv1x mult=64

.tran 1p 2200p
.control
run
meas tran tp_hl TRIG v(n2) VAL={half_vdd} RISE=1 TARG v(n3) VAL={half_vdd} FALL=1
meas tran tp_lh TRIG v(n2) VAL={half_vdd} FALL=1 TARG v(n3) VAL={half_vdd} RISE=1
meas tran q_cycle INTEG vdd_dut#branch FROM=80p TO=2080p
let e_cycle_pj = abs(q_cycle) * {vdd} * 1e12
print tp_hl tp_lh e_cycle_pj
quit
.endc
.end
"""


def gen_2d_repeated_wire_cir(
    length_um: float,
    vdd: float = 1.0,
    layer_name: str = "M6",
    neighbor_mode: Literal["quiet", "opposite", "same"] = "quiet",
    pi_sections_per_seg: int = 4,
) -> str:
    """Generate a distributed RC + optimal-repeater 2D bus netlist for ngspice.

    Simulates a victim line flanked by 2 aggressor lines so self-cap and
    neighbor-coupling Miller capacitance are captured physically in transient SPICE.
    """
    pt = eval_2d_wire_analytical(length_um, vdd=vdd, layer_name=layer_name, signaling="full_swing")
    layer = METAL_LAYERS_45NM[layer_name]
    n_rep = pt.n_repeaters
    k_opt = round(pt.repeater_size_x, 2)
    seg_len_um = length_um / n_rep

    r_pi = layer.r_ohm_per_um * seg_len_um / pi_sections_per_seg
    c_gnd_pi = layer.c_gnd_ff_per_um * seg_len_um / pi_sections_per_seg
    c_coup_pi = layer.c_coup_each_ff_per_um * seg_len_um / pi_sections_per_seg

    # Strictly one full 0->1->0 period: rising edge at 150p, falling at 150p+t_pw, next rise at 150p+t_per
    t_pw = max(1200.0, 4.0 * pt.delay_ps)
    t_per = 2.0 * t_pw
    t_stop = t_per + 80.0
    t_meas_end = t_per + 50.0
    half_vdd = 0.5 * vdd

    if neighbor_mode == "quiet":
        agg_src = "Vagg_a agg_in 0 DC 0"
    elif neighbor_mode == "opposite":
        agg_src = f"Vagg_a agg_in 0 PULSE({vdd} 0 150p 20p 20p {t_pw}p {t_per}p)"
    else:
        agg_src = f"Vagg_a agg_in 0 PULSE(0 {vdd} 150p 20p 20p {t_pw}p {t_per}p)"

    lines = [
        f"* 2D {layer_name} Repeated Bus L={length_um}um Vdd={vdd}V Nrep={n_rep} k={k_opt} mode={neighbor_mode}",
        BSIM4_45NM_MODELS,
        f"Vdd_dut vdd_dut 0 DC {vdd}",
        f"Vdd_aux vdd_aux 0 DC {vdd}",
        "Vss_gnd vss 0 DC 0",
        f"Vin_pre vin_raw 0 PULSE(0 {vdd} 150p 20p 20p {t_pw}p {t_per}p)",
        agg_src,
        "Xpre1 vin_raw vin_b vdd_aux vss inv1x mult=2",
        f"Xpre2 vin_b v_in vdd_aux vss inv1x mult={max(2.0, k_opt * 0.5):.2f}",
    ]

    if neighbor_mode != "quiet":
        lines.append("Xapre1 agg_in agg_b vdd_aux vss inv1x mult=2")
        lines.append(f"Xapre2 agg_b a_in vdd_aux vss inv1x mult={max(2.0, k_opt * 0.5):.2f}")
    else:
        lines.append("Ra_tie a_in 0 1")

    # Note: because each inverter inverts polarity, odd n_rep inverts signal at output
    cur_v = "v_in"
    cur_a = "a_in"
    for s in range(n_rep):
        v_drv_out = f"v_s{s}_n0"
        lines.append(f"Xvdrv_{s} {cur_v} {v_drv_out} vdd_dut vss inv1x mult={k_opt}")
        if neighbor_mode == "quiet":
            a_drv_out = f"a_s{s}_n0"
            lines.append(f"Ra_q_{s} {a_drv_out} 0 1")
        else:
            a_drv_out = f"a_s{s}_n0"
            lines.append(f"Xadrv_{s} {cur_a} {a_drv_out} vdd_aux vss inv1x mult={k_opt}")

        for p in range(pi_sections_per_seg):
            n_left = f"v_s{s}_n{p}"
            n_right = f"v_s{s}_n{p+1}"
            a_left = f"a_s{s}_n{p}"
            a_right = f"a_s{s}_n{p+1}"
            lines.append(f"Cv_gndL_{s}_{p} {n_left} 0 {0.5*c_gnd_pi:.4f}f")
            lines.append(f"Cv_gndR_{s}_{p} {n_right} 0 {0.5*c_gnd_pi:.4f}f")
            lines.append(f"Rv_w_{s}_{p} {n_left} {n_right} {r_pi:.4f}")
            # Two symmetric neighbors: each contributes c_coup_pi across the section
            if neighbor_mode == "quiet":
                lines.append(f"Cc_qL_{s}_{p} {n_left} 0 {c_coup_pi:.4f}f")
                lines.append(f"Cc_qR_{s}_{p} {n_right} 0 {c_coup_pi:.4f}f")
            else:
                lines.append(f"Ra_w_{s}_{p} {a_left} {a_right} {r_pi:.4f}")
                lines.append(f"Ca_gndL_{s}_{p} {a_left} 0 {0.5*c_gnd_pi:.4f}f")
                lines.append(f"Ca_gndR_{s}_{p} {a_right} 0 {0.5*c_gnd_pi:.4f}f")
                # Two identical adjacent aggressors switching in tandem -> 2 * c_coup_pi
                lines.append(f"Cc_L_{s}_{p} {n_left} {a_left} {c_coup_pi:.4f}f")
                lines.append(f"Cc_R_{s}_{p} {n_right} {a_right} {c_coup_pi:.4f}f")

        cur_v = f"v_s{s}_n{pi_sections_per_seg}"
        cur_a = f"a_s{s}_n{pi_sections_per_seg}"

    # Receiver load (matches k_opt input cap)
    lines.append(f"Xrx {cur_v} v_rx_out vdd_dut vss inv1x mult={k_opt}")
    lines.append("Cload v_rx_out 0 2f")

    trig_edge = "RISE=1"
    targ_edge = "FALL=1" if (n_rep % 2 == 1) else "RISE=1"
    lines.append(f".tran 1p {t_stop:.1f}p")
    lines.append(".control")
    lines.append("run")
    lines.append(f"meas tran t_delay TRIG v(v_in) VAL={half_vdd} {trig_edge} TARG v({cur_v}) VAL={half_vdd} {targ_edge}")
    lines.append(f"meas tran q_tot INTEG vdd_dut#branch FROM=100p TO={t_meas_end:.1f}p")
    lines.append(f"let e_cycle_pj = abs(q_tot) * {vdd} * 1e12")
    lines.append("print t_delay e_cycle_pj")
    lines.append("quit")
    lines.append(".endc")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def gen_3d_bond_grid_cir(
    pitch_um: float,
    vdd: float = 1.0,
    neighbor_mode: Literal["quiet", "opposite", "same"] = "quiet",
    bond_scale: float = 1.0,
) -> str:
    """Generate a 3x3 coupled 3D hybrid-bond (or microbump) SPICE testbench for ngspice.

    Center bond is victim; 4 axial neighbors + 4 diagonal neighbors couple via
    C_axial and C_diag on a 2D pad grid, plus M6 redistribution stub RC.
    """
    bond = hybrid_bond_parasitics(pitch_um, scale=bond_scale)
    pt = eval_3d_bond_analytical(pitch_um, vdd=vdd, signaling="full_swing", bond_scale=bond_scale)
    m6 = METAL_LAYERS_45NM["M6"]
    c_stub = m6.c_total_ff_per_um * bond.stub_len_um
    r_stub = m6.r_ohm_per_um * bond.stub_len_um

    c_load_est = bond.c_self_ff + 4 * bond.c_coup_axial_ff + 4 * bond.c_coup_diag_ff + c_stub + 2.0
    g_tot = max(1.5, c_load_est / 0.95)
    if g_tot <= 6.0:
        stages = [max(1.0, g_tot ** 0.5)]
    elif g_tot <= 28.0:
        stages = [1.0, g_tot ** 0.5]
    else:
        f = g_tot ** (1.0 / 3.0)
        stages = [1.0, f, f * f]

    t_pw = max(900.0, 4.0 * pt.delay_ps)
    t_per = 2.0 * t_pw
    t_stop = t_per + 80.0
    t_meas_end = t_per + 50.0
    half_vdd = 0.5 * vdd

    if neighbor_mode == "quiet":
        agg_src = "Vagg agg_in 0 DC 0"
    elif neighbor_mode == "opposite":
        agg_src = f"Vagg agg_in 0 PULSE({vdd} 0 150p 15p 15p {t_pw}p {t_per}p)"
    else:
        agg_src = f"Vagg agg_in 0 PULSE(0 {vdd} 150p 15p 15p {t_pw}p {t_per}p)"

    lines = [
        f"* 3D Bond 3x3 Grid Pitch={pitch_um}um Vdd={vdd}V mode={neighbor_mode}",
        BSIM4_45NM_MODELS,
        f"Vdd_dut vdd_dut 0 DC {vdd}",
        f"Vdd_aux vdd_aux 0 DC {vdd}",
        "Vss_gnd vss 0 DC 0",
        f"Vin_raw vin_raw 0 PULSE(0 {vdd} 150p 15p 15p {t_pw}p {t_per}p)",
        agg_src,
        "Xpre1 vin_raw vin_b vdd_aux vss inv1x mult=1",
        "Xpre2 vin_b v_in vdd_aux vss inv1x mult=1",
    ]

    cur = "v_in"
    for idx, mult in enumerate(stages):
        nxt = f"v_drv_{idx}"
        lines.append(f"Xdrv_{idx} {cur} {nxt} vdd_dut vss inv1x mult={mult:.2f}")
        cur = nxt

    # M-top stub + Cu-Cu bond R + self cap
    lines.append(f"Rstub_v {cur} v_pad_top {max(0.05, r_stub):.4f}")
    lines.append(f"Cstub_v v_pad_top 0 {0.5*c_stub:.4f}f")
    lines.append(f"Rbond_v v_pad_top v_pad_bot {max(0.05, bond.r_bond_ohm):.4f}")
    lines.append(f"Cself_v v_pad_bot 0 {bond.c_self_ff + 0.5*c_stub:.4f}f")

    # 4 axial + 4 diagonal neighbor pads
    if neighbor_mode == "quiet":
        lines.append(f"Cax_q v_pad_bot 0 {4.0*bond.c_coup_axial_ff:.4f}f")
        lines.append(f"Cdiag_q v_pad_bot 0 {4.0*bond.c_coup_diag_ff:.4f}f")
    else:
        lines.append("Xapre1 agg_in agg_b vdd_aux vss inv1x mult=1")
        lines.append("Xapre2 agg_b a_in vdd_aux vss inv1x mult=1")
        cur_a = "a_in"
        for idx, mult in enumerate(stages):
            nxt_a = f"a_drv_{idx}"
            lines.append(f"Xadrv_{idx} {cur_a} {nxt_a} vdd_aux vss inv1x mult={mult:.2f}")
            cur_a = nxt_a
        lines.append(f"Rstub_a {cur_a} a_pad {max(0.05, r_stub + bond.r_bond_ohm):.4f}")
        lines.append(f"Cax_c v_pad_bot a_pad {4.0*bond.c_coup_axial_ff:.4f}f")
        lines.append(f"Cdiag_c v_pad_bot a_pad {4.0*bond.c_coup_diag_ff:.4f}f")

    # Receiver (FO2 inverter)
    lines.append("Xrx v_pad_bot v_rx_out vdd_dut vss inv1x mult=2")
    lines.append("Cload v_rx_out 0 2f")

    inv_parity = (len(stages) + 1) % 2
    targ_edge = "FALL=1" if inv_parity == 1 else "RISE=1"
    lines.append(f".tran 1p {t_stop:.1f}p")
    lines.append(".control")
    lines.append("run")
    lines.append(f"meas tran t_delay TRIG v(v_in) VAL={half_vdd} RISE=1 TARG v(v_rx_out) VAL={half_vdd} {targ_edge}")
    lines.append(f"meas tran q_tot INTEG vdd_dut#branch FROM=100p TO={t_meas_end:.1f}p")
    lines.append(f"let e_cycle_pj = abs(q_tot) * {vdd} * 1e12")
    lines.append("print t_delay e_cycle_pj")
    lines.append("quit")
    lines.append(".endc")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def gen_low_swing_sa_link_cir(
    kind: Literal["2d_wire", "3d_bond"],
    param_um: float,
    vdd: float = 1.0,
    v_swing: float = 0.25,
    v_offset_mv: float = 20.0,
    layer_name: str = "M6",
) -> str:
    """Transistor-level Low-Swing Driver + Clocked PMOS-Input StrongARM Sense-Amp (ngspice).

    - Transmitter swings wire from 0V -> v_swing (e.g. 0.25V) using full-Vdd gate drive
      against a v_swing LDO rail (V_GS = 1.0 - 0.25 = 0.75V >> Vth -> fast strong inversion).
    - Wire energy drawn from Vdd LDO is exact E_wire = Q_rail * Vdd = C_w * Vdd * v_swing.
    - PMOS-input StrongARM latch (V_SG = 1.0 - 0.25 = 0.75V >> |Vthp|) compares rx_node
      against (0.5*v_swing - Vos), resolving rail-to-rail at out_p / out_n.
    """
    # Worst-case opposing input offset shrinks differential overdrive (fails as Vos -> 0.5*v_swing)
    v_ref = min(v_swing + 0.05, 0.5 * v_swing + (v_offset_mv * 1e-3))

    if kind == "2d_wire":
        layer = METAL_LAYERS_45NM[layer_name]
        n_pi = 6
        r_pi = (layer.r_ohm_per_um * param_um) / n_pi
        c_pi = (layer.c_total_ff_per_um * param_um) / n_pi
        rc_lines = []
        cur = "w_n0"
        for i in range(n_pi):
            nxt = f"w_n{i+1}"
            rc_lines.append(f"C_sa_{i}a {cur} 0 {0.5*c_pi:.4f}f")
            rc_lines.append(f"R_sa_{i} {cur} {nxt} {r_pi:.4f}")
            rc_lines.append(f"C_sa_{i}b {nxt} 0 {0.5*c_pi:.4f}f")
            cur = nxt
        rc_block = "\n".join(rc_lines)
        rx_node = cur
        tau_est_ps = 0.7 * (layer.r_ohm_per_um * layer.c_total_ff_per_um * 1e-3) * (param_um ** 2) * 0.5 + 100.0
    else:
        bond = hybrid_bond_parasitics(param_um)
        m6 = METAL_LAYERS_45NM["M6"]
        c_tot = bond.c_total_quiet_ff + m6.c_total_ff_per_um * bond.stub_len_um
        r_tot = bond.r_bond_ohm + m6.r_ohm_per_um * bond.stub_len_um
        rc_block = (
            f"C_sa_top w_n0 0 {0.5*c_tot:.4f}f\n"
            f"R_sa_hb w_n0 w_rx {max(0.05, r_tot):.4f}\n"
            f"C_sa_bot w_rx 0 {0.5*c_tot:.4f}f"
        )
        rx_node = "w_rx"
        tau_est_ps = 50.0

    t_strobe_ps = max(250.0, min(2500.0, 200.0 + 1.4 * tau_est_ps))
    t_eval_end = t_strobe_ps + 180.0
    t_end_ps = t_eval_end + 260.0
    half_vdd = 0.5 * vdd

    return f"""* Low-Swing Driver + PMOS-Input StrongARM Sense-Amp ({kind} param={param_um}um, Vswing={v_swing}V, Vos={v_offset_mv}mV)
{BSIM4_45NM_MODELS}
Vdd_sa vdd_sa 0 DC {vdd}
Vdd_sw vdd_sw 0 DC {v_swing}
Vss_gnd vss 0 DC 0

* Transmitter control: reset wire to 0 -> drive up to v_swing at t=150p -> reset back to 0 after eval
V_tx_up tx_up 0 PULSE(0 {vdd} 150p 12p 12p {t_eval_end - 160.0:.1f}p 8000p)
V_tx_dn tx_dn 0 PULSE({vdd} 0 140p 10p 10p {t_eval_end - 130.0:.1f}p 8000p)
V_ref v_ref_node 0 DC {v_ref}

* PMOS StrongARM clk_b: high (precharge SA to 0V) -> low at t_strobe_ps (evaluate!) -> high (re-precharge)
V_clkb_raw clkb_raw 0 PULSE(0 {vdd} {t_strobe_ps:.1f}p 12p 12p {t_eval_end - t_strobe_ps + 30.0:.1f}p 8000p)
Xclk_buf clkb_raw clkb vdd_sa vss inv1x mult=4

* Low-swing NMOS pull-up to vdd_sw (0.25V) and NMOS pull-down to GND
Mn_wup w_n0 tx_up vdd_sw vss nmos_45 l=45n w=4.0u
Mn_wdn w_n0 tx_dn vss vss nmos_45 l=45n w=4.0u

{rc_block}

* PMOS-Input StrongARM Clocked Sense-Amp Latch (powered by vdd_sa)
Mp_tail tail clkb vdd_sa vdd_sa pmos_45 l=45n w=3.2u
Mp_in_p d_p {rx_node} tail vdd_sa pmos_45 l=45n w=2.0u
Mp_in_n d_n v_ref_node tail vdd_sa pmos_45 l=45n w=2.0u

Mp_cc_p out_p out_n d_p vdd_sa pmos_45 l=45n w=1.2u
Mp_cc_n out_n out_p d_n vdd_sa pmos_45 l=45n w=1.2u

Mn_cc_p out_p out_n vss vss nmos_45 l=45n w=0.8u
Mn_cc_n out_n out_p vss vss nmos_45 l=45n w=0.8u

* NMOS precharge-to-GND devices (active when clkb=Vdd)
Mn_pre_dp d_p clkb vss vss nmos_45 l=45n w=0.8u
Mn_pre_dn d_n clkb vss vss nmos_45 l=45n w=0.8u
Mn_pre_op out_p clkb vss vss nmos_45 l=45n w=0.8u
Mn_pre_on out_n clkb vss vss nmos_45 l=45n w=0.8u

C_outp out_p 0 2f
C_outn out_n 0 2f

.tran 1p {t_end_ps:.1f}p
.control
run
* Since rx_node = v_swing > v_ref, Mp_in_n conducts MORE -> out_n rises to Vdd while out_p stays 0
meas tran t_delay TRIG v(tx_up) VAL={half_vdd} RISE=1 TARG v(out_n) VAL={half_vdd} RISE=1
meas tran q_sa INTEG vdd_sa#branch FROM=100p TO={t_end_ps - 10:.1f}p
meas tran q_sw INTEG vdd_sw#branch FROM=140p TO={t_eval_end:.1f}p
* Wire charge drawn from Vdd via LDO costs q_sw * Vdd; SA latch+clock costs q_sa * Vdd
let e_cycle_pj = (abs(q_sa) + abs(q_sw)) * {vdd} * 1e12
print t_delay e_cycle_pj
quit
.endc
.end
"""


def gen_25d_interposer_cir(
    length_um: float,
    vdd: float = 1.0,
    pi_sections: int = 6,
    tech: Tech45nm = Tech45nm(),
) -> str:
    """Generate a 2.5D passive silicon interposer + dual microbump SPICE testbench for ngspice."""
    pt = eval_25d_interposer_analytical(length_um, vdd=vdd, tech=tech)
    c_int_pi = (tech.interposer_c_ff_per_um * length_um) / pi_sections
    r_int_pi = (tech.interposer_r_ohm_per_um * length_um) / pi_sections
    c_load_est = 2.0 * tech.interposer_bump_c_ff + tech.interposer_c_ff_per_um * length_um + 4.0 * tech.c_in_1x_ff
    g_tot = max(4.0, c_load_est / tech.c_in_1x_ff)
    f = g_tot ** (1.0 / 3.0)
    stages = [1.0, f, f * f]

    t_pw = max(1400.0, 4.0 * pt.delay_ps)
    t_per = 2.0 * t_pw
    t_stop = t_per + 80.0
    t_meas_end = t_per + 50.0
    half_vdd = 0.5 * vdd

    lines = [
        f"* 2.5D Passive Silicon Interposer L={length_um}um Vdd={vdd}V",
        BSIM4_45NM_MODELS,
        f"Vdd_dut vdd_dut 0 DC {vdd}",
        f"Vdd_aux vdd_aux 0 DC {vdd}",
        "Vss_gnd vss 0 DC 0",
        f"Vin_raw vin_raw 0 PULSE(0 {vdd} 150p 20p 20p {t_pw:.1f}p {t_per:.1f}p)",
        "Xpre1 vin_raw vin_b vdd_aux vss inv1x mult=1",
        "Xpre2 vin_b v_in vdd_aux vss inv1x mult=1",
    ]
    cur = "v_in"
    for idx, mult in enumerate(stages):
        nxt = f"v_drv_{idx}"
        lines.append(f"Xdrv_{idx} {cur} {nxt} vdd_dut vss inv1x mult={mult:.2f}")
        cur = nxt

    # Microbump #1 -> Passive RDL pi-RC -> Microbump #2
    lines.append(f"Cb1 {cur} 0 {tech.interposer_bump_c_ff:.3f}f")
    lines.append(f"Rb1 {cur} int_n0 {tech.interposer_bump_r_ohm:.4f}")
    for i in range(pi_sections):
        n_l = f"int_n{i}"
        n_r = f"int_n{i+1}"
        lines.append(f"Ci_L_{i} {n_l} 0 {0.5*c_int_pi:.4f}f")
        lines.append(f"Ri_{i} {n_l} {n_r} {r_int_pi:.4f}")
        lines.append(f"Ci_R_{i} {n_r} 0 {0.5*c_int_pi:.4f}f")
    end_int = f"int_n{pi_sections}"
    lines.append(f"Rb2 {end_int} rx_pad {tech.interposer_bump_r_ohm:.4f}")
    lines.append(f"Cb2 rx_pad 0 {tech.interposer_bump_c_ff:.3f}f")
    lines.append("Xrx rx_pad v_rx_out vdd_dut vss inv1x mult=4")
    lines.append("Cload v_rx_out 0 2f")

    lines.append(f".tran 1p {t_stop:.1f}p")
    lines.append(".control")
    lines.append("run")
    # 3 TX stages + 1 RX stage = 4 inversions -> non-inverting RISE=1 -> RISE=1
    lines.append(f"meas tran t_delay TRIG v(v_in) VAL={half_vdd} RISE=1 TARG v(v_rx_out) VAL={half_vdd} RISE=1")
    lines.append(f"meas tran q_tot INTEG vdd_dut#branch FROM=100p TO={t_meas_end:.1f}p")
    lines.append(f"let e_cycle_pj = abs(q_tot) * {vdd} * 1e12")
    lines.append("print t_delay e_cycle_pj")
    lines.append("quit")
    lines.append(".endc")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def export_spectre_scs(
    kind: Literal["2d_wire", "3d_bond"],
    param_um: float,
    vdd: float = 1.0,
    layer_name: str = "M6",
) -> str:
    """Emit a clean Cadence Spectre (.scs) deck matching the ngspice topology.

    Swap the `model nch/pch` include with the Princeton 45nm PDK path on server runs.
    """
    if kind == "2d_wire":
        pt = eval_2d_wire_analytical(param_um, vdd=vdd, layer_name=layer_name)
        layer = METAL_LAYERS_45NM[layer_name]
        seg_len = param_um / pt.n_repeaters
        r_seg = layer.r_ohm_per_um * seg_len
        c_seg = layer.c_total_ff_per_um * seg_len
        return f"""// Cadence Spectre Calibration Deck: 2D {layer_name} Repeated Bus (L={param_um}um, Vdd={vdd}V)
simulator lang=spectre
global 0 vdd!
// TODO(Cadence): include your Princeton 45nm PDK models.scs here and map inv1x to PDK cells
parameters vdd={vdd} n_rep={pt.n_repeaters} k_opt={pt.repeater_size_x:.2f} r_seg={r_seg:.3f} c_seg={c_seg:.3f}f

Vdd (vdd! 0) vsource dc=vdd
Vin (v_in 0) vsource type=pulse val0=0 val1=vdd delay=150p rise=20p fall=20p width=1.5n period=3.2n

// Single representative repeater stage (multiply energy/delay by n_rep={pt.n_repeaters})
subckt wire_stage (in out)
  // Replace ideal_inv with 45nm PDK nmos/pmos sized to k_opt
  Rdrv (in drv_n) resistor r={5200.0/pt.repeater_size_x:.2f}
  Cpar (drv_n 0) capacitor c={pt.repeater_size_x*0.95:.3f}f
  Cw1 (drv_n mid) capacitor c={0.5*c_seg:.3f}f
  Rw (drv_n out) resistor r={r_seg:.3f}
  Cw2 (out 0) capacitor c={0.5*c_seg + pt.repeater_size_x*0.95:.3f}f
ends wire_stage

Xstage (v_in v_out) wire_stage
tran1 tran stop=3.5n
"""
    bond = hybrid_bond_parasitics(param_um)
    return f"""// Cadence Spectre Calibration Deck: 3D Hybrid Bond Link (pitch={param_um}um, Vdd={vdd}V)
simulator lang=spectre
global 0 vdd!
// TODO(Cadence): include your Princeton 45nm PDK models.scs + PEX extracted I/O cell view here
parameters vdd={vdd} r_hb={bond.r_bond_ohm:.3f} c_self={bond.c_self_ff:.3f}f c_coup={4*(bond.c_coup_axial_ff+bond.c_coup_diag_ff):.3f}f

Vdd (vdd! 0) vsource dc=vdd
Vin (v_in 0) vsource type=pulse val0=0 val1=vdd delay=150p rise=15p fall=15p width=1n period=2.2n
Rbond (v_in v_bot) resistor r=r_hb
Cself (v_bot 0) capacitor c=c_self
Ccoup (v_bot 0) capacitor c=c_coup
tran1 tran stop=2.5n
"""
