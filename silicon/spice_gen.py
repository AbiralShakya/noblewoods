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

CornerKind = Literal["TT_27C", "SS_85C", "FF_0C"]
SeqCaptureTopo = Literal["tg_ff", "tspc_ff", "pulsed_latch", "saff_rx"]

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


def get_bsim4_model_block(corner: CornerKind = "TT_27C") -> str:
    """Return 45nm BSIM4 (Level 54) model block + temperature card for TT_27C, SS_85C, or FF_0C.

    - `TT_27C`: nominal `BSIM4_45NM_MODELS` at `.temp 27` (`tnom=27`).
    - `SS_85C`: slow-slow hot (`vth0 += 0.045V` NMOS / `-0.045V` PMOS, `u0 *= 0.84`,
      `toxe *= 1.04`, `toxp *= 1.04`, `.temp 85`, `tnom=27`).
    - `FF_0C`: fast-fast cold (`vth0 -= 0.040V` NMOS / `+0.040V` PMOS, `u0 *= 1.14`,
      `toxe *= 0.96`, `toxp *= 0.96`, `.temp 0`, `tnom=27`).
    """
    if corner == "TT_27C":
        return f"{BSIM4_45NM_MODELS.rstrip()}\n.temp 27\n"

    if corner == "SS_85C":
        dvth_n, dvth_p = 0.045, -0.045
        u_scale = 0.84
        tox_scale = 1.04
        temp_c = 85
    elif corner == "FF_0C":
        dvth_n, dvth_p = -0.040, 0.040
        u_scale = 1.14
        tox_scale = 0.96
        temp_c = 0
    else:
        raise ValueError(f"Unsupported PVT corner: {corner!r}")

    toxe = 1.25e-9 * tox_scale
    toxp = 0.95e-9 * tox_scale
    toxm = toxe
    dtox = toxe - toxp
    block = BSIM4_45NM_MODELS
    block = block.replace(
        "toxe=1.25e-9 toxp=0.95e-9 toxm=1.25e-9 dtox=0.3e-9",
        f"toxe={toxe:.6e} toxp={toxp:.6e} toxm={toxm:.6e} dtox={dtox:.6e}",
    )
    block = block.replace("vth0=0.34", f"vth0={0.34 + dvth_n:.4f}")
    block = block.replace("vth0=-0.35", f"vth0={-0.35 + dvth_p:.4f}")
    block = block.replace("u0=0.042", f"u0={0.042 * u_scale:.6f}")
    block = block.replace("u0=0.019", f"u0={0.019 * u_scale:.6f}")
    return f"{block.rstrip()}\n.option tnom=27\n.temp {temp_c}\n"


def _corner_model_block(corner: CornerKind) -> str:
    """Keep default TT_27C netlists bit-identical to BSIM4_45NM_MODELS while supporting PVT corners."""
    return BSIM4_45NM_MODELS if corner == "TT_27C" else get_bsim4_model_block(corner)


def gen_fo4_calibration_cir(vdd: float = 1.0, corner: CornerKind = "TT_27C") -> str:
    """5-stage FO4 inverter chain to measure exact 45nm FO4 delay & 1x inverter switching energy."""
    half_vdd = 0.5 * vdd
    models = _corner_model_block(corner)
    return f"""* 45nm FO4 Calibration Testbench (Vdd={vdd}V, corner={corner})
{models}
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
    corner: CornerKind = "TT_27C",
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
        _corner_model_block(corner),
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
    corner: CornerKind = "TT_27C",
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
        _corner_model_block(corner),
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
    corner: CornerKind = "TT_27C",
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
{_corner_model_block(corner)}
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
    corner: CornerKind = "TT_27C",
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
        _corner_model_block(corner),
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


def _build_rc_channel(
    kind: Literal["2d_wire", "3d_bond"],
    param_um: float,
    layer_name: str = "M6",
    prefix: str = "w",
    n_pi: int = 6,
    dual_rail: bool = False,
) -> tuple[str, str, str, float, float]:
    """Build passive RC block for 2D distributed wire or 3D bond (+ optional complementary rail)."""
    if kind == "2d_wire":
        layer = METAL_LAYERS_45NM[layer_name]
        c_wire = layer.c_total_ff_per_um * param_um
        r_wire = layer.r_ohm_per_um * param_um
        r_pi = r_wire / n_pi
        c_pi = c_wire / n_pi
        lines = []
        cur_p, cur_n = f"{prefix}p_n0", f"{prefix}n_n0"
        if not dual_rail:
            cur_p = f"{prefix}_n0"
        for i in range(n_pi):
            nxt_p = f"{prefix}p_n{i+1}" if dual_rail else f"{prefix}_n{i+1}"
            lines.append(f"C_{prefix}p_{i}a {cur_p} 0 {0.5*c_pi:.4f}f")
            lines.append(f"R_{prefix}p_{i} {cur_p} {nxt_p} {r_pi:.4f}")
            lines.append(f"C_{prefix}p_{i}b {nxt_p} 0 {0.5*c_pi:.4f}f")
            if dual_rail:
                nxt_n = f"{prefix}n_n{i+1}"
                lines.append(f"C_{prefix}n_{i}a {cur_n} 0 {0.5*c_pi:.4f}f")
                lines.append(f"R_{prefix}n_{i} {cur_n} {nxt_n} {r_pi:.4f}")
                lines.append(f"C_{prefix}n_{i}b {nxt_n} 0 {0.5*c_pi:.4f}f")
                cur_n = nxt_n
            cur_p = nxt_p
        tau_wire = 0.5 * r_wire * c_wire * 1e-3
        return "\n".join(lines), cur_p, cur_n, c_wire, tau_wire

    if kind == "3d_bond":
        bond = hybrid_bond_parasitics(param_um)
        m6 = METAL_LAYERS_45NM["M6"]
        c_wire = bond.c_total_quiet_ff + m6.c_total_ff_per_um * bond.stub_len_um
        r_tot = max(0.05, bond.r_bond_ohm + m6.r_ohm_per_um * bond.stub_len_um)
        p_in = f"{prefix}p_n0" if dual_rail else f"{prefix}_n0"
        p_out = f"{prefix}p_rx" if dual_rail else f"{prefix}_rx"
        lines = [
            f"C_{prefix}p_top {p_in} 0 {0.5*c_wire:.4f}f",
            f"R_{prefix}p_hb {p_in} {p_out} {r_tot:.4f}",
            f"C_{prefix}p_bot {p_out} 0 {0.5*c_wire:.4f}f",
        ]
        n_out = f"{prefix}n_rx"
        if dual_rail:
            lines += [
                f"C_{prefix}n_top {prefix}n_n0 0 {0.5*c_wire:.4f}f",
                f"R_{prefix}n_hb {prefix}n_n0 {n_out} {r_tot:.4f}",
                f"C_{prefix}n_bot {n_out} 0 {0.5*c_wire:.4f}f",
            ]
        tau_wire = max(5.0, r_tot * c_wire * 1e-3)
        return "\n".join(lines), p_out, n_out, c_wire, tau_wire

    raise ValueError(f"Unsupported interconnect kind: {kind}")


def gen_hiraki95_charge_sharing_cir(
    kind: Literal["2d_wire", "3d_bond"],
    param_um: float,
    vdd: float = 1.0,
    n_cs_stages: int = 3,
    layer_name: str = "M6",
    corner: CornerKind = "TT_27C",
) -> str:
    """Hiraki95 switched-capacitor charge-sharing step-down driver + clocked latch RX (ngspice).

    Models `n_cs_stages` pump capacitors charged in series from `Vdd` during `phi_chg`
    and switched in parallel onto the interconnect via 45nm CMOS transmission gates during
    `phi_drv`, achieving `V_swing ~ Vdd/(n_cs+1)` without an external LDO rail. Runs two
    full cycles and measures steady-state Cycle 2 delay and energy.
    """
    n_cs = max(1, int(n_cs_stages))
    rc_block, rx_node, _, c_wire, tau_wire = _build_rc_channel(
        kind=kind, param_um=param_um, layer_name=layer_name, prefix="w", dual_rail=False
    )

    c_p = max(12.0, 1.15 * c_wire)
    sw_mult = max(1.0, min(10.0, (c_p / 50.0) ** 0.55))
    vdd_scale = (1.0 / max(vdd, 0.5)) ** 1.45

    r_drv_eff = (1800.0 / (n_cs * sw_mult)) * vdd_scale
    tau_eff = (0.8 * tau_wire * vdd_scale) + r_drv_eff * c_wire * 1e-3

    t_chg = max(180.0, 2.5 * (1800.0 / sw_mult) * (c_p / n_cs) * 1e-3) * vdd_scale
    t_drv = max(180.0, 2.2 * tau_eff + 80.0 * vdd_scale)
    t_rst = max(140.0, 1.4 * tau_eff + 40.0 * vdd_scale)
    t_gap = 25.0
    t_cyc = t_chg + t_gap + t_drv + t_gap + t_rst + t_gap
    t_end = 2.0 * t_cyc + 50.0

    t_chg_start = 20.0
    t_drv_start = t_chg_start + t_chg + t_gap
    t_strobe_off = min(max(55.0 * vdd_scale, 1.35 * tau_eff + 30.0 * vdd_scale), t_drv - 60.0)
    t_strobe_start = t_drv_start + t_strobe_off
    t_rst_start = t_drv_start + t_drv + t_gap

    c2_off = t_cyc
    c2_drv_start = c2_off + t_drv_start
    c2_meas_start = c2_off + 10.0
    c2_meas_end = 2.0 * t_cyc + 10.0

    v_swing_exp = vdd / (n_cs + 1.0)
    v_ref = 0.5 * v_swing_exp
    half_vdd = 0.5 * vdd
    buf_mult = max(1.0, sw_mult * 0.5)

    tg_lines = []
    for k in range(n_cs):
        top, bot = f"cp_top_{k}", f"cp_bot_{k}"
        tg_lines.append(f"Cp_{k} {top} {bot} {c_p:.4f}f")
        tg_lines.append(f"Mn_pbot_{k} {bot} phi_drv vss vss nmos_45 l=45n w={sw_mult*360e-9:.3e}")
        tg_lines.append(f"Xtg_pdrv_{k} {top} w_n0 phi_drv phi_drv_b vdd_drv vss tg_sw mult={sw_mult:.2f}")

    tg_lines.append(f"Mp_stop cp_top_0 phi_chg_b vdd_drv vdd_drv pmos_45 l=45n w={sw_mult*540e-9:.3e}")
    for k in range(n_cs - 1):
        tg_lines.append(f"Xtg_ser_{k} cp_bot_{k} cp_top_{k+1} phi_chg phi_chg_b vdd_drv vss tg_sw mult={sw_mult:.2f}")
    tg_lines.append(f"Mn_sbot cp_bot_{n_cs-1} phi_chg vss vss nmos_45 l=45n w={sw_mult*360e-9:.3e}")
    pump_block = "\n".join(tg_lines)

    return f"""* Hiraki95 Charge-Sharing Bus ({kind} param={param_um}um, Vdd={vdd}V, n_cs={n_cs})
{_corner_model_block(corner)}
.subckt tg_sw a b en enb vdd vss mult=1
Mn a en b vss nmos_45 l=45n w='mult*180n' ad='mult*180n*120n' as='mult*180n*120n' pd='2*(mult*180n+120n)' ps='2*(mult*180n+120n)'
Mp a enb b vdd pmos_45 l=45n w='mult*360n' ad='mult*360n*120n' as='mult*360n*120n' pd='2*(mult*360n+120n)' ps='2*(mult*360n+120n)'
.ends tg_sw

Vdd_drv vdd_drv 0 DC {vdd}
Vdd_rx vdd_rx 0 DC {vdd}
Vss_gnd vss 0 DC 0
V_ref v_ref_node 0 DC {v_ref:.4f}

V_chg phi_chg_raw 0 PULSE(0 {vdd} {t_chg_start:.1f}p 10p 10p {t_chg:.1f}p {t_cyc:.1f}p)
Xchg_b phi_chg_raw phi_chg_b vdd_drv vss inv1x mult={buf_mult:.2f}
Xchg_d phi_chg_b phi_chg vdd_drv vss inv1x mult={buf_mult:.2f}

V_drv phi_drv_raw 0 PULSE(0 {vdd} {t_drv_start:.1f}p 10p 10p {t_drv:.1f}p {t_cyc:.1f}p)
Xdrv_b phi_drv_raw phi_drv_b vdd_drv vss inv1x mult={buf_mult:.2f}
Xdrv_d phi_drv_b phi_drv vdd_drv vss inv1x mult={buf_mult:.2f}

V_rst phi_rst_raw 0 PULSE(0 {vdd} {t_rst_start:.1f}p 10p 10p {t_rst:.1f}p {t_cyc:.1f}p)
Xrst_1 phi_rst_raw phi_rst_b vdd_drv vss inv1x mult=1
Xrst_2 phi_rst_b phi_rst vdd_drv vss inv1x mult={buf_mult:.2f}

V_clkb clkb_raw 0 PULSE(0 {vdd} {t_strobe_start:.1f}p 10p 10p {t_drv - t_strobe_off + 20.0:.1f}p {t_cyc:.1f}p)
Xclk_buf clkb_raw clkb vdd_rx vss inv1x mult=3

{pump_block}
Mn_wrst w_n0 phi_rst vss vss nmos_45 l=45n w={max(1.0, sw_mult)*500e-9:.3e}

{rc_block}

* Receiver PMOS-input clocked comparator/latch
Mp_tail tail clkb vdd_rx vdd_rx pmos_45 l=45n w=2.4u
Mp_in_p d_p {rx_node} tail vdd_rx pmos_45 l=45n w=1.6u
Mp_in_n d_n v_ref_node tail vdd_rx pmos_45 l=45n w=1.6u
Mp_cc_p out_p out_n d_p vdd_rx pmos_45 l=45n w=1.0u
Mp_cc_n out_n out_p d_n vdd_rx pmos_45 l=45n w=1.0u
Mn_cc_p out_p out_n vss vss nmos_45 l=45n w=0.7u
Mn_cc_n out_n out_p vss vss nmos_45 l=45n w=0.7u
Mn_pre_dp d_p clkb vss vss nmos_45 l=45n w=0.6u
Mn_pre_dn d_n clkb vss vss nmos_45 l=45n w=0.6u
Mn_pre_op out_p clkb vss vss nmos_45 l=45n w=0.6u
Mn_pre_on out_n clkb vss vss nmos_45 l=45n w=0.6u
C_outp out_p 0 2f
C_outn out_n 0 2f

.tran 2p {t_end:.1f}p
.control
run
meas tran v_rx_max MAX v({rx_node}) FROM={c2_drv_start:.1f}p TO={c2_drv_start + t_drv:.1f}p
meas tran t_delay TRIG v(phi_drv) VAL={half_vdd} RISE=2 TARG v(out_n) VAL={half_vdd} RISE=2
meas tran q_drv INTEG vdd_drv#branch FROM={c2_meas_start:.1f}p TO={c2_meas_end:.1f}p
meas tran q_rx INTEG vdd_rx#branch FROM={c2_meas_start:.1f}p TO={c2_meas_end:.1f}p
let e_drv_pj = abs(q_drv) * {vdd} * 1e12
let e_rx_pj = abs(q_rx) * {vdd} * 1e12
let e_cycle_pj = e_drv_pj + e_rx_pj
print v_rx_max t_delay e_drv_pj e_rx_pj e_cycle_pj
quit
.endc
.end
"""


def gen_zhang98_reduced_activity_cir(
    kind: Literal["2d_wire", "3d_bond"],
    param_um: float,
    vdd: float = 1.0,
    v_swing: float = 0.30,
    layer_name: str = "M6",
    corner: CornerKind = "TT_27C",
) -> str:
    """Zhang98 unclocked dual-rail pseudo-differential skewed-keeper reduced-activity link (ngspice).

    `v_swing` defaults to 0.30 (interpreted as `0.30 * vdd` when left at the 0.30 nominal ratio,
    or exact voltage in Volts when explicitly overridden). Avoids clocked StrongARM tail-precharge
    energy via an unclocked wide-NMOS / skewed cross-coupled PMOS keeper level-restoring RX.
    """
    v_sw = v_swing * vdd if abs(v_swing - 0.30) < 1e-9 else v_swing
    rc_block, rx_p, rx_n, c_wire, tau_wire = _build_rc_channel(
        kind=kind, param_um=param_um, layer_name=layer_name, prefix="w", dual_rail=True
    )

    drv_w_um = max(0.8, min(6.0, 0.8 + c_wire / 150.0))
    vdd_scale = (1.0 / max(vdd, 0.5)) ** 1.6
    t_pw = max(700.0, 2.8 * (tau_wire + 50.0)) * vdd_scale
    t_per = 2.0 * t_pw
    t_end = 2.0 * t_per + 50.0
    c2_start = 100.0 + t_per
    c2_end = 100.0 + 2.0 * t_per
    half_vdd = 0.5 * vdd

    return f"""* Zhang98 Pseudo-Differential Reduced-Activity ({kind} param={param_um}um, Vdd={vdd}V, Vsw={v_sw:.3f}V)
{_corner_model_block(corner)}
Vdd_rx vdd_rx 0 DC {vdd}
Vdd_sw vdd_sw 0 DC {v_sw:.4f}
Vdd_aux vdd_aux 0 DC {vdd}
Vss_gnd vss 0 DC 0

Vin_raw vin_raw 0 PULSE(0 {vdd} 150p 12p 12p {t_pw:.1f}p {t_per:.1f}p)
Xpre_b vin_raw din_b vdd_aux vss inv1x mult=2
Xpre_t din_b din_t vdd_aux vss inv1x mult=2

* Complementary reduced-swing NMOS push-pull drivers
Mn_p_up wp_n0 din_t vdd_sw vss nmos_45 l=45n w={drv_w_um:.2f}u
Mn_p_dn wp_n0 din_b vss vss nmos_45 l=45n w={drv_w_um:.2f}u
Mn_n_up wn_n0 din_b vdd_sw vss nmos_45 l=45n w={drv_w_um:.2f}u
Mn_n_dn wn_n0 din_t vss vss nmos_45 l=45n w={drv_w_um:.2f}u

{rc_block}

* Unclocked pseudo-differential skewed keeper level-restoring RX
Mn_rx_p out_b {rx_p} vss vss nmos_45 l=45n w=1.6u
Mn_rx_n out_t {rx_n} vss vss nmos_45 l=45n w=1.6u
Mp_keep_p out_b out_t vdd_rx vdd_rx pmos_45 l=90n w=180n
Mp_keep_n out_t out_b vdd_rx vdd_rx pmos_45 l=90n w=180n

Xrx_buf out_b v_rx_out vdd_rx vss inv1x mult=1
Cload v_rx_out 0 2f

.tran 2p {t_end:.1f}p
.control
run
meas tran t_delay TRIG v(din_t) VAL={half_vdd} RISE=2 TARG v(v_rx_out) VAL={half_vdd} RISE=2
meas tran q_rx INTEG vdd_rx#branch FROM={c2_start:.1f}p TO={c2_end:.1f}p
meas tran q_sw INTEG vdd_sw#branch FROM={c2_start:.1f}p TO={c2_end:.1f}p
let e_rx_pj = abs(q_rx) * {vdd} * 1e12
let e_sw_pj = abs(q_sw) * {vdd} * 1e12
let e_cycle_pj = e_rx_pj + e_sw_pj
print t_delay e_rx_pj e_sw_pj e_cycle_pj
quit
.endc
.end
"""


def gen_domino_coupling_cir(
    kind: Literal["2d_wire", "3d_bond"],
    param_um: float,
    vdd: float = 1.0,
    keeper_ratio: float = 0.15,
    coupling_aggressors_opp: bool = True,
    layer_name: str = "M8",
    corner: CornerKind = "TT_27C",
) -> str:
    """45nm BSIM4 Domino logic capacitive-coupling & Vdd-margin testbench (ngspice).

    Instantiates two identical Domino + interconnect lanes:
    - Noise lane (victim TX held at DC 0; optional opposing coupled aggressors toggle during eval)
      measuring `v_dyn_min`, normalized droop `(vdd - v_dyn_min)/vdd`, and `v_out_glitch_max`.
    - Active lane (victim toggles 0->Vdd->0 during eval) measuring `t_delay` and `e_cycle_010_pj`
      (explicitly including per-instance `phi` clock precharge/footer load).
    """
    if kind == "2d_wire":
        layer = METAL_LAYERS_45NM[layer_name]
        n_pi = 6
        r_wire = layer.r_ohm_per_um * param_um
        c_gnd = layer.c_gnd_ff_per_um * param_um
        c_coup = 2.0 * layer.c_coup_each_ff_per_um * param_um
        r_pi = r_wire / n_pi
        cg_pi = c_gnd / n_pi
        cc_pi = c_coup / n_pi
        tx_mult = max(2.0, min(12.0, (c_gnd + c_coup) / 60.0))
        agg_mult = max(tx_mult * 2.0, 20.0)
        tau_est = 0.5 * r_wire * (c_gnd + c_coup) * 1e-3 + (4230.0 / tx_mult) * (c_gnd + c_coup) * 1e-3
        lambda_coup = c_coup / max(c_gnd + c_coup, 1e-6)

        def _rc(pfx: str) -> tuple[str, str]:
            lines = []
            cur_v, cur_a = f"{pfx}_vn0", f"{pfx}_an0"
            for i in range(n_pi):
                nxt_v, nxt_a = f"{pfx}_vn{i+1}", f"{pfx}_an{i+1}"
                lines.append(f"Cv_{pfx}_{i}a {cur_v} 0 {0.5*cg_pi:.4f}f")
                lines.append(f"Rv_{pfx}_{i} {cur_v} {nxt_v} {r_pi:.4f}")
                lines.append(f"Cv_{pfx}_{i}b {nxt_v} 0 {0.5*cg_pi:.4f}f")
                if coupling_aggressors_opp:
                    lines.append(f"Ca_{pfx}_{i}a {cur_a} 0 {0.5*cg_pi:.4f}f")
                    lines.append(f"Ra_{pfx}_{i} {cur_a} {nxt_a} {r_pi:.4f}")
                    lines.append(f"Ca_{pfx}_{i}b {nxt_a} 0 {0.5*cg_pi:.4f}f")
                    lines.append(f"Cc_{pfx}_{i}a {cur_v} {cur_a} {0.5*cc_pi:.4f}f")
                    lines.append(f"Cc_{pfx}_{i}b {nxt_v} {nxt_a} {0.5*cc_pi:.4f}f")
                else:
                    lines.append(f"Ccq_{pfx}_{i}a {cur_v} 0 {0.5*cc_pi:.4f}f")
                    lines.append(f"Ccq_{pfx}_{i}b {nxt_v} 0 {0.5*cc_pi:.4f}f")
                cur_v, cur_a = nxt_v, nxt_a
            return "\n".join(lines), cur_v

    elif kind == "3d_bond":
        bond = hybrid_bond_parasitics(param_um)
        m6 = METAL_LAYERS_45NM["M6"]
        c_stub = m6.c_total_ff_per_um * bond.stub_len_um
        r_tot = max(0.05, bond.r_bond_ohm + m6.r_ohm_per_um * bond.stub_len_um)
        c_gnd = bond.c_self_ff + c_stub
        c_coup = 4.0 * (bond.c_coup_axial_ff + bond.c_coup_diag_ff)
        tx_mult = max(1.5, min(12.0, 0.35 * (c_gnd + c_coup) / 0.89))
        agg_mult = max(tx_mult * 2.0, 6.0)
        tau_est = (4230.0 / tx_mult + r_tot) * (c_gnd + c_coup) * 1e-3 + 20.0
        lambda_coup = c_coup / max(c_gnd + c_coup, 1e-6)

        def _rc(pfx: str) -> tuple[str, str]:
            lines = [
                f"Cv_top_{pfx} {pfx}_vn0 0 {0.5*c_gnd:.4f}f",
                f"Rv_hb_{pfx} {pfx}_vn0 {pfx}_vrx {r_tot:.4f}",
                f"Cv_bot_{pfx} {pfx}_vrx 0 {0.5*c_gnd:.4f}f",
            ]
            if coupling_aggressors_opp:
                lines += [
                    f"Ra_hb_{pfx} {pfx}_an0 {pfx}_arx {r_tot:.4f}",
                    f"Ca_top_{pfx} {pfx}_an0 0 {0.5*c_gnd:.4f}f",
                    f"Cc_hb_{pfx} {pfx}_vrx {pfx}_arx {c_coup:.4f}f",
                ]
            else:
                lines.append(f"Ccq_hb_{pfx} {pfx}_vrx 0 {c_coup:.4f}f")
            return "\n".join(lines), f"{pfx}_vrx"
    else:
        raise ValueError(f"Unsupported interconnect kind: {kind}")

    rc_noise, rx_noise = _rc("nz")
    rc_act, rx_act = _rc("ac")

    vdd_scale = (1.0 / max(vdd, 0.5)) ** 1.4
    t_pre = max(200.0, 1.5 * tau_est) * vdd_scale
    t_eval = max(450.0, 3.2 * tau_est) * vdd_scale
    t_per = t_pre + t_eval + 120.0
    t_end = t_per + 60.0

    t_agg = t_pre + 40.0 * vdd_scale
    t_dyn_agg = t_agg + 0.35 * tau_est * vdd_scale
    t_act_in = t_pre + 30.0 * vdd_scale
    half_vdd = 0.5 * vdd

    w_eval_um = 1.44
    w_keep_um = max(0.06, keeper_ratio * w_eval_um)
    c_dyn_coup_ff = 2.4 * (lambda_coup / 0.56)

    if coupling_aggressors_opp:
        agg_block_nz = f"""
V_nz_agg nz_agg_raw 0 PULSE(0 {vdd} {t_agg:.1f}p 12p 12p {t_eval:.1f}p {t_per:.1f}p)
Xnz_apre nz_agg_raw nz_agg_b vdd_aux vss inv1x mult=2
Xnz_atx nz_agg_b nz_an0 vdd_aux vss inv1x mult={agg_mult:.2f}
V_dyn_agg nz_dyn_agg 0 PULSE({vdd} 0 {t_dyn_agg:.1f}p 12p 12p {t_eval:.1f}p {t_per:.1f}p)
Cdyn_coup nz_dyn nz_dyn_agg {c_dyn_coup_ff:.3f}f
"""
        agg_block_ac = f"""
V_ac_agg ac_agg_raw 0 PULSE({vdd} 0 {t_act_in:.1f}p 12p 12p {t_eval:.1f}p {t_per:.1f}p)
Xac_apre ac_agg_raw ac_agg_b vdd_aux vss inv1x mult=2
Xac_atx ac_agg_b ac_an0 vdd_aux vss inv1x mult={agg_mult:.2f}
"""
    else:
        agg_block_nz = f"Ra_nz_q nz_an0 0 1\nCdyn_q nz_dyn 0 {c_dyn_coup_ff:.3f}f\n"
        agg_block_ac = "Ra_ac_q ac_an0 0 1\n"

    return f"""* 45nm Domino Logic Capacitive-Coupling & Vdd Margin ({kind} param={param_um}um, Vdd={vdd}V, keeper={keeper_ratio}, opp={coupling_aggressors_opp})
{_corner_model_block(corner)}
.subckt inv_hiskew in out vdd vss mult=1
Mp out in vdd vdd pmos_45 l=45n w='mult*720n' ad='mult*720n*120n' as='mult*720n*120n' pd='2*(mult*720n+120n)' ps='2*(mult*720n+120n)'
Mn out in vss vss nmos_45 l=45n w='mult*120n' ad='mult*120n*120n' as='mult*120n*120n' pd='2*(mult*120n+120n)' ps='2*(mult*120n+120n)'
.ends inv_hiskew

Vdd_dom vdd_dom 0 DC {vdd}
Vdd_aux vdd_aux 0 DC {vdd}
Vdd_nz vdd_nz 0 DC {vdd}
Vss_gnd vss 0 DC 0

* Separate per-lane clock drivers so Vdd_dom measures single-lane active Domino energy cleanly
V_phi_nz phi_nz_raw 0 PULSE(0 {vdd} {t_pre:.1f}p 12p 12p {t_eval:.1f}p {t_per:.1f}p)
Xphi_nz1 phi_nz_raw phi_nz_b vdd_nz vss inv1x mult=1
Xphi_nz2 phi_nz_b phi_nz vdd_nz vss inv1x mult=2

V_phi_ac phi_ac_raw 0 PULSE(0 {vdd} {t_pre:.1f}p 12p 12p {t_eval:.1f}p {t_per:.1f}p)
Xphi_ac1 phi_ac_raw phi_ac_b vdd_dom vss inv1x mult=1
Xphi_ac2 phi_ac_b phi_ac vdd_dom vss inv1x mult=2

* --- INSTANCE 1: NOISE / DROOP (Victim TX holds DC 0; Aggressors toggle opposing) ---
V_nz_txin nz_tx_in 0 DC {vdd}
Xnz_tx nz_tx_in nz_vn0 vdd_nz vss inv1x mult={tx_mult:.2f}
{agg_block_nz}
{rc_noise}

Mp_nz_pre nz_dyn phi_nz vdd_nz vdd_nz pmos_45 l=45n w=0.72u
Mn_nz_eval nz_dyn {rx_noise} nz_foot vss nmos_45 l=45n w={w_eval_um:.3f}u
Mn_nz_foot nz_foot phi_nz vss vss nmos_45 l=45n w={w_eval_um:.3f}u
Xnz_z nz_dyn nz_z_out vdd_nz vss inv_hiskew mult=1
Mp_nz_keep nz_dyn nz_z_out vdd_nz vdd_nz pmos_45 l=45n w={w_keep_um:.3f}u
Cload_nz nz_z_out 0 2f

* --- INSTANCE 2: ACTIVE SWITCHING CYCLE (Victim 0->Vdd->0 during eval) ---
V_ac_in ac_raw 0 PULSE(0 {vdd} {t_act_in:.1f}p 12p 12p {t_eval - 40.0:.1f}p {t_per:.1f}p)
Xac_pre ac_raw ac_tx_in vdd_aux vss inv1x mult=2
Xac_tx ac_tx_in ac_vn0 vdd_dom vss inv1x mult={tx_mult:.2f}
{agg_block_ac}
{rc_act}

Mp_ac_pre ac_dyn phi_ac vdd_dom vdd_dom pmos_45 l=45n w=0.72u
Mn_ac_eval ac_dyn {rx_act} ac_foot vss nmos_45 l=45n w={w_eval_um:.3f}u
Mn_ac_foot ac_foot phi_ac vss vss nmos_45 l=45n w={w_eval_um:.3f}u
Xac_z ac_dyn ac_z_out vdd_dom vss inv_hiskew mult=1
Mp_ac_keep ac_dyn ac_z_out vdd_dom vdd_dom pmos_45 l=45n w={w_keep_um:.3f}u
Cload_ac ac_z_out 0 2f

.tran 1p {t_end:.1f}p
.control
run
meas tran v_rx_glitch_max MAX v({rx_noise}) FROM={t_pre:.1f}p TO={t_pre + t_eval:.1f}p
meas tran v_dyn_min MIN v(nz_dyn) FROM={t_pre:.1f}p TO={t_pre + t_eval:.1f}p
meas tran v_out_glitch_max MAX v(nz_z_out) FROM={t_pre:.1f}p TO={t_pre + t_eval:.1f}p
meas tran t_delay TRIG v(ac_tx_in) VAL={half_vdd} FALL=1 TARG v(ac_z_out) VAL={half_vdd} RISE=1
meas tran q_dom INTEG vdd_dom#branch FROM=5p TO={t_end - 10:.1f}p
meas tran q_nz INTEG vdd_nz#branch FROM=5p TO={t_end - 10:.1f}p
let droop_frac = ({vdd} - v_dyn_min) / {vdd}
let e_cycle_010_pj = abs(q_dom) * {vdd} * 1e12
let e_idle_cycle_pj = abs(q_nz) * {vdd} * 1e12
print v_rx_glitch_max v_dyn_min droop_frac v_out_glitch_max t_delay e_cycle_010_pj e_idle_cycle_pj
quit
.endc
.end
"""


def export_spectre_scs(
    kind: Literal[
        "2d_wire",
        "3d_bond",
        "25d_interposer",
        "low_swing_sa",
        "hiraki95_cs",
        "domino_coupling",
    ],
    param_um: float,
    vdd: float = 1.0,
    layer_name: str = "M6",
    sub_kind: Optional[Literal["2d_wire", "3d_bond"]] = None,
) -> str:
    """Emit a clean Cadence Spectre (.scs) deck matching the ngspice topology.

    Supports `2d_wire`, `3d_bond`, `25d_interposer`, `low_swing_sa`, `hiraki95_cs`,
    and `domino_coupling`. When `sub_kind` is None on receiver/domino kinds, parameters
    `<= 50 um` map to `3d_bond` and `> 50 um` map to `2d_wire`.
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
    if kind == "3d_bond":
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
    if kind == "25d_interposer":
        tech = Tech45nm()
        c_int = tech.interposer_c_ff_per_um * param_um
        r_int = tech.interposer_r_ohm_per_um * param_um
        return f"""// Cadence Spectre Calibration Deck: 2.5D Passive Silicon Interposer (L={param_um}um, Vdd={vdd}V)
simulator lang=spectre
global 0 vdd!
// TODO(Cadence): include your Princeton 45nm PDK models.scs here and instantiate 3-stage TX + 4x RX cells
parameters vdd={vdd} r_bump={tech.interposer_bump_r_ohm:.3f} c_bump={tech.interposer_bump_c_ff:.3f}f r_int={r_int:.3f} c_int={c_int:.3f}f

Vdd (vdd! 0) vsource dc=vdd
Vin (v_in 0) vsource type=pulse val0=0 val1=vdd delay=150p rise=20p fall=20p width=1.8n period=3.8n

Rb1 (v_in n1) resistor r=r_bump
Cb1 (n1 0) capacitor c=c_bump
Ci1 (n1 0) capacitor c={0.5*c_int:.3f}f
Rint (n1 n2) resistor r=r_int
Ci2 (n2 0) capacitor c={0.5*c_int:.3f}f
Rb2 (n2 v_out) resistor r=r_bump
Cb2 (v_out 0) capacitor c=c_bump
tran1 tran stop=4.0n
"""

    eff_sub = sub_kind if sub_kind is not None else ("3d_bond" if param_um <= 50.0 else "2d_wire")
    if eff_sub == "2d_wire":
        layer = METAL_LAYERS_45NM[layer_name]
        r_wire = layer.r_ohm_per_um * param_um
        c_gnd = layer.c_gnd_ff_per_um * param_um
        c_coup = 2.0 * layer.c_coup_each_ff_per_um * param_um
        c_tot = c_gnd + c_coup
    else:
        bond = hybrid_bond_parasitics(param_um)
        m6 = METAL_LAYERS_45NM["M6"]
        r_wire = bond.r_bond_ohm + m6.r_ohm_per_um * bond.stub_len_um
        c_gnd = bond.c_self_ff + m6.c_total_ff_per_um * bond.stub_len_um
        c_coup = 4.0 * (bond.c_coup_axial_ff + bond.c_coup_diag_ff)
        c_tot = c_gnd + c_coup

    if kind == "low_swing_sa":
        v_sw = 0.25 * vdd
        return f"""// Cadence Spectre Calibration Deck: Low-Swing + Clocked StrongARM SA ({eff_sub}, param={param_um}um, Vdd={vdd}V)
simulator lang=spectre
global 0 vdd!
// TODO(Cadence): include your Princeton 45nm PDK models.scs and map TX/StrongARM SA subckt
parameters vdd={vdd} v_swing={v_sw:.4f} v_ref={0.5*v_sw + 0.02:.4f} r_ch={r_wire:.3f} c_ch={c_tot:.3f}f

Vdd (vdd! 0) vsource dc=vdd
Vsw (vdd_sw 0) vsource dc=v_swing
Vref (v_ref 0) vsource dc=v_ref
Vtx (tx_in 0) vsource type=pulse val0=0 val1=vdd delay=150p rise=15p fall=15p width=1.2n period=3.0n
Vclkb (clkb 0) vsource type=pulse val0=vdd val1=0 delay=500p rise=15p fall=15p width=400p period=3.0n

Rsw_drv (tx_in w_n0) resistor r=180
Cw1 (w_n0 0) capacitor c={0.5*c_tot:.3f}f
Rw (w_n0 w_rx) resistor r=r_ch
Cw2 (w_rx 0) capacitor c={0.5*c_tot:.3f}f
tran1 tran stop=3.2n
"""

    if kind == "hiraki95_cs":
        n_cs = 3
        c_p = max(12.0, 1.15 * c_tot)
        v_sw = vdd / (n_cs + 1.0)
        return f"""// Cadence Spectre Calibration Deck: Hiraki95 Charge-Sharing Bus ({eff_sub}, param={param_um}um, Vdd={vdd}V, n_cs={n_cs})
simulator lang=spectre
global 0 vdd!
// TODO(Cadence): include your Princeton 45nm PDK models.scs and instantiate 45nm TGs + clocked latch
parameters vdd={vdd} n_cs={n_cs} c_pump={c_p:.3f}f v_swing_est={v_sw:.4f} r_ch={r_wire:.3f} c_ch={c_tot:.3f}f

Vdd (vdd! 0) vsource dc=vdd
Vphi_chg (phi_chg 0) vsource type=pulse val0=0 val1=vdd delay=20p rise=10p fall=10p width=400p period=2.0n
Vphi_drv (phi_drv 0) vsource type=pulse val0=0 val1=vdd delay=445p rise=10p fall=10p width=600p period=2.0n

Cp0 (cp_top0 0) capacitor c=c_pump
Cp1 (cp_top1 0) capacitor c=c_pump
Cp2 (cp_top2 0) capacitor c=c_pump
Cw1 (w_n0 0) capacitor c={0.5*c_tot:.3f}f
Rw (w_n0 w_rx) resistor r=r_ch
Cw2 (w_rx 0) capacitor c={0.5*c_tot:.3f}f
tran1 tran stop=4.2n
"""

    if kind == "domino_coupling":
        lambda_c = c_coup / max(c_tot, 1e-6)
        c_dyn_c = 2.4 * (lambda_c / 0.56)
        return f"""// Cadence Spectre Calibration Deck: Domino Logic Coupling & Vdd Margin ({eff_sub}, param={param_um}um, Vdd={vdd}V)
simulator lang=spectre
global 0 vdd!
// TODO(Cadence): include your Princeton 45nm PDK models.scs and map Domino precharge/eval/keeper/hiskew-Z
parameters vdd={vdd} keeper_ratio=0.15 r_ch={r_wire:.3f} c_gnd={c_gnd:.3f}f c_coup={c_coup:.3f}f c_dyn_coup={c_dyn_c:.3f}f

Vdd (vdd! 0) vsource dc=vdd
Vphi (phi 0) vsource type=pulse val0=0 val1=vdd delay=250p rise=12p fall=12p width=900p period=1.5n
Vagg (a_n0 0) vsource type=pulse val0=0 val1=vdd delay=300p rise=12p fall=12p width=900p period=1.5n
Vdyn_agg (dyn_agg 0) vsource type=pulse val0=vdd val1=0 delay=350p rise=12p fall=12p width=900p period=1.5n

Rhold (w_n0 0) resistor r=350
Cgnd1 (w_n0 0) capacitor c={0.5*c_gnd:.3f}f
Rw (w_n0 w_rx) resistor r=r_ch
Cgnd2 (w_rx 0) capacitor c={0.5*c_gnd:.3f}f
Ccoup (w_rx a_n0) capacitor c=c_coup
Cdyn_c (dyn dyn_agg) capacitor c=c_dyn_coup
tran1 tran stop=1.6n
"""

    raise ValueError(f"Unsupported Spectre export kind: {kind}")


_SEQ_SUBCKTS_45NM = """
.subckt tg_ff_cell d clk_ext q vdd vss
Xclk1 clk_ext clkb vdd vss inv1x mult=1
Xclk2 clkb clk_i vdd vss inv1x mult=1
Mn_tg1 d clkb m_in vss nmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mp_tg1 d clk_i m_in vdd pmos_45 l=45n w=360n ad=43.2f as=43.2f pd=960n ps=960n
Xm_fwd m_in mb vdd vss inv1x mult=1
Mp_k1a mk_p mb vdd vdd pmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mp_k1b m_in clkb mk_p vdd pmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mn_k1a m_in clk_i mk_n vss nmos_45 l=45n w=180n ad=21.6f as=21.6f pd=600n ps=600n
Mn_k1b mk_n mb vss vss nmos_45 l=45n w=180n ad=21.6f as=21.6f pd=600n ps=600n
Mn_tg2 mb clk_i s_in vss nmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mp_tg2 mb clkb s_in vdd pmos_45 l=45n w=360n ad=43.2f as=43.2f pd=960n ps=960n
Xs_fwd s_in q vdd vss inv1x mult=2
Mp_k2a sk_p q vdd vdd pmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mp_k2b s_in clk_i sk_p vdd pmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mn_k2a s_in clkb sk_n vss nmos_45 l=45n w=180n ad=21.6f as=21.6f pd=600n ps=600n
Mn_k2b sk_n q vss vss nmos_45 l=45n w=180n ad=21.6f as=21.6f pd=600n ps=600n
.ends tg_ff_cell

.subckt tspc_ff_cell d clk_b_ext q vdd vss
Xclk clk_b_ext clk_i vdd vss inv1x mult=0.75
Mp1 n1 d vdd vdd pmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mp2 x clk_i n1 vdd pmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mn1 x d vss vss nmos_45 l=45n w=180n ad=21.6f as=21.6f pd=600n ps=600n
Mp3 y clk_i vdd vdd pmos_45 l=45n w=300n ad=36f as=36f pd=840n ps=840n
Mn2 y x n2 vss nmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mn3 n2 clk_i vss vss nmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mp4 qb y vdd vdd pmos_45 l=45n w=300n ad=36f as=36f pd=840n ps=840n
Mn4 qb clk_i n3 vss nmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mn5 n3 y vss vss nmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Xout qb q vdd vss inv1x mult=2
.ends tspc_ff_cell

.subckt nand2_seq a b y vdd vss mult=1
Mp1 y a vdd vdd pmos_45 l=45n w='mult*360n' ad='mult*43.2f' as='mult*43.2f' pd='2*(mult*360n+120n)' ps='2*(mult*360n+120n)'
Mp2 y b vdd vdd pmos_45 l=45n w='mult*360n' ad='mult*43.2f' as='mult*43.2f' pd='2*(mult*360n+120n)' ps='2*(mult*360n+120n)'
Mn1 y a n1 vss nmos_45 l=45n w='mult*360n' ad='mult*43.2f' as='mult*43.2f' pd='2*(mult*360n+120n)' ps='2*(mult*360n+120n)'
Mn2 n1 b vss vss nmos_45 l=45n w='mult*360n' ad='mult*43.2f' as='mult*43.2f' pd='2*(mult*360n+120n)' ps='2*(mult*360n+120n)'
.ends nand2_seq

.subckt nor2_seq a b y vdd vss mult=1
Mp1 n1 a vdd vdd pmos_45 l=45n w='mult*540n' ad='mult*64.8f' as='mult*64.8f' pd='2*(mult*540n+120n)' ps='2*(mult*540n+120n)'
Mp2 y b n1 vdd pmos_45 l=45n w='mult*540n' ad='mult*64.8f' as='mult*64.8f' pd='2*(mult*540n+120n)' ps='2*(mult*540n+120n)'
Mn1 y a vss vss nmos_45 l=45n w='mult*240n' ad='mult*28.8f' as='mult*28.8f' pd='2*(mult*240n+120n)' ps='2*(mult*240n+120n)'
Mn2 y b vss vss nmos_45 l=45n w='mult*240n' ad='mult*28.8f' as='mult*28.8f' pd='2*(mult*240n+120n)' ps='2*(mult*240n+120n)'
.ends nor2_seq

.subckt tg_latch_cell d pulse pulseb q vdd vss
Mn_tg d pulse lat_n vss nmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mp_tg d pulseb lat_n vdd pmos_45 l=45n w=360n ad=43.2f as=43.2f pd=960n ps=960n
Xfwd lat_n lat_b vdd vss inv1x mult=1
Xout lat_b q vdd vss inv1x mult=2
Mp_ka lk_p lat_b vdd vdd pmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mp_kb lat_n pulse lk_p vdd pmos_45 l=45n w=240n ad=28.8f as=28.8f pd=720n ps=720n
Mn_ka lat_n pulseb lk_n vss nmos_45 l=45n w=180n ad=21.6f as=21.6f pd=600n ps=600n
Mn_kb lk_n lat_b vss vss nmos_45 l=45n w=180n ad=21.6f as=21.6f pd=600n ps=600n
.ends tg_latch_cell

.subckt saff_rx_cell in_p v_ref clk_ext q vdd vss
Xclk_b clk_ext clkb vdd vss inv1x mult=2
Mp_tail tail clkb vdd vdd pmos_45 l=45n w=2.4u
Mp_inp d_p in_p tail vdd pmos_45 l=45n w=1.6u
Mp_inn d_n v_ref tail vdd pmos_45 l=45n w=1.6u
Mp_ccp out_p out_n d_p vdd pmos_45 l=45n w=1.0u
Mp_ccn out_n out_p d_n vdd pmos_45 l=45n w=1.0u
Mn_ccp out_p out_n vss vss nmos_45 l=45n w=0.7u
Mn_ccn out_n out_p vss vss nmos_45 l=45n w=0.7u
Mn_pdp d_p clkb vss vss nmos_45 l=45n w=0.6u
Mn_pdn d_n clkb vss vss nmos_45 l=45n w=0.6u
Mn_pop out_p clkb vss vss nmos_45 l=45n w=0.6u
Mn_pon out_n clkb vss vss nmos_45 l=45n w=0.6u
Xnor_qb out_n q_int qb_int vdd vss nor2_seq mult=1
Xnor_q out_p qb_int q_int vdd vss nor2_seq mult=1
Xout_buf qb_int q vdd vss inv1x mult=2
.ends saff_rx_cell
"""


def gen_seq_capture_cir(
    topo: SeqCaptureTopo,
    vdd: float = 1.0,
    lane_sharing: int = 1,
    load_ff: float = 2.0,
    corner: CornerKind = "TT_27C",
) -> str:
    """Generate a 1.8 GHz 45nm BSIM4 sequential capture testbench (`tg_ff`, `tspc_ff`, `pulsed_latch`, `saff_rx`).

    Instantiates three matched rails over two full clock cycles (`T_clk = 556 ps`):
    - `vdd_act`: data toggles `0 -> 1 -> 0` (measures `t_cq` and 2-cycle active charge)
    - `vdd_id0`: constant `D = 0` (measures pure clock + dynamic precharge tax)
    - `vdd_id1`: constant `D = 1` (ensures exact baseline for dynamic `tspc_ff`)
    """
    n_lanes = max(1, int(lane_sharing)) if topo == "pulsed_latch" else 1
    d_high = 0.25 if topo == "saff_rx" else vdd
    d1_val = 0.25 if topo == "saff_rx" else vdd
    half_vdd = 0.5 * vdd

    dut_lines = []
    for rail, dn in [("act", "d_act"), ("id0", "d_0"), ("id1", "d_1")]:
        vrail = f"vdd_{rail}"
        q_main = "q_act" if rail == "act" else f"q_{rail}"
        if topo == "tg_ff":
            dut_lines.append(f"Xdut_{rail} {dn} clk_in {q_main} {vrail} vss tg_ff_cell")
            dut_lines.append(f"Cload_{rail} {q_main} 0 {load_ff:.3f}f")
        elif topo == "tspc_ff":
            dut_lines.append(f"Xdut_{rail} {dn} clk_shb {q_main} {vrail} vss tspc_ff_cell")
            dut_lines.append(f"Cload_{rail} {q_main} 0 {load_ff:.3f}f")
        elif topo == "saff_rx":
            dut_lines.append(f"Xdut_{rail} {dn} v_ref_node clk_in {q_main} {vrail} vss saff_rx_cell")
            dut_lines.append(f"Cload_{rail} {q_main} 0 {load_ff:.3f}f")
        elif topo == "pulsed_latch":
            pm_out = max(1.0, 0.35 * n_lanes)
            pm_mid = max(1.0, pm_out ** 0.5)
            dut_lines += [
                f"Xpg_{rail}_c1 clk_in {rail}_clkb {vrail} vss inv1x mult=0.8",
                f"Xpg_{rail}_c2 {rail}_clkb {rail}_ci {vrail} vss inv1x mult=1.2",
                f"Xpg_{rail}_d1 {rail}_ci {rail}_d1 {vrail} vss inv1x mult=0.5",
                f"Xpg_{rail}_d2 {rail}_d1 {rail}_d2 {vrail} vss inv1x mult=0.5",
                f"Xpg_{rail}_d3 {rail}_d2 {rail}_d3 {vrail} vss inv1x mult=0.5",
                f"Xpg_{rail}_d4 {rail}_d3 {rail}_d4 {vrail} vss inv1x mult=0.5",
                f"Xpg_{rail}_d5 {rail}_d4 {rail}_d5 {vrail} vss inv1x mult=0.5",
                f"Xpg_{rail}_nd {rail}_ci {rail}_d5 {rail}_pbr {vrail} vss nand2_seq mult=1",
                f"Mn_eq_{rail} {rail}_pbr vdd_aux {rail}_pbeq vss nmos_45 l=45n w=240n",
                f"Mp_eq_{rail} {rail}_pbr vss {rail}_pbeq {vrail} pmos_45 l=45n w=360n",
                f"Xpg_{rail}_p {rail}_pbeq {rail}_p {vrail} vss inv1x mult={pm_out:.2f}",
                f"Xpg_{rail}_pm {rail}_pbr {rail}_pm {vrail} vss inv1x mult={pm_mid:.2f}",
                f"Xpg_{rail}_pb {rail}_pm {rail}_pb {vrail} vss inv1x mult={pm_out:.2f}",
            ]
            for i in range(n_lanes):
                qn = q_main if i == 0 else f"{q_main}_{i}"
                dut_lines.append(f"Xlat_{rail}_{i} {dn} {rail}_p {rail}_pb {qn} {vrail} vss tg_latch_cell")
                dut_lines.append(f"Cload_{rail}_{i} {qn} 0 {load_ff:.3f}f")
        else:
            raise ValueError(f"Unsupported sequential capture topology: {topo!r}")

    if topo == "saff_rx":
        d_drv = "Rd_pass d_raw d_act 1"
    else:
        d_drv = (
            f"Xd1 d_raw d_b vdd_aux vss inv1x mult={n_lanes}\n"
            f"Xd2 d_b d_act vdd_aux vss inv1x mult={n_lanes}"
        )

    if topo == "tspc_ff":
        idle_expr = (
            "let e_idle_clk_pj = 0.5 * (e_idle_d0_pj + e_idle_d1_pj)\n"
            "let e_data_only_010_pj = e_act_2cyc_pj - (e_idle_d0_pj + e_idle_d1_pj)"
        )
    else:
        idle_expr = (
            "let e_idle_clk_pj = e_idle_d0_pj\n"
            "let e_data_only_010_pj = e_act_2cyc_pj - 2.0 * e_idle_d0_pj"
        )

    return f"""* 1.8 GHz Sequential Capture Zoo ({topo}, Vdd={vdd}V, lane_sharing={n_lanes}, Cload={load_ff}fF, corner={corner})
{_corner_model_block(corner)}
{_SEQ_SUBCKTS_45NM}
Vdd_act vdd_act 0 DC {vdd}
Vdd_id0 vdd_id0 0 DC {vdd}
Vdd_id1 vdd_id1 0 DC {vdd}
Vdd_aux vdd_aux 0 DC {vdd}
Vss_gnd vss 0 DC 0
V_ref v_ref_node 0 DC 0.125

* 1.8 GHz clock (T=556 ps): edges at 200p, 756p, 1312p
V_clk_raw clk_raw 0 PULSE(0 {vdd} 180p 12p 12p 266p 556p)
Xclk_sh1 clk_raw clk_shb vdd_aux vss inv1x mult=2
Xclk_sh2 clk_shb clk_in vdd_aux vss inv1x mult=4

* Active data toggles 0->1 before edge 2 (450p < 756p) and 1->0 before edge 3 (1020p < 1312p)
V_d_raw d_raw 0 PULSE(0 {d_high} 450p 15p 15p 570p 5000p)
{d_drv}
V_d0 d_0 0 DC 0
V_d1 d_1 0 DC {d1_val}

{chr(10).join(dut_lines)}

.tran 1p 1680p
.control
run
meas tran t_cq TRIG v(clk_in) VAL={half_vdd} RISE=2 TARG v(q_act) VAL={half_vdd} RISE=1
meas tran q_hi MAX v(q_act) FROM=880p TO=1250p
meas tran q_lo MIN v(q_act) FROM=1480p TO=1660p
meas tran q_act_2cyc INTEG vdd_act#branch FROM=460p TO=1572p
meas tran q_id0_2cyc INTEG vdd_id0#branch FROM=460p TO=1572p
meas tran q_id1_2cyc INTEG vdd_id1#branch FROM=460p TO=1572p
let e_act_2cyc_pj = abs(q_act_2cyc) * {vdd} * 1e12 / {n_lanes}
let e_idle_d0_pj = abs(q_id0_2cyc) * {vdd} * 1e12 / (2.0 * {n_lanes})
let e_idle_d1_pj = abs(q_id1_2cyc) * {vdd} * 1e12 / (2.0 * {n_lanes})
{idle_expr}
let e_cycle_010_pj = e_data_only_010_pj + e_idle_clk_pj
let e_random_bit_pj = 0.25 * e_data_only_010_pj + e_idle_clk_pj
print t_cq q_hi q_lo e_idle_d0_pj e_idle_d1_pj e_idle_clk_pj e_data_only_010_pj e_cycle_010_pj e_random_bit_pj
quit
.endc
.end
"""
