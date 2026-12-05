"""45nm technology, interconnect metal stack, and hybrid-bond physical parameters.

All transistor parameters are matched to a calibrated 45nm BSIM4/Level-54 model
deck (open PTM-style 45nm parameters for ngspice reproducibility, with clean
hooks for Cadence Spectre PDK calibration). Hybrid-bond parasitics are modeled
as literature-bounded lumped RC + 2D neighbor coupling sensitivity bands.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class MetalLayer:
    """2D on-chip interconnect layer geometry and per-micron RC parasitics."""

    name: str
    pitch_um: float
    width_um: float
    r_ohm_per_um: float
    c_gnd_ff_per_um: float
    c_coup_each_ff_per_um: float  # coupling cap to ONE immediate neighbor

    @property
    def c_total_ff_per_um(self) -> float:
        """Total capacitance per um assuming 2 quiet neighbors (worst-case Miller adds 2x more per toggling neighbor)."""
        return self.c_gnd_ff_per_um + 2.0 * self.c_coup_each_ff_per_um


@dataclass(frozen=True)
class Tech45nm:
    """Calibrated 45nm CMOS logic + interconnect + 3D packaging technology constants."""

    name: str = "45nm_PTM_Calibrated"
    vdd_nom: float = 1.0
    vth_n: float = 0.32
    vth_p: float = 0.34
    alpha_vel_sat: float = 1.35  # alpha-power law exponent (short-channel 45nm)

    # Unit 1x inverter (Wn=180nm, Wp=360nm, L=45nm) baseline constants
    # Calibrated directly against our ngspice 45nm BSIM4 FO4 testbench (FO4 = 13.01 ps)
    r_inv_1x_ohm: float = 4230.0
    c_in_1x_ff: float = 0.89
    gamma_par: float = 1.0  # C_diff / C_gate (logical effort intrinsic delay ratio)

    # Leakage current of a 1x inverter at nominal Vdd (calibrated to BSIM4 45nm HP deck)
    i_leak_1x_na: float = 180.0

    # Compute & SRAM 45nm energy/area anchors (Horowitz 2014 + CACTI-45nm scale)
    e_mac_int8_pj_nom: float = 0.20      # 8-bit MAC at 1.0V (pJ/MAC)
    e_mac_fp4_pj_nom: float = 0.085      # 4-bit FP4/INT4 MAC at 1.0V (pJ/MAC)
    e_mac_fp8_pj_nom: float = 0.16       # 8-bit FP8 MAC at 1.0V (pJ/MAC)
    sram_cell_area_um2: float = 0.38     # 6T 45nm SRAM cell + peripheral overhead (~0.65 um2 effective)
    sram_eff_bit_area_um2: float = 0.65  # effective array+periphery area per SRAM bit
    e_sram_bit_pj_nom: float = 0.065     # internal SRAM sub-bank array access (WL+BL+SA) ~ 4.2 pJ per 64b word

    # 3D I/O cell area estimates (until replaced by Virtuoso DRC/LVS/PEX measurements)
    io_area_inv_um2: float = 2.25        # p* = 1.5 um
    io_area_inv_ff_um2: float = 12.25    # p* = 3.5 um
    io_area_sense_amp_um2: float = 25.0  # p* = 5.0 um
    io_area_serdes_um2: float = 64.0     # p* = 8.0 um (shared over M:1 muxed lane)

    # 2.5D passive silicon interposer RDL + microbump constants (CoWoS/UCIe-class literature)
    interposer_r_ohm_per_um: float = 0.035   # ~35 ohm/mm thick Cu RDL
    interposer_c_ff_per_um: float = 0.180    # ~180 fF/mm (gnd + coupling)
    interposer_pitch_um: float = 4.0         # RDL trace pitch (um)
    interposer_bump_pitch_um: float = 35.0   # microbump array pitch (um)
    interposer_bump_c_ff: float = 55.0       # one microbump + ESD + pad cap (fF)
    interposer_bump_r_ohm: float = 0.25      # one microbump resistance (ohm)


METAL_LAYERS_45NM: Dict[str, MetalLayer] = {
    "M4": MetalLayer(
        name="M4",
        pitch_um=0.14,
        width_um=0.07,
        r_ohm_per_um=2.20,
        c_gnd_ff_per_um=0.080,
        c_coup_each_ff_per_um=0.055,
    ),
    "M6": MetalLayer(
        name="M6",
        pitch_um=0.28,
        width_um=0.14,
        r_ohm_per_um=0.65,
        c_gnd_ff_per_um=0.082,
        c_coup_each_ff_per_um=0.058,
    ),
    "M8": MetalLayer(
        name="M8",
        pitch_um=0.80,
        width_um=0.40,
        r_ohm_per_um=0.09,
        c_gnd_ff_per_um=0.090,
        c_coup_each_ff_per_um=0.060,
    ),
}


@dataclass(frozen=True)
class BondParasitics:
    """Lumped parasitic model for a 3D die-to-die vertical link at a given pitch."""

    pitch_um: float
    kind: str  # "hybrid_bond" or "microbump"
    r_bond_ohm: float
    c_self_ff: float       # pad + vertical stub + ESD (if any) to ground
    c_coup_axial_ff: float # coupling to each of 4 axial neighbors in 2D bond grid
    c_coup_diag_ff: float  # coupling to each of 4 diagonal neighbors in 2D bond grid
    stub_len_um: float     # local M-top horizontal redistribution stub (~pitch/2)

    @property
    def c_total_quiet_ff(self) -> float:
        """Total capacitance seen when all 8 neighbors are quiet."""
        return self.c_self_ff + 4.0 * self.c_coup_axial_ff + 4.0 * self.c_coup_diag_ff


def hybrid_bond_parasitics(pitch_um: float, scale: float = 1.0) -> BondParasitics:
    """Literature-bounded F2F hybrid bond RC model across pitch p in [1, 15] um.

    Grounded in published Cu-Cu hybrid bonding specs (TSMC SoIC / IMEC / ISSCC):
    - Cu-Cu pad diameter ~ 0.5 * pitch
    - Contact + via resistance scales inversely with pad area around ~1.0 ohm @ p=4um
    - Pad + vertical Cu capacitance ~ 1.2 - 5.5 fF + lateral coupling to 4 axial + 4 diagonal pads
    - `scale` lets every simulation sweep [0.5x, 1.0x, 2.0x] sensitivity bands.
    """
    if pitch_um >= 25.0:
        # Microbump regime (e.g., 25-40 um pitch with solder bump + ESD)
        return BondParasitics(
            pitch_um=pitch_um,
            kind="microbump",
            r_bond_ohm=0.25 * scale,
            c_self_ff=55.0 * scale,  # solder bump + larger pad + HBM/die-edge ESD
            c_coup_axial_ff=2.0 * scale,
            c_coup_diag_ff=0.5 * scale,
            stub_len_um=0.5 * pitch_um,
        )

    pad_ratio = 4.0 / max(pitch_um, 0.8)
    r_hb = 1.0 * (pad_ratio ** 1.4) * scale
    # Self-cap shrinks slightly with smaller pad area, while lateral neighbor cap rises at fine pitch
    c_self = (1.1 + 0.18 * pitch_um) * scale
    c_axial = (0.35 + 0.9 / max(pitch_um, 0.8)) * scale
    c_diag = 0.25 * c_axial
    return BondParasitics(
        pitch_um=pitch_um,
        kind="hybrid_bond",
        r_bond_ohm=r_hb,
        c_self_ff=c_self,
        c_coup_axial_ff=c_axial,
        c_coup_diag_ff=c_diag,
        stub_len_um=0.5 * pitch_um,
    )
