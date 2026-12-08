"""45nm compute-memory tile floorplan, iso-constraints, and link-bandwidth solver.

Models one 45nm compute-memory tile (systolic MAC array + banked SRAM) under:
- 2D planar layout: SRAM banks placed adjacent to the MAC array; perimeter-limited bus,
  routing length L_2D scales with sqrt(A_logic) + sqrt(A_SRAM).
- 3D face-to-face hybrid-bonded layout: SRAM die stacked directly over MAC die;
  area-limited vertical bonds capped by layout pitch floor p* = sqrt(A_IO), plus
  realistic intra-SRAM sub-bank local horizontal wire energy.

Supports three strict iso-comparison modes:
1. "iso_capacity": Same SRAM capacity M per tile (3D shrinks footprint & wire length).
2. "iso_footprint": Same package footprint A_die (2D must split A_die between MAC & SRAM).
3. "iso_bandwidth": Solves for minimum Vdd_link in 3D vs. 2D to match target W_link.
"""

from dataclasses import dataclass
import math
from typing import Dict, Literal, Optional, Tuple

from silicon.analytical import (
    LinkPoint,
    SignalingMode,
    eval_25d_interposer_analytical,
    eval_2d_wire_analytical,
    eval_3d_bond_analytical,
    r_eff_at_vdd,
)
from silicon.tech_45nm import METAL_LAYERS_45NM, Tech45nm

IsoMode = Literal["iso_capacity", "iso_footprint", "iso_bandwidth"]
TopologyKind = Literal["2d_planar", "25d_interposer", "3d_hybrid"]
LayoutPattern = Literal["single_slab", "perimeter_ring", "clustered_checkerboard"]
ExternalMemoryTier = Literal[
    "none_on_die",
    "hbm_25d_interposer",
    "dram_3d_stacked",
    "off_chip_lpddr_dram",
]


@dataclass(frozen=True)
class ExternalMemorySpec:
    """Physical energy, bandwidth, capacity, and latency model for an external memory tier."""

    tier: ExternalMemoryTier
    description: str
    e_io_pj_per_bit: float       # Off-die PHY / TSV / microbump + interposer/board link energy
    e_array_pj_per_bit: float    # DRAM bank sense-amp / bitline / precharge energy
    bandwidth_tbps: float        # Aggregate external memory bandwidth per tile/stack (TB/s)
    capacity_gb: float           # Capacity per stack / attached memory module (GB)
    access_latency_ns: float     # Typical random/row-hit access latency (ns)

    @property
    def e_total_pj_per_bit(self) -> float:
        return self.e_io_pj_per_bit + self.e_array_pj_per_bit


def get_external_memory_spec(
    tier: ExternalMemoryTier,
    tech: Tech45nm = Tech45nm(),
    vdd_io: float = 1.0,
) -> ExternalMemorySpec:
    """Return 45nm-anchored, literature-bounded specs for an external memory spill tier."""
    v_scale = (vdd_io / tech.vdd_nom) ** 2
    if tier == "none_on_die":
        return ExternalMemorySpec(
            tier="none_on_die",
            description="Legacy ideal on-die SRAM only (zero external spill)",
            e_io_pj_per_bit=0.0,
            e_array_pj_per_bit=0.0,
            bandwidth_tbps=0.0,
            capacity_gb=0.0,
            access_latency_ns=0.0,
        )
    if tier == "hbm_25d_interposer":
        # Anchor RDL + microbump link to 45nm 2.5D interposer analytical model (~0.27 pJ/b)
        # + HBM base-die TSV/PHY (~0.83 pJ/b) + HBM3E/HBM4 DRAM core array (~3.10 pJ/b) -> ~4.2 pJ/b
        lp_25d = eval_25d_interposer_analytical(length_um=4000.0, vdd=vdd_io, alpha_01=0.25, tech=tech)
        e_io = lp_25d.e_total_pj + 0.83 * v_scale
        return ExternalMemorySpec(
            tier="hbm_25d_interposer",
            description="2.5D CoWoS/HBM3E-class stack via microbump + silicon interposer RDL",
            e_io_pj_per_bit=e_io,
            e_array_pj_per_bit=3.10,
            bandwidth_tbps=2.4,
            capacity_gb=36.0,
            access_latency_ns=55.0,
        )
    if tier == "dram_3d_stacked":
        # Fine-pitch TSV + F2F Cu-Cu hybrid bond (SeDRAM / 3D-DRAM) directly over logic/SRAM:
        # 4um bond (~0.004 pJ/b) + TSV/subarray I/O (~0.146 pJ/b) + fine-grain 3D DRAM array (~0.95 pJ/b) -> ~1.1 pJ/b
        lp_3d = eval_3d_bond_analytical(
            pitch_um=4.0, vdd=vdd_io, signaling="full_swing", alpha_01=0.25, tech=tech
        )
        e_io = lp_3d.e_total_pj + 0.146 * v_scale
        return ExternalMemorySpec(
            tier="dram_3d_stacked",
            description="3D-stacked DRAM (SeDRAM-class) via fine-pitch TSV + F2F hybrid bonds",
            e_io_pj_per_bit=e_io,
            e_array_pj_per_bit=0.95,
            bandwidth_tbps=12.0,
            capacity_gb=8.0,
            access_latency_ns=12.0,
        )
    if tier == "off_chip_lpddr_dram":
        # Package/PCB traces + high-speed LPDDR5X PHY + standard commodity DRAM array -> ~12.5 pJ/b
        return ExternalMemorySpec(
            tier="off_chip_lpddr_dram",
            description="Off-package LPDDR5X / DDR DRAM over package substrate & PCB traces",
            e_io_pj_per_bit=8.50 * v_scale,
            e_array_pj_per_bit=4.00,
            bandwidth_tbps=0.4,
            capacity_gb=128.0,
            access_latency_ns=95.0,
        )
    raise ValueError(f"Unknown external memory tier: {tier}")


EXTERNAL_MEMORY_SPECS: Dict[ExternalMemoryTier, ExternalMemorySpec] = {
    "none_on_die": get_external_memory_spec("none_on_die"),
    "hbm_25d_interposer": get_external_memory_spec("hbm_25d_interposer"),
    "dram_3d_stacked": get_external_memory_spec("dram_3d_stacked"),
    "off_chip_lpddr_dram": get_external_memory_spec("off_chip_lpddr_dram"),
}


@dataclass(frozen=True)
class TileConfig:
    """Physical and architectural configuration of one 45nm compute-memory tile."""

    topology: TopologyKind
    sram_mb: float
    mac_array_dim: int             # e.g., 256 -> 256x256 systolic MACs = 65536 MACs/cycle
    logic_area_mm2: float
    sram_area_mm2: float
    footprint_mm2: float
    vdd_core: float
    vdd_link: float
    f_core_ghz: float
    peak_tops_fp8: float           # 2 * MACs * f_core (in TOPS = 1e12 ops/s)
    peak_tops_fp4: float           # 2x density at FP4/INT4 bit-serial/split MAC
    wire_len_2d_um: float          # Manhattan routing length (2D bus OR 2.5D interposer OR 3D subbank)
    bond_pitch_nom_um: float       # Nominal bond pitch (for 3D)
    bond_pitch_eff_um: float       # max(pitch, p*) from I/O cell area
    signaling: SignalingMode
    n_lanes: int
    bandwidth_tbps: float
    link_point: LinkPoint
    e_sram_array_pj_per_bit: float
    e_redist_pj_per_bit: float     # Internal SRAM sub-bank H-tree + cluster reduce routing energy
    e_link_pj_per_bit: float       # Off-subbank 2D bus OR 2.5D interposer OR 3D bond + transceiver
    e_mac_fp8_pj: float
    e_mac_fp4_pj: float
    layout_pattern: LayoutPattern = "single_slab"
    external_memory: ExternalMemoryTier = "none_on_die"

    @property
    def e_total_move_pj_per_bit(self) -> float:
        return self.e_sram_array_pj_per_bit + self.e_redist_pj_per_bit + self.e_link_pj_per_bit

    @property
    def bandwidth_density_tbps_mm2(self) -> float:
        return self.bandwidth_tbps / max(self.logic_area_mm2, 1e-6)


def _core_freq_and_mac_energy(
    vdd_core: float,
    mac_array_dim: int,
    tech: Tech45nm = Tech45nm(),
) -> Tuple[float, float, float, float]:
    """Compute core clock frequency (GHz), logic area (mm2), and MAC energies at Vdd_core."""
    # Critical path of a pipelined 8-bit MAC stage ~ 24 FO4 delays at 45nm
    r_ratio = r_eff_at_vdd(tech, vdd_core) / tech.r_inv_1x_ohm
    fo4_ps = 13.0 * r_ratio
    f_core_ghz = min(1.8, 1000.0 / (26.0 * fo4_ps))
    # Area of 64x64 8-bit MAC array + control/accumulators at 45nm: ~1,100 um2 per MAC cell+reg
    n_macs = mac_array_dim * mac_array_dim
    logic_area_mm2 = max(1.2, (n_macs * 1150.0) * 1e-6 * 1.35)
    scale_v2 = (vdd_core / tech.vdd_nom) ** 2
    return f_core_ghz, logic_area_mm2, tech.e_mac_fp8_pj_nom * scale_v2, tech.e_mac_fp4_pj_nom * scale_v2


def build_tile(
    topology: TopologyKind,
    sram_mb: float = 16.0,
    mac_array_dim: int = 256,
    vdd_core: float = 1.0,
    vdd_link: float = 1.0,
    bond_pitch_um: float = 4.0,
    signaling: SignalingMode = "full_swing",
    alpha_01: float = 0.25,
    coupling_miller: float = 1.0,
    metal_layer: str = "M8",
    n_2d_bus_layers: int = 1,
    sram_subbanks_per_tile: int = 256,
    bond_area_fill: float = 0.25,
    bond_scale: float = 1.0,
    iso_mode: IsoMode = "iso_capacity",
    footprint_budget_mm2: Optional[float] = None,
    cap_sram_ports: bool = True,
    layout_pattern: LayoutPattern = "single_slab",
    tech: Tech45nm = Tech45nm(),
    external_memory: ExternalMemoryTier = "none_on_die",
) -> TileConfig:
    """Construct a calibrated 2D or 3D 45nm compute-memory tile.

    In `iso_footprint`, `footprint_budget_mm2` constrains the total die footprint:
    - 3D uses the full footprint for logic AND stacks SRAM above (up to sram_mb).
    - 2D must split footprint_budget_mm2 between logic and SRAM (reducing SRAM or MACs).
    """
    f_core_ghz, logic_area_mm2, e_mac_fp8, e_mac_fp4 = _core_freq_and_mac_energy(
        vdd_core, mac_array_dim, tech
    )

    sram_bits = sram_mb * 8.0 * 1024.0 * 1024.0
    sram_area_mm2 = (sram_bits * tech.sram_eff_bit_area_um2) * 1e-6

    if iso_mode == "iso_footprint" and footprint_budget_mm2 is not None:
        if topology in ("2d_planar", "25d_interposer"):
            # Split footprint proportionally: preserve MACs if possible, cap SRAM to remaining area
            rem_sram_area = max(1.0, footprint_budget_mm2 - logic_area_mm2)
            if rem_sram_area < sram_area_mm2:
                sram_mb = (rem_sram_area * 1e6) / (tech.sram_eff_bit_area_um2 * 8.0 * 1024.0 * 1024.0)
                sram_area_mm2 = rem_sram_area
            footprint_mm2 = logic_area_mm2 + sram_area_mm2
        else:
            footprint_mm2 = max(logic_area_mm2, sram_area_mm2)
    else:
        footprint_mm2 = (logic_area_mm2 + sram_area_mm2) if topology in ("2d_planar", "25d_interposer") else max(logic_area_mm2, sram_area_mm2)

    logic_side_um = math.sqrt(logic_area_mm2) * 1000.0
    sram_side_um = math.sqrt(sram_area_mm2) * 1000.0

    # Internal SRAM sub-bank local horizontal routing (present in BOTH 2D and 3D!)
    # Even with 3D hybrid bonds directly over SRAM, bits travel from a sub-bank edge to the bond pad.
    subbank_side_um = math.sqrt(max(sram_area_mm2 / sram_subbanks_per_tile, 0.05)) * 1000.0
    l_subbank_um = 0.25 * subbank_side_um
    subbank_pt = eval_2d_wire_analytical(
        l_subbank_um, vdd=vdd_core, layer_name="M4", signaling="full_swing",
        alpha_01=alpha_01, coupling_miller=coupling_miller, tech=tech,
    )
    e_redist_pj = subbank_pt.e_total_pj
    e_sram_array_pj = (alpha_01 / 0.25) * tech.e_sram_bit_pj_nom * ((vdd_core / tech.vdd_nom) ** 2)

    if topology == "2d_planar":
        base_dist_um = 0.5 * (logic_side_um + sram_side_um)
        if layout_pattern == "perimeter_ring":
            # Wrapping SRAM around 4 sides shortens Manhattan distance and widens edge perimeter
            l_2d_um = 0.70 * base_dist_um
            edge_mult = 3.5
        elif layout_pattern == "clustered_checkerboard":
            # 16 interleaved MAC+SRAM islands (4x4): 0.28x local wire, 3x local ports,
            # PLUS inter-cluster partial-sum reduction tax across global M8 wires!
            l_2d_um = 0.28 * base_dist_um
            edge_mult = 6.0
            reduce_pt = eval_2d_wire_analytical(
                0.35 * (logic_side_um + sram_side_um),
                vdd=vdd_core,
                layer_name="M8",
                signaling="full_swing",
                alpha_01=alpha_01,
                coupling_miller=coupling_miller,
                tech=tech,
            )
            e_redist_pj += 0.18 * reduce_pt.e_total_pj
        else:
            l_2d_um = base_dist_um
            edge_mult = 2.0

        lp = eval_2d_wire_analytical(
            l_2d_um,
            vdd=vdd_link,
            layer_name=metal_layer,
            signaling=signaling,
            alpha_01=alpha_01,
            coupling_miller=coupling_miller,
            tech=tech,
        )
        wire_pitch = METAL_LAYERS_45NM[metal_layer].pitch_um
        edge_budget_um = edge_mult * logic_side_um * n_2d_bus_layers * 0.35
        n_lanes = max(64, int(edge_budget_um / wire_pitch))
        eff_rate_gbps = min(lp.max_rate_gbps, f_core_ghz)
        n_lanes = (n_lanes // 64) * 64
        bw_tbps = (n_lanes * eff_rate_gbps) / 8000.0
        pitch_eff = wire_pitch
        e_link_pj = lp.e_total_pj
        wire_len_um = l_2d_um
    elif topology == "25d_interposer":
        l_int_um = 0.5 * (logic_side_um + sram_side_um) + 500.0
        lp = eval_25d_interposer_analytical(
            l_int_um,
            vdd=vdd_link,
            alpha_01=alpha_01,
            coupling_miller=coupling_miller,
            tech=tech,
        )
        shore_bumps = (min(logic_side_um, sram_side_um) * 1200.0 / (tech.interposer_bump_pitch_um ** 2)) * 0.50
        rdl_tracks = (min(logic_side_um, sram_side_um) * 2.0 * 0.50) / tech.interposer_pitch_um
        n_lanes = max(64, int(min(shore_bumps, rdl_tracks)))
        n_lanes = (n_lanes // 64) * 64
        eff_rate_gbps = min(lp.max_rate_gbps, f_core_ghz)
        bw_tbps = (n_lanes * eff_rate_gbps) / 8000.0
        pitch_eff = tech.interposer_bump_pitch_um
        e_link_pj = lp.e_total_pj
        wire_len_um = l_int_um
    else:
        lp = eval_3d_bond_analytical(
            bond_pitch_um,
            vdd=vdd_link,
            signaling=signaling,
            alpha_01=alpha_01,
            coupling_miller=coupling_miller,
            bond_scale=bond_scale,
            tech=tech,
        )
        # Layout-area pitch wall p* = sqrt(A_IO) caps usable independent lane density!
        p_star = math.sqrt(lp.io_area_um2)
        pitch_eff = max(bond_pitch_um, p_star)
        overlap_um2 = min(logic_area_mm2, sram_area_mm2) * 1e6 * bond_area_fill
        n_lanes = max(64, int(overlap_um2 / (pitch_eff ** 2)))
        if cap_sram_ports:
            n_lanes = min(n_lanes, sram_subbanks_per_tile * 2048)
        n_lanes = (n_lanes // 64) * 64
        eff_rate_gbps = lp.max_rate_gbps if signaling == "serdes_4to1" else min(lp.max_rate_gbps, f_core_ghz)
        bw_tbps = (n_lanes * eff_rate_gbps) / 8000.0
        # If SRAM die is wider than logic die, overhang area needs extra horizontal wire to reach logic overlap
        if sram_area_mm2 > logic_area_mm2 * 1.15:
            overhang_um = 0.25 * (sram_side_um - logic_side_um)
            if overhang_um > 150.0:
                oh_pt = eval_2d_wire_analytical(
                    overhang_um, vdd=vdd_core, layer_name="M8", signaling="full_swing",
                    alpha_01=alpha_01, coupling_miller=coupling_miller, tech=tech,
                )
                e_redist_pj += oh_pt.e_total_pj * (1.0 - logic_area_mm2 / sram_area_mm2)
        e_link_pj = lp.e_total_pj
        wire_len_um = l_subbank_um

    # Peak compute: 2 ops/MAC/cycle * N^2 * f_core (FP8 baseline; FP4 packs 2x MACs)
    peak_tops_fp8 = 2.0 * (mac_array_dim ** 2) * f_core_ghz * 1e-3
    peak_tops_fp4 = 2.0 * peak_tops_fp8

    return TileConfig(
        topology=topology,
        sram_mb=sram_mb,
        mac_array_dim=mac_array_dim,
        logic_area_mm2=logic_area_mm2,
        sram_area_mm2=sram_area_mm2,
        footprint_mm2=footprint_mm2,
        vdd_core=vdd_core,
        vdd_link=vdd_link,
        f_core_ghz=f_core_ghz,
        peak_tops_fp8=peak_tops_fp8,
        peak_tops_fp4=peak_tops_fp4,
        wire_len_2d_um=wire_len_um,
        bond_pitch_nom_um=bond_pitch_um,
        bond_pitch_eff_um=pitch_eff,
        signaling=signaling,
        n_lanes=n_lanes,
        bandwidth_tbps=bw_tbps,
        link_point=lp,
        e_sram_array_pj_per_bit=e_sram_array_pj,
        e_redist_pj_per_bit=e_redist_pj,
        e_link_pj_per_bit=e_link_pj,
        e_mac_fp8_pj=e_mac_fp8,
        e_mac_fp4_pj=e_mac_fp4,
        layout_pattern=layout_pattern,
        external_memory=external_memory,
    )


def inkling_loop_cache_hit(sram_mb: float, working_set_mb: float = 12.0) -> float:
    """Fraction of Inkling 2 Mini's looped-core active weights retained on-die vs SRAM size."""
    return min(1.0, max(0.0, (sram_mb / working_set_mb) ** 0.85))


def build_iso_die_tile(
    footprint_mm2: float = 100.0,
    logic_fraction_phi: float = 0.5,
    topology: TopologyKind = "2d_planar",
    layout_pattern: LayoutPattern = "single_slab",
    vdd_link: float = 1.0,
    bond_pitch_um: float = 4.0,
    tech: Tech45nm = Tech45nm(),
    external_memory: ExternalMemoryTier = "none_on_die",
    vdd_core: float = 1.0,
    iso_scope: Literal["footprint", "silicon_area"] = "footprint",
) -> TileConfig:
    """Co-design a single-chip tile at fixed package footprint or total silicon area.

    - ``iso_scope == "footprint"``:
      * 2D/2.5D: A_logic = phi * footprint_mm2, A_sram = (1 - phi) * footprint_mm2 (total = 1.0x).
      * 3D: A_logic = 0.98 * footprint_mm2 stacked under A_sram = (1 - phi) * footprint_mm2 (~1.98 - phi total silicon).
    - ``iso_scope == "silicon_area"`` (cost-fair equal wafer area):
      * All topologies share total silicon: A_logic = phi * footprint_mm2, A_sram = (1 - phi) * footprint_mm2.
    """
    if topology == "3d_hybrid" and iso_scope == "footprint":
        a_logic = footprint_mm2 * 0.98
        a_sram = max(2.0, (1.0 - logic_fraction_phi) * footprint_mm2)
    else:
        a_logic = max(4.0, logic_fraction_phi * footprint_mm2)
        a_sram = max(4.0, (1.0 - logic_fraction_phi) * footprint_mm2)

    n_macs = (a_logic * 1e6) / (1150.0 * 1.35)
    mac_dim = max(32, int(round(math.sqrt(n_macs) / 8.0) * 8))
    sram_mb = (a_sram * 1e6) / (tech.sram_eff_bit_area_um2 * 8.0 * 1024.0 * 1024.0)

    return build_tile(
        topology=topology,
        sram_mb=sram_mb,
        mac_array_dim=mac_dim,
        vdd_core=vdd_core,
        vdd_link=vdd_link,
        bond_pitch_um=bond_pitch_um,
        layout_pattern=layout_pattern,
        iso_mode="iso_capacity",
        tech=tech,
        external_memory=external_memory,
    )
