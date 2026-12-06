"""Open-source simulator grounding and classic VLSI energy/roofline baselines.

Provides explicit comparative baselines so `noblewoods` is grounded directly against:
1. Horowitz (ISSCC 2014) 45nm energy table (MAC vs SRAM vs off-chip DRAM)
2. Fixed-bandwidth ML roofline baselines (How to Scale Your Model / GenZ style)
3. Literature hybrid-bond & 3D-IC packaging anchors (TSMC SoIC / IMEC / CACTI-3DD)
"""

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from arch.tile import build_tile
from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical
from silicon.tech_45nm import METAL_LAYERS_45NM, hybrid_bond_parasitics
from workloads.weight_stats import (
    BusCodingKind,
    BusTopologyKind,
    PackingKind,
    PrecisionKind,
    ProjKind,
    build_1d_ct_matrix,
    build_2d_ct_matrix,
    evaluate_ct_matrix_bus,
    evaluate_real_checkpoint_ct,
)


@dataclass(frozen=True)
class HorowitzEntry:
    operation: str
    energy_pj: float
    source_note: str


# Classic Mark Horowitz (ISSCC 2014) 45nm 0.9V-1.0V reference operations
HOROWITZ_2014_45NM: Dict[str, HorowitzEntry] = {
    "8bit_int_add": HorowitzEntry("8-bit Int Add (45nm)", 0.03, "Horowitz ISSCC 2014"),
    "8bit_int_mult": HorowitzEntry("8-bit Int Mult (45nm)", 0.20, "Horowitz ISSCC 2014"),
    "32bit_fp_mult": HorowitzEntry("32-bit FP Mult (45nm)", 3.70, "Horowitz ISSCC 2014"),
    "32kb_sram_64b_read": HorowitzEntry("32 KB SRAM 64-bit read (~5 pJ / 64b = 0.078 pJ/b)", 5.0, "Horowitz ISSCC 2014"),
    "dram_64b_read": HorowitzEntry("Off-chip DRAM 64-bit read (~640-1280 pJ / 64b)", 640.0, "Horowitz ISSCC 2014 (~10-20 pJ/bit)"),
}


def build_2026_interconnect_extension_table() -> Dict[str, Dict[str, float]]:
    """Extend Horowitz's 2014 45nm table with 2D repeated wires and 3D hybrid bonds (64-bit transfer)."""
    rows: Dict[str, Dict[str, float]] = {}
    for label, kind, param, vdd, sig in [
        ("2D M6 0.5mm (Full-Swing)", "2d", 500.0, 1.0, "full_swing"),
        ("2D M6 2.0mm (Full-Swing)", "2d", 2000.0, 1.0, "full_swing"),
        ("2D M6 5.0mm (Full-Swing)", "2d", 5000.0, 1.0, "full_swing"),
        ("2D M6 5.0mm (Low-Swing SA)", "2d", 5000.0, 1.0, "low_swing_sa"),
        ("3D Microbump 40um (1.0V)", "3d", 40.0, 1.0, "full_swing"),
        ("3D Hybrid Bond 10um (1.0V)", "3d", 10.0, 1.0, "full_swing"),
        ("3D Hybrid Bond 4um (1.0V)", "3d", 4.0, 1.0, "full_swing"),
        ("3D Hybrid Bond 4um (0.65V)", "3d", 4.0, 0.65, "full_swing"),
        ("3D Hybrid Bond 4um (Low-Swing SA)", "3d", 4.0, 1.0, "low_swing_sa"),
    ]:
        if kind == "2d":
            pt = eval_2d_wire_analytical(param, vdd=vdd, layer_name="M6", signaling=sig, alpha_01=0.25)  # type: ignore[arg-type]
        else:
            pt = eval_3d_bond_analytical(param, vdd=vdd, signaling=sig, alpha_01=0.25)  # type: ignore[arg-type]
        rows[label] = {
            "e_random_pj_per_bit": pt.e_total_pj,
            "e_64bit_word_pj": pt.e_total_pj * 64.0,
            "delay_ps": pt.delay_ps,
            "max_rate_gbps": pt.max_rate_gbps,
            "equiv_8bit_macs_per_64b_move": (pt.e_total_pj * 64.0) / 0.20,
        }
    return rows


def fixed_bandwidth_roofline_predict(
    total_macs: float,
    total_bytes: float,
    peak_tops_fp8: float,
    fixed_bw_tbps: float,
    batch_size: int,
) -> Dict[str, float]:
    """GenZ / How-to-Scale-Your-Model black-box roofline (no wire energy or Vdd scaling)."""
    t_math_s = (2.0 * total_macs) / (peak_tops_fp8 * 1e12)
    t_mem_s = total_bytes / (fixed_bw_tbps * 1e12)
    t_step_s = max(t_math_s, t_mem_s)
    return {
        "tokens_per_sec": batch_size / max(t_step_s, 1e-12),
        "b_crit_time_ai": peak_tops_fp8 / fixed_bw_tbps,
        "wire_energy_accounted_mj": 0.0,
    }


def build_prior_art_comparison_matrix() -> List[Dict[str, object]]:
    """Structured, honest comparison of `noblewoods` against 8 prior-art simulators & rooflines."""
    return [
        {
            "framework": "noblewoods (This Work)",
            "venue_or_scope": "45nm Circuit-to-Dual-Roofline LLM Co-Design (Inference & Training)",
            "circuit_backend": "Yes: live ngspice 45nm BSIM4 (FO4=13.01ps) + Spectre .scs + Elmore/Bakoglu + Domino coupling",
            "receiver_crossover_L_rx": "Yes: SPICE L_RX* across Full-Swing (<159um), Zhang98 PD (159-910um), Hiraki95 CS (>910um), StrongARM SA",
            "layout_pitch_wall_p_star": "Yes: p_eff=max(p, sqrt(A_IO)) (1.5um inv, 3.5um inv+FF, 5.0um SA, 4.0um eff 4:1 SerDes)",
            "sram_overhang_cliff": "Yes: A_SRAM > 1.15*A_logic M8 overhang tax + 3D-DRAM (1.1 pJ/b) vs 2.5D HBM (4.2 pJ/b) spill tier",
            "ct_matrix_weight_stats": "Yes: Lecture 13 C_T matrix (1D V-S-G-S-V-S & 2D checkerboard) on block-NVFP4/MXFP8/INT8/BF16 + BI",
            "dual_roofline_b_crit": "Yes: coupled time vs energy ridge points (B_crit^time=1 vs B_crit^energy=64 on 3D)",
            "looped_and_deltanet_ops": "Yes: Inkling-2-Mini (3x looped MoE reuse cliff) + Qwen4-35B-A3B (3:1 DeltaNet + QSA + 256E MoE + Engram)",
            "collectives_and_muon_training": "Yes: TP All-Reduce, MoE All-to-All, Loop-PP cyclic back-edges, & AdamW vs Muon training step",
        },
        {
            "framework": "Omelet (ISCA 2026)",
            "venue_or_scope": "ISCA 2026 — 2.5D/3D Chiplet Interconnect Simulator",
            "circuit_backend": "Static HFSS EM + compact SPICE lookup tables (cycle-level NoC/NoI/NoL)",
            "receiver_crossover_L_rx": "No: fixed per-link transceiver table without StrongARM vs inverter L_rx inversion",
            "layout_pitch_wall_p_star": "Partial: nominal bond/interposer density tables without active transceiver cell p*=sqrt(A_IO) floor",
            "sram_overhang_cliff": "No: chiplet/tier NoL topology modeling without SRAM-over-logic overhang redistribution cliff",
            "ct_matrix_weight_stats": "No: uniform traffic toggle assumptions (no C_T matrix or FP4/FP8 bit-plane coding)",
            "dual_roofline_b_crit": "No: cycle-level latency/energy reporting without coupled dual B_crit^time vs B_crit^energy ridges",
            "looped_and_deltanet_ops": "No: standard Transformer/MoE traces (no looped-core SRAM cliff or DeltaNet fixed state)",
            "collectives_and_muon_training": "Partial: chiplet-to-chiplet NoI/NoL collective routing; inference-focused (no Muon training)",
        },
        {
            "framework": "HISIM",
            "venue_or_scope": "Analytical 2.5D/3D Heterogeneous Integration DSE",
            "circuit_backend": "No: analytical interconnect/IMC + discrete thermal model (no live BSIM4 SPICE)",
            "receiver_crossover_L_rx": "No: lumped analytical link energy/delay (no StrongARM vs full-swing signaling crossover)",
            "layout_pitch_wall_p_star": "No: macro TSV/microbump area budgets without per-lane transceiver area pitch wall p*",
            "sram_overhang_cliff": "No: analytical tier placement without SRAM-over-logic horizontal redistribution penalty",
            "ct_matrix_weight_stats": "No: scalar activity factors (no C_T matrix or NVFP4/MXFP8 weight statistics)",
            "dual_roofline_b_crit": "No: analytical latency/energy/thermal DSE (no dual batch ridge B_crit^energy)",
            "looped_and_deltanet_ops": "No: CNN/ViT/Transformer & IMC workloads (no looped MoE or Gated DeltaNet)",
            "collectives_and_muon_training": "Partial: inter-chiplet NoP/NoC traffic modeling; inference/IMC DSE (no Muon training)",
        },
        {
            "framework": "LaMoSys3.5D",
            "venue_or_scope": "3.5D-IC LLM Serving & Transient Thermal Co-Design",
            "circuit_backend": "No: analytical 2.5D interposer + 3D-DRAM + transient thermal DSE",
            "receiver_crossover_L_rx": "No: fixed UCIe/3D-DRAM PHY parameters (no transceiver L_rx crossover)",
            "layout_pitch_wall_p_star": "No: package-level microbump/HB density limits without per-lane circuit area p*",
            "sram_overhang_cliff": "No: compute-die + 3D-DRAM stack partitioning (no SRAM-over-logic overhang cliff)",
            "ct_matrix_weight_stats": "No: tensor-level byte counts (no C_T bus coupling or quantized bit statistics)",
            "dual_roofline_b_crit": "Partial: prefill/decode phase-aware thermal+BW DSE (no coupled wire energy ridge B_crit^energy)",
            "looped_and_deltanet_ops": "No: standard dense/MoE prefill-decode serving (no looped layers or DeltaNet)",
            "collectives_and_muon_training": "Yes (inference): multi-chiplet TP/PP/EP serving schedules over 3.5D links (no Muon training)",
        },
        {
            "framework": "LLMCompass (ISCA)",
            "venue_or_scope": "ISCA 2024 — Analytical LLM Hardware Architecture Explorer",
            "circuit_backend": "No: hardware description + analytical tile/memory/NoC cost model (no SPICE)",
            "receiver_crossover_L_rx": "No: fixed interconnect/memory access energy constants",
            "layout_pitch_wall_p_star": "No: does not model 3D hybrid-bond pitch or I/O transceiver area p*",
            "sram_overhang_cliff": "No: parameterized buffer area/latency without 3D SRAM overhang routing",
            "ct_matrix_weight_stats": "No: byte-level precision scaling only (no C_T matrix or bit-level coupling)",
            "dual_roofline_b_crit": "Partial: latency & area/cost DSE (no coupled wire-energy B_crit^energy ridge)",
            "looped_and_deltanet_ops": "No: standard dense/GQA LLM operators (no looped MoE or DeltaNet)",
            "collectives_and_muon_training": "Yes (inference collectives): multi-device AllReduce/AllGather latency modeling (no Muon training)",
        },
        {
            "framework": "GenZ (scaling-book)",
            "venue_or_scope": "Cluster & Chip LLM Roofline Modeling (How to Scale Your Model)",
            "circuit_backend": "No: zero circuit physics (black-box scalar TOPS and TB/s)",
            "receiver_crossover_L_rx": "No: omits wire/transceiver energy and signaling entirely (0.0 mJ wire)",
            "layout_pitch_wall_p_star": "No: fixed external memory bandwidth without packaging/pitch geometry",
            "sram_overhang_cliff": "No: assumes flat uniform cache/HBM access",
            "ct_matrix_weight_stats": "No: scalar bytes per parameter only",
            "dual_roofline_b_crit": "No: single time ridge B_crit^time = C_peak / W (no energy roofline)",
            "looped_and_deltanet_ops": "Partial: standard Transformer/MoE/Mamba decode rooflines (no Inkling loop cliff or Engram)",
            "collectives_and_muon_training": "Yes: analytical TP/PP/DP/EP AllReduce & All-to-All communication models (inference & training)",
        },
        {
            "framework": "CACTI-3DD",
            "venue_or_scope": "3D-Stacked DRAM & Cache Array Area/Timing/Energy Estimator",
            "circuit_backend": "Partial: analytical RC + repeater/sense-amp cache models calibrated to ITRS/MASTAR (TSV/DRAM)",
            "receiver_crossover_L_rx": "Partial: models sense-amp vs repeater inside memory banks (not F2F Cu-Cu SoC links)",
            "layout_pitch_wall_p_star": "No: TSV keep-out zone overhead (not sub-5um F2F hybrid-bond transceiver p*)",
            "sram_overhang_cliff": "No: standalone memory macro optimization (no logic-to-SRAM overhang cliff)",
            "ct_matrix_weight_stats": "No: fixed 0.5 toggle factor per bitline/H-tree wire",
            "dual_roofline_b_crit": "No: memory macro estimator only (no LLM compute roofline)",
            "looped_and_deltanet_ops": "No: workload-agnostic memory macro tool",
            "collectives_and_muon_training": "No: single memory subsystem estimator only",
        },
        {
            "framework": "Choi et al. (Energy Roofline)",
            "venue_or_scope": "HPCA 2013 — Foundational Time + Energy Roofline Model",
            "circuit_backend": "No: high-level empirical per-op / per-byte energy constants",
            "receiver_crossover_L_rx": "No: fixed scalar energy per byte across memory hierarchy",
            "layout_pitch_wall_p_star": "No: no packaging, pitch, or silicon layout geometry",
            "sram_overhang_cliff": "No: flat memory-tier abstraction",
            "ct_matrix_weight_stats": "No: no bit-level switching or capacitive coupling matrix",
            "dual_roofline_b_crit": "Yes (foundational): introduced energy roofline alongside time roofline (with fixed scalar E_byte)",
            "looped_and_deltanet_ops": "No: pre-LLM HPC/dense kernels",
            "collectives_and_muon_training": "No: single-node kernel energy/time bounds",
        },
        {
            "framework": "Loop-PP (Fireworks / ICLR)",
            "venue_or_scope": "Depth-Recurrent Looped Transformer Distributed Pipeline Compiler",
            "circuit_backend": "No: distributed ML compiler/scheduler only (no hardware/circuit model)",
            "receiver_crossover_L_rx": "No: software pipeline scheduling only",
            "layout_pitch_wall_p_star": "No: software scheduling only",
            "sram_overhang_cliff": "No: GPU HBM activation/checkpoint memory optimization only",
            "ct_matrix_weight_stats": "No: tensor-level weights/activations",
            "dual_roofline_b_crit": "No: throughput & peak GPU memory minimization (no dual energy roofline)",
            "looped_and_deltanet_ops": "Yes (looped PP): depth-recurrent Looped Transformer semantic graph & cyclic 1F1B schedule",
            "collectives_and_muon_training": "Yes: distributed pipeline P2P + TP/DP training schedules for 8B-60B looped models",
        },
    ]


def omelet_static_table_blindspot_demo() -> Dict[str, Dict[str, float]]:
    """Quantify three concrete failure modes of static nominal link-table simulators (e.g., Omelet).

    1. Low-swing StrongARM at 3D 4um: extrapolating 2D low-swing savings without the ~32 fJ SA strobe floor.
    2. Pitch scaling below p* (4um -> 1.5um with A_IO = 25 um2): naive p^2 scaling overpredicts lane BW by 7.11x.
    3. SRAM overhang past 1.15 * A_logic (16 MB -> 64 MB): horizontal M8 redistribution adds 8.74x redist tax.
    """
    # 1. Low-swing StrongARM vs full-swing inverter on 3D 4um hybrid bond
    fs_rand = eval_3d_bond_analytical(4.0, vdd=1.0, signaling="full_swing", alpha_01=0.25)
    sa_rand = eval_3d_bond_analytical(4.0, vdd=1.0, signaling="low_swing_sa", alpha_01=0.25)
    fs_cyc = eval_3d_bond_analytical(4.0, vdd=1.0, signaling="full_swing", alpha_01=1.0)
    sa_cyc = eval_3d_bond_analytical(4.0, vdd=1.0, signaling="low_swing_sa", alpha_01=1.0)
    naive_static_sa_rand_pj = 0.25 * (fs_rand.e_wire_or_bond_pj + fs_rand.e_drv_rx_pj)

    # 2. Bond pitch scaling 4.0um -> 1.5um under StrongARM I/O area A_IO = 25 um2 (p* = 5.0um)
    t_sa_4um = build_tile("3d_hybrid", sram_mb=16.0, bond_pitch_um=4.0, signaling="low_swing_sa")
    t_sa_15um = build_tile("3d_hybrid", sram_mb=16.0, bond_pitch_um=1.5, signaling="low_swing_sa")
    static_p2_bw_gain = (4.0 / 1.5) ** 2
    actual_bw_gain = t_sa_15um.bandwidth_tbps / max(t_sa_4um.bandwidth_tbps, 1e-12)

    # 3. SRAM overhang cliff past 1.15 * A_logic (101.74 mm2 256x256 MAC die: 16 MB vs 32 MB vs 64 MB)
    t_3d_16 = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0)
    t_3d_32 = build_tile("3d_hybrid", sram_mb=32.0, vdd_link=0.65, bond_pitch_um=4.0)
    t_3d_64 = build_tile("3d_hybrid", sram_mb=64.0, vdd_link=0.65, bond_pitch_um=4.0)

    return {
        "low_swing_strongarm_3d_4um": {
            "full_swing_cycle_pj": fs_cyc.e_total_pj,
            "strongarm_cycle_pj": sa_cyc.e_total_pj,
            "strongarm_cycle_penalty_x": sa_cyc.e_total_pj / fs_cyc.e_total_pj,
            "full_swing_random_pj": fs_rand.e_total_pj,
            "strongarm_random_pj": sa_rand.e_total_pj,
            "strongarm_random_penalty_x": sa_rand.e_total_pj / fs_rand.e_total_pj,
            "naive_static_lowswing_rand_pj": naive_static_sa_rand_pj,
            "static_underprediction_x": sa_rand.e_total_pj / naive_static_sa_rand_pj,
        },
        "pitch_scaling_below_p_star": {
            "io_area_um2": t_sa_4um.link_point.io_area_um2,
            "p_star_um": t_sa_4um.bond_pitch_eff_um,
            "nominal_pitch_start_um": 4.0,
            "nominal_pitch_end_um": 1.5,
            "effective_pitch_4um": t_sa_4um.bond_pitch_eff_um,
            "effective_pitch_15um": t_sa_15um.bond_pitch_eff_um,
            "actual_bw_4um_tbps": t_sa_4um.bandwidth_tbps,
            "actual_bw_15um_tbps": t_sa_15um.bandwidth_tbps,
            "static_p2_predicted_bw_gain_x": static_p2_bw_gain,
            "actual_bw_gain_x": actual_bw_gain,
            "static_bw_overprediction_x": static_p2_bw_gain / actual_bw_gain,
        },
        "sram_overhang_cliff": {
            "logic_area_mm2": t_3d_16.logic_area_mm2,
            "overhang_threshold_ratio": 1.15,
            "sram_16mb_area_ratio": t_3d_16.sram_area_mm2 / t_3d_16.logic_area_mm2,
            "sram_32mb_area_ratio": t_3d_32.sram_area_mm2 / t_3d_32.logic_area_mm2,
            "sram_64mb_area_ratio": t_3d_64.sram_area_mm2 / t_3d_64.logic_area_mm2,
            "e_link_3d_4um_065v_pj_bit": t_3d_16.e_link_pj_per_bit,
            "e_redist_16mb_pj_bit": t_3d_16.e_redist_pj_per_bit,
            "e_redist_32mb_pj_bit": t_3d_32.e_redist_pj_per_bit,
            "e_redist_64mb_pj_bit": t_3d_64.e_redist_pj_per_bit,
            "e_move_16mb_pj_bit": t_3d_16.e_total_move_pj_per_bit,
            "e_move_32mb_pj_bit": t_3d_32.e_total_move_pj_per_bit,
            "e_move_64mb_pj_bit": t_3d_64.e_total_move_pj_per_bit,
            "redist_penalty_64mb_vs_16mb_x": t_3d_64.e_redist_pj_per_bit / t_3d_16.e_redist_pj_per_bit,
            "total_move_penalty_64mb_vs_16mb_x": t_3d_64.e_total_move_pj_per_bit / t_3d_16.e_total_move_pj_per_bit,
            "static_bond_only_underprediction_at_64mb_x": t_3d_64.e_total_move_pj_per_bit / t_3d_64.e_link_pj_per_bit,
        },
    }


def real_weight_vs_uniform_random_gap(
    model_hint: str = "Qwen3-0.6B",
    proj_kind: ProjKind = "q_proj",
    max_weights: int = 65536,
    layer_idx: int = 0,
) -> Dict[str, Any]:
    """Quantify how real pretrained LLM weight statistics diverge from uniform random (alpha=0.25, Miller=1.0).

    Exposes the blindspot in static simulators (Omelet / CACTI-3DD) that assume i.i.d. uniform
    alpha_01 = 0.25 and Miller = 1.0 across BF16, INT8, MXFP8, and block-scaled NVFP4 streams:
    - BF16 switches ~29% less often than alpha=0.25 due to quasi-static upper exponent bits.
    - INT8 two's-complement sign extension creates same-direction neighbor switching (Miller < 1.0).
    - MXFP8 suffers anti-correlated exponent transitions in word-contiguous order (Miller > 1.0),
      eliminated by bit-plane MSB grouping + Bus-Invert.
    - Block-scaled NVFP4 incurs a +12.5% shared FP8 scale traffic overhead that uniform alpha=0.25
      under-predicts, recovered by bit-plane MSB grouping + 8-lane Bus-Invert (1.125x vs 1.25x wires).
    """
    m6 = METAL_LAYERS_45NM["M6"]
    ct_1d_64 = build_1d_ct_matrix(
        64, m6.c_gnd_ff_per_um * 1000.0, m6.c_coup_each_ff_per_um * 1000.0, shielded=False
    )
    bond_4um = hybrid_bond_parasitics(4.0)
    ct_2d_64 = build_2d_ct_matrix(
        8,
        8,
        bond_4um.c_self_ff + m6.c_total_ff_per_um * bond_4um.stub_len_um,
        bond_4um.c_coup_axial_ff,
        bond_4um.c_coup_diag_ff,
        checkerboard_shield=False,
    )
    uniform_e_by_topo: Dict[BusTopologyKind, float] = {
        "1d_m6": 0.25 * float(np.mean(np.diag(ct_1d_64))),
        "2d_hb_4um": 0.25 * float(np.mean(np.diag(ct_2d_64))),
    }

    precisions: tuple[PrecisionKind, ...] = ("bf16", "int8", "mxfp8", "nvfp4")
    packings: tuple[PackingKind, ...] = (
        "word_contiguous",
        "bit_plane_msb_grouped",
        "col_major_bitplane",
    )
    codings: tuple[BusCodingKind, ...] = ("raw", "bus_invert")

    by_topology: Dict[str, Dict[str, Any]] = {}
    source_tensor = ""

    for topo in ("1d_m6", "2d_hb_4um"):
        u_ref = uniform_e_by_topo[topo]
        topo_rows: Dict[str, Any] = {}
        for prec in precisions:
            runs: Dict[tuple[PackingKind, BusCodingKind], Dict[str, Any]] = {}
            for pack in packings:
                for cod in codings:
                    runs[(pack, cod)] = evaluate_real_checkpoint_ct(
                        model_hint=model_hint,
                        proj_kind=proj_kind,
                        precision=prec,
                        topology=topo,
                        packing=pack,
                        coding=cod,
                        max_weights=max_weights,
                        layer_idx=layer_idx,
                    )
            wc_raw = runs[("word_contiguous", "raw")]
            bp_raw = runs[("bit_plane_msb_grouped", "raw")]
            cm_raw = runs[("col_major_bitplane", "raw")]
            wc_bi = runs[("word_contiguous", "bus_invert")]
            bp_bi = runs[("bit_plane_msb_grouped", "bus_invert")]
            cm_bi = runs[("col_major_bitplane", "bus_invert")]
            source_tensor = wc_raw["source_tensor"]

            syn_wc_raw = evaluate_ct_matrix_bus(prec, topo, "raw", use_block_nvfp4=True)
            best_res = min(runs.values(), key=lambda d: d["e_ct_ff_per_bit"])

            topo_rows[prec] = {
                "alpha_01": wc_raw["alpha_01"],
                "alpha_01_ratio_vs_uniform": wc_raw["alpha_01"] / 0.25,
                "toggle_rate": wc_raw["toggle_rate"],
                "shannon_entropy_bits": wc_raw["shannon_entropy_bits"],
                "uniform_random_e_ct_ff_per_bit": u_ref,
                "word_contiguous_raw_e_ct_ff_per_bit": wc_raw["e_ct_ff_per_bit"],
                "word_contiguous_coupling_multiplier": wc_raw["coupling_multiplier"],
                "word_contiguous_vs_uniform_pct": 100.0 * (wc_raw["e_ct_ff_per_bit"] / u_ref - 1.0),
                "bit_plane_msb_grouped_raw_e_ct_ff_per_bit": bp_raw["e_ct_ff_per_bit"],
                "bit_plane_raw_reduction_vs_wc_pct": bp_raw["reduction_vs_word_contiguous_raw_pct"],
                "col_major_bitplane_raw_e_ct_ff_per_bit": cm_raw["e_ct_ff_per_bit"],
                "col_major_raw_reduction_vs_wc_pct": cm_raw["reduction_vs_word_contiguous_raw_pct"],
                "word_contiguous_bi_e_ct_ff_per_bit": wc_bi["e_ct_ff_per_bit"],
                "bit_plane_msb_grouped_bi_e_ct_ff_per_bit": bp_bi["e_ct_ff_per_bit"],
                "col_major_bitplane_bi_e_ct_ff_per_bit": cm_bi["e_ct_ff_per_bit"],
                "synthetic_gaussian_wc_raw_e_ct_ff_per_bit": syn_wc_raw["e_ct_ff_per_bit"],
                "real_vs_synthetic_wc_raw_pct": 100.0
                * (wc_raw["e_ct_ff_per_bit"] / syn_wc_raw["e_ct_ff_per_bit"] - 1.0),
                "best_packing": best_res["packing"],
                "best_coding": best_res["coding"],
                "best_e_ct_ff_per_bit": best_res["e_ct_ff_per_bit"],
                "best_wire_overhead": best_res["wire_overhead"],
                "best_vs_uniform_random_savings_pct": 100.0 * (1.0 - best_res["e_ct_ff_per_bit"] / u_ref),
                "best_vs_word_contiguous_raw_savings_pct": best_res["reduction_vs_word_contiguous_raw_pct"],
            }
        by_topology[topo] = topo_rows

    return {
        "source_tensor": source_tensor,
        "model_hint": model_hint,
        "proj_kind": proj_kind,
        "layer_idx": layer_idx,
        "uniform_random_assumption": {
            "alpha_01": 0.25,
            "toggle_rate": 0.50,
            "miller": 1.0,
            "e_1d_m6_ff_per_bit": uniform_e_by_topo["1d_m6"],
            "e_2d_hb_4um_ff_per_bit": uniform_e_by_topo["2d_hb_4um"],
        },
        "by_topology": by_topology,
        "summary_gaps": {
            "bf16_1d_alpha_drop_pct": 100.0 * (1.0 - by_topology["1d_m6"]["bf16"]["alpha_01_ratio_vs_uniform"]),
            "bf16_2d_wc_vs_uniform_pct": by_topology["2d_hb_4um"]["bf16"]["word_contiguous_vs_uniform_pct"],
            "int8_1d_miller_sign_ext": by_topology["1d_m6"]["int8"]["word_contiguous_coupling_multiplier"],
            "mxfp8_1d_wc_miller": by_topology["1d_m6"]["mxfp8"]["word_contiguous_coupling_multiplier"],
            "mxfp8_1d_bp_raw_reduction_pct": by_topology["1d_m6"]["mxfp8"]["bit_plane_raw_reduction_vs_wc_pct"],
            "mxfp8_1d_best_savings_vs_uniform_pct": by_topology["1d_m6"]["mxfp8"]["best_vs_uniform_random_savings_pct"],
            "nvfp4_2d_wc_vs_uniform_underprediction_pct": by_topology["2d_hb_4um"]["nvfp4"]["word_contiguous_vs_uniform_pct"],
            "nvfp4_2d_best_savings_vs_wc_raw_pct": by_topology["2d_hb_4um"]["nvfp4"]["best_vs_word_contiguous_raw_savings_pct"],
        },
    }
