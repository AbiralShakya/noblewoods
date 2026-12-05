"""Day 4 Frontier Experiments: Receiver Zoo & Domino SPICE, 2D C_T Matrix, 3D-DRAM Spill, Collectives & Muon Training."""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arch.tile import build_tile, inkling_loop_cache_hit
from baselines.open_source_grounding import (
    build_prior_art_comparison_matrix,
    omelet_static_table_blindspot_demo,
)
from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical
from silicon.spice_gen import export_spectre_scs
from silicon.spice_runner import (
    simulate_2d_wire,
    simulate_3d_bond,
    simulate_domino_coupling,
    simulate_low_swing_sa,
    sweep_receiver_crossover,
)
from workloads.models import (
    build_dense_baseline,
    build_inkling_2_mini,
    build_qwen4_35b_a3b,
    build_training_step_workload,
)
from workloads.roofline_bridge import (
    ClusterConfig,
    evaluate_cluster_collective_step,
    evaluate_model_on_tile,
    find_dual_ridge_points,
)
from workloads.weight_stats import evaluate_ct_matrix_bus

RESULTS_DIR = ROOT / "results"
CADENCE_DIR = ROOT / "cadence_decks"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "figure.dpi": 180,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def export_frontier_cadence_decks() -> List[str]:
    """Emit matching Cadence Spectre (.scs) decks for 2.5D, StrongARM, Hiraki95, and Domino."""
    CADENCE_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("interposer_25d_4000um.scs", "25d_interposer", 4000.0, 1.0, "M6", None),
        ("low_swing_sa_2d_5000um.scs", "low_swing_sa", 5000.0, 1.0, "M6", "2d_wire"),
        ("low_swing_sa_3d_4um.scs", "low_swing_sa", 4.0, 1.0, "M6", "3d_bond"),
        ("hiraki95_cs_2d_5000um.scs", "hiraki95_cs", 5000.0, 1.0, "M6", "2d_wire"),
        ("domino_coupling_2d_m8_3000um.scs", "domino_coupling", 3000.0, 1.0, "M8", "2d_wire"),
        ("domino_coupling_3d_4um.scs", "domino_coupling", 4.0, 0.75, "M8", "3d_bond"),
    ]
    written: List[str] = []
    for fname, kind, param, vdd, layer, sub_kind in specs:
        text = export_spectre_scs(
            kind=kind,  # type: ignore[arg-type]
            param_um=param,
            vdd=vdd,
            layer_name=layer,
            sub_kind=sub_kind,  # type: ignore[arg-type]
        )
        out_path = CADENCE_DIR / fname
        out_path.write_text(text)
        written.append(fname)
    return written


def exp_a_receiver_zoo_and_domino() -> Dict[str, Any]:
    """Experiment A: Live ngspice 47 receiver topology crossover L_RX* and 45nm Domino coupling proof."""
    rx_sweep_cyc = sweep_receiver_crossover(
        lengths_um=(200.0, 500.0, 1000.0, 2000.0, 5000.0),
        vdd=1.0,
        layer_name="M6",
        alpha_01=1.0,
        pitch_3d_um=4.0,
        include_spice=True,
    )
    rx_sweep = sweep_receiver_crossover(
        lengths_um=(200.0, 500.0, 1000.0, 2000.0, 5000.0),
        vdd=1.0,
        layer_name="M6",
        alpha_01=0.25,
        pitch_3d_um=4.0,
        include_spice=False,
    )
    rx_sweep["spice_2d"] = rx_sweep_cyc["spice_2d"]
    rx_sweep["spice_3d"] = rx_sweep_cyc["spice_3d"]

    domino_2d_rows: List[Dict[str, float]] = []
    domino_3d_rows: List[Dict[str, float]] = []
    for vdd in (1.0, 0.75, 0.65):
        d2_opp = simulate_domino_coupling("2d_wire", 3000.0, vdd=vdd, keeper_ratio=0.15, coupling_aggressors_opp=True, layer_name="M8")
        d2_q = simulate_domino_coupling("2d_wire", 3000.0, vdd=vdd, keeper_ratio=0.15, coupling_aggressors_opp=False, layer_name="M8")
        s2_cmos = simulate_2d_wire(3000.0, vdd=vdd, layer_name="M8", neighbor_mode="quiet")
        s2_sa = simulate_low_swing_sa("2d_wire", 3000.0, vdd=vdd, layer_name="M8")
        domino_2d_rows.append({
            "vdd": vdd,
            "droop_opp_pct": d2_opp["droop_frac"] * 100.0,
            "droop_quiet_pct": d2_q["droop_frac"] * 100.0,
            "v_out_glitch_max": d2_opp["v_out_glitch_max"],
            "domino_e_rand_pj": d2_opp["e_random_bit_pj"],
            "cmos_e_rand_pj": s2_cmos.e_random_bit_pj,
            "sa_e_rand_pj": s2_sa.e_random_bit_pj,
        })

        d3_opp = simulate_domino_coupling("3d_bond", 4.0, vdd=vdd, keeper_ratio=0.15, coupling_aggressors_opp=True, layer_name="M8")
        d3_q = simulate_domino_coupling("3d_bond", 4.0, vdd=vdd, keeper_ratio=0.15, coupling_aggressors_opp=False, layer_name="M8")
        s3_cmos = simulate_3d_bond(4.0, vdd=vdd, neighbor_mode="quiet")
        s3_sa = simulate_low_swing_sa("3d_bond", 4.0, vdd=vdd)
        domino_3d_rows.append({
            "vdd": vdd,
            "droop_opp_pct": d3_opp["droop_frac"] * 100.0,
            "droop_quiet_pct": d3_q["droop_frac"] * 100.0,
            "v_out_glitch_max": d3_opp["v_out_glitch_max"],
            "domino_e_rand_pj": d3_opp["e_random_bit_pj"],
            "cmos_e_rand_pj": s3_cmos.e_random_bit_pj,
            "sa_e_rand_pj": s3_sa.e_random_bit_pj,
        })

    # Plot Figure 11
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    mode_meta = [
        ("full_swing", "Full-Swing CMOS (Repeated)", "#1f77b4", "-"),
        ("zhang98_pd", "Zhang98 Pseudo-Diff RX", "#9467bd", "--"),
        ("low_swing_sa", "StrongARM SA (Kawaguchi98)", "#d62728", "-."),
        ("hiraki95_cs", "Hiraki95 Charge-Sharing", "#2ca02c", ":"),
    ]
    xs_mm = np.array(rx_sweep["lengths_um"], dtype=float) / 1000.0
    for m, label, col, ls in mode_meta:
        ys = [pt["e_total_pj"] for pt in rx_sweep_cyc["curves_2d"][m]]
        ax1.plot(xs_mm, ys, lw=2.0, ls=ls, color=col, label=label)
        sp_xs = [float(k) / 1000.0 for k in sorted(rx_sweep_cyc["spice_2d"].keys())]
        sp_ys = [rx_sweep_cyc["spice_2d"][k][m]["e_cycle_010_pj"] for k in sorted(rx_sweep_cyc["spice_2d"].keys())]
        ax1.scatter(sp_xs, sp_ys, color=col, s=26, zorder=5)
    c_zw = rx_sweep["crossovers_um"].get("unrepeated_fs_vs_zhang98_pd")
    c_zh = rx_sweep["crossovers_um"].get("zhang98_pd_vs_hiraki95_cs")
    if c_zw:
        ax1.axvline(c_zw / 1000.0, color="#9467bd", ls=":", lw=1.2, alpha=0.8)
    if c_zh:
        ax1.axvline(c_zh / 1000.0, color="#2ca02c", ls=":", lw=1.2, alpha=0.8)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("2D M6 Wire Length L (mm)")
    ax1.set_ylabel("0->1->0 Cycle Energy (pJ/cycle)")
    ax1.set_title("2D Receiver Zoo (Analytical + ngspice Dots)")
    ax1.legend(loc="upper left", fontsize=7.0)

    # Panel B: 3D 4um SPICE Comparison across all 4 receivers (cycle vs random-bit)
    sp3 = rx_sweep["spice_3d"]
    m_keys = ["full_swing", "zhang98_pd", "low_swing_sa", "hiraki95_cs"]
    m_names = ["Full-Swing\nCMOS", "Zhang98\nPseudo-Diff", "StrongARM\nSA", "Hiraki95\nCharge-Share"]
    x3 = np.arange(len(m_keys))
    e_cyc = [sp3[k]["e_cycle_010_pj"] * 1e3 for k in m_keys]  # fJ
    d_ps = [sp3[k]["delay_ps"] for k in m_keys]
    ax2_r = ax2.twinx()
    b1 = ax2.bar(x3 - 0.18, e_cyc, width=0.35, color="#1f77b4", label="Cycle Energy (fJ)")
    b2 = ax2_r.bar(x3 + 0.18, d_ps, width=0.35, color="#ff7f0e", alpha=0.85, label="Delay (ps)")
    ax2.set_xticks(x3)
    ax2.set_xticklabels(m_names, fontsize=8.0)
    ax2.set_ylabel("Cycle Energy on 3D 4um (fJ)")
    ax2_r.set_ylabel("Propagation Delay (ps)")
    ax2_r.grid(False)
    ax2.set_title("3D 4um Hybrid Bond: CMOS Wins All RX (ngspice)")
    lines_2 = [b1, b2]
    ax2.legend(lines_2, ["0->1->0 Energy (fJ)", "Delay (ps)"], loc="upper left", fontsize=7.5)

    # Panel C: Domino Coupling Droop (%) & 3D Energy Penalty vs Vdd
    vdds = [r["vdd"] for r in domino_3d_rows]
    xd = np.arange(len(vdds))
    ax3_r = ax3.twinx()
    ax3.bar(xd - 0.18, [r["droop_opp_pct"] for r in domino_2d_rows], width=0.32, color="#d62728", label="2D M8 3mm Opp Droop (%)")
    ax3.bar(xd + 0.18, [r["droop_opp_pct"] for r in domino_3d_rows], width=0.32, color="#ff9896", label="3D 4um Opp Droop (%)")
    e_ratio_3d = [r["domino_e_rand_pj"] / max(r["cmos_e_rand_pj"], 1e-12) for r in domino_3d_rows]
    ax3_r.plot(xd, e_ratio_3d, marker="o", lw=2.2, color="#1f77b4", label="3D Domino / CMOS Energy Ratio (x)")
    ax3.set_xticks(xd)
    ax3.set_xticklabels([f"{v:.2f}V" for v in vdds])
    ax3.set_ylim(0, 115)
    ax3_r.set_ylim(0, 6.0)
    ax3.set_ylabel("Dynamic Node Coupling Droop (%)")
    ax3_r.set_ylabel("3D Domino / Static CMOS Rand-Bit Energy (x)")
    ax3_r.grid(False)
    ax3.set_title("Why Domino Loses on Interconnects (ngspice)")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.9)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig11_receiver_zoo_and_domino_spice.png")
    plt.close(fig)

    # Convert dict keys in spice_2d and summary_2d to strings for clean JSON serialization
    rx_json = {
        **rx_sweep,
        "summary_2d": {str(k): v for k, v in rx_sweep["summary_2d"].items()},
        "spice_2d": {str(k): v for k, v in rx_sweep["spice_2d"].items()},
    }
    return {
        "receiver_crossover": rx_json,
        "domino_2d_m8_3mm": domino_2d_rows,
        "domino_3d_4um": domino_3d_rows,
    }


def exp_b_ct_matrix_and_baselines() -> Dict[str, Any]:
    """Experiment B: Formal Lecture 13 C_T energy matrix (V-S-G-S-V-S vs Bus-Invert vs Raw) & prior art."""
    precisions = ("nvfp4", "mxfp8", "int8", "bf16")
    topologies = ("1d_m6", "2d_hb_4um", "2d_hb_2um")
    codings = ("raw", "bus_invert", "vsgsvs_shield")

    ct_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for topo in topologies:
        ct_results[topo] = {}
        for prec in precisions:
            for cod in codings:
                ct_results[topo][f"{prec}_{cod}"] = evaluate_ct_matrix_bus(
                    precision=prec,  # type: ignore[arg-type]
                    topology=topo,   # type: ignore[arg-type]
                    coding=cod,      # type: ignore[arg-type]
                    use_block_nvfp4=True,
                )

    prior_art = build_prior_art_comparison_matrix()
    blindspots = omelet_static_table_blindspot_demo()

    # Plot Figure 12
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    xp = np.arange(len(precisions))
    w = 0.25
    colors = {"raw": "#1f77b4", "bus_invert": "#2ca02c", "vsgsvs_shield": "#ff7f0e"}
    labels_c = {"raw": "Raw", "bus_invert": "Bus-Invert (1.125-1.25x area)", "vsgsvs_shield": "V-S-G-S-V-S Shield (2.0x area)"}

    for idx, cod in enumerate(codings):
        vals_1d = [ct_results["1d_m6"][f"{p}_{cod}"]["e_ct_ff_per_bit"] for p in precisions]
        ax1.bar(xp + (idx - 1) * w, vals_1d, width=w, color=colors[cod], label=labels_c[cod])
    ax1.set_xticks(xp)
    ax1.set_xticklabels([p.upper() for p in precisions])
    ax1.set_ylabel("C_T Supply Energy (fJ / logical bit)")
    ax1.set_title("1D M6 (1mm) C_T Matrix Energy: Shielding Breaks INT8")
    ax1.legend(fontsize=7.2)

    for idx, cod in enumerate(codings):
        vals_2d = [ct_results["2d_hb_4um"][f"{p}_{cod}"]["e_ct_ff_per_bit"] for p in precisions]
        ax2.bar(xp + (idx - 1) * w, vals_2d, width=w, color=colors[cod], label=labels_c[cod])
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p.upper() for p in precisions])
    ax2.set_ylabel("C_T Supply Energy (fJ / logical bit)")
    ax2.set_title("2D 3D-HB (4um) 3x3 Stencil C_T Energy")
    ax2.legend(fontsize=7.2)

    # Panel C: Area-Overhead vs C_T Energy-Delay-Area Pareto on block-NVFP4 & INT8 (2D HB 4um)
    for prec, marker in [("nvfp4", "o"), ("int8", "s")]:
        areas = [ct_results["2d_hb_4um"][f"{prec}_{cod}"]["wire_pitch_or_area_overhead"] for cod in codings]
        ades = [ct_results["2d_hb_4um"][f"{prec}_{cod}"]["area_delay_energy_product"] for cod in codings]
        ax3.plot(areas, ades, marker=marker, lw=2.0, markersize=7, label=f"{prec.upper()} (2D HB 4um)")
        for cod, a, ade in zip(codings, areas, ades):
            short = "Raw" if cod == "raw" else ("BI" if cod == "bus_invert" else "Shield")
            ax3.annotate(short, (a, ade), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
    ax3.set_xlim(0.95, 2.18)
    ax3.set_ylim(25, 72)
    ax3.set_xlabel("Wire / Bond Area Overhead (x)")
    ax3.set_ylabel("Area x Delay x Energy (ADE) Cost")
    ax3.set_title("Why Bus-Invert Beats Shielding on Area-Energy")
    ax3.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig12_ct_matrix_shielding_vs_businvert.png")
    plt.close(fig)

    return {
        "ct_matrix": ct_results,
        "prior_art_matrix": prior_art,
        "omelet_blindspot_demo": blindspots,
    }


def exp_c_3d_dram_and_collectives() -> Dict[str, Any]:
    """Experiment C: 3D-Stacked DRAM vs 2.5D HBM spill & 64-tile All-Reduce/All-to-All/Loop-PP collectives."""
    t_3d = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0)
    t_25d = build_tile("25d_interposer", sram_mb=16.0)
    t_2d = build_tile("2d_planar", sram_mb=16.0, layout_pattern="clustered_checkerboard")

    tiers = ("none_on_die", "dram_3d_stacked", "hbm_25d_interposer", "off_chip_lpddr_dram")
    tier_labels = {
        "none_on_die": "Ideal On-Die\n(No Spill)",
        "dram_3d_stacked": "3D-Stacked\nDRAM (1.1pJ/b)",
        "hbm_25d_interposer": "2.5D HBM\n(4.2pJ/b)",
        "off_chip_lpddr_dram": "Off-Pkg DRAM\n(12.5pJ/b)",
    }
    spill_rows: List[Dict[str, Any]] = []
    for tier in tiers:
        m_ink = build_inkling_2_mini(batch_size=8, seq_len=4096, loop_sram_cache_hit=inkling_loop_cache_hit(t_3d.sram_mb))
        m_qw = build_qwen4_35b_a3b(batch_size=8, seq_len=4096)
        r_ink = evaluate_model_on_tile(m_ink, t_3d, 8, 4096, memory_tier=tier)  # type: ignore[arg-type]
        r_qw = evaluate_model_on_tile(m_qw, t_3d, 8, 4096, memory_tier=tier)    # type: ignore[arg-type]
        spill_rows.append({
            "tier": tier,
            "inkling_tok_per_j": r_ink.tokens_per_joule,
            "inkling_tok_per_s": r_ink.tokens_per_sec,
            "inkling_e_ext_mj": r_ink.e_ext_mem_mj,
            "qwen4_tok_per_j": r_qw.tokens_per_joule,
            "qwen4_tok_per_s": r_qw.tokens_per_sec,
            "qwen4_e_ext_mj": r_qw.e_ext_mem_mj,
        })

    # 64-tile Cluster Collectives: Loop-PP vs naive 1F1B unrolled (Inkling) + All-to-All fabrics (Qwen4)
    m_ink_64 = build_inkling_2_mini(batch_size=64, seq_len=4096, loop_sram_cache_hit=inkling_loop_cache_hit(16.0 * 64.0))
    m_qw_64 = build_qwen4_35b_a3b(batch_size=64, seq_len=4096)

    loop_pp_rows: List[Dict[str, Any]] = []
    for mem in ("none_on_die", "dram_3d_stacked"):
        for pp_sched in ("loop_pp", "naive_1f1b_unrolled"):
            cfg = ClusterConfig(n_tiles=64, tp_degree=4, ep_degree=8, pp_degree=2, fabric="on_die_3d_hb", pp_schedule=pp_sched)  # type: ignore[arg-type]
            res = evaluate_cluster_collective_step(m_ink_64, t_3d, cfg, memory_tier=mem)  # type: ignore[arg-type]
            loop_pp_rows.append({
                "pp_schedule": pp_sched,
                "memory_tier": mem,
                "tok_per_j": res.tokens_per_joule,
                "tok_per_s": res.tokens_per_sec,
                "e_collective_mj": res.e_collective_mj,
                "t_collective_ms": res.t_collective_ms,
                "e_ext_mem_mj": res.e_ext_mem_mj,
            })

    qwen_system_rows: List[Dict[str, Any]] = []
    sys_specs = [
        ("2D CB\nNoC+HBM", t_2d, "on_die_2d_noc", "hbm_25d_interposer"),
        ("2.5D Int\nRDL+HBM", t_25d, "pkg_25d_interposer", "hbm_25d_interposer"),
        ("3D 0.65V\nHB+HBM", t_3d, "on_die_3d_hb", "hbm_25d_interposer"),
        ("3D 0.65V\nHB+3DDRAM", t_3d, "on_die_3d_hb", "dram_3d_stacked"),
    ]
    for label, tile_obj, fab, mem in sys_specs:
        cfg = ClusterConfig(n_tiles=64, tp_degree=4, ep_degree=8, pp_degree=2, fabric=fab)  # type: ignore[arg-type]
        res = evaluate_cluster_collective_step(m_qw_64, tile_obj, cfg, memory_tier=mem)      # type: ignore[arg-type]
        qwen_system_rows.append({
            "label": label,
            "fabric": fab,
            "memory_tier": mem,
            "tok_per_j": res.tokens_per_joule,
            "tok_per_s": res.tokens_per_sec,
            "e_collective_mj": res.e_collective_mj,
            "t_collective_ms": res.t_collective_ms,
            "e_ext_mem_mj": res.e_ext_mem_mj,
        })

    # Plot Figure 13
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    xt = np.arange(len(spill_rows))
    w = 0.35
    ax1.bar(xt - w / 2, [r["inkling_tok_per_j"] for r in spill_rows], width=w, color="#1f77b4", label="Inkling 2 Mini")
    ax1.bar(xt + w / 2, [r["qwen4_tok_per_j"] for r in spill_rows], width=w, color="#d62728", label="Qwen4-35B-A3B")
    ax1.set_xticks(xt)
    ax1.set_xticklabels([tier_labels[r["tier"]] for r in spill_rows], fontsize=7.6)
    ax1.set_yscale("log")
    ax1.set_ylabel("Energy Efficiency (Tokens / J)")
    ax1.set_title("3D-SRAM + External Spill Tier (3D Tile @0.65V, B=8)")
    ax1.legend(fontsize=7.8)

    # Panel B: Qwen4 64-Tile System Co-Design (Compute + Collective + External Memory)
    xq = np.arange(len(qwen_system_rows))
    ax2_r = ax2.twinx()
    b_tokj = ax2.bar(xq - 0.18, [r["tok_per_j"] for r in qwen_system_rows], width=0.34, color="#2ca02c", label="Tokens / J")
    b_ktps = ax2_r.bar(xq + 0.18, [r["tok_per_s"] / 1e3 for r in qwen_system_rows], width=0.34, color="#9467bd", label="Throughput (k tok/s)")
    ax2.set_xticks(xq)
    ax2.set_xticklabels([r["label"] for r in qwen_system_rows], fontsize=7.2)
    ax2.set_ylabel("Cluster Tokens / J")
    ax2_r.set_ylabel("Cluster Throughput (k tokens/sec)")
    ax2_r.grid(False)
    ax2.set_title("Qwen4 64-Tile System (TP=4, EP=8, PP=2, B=64)")
    ax2.legend([b_tokj, b_ktps], ["Tokens / J", "Throughput (k tok/s)"], loc="upper left", fontsize=7.5)

    # Panel C: Loop-PP vs Naive 1F1B Unrolled on Inkling 2 Mini (64-tile, 3D-DRAM & On-Die)
    lpp_labels = ["Loop-PP\n(On-Die)", "Naive 1F1B\n(On-Die)", "Loop-PP\n(3D-DRAM)", "Naive 1F1B\n(3D-DRAM)"]
    xl = np.arange(len(loop_pp_rows))
    ax3_r = ax3.twinx()
    b_l1 = ax3.bar(xl - 0.18, [r["tok_per_s"] / 1e6 for r in loop_pp_rows], width=0.34, color="#1f77b4", label="Throughput (M tok/s)")
    b_l2 = ax3_r.bar(xl + 0.18, [r["tok_per_j"] for r in loop_pp_rows], width=0.34, color="#ff7f0e", label="Tokens / J")
    ax3.set_xticks(xl)
    ax3.set_xticklabels(lpp_labels, fontsize=7.8)
    ax3.set_ylim(0, 3.1)
    ax3_r.set_ylim(0, 1550)
    ax3.set_ylabel("Cluster Throughput (M tokens/s)")
    ax3_r.set_ylabel("Cluster Tokens / J")
    ax3_r.grid(False)
    ax3.set_title("Inkling 2 Mini Loop-PP vs Naive 1F1B (64-Tile)")
    ax3.legend([b_l1, b_l2], ["Throughput (M tok/s)", "Tokens / J"], loc="upper right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig13_collectives_and_3d_dram_spill.png")
    plt.close(fig)

    return {
        "memory_tier_spill_3d_b8": spill_rows,
        "inkling_loop_pp_64tile": loop_pp_rows,
        "qwen4_64tile_systems": qwen_system_rows,
    }


def exp_d_training_adamw_vs_muon() -> Dict[str, Any]:
    """Experiment D: CS 312 Deep Learning Alchemy co-design — AdamW vs Muon across microbatch and packaging."""
    t_2d = build_tile("2d_planar", sram_mb=16.0, layout_pattern="clustered_checkerboard")
    t_25d = build_tile("25d_interposer", sram_mb=16.0)
    t_3d = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0)

    micro_batches = [1, 2, 4, 8, 16, 32]
    microbatch_sweep: List[Dict[str, Any]] = []
    for b in micro_batches:
        row: Dict[str, Any] = {"batch_size": b, "seq_len": 1024}
        for opt in ("adamw", "muon"):
            m_qw = build_training_step_workload("qwen4_35b_a3b", batch_size=b, seq_len=1024, optimizer=opt)  # type: ignore[arg-type]
            r_hbm = evaluate_model_on_tile(m_qw, t_25d, batch_size=b, seq_len=1024, n_tiles_scale=64, memory_tier="hbm_25d_interposer")
            r_3d = evaluate_model_on_tile(m_qw, t_3d, batch_size=b, seq_len=1024, n_tiles_scale=64, memory_tier="dram_3d_stacked")
            row[f"qwen4_{opt}_ai"] = m_qw.overall_ai
            row[f"qwen4_{opt}_25d_hbm_tok_s"] = r_hbm.tokens_per_sec
            row[f"qwen4_{opt}_25d_hbm_tok_j"] = r_hbm.tokens_per_joule
            row[f"qwen4_{opt}_25d_hbm_t_ext_ms"] = r_hbm.t_ext_mem_ms
            row[f"qwen4_{opt}_25d_hbm_ext_pct"] = r_hbm.t_ext_mem_ms / max(r_hbm.latency_ms_per_step, 1e-12) * 100.0
            row[f"qwen4_{opt}_3d_dram_tok_s"] = r_3d.tokens_per_sec
            row[f"qwen4_{opt}_3d_dram_tok_j"] = r_3d.tokens_per_joule
            row[f"qwen4_{opt}_3d_dram_t_ext_ms"] = r_3d.t_ext_mem_ms
            row[f"qwen4_{opt}_3d_dram_ext_pct"] = r_3d.t_ext_mem_ms / max(r_3d.latency_ms_per_step, 1e-12) * 100.0
        microbatch_sweep.append(row)

    # Ridge points across architectures at S=1024 on 64 tiles
    arch_ridge_rows: List[Dict[str, Any]] = []
    for arch in ("dense_3b", "inkling_2_mini", "qwen4_35b_a3b"):
        for opt in ("adamw", "muon"):
            builder = lambda batch_size, seq_len, _a=arch, _o=opt: build_training_step_workload(
                _a, batch_size=batch_size, seq_len=seq_len, optimizer=_o  # type: ignore[arg-type]
            )
            bt_hbm, be_hbm = find_dual_ridge_points(
                builder, t_25d, seq_len=1024, batch_grid=(1, 2, 4, 8, 16, 32, 64, 128),
                memory_tier="hbm_25d_interposer", n_tiles_scale=64,
            )
            bt_3d, be_3d = find_dual_ridge_points(
                builder, t_3d, seq_len=1024, batch_grid=(1, 2, 4, 8, 16, 32, 64, 128),
                memory_tier="dram_3d_stacked", n_tiles_scale=64,
            )
            m_ref = build_training_step_workload(arch, batch_size=8, seq_len=1024, optimizer=opt)  # type: ignore[arg-type]
            r_2d = evaluate_model_on_tile(m_ref, t_2d, 8, 1024, n_tiles_scale=64, memory_tier="hbm_25d_interposer")
            r_3d = evaluate_model_on_tile(m_ref, t_3d, 8, 1024, n_tiles_scale=64, memory_tier="dram_3d_stacked")
            arch_ridge_rows.append({
                "arch": arch,
                "optimizer": opt,
                "overall_ai_b8": m_ref.overall_ai,
                "hbm_b_crit_time": bt_hbm,
                "hbm_b_crit_energy": be_hbm,
                "dram3d_b_crit_time": bt_3d,
                "dram3d_b_crit_energy": be_3d,
                "t_ext_2d_hbm_ms": r_2d.t_ext_mem_ms,
                "t_ext_3d_dram_ms": r_3d.t_ext_mem_ms,
                "tok_per_s_3d_dram": r_3d.tokens_per_sec,
                "tok_per_j_3d_dram": r_3d.tokens_per_joule,
            })

    # Plot Figure 14
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    bs = np.array([r["batch_size"] for r in microbatch_sweep])
    ax1.plot(bs, [r["qwen4_adamw_25d_hbm_ext_pct"] for r in microbatch_sweep], marker="o", lw=2.0, ls="--", color="#d62728", label="AdamW Ext-Mem Share (2.5D+HBM)")
    ax1.plot(bs, [r["qwen4_muon_25d_hbm_ext_pct"] for r in microbatch_sweep], marker="s", lw=2.0, ls="-", color="#d62728", label="Muon Ext-Mem Share (2.5D+HBM)")
    ax1.plot(bs, [r["qwen4_adamw_3d_dram_ext_pct"] for r in microbatch_sweep], marker="o", lw=2.0, ls="--", color="#2ca02c", label="AdamW Ext-Mem Share (3D+3D-DRAM)")
    ax1.plot(bs, [r["qwen4_muon_3d_dram_ext_pct"] for r in microbatch_sweep], marker="s", lw=2.0, ls="-", color="#2ca02c", label="Muon Ext-Mem Share (3D+3D-DRAM)")
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0, 78)
    ax1.set_xlabel("Microbatch Size B (S=1024, 64 Tiles)")
    ax1.set_ylabel("External Memory Share of Step Time (%)")
    ax1.set_title("Muon Cuts Ext-Mem Stall Share (<6% vs ~60%)")
    ax1.legend(loc="upper right", fontsize=7.2)

    # Panel B: External Memory Latency Cut & Throughput Gain at B=2, S=1024
    r_b2 = next(r for r in microbatch_sweep if r["batch_size"] == 2)
    cats = ["2.5D+HBM\nExt Mem Stall", "3D+3D-DRAM\nExt Mem Stall"]
    xc = np.arange(len(cats))
    ax2.bar(xc - 0.18, [r_b2["qwen4_adamw_25d_hbm_t_ext_ms"], r_b2["qwen4_adamw_3d_dram_t_ext_ms"]], width=0.34, color="#ff7f0e", label="AdamW (16 B/param)")
    ax2.bar(xc + 0.18, [r_b2["qwen4_muon_25d_hbm_t_ext_ms"], r_b2["qwen4_muon_3d_dram_t_ext_ms"]], width=0.34, color="#1f77b4", label="Muon (6 B/param + NS)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("External Memory Stall Time (ms / step)")
    ax2.set_title("Low-Batch RL/Post-Train Stall Cut (B=2, Qwen4)")
    ax2.legend(fontsize=7.6)

    # Panel C: B_crit^energy Shift across Architectures (2.5D+HBM, S=1024)
    arches = ["dense_3b", "inkling_2_mini", "qwen4_35b_a3b"]
    arch_names = ["Dense-3B", "Inkling-2-Mini", "Qwen4-35B-A3B"]
    xa = np.arange(len(arches))
    adam_be = [next(r["hbm_b_crit_energy"] for r in arch_ridge_rows if r["arch"] == a and r["optimizer"] == "adamw") for a in arches]
    muon_be = [next(r["hbm_b_crit_energy"] for r in arch_ridge_rows if r["arch"] == a and r["optimizer"] == "muon") for a in arches]
    ax3.bar(xa - 0.18, adam_be, width=0.34, color="#d62728", label="AdamW B_crit^energy")
    ax3.bar(xa + 0.18, muon_be, width=0.34, color="#2ca02c", label="Muon B_crit^energy")
    ax3.set_xticks(xa)
    ax3.set_xticklabels(arch_names)
    ax3.set_ylabel("Energy Ridge Point B_crit^energy (Batch)")
    ax3.set_title("Muon Collapses Training Energy Ridge Point")
    ax3.legend(fontsize=7.6)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig14_training_adamw_vs_muon_dual_roofline.png")
    plt.close(fig)

    return {
        "microbatch_sweep_qwen4": microbatch_sweep,
        "arch_ridge_summary": arch_ridge_rows,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[Day4 1/4] Running ngspice 47 receiver zoo & 45nm Domino coupling proof + Spectre export...")
    decks = export_frontier_cadence_decks()
    exp_a = exp_a_receiver_zoo_and_domino()
    print("[Day4 2/4] Evaluating formal Lecture 13 C_T matrices & prior-art comparison...")
    exp_b = exp_b_ct_matrix_and_baselines()
    print("[Day4 3/4] Running 3D-stacked DRAM vs 2.5D HBM spill & 64-tile collectives...")
    exp_c = exp_c_3d_dram_and_collectives()
    print("[Day4 4/4] Running CS 312 distributed training co-design (AdamW vs Muon)...")
    exp_d = exp_d_training_adamw_vs_muon()

    out = {
        "cadence_decks_exported": decks,
        "experiment_a": exp_a,
        "experiment_b": exp_b,
        "experiment_c": exp_c,
        "experiment_d": exp_d,
    }
    (RESULTS_DIR / "day4_frontier.json").write_text(json.dumps(out, indent=2))
    print("Done! Saved fig11..fig14 and results/day4_frontier.json")


if __name__ == "__main__":
    main()
