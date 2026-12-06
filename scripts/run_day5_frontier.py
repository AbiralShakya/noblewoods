"""Day 5 Frontier Co-Design: PVT Corners, Sequential FFs, Real Qwen3 C_T Packing, Power-Density Pareto & Sparse Muon."""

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

from arch.tile import build_tile
from baselines.open_source_grounding import real_weight_vs_uniform_random_gap
from silicon.analytical import eval_seq_capture_analytical, eval_synchronous_3d_link_analytical
from silicon.spice_runner import simulate_seq_capture, sweep_pvt_corners
from silicon.tech_45nm import estimate_45nm_io_layout_area
from workloads.models import build_training_step_workload
from workloads.roofline_bridge import (
    ClusterConfig,
    evaluate_cluster_collective_step,
    solve_pareto_accelerators,
)
from workloads.weight_stats import evaluate_real_checkpoint_ct

RESULTS_DIR = ROOT / "results"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.5,
    "figure.dpi": 180,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def exp_a_pvt_and_seq_capture() -> Dict[str, Any]:
    """Experiment A: 45nm PVT corners, Lecture 10-11 sequential capture FFs, and bottom-up cell p*."""
    pvt_3d = sweep_pvt_corners("3d_bond", 4.0, vdds=(1.0, 0.75, 0.65), corners=("FF_0C", "TT_27C", "SS_85C"), sa_v_offset_mv=35.0)
    pvt_2d = sweep_pvt_corners("2d_wire", 2000.0, layer_name="M6", vdds=(1.0, 0.75, 0.65), corners=("FF_0C", "TT_27C", "SS_85C"), sa_v_offset_mv=35.0)

    seq_rows: List[Dict[str, Any]] = []
    for topo, sh in [("tg_ff", 1), ("tspc_ff", 1), ("pulsed_latch", 1), ("pulsed_latch", 4), ("pulsed_latch", 8), ("saff_rx", 1)]:
        for v in (1.0, 0.75, 0.65):
            sp = simulate_seq_capture(topo, vdd=v, lane_sharing=sh)  # type: ignore[arg-type]
            an = eval_seq_capture_analytical(topo, vdd=v, lane_sharing=sh)  # type: ignore[arg-type]
            seq_rows.append({
                "topo": topo,
                "lane_sharing": sh,
                "vdd": v,
                "passed": sp["passed"],
                "spice_tcq_ps": sp["t_cq_ps"],
                "analyt_tcq_ps": an.t_cq_ps,
                "spice_idle_clk_pj": sp["e_idle_clk_pj"],
                "analyt_idle_clk_pj": an.e_idle_clk_pj,
                "spice_e_rand_pj": sp["e_random_bit_pj"],
                "analyt_e_rand_pj": an.e_random_bit_pj,
            })

    sync_3d = [
        eval_synchronous_3d_link_analytical(pitch_um=4.0, vdd=v, seq_topo=st, lane_sharing=sh)
        for v in (1.0, 0.65)
        for st, sh in [("tg_ff", 1), ("tspc_ff", 1), ("pulsed_latch", 8), ("saff_rx", 1)]
    ]

    layout_cells = {}
    for k in ("inv_driver", "inv_ff", "tg_ff_io", "tspc_io", "pulsed_latch_4x", "zhang98_pd", "strongarm_sa", "hiraki95_cs", "serdes_4to1"):
        est = estimate_45nm_io_layout_area(k)  # type: ignore[arg-type]
        layout_cells[k] = {
            "active_transistor_count": est.active_transistor_count,
            "total_width_um": est.total_width_um,
            "cell_area_um2": est.cell_area_um2,
            "p_star_um": est.p_star_um,
            "per_lane_area_um2": est.per_lane_area_um2,
            "p_star_per_lane_um": est.p_star_per_lane_um,
            "analytical_default_um2": est.analytical_default_um2,
        }

    # Plot Figure 15
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    # Panel A: 3D 4um PVT Worst-Case Corner Slowdown + Failure Flag (0.65V SS_85C Zhang98)
    topos = ["full_swing", "zhang98_pd", "low_swing_sa", "hiraki95_cs"]
    t_names = ["Full-Swing\nCMOS", "Zhang98\nPseudo-Diff", "StrongARM\n(Vos=35mV)", "Hiraki95\nCharge-Share"]
    vdds = [1.0, 0.75, 0.65]
    x = np.arange(len(topos))
    w = 0.25
    v_cols = {1.0: "#1f77b4", 0.75: "#ff7f0e", 0.65: "#d62728"}
    for idx, v in enumerate(vdds):
        vals = []
        failed_x = []
        for ti, tp in enumerate(topos):
            cell = pvt_3d["grid"][tp][v]["SS_85C"]
            if cell["passed"]:
                vals.append(cell["delay_ps"])
            else:
                vals.append(1200.0)
                failed_x.append(ti + (idx - 1) * w)
        ax1.bar(x + (idx - 1) * w, vals, width=w, color=v_cols[v], label=f"SS_85C @ {v:.2f}V")
        for fx in failed_x:
            ax1.scatter([fx], [1200.0], marker="x", s=90, linewidths=2.5, color="black", zorder=6)
            ax1.annotate("FAIL", (fx, 1200.0), textcoords="offset points", xytext=(-13, 5), fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_names, fontsize=7.8)
    ax1.set_yscale("log")
    ax1.set_ylim(15, 2800)
    ax1.set_ylabel("SS_85C Delay on 3D 4um (ps)")
    ax1.set_title("PVT Cliff: Zhang98 Fails 0.65V SS_85C (ngspice)")
    ax1.legend(loc="upper left", fontsize=7.3)

    # Panel B: Sequential Capture Energy at 1.8 GHz (Vdd=1.0V & 0.65V)
    seq_v1 = [r for r in seq_rows if abs(r["vdd"] - 1.0) < 1e-6]
    xs = np.arange(len(seq_v1))
    idle_fj = np.array([r["spice_idle_clk_pj"] * 1e3 for r in seq_v1])
    data_fj = np.array([(r["spice_e_rand_pj"] - r["spice_idle_clk_pj"]) * 1e3 for r in seq_v1])
    ax2.bar(xs, idle_fj, color="#ff7f0e", label="Idle Clock/Precharge (fJ/bit)")
    ax2.bar(xs, data_fj, bottom=idle_fj, color="#1f77b4", label="0.25x Data Switching (fJ/bit)")
    ax2.axhline(4.2, color="#2ca02c", ls="--", lw=1.6, label="3D 4um Bond Cap Only (~4.2 fJ @ 1V)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["TG-FF\n(1x)", "TSPC\n(1x)", "Pulsed\n(1x)", "Pulsed\n(4x)", "Pulsed\n(8x)", "SAFF\nRX"], fontsize=7.5)
    ax2.set_ylabel("Capture Energy per Random Bit @ 1V (fJ/bit)")
    ax2.set_title("Seq Capture Zoo (ngspice 47): FF Exceeds 3D Bond!")
    ax2.legend(loc="upper left", fontsize=7.0)

    # Panel C: Synchronous 3D Link Energy Split (Bond vs Driver vs Seq Capture @ 0.65V) + p* annotation
    s_065 = [r for r in sync_3d if abs(r["vdd"] - 0.65) < 1e-6]
    xs3 = np.arange(len(s_065))
    b_only = np.array([r["e_bond_cap_only_pj"] * 1e3 for r in s_065])
    drv_only = np.array([(r["e_sync_total_pj"] - r["e_seq_capture_pj"] - r["e_bond_cap_only_pj"]) * 1e3 for r in s_065])
    seq_only = np.array([r["e_seq_capture_pj"] * 1e3 for r in s_065])
    ax3.bar(xs3, b_only, color="#2ca02c", label="3D Bond Cap")
    ax3.bar(xs3, drv_only, bottom=b_only, color="#9467bd", label="Comb TX/RX")
    ax3.bar(xs3, seq_only, bottom=b_only + drv_only, color="#d62728", label="Seq Capture FF")
    for xi, r in enumerate(s_065):
        tot = r["e_sync_total_pj"] * 1e3
        p_um = np.sqrt(r["io_area_um2"])
        ax3.annotate(f"p*={p_um:.2f}um", (xi, tot), textcoords="offset points", xytext=(-20, 4), fontsize=7.2)
    ax3.set_xticks(xs3)
    ax3.set_xticklabels(["TG-FF", "TSPC-FF", "Pulsed-8x", "SAFF-RX"], fontsize=8.0)
    ax3.set_ylim(0, 12.2)
    ax3.set_ylabel("Synchronous 3D 4um @0.65V Energy (fJ/bit)")
    ax3.set_title("Sync 3D Link Budget & Derived 45nm p*")
    ax3.legend(loc="upper left", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig15_pvt_corners_and_seq_capture.png")
    plt.close(fig)

    # Flatten grid floats for JSON
    pvt_3d_json = {**pvt_3d, "grid": {tp: {str(vk): vv for vk, vv in vd.items()} for tp, vd in pvt_3d["grid"].items()}}
    pvt_2d_json = {**pvt_2d, "grid": {tp: {str(vk): vv for vk, vv in vd.items()} for tp, vd in pvt_2d["grid"].items()}}
    return {
        "pvt_3d_4um": pvt_3d_json,
        "pvt_2d_2mm": pvt_2d_json,
        "seq_capture_rows": seq_rows,
        "sync_3d_summary": sync_3d,
        "layout_cells_45nm": layout_cells,
    }


def exp_b_real_qwen3_packing() -> Dict[str, Any]:
    """Experiment B: Real Qwen3-0.6B safetensors weights vs uniform random + spatial packing C_T ablation."""
    gap_q = real_weight_vs_uniform_random_gap("Qwen3-0.6B", "q_proj", max_weights=65536, layer_idx=0)
    gap_smol = real_weight_vs_uniform_random_gap("SmolLM2-135M", "q_proj", max_weights=65536, layer_idx=0)

    packing_grid: List[Dict[str, Any]] = []
    for proj in ("q_proj", "up_proj", "down_proj"):
        for prec in ("nvfp4", "mxfp8", "int8", "bf16"):
            for topo in ("1d_m6", "2d_hb_4um"):
                for pack in ("word_contiguous", "bit_plane_msb_grouped", "col_major_bitplane"):
                    for cod in ("raw", "bus_invert"):
                        res = evaluate_real_checkpoint_ct(
                            model_hint="Qwen3-0.6B",
                            proj_kind=proj,  # type: ignore[arg-type]
                            precision=prec,  # type: ignore[arg-type]
                            topology=topo,   # type: ignore[arg-type]
                            packing=pack,    # type: ignore[arg-type]
                            coding=cod,      # type: ignore[arg-type]
                            max_weights=65536,
                            layer_idx=0,
                        )
                        packing_grid.append({
                            "proj": proj,
                            "precision": prec,
                            "topology": topo,
                            "packing": pack,
                            "coding": cod,
                            **res,
                        })

    # Plot Figure 16
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    precs = ("bf16", "int8", "mxfp8", "nvfp4")
    xp = np.arange(len(precs))
    w = 0.25
    q2d = gap_q["by_topology"]["2d_hb_4um"]
    ax1.bar(xp - w, [q2d[p]["uniform_random_e_ct_ff_per_bit"] for p in precs], width=w, color="#7f7f7f", label="Static Uniform (alpha=0.25)")
    ax1.bar(xp, [q2d[p]["word_contiguous_raw_e_ct_ff_per_bit"] for p in precs], width=w, color="#1f77b4", label="Qwen3-0.6B Word-Contig Raw")
    ax1.bar(xp + w, [q2d[p]["bit_plane_msb_grouped_bi_e_ct_ff_per_bit"] for p in precs], width=w, color="#2ca02c", label="Qwen3-0.6B BitPlane + Bus-Invert")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([p.upper() for p in precs])
    ax1.set_ylabel("2D 4um Hybrid-Bond C_T Energy (fJ / bit)")
    ax1.set_title(f"Real Weights vs Uniform Random ({gap_q['source_tensor'].split(':')[0]})")
    ax1.legend(fontsize=7.3)

    # Panel B: % Energy Reduction vs Word-Contiguous Raw on 1D M6 (Qwen3-0.6B q_proj)
    q_sub = [r for r in packing_grid if r["proj"] == "q_proj" and r["topology"] == "1d_m6"]
    def _red(pr: str, pk: str, cd: str) -> float:
        return next(r["reduction_vs_word_contiguous_raw_pct"] for r in q_sub if r["precision"] == pr and r["packing"] == pk and r["coding"] == cd)

    wb = np.arange(len(precs))
    w2 = 0.20
    ax2.bar(wb - 1.5 * w2, [_red(p, "bit_plane_msb_grouped", "raw") for p in precs], width=w2, color="#9467bd", label="BitPlane MSB Raw (0 extra wires)")
    ax2.bar(wb - 0.5 * w2, [_red(p, "col_major_bitplane", "raw") for p in precs], width=w2, color="#1f77b4", label="Col-Major BitPlane Raw (0 extra)")
    ax2.bar(wb + 0.5 * w2, [_red(p, "word_contiguous", "bus_invert") for p in precs], width=w2, color="#ff7f0e", label="Word-Contig + Bus-Invert")
    ax2.bar(wb + 1.5 * w2, [_red(p, "bit_plane_msb_grouped", "bus_invert") for p in precs], width=w2, color="#2ca02c", label="BitPlane + Bus-Invert")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(wb)
    ax2.set_xticklabels([p.upper() for p in precs])
    ax2.set_ylim(-18, 28)
    ax2.set_ylabel("C_T Energy Reduction vs Word-Contig Raw (%)")
    ax2.set_title("Spatial Packing x Bus-Invert Co-Design (1D M6)")
    ax2.legend(loc="upper left", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig16_real_qwen3_ct_packing.png")
    plt.close(fig)

    return {
        "qwen3_vs_uniform": gap_q,
        "smollm2_vs_uniform": gap_smol,
        "qwen3_packing_grid": packing_grid,
    }


def exp_c_power_density_pareto_sla() -> Dict[str, Any]:
    """Experiment C: Power-density (0.85 vs 1.5 W/mm2) & TPOT SLA (15 ms) constrained Pareto co-design."""
    pareto_runs: Dict[str, Any] = {}
    for arch in ("dense_3b", "inkling_2_mini", "qwen4_35b_a3b"):
        for tier in ("dram_3d_stacked", "hbm_25d_interposer", "none_on_die"):
            res = solve_pareto_accelerators(
                arch=arch,  # type: ignore[arg-type]
                memory_tier=tier,  # type: ignore[arg-type]
                max_power_density_w_mm2=0.85,
                max_tpot_ms=15.0,
                seq_len=4096,
                footprint_budget_mm2=100.0,
            )
            pareto_runs[f"{arch}__{tier}"] = res

    pareto_qwen_15w = solve_pareto_accelerators(
        arch="qwen4_35b_a3b",
        memory_tier="dram_3d_stacked",
        max_power_density_w_mm2=1.50,
        max_tpot_ms=15.0,
        seq_len=4096,
        footprint_budget_mm2=100.0,
    )

    # Plot Figure 17
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))
    # Panel A: Qwen4 3D-DRAM iso-100mm2 design space showing 0.85 W/mm2 thermal wall vs 1.50 W/mm2 liquid
    q_085 = pareto_runs["qwen4_35b_a3b__dram_3d_stacked"]
    pts_2d = [p for p in q_085["feasible_points"] if p["topology"] == "2d_planar"]
    pts_25d = [p for p in q_085["feasible_points"] if p["topology"] == "25d_interposer"]
    pts_3d_liq = [p for p in pareto_qwen_15w["feasible_points"] if p["topology"] == "3d_hybrid"]
    pts_3d_hot = [p for p in q_085["thermal_violating_points"] if p["topology"] == "3d_hybrid" and not p["passes_thermal"]]

    ax1.scatter([p["tokens_per_sec"] for p in pts_3d_hot], [p["tokens_per_joule"] for p in pts_3d_hot], alpha=0.22, s=14, color="#d62728", label="3D-Hybrid (>0.85 W/mm2 Therm Fail)")
    ax1.scatter([p["tokens_per_sec"] for p in pts_3d_liq], [p["tokens_per_joule"] for p in pts_3d_liq], alpha=0.55, s=18, color="#ff7f0e", label="3D-Hybrid Feasible at 1.50 W/mm2 Liquid")
    ax1.scatter([p["tokens_per_sec"] for p in pts_2d], [p["tokens_per_joule"] for p in pts_2d], alpha=0.65, s=20, color="#1f77b4", label="2D Checkerboard (<=0.85 W/mm2)")
    ax1.scatter([p["tokens_per_sec"] for p in pts_25d], [p["tokens_per_joule"] for p in pts_25d], alpha=0.65, s=18, color="#9467bd", label="2.5D Interposer (<=0.85 W/mm2)")
    pf_085 = q_085["pareto_frontier"]
    pf_150 = pareto_qwen_15w["pareto_frontier"]
    if pf_085:
        ax1.plot([p["tokens_per_sec"] for p in pf_085], [p["tokens_per_joule"] for p in pf_085], color="#084594", lw=2.2, label="Air-Cooled Pareto (<=0.85 W/mm2)")
    if pf_150:
        ax1.plot([p["tokens_per_sec"] for p in pf_150], [p["tokens_per_joule"] for p in pf_150], color="#b30000", ls="--", lw=2.2, label="Liquid-Cooled Pareto (<=1.50 W/mm2)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Decode Throughput (Tokens / sec)")
    ax1.set_ylabel("Energy Efficiency (Tokens / J)")
    ax1.set_title("Qwen4 + 3D-DRAM Thermal Ceiling (100 mm2, TPOT<=15ms)")
    ax1.legend(loc="upper left", fontsize=6.6)

    # Panel B: Best Feasible Tokens/J under <= 0.85 W/mm2 across Topologies & Tiers
    cases = [
        ("Dense-3B\n3D-DRAM", pareto_runs["dense_3b__dram_3d_stacked"]),
        ("Inkling\n3D-DRAM", pareto_runs["inkling_2_mini__dram_3d_stacked"]),
        ("Qwen4\n3D-DRAM", pareto_runs["qwen4_35b_a3b__dram_3d_stacked"]),
        ("Qwen4\n2.5D HBM", pareto_runs["qwen4_35b_a3b__hbm_25d_interposer"]),
        ("Qwen4\nOn-Die", pareto_runs["qwen4_35b_a3b__none_on_die"]),
    ]
    xc = np.arange(len(cases))
    w = 0.25
    for idx, (topo, label, col) in enumerate([("2d_planar", "2D Checkerboard", "#1f77b4"), ("25d_interposer", "2.5D Interposer", "#9467bd"), ("3d_hybrid", "3D Hybrid", "#2ca02c")]):
        vals = []
        for _, pr in cases:
            best = pr["best_by_topology"][topo]["best_tok_per_j"]
            vals.append(best["tokens_per_joule"] if best else 0.0)
        bars = ax2.bar(xc + (idx - 1) * w, vals, width=w, color=col, label=label)
        for bi, val in enumerate(vals):
            if val == 0.0:
                ax2.annotate("Therm\nFail", (xc[bi] + (idx - 1) * w, 3.0), ha="center", fontsize=6.2, color="#d62728", fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in cases], fontsize=7.6)
    ax2.set_yscale("log")
    ax2.set_ylim(1.5, 8000)
    ax2.set_ylabel("Best SLA-Feasible Tokens / J (<=0.85 W/mm2)")
    ax2.set_title("Feasible Winners Across Memory Tiers (100 mm2)")
    ax2.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig17_power_density_pareto_sla.png")
    plt.close(fig)

    # Compact JSON summary (strip full all_points list to keep JSON compact)
    compact: Dict[str, Any] = {}
    for k, v in {**pareto_runs, "qwen4_35b_a3b__dram_3d_stacked_1p5W": pareto_qwen_15w}.items():
        compact[k] = {
            "arch": v["arch"],
            "memory_tier": v["memory_tier"],
            "max_power_density_w_mm2": v["max_power_density_w_mm2"],
            "n_total": v["n_total"],
            "n_feasible": v["n_feasible"],
            "n_thermal_violations": v["n_thermal_violations"],
            "n_sla_violations": v["n_sla_violations"],
            "best_by_topology": v["best_by_topology"],
            "pareto_frontier": v["pareto_frontier"],
            "best_overall_tok_per_j": v["best_overall_tok_per_j"],
            "best_overall_tok_per_s": v["best_overall_tok_per_s"],
        }
    return compact


def exp_d_sparse_muon_overlap() -> Dict[str, Any]:
    """Experiment D: Active-Expert Sparse Muon vs Dense Muon vs AdamW + async overlap on 64 tiles."""
    t_25d = build_tile("25d_interposer", sram_mb=16.0)
    t_3d = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0)

    batches = [1, 2, 4, 8, 16, 32, 64]
    sweep_rows: List[Dict[str, Any]] = []
    for arch in ("inkling_2_mini", "qwen4_35b_a3b"):
        for b in batches:
            m_adam = build_training_step_workload(arch, batch_size=b, seq_len=1024, optimizer="adamw")  # type: ignore[arg-type]
            m_dmuon = build_training_step_workload(arch, batch_size=b, seq_len=1024, optimizer="muon", sparse_active_muon=False)  # type: ignore[arg-type]
            m_smuon = build_training_step_workload(arch, batch_size=b, seq_len=1024, optimizer="muon", sparse_active_muon=True)   # type: ignore[arg-type]

            cfg_hbm = ClusterConfig(n_tiles=64, tp_degree=4, ep_degree=8, pp_degree=2, fabric="pkg_25d_interposer")
            cfg_3d = ClusterConfig(n_tiles=64, tp_degree=4, ep_degree=8, pp_degree=2, fabric="on_die_3d_hb")
            cfg_ser = ClusterConfig(n_tiles=64, tp_degree=4, ep_degree=8, pp_degree=2, fabric="off_pkg_serdes")

            r_adam_hbm = evaluate_cluster_collective_step(m_adam, t_25d, cfg_hbm, memory_tier="hbm_25d_interposer")
            r_dmu_hbm = evaluate_cluster_collective_step(m_dmuon, t_25d, cfg_hbm, memory_tier="hbm_25d_interposer")
            r_smu_hbm = evaluate_cluster_collective_step(m_smuon, t_25d, cfg_hbm, memory_tier="hbm_25d_interposer", comm_overlap_eff=0.80)

            r_adam_3d = evaluate_cluster_collective_step(m_adam, t_3d, cfg_3d, memory_tier="dram_3d_stacked")
            r_smu_3d = evaluate_cluster_collective_step(m_smuon, t_3d, cfg_3d, memory_tier="dram_3d_stacked", comm_overlap_eff=0.80)

            r_adam_ser = evaluate_cluster_collective_step(m_adam, t_3d, cfg_ser, memory_tier="dram_3d_stacked", comm_overlap_eff=0.0)
            r_smu_ser_ov = evaluate_cluster_collective_step(m_smuon, t_3d, cfg_ser, memory_tier="dram_3d_stacked", comm_overlap_eff=0.80)

            sweep_rows.append({
                "arch": arch,
                "batch_size": b,
                "adam_hbm_ms": r_adam_hbm.latency_ms_per_step,
                "dmuon_hbm_ms": r_dmu_hbm.latency_ms_per_step,
                "smuon_hbm_ms": r_smu_hbm.latency_ms_per_step,
                "adam_hbm_ext_ms": r_adam_hbm.t_ext_mem_ms,
                "smuon_hbm_ext_ms": r_smu_hbm.t_ext_mem_ms,
                "adam_hbm_tok_j": r_adam_hbm.tokens_per_joule,
                "smuon_hbm_tok_j": r_smu_hbm.tokens_per_joule,
                "adam_3d_ms": r_adam_3d.latency_ms_per_step,
                "smuon_3d_ms": r_smu_3d.latency_ms_per_step,
                "adam_ser_ms": r_adam_ser.latency_ms_per_step,
                "smuon_ser_ov_ms": r_smu_ser_ov.latency_ms_per_step,
            })

    # Plot Figure 18
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4))
    qw = [r for r in sweep_rows if r["arch"] == "qwen4_35b_a3b"]
    bs = np.array([r["batch_size"] for r in qw])
    ax1.plot(bs, [r["dmuon_hbm_ms"] for r in qw], marker="^", ls=":", lw=1.8, color="#7f7f7f", label="Dense Muon (2.5D+HBM)")
    ax1.plot(bs, [r["adam_hbm_ms"] for r in qw], marker="o", ls="--", lw=2.0, color="#d62728", label="AdamW (2.5D+HBM)")
    ax1.plot(bs, [r["smuon_hbm_ms"] for r in qw], marker="s", ls="-", lw=2.2, color="#2ca02c", label="Sparse-Active Muon + 80% Overlap (2.5D+HBM)")
    ax1.plot(bs, [r["smuon_3d_ms"] for r in qw], marker="D", ls="-", lw=2.0, color="#1f77b4", label="Sparse-Active Muon + 80% Overlap (3D+3DDRAM)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Microbatch Size B (S=1024, 64 Tiles)")
    ax1.set_ylabel("Step Latency (ms)")
    ax1.set_title("Qwen4-35B-A3B: Sparse-Active Muon Beats AdamW Across B<=16")
    ax1.legend(loc="lower right", fontsize=7.0)

    # Panel B: Latency Speedup & Tokens/J Ratio (Sparse-Active Muon vs AdamW on 2.5D+HBM, Qwen4)
    sel_bs = [1, 2, 4, 8, 16, 32]
    qw_sel = [next(r for r in qw if r["batch_size"] == b) for b in sel_bs]
    xc = np.arange(len(sel_bs))
    lat_spd = [r["adam_hbm_ms"] / r["smuon_hbm_ms"] for r in qw_sel]
    tokj_ratio = [r["smuon_hbm_tok_j"] / r["adam_hbm_tok_j"] for r in qw_sel]
    ax2.bar(xc - 0.18, lat_spd, width=0.35, color="#1f77b4", label="Step Latency Speedup (AdamW / SparseMuon)")
    ax2.bar(xc + 0.18, tokj_ratio, width=0.35, color="#2ca02c", label="Energy Ratio (SparseMuon / AdamW Tok/J)")
    ax2.axhline(1.0, color="black", ls="--", lw=1.0, label="Parity (1.0x)")
    for xi, (ls_v, tr_v) in enumerate(zip(lat_spd, tokj_ratio)):
        ax2.annotate(f"{ls_v:.2f}x", (xi - 0.18, ls_v), textcoords="offset points", xytext=(-10, 3), fontsize=7.0)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([f"B={b}" for b in sel_bs], fontsize=8.0)
    ax2.set_ylim(0, 2.45)
    ax2.set_ylabel("Ratio Relative to AdamW (>1.0 = SparseMuon Wins)")
    ax2.set_title("2.5D+HBM Dual-Win Regime: B<=8 Beats Both Speed & Tok/J")
    ax2.legend(loc="upper right", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig18_sparse_muon_overlap_training.png")
    plt.close(fig)

    return {"sparse_muon_sweep": sweep_rows}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[Day5 1/4] Running 45nm PVT corners, Lecture 10-11 seq capture FFs & cell area p*...")
    exp_a = exp_a_pvt_and_seq_capture()
    print("[Day5 2/4] Profiling real Qwen3-0.6B safetensors weights & spatial C_T bit packing...")
    exp_b = exp_b_real_qwen3_packing()
    print("[Day5 3/4] Running power-density & TPOT SLA constrained Pareto solver...")
    exp_c = exp_c_power_density_pareto_sla()
    print("[Day5 4/4] Running sparse-active Muon + async collective overlap sweeps...")
    exp_d = exp_d_sparse_muon_overlap()

    out = {
        "experiment_a": exp_a,
        "experiment_b": exp_b,
        "experiment_c": exp_c,
        "experiment_d": exp_d,
    }
    (RESULTS_DIR / "day5_frontier.json").write_text(json.dumps(out, indent=2))
    print("Done! Saved fig15..fig18 and results/day5_frontier.json")


if __name__ == "__main__":
    main()
