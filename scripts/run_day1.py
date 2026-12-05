"""End-to-end Day 1 simulation pipeline: SPICE sweeps, Spectre export, model mapping, and figures."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arch.tile import build_tile
from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical
from silicon.spice_gen import export_spectre_scs
from silicon.spice_runner import measure_fo4, simulate_2d_wire, simulate_3d_bond
from workloads.models import (
    build_dense_baseline,
    build_inkling_2_mini,
    build_qwen4_35b_a3b,
)
from workloads.roofline_bridge import (
    evaluate_model_on_tile,
    find_dual_ridge_points,
    optimize_vdd_link,
)
from workloads.weight_stats import summarize_all_precisions

RESULTS_DIR = ROOT / "results"
CADENCE_DIR = ROOT / "cadence_decks"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def run_spice_calibration() -> dict:
    """Run live ngspice sweeps and quantify exact agreement vs analytical models."""
    fo4 = measure_fo4(1.0)
    lengths_2d = [500.0, 1000.0, 2000.0, 4000.0, 6000.0]
    pitches_3d = [1.5, 2.5, 4.0, 8.0, 15.0, 40.0]

    rows_2d = []
    for L in lengths_2d:
        sp = simulate_2d_wire(L, vdd=1.0, layer_name="M6", neighbor_mode="quiet")
        an = eval_2d_wire_analytical(L, vdd=1.0, layer_name="M6", signaling="full_swing", alpha_01=0.25)
        rows_2d.append({
            "length_um": L,
            "spice_delay_ps": sp.delay_ps,
            "analyt_delay_ps": an.delay_ps,
            "delay_err_pct": abs(sp.delay_ps - an.delay_ps) / sp.delay_ps * 100.0,
            "spice_e_random_pj": sp.e_random_bit_pj,
            "analyt_e_random_pj": an.e_total_pj,
            "energy_err_pct": abs(sp.e_random_bit_pj - an.e_total_pj) / sp.e_random_bit_pj * 100.0,
        })

    rows_3d = []
    for p in pitches_3d:
        sp = simulate_3d_bond(p, vdd=1.0, neighbor_mode="quiet")
        an = eval_3d_bond_analytical(p, vdd=1.0, signaling="full_swing", alpha_01=0.25)
        rows_3d.append({
            "pitch_um": p,
            "spice_delay_ps": sp.delay_ps,
            "analyt_delay_ps": an.delay_ps,
            "delay_err_pct": abs(sp.delay_ps - an.delay_ps) / sp.delay_ps * 100.0,
            "spice_e_random_pj": sp.e_random_bit_pj,
            "analyt_e_random_pj": an.e_total_pj,
            "energy_err_pct": abs(sp.e_random_bit_pj - an.e_total_pj) / sp.e_random_bit_pj * 100.0,
        })

    # Also test Vdd scaling in SPICE on 2D 2mm vs 3D 4um
    vdd_sweep = []
    for v in [0.6, 0.75, 0.9, 1.0]:
        s2 = simulate_2d_wire(2000.0, vdd=v, layer_name="M6", neighbor_mode="quiet")
        s3 = simulate_3d_bond(4.0, vdd=v, neighbor_mode="quiet")
        vdd_sweep.append({
            "vdd": v,
            "spice_2d_2mm_delay_ps": s2.delay_ps,
            "spice_2d_2mm_e_pj": s2.e_random_bit_pj,
            "spice_3d_4um_delay_ps": s3.delay_ps,
            "spice_3d_4um_e_pj": s3.e_random_bit_pj,
        })

    return {"fo4": fo4, "sweep_2d": rows_2d, "sweep_3d": rows_3d, "vdd_sweep": vdd_sweep}


def export_cadence_decks() -> None:
    """Write matching Spectre .scs decks for Princeton server calibration."""
    CADENCE_DIR.mkdir(parents=True, exist_ok=True)
    for L in (1000.0, 2000.0, 5000.0):
        (CADENCE_DIR / f"wire_2d_m6_{int(L)}um.scs").write_text(
            export_spectre_scs("2d_wire", L, vdd=1.0, layer_name="M6")
        )
    for p in (2.0, 4.0, 10.0, 40.0):
        (CADENCE_DIR / f"bond_3d_{int(p)}um.scs").write_text(
            export_spectre_scs("3d_bond", p, vdd=1.0)
        )


def make_figures(calib: dict) -> dict:
    """Generate all 5 Day-1 publication figures and return key numeric summary."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: SPICE vs Analytical & Signaling Inversion (2D vs 3D) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    lengths = np.linspace(250, 6000, 50)
    e2d_fs = [eval_2d_wire_analytical(L, 1.0, "M6", "full_swing").e_total_pj for L in lengths]
    e2d_ls = [eval_2d_wire_analytical(L, 1.0, "M6", "low_swing_sa").e_total_pj for L in lengths]
    ax1.plot(lengths / 1000.0, e2d_fs, lw=2.2, label="2D M6 Full-Swing (Analytical)")
    ax1.plot(lengths / 1000.0, e2d_ls, lw=2.2, ls="--", label="2D M6 Low-Swing + Sense-Amp")
    sp2_x = [r["length_um"] / 1000.0 for r in calib["sweep_2d"]]
    sp2_y = [r["spice_e_random_pj"] for r in calib["sweep_2d"]]
    ax1.scatter(sp2_x, sp2_y, s=55, zorder=5, color="#d62728", label="ngspice 45nm BSIM4 (Full-Swing)")
    ax1.set_xlabel("2D Manhattan Wire Length L (mm)")
    ax1.set_ylabel("Energy per Random Bit (pJ/bit)")
    ax1.set_title("2D On-Chip M6 Bus: Low-Swing Wins Above ~1.2 mm")
    ax1.legend()

    pitches = np.concatenate([np.linspace(1.0, 15.0, 40), np.linspace(25.0, 40.0, 10)])
    e3d_fs = [eval_3d_bond_analytical(p, 1.0, "full_swing").e_total_pj for p in pitches]
    e3d_fs_lo = [eval_3d_bond_analytical(p, 1.0, "full_swing", bond_scale=0.5).e_total_pj for p in pitches]
    e3d_fs_hi = [eval_3d_bond_analytical(p, 1.0, "full_swing", bond_scale=2.0).e_total_pj for p in pitches]
    e3d_ls = [eval_3d_bond_analytical(p, 1.0, "low_swing_sa").e_total_pj for p in pitches]
    ax2.plot(pitches, e3d_fs, lw=2.2, label="3D Bond Full-Swing Inverter (Analytical)")
    ax2.fill_between(pitches, e3d_fs_lo, e3d_fs_hi, alpha=0.2, label="Bond R/C Sensitivity [0.5x–2.0x]")
    ax2.plot(pitches, e3d_ls, lw=2.2, ls="--", label="3D Bond Low-Swing + Sense-Amp")
    sp3_x = [r["pitch_um"] for r in calib["sweep_3d"]]
    sp3_y = [r["spice_e_random_pj"] for r in calib["sweep_3d"]]
    ax2.scatter(sp3_x, sp3_y, s=55, zorder=5, color="#d62728", label="ngspice 3x3 Coupled Grid")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("3D Bond Pitch p (µm)")
    ax2.set_ylabel("Energy per Random Bit (pJ/bit)")
    ax2.set_title("3D Bond: SA Floor Flips Winner to Full-Swing Inverter")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig1_spice_vs_analytical.png")
    plt.close(fig)

    # --- Figure 2: Pitch Wall p* & Wide-and-Slow Vdd Pareto Frontier ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    p_sweep = np.geomspace(1.0, 40.0, 45)
    for sig, lbl, style in [
        ("full_swing", "3D Full-Swing Inv (p* = 1.5 µm)", "-"),
        ("low_swing_sa", "3D Low-Swing SA (p* = 5.0 µm)", "--"),
        ("serdes_4to1", "3D 4:1 SerDes (eff p* = 4.0 µm)", ":"),
    ]:
        bw_dens = [
            build_tile("3d_hybrid", sram_mb=16.0, bond_pitch_um=float(p), signaling=sig).bandwidth_density_tbps_mm2
            for p in p_sweep
        ]
        ax1.plot(p_sweep, bw_dens, lw=2.2, ls=style, label=lbl)
    bw_2d = build_tile("2d_planar", sram_mb=16.0, signaling="full_swing").bandwidth_density_tbps_mm2
    ax1.axhline(bw_2d, color="black", ls="-.", lw=1.6, label=f"2D Planar M8 Baseline ({bw_2d:.3f} TB/s/mm²)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Nominal Bond Pitch p (µm)")
    ax1.set_ylabel("Logic Bandwidth Density (TB/s/mm²)")
    ax1.set_title("Layout Pitch Wall p* Caps Bandwidth Density")
    ax1.legend()

    vdds = [0.55, 0.65, 0.75, 0.85, 1.0]
    for topo, p_val, lbl, col, dy in [
        ("2d_planar", 0.80, "2D Planar M8 (16 MB)", "#1f77b4", 4),
        ("3d_hybrid", 10.0, "3D Hybrid Bond (p = 10 µm)", "#ff7f0e", -11),
        ("3d_hybrid", 4.0, "3D Hybrid Bond (p = 4 µm)", "#2ca02c", -11),
        ("3d_hybrid", 2.0, "3D Hybrid Bond (p = 2 µm)", "#9467bd", 5),
    ]:
        xs, ys = [], []
        for v in vdds:
            t = build_tile(topo, sram_mb=16.0, vdd_link=v, bond_pitch_um=p_val, signaling="full_swing")
            xs.append(t.e_link_pj_per_bit * 1e3)  # fJ/bit
            ys.append(t.bandwidth_density_tbps_mm2)
        ax2.plot(xs, ys, marker="o", lw=2.0, color=col, label=lbl)
        ax2.annotate(f"{vdds[0]}V", (xs[0], ys[0]), textcoords="offset points", xytext=(3, dy), fontsize=7.5)
        ax2.annotate(f"{vdds[-1]}V", (xs[-1], ys[-1]), textcoords="offset points", xytext=(3, dy), fontsize=7.5)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Link + Transceiver Energy (fJ/bit, random data)")
    ax2.set_ylabel("Logic Bandwidth Density (TB/s/mm²)")
    ax2.set_title("Wide-and-Slow Vdd Scaling: 3D Trades Lanes for Vdd²")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_pitch_wall_and_vdd_pareto.png")
    plt.close(fig)

    # --- Figure 3: Dual Roofline & B_crit^time vs B_crit^energy ---
    batches = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    tile_2d = build_tile("2d_planar", sram_mb=16.0, vdd_link=1.0, signaling="full_swing")
    tile_3d = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0, signaling="full_swing")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for builder, name, col in [
        (build_dense_baseline, "Dense-3B-GQA", "#7f7f7f"),
        (build_inkling_2_mini, "Inkling-2-Mini (Looped MoE)", "#1f77b4"),
        (build_qwen4_35b_a3b, "Qwen4-35B-A3B (DeltaNet+MoE)", "#2ca02c"),
    ]:
        wf_2d, wf_3d = [], []
        tps_2d, tps_3d = [], []
        for b in batches:
            m = builder(batch_size=b, seq_len=4096)
            r2 = evaluate_model_on_tile(m, tile_2d, batch_size=b, seq_len=4096)
            r3 = evaluate_model_on_tile(m, tile_3d, batch_size=b, seq_len=4096)
            wf_2d.append(r2.wire_fraction_of_energy * 100.0)
            wf_3d.append(r3.wire_fraction_of_energy * 100.0)
            tps_2d.append(r2.tokens_per_joule)
            tps_3d.append(r3.tokens_per_joule)
        ax1.plot(batches, wf_2d, lw=2.0, ls="--", color=col, label=f"{name} (2D M8 16MB)")
        ax1.plot(batches, wf_3d, lw=2.2, ls="-", color=col, label=f"{name} (3D 4µm @ 0.65V)")
        ax2.plot(batches, tps_2d, lw=2.0, ls="--", color=col, label=f"{name} (2D)")
        ax2.plot(batches, tps_3d, lw=2.2, ls="-", color=col, label=f"{name} (3D)")

    ax1.axhline(50.0, color="#d62728", ls=":", lw=1.4, label="Energy Ridge (50% Wire vs MAC)")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Batch Size B")
    ax1.set_ylabel("Data-Movement Share of Total Energy (%)")
    ax1.set_title("Wire Energy Share: Compute-Bound in Time != Energy")
    ax1.set_ylim(0, 102)
    ax1.legend(fontsize=7.3)

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Batch Size B")
    ax2.set_ylabel("System Efficiency (Tokens / Joule)")
    ax2.set_title("Tokens / Joule Across Batch Size (S = 4096)")
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig3_dual_roofline_phase.png")
    plt.close(fig)

    # --- Figure 4: Iso-Constraint & Energy Breakdown (Inkling 2 Mini vs Qwen4-35B-A3B) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    configs = []
    for builder, mname in [(build_inkling_2_mini, "Inkling-2-Mini"), (build_qwen4_35b_a3b, "Qwen4-35B-A3B")]:
        m = builder(batch_size=8, seq_len=8192)
        t2_cap = build_tile("2d_planar", sram_mb=16.0, vdd_link=1.0, iso_mode="iso_capacity")
        t3_cap = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0, iso_mode="iso_capacity")
        r2 = evaluate_model_on_tile(m, t2_cap, batch_size=8, seq_len=8192)
        r3 = evaluate_model_on_tile(m, t3_cap, batch_size=8, seq_len=8192)
        configs.extend([(f"{mname}\n2D M8", r2), (f"{mname}\n3D 4µm@0.65V", r3)])

    x = np.arange(len(configs))
    macs = np.array([c[1].e_mac_mj for c in configs])
    sram = np.array([c[1].e_sram_array_mj for c in configs])
    red = np.array([c[1].e_redist_mj for c in configs])
    link = np.array([c[1].e_link_wire_or_bond_mj + c[1].e_link_drv_rx_mj + c[1].e_link_leak_mj for c in configs])

    ax1.bar(x, macs, label="MAC Compute", color="#4c72b0")
    ax1.bar(x, sram, bottom=macs, label="SRAM Sub-bank Array", color="#55a868")
    ax1.bar(x, red, bottom=macs + sram, label="Intra-Bank Redistribution", color="#c44e52")
    ax1.bar(x, link, bottom=macs + sram + red, label="2D Wire / 3D Bond + Rx", color="#dd8452")
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in configs], fontsize=8.5)
    ax1.set_ylabel("Energy per Step (mJ, Batch=8, S=8192)")
    ax1.set_title("Physical Energy Breakdown: Where the Joules Go")
    ax1.legend()

    # Operator-category breakdown for 3D vs 2D at B=1, S=16384
    cats = ["attn_proj", "attn_kv_or_state", "moe_router", "moe_ffn", "ngram_lookup"]
    cat_labels = ["Attn Proj", "KV / DeltaNet State", "Router", "MoE FFN", "N-gram Lookup"]
    m_ink = build_inkling_2_mini(batch_size=1, seq_len=16384)
    m_qw = build_qwen4_35b_a3b(batch_size=1, seq_len=16384)
    r_ink_2d = evaluate_model_on_tile(m_ink, tile_2d, 1, 16384)
    r_ink_3d = evaluate_model_on_tile(m_ink, tile_3d, 1, 16384)
    r_qw_2d = evaluate_model_on_tile(m_qw, tile_2d, 1, 16384)
    r_qw_3d = evaluate_model_on_tile(m_qw, tile_3d, 1, 16384)
    op_runs = [("Inkling 2D", r_ink_2d), ("Inkling 3D", r_ink_3d), ("Qwen4 2D", r_qw_2d), ("Qwen4 3D", r_qw_3d)]

    x2 = np.arange(len(op_runs))
    bottom = np.zeros(len(op_runs))
    colors = ["#4c72b0", "#8172b3", "#ccb974", "#dd8452", "#c44e52"]
    for cat, clbl, col in zip(cats, cat_labels, colors):
        vals = np.array([r[1].e_by_category_mj.get(cat, 0.0) for r in op_runs])
        ax2.bar(x2, vals, bottom=bottom, label=clbl, color=col)
        bottom += vals
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r[0] for r in op_runs], fontsize=8.8)
    ax2.set_ylim(0, float(np.max(bottom)) * 1.15)
    ax2.set_ylabel("Energy per Token (mJ, B=1, S=16K)")
    ax2.set_title("Operator Energy Split: Decode B=1, Context 16K")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig4_inkling_vs_qwen4_2d_vs_3d.png")
    plt.close(fig)

    # --- Figure 5: Context Scaling (DeltaNet vs GQA) & Weight Bit-Coupling Stats ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    seqs = [1024, 4096, 16384, 32768, 65536, 131072]
    for builder, name, col in [
        (build_dense_baseline, "Dense-3B (Full GQA)", "#7f7f7f"),
        (build_inkling_2_mini, "Inkling-2-Mini (20 SWA + 4 Global)", "#1f77b4"),
        (build_qwen4_35b_a3b, "Qwen4-35B-A3B (3:1 DeltaNet + QSA)", "#2ca02c"),
    ]:
        e_2d = [evaluate_model_on_tile(builder(1, s), tile_2d, 1, s).energy_mj_per_step for s in seqs]
        e_3d = [evaluate_model_on_tile(builder(1, s), tile_3d, 1, s).energy_mj_per_step for s in seqs]
        ax1.plot(np.array(seqs) / 1024.0, e_2d, ls="--", lw=1.9, color=col, label=f"{name} (2D)")
        ax1.plot(np.array(seqs) / 1024.0, e_3d, ls="-", lw=2.2, color=col, label=f"{name} (3D)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Context Length S (K tokens, Batch=1)")
    ax1.set_ylabel("Energy per Decode Token (mJ)")
    ax1.set_title("Long-Context Decode: DeltaNet + QSA vs. GQA")
    ax1.legend(fontsize=7.3)

    stats = summarize_all_precisions()
    precs = ["nvfp4", "mxfp8", "int8", "bf16"]
    x3 = np.arange(len(precs))
    w = 0.25
    e_raw_1d = [stats[f"{p}_raw"].alpha_01 * (0.55 + 0.45 * stats[f"{p}_raw"].miller_1d_bus) / 0.25 for p in precs]
    e_raw_2d = [stats[f"{p}_raw"].alpha_01 * (0.55 + 0.45 * stats[f"{p}_raw"].miller_2d_bond_grid) / 0.25 for p in precs]
    e_bi_2d = [stats[f"{p}_bi"].alpha_01 * (0.55 + 0.45 * stats[f"{p}_bi"].miller_2d_bond_grid) / 0.25 for p in precs]
    ax2.bar(x3 - w, e_raw_1d, width=w, label="1D Metal Bus (Raw Weights)")
    ax2.bar(x3, e_raw_2d, width=w, label="2D 3x3 Bond Grid (Raw Weights)")
    ax2.bar(x3 + w, e_bi_2d, width=w, label="2D 3x3 Bond Grid (Bus-Invert)")
    ax2.axhline(1.0, color="black", ls=":", lw=1.2, label="Uniform i.i.d. Baseline (1.0x)")
    ax2.set_xticks(x3)
    ax2.set_xticklabels([p.upper() for p in precs])
    ax2.set_ylim(0, 1.28)
    ax2.set_ylabel("Relative Dynamic Coupling Energy Factor")
    ax2.set_title("Weight Precision & Bus-Invert on 1D vs. 2D Crosstalk")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig5_context_and_bit_coupling.png")
    plt.close(fig)

    # Collect summary numbers for verification and report
    ridge_summary = {}
    for builder, name in [
        (build_dense_baseline, "Dense-3B-GQA"),
        (build_inkling_2_mini, "Inkling-2-Mini"),
        (build_qwen4_35b_a3b, "Qwen4-35B-A3B"),
    ]:
        bt_2d, be_2d = find_dual_ridge_points(
            builder, tile_2d, seq_len=1024,
            batch_grid=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
        )
        bt_3d, be_3d = find_dual_ridge_points(
            builder, tile_3d, seq_len=1024,
            batch_grid=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
        )
        opt_2d_b1 = optimize_vdd_link(builder, "2d_planar", batch_size=1, seq_len=4096, sram_mb=16.0)
        opt_3d_b1 = optimize_vdd_link(builder, "3d_hybrid", batch_size=1, seq_len=4096, sram_mb=16.0, bond_pitch_um=4.0)
        ridge_summary[name] = {
            "2d_B_crit_time": bt_2d,
            "2d_B_crit_energy": be_2d,
            "3d_B_crit_time": bt_3d,
            "3d_B_crit_energy": be_3d,
            "opt_2d_b1_vdd": opt_2d_b1.vdd_link,
            "opt_2d_b1_tok_per_j": opt_2d_b1.tokens_per_joule,
            "opt_3d_b1_vdd": opt_3d_b1.vdd_link,
            "opt_3d_b1_tok_per_j": opt_3d_b1.tokens_per_joule,
            "3d_over_2d_tok_per_j_gain": opt_3d_b1.tokens_per_joule / opt_2d_b1.tokens_per_joule,
            "3d_over_2d_tps_gain": opt_3d_b1.tokens_per_sec / opt_2d_b1.tokens_per_sec,
        }

    # Iso-footprint check (total budget = 115 mm2: 3D stacks 16MB SRAM over 101mm2 MAC; 2D splits area)
    m_ink_b8 = build_inkling_2_mini(batch_size=8, seq_len=4096)
    t2_iso_fp = build_tile("2d_planar", sram_mb=16.0, iso_mode="iso_footprint", footprint_budget_mm2=115.0)
    t3_iso_fp = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0, iso_mode="iso_footprint", footprint_budget_mm2=115.0)
    r2_fp = evaluate_model_on_tile(m_ink_b8, t2_iso_fp, 8, 4096)
    r3_fp = evaluate_model_on_tile(m_ink_b8, t3_iso_fp, 8, 4096)

    return {
        "tile_2d_16mb_bw_tbps": tile_2d.bandwidth_tbps,
        "tile_3d_16mb_bw_tbps": tile_3d.bandwidth_tbps,
        "iso_footprint_16mm2_2d_sram_mb": t2_iso_fp.sram_mb,
        "iso_footprint_16mm2_3d_sram_mb": t3_iso_fp.sram_mb,
        "iso_footprint_inkling_b8_2d_tok_per_j": r2_fp.tokens_per_joule,
        "iso_footprint_inkling_b8_3d_tok_per_j": r3_fp.tokens_per_joule,
        "ridge_and_opt": ridge_summary,
        "weight_stats": {k: vars(v) for k, v in stats.items()},
    }


def main() -> None:
    print("[1/3] Running live ngspice 45nm BSIM4 calibration & sweeps...")
    calib = run_spice_calibration()
    print(f"      FO4 = {calib['fo4']['fo4_ps']:.2f} ps | 2D max delay err = {max(r['delay_err_pct'] for r in calib['sweep_2d']):.1f}% | 3D max energy err = {max(r['energy_err_pct'] for r in calib['sweep_3d']):.1f}%")

    print("[2/3] Exporting matching Cadence Spectre (.scs) calibration decks...")
    export_cadence_decks()

    print("[3/3] Mapping Inkling 2 Mini & Qwen4-35B-A3B and generating figures...")
    model_summary = make_figures(calib)

    full = {"spice_calibration": calib, "model_analysis": model_summary}
    (RESULTS_DIR / "day1_summary.json").write_text(json.dumps(full, indent=2))
    print("Done! Saved 5 figures and day1_summary.json to results/")


if __name__ == "__main__":
    main()
