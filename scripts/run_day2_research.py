"""Day 2 deep research experiments: SPICE StrongARM crossover, iso-scaling regimes, and model ablations."""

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
from baselines.open_source_grounding import (
    HOROWITZ_2014_45NM,
    build_2026_interconnect_extension_table,
    fixed_bandwidth_roofline_predict,
)
from silicon.spice_runner import simulate_2d_wire, simulate_3d_bond, simulate_low_swing_sa
from workloads.models import build_inkling_2_mini, build_qwen4_35b_a3b
from workloads.roofline_bridge import evaluate_model_on_tile

RESULTS_DIR = ROOT / "results"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
    "figure.dpi": 180,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def experiment_a_senseamp_spice() -> dict:
    """Measure Full-Swing vs Low-Swing StrongARM SA directly in ngspice 45nm BSIM4."""
    lengths = [250.0, 500.0, 1000.0, 1500.0, 3000.0, 5000.0]
    rows_2d = []
    for L in lengths:
        fs = simulate_2d_wire(L, vdd=1.0, layer_name="M6", neighbor_mode="quiet")
        sa = simulate_low_swing_sa("2d_wire", L, vdd=1.0, v_swing=0.25, v_offset_mv=20.0)
        # Note: SA evaluates every clock cycle (fixed SA energy ~0.032 pJ + alpha_01 * wire swing)
        # Wait: in SPICE q_sw was drawn once per 0->1 swing, so random-bit avg is q_sa + 0.25*q_wire!
        # Full cycle e_cycle_010_pj is upper bound (every-cycle 0->1); report both cleanly.
        rows_2d.append({
            "length_um": L,
            "fs_delay_ps": fs.delay_ps,
            "fs_e_cycle_pj": fs.e_cycle_010_pj,
            "fs_e_rand_pj": fs.e_random_bit_pj,
            "sa_delay_ps": sa.delay_ps,
            "sa_e_cycle_pj": sa.e_cycle_010_pj,
        })

    pitches = [2.0, 4.0, 10.0, 40.0]
    rows_3d = []
    for p in pitches:
        fs = simulate_3d_bond(p, vdd=1.0, neighbor_mode="quiet")
        sa = simulate_low_swing_sa("3d_bond", p, vdd=1.0, v_swing=0.25, v_offset_mv=20.0)
        rows_3d.append({
            "pitch_um": p,
            "fs_delay_ps": fs.delay_ps,
            "fs_e_cycle_pj": fs.e_cycle_010_pj,
            "fs_e_rand_pj": fs.e_random_bit_pj,
            "sa_delay_ps": sa.delay_ps,
            "sa_e_cycle_pj": sa.e_cycle_010_pj,
        })

    vos_list = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 115.0, 125.0]
    rows_vos = []
    for vos in vos_list:
        sa = simulate_low_swing_sa("3d_bond", 4.0, vdd=1.0, v_swing=0.25, v_offset_mv=vos)
        rows_vos.append({"vos_mv": vos, "delay_ps": sa.delay_ps, "e_cycle_pj": sa.e_cycle_010_pj})

    # Plot Figure 6
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    lx = np.array([r["length_um"] / 1000.0 for r in rows_2d])
    ax1.plot(lx, [r["fs_e_cycle_pj"] for r in rows_2d], "o-", lw=2.2, label="2D M6 Full-Swing Repeated (0->1->0)")
    ax1.plot(lx, [r["sa_e_cycle_pj"] for r in rows_2d], "s--", lw=2.2, label="2D M6 250mV + StrongARM SA (ngspice)")
    ax1.axhline(rows_3d[1]["fs_e_cycle_pj"], color="#2ca02c", lw=2.0, label="3D 4µm Full-Swing Inv (ngspice)")
    ax1.axhline(rows_3d[1]["sa_e_cycle_pj"], color="#d62728", ls=":", lw=2.0, label="3D 4µm 250mV + StrongARM SA (ngspice)")
    ax1.set_yscale("log")
    ax1.set_xlabel("2D Wire Length L (mm)")
    ax1.set_ylabel("Measured SPICE Cycle Energy (pJ)")
    ax1.set_title("Transistor SPICE: StrongARM Crossover (2D vs. 3D)")
    ax1.legend(fontsize=8)

    vx = [r["vos_mv"] for r in rows_vos]
    ax2.plot(vx, [r["delay_ps"] for r in rows_vos], "o-", lw=2.2, color="#1f77b4", label="Launch-to-Resolve Delay (ps)")
    ax2.set_xlabel("Worst-Case Sense-Amp Offset Vos (mV, Vswing=250mV)")
    ax2.set_ylabel("Delay (ps)", color="#1f77b4")
    ax2b = ax2.twinx()
    ax2b.plot(vx, [r["e_cycle_pj"] * 1e3 for r in rows_vos], "s--", lw=2.0, color="#d62728", label="Cycle Energy (fJ)")
    ax2b.set_ylabel("SA + Link Energy (fJ)", color="#d62728")
    ax2.set_title("StrongARM Regeneration & Crowbar Wall vs. Vos")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig6_senseamp_spice_crossover.png")
    plt.close(fig)

    return {"sweep_2d_sa": rows_2d, "sweep_3d_sa": rows_3d, "vos_sweep": rows_vos}


def experiment_b_iso_scaling() -> dict:
    """Sweep SRAM M in [2..64] MB under iso_capacity, iso_footprint, and iso_bandwidth."""
    sram_grid = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    iso_cap_rows = []
    for m_mb in sram_grid:
        t2 = build_tile("2d_planar", sram_mb=m_mb, vdd_link=1.0, iso_mode="iso_capacity")
        t3 = build_tile("3d_hybrid", sram_mb=m_mb, vdd_link=0.65, bond_pitch_um=4.0, iso_mode="iso_capacity")
        ink = build_inkling_2_mini(batch_size=8, seq_len=4096)
        r2 = evaluate_model_on_tile(ink, t2, 8, 4096)
        r3 = evaluate_model_on_tile(ink, t3, 8, 4096)
        iso_cap_rows.append({
            "sram_mb": m_mb,
            "wire_2d_mm": t2.wire_len_2d_um / 1000.0,
            "e_move_2d_pj_b": t2.e_total_move_pj_per_bit,
            "e_move_3d_pj_b": t3.e_total_move_pj_per_bit,
            "e_redist_3d_pj_b": t3.e_redist_pj_per_bit,
            "tok_per_j_2d": r2.tokens_per_joule,
            "tok_per_j_3d": r3.tokens_per_joule,
            "bw_2d_tbps": t2.bandwidth_tbps,
            "bw_3d_tbps": t3.bandwidth_tbps,
        })

    # Iso-bandwidth solver: what Vdd_link does 3D need to match 2D's ~2 TB/s vs 8 TB/s?
    t2_ref = build_tile("2d_planar", sram_mb=16.0, vdd_link=1.0, n_2d_bus_layers=1)
    t3_iso_bw = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.50, bond_pitch_um=10.0)
    # Also iso-footprint at 115 mm2
    t2_fp = build_tile("2d_planar", sram_mb=16.0, iso_mode="iso_footprint", footprint_budget_mm2=115.0)
    t3_fp = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0, iso_mode="iso_footprint", footprint_budget_mm2=115.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    sx = [r["sram_mb"] for r in iso_cap_rows]
    ax1.plot(sx, [r["e_move_2d_pj_b"] for r in iso_cap_rows], "o-", lw=2.2, label="2D Planar Total Move Energy (pJ/b)")
    ax1.plot(sx, [r["e_move_3d_pj_b"] for r in iso_cap_rows], "s-", lw=2.2, label="3D 4µm@0.65V Total Move Energy (pJ/b)")
    ax1.plot(sx, [r["e_redist_3d_pj_b"] for r in iso_cap_rows], "^--", lw=1.8, label="3D Intra-Bank + Overhang Redist (pJ/b)")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("SRAM Capacity per Tile M (MB, logic = 101 mm²)")
    ax1.set_ylabel("Total Data-Movement Energy (pJ/bit)")
    ax1.set_title("Iso-Capacity Scaling: 2D Sqrt(M) Wall vs. 3D Overhang")
    ax1.legend(fontsize=8)

    ax2.plot(sx, [r["tok_per_j_2d"] for r in iso_cap_rows], "o--", lw=2.2, label="2D Iso-Capacity (Inkling B=8)")
    ax2.plot(sx, [r["tok_per_j_3d"] for r in iso_cap_rows], "s-", lw=2.2, label="3D Iso-Capacity (Inkling B=8)")
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("SRAM Capacity per Tile M (MB)")
    ax2.set_ylabel("Tokens / Joule (Inkling 2 Mini, B=8, S=4K)")
    ax2.set_title("System Efficiency vs. Tile SRAM Size M")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig7_iso_regimes_and_sram_scaling.png")
    plt.close(fig)

    return {
        "iso_capacity_sweep": iso_cap_rows,
        "iso_bw_2d_ref": {"bw_tbps": t2_ref.bandwidth_tbps, "e_link_pj_b": t2_ref.e_link_pj_per_bit, "vdd_link": t2_ref.vdd_link},
        "iso_bw_3d_low_vdd": {"bw_tbps": t3_iso_bw.bandwidth_tbps, "e_link_pj_b": t3_iso_bw.e_link_pj_per_bit, "vdd_link": t3_iso_bw.vdd_link},
        "iso_footprint_115mm2": {
            "sram_2d_mb": t2_fp.sram_mb,
            "sram_3d_mb": t3_fp.sram_mb,
            "footprint_2d_mm2": t2_fp.footprint_mm2,
            "footprint_3d_mm2": t3_fp.footprint_mm2,
        },
    }


def experiment_c_model_ablations() -> dict:
    """Inkling loop-SRAM cliff, Qwen4 precisions/Engram ablation, and GenZ comparison."""
    t2 = build_tile("2d_planar", sram_mb=16.0, vdd_link=1.0)
    t3 = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0)

    # 1. Inkling 2 Mini loop SRAM cache hit sweep (0.0 = evict every pass -> 1.0 = full cache hit)
    hits = [0.0, 0.25, 0.55, 0.80, 1.0]
    loop_rows = []
    for h in hits:
        m = build_inkling_2_mini(batch_size=4, seq_len=4096, loop_sram_cache_hit=h)
        r2 = evaluate_model_on_tile(m, t2, 4, 4096)
        r3 = evaluate_model_on_tile(m, t3, 4, 4096)
        loop_rows.append({
            "cache_hit": h,
            "total_bytes_gb": m.total_bytes / 1e9,
            "tok_per_j_2d": r2.tokens_per_joule,
            "tok_per_j_3d": r3.tokens_per_joule,
        })

    # 2. Qwen4 precision & bus-invert ablation (B=1, S=16K)
    qwen_abl = []
    for prec, bi, lbl in [
        ("bf16", False, "BF16 Raw"),
        ("mxfp8", False, "MXFP8 Raw"),
        ("nvfp4", False, "NVFP4 Raw"),
        ("nvfp4", True, "NVFP4 + Bus-Invert"),
    ]:
        m = build_qwen4_35b_a3b(batch_size=1, seq_len=16384, weight_precision=prec)  # type: ignore[arg-type]
        r2 = evaluate_model_on_tile(m, t2, 1, 16384, use_bus_invert=bi)
        r3 = evaluate_model_on_tile(m, t3, 1, 16384, use_bus_invert=bi)
        qwen_abl.append({
            "label": lbl,
            "tok_per_j_2d": r2.tokens_per_joule,
            "tok_per_j_3d": r3.tokens_per_joule,
        })

    # 3. Compare against fixed-bandwidth GenZ-style roofline
    m_ink_b64 = build_inkling_2_mini(batch_size=64, seq_len=4096)
    r3_ink_b64 = evaluate_model_on_tile(m_ink_b64, t3, 64, 4096)
    genz_ink_b64 = fixed_bandwidth_roofline_predict(
        m_ink_b64.total_macs, m_ink_b64.total_bytes, t3.peak_tops_fp8, t3.bandwidth_tbps, 64
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    hx = [r["cache_hit"] * 100 for r in loop_rows]
    ax1.plot(hx, [r["tok_per_j_2d"] for r in loop_rows], "o--", lw=2.2, label="2D M8 (16 MB)")
    ax1.plot(hx, [r["tok_per_j_3d"] for r in loop_rows], "s-", lw=2.2, label="3D 4µm @ 0.65V")
    ax1.set_xlabel("Looped-Core Local SRAM Reuse Hit Rate (%)")
    ax1.set_ylabel("Inkling 2 Mini Efficiency (Tokens / Joule, B=4)")
    ax1.set_title("Inkling 2 Mini Loop Cliff: Wire Penalty on Eviction")
    ax1.legend()

    x = np.arange(len(qwen_abl))
    w = 0.35
    ax2.bar(x - w / 2, [r["tok_per_j_2d"] for r in qwen_abl], width=w, label="2D M8")
    ax2.bar(x + w / 2, [r["tok_per_j_3d"] for r in qwen_abl], width=w, label="3D 4µm @ 0.65V")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"] for r in qwen_abl], fontsize=8.3, rotation=10)
    ax2.set_ylabel("Qwen4-35B-A3B Decode Efficiency (Tokens / Joule)")
    ax2.set_title("Qwen4-35B-A3B: Precision & Bus-Invert Sensitivity (B=1, S=16K)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig8_inkling_loop_cliff_and_qwen4_ablations.png")
    plt.close(fig)

    return {
        "inkling_loop_cliff": loop_rows,
        "qwen4_precision_ablation": qwen_abl,
        "genz_vs_noblewoods_inkling_b64": {
            "genz_tps": genz_ink_b64["tokens_per_sec"],
            "noblewoods_tps": r3_ink_b64.tokens_per_sec,
            "genz_wire_energy_mj": genz_ink_b64["wire_energy_accounted_mj"],
            "noblewoods_wire_energy_mj": r3_ink_b64.e_total_move_mj,
            "noblewoods_wire_share_pct": r3_ink_b64.wire_fraction_of_energy * 100.0,
        },
        "horowitz_2026_table": build_2026_interconnect_extension_table(),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[Day2 1/3] Running SPICE StrongARM sense-amp crossover & offset sweeps...")
    exp_a = experiment_a_senseamp_spice()
    print("[Day2 2/3] Running iso-capacity, iso-footprint, and iso-bandwidth scaling...")
    exp_b = experiment_b_iso_scaling()
    print("[Day2 3/3] Running Inkling loop cliff, Qwen4 ablations, and Horowitz/GenZ grounding...")
    exp_c = experiment_c_model_ablations()

    out = {"experiment_a": exp_a, "experiment_b": exp_b, "experiment_c": exp_c}
    (RESULTS_DIR / "day2_research.json").write_text(json.dumps(out, indent=2))
    print("Done! Saved fig6..fig8 and results/day2_research.json")


if __name__ == "__main__":
    main()
