"""Day 3 Co-Design Experiments: 2.5D Silicon Interposer, 2D Layout Patterns, and Iso-Die-Size Maps."""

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

from arch.tile import build_iso_die_tile, build_tile, inkling_loop_cache_hit
from silicon.analytical import (
    eval_25d_interposer_analytical,
    eval_2d_wire_analytical,
    eval_3d_bond_analytical,
)
from silicon.spice_runner import simulate_25d_interposer
from workloads.models import (
    build_dense_baseline,
    build_inkling_2_mini,
    build_qwen4_35b_a3b,
)
from workloads.roofline_bridge import evaluate_model_on_tile

RESULTS_DIR = ROOT / "results"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def run_25d_spice_and_layouts() -> dict:
    """Verify 2.5D interposer against ngspice and compare 2D layout patterns vs 2.5D vs 3D."""
    lengths = [1000.0, 2000.0, 4000.0, 8000.0]
    rows_25d = []
    for L in lengths:
        sp = simulate_25d_interposer(L, vdd=1.0)
        an = eval_25d_interposer_analytical(L, vdd=1.0)
        rows_25d.append({
            "length_um": L,
            "spice_delay_ps": sp.delay_ps,
            "analyt_delay_ps": an.delay_ps,
            "delay_err_pct": abs(sp.delay_ps - an.delay_ps) / sp.delay_ps * 100.0,
            "spice_e_rand_pj": sp.e_random_bit_pj,
            "analyt_e_rand_pj": an.e_total_pj,
            "energy_err_pct": abs(sp.e_random_bit_pj - an.e_total_pj) / sp.e_random_bit_pj * 100.0,
        })

    # Compare 5 packaging/layout architectures at iso-16MB (B=8, S=4096)
    configs = [
        ("2D Slab", build_tile("2d_planar", sram_mb=16.0, layout_pattern="single_slab")),
        ("2D Ring", build_tile("2d_planar", sram_mb=16.0, layout_pattern="perimeter_ring")),
        ("2D Checkerboard", build_tile("2d_planar", sram_mb=16.0, layout_pattern="clustered_checkerboard")),
        ("2.5D Interposer", build_tile("25d_interposer", sram_mb=16.0)),
        ("3D 4µm @ 0.65V", build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0)),
    ]
    layout_rows = []
    for label, t in configs:
        m_ink = build_inkling_2_mini(batch_size=8, seq_len=4096, loop_sram_cache_hit=inkling_loop_cache_hit(t.sram_mb))
        m_qw = build_qwen4_35b_a3b(batch_size=8, seq_len=4096)
        r_ink = evaluate_model_on_tile(m_ink, t, 8, 4096)
        r_qw = evaluate_model_on_tile(m_qw, t, 8, 4096)
        layout_rows.append({
            "label": label,
            "bw_tbps": t.bandwidth_tbps,
            "wire_len_mm": t.wire_len_2d_um / 1000.0,
            "e_move_pj_b": t.e_total_move_pj_per_bit,
            "inkling_tok_per_j": r_ink.tokens_per_joule,
            "inkling_tps": r_ink.tokens_per_sec,
            "qwen4_tok_per_j": r_qw.tokens_per_joule,
            "qwen4_tps": r_qw.tokens_per_sec,
        })

    # Plot Figure 9
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    lx = np.linspace(500.0, 9000.0, 40)
    ax1.plot(lx / 1000.0, [eval_2d_wire_analytical(L, 1.0, "M8").e_total_pj for L in lx], lw=2.0, label="2D On-Chip M8 Repeated")
    ax1.plot(lx / 1000.0, [eval_2d_wire_analytical(L, 1.0, "M6").e_total_pj for L in lx], lw=2.0, ls="--", label="2D On-Chip M6 Repeated")
    ax1.plot(lx / 1000.0, [eval_25d_interposer_analytical(L, 1.0).e_total_pj for L in lx], lw=2.2, color="#9467bd", label="2.5D Passive Si-Interposer")
    ax1.scatter([r["length_um"] / 1000.0 for r in rows_25d], [r["spice_e_rand_pj"] for r in rows_25d], color="#d62728", zorder=5, label="ngspice 2.5D BSIM4")
    ax1.axhline(eval_3d_bond_analytical(4.0, 0.65).e_total_pj, color="#2ca02c", lw=2.0, label="3D 4µm Hybrid Bond @ 0.65V")
    ax1.set_yscale("log")
    ax1.set_xlabel("Link Distance L (mm)")
    ax1.set_ylabel("Energy per Random Bit (pJ/bit)")
    ax1.set_title("2D Repeated vs. 2.5D Interposer vs. 3D Hybrid Bond")
    ax1.legend(fontsize=7.8)

    x = np.arange(len(layout_rows))
    w = 0.35
    ax2.bar(x - w / 2, [r["inkling_tok_per_j"] for r in layout_rows], width=w, label="Inkling-2-Mini (B=8)")
    ax2.bar(x + w / 2, [r["qwen4_tok_per_j"] for r in layout_rows], width=w, label="Qwen4-35B-A3B (B=8)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"] for r in layout_rows], fontsize=8.0, rotation=14)
    ax2.set_ylabel("System Efficiency (Tokens / Joule)")
    ax2.set_title("2D Layout Mitigation vs. 2.5D vs. 3D (Iso-16 MB)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig9_25d_interposer_and_layouts.png")
    plt.close(fig)

    return {"spice_25d": rows_25d, "layout_comparison": layout_rows}


def run_iso_die_codesign(footprint_mm2: float = 100.0) -> dict:
    """Sweep logic fraction phi in [0.15..0.85] at fixed 100 mm2 footprint across models."""
    phis = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    batch_size = 8
    seq_len = 4096

    arch_specs = [
        ("2D Slab", "2d_planar", "single_slab", 1.0, "--", "#1f77b4"),
        ("2D Checkerboard", "2d_planar", "clustered_checkerboard", 1.0, "-.", "#17becf"),
        ("2.5D Interposer", "25d_interposer", "single_slab", 1.0, ":", "#9467bd"),
        ("3D 4µm @ 0.65V", "3d_hybrid", "single_slab", 0.65, "-", "#2ca02c"),
    ]
    model_specs = [
        ("Dense-3B-GQA", lambda b, s, mem: build_dense_baseline(b, s)),
        ("Inkling-2-Mini", lambda b, s, mem: build_inkling_2_mini(b, s, loop_sram_cache_hit=inkling_loop_cache_hit(mem))),
        ("Qwen4-35B-A3B", lambda b, s, mem: build_qwen4_35b_a3b(b, s)),
    ]

    all_curves = {}
    best_per_model_arch = {}

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, (mname, mbuilder) in zip(axes, model_specs):
        all_curves[mname] = {}
        best_per_model_arch[mname] = {}
        for aname, topo, lpat, vlink, ls, col in arch_specs:
            pts = []
            for phi in phis:
                t = build_iso_die_tile(
                    footprint_mm2=footprint_mm2,
                    logic_fraction_phi=phi,
                    topology=topo,  # type: ignore[arg-type]
                    layout_pattern=lpat,  # type: ignore[arg-type]
                    vdd_link=vlink,
                )
                m = mbuilder(batch_size, seq_len, t.sram_mb)
                res = evaluate_model_on_tile(m, t, batch_size, seq_len)
                pts.append({
                    "phi": phi,
                    "sram_mb": t.sram_mb,
                    "mac_dim": t.mac_array_dim,
                    "peak_tops_fp8": t.peak_tops_fp8,
                    "bw_tbps": t.bandwidth_tbps,
                    "tok_per_j": res.tokens_per_joule,
                    "tps": res.tokens_per_sec,
                })
            all_curves[mname][aname] = pts
            best = max(pts, key=lambda p: p["tok_per_j"])
            best_per_model_arch[mname][aname] = best

            # Plot SRAM fraction (1 - phi) on x-axis so right = more SRAM, left = more MACs
            sram_pct = [(1.0 - p["phi"]) * 100.0 for p in pts]
            ax.plot(sram_pct, [p["tok_per_j"] for p in pts], marker="o", ms=4, lw=2.0, ls=ls, color=col, label=aname)

        ax.set_xlabel("SRAM Area Allocation (1 - φ) (%)")
        ax.set_title(f"{mname} (Iso-{int(footprint_mm2)} mm², B=8)")
        ax.set_yscale("log")
    axes[0].set_ylabel("System Efficiency (Tokens / Joule)")
    axes[0].legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig10_iso_die_codesign_maps.png")
    plt.close(fig)

    return {
        "footprint_mm2": footprint_mm2,
        "best_per_model_arch": best_per_model_arch,
        "curves": all_curves,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[Day3 1/2] Running 2.5D interposer ngspice & 2D layout comparisons...")
    res_25d = run_25d_spice_and_layouts()
    print("[Day3 2/2] Running iso-100mm2 co-design phi-sweeps across all 3 models...")
    res_cd = run_iso_die_codesign(footprint_mm2=100.0)
    (RESULTS_DIR / "day3_codesign.json").write_text(json.dumps({"interposer_and_layouts": res_25d, "iso_die_codesign": res_cd}, indent=2))
    print("Done! Saved fig9..fig10 and results/day3_codesign.json")


if __name__ == "__main__":
    main()
