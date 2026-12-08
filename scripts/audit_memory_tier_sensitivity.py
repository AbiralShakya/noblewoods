"""Audit: how much of the headline 2D-vs-3D gain survives honest memory placement?

Compares Tok/J for 2D vs 3D (4 um hybrid bond @ 0.65 V) tiles when
  (a) every weight is assumed to stream from the 16 MB on-die SRAM ("none_on_die", the repo default), vs.
  (b) weights that cannot fit on-die come from HBM / LPDDR / 3D-stacked DRAM,
and when the SRAM array energy anchor is raised from 0.065 to 0.25 pJ/bit.

Run: python3 scripts/audit_memory_tier_sensitivity.py
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arch.tile import build_tile  # noqa: E402
from silicon.tech_45nm import Tech45nm  # noqa: E402
from workloads.models import build_dense_baseline, build_qwen4_35b_a3b  # noqa: E402
from workloads.roofline_bridge import evaluate_model_on_tile  # noqa: E402


def run(e_sram, tier, model_fn, B=8, S=4096):
    tech = replace(Tech45nm(), e_sram_bit_pj_nom=e_sram)
    m = model_fn(batch_size=B, seq_len=S)
    out = {}
    for topo, kw in [("2d_planar", {}), ("3d_hybrid", dict(vdd_link=0.65, bond_pitch_um=4.0))]:
        t = build_tile(topo, sram_mb=16, tech=tech, **kw)
        r = evaluate_model_on_tile(m, t, B, S, memory_tier=tier)
        out[topo] = r.tokens_per_joule
    return out


def main():
    q = build_qwen4_35b_a3b(batch_size=1)
    print(f"Qwen4-like bytes moved per decode token (B=1): {q.total_bytes / 1e9:.2f} GB vs 16 MB on-die SRAM\n")
    print(f"{'model':10s} {'tier':22s} {'e_sram':>7s} {'2D Tok/J':>9s} {'3D Tok/J':>9s} {'3D/2D':>6s}")
    for name, fn in [("Dense-3B", build_dense_baseline), ("Qwen4-like", build_qwen4_35b_a3b)]:
        for tier in ["none_on_die", "dram_3d_stacked", "hbm_25d_interposer", "off_chip_lpddr_dram"]:
            for e in [0.065, 0.25]:
                o = run(e, tier, fn)
                print(f"{name:10s} {tier:22s} {e:7.3f} {o['2d_planar']:9.1f} {o['3d_hybrid']:9.1f} "
                      f"{o['3d_hybrid'] / o['2d_planar']:5.2f}x")
    t = build_tile("3d_hybrid", sram_mb=16, vdd_link=0.65)
    tc = build_tile("3d_hybrid", sram_mb=16, vdd_link=0.65, cap_sram_ports=True)
    print(f"\n3D link BW uncapped: {t.bandwidth_tbps:.1f} TB/s "
          f"(= {t.n_lanes / 256:.0f} bits/cycle out of EACH 64 KB sub-bank); "
          f"with cap_sram_ports=True: {tc.bandwidth_tbps:.1f} TB/s")


if __name__ == "__main__":
    main()
