"""Verification tests for Day 5: PVT corners, Sequential Capture FFs, real Qwen3 C_T, Pareto SLA & Sparse Muon."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from workloads.weight_stats import evaluate_real_checkpoint_ct, load_real_checkpoint_weights
from arch.tile import build_tile


class TestDay5Frontier(unittest.TestCase):
    def test_pvt_corners_catch_zhang98_low_vdd_cliff(self) -> None:
        pvt3 = sweep_pvt_corners("3d_bond", 4.0, vdds=(1.0, 0.75, 0.65), corners=("FF_0C", "TT_27C", "SS_85C"))
        self.assertEqual(pvt3["summary"]["full_swing"]["n_passed"], 9)
        self.assertEqual(pvt3["summary"]["low_swing_sa"]["n_passed"], 9)
        self.assertEqual(pvt3["summary"]["hiraki95_cs"]["n_passed"], 9)
        # Zhang98 fails cleanly at 0.65V SS_85C while passing TT_27C & 1.0V
        self.assertFalse(pvt3["grid"]["zhang98_pd"][0.65]["SS_85C"]["passed"])
        self.assertTrue(pvt3["grid"]["zhang98_pd"][1.0]["TT_27C"]["passed"])

    def test_seq_capture_zoo_and_layout_p_star(self) -> None:
        for topo, sh in [("tg_ff", 1), ("tspc_ff", 1), ("pulsed_latch", 8), ("saff_rx", 1)]:
            sp = simulate_seq_capture(topo, vdd=1.0, lane_sharing=sh)  # type: ignore[arg-type]
            an = eval_seq_capture_analytical(topo, vdd=1.0, lane_sharing=sh)  # type: ignore[arg-type]
            self.assertTrue(sp["passed"])
            self.assertLess(abs(sp["e_random_bit_pj"] - an.e_random_bit_pj) / sp["e_random_bit_pj"], 0.12)

        # Shared 8-wide pulsed latch slashes idle clock overhead vs 1-wide
        pl1 = simulate_seq_capture("pulsed_latch", vdd=1.0, lane_sharing=1)
        pl8 = simulate_seq_capture("pulsed_latch", vdd=1.0, lane_sharing=8)
        self.assertLess(pl8["e_idle_clk_pj"], pl1["e_idle_clk_pj"] * 0.35)

        # Synchronous 3D capture FF exceeds bare 4 fF bond capacitance
        sync = eval_synchronous_3d_link_analytical(pitch_um=4.0, vdd=1.0, seq_topo="tg_ff")
        self.assertGreater(sync["e_seq_capture_pj"], sync["e_bond_cap_only_pj"])

        # Bottom-up 45nm cell geometry yields coherent p*
        est_inv = estimate_45nm_io_layout_area("inv_driver")
        est_sa = estimate_45nm_io_layout_area("strongarm_sa")
        self.assertAlmostEqual(est_inv.p_star_um, 1.50, delta=0.15)
        self.assertAlmostEqual(est_sa.p_star_um, 4.99, delta=0.20)

    def test_real_weight_checkpoint_ct_and_uniform_gap(self) -> None:
        w, src = load_real_checkpoint_weights("Qwen3-0.6B", proj_kind="q_proj", max_weights=16384)
        self.assertEqual(w.size, 16384)
        self.assertTrue(len(src) > 0)

        # On 1D M6, bit-plane MSB grouping eliminates MXFP8 exponent anti-correlation with zero extra wires;
        # on 2D 4um HB (8x8 symmetric grid), bit-plane + Bus-Invert more than doubles word-contiguous BI savings!
        wc_raw_1d = evaluate_real_checkpoint_ct("Qwen3-0.6B", "q_proj", "mxfp8", "1d_m6", "word_contiguous", "raw", max_weights=16384)
        bp_raw_1d = evaluate_real_checkpoint_ct("Qwen3-0.6B", "q_proj", "mxfp8", "1d_m6", "bit_plane_msb_grouped", "raw", max_weights=16384)
        self.assertLess(bp_raw_1d["e_ct_ff_per_bit"], wc_raw_1d["e_ct_ff_per_bit"])

        wc_raw_2d = evaluate_real_checkpoint_ct("Qwen3-0.6B", "q_proj", "mxfp8", "2d_hb_4um", "word_contiguous", "raw", max_weights=16384)
        wc_bi_2d = evaluate_real_checkpoint_ct("Qwen3-0.6B", "q_proj", "mxfp8", "2d_hb_4um", "word_contiguous", "bus_invert", max_weights=16384)
        bp_bi_2d = evaluate_real_checkpoint_ct("Qwen3-0.6B", "q_proj", "mxfp8", "2d_hb_4um", "bit_plane_msb_grouped", "bus_invert", max_weights=16384)
        self.assertLess(bp_bi_2d["e_ct_ff_per_bit"], wc_bi_2d["e_ct_ff_per_bit"])
        self.assertLess(wc_bi_2d["e_ct_ff_per_bit"], wc_raw_2d["e_ct_ff_per_bit"])

        gap = real_weight_vs_uniform_random_gap("Qwen3-0.6B", "q_proj", max_weights=16384)
        self.assertIn("2d_hb_4um", gap["by_topology"])

    def test_power_density_pareto_and_sparse_muon_overlap(self) -> None:
        pareto = solve_pareto_accelerators("qwen4_35b_a3b", memory_tier="dram_3d_stacked", max_power_density_w_mm2=0.85, max_tpot_ms=15.0, footprint_budget_mm2=100.0)
        self.assertGreater(pareto["n_thermal_violations"], 0)
        self.assertGreater(len(pareto["pareto_frontier"]), 0)
        self.assertIsNotNone(pareto["best_overall_tok_per_j"])

        t_25d = build_tile("25d_interposer", sram_mb=16.0)
        cfg = ClusterConfig(n_tiles=64, tp_degree=4, ep_degree=8, pp_degree=2, fabric="pkg_25d_interposer")
        m_adam = build_training_step_workload("qwen4_35b_a3b", batch_size=4, seq_len=1024, optimizer="adamw")
        m_smuon = build_training_step_workload("qwen4_35b_a3b", batch_size=4, seq_len=1024, optimizer="muon", sparse_active_muon=True)
        r_adam = evaluate_cluster_collective_step(m_adam, t_25d, cfg, memory_tier="hbm_25d_interposer")
        r_smu = evaluate_cluster_collective_step(m_smuon, t_25d, cfg, memory_tier="hbm_25d_interposer", comm_overlap_eff=0.80)
        self.assertLess(r_smu.latency_ms_per_step, r_adam.latency_ms_per_step)
        self.assertLess(r_smu.t_ext_mem_ms, r_adam.t_ext_mem_ms)


if __name__ == "__main__":
    unittest.main()
