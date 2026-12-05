"""Comprehensive verification suite for Day 4 frontier circuits, C_T matrices, 3D-DRAM spill, collectives & Muon."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arch.tile import build_tile, get_external_memory_spec, inkling_loop_cache_hit
from baselines.open_source_grounding import (
    build_prior_art_comparison_matrix,
    omelet_static_table_blindspot_demo,
)
from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical, sweep_receiver_crossover
from silicon.spice_gen import export_spectre_scs
from silicon.spice_runner import (
    simulate_2d_wire,
    simulate_3d_bond,
    simulate_domino_coupling,
    simulate_hiraki95,
    simulate_zhang98,
)
from workloads.models import (
    build_inkling_2_mini,
    build_qwen4_35b_a3b,
    build_training_step_workload,
)
from workloads.roofline_bridge import (
    ClusterConfig,
    evaluate_cluster_collective_step,
    evaluate_model_on_tile,
)
from workloads.weight_stats import (
    build_1d_ct_matrix,
    build_2d_ct_matrix,
    compute_ct_transition_energy,
    evaluate_ct_matrix_bus,
)


class TestFrontierCircuitsAndML(unittest.TestCase):
    def test_receiver_zoo_spice_and_crossover(self) -> None:
        # 2D 5mm: Hiraki95 charge-sharing & Zhang98 beat full-swing repeater energy in ngspice
        fs_2d = simulate_2d_wire(5000.0, vdd=1.0, layer_name="M6", neighbor_mode="quiet")
        h95_2d = simulate_hiraki95("2d_wire", 5000.0, vdd=1.0, layer_name="M6")
        z98_2d = simulate_zhang98("2d_wire", 5000.0, vdd=1.0, layer_name="M6")
        self.assertLess(h95_2d.e_cycle_010_pj, fs_2d.e_cycle_010_pj * 0.15)
        self.assertLess(z98_2d.e_cycle_010_pj, fs_2d.e_cycle_010_pj * 0.50)

        # Calibration match against analytical closed-form models (0->1->0 cycle energy)
        h95_an = eval_2d_wire_analytical(5000.0, vdd=1.0, layer_name="M6", signaling="hiraki95_cs", alpha_01=1.0)
        z98_an = eval_2d_wire_analytical(5000.0, vdd=1.0, layer_name="M6", signaling="zhang98_pd", alpha_01=1.0)
        self.assertLess(abs(h95_2d.e_cycle_010_pj - h95_an.e_total_pj) / h95_2d.e_cycle_010_pj, 0.15)
        self.assertLess(abs(z98_2d.e_cycle_010_pj - z98_an.e_total_pj) / z98_2d.e_cycle_010_pj, 0.15)

        # 3D 4um: bare full-swing inverter beats Hiraki95 and Zhang98 in SPICE
        fs_3d = simulate_3d_bond(4.0, vdd=1.0, neighbor_mode="quiet")
        h95_3d = simulate_hiraki95("3d_bond", 4.0, vdd=1.0)
        z98_3d = simulate_zhang98("3d_bond", 4.0, vdd=1.0)
        self.assertLess(fs_3d.e_cycle_010_pj, z98_3d.e_cycle_010_pj)
        self.assertLess(fs_3d.e_cycle_010_pj, h95_3d.e_cycle_010_pj)

        # Crossover sweep shows Zhang98 wins short-mid 2D before Hiraki95 takes over at long L
        sw = sweep_receiver_crossover()
        c_zw = sw["crossovers_um"]["unrepeated_fs_vs_zhang98_pd"]
        c_zh = sw["crossovers_um"]["zhang98_pd_vs_hiraki95_cs"]
        self.assertIsNotNone(c_zw)
        self.assertIsNotNone(c_zh)
        self.assertLess(c_zw, c_zh)  # type: ignore[arg-type]

    def test_domino_coupling_failure_and_spectre_export(self) -> None:
        # 2D M8 3mm opposing neighbors induce severe coupling droop / false eval on Domino
        dom_2d_opp = simulate_domino_coupling("2d_wire", 3000.0, vdd=1.0, keeper_ratio=0.15, coupling_aggressors_opp=True, layer_name="M8")
        dom_2d_q = simulate_domino_coupling("2d_wire", 3000.0, vdd=1.0, keeper_ratio=0.15, coupling_aggressors_opp=False, layer_name="M8")
        self.assertGreater(dom_2d_opp["droop_frac"], 0.80)
        self.assertGreater(dom_2d_opp["droop_frac"], dom_2d_q["droop_frac"] * 10.0)

        # 3D 4um: Domino burns > 2x random-bit energy vs static CMOS and droop worsens as Vdd drops 1.0 -> 0.65V
        dom_3d_hi = simulate_domino_coupling("3d_bond", 4.0, vdd=1.0, keeper_ratio=0.15, coupling_aggressors_opp=True)
        dom_3d_lo = simulate_domino_coupling("3d_bond", 4.0, vdd=0.65, keeper_ratio=0.15, coupling_aggressors_opp=True)
        cmos_3d = simulate_3d_bond(4.0, vdd=1.0, neighbor_mode="quiet")
        self.assertGreater(dom_3d_hi["e_random_bit_pj"], cmos_3d.e_random_bit_pj * 2.5)
        self.assertGreater(dom_3d_lo["droop_frac"], dom_3d_hi["droop_frac"])

        for k, p in [("25d_interposer", 4000.0), ("low_swing_sa", 5000.0), ("hiraki95_cs", 5000.0), ("domino_coupling", 4.0)]:
            scs = export_spectre_scs(k, p, vdd=1.0)  # type: ignore[arg-type]
            self.assertIn("simulator lang=spectre", scs)

    def test_ct_matrix_identities_and_bus_invert_vs_shield(self) -> None:
        # Exact textbook 2-wire check: C_T * (Vnew - Vold)
        c_t = build_1d_ct_matrix(2, c_l_ff=82.0, c_i_ff=58.0, shielded=False)
        e_opp = float(compute_ct_transition_energy(np.array([0.0, 1.0]), np.array([1.0, 0.0]), c_t, vdd=1.0))
        e_same = float(compute_ct_transition_energy(np.array([0.0, 0.0]), np.array([1.0, 1.0]), c_t, vdd=1.0))
        self.assertAlmostEqual(e_opp, 82.0 + 2.0 * 58.0, places=6)
        self.assertAlmostEqual(e_same, 2.0 * 82.0, places=6)

        # 2D checkerboard shielding zeroes axial neighbors cleanly
        c_2d_raw = build_2d_ct_matrix(3, 3, c_self_ff=2.2, c_ax_ff=0.5, c_diag_ff=0.15, checkerboard_shield=False)
        c_2d_sh = build_2d_ct_matrix(3, 3, c_self_ff=2.2, c_ax_ff=0.5, c_diag_ff=0.15, checkerboard_shield=True)
        v_old = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1], dtype=float)
        v_new = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=float)
        self.assertAlmostEqual(
            float(compute_ct_transition_energy(v_old, v_new, c_2d_raw) - compute_ct_transition_energy(v_old, v_new, c_2d_sh)),
            4.0 * 0.5,
            places=6,
        )

        # On block-NVFP4 1D M6 & 2D 4um HB, Bus-Invert lowers C_T bit energy & achieves lower ADE than 2.0x shielding
        raw_1d = evaluate_ct_matrix_bus("nvfp4", "1d_m6", "raw", use_block_nvfp4=True)
        bi_1d = evaluate_ct_matrix_bus("nvfp4", "1d_m6", "bus_invert", use_block_nvfp4=True)
        sh_1d = evaluate_ct_matrix_bus("nvfp4", "1d_m6", "vsgsvs_shield", use_block_nvfp4=True)
        self.assertLess(bi_1d["e_ct_ff_per_bit"], raw_1d["e_ct_ff_per_bit"])
        self.assertLess(bi_1d["area_delay_energy_product"], sh_1d["area_delay_energy_product"])

    def test_prior_art_and_blindspots(self) -> None:
        mat = build_prior_art_comparison_matrix()
        self.assertGreaterEqual(len(mat), 8)
        bs = omelet_static_table_blindspot_demo()
        self.assertGreater(bs["low_swing_strongarm_3d_4um"]["strongarm_random_penalty_x"], 5.0)
        self.assertGreater(bs["pitch_scaling_below_p_star"]["static_bw_overprediction_x"], 5.0)
        self.assertGreater(bs["sram_overhang_cliff"]["redist_penalty_64mb_vs_16mb_x"], 5.0)

    def test_3d_dram_spill_collectives_and_muon(self) -> None:
        t3 = build_tile("3d_hybrid", sram_mb=16.0, vdd_link=0.65, bond_pitch_um=4.0)
        self.assertLess(get_external_memory_spec("dram_3d_stacked").e_total_pj_per_bit, get_external_memory_spec("hbm_25d_interposer").e_total_pj_per_bit)

        m_qw = build_qwen4_35b_a3b(batch_size=8, seq_len=4096)
        r_3dram = evaluate_model_on_tile(m_qw, t3, 8, 4096, memory_tier="dram_3d_stacked")
        r_hbm = evaluate_model_on_tile(m_qw, t3, 8, 4096, memory_tier="hbm_25d_interposer")
        self.assertGreater(r_3dram.tokens_per_joule, r_hbm.tokens_per_joule * 2.5)
        self.assertGreater(r_3dram.e_ext_mem_mj, 0.0)

        # Loop-PP vs naive unrolled 1F1B on 64-tile Inkling 2 Mini cluster
        m_ink64 = build_inkling_2_mini(64, 4096, loop_sram_cache_hit=inkling_loop_cache_hit(16.0 * 64.0))
        c_lpp = ClusterConfig(n_tiles=64, tp_degree=4, ep_degree=8, pp_degree=2, fabric="on_die_3d_hb", pp_schedule="loop_pp")
        c_1f = ClusterConfig(n_tiles=64, tp_degree=4, ep_degree=8, pp_degree=2, fabric="on_die_3d_hb", pp_schedule="naive_1f1b_unrolled")
        rl = evaluate_cluster_collective_step(m_ink64, t3, c_lpp, memory_tier="dram_3d_stacked")
        rn = evaluate_cluster_collective_step(m_ink64, t3, c_1f, memory_tier="dram_3d_stacked")
        self.assertGreater(rl.tokens_per_sec, rn.tokens_per_sec)
        self.assertLess(rl.t_collective_ms, rn.t_collective_ms)

        # AdamW vs Muon training: Muon lifts AI & slashes external memory stall time
        tr_adam = build_training_step_workload("qwen4_35b_a3b", batch_size=2, seq_len=1024, optimizer="adamw")
        tr_muon = build_training_step_workload("qwen4_35b_a3b", batch_size=2, seq_len=1024, optimizer="muon")
        self.assertGreater(tr_muon.overall_ai, tr_adam.overall_ai)
        r_adam = evaluate_model_on_tile(tr_adam, t3, 2, 1024, n_tiles_scale=64, memory_tier="dram_3d_stacked")
        r_muon = evaluate_model_on_tile(tr_muon, t3, 2, 1024, n_tiles_scale=64, memory_tier="dram_3d_stacked")
        self.assertLess(r_muon.t_ext_mem_ms, r_adam.t_ext_mem_ms)


if __name__ == "__main__":
    unittest.main()
