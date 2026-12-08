"""Verification suite: SPICE vs analytical accuracy, coupling physics, and LLM workload invariants."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arch.tile import build_tile
from baselines.open_source_grounding import build_2026_interconnect_extension_table
from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical
from silicon.spice_runner import measure_fo4, simulate_2d_wire, simulate_3d_bond, simulate_low_swing_sa
from workloads.models import (
    build_dense_baseline,
    build_inkling_2_mini,
    build_qwen4_35b_a3b,
)
from workloads.roofline_bridge import evaluate_model_on_tile, find_dual_ridge_points


class TestSiliconAndModels(unittest.TestCase):
    def test_fo4_calibration_45nm(self) -> None:
        res = measure_fo4(1.0)
        self.assertGreater(res["fo4_ps"], 8.0)
        self.assertLess(res["fo4_ps"], 25.0)

    def test_analytical_matches_ngspice_2d_and_3d(self) -> None:
        s2 = simulate_2d_wire(2000.0, vdd=1.0, layer_name="M6", neighbor_mode="quiet")
        a2 = eval_2d_wire_analytical(2000.0, vdd=1.0, layer_name="M6", signaling="full_swing", alpha_01=0.25)
        self.assertLess(abs(s2.delay_ps - a2.delay_ps) / s2.delay_ps, 0.15)
        self.assertLess(abs(s2.e_random_bit_pj - a2.e_total_pj) / s2.e_random_bit_pj, 0.20)

        s3 = simulate_3d_bond(4.0, vdd=1.0, neighbor_mode="quiet")
        a3 = eval_3d_bond_analytical(4.0, vdd=1.0, signaling="full_swing", alpha_01=0.25)
        self.assertLess(abs(s3.delay_ps - a3.delay_ps) / s3.delay_ps, 0.15)
        self.assertLess(abs(s3.e_random_bit_pj - a3.e_total_pj) / s3.e_random_bit_pj, 0.18)

    def test_miller_coupling_ordering_in_spice(self) -> None:
        s_same = simulate_3d_bond(4.0, vdd=1.0, neighbor_mode="same")
        s_quiet = simulate_3d_bond(4.0, vdd=1.0, neighbor_mode="quiet")
        s_opp = simulate_3d_bond(4.0, vdd=1.0, neighbor_mode="opposite")
        self.assertLess(s_same.e_random_bit_pj, s_quiet.e_random_bit_pj)
        self.assertLess(s_quiet.e_random_bit_pj, s_opp.e_random_bit_pj)
        self.assertLess(s_same.delay_ps, s_opp.delay_ps)

    def test_pitch_wall_and_signaling_flip(self) -> None:
        # On long 2D wires (5mm), low-swing SA beats full-swing; on 3D 4um bond, full-swing inverter wins!
        w2_fs = eval_2d_wire_analytical(5000.0, 1.0, "M6", "full_swing")
        w2_ls = eval_2d_wire_analytical(5000.0, 1.0, "M6", "low_swing_sa")
        self.assertLess(w2_ls.e_total_pj, w2_fs.e_total_pj)

        b3_fs = eval_3d_bond_analytical(4.0, 1.0, "full_swing")
        b3_ls = eval_3d_bond_analytical(4.0, 1.0, "low_swing_sa")
        self.assertLess(b3_fs.e_total_pj, b3_ls.e_total_pj)

        # Below layout pitch wall p*, bandwidth density saturates
        t_p1 = build_tile("3d_hybrid", sram_mb=8.0, bond_pitch_um=1.0, signaling="full_swing")
        t_p15 = build_tile("3d_hybrid", sram_mb=8.0, bond_pitch_um=1.5, signaling="full_swing")
        self.assertEqual(t_p1.n_lanes, t_p15.n_lanes)

    def test_inkling_and_qwen4_architecture_invariants(self) -> None:
        ink = build_inkling_2_mini(batch_size=1, seq_len=4096)
        self.assertEqual(ink.logical_passes, 48)
        self.assertGreater(ink.physical_params_b, 24.0)
        self.assertLess(ink.physical_params_b, 29.0)

        # Looping with higher local SRAM cache hit reduces total wire bytes
        ink_nocache = build_inkling_2_mini(batch_size=1, seq_len=4096, loop_sram_cache_hit=0.0)
        self.assertGreater(ink_nocache.total_bytes, ink.total_bytes)

        # Qwen4: DeltaNet state is fixed vs seq_len and QSA reads KV for only 2048 selected tokens;
        # the ONLY seq_len-dependent traffic is the sparse indexer scanning all cached index keys
        qw_4k = build_qwen4_35b_a3b(batch_size=1, seq_len=4096)
        qw_64k = build_qwen4_35b_a3b(batch_size=1, seq_len=65536)
        indexer_growth = 10 * (65536 - 4096) * 128 * 2.0  # 10 QSA layers x 1 head x 128 x BF16
        self.assertAlmostEqual(qw_64k.total_bytes - qw_4k.total_bytes, indexer_growth, places=0)
        self.assertLess(indexer_growth / qw_64k.total_bytes, 0.10)
        # Parameter count is the explicit sum of the config's tensors ("35B" in the name is approximate)
        from workloads.models import _qwen4_param_counts
        phys_b, _ = _qwen4_param_counts(256, 8, 3 * 2048 * 512)
        self.assertAlmostEqual(qw_4k.physical_params_b, phys_b, places=9)
        self.assertGreaterEqual(qw_4k.physical_params_b, 33.0)
        self.assertLessEqual(qw_4k.physical_params_b, 36.0)

        # Higher batch increases arithmetic intensity for MoE (256 experts saturates gradually!)
        qw_b64 = build_qwen4_35b_a3b(batch_size=64, seq_len=4096)
        self.assertGreater(qw_b64.overall_ai, qw_4k.overall_ai * 3.5)

    def test_dual_ridge_points_exist(self) -> None:
        # Even with 4 parallel global metal layers raising 2D bandwidth, wire length L still keeps B_crit^energy > B_crit^time!
        tile_2d_wide = build_tile("2d_planar", sram_mb=16.0, vdd_link=1.0, n_2d_bus_layers=4)
        bt, be = find_dual_ridge_points(
            build_dense_baseline,
            tile_2d_wide,
            seq_len=512,
            batch_grid=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048),
        )
        self.assertIsNotNone(bt)
        self.assertIsNotNone(be)
        # "Compute-bound in time, wire-bound in energy" zone exists: B_crit^energy > B_crit^time
        self.assertGreater(be, bt)  # type: ignore[arg-type]

    def test_spice_strongarm_crossover_and_baselines(self) -> None:
        # In real transistor SPICE: StrongARM low-swing beats full-swing at 2D 5mm,
        # while full-swing inverter beats StrongARM on 3D 4um hybrid bond!
        fs_2d = simulate_2d_wire(5000.0, vdd=1.0, layer_name="M6", neighbor_mode="quiet")
        sa_2d = simulate_low_swing_sa("2d_wire", 5000.0, vdd=1.0, v_swing=0.25, v_offset_mv=20.0)
        self.assertLess(sa_2d.e_cycle_010_pj, fs_2d.e_cycle_010_pj * 0.25)

        fs_3d = simulate_3d_bond(4.0, vdd=1.0, neighbor_mode="quiet")
        sa_3d = simulate_low_swing_sa("3d_bond", 4.0, vdd=1.0, v_swing=0.25, v_offset_mv=20.0)
        self.assertLess(fs_3d.e_cycle_010_pj, sa_3d.e_cycle_010_pj)

        # Horowitz 2026 extension table sanity
        tbl = build_2026_interconnect_extension_table()
        self.assertGreater(tbl["2D M6 5.0mm (Full-Swing)"]["e_64bit_word_pj"], tbl["3D Hybrid Bond 4um (1.0V)"]["e_64bit_word_pj"] * 20.0)


if __name__ == "__main__":
    unittest.main()
