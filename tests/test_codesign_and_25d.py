"""Verification tests for 2.5D interposer SPICE, 2D layout patterns, and iso-die co-design."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arch.tile import build_iso_die_tile, build_tile, inkling_loop_cache_hit
from silicon.analytical import eval_25d_interposer_analytical
from silicon.spice_runner import simulate_25d_interposer
from workloads.models import build_inkling_2_mini
from workloads.roofline_bridge import evaluate_model_on_tile


class TestCodesignAnd25D(unittest.TestCase):
    def test_25d_interposer_matches_ngspice(self) -> None:
        sp = simulate_25d_interposer(4000.0, vdd=1.0)
        an = eval_25d_interposer_analytical(4000.0, vdd=1.0, alpha_01=0.25)
        self.assertLess(abs(sp.delay_ps - an.delay_ps) / sp.delay_ps, 0.12)
        self.assertLess(abs(sp.e_random_bit_pj - an.e_total_pj) / sp.e_random_bit_pj, 0.15)

    def test_layout_pattern_and_iso_die_partition(self) -> None:
        t_slab = build_tile("2d_planar", sram_mb=16.0, layout_pattern="single_slab")
        t_ring = build_tile("2d_planar", sram_mb=16.0, layout_pattern="perimeter_ring")
        t_cb = build_tile("2d_planar", sram_mb=16.0, layout_pattern="clustered_checkerboard")
        self.assertLess(t_cb.wire_len_2d_um, t_ring.wire_len_2d_um)
        self.assertLess(t_ring.wire_len_2d_um, t_slab.wire_len_2d_um)
        self.assertGreater(t_cb.bandwidth_tbps, t_slab.bandwidth_tbps)

        # Iso-100 mm2 footprint check for 2D & 2.5D
        t_iso_2d = build_iso_die_tile(100.0, logic_fraction_phi=0.4, topology="2d_planar")
        self.assertAlmostEqual(t_iso_2d.footprint_mm2, 100.0, delta=3.5)

        # Larger SRAM improves Inkling loop cache hit
        self.assertGreater(inkling_loop_cache_hit(12.0), inkling_loop_cache_hit(4.0))

    def test_3d_beats_25d_and_2d_at_iso_die(self) -> None:
        t2 = build_iso_die_tile(100.0, 0.5, topology="2d_planar")
        t25 = build_iso_die_tile(100.0, 0.5, topology="25d_interposer")
        t3 = build_iso_die_tile(100.0, 0.5, topology="3d_hybrid", vdd_link=0.65)
        m = build_inkling_2_mini(8, 4096, loop_sram_cache_hit=inkling_loop_cache_hit(t3.sram_mb))
        r2 = evaluate_model_on_tile(m, t2, 8, 4096)
        r25 = evaluate_model_on_tile(m, t25, 8, 4096)
        r3 = evaluate_model_on_tile(m, t3, 8, 4096)
        self.assertGreater(r3.tokens_per_joule, r25.tokens_per_joule)
        self.assertGreater(r3.tokens_per_joule, r2.tokens_per_joule)


if __name__ == "__main__":
    unittest.main()
