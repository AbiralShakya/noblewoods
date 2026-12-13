"""Hardware presets load, carry sources, and reproduce the datasheet / paper numbers they cite."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import TILE_SKIP, tile_opts, tiny_decoder  # noqa: E402

from noblewoods.evaluate import EvaluationError, evaluate, hardware_sources, sensitivity, sourced_params  # noqa: E402
from noblewoods.presets import list_presets, load_preset, preset_path  # noqa: E402

EXPECTED = {"fabric_hbm", "fabric_hbm_hybrid_cache", "fabric_direct_dram", "nvidia_h100_sxm", "google_tpu_v5e"}


class TestPresets(unittest.TestCase):
    def test_datasheet_presets_load_with_sources(self):
        for name in ("nvidia_h100_sxm", "google_tpu_v5e"):
            hw = load_preset(name)
            src = hardware_sources(hw)
            for u in hw.compute:
                self.assertIn(f"compute.{u.name}", src, name)
            for m in hw.memory:
                self.assertIn(f"memory.{m.name}", src, name)
            r = evaluate(hw, tiny_decoder(layers=2), mapper="analytic")
            self.assertGreater(r.tokens_per_j, 0)

    @unittest.skipIf(TILE_SKIP, TILE_SKIP or "")
    def test_all_presets_load_and_every_object_has_a_source(self):
        self.assertTrue(EXPECTED <= set(list_presets()))
        for name in list_presets():
            hw = load_preset(name)
            src = hardware_sources(hw)
            for u in hw.compute:
                self.assertIn(f"compute.{u.name}", src, name)
            for m in hw.memory:
                self.assertIn(f"memory.{m.name}", src, name)
            for k in hw.links:
                self.assertIn(f"links.{k}", src, name)
            for key in ("package", "thermal", "fusion"):
                self.assertIn(key, src, name)
            self.assertIn("thermal_attribution", hw.meta, name)
            self.assertTrue(sourced_params(hw), name)

    def test_design_memory_matches_its_derivation(self):
        from noblewoods.presets import tile_derivations as td
        from noblewoods.spec import load_yaml

        for name in ("fabric_hbm", "fabric_hbm_hybrid_cache", "fabric_direct_dram"):
            with self.subTest(name=name):
                hw = load_preset(name)
                sram = next(level for level in hw.memory if level.name == "sram")
                tiers = load_yaml(preset_path(name))["tiers"]
                design = next(tier for tier in tiers if tier["name"] == "sram")
                regions = design["regions"]
                calculated = td.sram(True, capacity_bytes=sram.capacity_bytes, distribution_regions=regions,
                                     port_bits_per_cycle=regions * design["active_banks_per_region"]
                                     * td.SRAM_WORD_BITS)["fields"]
                self.assertAlmostEqual(sram.area_mm2, calculated["area_mm2"])
                interface = hw.meta["_clock_domains"]["memory:sram"]
                expected_bw = calculated["bandwidth_bytes_per_s"] * (interface.ghz / td.SRAM_CLOCK_GHZ)
                self.assertAlmostEqual(sram.bandwidth_bytes_per_s, expected_bw)
                self.assertAlmostEqual(sram.energy_pj_per_bit, calculated["energy_pj_per_bit"])
                self.assertGreater(sram.write_energy_pj_per_bit, sram.energy_pj_per_bit)
        hbm = load_preset("fabric_hbm").memory[-1]
        self.assertEqual(hbm.bandwidth_bytes_per_s, 2 * 1024 * 5.6e9 / 8)
        bonded = load_preset("fabric_direct_dram").memory[-1]
        self.assertEqual(bonded.capacity_bytes, 8 * 2**30)
        self.assertEqual(bonded.bandwidth_bytes_per_s, 128 * 128 * 1e9 / 8)
        self.assertEqual(bonded.location, "stacked_3d")

    def test_real_chip_peaks_match_datasheets(self):
        h100 = load_preset("nvidia_h100_sxm")
        tc = h100.unit("tensor_core")
        self.assertAlmostEqual(2 * tc.peak_macs_per_s("bf16") / 989.4e12, 1.0, delta=1e-3)
        self.assertAlmostEqual(2 * tc.peak_macs_per_s("fp8_e4m3") / 1978.9e12, 1.0, delta=1e-3)
        self.assertEqual(h100.memory[-1].bandwidth_bytes_per_s, 3.35e12)
        self.assertEqual(h100.memory[-1].capacity_bytes, 80 * 2 ** 30)      # 5 stacks x 16 GiB (JESD238)
        tpu = load_preset("google_tpu_v5e")
        self.assertAlmostEqual(2 * tpu.unit("mxu").peak_macs_per_s("bf16") / 197e12, 1.0, delta=2e-3)
        self.assertAlmostEqual(2 * tpu.unit("mxu").peak_macs_per_s("int8") / 393e12, 1.0, delta=2e-3)
        self.assertEqual(tpu.memory[-1].capacity_bytes, 16 * 2 ** 30)

    @unittest.skipIf(TILE_SKIP, TILE_SKIP or "")
    def test_tiny_decoder_runs_on_every_preset(self):
        general = tiny_decoder(layers=2)
        on_chip = tiny_decoder(layers=2, d=256, ffn=768, vocab=1024, seq=128)
        for name in list_presets():
            hw = load_preset(name)
            wl = on_chip if all(level.technology == "sram" for level in hw.memory) else general
            r = evaluate(hw, wl, mapper="analytic", **tile_opts(name))
            self.assertGreater(r.tokens_per_s, 0, name)
            self.assertGreater(r.tokens_per_j, 0, name)
            self.assertTrue(all(o.models for o in r.ops), name)
            self.assertIn("residency", r.model_status)

    @unittest.skipIf(TILE_SKIP, TILE_SKIP or "")
    def test_tp8_on_a_single_chip_tile_is_an_error_but_fine_on_hgx(self):
        wl = tiny_decoder(layers=1)
        wl.meta["parallelism"] = {"tp": 8}
        with self.assertRaises(EvaluationError):
            evaluate(load_preset("fabric_hbm"), wl, mapper="analytic")
        self.assertEqual(evaluate(load_preset("nvidia_h100_sxm"), wl, mapper="analytic").chips, 8)

    @unittest.skipIf(TILE_SKIP, TILE_SKIP or "")
    def test_sensitivity_covers_sourced_constants(self):
        hw = load_preset("fabric_hbm")
        s = sensitivity(hw, tiny_decoder(layers=1),
                        params=["memory.hbm.bandwidth_bytes_per_s", "memory.sram.energy_pj_per_bit",
                                "compute.mxu.freq_ghz"], mapper="analytic", **tile_opts(hw.name))
        for k in ("memory.hbm.bandwidth_bytes_per_s", "memory.sram.energy_pj_per_bit", "compute.mxu.freq_ghz"):
            self.assertIn("tokens_per_j", s[k])
        self.assertLessEqual(s["memory.sram.energy_pj_per_bit"]["tokens_per_j"], 0.0)


if __name__ == "__main__":
    unittest.main()
