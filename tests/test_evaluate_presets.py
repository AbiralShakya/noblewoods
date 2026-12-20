"""Hardware presets load, carry sources, and reproduce the datasheet / paper numbers they cite."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import (FABRIC_TEST_KR4_STANDBY, TILE_SKIP, fabric_test_hbm_circuit,  # noqa: E402
                                   h100_test_hw, tile_opts, tiny_decoder, without_gathers)

from noblewoods.mappers.base import GatherMemoryCharacterizationError  # noqa: E402

from noblewoods.backends.builtin import Fields  # noqa: E402
from noblewoods.evaluate import EvaluationError, evaluate, hardware_sources, sensitivity, sourced_params  # noqa: E402
from noblewoods.presets import list_presets, load_preset, preset_path  # noqa: E402
from noblewoods.run import load_hw  # noqa: E402

EXPECTED = {"fabric_hbm", "fabric_hbm_hybrid_cache", "fabric_direct_dram", "nvidia_h100_sxm", "google_tpu_v5e"}

TPU_TEST_HBM_EFFICIENCIES = {
    "memory.hbm.stream_efficiency": 0.5,
    "memory.hbm.random_access_efficiency": 0.25,
}


def assert_h100_declared_gaps(case, hw):
    """The bare H100 preset refuses a decoder and names the inputs NVIDIA does not publish."""
    with case.assertRaisesRegex(EvaluationError, r"memory\.hbm\.staging_buffer_bytes\.l2"):
        evaluate(hw, tiny_decoder(layers=1), mapper="analytic")
    with case.assertRaises(GatherMemoryCharacterizationError) as refused:
        evaluate(h100_test_hw(), tiny_decoder(layers=1), mapper="analytic")
    missing = refused.exception.memory_completion["missing"]
    case.assertIn("memory.hbm.random_access_efficiency", missing)
    case.assertTrue(set(missing) <= set(refused.exception.memory_completion["unpublished"]))


class TestPresets(unittest.TestCase):
    def test_datasheet_presets_load_with_sources(self):
        for name in ("nvidia_h100_sxm", "google_tpu_v5e"):
            hw = load_preset(name)
            src = hardware_sources(hw)
            for u in hw.compute:
                self.assertIn(f"compute.{u.name}", src, name)
            for m in hw.memory:
                self.assertIn(f"memory.{m.name}", src, name)
            if name == "google_tpu_v5e":
                hbm = next(level for level in hw.memory if level.name == "hbm")
                self.assertEqual(hbm.bandwidth_bytes_per_s, 819e9)
                self.assertEqual(Fields().access_efficiency(hbm, "stream")[0], hbm.stream_efficiency)
                with self.assertRaisesRegex(EvaluationError, "random_access_efficiency"):
                    Fields().access_efficiency(hbm, "random")
                hw = load_hw(name, overrides=TPU_TEST_HBM_EFFICIENCIES)
                r = evaluate(hw, tiny_decoder(layers=2), mapper="analytic")
                self.assertGreater(r.tokens_per_s, 0)
                # Google publishes no per-operation energy for v5e, so energy metrics are withheld.
                self.assertIsNone(r.to_dict()["tokens_per_j"])
                self.assertTrue(r.metric_coverage["dynamic_energy"])
                self.assertTrue(r.metric_coverage["step_energy"])
            else:
                assert_h100_declared_gaps(self, hw)
                r = evaluate(h100_test_hw(), without_gathers(tiny_decoder(layers=2)), mapper="analytic")
                self.assertGreater(r.tokens_per_s, 0)
                self.assertIn("memory.rf.energy_pj_per_bit", r.metric_coverage["step_energy"])
                self.assertIsNone(r.to_dict()["tokens_per_j"])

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
            if hw.meta.get("vendor") is None:
                # A vendor preset leaves an unpublished die share unknown; a design states its attribution.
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
    def test_tp8_on_a_single_chip_tile_is_an_error_but_fine_on_hgx(self):
        wl = tiny_decoder(layers=1)
        wl.meta["parallelism"] = {"tp": 8}
        with self.assertRaises(EvaluationError):
            evaluate(load_preset("fabric_hbm"), wl, mapper="analytic")
        self.assertEqual(evaluate(h100_test_hw(), without_gathers(wl), mapper="analytic").chips, 8)

    @unittest.skipIf(TILE_SKIP, TILE_SKIP or "")
    def test_sensitivity_covers_sourced_constants(self):
        hw = load_hw("fabric_hbm", patch=[FABRIC_TEST_KR4_STANDBY, fabric_test_hbm_circuit()])
        s = sensitivity(hw, tiny_decoder(layers=1),
                        params=["memory.hbm.bandwidth_bytes_per_s", "memory.sram.energy_pj_per_bit",
                                "compute.mxu.freq_ghz"], mapper="analytic", exclude_terms=("thermal",),
                        **tile_opts(hw.name))
        for k in ("memory.hbm.bandwidth_bytes_per_s", "memory.sram.energy_pj_per_bit", "compute.mxu.freq_ghz"):
            self.assertIn("tokens_per_j", s[k])
        self.assertLessEqual(s["memory.sram.energy_pj_per_bit"]["tokens_per_j"], 0.0)


@pytest.mark.parametrize(
    ("name", "kv_level"),
    [pytest.param(name, None, id=name) for name in list_presets()]
    + [pytest.param("fabric_speculative", "hbm", id="fabric_speculative-kv-in-hbm")],
)
def test_tiny_decoder_runs_on_every_preset(name, kv_level, compact_package_mesh):
    hw = load_preset(name)
    wl = tiny_decoder(layers=1, d=128, ffn=384, vocab=512, seq=32, kv_heads=1, heads=2)
    opts = tile_opts(name)
    if kv_level is not None:
        opts["placement"] = [{"class": "kv_cache", "level": kv_level}]
    if name == "google_tpu_v5e":
        with pytest.raises(EvaluationError, match="random_access_efficiency"):
            evaluate(hw, wl, mapper="analytic", **opts)
        hw = load_hw(name, overrides=TPU_TEST_HBM_EFFICIENCIES)
    if name == "nvidia_h100_sxm":
        assert_h100_declared_gaps(unittest.TestCase(), hw)
        hw, wl = h100_test_hw(), without_gathers(wl)
    r = evaluate(hw, wl, mapper="analytic", **opts)
    public = r.to_dict()
    assert r.tokens_per_s > 0
    # Energy metrics are reported only when every input they need is characterized.
    if r.metric_coverage.get("step_energy"):
        assert public["tokens_per_j"] is None
    else:
        assert r.tokens_per_j > 0
    assert all(o.models for o in r.ops)
    assert "residency" in r.model_status
    memory_levels = {level.name for level in hw.memory if level.technology != "sram"}
    if name == "fabric_speculative":
        # The compact decoder fits in SRAM here. The explicit KV case exercises HBM.
        expected_level = kv_level or "sram"
        assert {record.level for record in r.residency if record.cls == "kv_cache"} == {expected_level}
        memory_levels = {expected_level}
    moved = [usage for usage in r.levels
             if usage.bytes_moved > 0 and (not memory_levels or usage.name in memory_levels)]
    assert moved
    levels = {row["name"]: row for row in public["levels"]}
    for usage in moved:
        if f"memory.{usage.name}.energy_pj_per_bit" in r.metric_coverage.get("dynamic_energy", ()):
            assert levels[usage.name]["energy_j"] is None
        else:
            assert usage.energy_j > 0


if __name__ == "__main__":
    unittest.main()
