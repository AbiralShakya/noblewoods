"""Tests for NVFP4 two-level scaling and measured bus-statistics override in the roofline."""

import unittest
import warnings

import numpy as np

from arch.tile import build_tile
from workloads.models import build_qwen4_35b_a3b
from workloads.roofline_bridge import evaluate_model_on_tile
from workloads.weight_stats import (
    BusActivityStats,
    _nvfp4_two_level_scales,
    measure_checkpoint_bus_activity,
    quantize_tensor_to_bits,
)

_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


class TestNvfp4TwoLevelScaling(unittest.TestCase):
    def test_small_magnitude_block_not_clipped(self) -> None:
        # amax/6 = 0.00229 is far below E4M3's normal range and near its 2^-9 subnormal floor
        blk = np.array([0.0021, 0.0015, -0.0017, 0.0039, 0.0025, 0.0007, -0.0034, 0.0002,
                        -0.0022, 0.0011, -0.0017, 0.0019, -0.0137, -0.0106, 0.0024, 0.0046])
        self.assertLess(np.abs(blk).max() / 6.0, 2.0 ** -6)
        codes, vals, s_tensor = _nvfp4_two_level_scales(blk.reshape(1, 16))
        self.assertNotEqual(int(codes[0]), 1)  # single-level scaling collapsed to code 1 (= 2^-9)
        bits, _ = quantize_tensor_to_bits(blk, "nvfp4")
        nib = (bits[:16] @ (1 << np.arange(4))).astype(int)
        dec = np.where(nib >= 8, -1.0, 1.0) * _MAGS[nib & 7] * vals[0] * s_tensor
        i = int(np.argmax(np.abs(blk)))
        self.assertLess(abs(dec[i] - blk[i]) / abs(blk[i]), 0.05)


class TestMeasuredBusStatsOverride(unittest.TestCase):
    def test_override_changes_results(self) -> None:
        m = build_qwen4_35b_a3b(batch_size=8, seq_len=4096)
        t = build_tile("2d_planar", external_memory="dram_3d_stacked")
        hot = BusActivityStats("nvfp4", "raw", alpha_01=0.5, toggle_rate=1.0, miller_1d_bus=2.0, miller_2d_bond_grid=2.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = evaluate_model_on_tile(m, t, 8, 4096, memory_tier="dram_3d_stacked")
            over = evaluate_model_on_tile(m, t, 8, 4096, memory_tier="dram_3d_stacked", bus_stats={"nvfp4": hot})
        self.assertGreater(over.energy_mj_per_step, base.energy_mj_per_step)
        self.assertEqual(over.latency_ms_per_step, base.latency_ms_per_step)

    def test_missing_checkpoint_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            measure_checkpoint_bus_activity("definitely-not-a-cached-model-xyz", "nvfp4")


if __name__ == "__main__":
    unittest.main()
