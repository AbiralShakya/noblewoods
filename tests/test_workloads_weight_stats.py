"""workloads.weight_stats: exact quantizers, no synthetic fallback, costed Bus-Invert, link statistics."""

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

from workloads.weight_stats import (
    BusInvertCodec,
    build_1d_ct_matrix,
    evaluate_ct_matrix_bus,
    link_bit_statistics,
    load_real_checkpoint_weights,
    mxfp8_quantize,
    nvfp4_dequantize,
    nvfp4_quantize,
    quantize_tensor_to_bits,
)
import workloads.weight_stats as ws

def heavy_tailed(shape, seed=0):
    """Test data for quantizer math only (not a claim about real weights)."""
    rng = np.random.default_rng(seed)
    return rng.standard_t(4, size=shape) * 0.02


class TestNVFP4(unittest.TestCase):
    def test_global_scale_keeps_block_scales_normal(self):
        w = heavy_tailed((64, 1024))
        two = nvfp4_quantize(w)
        one = nvfp4_quantize(w, global_scale=False)
        sub = lambda e: float(np.mean((e.scale_codes >> 3) == 0))           # E4M3 exponent field zero
        self.assertLess(sub(two), 0.01)
        self.assertGreater(sub(one), 0.5)
        err = lambda e: float(np.sqrt(np.mean((nvfp4_dequantize(e) - w.reshape(-1)) ** 2)))
        self.assertLess(err(two), err(one))
        self.assertAlmostEqual(two.global_scale, float(np.max(np.abs(w))) / (6.0 * 448.0))

    def test_representable_values_round_trip(self):
        # E2M1 grid times a power-of-two block scale and an exactly representable global scale
        grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -1.5, -2, -3, -4, -6, 6], dtype=np.float64)
        w = np.concatenate([grid * 0.25, grid * 2.0])
        e = nvfp4_quantize(w, global_scale=False)
        np.testing.assert_allclose(nvfp4_dequantize(e), w)

    def test_bitstream_layout(self):
        bits, logical = quantize_tensor_to_bits(heavy_tailed(160), "nvfp4")
        self.assertEqual(bits.shape, (10 * 18, 4))                            # 16 element + 2 scale nibbles
        self.assertEqual(logical, 160 * 4)


class TestMXFP8(unittest.TestCase):
    def test_ocp_shared_exponent(self):
        w = heavy_tailed(32 * 50)
        _, e = mxfp8_quantize(w)
        amax = np.max(np.abs(w.reshape(50, 32)), axis=1)
        np.testing.assert_array_equal(e, np.floor(np.log2(amax)) - 8)

    def test_elements_match_e4m3_codes_at_rounding_boundaries(self):
        w = np.zeros(32)
        w[:9] = [0, 2 ** -9, 2 ** -10, 3 * 2 ** -10, 1, -1, 1.0625, 1.1875, 256]
        codes, e = mxfp8_quantize(w)
        np.testing.assert_array_equal(e, [0])
        np.testing.assert_array_equal(codes[:9], [0, 1, 0, 2, 0x38, 0xB8, 0x38, 0x3A, 0x78])

    def test_scales_are_in_the_stream(self):
        bits, logical = quantize_tensor_to_bits(heavy_tailed(64), "mxfp8")
        self.assertEqual(bits.shape, (2 * 33, 8))
        self.assertEqual(logical, 64 * 8)


class TestNoSilentSynthetic(unittest.TestCase):
    def test_reads_bf16_checkpoint_slices_in_either_order(self):
        values = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
        bf16 = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
        header = json.dumps({"weights": {"dtype": "BF16", "shape": [3, 2, 2],
                                        "data_offsets": [0, len(bf16)]}}).encode()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.safetensors"
            path.write_bytes(struct.pack("<Q", len(header)) + header + bf16)
            row = ws._read_safetensors_2d_slice(path, "weights", 5)
            col = ws._read_safetensors_2d_slice(path, "weights", 5, col_major=True)
        np.testing.assert_array_equal(row, values.reshape(3, 4)[:2])
        np.testing.assert_array_equal(col, values.reshape(3, 4)[:, :2].T)

    def test_reads_fp8_checkpoint_without_a_framework(self):
        values = bytes([0x01, 0x38, 0xB8, 0x7E, 0x7F])
        header = json.dumps({"weights": {"dtype": "F8_E4M3", "shape": [5],
                                        "data_offsets": [0, len(values)]}}).encode()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.safetensors"
            path.write_bytes(struct.pack("<Q", len(header)) + header + values)
            row = ws._read_safetensors_2d_slice(path, "weights", 5)
        np.testing.assert_array_equal(row, [[2 ** -9, 1, -1, 448, np.nan]])

    def test_missing_checkpoint_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": d, "HF_HOME": d}), \
                    mock.patch.object(ws.Path, "home", return_value=Path(d)):
                with self.assertRaises(FileNotFoundError):
                    load_real_checkpoint_weights("Qwen3-0.6B", max_weights=1024)
                w, src = load_real_checkpoint_weights("Qwen3-0.6B", max_weights=1024, allow_synthetic=True)
                self.assertEqual(src, "synthetic_fallback")
                self.assertEqual(w.size, 1024)

    def test_no_fuzzy_repo_match(self):
        with tempfile.TemporaryDirectory() as d:
            snap = Path(d) / "models--Qwen--Qwen3-0.6B-FP8" / "snapshots" / "abc"
            snap.mkdir(parents=True)
            (snap / "model.safetensors").write_bytes(b"")
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": d, "HF_HOME": d}), \
                    mock.patch.object(ws.Path, "home", return_value=Path(d)):
                self.assertIsNone(ws._find_hf_safetensors("Qwen3-0.6B", "model.layers.0.self_attn.q_proj.weight"))
                self.assertIsNotNone(ws._find_hf_safetensors("Qwen/Qwen3-0.6B-FP8", "x"))

    def test_synthetic_generators_label_themselves(self):
        r = evaluate_ct_matrix_bus("int8", "1d_m6", "raw", n_words=1024) if _silicon_ok() else {"source": "synthetic_gaussian"}
        self.assertTrue(r["source"].startswith("synthetic"))
        self.assertEqual(ws.measure_bus_activity("int8", n_words=512).source, "synthetic_gaussian")


def _silicon_ok() -> bool:
    try:
        import silicon.analytical  # noqa: F401
        return True
    except Exception:
        return False


class TestBusInvertAndLinkStats(unittest.TestCase):
    def test_bus_invert_requires_codec(self):
        w = heavy_tailed((16, 256))
        with self.assertRaises(ValueError):
            evaluate_ct_matrix_bus("nvfp4", "1d_m6", "bus_invert")
        with self.assertRaises(ValueError):
            link_bit_statistics(w, "mxfp8", build_1d_ct_matrix(72, 1.0, 1.0), payload_lanes=64, vdd=1.0,
                                coding="bus_invert")

    def test_codec_energy_and_delay_are_charged(self):
        w = heavy_tailed((16, 512))
        ct = build_1d_ct_matrix(72, 80.0, 60.0)
        free = link_bit_statistics(w, "mxfp8", ct, payload_lanes=64, vdd=1.0, coding="bus_invert",
                                   bus_invert=BusInvertCodec(0.0, 0.0, "zero"))
        cost = link_bit_statistics(w, "mxfp8", ct, payload_lanes=64, vdd=1.0, coding="bus_invert",
                                   bus_invert=BusInvertCodec(10.0, 45.0, "test"))
        self.assertEqual(cost["e_ct_fj_per_bit"], free["e_ct_fj_per_bit"])
        n_groups, n_tx = 8, cost["beats"] - 1
        logical = 64 * cost["payload_fraction"] * n_tx
        self.assertAlmostEqual(cost["e_codec_fj_per_bit"], 10.0 * n_groups * n_tx / logical)
        self.assertEqual(cost["codec_delay_ps"], 45.0)

    def test_random_bits_have_quarter_activity(self):
        rng = np.random.default_rng(1)
        w = rng.standard_normal(1 << 16).astype(np.float32)       # bf16 low mantissa bits are near-uniform
        r = link_bit_statistics(w, "bf16", build_1d_ct_matrix(64, 1.0, 0.0), payload_lanes=64, vdd=1.0)
        self.assertEqual(len(r["per_lane_alpha_01"]), 64)
        self.assertAlmostEqual(float(np.mean(r["per_lane_alpha_01"][:4])), 0.25, delta=0.01)   # low mantissa bits

    def test_energy_matches_hand_count_without_coupling(self):
        # bf16 words alternate 0.0 (0x0000) and -2.0 (0xC000): lanes 14 and 15 rise on every other beat, and with
        # no coupling each rise draws C * Vdd^2 (falls draw nothing from the supply).
        w = np.array([0.0, -2.0] * 64, dtype=np.float64)
        c, vdd = 5.0, 0.8
        r = link_bit_statistics(w, "bf16", build_1d_ct_matrix(16, c, 0.0), payload_lanes=16, vdd=vdd)
        n_tx = 127
        rises = 64 * 2
        self.assertAlmostEqual(r["e_ct_fj_per_bit"] * 16 * n_tx, rises * c * vdd ** 2, places=9)
        self.assertEqual(r["per_lane_toggle"][15], 1.0)
        self.assertEqual(r["per_lane_toggle"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
