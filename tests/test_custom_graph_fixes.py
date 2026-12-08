"""Tests for custom-graph accounting fixes: embedding footprint and MoE batch rescaling."""

import unittest
import warnings

from arch.tile import build_tile
from workloads.models import _expected_unique_experts, from_cuda_graph_json
from workloads.roofline_bridge import _scale_custom_model_for_batch, evaluate_model_on_tile


def _graph(embed_footprint: float) -> dict:
    return {
        "name": "Tiny-MoE", "batch_size": 1, "seq_len": 1024, "top_k": 8, "num_experts": 128,
        "operators": [
            {"op_name": "embed_tokens", "macs": 0.0, "state_bytes": 4096.0,
             "state_footprint_bytes": embed_footprint, "precision": "bf16"},
            {"op_name": "L0_expert_ffn", "macs": 8 * 4.7e6, "weight_bytes": 8 * 4.7e6 * 0.5625, "precision": "nvfp4"},
        ],
    }


class TestCustomGraphFixes(unittest.TestCase):
    def test_embed_uses_its_own_footprint(self) -> None:
        small = from_cuda_graph_json(_graph(4096.0))  # a footprint that fits in SRAM
        self.assertEqual(small.operators[0].category, "ngram_lookup")
        tile = build_tile("3d_hybrid", external_memory="dram_3d_stacked")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = evaluate_model_on_tile(small, tile, 1, 1024, memory_tier="dram_3d_stacked")
            big = evaluate_model_on_tile(from_cuda_graph_json(_graph(0.0)), tile, 1, 1024, memory_tier="dram_3d_stacked")
        # An unspecified footprint still defaults to the 20.5 GB Engram table and spills more
        self.assertGreater(big.e_ext_mem_mj, r.e_ext_mem_mj)

    def test_moe_weight_bytes_rescale_with_batch(self) -> None:
        base = from_cuda_graph_json(_graph(4096.0))
        self.assertEqual(base.num_experts, 128)
        scaled = _scale_custom_model_for_batch(base, batch_size=16, seq_len=1024)
        w0 = base.operators[1].weight_bytes
        w16 = scaled.operators[1].weight_bytes
        expected = _expected_unique_experts(128, 8, 16) / _expected_unique_experts(128, 8, 1)
        self.assertAlmostEqual(w16 / w0, expected, places=9)
        self.assertGreater(w16, w0)
        # MACs scale linearly with batch; the embedding gather is not a MoE op and keeps its bytes per token
        self.assertAlmostEqual(scaled.operators[1].macs / base.operators[1].macs, 16.0)


if __name__ == "__main__":
    unittest.main()
