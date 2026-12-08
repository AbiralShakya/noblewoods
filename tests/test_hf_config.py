"""Offline tests for the HuggingFace config.json front end (configs inlined; no network)."""

import unittest

from workloads.models import _expected_unique_experts, from_hf_config

QWEN3_0_6B = {
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024,
    "intermediate_size": 3072, "num_hidden_layers": 28, "num_attention_heads": 16,
    "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": True,
    "sliding_window": None, "use_sliding_window": False,
}
QWEN3_30B_A3B = {
    "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_size": 2048,
    "intermediate_size": 6144, "moe_intermediate_size": 768, "num_hidden_layers": 48,
    "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128, "num_experts": 128,
    "num_experts_per_tok": 8, "decoder_sparse_step": 1, "mlp_only_layers": [], "vocab_size": 151936,
    "tie_word_embeddings": False, "sliding_window": None, "use_sliding_window": False,
}


class TestFromHfConfig(unittest.TestCase):
    def test_dense_param_count_and_ops(self) -> None:
        m = from_hf_config(QWEN3_0_6B, batch_size=1, weight_precision="bf16")
        self.assertAlmostEqual(m.physical_params_b, 0.596, delta=0.01)  # model card: 0.6B
        self.assertEqual(len(m.operators), 28 * 3 + 1)
        self.assertEqual({o.category for o in m.operators}, {"attn_proj", "attn_kv_or_state", "dense_ffn"})

    def test_moe_hand_derivation(self) -> None:
        B, S = 8, 4096
        m = from_hf_config(QWEN3_30B_A3B, batch_size=B, seq_len=S, weight_precision="nvfp4")
        self.assertAlmostEqual(m.physical_params_b, 30.5, delta=0.1)  # model card: 30.5B
        ops = {o.name: o for o in m.operators}
        attn = 2048 * 128 * (32 + 8) + 32 * 128 * 2048
        self.assertEqual(ops["L0_attn_proj"].macs, B * attn)
        self.assertAlmostEqual(ops["L0_attn_proj"].weight_bytes, attn * 0.5625)
        self.assertEqual(ops["L0_attn_kv"].state_bytes, B * 2 * 4 * 128 * S * 2.0)
        one = 3 * 2048 * 768
        self.assertEqual(ops["L0_moe_ffn"].macs, B * 8 * one)
        self.assertAlmostEqual(
            ops["L0_moe_ffn"].weight_bytes, _expected_unique_experts(128, 8, B) * one * 0.5625
        )
        # Weights are fetched once per step; MACs scale with batch
        m1 = from_hf_config(QWEN3_30B_A3B, batch_size=1, weight_precision="nvfp4")
        self.assertEqual({o.name: o for o in m1.operators}["L0_attn_proj"].weight_bytes,
                         ops["L0_attn_proj"].weight_bytes)

    def test_unsupported_model_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            from_hf_config({**QWEN3_0_6B, "model_type": "deepseek_v3"})


if __name__ == "__main__":
    unittest.main()
