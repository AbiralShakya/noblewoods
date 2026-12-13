"""Builder FLOPs vs torch.utils.flop_counter on the reference transformers implementations.

Skipped when torch / transformers (or the model family) are not installed. Models are built from the
fixture config.json with random weights (FLOPs do not depend on weight values). Qwen4 and Inkling run at
reduced width / depth / vocab so the test is fast, through the same code paths as the full models.

What flop_counter sees, and how the builder is compared:
* ``aten.mm`` = every GEMM with a weight operand (projections, experts, router, LM head, HC, PLE): exact.
* ``aten.bmm`` / SDPA = activation x activation GEMMs (attention, indexer, residual mixing, GDN chunks): exact
  with ``BuildOptions(attention_impl="dense_masked")``, the masked full-matrix math the reference runs.
* The GDN decode recurrence is elementwise on both sides (vector ops in the builder); the depthwise
  convolutions are aten.convolution in the reference and vector ops in the builder (not compared here);
  the chunked prefill's triangular solve is a builder matmul that FlopCounterMode does not count.
"""

import importlib.util
import json
from pathlib import Path
import unittest

FIX = Path(__file__).resolve().parent / "fixtures" / "hf_configs"
HAVE = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


def _family(name: str) -> bool:
    return HAVE and importlib.util.find_spec(f"transformers.models.{name}") is not None


Q4_SMALL = {"num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"], "hidden_size": 256,
            "vocab_size": 4096, "num_experts": 16, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
            "ngram_vocab_size_base": 1000, "make_ngram_vocab_size_divisible_by": 16, "split_ngram_parts": 1,
            "ple_embed_dim": 256, "hc_lowrank": 32, "indexer_budget": 64, "mtp_num_hidden_layers": 0, "mtp": {},
            "bos_token_id": 1, "eos_token_id": 2}
INK_SMALL = {"hidden_size": 256, "vocab_size": 4096, "unpadded_vocab_size": 4000, "num_attention_heads": 4,
             "num_key_value_heads": 2, "head_dim": 64, "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2,
             "swa_head_dim": 64, "n_routed_experts": 16, "intermediate_size": 64, "sliding_window_size": 32,
             "rel_extent": 48, "eos_token_id": 2}


def _runs_as_bmm(op) -> bool:
    """Which builder GEMMs the reference runs as aten.bmm (flop_counter's op type, not the weight/activation split):
    activation x activation products in attention-like kernels, plus the residual-mixing scores, whose learned
    query is a parameter but which the reference evaluates through its eager attention function."""
    group = op.fusion_group or ""
    if not group.endswith(("attention", "indexer", "gdn_chunk")):
        return False
    has_weight = any(a.tensor.cls in ("weight", "embedding_table") for a in op.accesses)
    return not has_weight or op.name.endswith(".scores")


def _run(slug, overrides, mode, S, B):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from transformers import AutoConfig, AutoModelForCausalLM
    from noblewoods.ir import Scenario
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import config_from_dict

    raw = json.loads((FIX / slug / "config.json").read_text())
    text = raw.get("text_config", raw)
    text.update(overrides)
    if "text_config" in raw:
        raw["text_config"] = text
        for k in ("vision_config", "quantization_config", "mtp_config"):
            raw.pop(k, None)
    hcfg = AutoConfig.for_model(text["model_type"], **{k: v for k, v in text.items() if k != "model_type"})
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(hcfg, dtype=torch.float32, experts_implementation="eager",
                                             attn_implementation="eager").eval()
    model.requires_grad_(False)
    V = text["vocab_size"]
    with torch.no_grad():
        if mode == "decode":
            out = model(torch.randint(0, V, (B, S - 1)), use_cache=True)
            with FlopCounterMode(display=False) as fc:
                model(torch.randint(0, V, (B, 1)), past_key_values=out.past_key_values, use_cache=True)
        else:
            with FlopCounterMode(display=False) as fc:
                model(torch.randint(0, V, (B, S)), use_cache=False, logits_to_keep=1)
    hf = {str(k).replace("aten.", "").split(".")[0]: v for k, v in fc.get_flop_counts()["Global"].items()}
    wl = build_workload(config_from_dict(raw), Scenario(phase=mode, batch=B, seq_len=S),
                        BuildOptions(attention_impl="dense_masked", gdn_chunk_size=64))
    # FlopCounterMode does not count torch.linalg.solve_triangular (the chunked prefill's UT-transform TRSM)
    mm = [o for o in wl.ops if o.kind == "matmul" and not o.name.endswith("chunk_solve")]
    bmm_like = [o for o in mm if _runs_as_bmm(o)]
    weight_mm = sum(o.flops for o in mm if o not in bmm_like)
    act_mm = sum(o.flops for o in bmm_like)
    hf_act = hf.get("bmm", 0) + sum(v for k, v in hf.items() if "attention" in k)
    return hf.get("mm", 0), weight_mm, hf_act, act_mm


@unittest.skipUnless(_family("llama"), "torch + transformers needed")
class TestDenseFlops(unittest.TestCase):
    def test_smollm2_decode_exact(self):
        import torch
        from torch.utils.flop_counter import FlopCounterMode
        from transformers import AutoConfig, AutoModelForCausalLM
        from noblewoods.ir import Scenario
        from workloads.builders import build_workload
        from workloads.hf import config_from_dict

        raw = json.loads((FIX / "smollm2_135m" / "config.json").read_text())
        raw["num_hidden_layers"] = 4          # the real SmolLM2 layer, four of them (full model: see the report)
        cfg_dict = dict(raw)
        hcfg = AutoConfig.for_model(raw.pop("model_type"), **raw)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(hcfg, dtype=torch.float32, attn_implementation="sdpa").eval()
        model.requires_grad_(False)
        B, S = 2, 96
        with torch.no_grad():
            out = model(torch.randint(0, hcfg.vocab_size, (B, S - 1)), use_cache=True)
            with FlopCounterMode(display=False) as fc:
                model(torch.randint(0, hcfg.vocab_size, (B, 1)), past_key_values=out.past_key_values, use_cache=True)
        wl = build_workload(config_from_dict(cfg_dict), Scenario(phase="decode", batch=B, seq_len=S))
        self.assertEqual(sum(o.flops for o in wl.ops if o.kind == "matmul"), fc.get_total_flops())

    def test_smollm2_prefill(self):
        hf_mm, w_mm, hf_act, act = _run("smollm2_135m", {"num_hidden_layers": 4}, "prefill", 64, 2)
        self.assertEqual(w_mm, hf_mm)
        self.assertEqual(act, hf_act)


@unittest.skipUnless(_family("qwen4_moe"), "transformers with qwen4_moe needed")
class TestQwen4Flops(unittest.TestCase):
    def test_decode_beyond_indexer_budget(self):
        hf_mm, w_mm, hf_act, act = _run("qwen4_35b_a3b", Q4_SMALL, "decode", 150, 2)
        self.assertEqual(w_mm, hf_mm)
        self.assertEqual(act, hf_act)

    def test_prefill(self):
        hf_mm, w_mm, hf_act, act = _run("qwen4_35b_a3b", Q4_SMALL, "prefill", 150, 2)
        self.assertEqual(w_mm, hf_mm)
        self.assertEqual(act, hf_act)                     # dense attention + indexer + GDN chunk GEMMs


@unittest.skipUnless(_family("inkling2_loop"), "transformers with inkling2_loop needed")
class TestInklingFlops(unittest.TestCase):
    def test_decode(self):
        hf_mm, w_mm, hf_act, act = _run("inkling_2_mini", INK_SMALL, "decode", 80, 2)
        self.assertEqual(w_mm, hf_mm)
        self.assertEqual(act, hf_act)

    def test_prefill(self):
        hf_mm, w_mm, hf_act, act = _run("inkling_2_mini", INK_SMALL, "prefill", 80, 2)
        self.assertEqual(w_mm, hf_mm)
        self.assertEqual(act, hf_act)


if __name__ == "__main__":
    unittest.main()
