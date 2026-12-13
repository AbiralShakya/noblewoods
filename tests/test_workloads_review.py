"""Regression tests for the independent review of the workloads layer (items A1-A6, B1, B2, B4, C, D)."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np

from noblewoods.ir import Parallelism, Scenario
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config

FIX = Path(__file__).resolve().parent / "fixtures" / "hf_configs"
HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_HF = HAVE_TORCH and importlib.util.find_spec("transformers") is not None
OPTS = BuildOptions(gdn_chunk_size=64, muon_ns_iterations=5)
_CFG = {}


def cfg(slug):
    if slug not in _CFG:
        _CFG[slug] = load_config(str(FIX / slug))
    return _CFG[slug]


def expert_slices(wl):
    per = {}
    for o in wl.ops:
        if o.kind == "gather" and o.name.endswith("experts.select"):
            per[o.layer] = per.get(o.layer, 0.0) + o.gather_rows
    return per


class TestA1MicrobatchedExperts(unittest.TestCase):
    """Unique experts are counted per microbatch (its own tokens), and fetched once per microbatch."""

    def test_decode_one_token_per_microbatch(self):
        wl = build_workload(cfg("qwen4_35b_a3b"), Scenario(phase="decode", batch=8, seq_len=4096,
                                                           parallelism=Parallelism(microbatches=8)), OPTS)
        self.assertAlmostEqual(expert_slices(wl)[0], 8 * 8, places=9)        # 8 experts x 8 microbatches

    def test_pipeline_stage(self):
        wl = build_workload(cfg("qwen4_35b_a3b"), Scenario(phase="decode", batch=32, seq_len=4096,
                                                           parallelism=Parallelism(pp=4, microbatches=4)), OPTS)
        per_mb = 256 * (1 - (1 - 8 / 256) ** 8)                                # 8 tokens per microbatch
        layers = expert_slices(wl)
        self.assertEqual(len(layers), 10)
        for v in layers.values():
            self.assertAlmostEqual(v, 4 * per_mb, places=6)

    def test_expert_gradients_follow_fetched_slices(self):
        sc = lambda mb: Scenario(phase="train", batch=8, seq_len=4, optimizer="adamw",
                                 parallelism=Parallelism(microbatches=mb))
        for mb in (1, 4):
            wl = build_workload(cfg("qwen4_35b_a3b"), sc(mb), OPTS)
            fetched = expert_slices(wl)[0]
            bank = wl.tensors()["L0.moe.experts.down"]
            grad = wl.tensors()["L0.moe.experts.down.grad"]
            wrote = sum(a.write_bytes for o in wl.ops if o.name.startswith("L0.experts.down") and o.name.endswith("bwd_dw")
                        for a in o.accesses if a.tensor.name == grad.name)
            self.assertAlmostEqual(wrote, grad.bytes * fetched / 256, delta=1e-6 * grad.bytes)
            self.assertLessEqual(fetched, 256 * mb)
            self.assertGreater(bank.bytes, 0)


class TestA5TrainingKeepsWholeSequence(unittest.TestCase):
    def test_sliding_layers_save_all_keys_for_backward(self):
        wl = build_workload(cfg("inkling_2_mini"), Scenario(phase="train", batch=1, seq_len=2048, optimizer="adamw"), OPTS)
        per_token = 2 * 8 * 128 * 2                                            # K and V, 8 heads x 128, bf16
        self.assertEqual(wl.tensors()["L0.kv"].bytes, 2048 * per_token)       # layer 0 is a 1024-window layer
        dec = build_workload(cfg("inkling_2_mini"), Scenario(phase="decode", batch=1, seq_len=2048), OPTS)
        self.assertEqual(dec.tensors()["L0.kv"].bytes, 1024 * per_token)      # inference keeps the window


class TestA6RoundToNearestEven(unittest.TestCase):
    def test_e4m3_tie(self):
        from workloads.weight_stats import _quantize_fp8_e4m3_positive
        self.assertEqual(float(_quantize_fp8_e4m3_positive(np.array([1.1875]))[1][0]), 1.25)
        self.assertEqual(float(_quantize_fp8_e4m3_positive(np.array([2.0 ** -10]))[1][0]), 0.0)   # tie with 0
        self.assertEqual(float(_quantize_fp8_e4m3_positive(np.array([500.0]))[1][0]), 448.0)      # satfinite

    def test_e2m1_ties(self):
        from workloads.weight_stats import nvfp4_dequantize, nvfp4_quantize
        ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -2.5])
        enc = nvfp4_quantize(np.concatenate([ties, [6.0] * 8]), global_scale=False)          # block scale 1
        np.testing.assert_array_equal(nvfp4_dequantize(enc)[:8], [0, 1, 1, 2, 2, 4, 4, -2])

    @unittest.skipUnless(HAVE_TORCH, "torch.float8_e4m3fn reference")
    def test_mxfp8_matches_torch_on_bf16_inputs(self):
        import torch
        from workloads.weight_stats import mxfp8_quantize
        g = torch.Generator().manual_seed(0)
        w = (torch.randn(32 * 2048, generator=g) * 0.02).to(torch.bfloat16)
        x = w.to(torch.float64).numpy()
        codes, e = mxfp8_quantize(x)
        scaled = torch.tensor(x.reshape(-1, 32) / (2.0 ** e)[:, None], dtype=torch.float32).clamp(-448, 448)
        ref = scaled.reshape(-1).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        same = (codes == ref) | (((codes & 0x7F) == 0) & ((ref & 0x7F) == 0))     # +0 and -0
        self.assertEqual(int((~same).sum()), 0)


@unittest.skipUnless(HAVE_HF, "torch and transformers needed")
class TestA2toA4TorchExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        raw = json.loads((FIX / "smollm2_135m" / "config.json").read_text())
        raw["num_hidden_layers"] = 2
        hcfg = AutoConfig.for_model(raw.pop("model_type"), **raw)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(hcfg, dtype=torch.float32, attn_implementation="sdpa").eval()
        model.requires_grad_(False)
        cls.B, cls.T = 2, 32
        ids = torch.randint(0, hcfg.vocab_size, (cls.B, cls.T))
        cls.ep = torch.export.export(model, (ids,), kwargs={"use_cache": False}, strict=False)

    def test_a2_materialized_masks(self):
        from workloads.adapters import from_torch_export
        sc = Scenario(phase="prefill", batch=self.B, seq_len=self.T)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            full = from_torch_export(self.ep, sc)
        self.assertTrue(any("mask" in str(x.message) for x in w))
        self.assertEqual([m["counted_as"] for m in full.meta["attention_masks"]], ["full", "full"])
        mask_reads = [a.read_bytes for o in full.ops if o.name.endswith(".qk") for a in o.accesses
                      if a.tensor.name not in (o.name.replace(".qk", ".scores"),) and a.tensor.fmt == "int8"]
        self.assertTrue(mask_reads and all(r > 0 for r in mask_reads))          # the bool masks are read
        causal = from_torch_export(self.ep, sc, explicit_masks="causal")
        att = lambda wl: sum(o.flops for o in wl.ops if o.kind == "matmul" and o.fusion_group)
        self.assertAlmostEqual(att(causal) / att(full), (self.T + 1) / (2 * self.T), places=12)

    def test_a4_scenario_must_match_traced_shapes(self):
        from workloads.adapters import from_torch_export
        for bad in (Scenario(phase="prefill", batch=self.B, seq_len=2 * self.T),
                    Scenario(phase="prefill", batch=2 * self.B, seq_len=self.T),
                    Scenario(phase="decode", batch=self.B, seq_len=self.T)):
            with self.assertRaises(ValueError):
                from_torch_export(self.ep, bad)

    def test_a3_collectives_follow_nccl_sizes(self):
        import torch
        from workloads.adapters import from_torch_export

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(8, 8, bias=False)

            def forward(self, x):
                y = self.lin(x)
                g = torch.ops._c10d_functional.wait_tensor(torch.ops._c10d_functional.all_gather_into_tensor(y, 4, "tp"))
                r = torch.ops._c10d_functional.wait_tensor(torch.ops._c10d_functional.all_reduce(y, "sum", "tp"))
                return g, r

        ep = torch.export.export(M(), (torch.randn(2, 3, 8),), strict=False)
        sc = Scenario(phase="prefill", batch=2, seq_len=3)
        with self.assertRaises(ValueError):                    # all_reduce carries no group size in the graph
            from_torch_export(ep, sc)
        wl = from_torch_export(ep, sc, collective_groups={"tp": ("tp", 4)})
        coll = {o.collective: o for o in wl.ops if o.kind == "collective"}
        self.assertEqual(coll["all_gather"].collective_bytes, 4 * 2 * 3 * 8 * 4)   # the gathered OUTPUT, fp32
        self.assertEqual(coll["all_reduce"].collective_bytes, 2 * 3 * 8 * 4)       # the buffer
        meta = wl.meta["collectives"][coll["all_gather"].name]
        self.assertEqual((meta["axis"], meta["group_size"]), ("tp", 4))


class TestB1FP8Checkpoints(unittest.TestCase):
    def test_modules_to_not_convert(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            c = load_config(str(FIX / "qwen4_35b_a3b_fp8"))
        self.assertEqual(c.provenance["unrecognized_fields"], [])
        self.assertEqual(c.weight_format("experts", 0, "moe.experts.gate_up"), "fp8_e4m3")
        for comp, layer, key in (("attn", 3, "attn.q_proj"), ("linear_attn", 0, "gdn.in_proj_qkv"),
                                 ("router", 5, "moe.router"), ("shared_expert", 5, "moe.shared.gate_up"),
                                 ("hc", 7, "attn_hc.mix_down"), ("hc", None, "final_hc.mix_up"),
                                 ("ple_proj", 1, "ple.key_proj"), ("lm_head", None, "lm_head"),
                                 ("embed_tokens", None, "embed_tokens")):
            self.assertEqual(c.weight_format(comp, layer, key), "bf16", key)
        wl = build_workload(c, Scenario(phase="decode", batch=1, seq_len=4096), OPTS)
        self.assertEqual(wl.tensors()["L0.moe.experts.down"].fmt, "fp8_e4m3")
        self.assertEqual(wl.tensors()["L3.attn.q_proj"].fmt, "bf16")


class TestB2B4Provenance(unittest.TestCase):
    def test_assumptions_list_backward_factor_and_options(self):
        wl = build_workload(cfg("smollm2_135m"), Scenario(phase="train", batch=1, seq_len=64, optimizer="adamw"), OPTS)
        text = " ".join(wl.meta["assumptions"])
        self.assertIn("vector operations without an explicit derivative", text)
        self.assertIn("gdn_chunk_size=64", text)

    def test_revision_recorded_and_required(self):
        import workloads.weight_stats as ws
        with tempfile.TemporaryDirectory() as d:
            for sha in ("a" * 40, "b" * 40):
                snap = Path(d) / "models--Qwen--Qwen3-0.6B" / "snapshots" / sha
                snap.mkdir(parents=True)
                (snap / "model.safetensors").write_bytes(b"")
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": d, "HF_HOME": d}), \
                    mock.patch.object(ws.Path, "home", return_value=Path(d)):
                with self.assertRaises(ValueError):
                    ws._find_hf_safetensors("Qwen3-0.6B", "x")
                _, label = ws._find_hf_safetensors("Qwen3-0.6B", "x", revision="bbbb")
                self.assertEqual(label, "Qwen3-0.6B@" + "b" * 12)

    def test_unreachable_hub_is_recorded_not_swallowed(self):
        import urllib.error
        from workloads import hf
        self.assertTrue(hf._network_failure(urllib.error.URLError("down")))
        self.assertFalse(hf._network_failure(ValueError("bug")))
        self.assertFalse(hf._network_failure(urllib.error.HTTPError("u", 404, "not found", {}, None)))


class TestCContracts(unittest.TestCase):
    def test_phase_train_and_system_tokens(self):
        tr = build_workload(cfg("smollm2_135m"), Scenario(phase="train", batch=4, seq_len=64, optimizer="adamw",
                                                          parallelism=Parallelism(dp=2)), OPTS)
        self.assertEqual(tr.phase, "train")
        self.assertEqual(tr.tokens_per_step, 4 * 64)                           # all dp replicas
        self.assertEqual(tr.batch, 2)                                          # this chip's sequences

    def test_c3_expert_gemm_shapes_carry_the_flops(self):
        wl = build_workload(cfg("qwen4_35b_a3b"), Scenario(phase="decode", batch=8, seq_len=4096), OPTS)
        ex = [o for o in wl.ops if o.kind == "matmul" and ".experts." in o.name]
        for o in ex:
            self.assertEqual(2 * o.m * o.n * o.k * o.count, o.flops, o.name)
        rows = sum(o.m * o.count for o in ex if o.name.startswith("L0.experts.gate_up"))
        self.assertEqual(rows, 8 * 8)                                          # every (token, expert) row

    def test_c4_vocab_parallel_backward(self):
        tr = build_workload(cfg("qwen4_35b_a3b"), Scenario(phase="train", batch=2, seq_len=64, optimizer="adamw",
                                                           parallelism=Parallelism(tp=2)), OPTS)
        names = {o.name for o in tr.ops if o.kind == "collective"}
        self.assertNotIn("embed.tp_allreduce.bwd", names)
        self.assertNotIn("L1.ple.tp_allreduce.bwd", names)
        self.assertIn("lm_head.tp_allreduce.bwd", names)


class TestDItems(unittest.TestCase):
    def test_inkling_state_precision_names_fp32_conv_states(self):
        wl = build_workload(cfg("inkling_2_mini"), Scenario(phase="decode", batch=1, seq_len=64), OPTS)
        st = wl.meta["precision"]["state"]
        self.assertEqual(st["value"], "fp32")
        self.assertIn("conv", st["source"])

    def test_muon_newton_schulz_uses_the_compute_format(self):
        from noblewoods.ir import Precision
        wl = build_workload(cfg("smollm2_135m"), Scenario(phase="train", batch=1, seq_len=32, optimizer="muon",
                                                          precision=Precision(compute="fp16")), OPTS)
        ns = [o for o in wl.ops if ".ns_" in o.name]
        self.assertTrue(ns and all(o.compute_fmt == "fp16" for o in ns))


if __name__ == "__main__":
    unittest.main()
