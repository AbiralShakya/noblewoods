"""workloads.builders: per-chip Workloads from real configs (offline, numpy only)."""

import json
from pathlib import Path
import unittest

from vlsr.ir import Parallelism, Precision, Scenario
from workloads.builders import (
    BuildOptions,
    build_workload,
    expected_unique_experts,
    workload_param_count,
)
from workloads.hf import load_config

FIX = Path(__file__).resolve().parent / "fixtures" / "hf_configs"
_CFG = {}
# Kernel / optimizer choices the builder requires as inputs (values used by the reference implementations).
OPTS = BuildOptions(gdn_chunk_size=64, muon_ns_iterations=5)


def cfg(slug):
    if slug not in _CFG:
        _CFG[slug] = load_config(str(FIX / slug))
    return _CFG[slug]


def decode(slug, B=1, S=4096, **kw):
    return build_workload(cfg(slug), Scenario(phase="decode", batch=B, seq_len=S, **kw))


def acc_bytes(wl, pred, kind="rw"):
    tot = 0.0
    for op in wl.ops:
        for a in op.accesses:
            if pred(a.tensor):
                tot += (a.read_bytes if "r" in kind else 0.0) + (a.write_bytes if "w" in kind else 0.0)
    return tot


class TestParamsAndBytes(unittest.TestCase):
    def test_builder_param_count_matches_checkpoint(self):
        for slug in ("smollm2_135m", "qwen3_0p6b", "qwen4_35b_a3b", "inkling_2_mini"):
            tot = json.loads((FIX / slug / "checkpoint_totals.json").read_text())
            dup = sum(d["params"] for d in tot.get("tied_duplicates", []))
            ckpt = tot["groups"]["text"]["params"] - dup
            wl = decode(slug)
            n = workload_param_count(wl)
            self.assertLess(abs(n - ckpt) / ckpt, 0.01, slug)
            self.assertEqual(n, ckpt, slug)

    def test_weight_bytes_at_checkpoint_formats_match_checkpoint_bytes(self):
        """Stored bytes incl. NVFP4/MXFP8 block scales; Inkling's LM head drops padded vocab rows on load."""
        for slug in ("qwen4_35b_a3b", "inkling_2_mini"):
            tot = json.loads((FIX / slug / "checkpoint_totals.json").read_text())["groups"]["text"]
            wl = decode(slug, precision=Precision(weights="checkpoint"))
            wb = sum(t.bytes for t in wl.tensors().values() if t.cls in ("weight", "embedding_table") and not t.transient)
            self.assertLess(abs(wb - tot["bytes"]) / tot["bytes"], 0.01, slug)

    def test_tensor_specs_consistent(self):
        for slug in ("qwen4_35b_a3b", "inkling_2_mini"):
            for ph in ("decode", "prefill"):
                wl = build_workload(cfg(slug), Scenario(phase=ph, batch=2, seq_len=512), OPTS)
                wl.tensors()                     # raises on conflicting declarations
                for op in wl.ops:
                    self.assertGreaterEqual(op.flops, 0.0)
                    if op.kind == "gather":
                        self.assertGreater(op.gather_rows, 0.0, op.name)
                    if op.kind == "matmul":
                        self.assertTrue(op.m > 0 and op.n > 0 and op.k > 0, op.name)
                    if op.kind == "vector" and op.flops:
                        self.assertTrue(op.vector_ops, op.name)


class TestDecodeTerms(unittest.TestCase):
    def test_dense_kv_read_grows_with_context(self):
        c = cfg("smollm2_135m")
        a = c.layers[0].mixer
        for S in (1024, 8192):
            wl = decode("smollm2_135m", B=2, S=S)
            kv_r = acc_bytes(wl, lambda t: t.cls == "kv_cache", "r")
            expect = 2 * S * 2 * a.n_kv_heads * a.head_dim * 2 * c.num_layers     # B, K+V, bf16
            self.assertAlmostEqual(kv_r, expect, delta=1e-6 * expect)
            kv_w = acc_bytes(wl, lambda t: t.cls == "kv_cache", "w")
            self.assertAlmostEqual(kv_w, 2 * 2 * a.n_kv_heads * a.head_dim * 2 * c.num_layers, delta=1)

    def test_qwen4_sparse_attention_and_indexer(self):
        w4, w128 = decode("qwen4_35b_a3b", S=4096), decode("qwen4_35b_a3b", S=131072)
        # resident KV grows with S (full K/V must be stored)
        r4 = sum(t.bytes for t in w4.tensors().values() if t.cls == "kv_cache")
        r128 = sum(t.bytes for t in w128.tensors().values() if t.cls == "kv_cache")
        self.assertAlmostEqual(r128 / r4, 32.0, delta=0.01)
        # the indexer scans every compressed key: S/4 x 128 x bf16 x 10 layers
        ix = lambda wl: acc_bytes(wl, lambda t: t.name.endswith(".index_k"), "r")
        self.assertAlmostEqual(ix(w128), 131072 / 4 * 128 * 2 * 10, delta=1)
        # attention reads only the selected 2048 tokens of K/V (budget 512 groups of 4)
        sel = sum(o.gather_rows for o in w128.ops if o.name.endswith("kv_select"))
        self.assertEqual(sel, 10 * 2048)

    def test_deltanet_state_fp32_read_and_written(self):
        wl = decode("qwen4_35b_a3b", B=3)
        st = acc_bytes(wl, lambda t: t.name.endswith(".gdn_state"))
        self.assertEqual(st, 30 * 2 * 3 * 32 * 128 * 128 * 4)                # read+write, FP32, per sequence
        self.assertEqual(acc_bytes(decode("qwen4_35b_a3b", B=3, S=65536), lambda t: t.name.endswith(".gdn_state")), st)

    def test_untied_lm_head_and_tied_embedding(self):
        q = decode("qwen4_35b_a3b")
        head = [o for o in q.ops if o.name == "lm_head"][0]
        self.assertEqual([a.tensor.name for a in head.accesses if a.tensor.cls == "weight"], ["lm_head"])
        self.assertEqual(head.n, 248320)
        s = decode("smollm2_135m")
        head = [o for o in s.ops if o.name == "lm_head"][0]
        self.assertEqual([a.tensor.name for a in head.accesses if a.tensor.cls != "activation"], ["embed_tokens"])
        ink = decode("inkling_2_mini")
        self.assertEqual([o for o in ink.ops if o.name == "lm_head"][0].n, 200058)  # unpadded rows

    def test_embedding_and_ngram_gathers(self):
        wl = decode("qwen4_35b_a3b", B=4, precision=Precision(weights="checkpoint"))
        g = {o.name: o for o in wl.ops if o.kind == "gather"}
        self.assertEqual(g["embed"].gather_rows, 4)
        self.assertEqual(g["embed"].gather_row_bytes, 2048 * 2)
        ple = g["L1.ple.gather"]
        self.assertEqual((ple.gather_rows, ple.gather_row_bytes), (4 * 16, 128 * 2))
        table = wl.tensors()["L1.ple.table"]
        self.assertEqual(table.cls, "embedding_table")
        self.assertEqual(table.bytes, 128 * 1250028 * 128 * 2)              # params x bytes/param

    def test_quantized_embedding_converts_only_when_the_format_changes(self):
        for activation_fmt in ("int8", "bf16"):
            with self.subTest(activation_fmt=activation_fmt):
                precision = Precision(weights="int8", activations=activation_fmt)
                workload = decode("smollm2_135m", precision=precision)
                embed = next(op for op in workload.ops if op.name == "embed")
                convert = next((op for op in workload.ops if op.name == "embed.convert"), None)
                self.assertEqual(embed.vector_ops, {})
                self.assertEqual(embed.vector_conversions, ())
                if activation_fmt == "int8":
                    self.assertIsNone(convert)
                else:
                    elements = cfg("smollm2_135m").hidden_size
                    self.assertEqual(convert.vector_ops, {"convert": elements})
                    self.assertEqual(convert.vector_conversions, (("int8", "bf16", elements, True),))
                    gathered = embed.accesses[-1]
                    source, output = convert.accesses
                    self.assertIs(source.tensor, gathered.tensor)
                    self.assertEqual((gathered.write_bytes, source.read_bytes, output.write_bytes),
                                     (elements, elements, 2 * elements))

    def test_output_gates_and_hyper_connections(self):
        q = decode("qwen4_35b_a3b")
        qp = [o for o in q.ops if o.name == "L3.q_proj"][0]
        self.assertEqual(qp.n, 2 * 16 * 256)                                  # query | sigmoid gate
        self.assertTrue(any(o.name == "L3.out_gate" for o in q.ops))
        self.assertEqual(q.tensors()["buf.residual"].bytes, 4 * 2048 * 2)    # 4 residual streams
        self.assertTrue(any(o.name == "L3.attn_hc.mix_down" for o in q.ops))
        ink = decode("inkling_2_mini")
        self.assertTrue(any(o.name.endswith("gate_proj") and o.n == 24 * 128 for o in ink.ops))

    def test_moe_unique_experts_counts_tokens(self):
        self.assertEqual(expected_unique_experts(256, 8, 1), 8.0)
        wl = decode("qwen4_35b_a3b", B=4)
        u = wl.meta["unique_experts"]["L0"]
        self.assertAlmostEqual(u, 256 * (1 - (1 - 8 / 256) ** 4), places=9)
        pre = build_workload(cfg("qwen4_35b_a3b"), Scenario(phase="prefill", batch=1, seq_len=1024), OPTS)
        self.assertGreater(pre.meta["unique_experts"]["L0"], 255.99)          # 1024 tokens, not 1 sequence
        sel = [o for o in wl.ops if o.name == "L0.experts.select"][0]
        bank = wl.tensors()["L0.moe.experts.gate_up"].bytes + wl.tensors()["L0.moe.experts.down"].bytes
        self.assertAlmostEqual(sum(a.read_bytes for a in sel.accesses), u * bank / 256, delta=1)

    def test_measured_routing_is_a_parameter(self):
        k = 8
        skewed = [0.5] * 8 + [4.0 / 248] * 248                     # sums to 8; 8 hot experts
        self.assertAlmostEqual(sum(skewed), k)
        opts = BuildOptions(expert_probs={i: skewed for i in range(40)})
        a = build_workload(cfg("qwen4_35b_a3b"), Scenario(phase="decode", batch=8, seq_len=1024))
        b = build_workload(cfg("qwen4_35b_a3b"), Scenario(phase="decode", batch=8, seq_len=1024), opts)
        self.assertLess(b.meta["unique_experts"]["L0"], a.meta["unique_experts"]["L0"])
        with self.assertRaises(ValueError):
            build_workload(cfg("qwen4_35b_a3b"), Scenario(phase="decode", batch=8, seq_len=1024),
                           BuildOptions(expert_probs={0: [1.0] * 256}))

    def test_inkling_loop_rereads_shared_weights(self):
        wl = decode("inkling_2_mini")
        reads = [o for o in wl.ops if any(a.tensor.name == "L6.attn.q_proj" for a in o.accesses)]
        self.assertEqual(len(reads), 3)                                       # 3 passes, one tensor
        kv = [t for t in wl.tensors().values() if t.cls == "kv_cache"]
        self.assertEqual(len(kv), 48)                                         # one cache per layer application


class TestPrefill(unittest.TestCase):
    def test_causal_attention_flops_and_last_token_logits(self):
        c = cfg("smollm2_135m")
        S, B = 512, 2
        wl = build_workload(c, Scenario(phase="prefill", batch=B, seq_len=S))
        a = c.layers[0].mixer
        qk = sum(o.flops for o in wl.ops if o.name.endswith(".qk"))
        self.assertEqual(qk, c.num_layers * 2 * B * a.n_heads * a.head_dim * S * (S + 1) / 2)
        dense = build_workload(c, Scenario(phase="prefill", batch=B, seq_len=S), BuildOptions(attention_impl="dense_masked"))
        self.assertEqual(sum(o.flops for o in dense.ops if o.name.endswith(".qk")),
                         c.num_layers * 2 * B * a.n_heads * a.head_dim * S * S)
        head = [o for o in wl.ops if o.name == "lm_head"][0]
        self.assertEqual(head.m, B)
        kv_w = acc_bytes(wl, lambda t: t.cls == "kv_cache", "w")
        self.assertEqual(kv_w, B * S * 2 * a.n_kv_heads * a.head_dim * 2 * c.num_layers)


class TestParallelism(unittest.TestCase):
    def test_tp_shards_and_allreduces(self):
        one = decode("qwen3_0p6b", B=2)
        two = decode("qwen3_0p6b", B=2, parallelism=Parallelism(tp=2))
        w = lambda wl: sum(t.bytes for t in wl.tensors().values() if t.cls in ("weight",) and not t.transient)
        self.assertLess(abs(w(two) / w(one) - 0.5), 0.01)
        ar = [o for o in two.ops if o.collective == "all_reduce" and o.name.endswith("attn.tp_allreduce")]
        self.assertEqual(len(ar), 28)
        self.assertEqual(ar[0].collective_bytes, 2 * 1024 * 2)               # nccl-tests size: the buffer
        self.assertEqual(two.meta["collectives"][ar[0].name]["axis"], "tp")

    def test_ep_shards_experts_with_all_to_all(self):
        # TP=8 attention and EP=8 experts on the same 8 devices
        wl = decode("qwen4_35b_a3b", B=8, parallelism=Parallelism(tp=8, ep=8))
        self.assertEqual(wl.tensors()["L0.moe.experts.down"].bytes, 32 * 2048 * 512 * 2)   # whole experts
        a2a = [o for o in wl.ops if o.collective == "all_to_all"]
        self.assertEqual(len(a2a), 80)                                         # dispatch + combine, 40 layers
        self.assertEqual(a2a[0].collective_bytes, 8 / 8 * 8 * 2048 * 2)        # send buffer: tokens/ep x k x d
        self.assertEqual(wl.batch, 8)                                          # sequences per TP group
        self.assertEqual(wl.meta["chips"], 8)
        # EP=2 inside TP=8: experts split over 2 ranks, each expert over 4 devices (expert TP)
        wl2 = decode("qwen4_35b_a3b", B=8, parallelism=Parallelism(tp=8, ep=2))
        self.assertEqual(wl2.tensors()["L0.moe.experts.down"].bytes, 128 * 2048 * 128 * 2)
        # EP spanning dp replicas: tokens of tp=2 x 2 replicas routed together
        wl3 = decode("qwen4_35b_a3b", B=8, parallelism=Parallelism(tp=2, dp=2, ep=4))
        self.assertAlmostEqual(wl3.meta["unique_experts"]["L0"], 64 * (1 - (1 - 8 / 256) ** 8), places=9)
        with self.assertRaises(ValueError):
            Parallelism(ep=8)                                                  # ep must divide tp * dp

    def test_pp_splits_layers_with_p2p(self):
        full = decode("smollm2_135m")
        s0 = build_workload(cfg("smollm2_135m"), Scenario(phase="decode", batch=1, seq_len=4096,
                                                          parallelism=Parallelism(pp=2)), pp_stage=0)
        self.assertTrue(any(o.collective == "p2p" for o in s0.ops))
        self.assertFalse(any(o.name == "lm_head" for o in s0.ops))
        self.assertEqual(len({o.layer for o in s0.ops if o.layer is not None}), 15)
        self.assertLess(workload_param_count(s0), workload_param_count(full))

    def test_dp_replicates(self):
        wl = decode("smollm2_135m", B=8, parallelism=Parallelism(dp=4))
        self.assertEqual(wl.batch, 2)
        self.assertEqual(wl.meta["replicas"], 4)


class TestTraining(unittest.TestCase):
    def _train(self, slug, opt, mb=1, B=4, S=256, **par):
        return build_workload(cfg(slug), Scenario(phase="train", batch=B, seq_len=S, optimizer=opt,
                                                  parallelism=Parallelism(microbatches=mb, **par)), OPTS)

    def test_optimizer_once_per_step(self):
        a, b = self._train("smollm2_135m", "adamw", mb=1), self._train("smollm2_135m", "adamw", mb=4)
        opt = lambda wl: [o for o in wl.ops if o.phase == "optimizer"]
        self.assertEqual(len(opt(a)), len(opt(b)))
        self.assertEqual(sum(o.read_bytes + o.write_bytes for o in opt(a)), sum(o.read_bytes + o.write_bytes for o in opt(b)))
        w = lambda wl: sum(a.read_bytes for o in wl.ops if o.phase != "optimizer" for a in o.accesses
                           if a.tensor.cls == "weight" and not a.tensor.transient)
        self.assertAlmostEqual(w(b) / w(a), 4.0, delta=0.05)                   # weights re-read per microbatch

    def test_adamw_traffic_per_param(self):
        wl = self._train("smollm2_135m", "adamw")
        n = workload_param_count(wl)
        opt = sum(o.read_bytes + o.write_bytes for o in wl.ops if o.phase == "optimizer")
        # read fp32 master + m + v + grad (16 B), write master + m + v (12 B) + bf16 weight (2 B)
        self.assertAlmostEqual(opt / n, 30.0, delta=1e-6)

    def test_muon_and_adamw_share_param_list(self):
        a, m = self._train("smollm2_135m", "adamw"), self._train("smollm2_135m", "muon")
        self.assertEqual(workload_param_count(a), workload_param_count(m))
        masters = lambda wl: sum(t.bytes for t in wl.tensors().values() if t.cls == "master_weight")
        self.assertEqual(masters(a), masters(m))
        # Newton-Schulz FLOPs on one 576x1536 gate matrix: 5 iterations x (4 m^2 n + 2 m^3), m = 576, n = 1536
        ns = sum(o.flops for o in m.ops if o.name.startswith("opt.L0.mlp.gate_up.ns_"))
        mm, nn = 576, 1536
        self.assertAlmostEqual(ns, 2 * 5 * (4 * mm * mm * nn + 2 * mm ** 3), delta=1)
        self.assertFalse(any("ns_" in o.name and ("embed" in o.name) for o in m.ops))

    def test_training_unique_experts_from_tokens(self):
        wl = self._train("qwen4_35b_a3b", "adamw", B=4, S=1024)
        self.assertGreater(wl.meta["unique_experts"]["L0"], 255.99)

    def test_backward_is_twice_forward_for_weight_gemms(self):
        wl = self._train("smollm2_135m", "adamw")
        fwd = sum(o.flops for o in wl.ops if o.phase == "train_fwd" and o.kind == "matmul"
                  and any(a.tensor.cls in ("weight", "embedding_table") for a in o.accesses))
        bwd = sum(o.flops for o in wl.ops if o.phase == "train_bwd" and o.kind == "matmul"
                  and (o.name.endswith(".bwd_dx") or o.name.endswith(".bwd_dw")))
        self.assertAlmostEqual(bwd / fwd, 2.0, delta=1e-9)

    def test_dp_gradient_sync(self):
        wl = self._train("qwen4_35b_a3b", "adamw", B=8, S=128, tp=2, dp=2, ep=2)
        names = {o.name for o in wl.ops if o.kind == "collective"}
        for kind in ("dense", "expert"):
            name = f"grad_sync.{kind}.direct.reduce_scatter.0"
            self.assertIn(name, names)
            info = wl.meta["collectives"][name]
            self.assertEqual(info["group_size"], 2)
            dense = next(o for o in wl.ops if o.name == name)
            self.assertEqual(dense.collective_bytes, info["payload_bytes"])



def test_a_recurrent_prefill_takes_the_reference_chunk_length_and_says_so():
    from dataclasses import replace

    from vlsr.run import make_scenario
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import load_config

    model = load_config(str(Path(__file__).resolve().parents[1] / "data/models/qwen3_5_2b/config.json"))
    prefill = make_scenario("prefill", 1, 256, dict.fromkeys(("weights", "activations", "compute"), "bf16"))
    default = build_workload(model, prefill, BuildOptions())
    stated = build_workload(model, prefill, replace(BuildOptions(), gdn_chunk_size=64))
    assert default.ops == stated.ops
    assert build_workload(model, prefill, replace(BuildOptions(), gdn_chunk_size=32)).ops != stated.ops
    assert sum("chunk length 64" in text for text in default.meta["assumptions"]) == 1


if __name__ == "__main__":
    unittest.main()
