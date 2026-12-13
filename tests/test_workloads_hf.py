"""workloads.hf: real config.json files -> ModelConfig, checked against checkpoint headers (offline)."""

from io import BytesIO
import json
from pathlib import Path
import unittest
import warnings
from unittest.mock import patch

from workloads.hf import (
    LinearAttentionSpec,
    UnknownConfigFieldError,
    UnknownConfigFieldWarning,
    _HubRedirect,
    _hub_fetch,
    _resolve_revision,
    config_from_dict,
    load_config,
)

FIX = Path(__file__).resolve().parent / "fixtures" / "hf_configs"
MODELS = ("smollm2_135m", "qwen3_0p6b", "qwen3_8b", "qwen4_35b_a3b", "inkling_2_mini")


def _totals(slug):
    return json.loads((FIX / slug / "checkpoint_totals.json").read_text())


def _raw(slug):
    return json.loads((FIX / slug / "config.json").read_text())


class TestLoadConfig(unittest.TestCase):
    def test_hub_https_uses_token_and_quotes_revision(self):
        sha = "a" * 40
        requests = []

        def get(request, timeout):
            requests.append(request)
            result = {"sha": sha} if "/revision/" in request.full_url else {"model_type": "llama"}
            return BytesIO(json.dumps(result).encode())

        with self.subTest("cached file"), patch.dict("os.environ", {"HF_TOKEN": "example-token",
                                                                   "HF_HUB_DISABLE_IMPLICIT_TOKEN": "0"}):
            from tempfile import TemporaryDirectory

            with TemporaryDirectory() as directory, patch.dict("os.environ", {"NOBLEWOODS_HF_CACHE": directory,
                                                                                  "HF_HUB_OFFLINE": "0"}):
                with patch("workloads.hf._HUB_OPENER.open", side_effect=get):
                    self.assertEqual(_resolve_revision("org/model", "refs/test"), (sha, None))
                    fetched = _hub_fetch("org/model", "config.json", sha)
                    self.assertEqual(json.loads(fetched.read_text()), {"model_type": "llama"})
                    self.assertEqual(_hub_fetch("org/model", "config.json", sha), fetched)

        self.assertEqual(len(requests), 2)
        self.assertTrue(requests[0].full_url.endswith("/refs%2Ftest"))
        for request in requests:
            self.assertEqual(request.get_header("Authorization"), "Bearer example-token")
            self.assertNotIn("Authorization", request.headers)
        redirect = _HubRedirect()
        internal = redirect.redirect_request(requests[1], None, 302, "Found", {},
                                             "https://huggingface.co/api/resolve-cache/example")
        external = redirect.redirect_request(requests[1], None, 302, "Found", {},
                                             "https://example.net/download")
        self.assertEqual(internal.get_header("Authorization"), "Bearer example-token")
        self.assertIsNone(external.get_header("Authorization"))

    def test_provenance_and_no_unknown_fields(self):
        for slug in MODELS:
            with warnings.catch_warnings():
                warnings.simplefilter("error", UnknownConfigFieldWarning)
                cfg = load_config(str(FIX / slug))
            src = json.loads((FIX / slug / "_source.json").read_text())
            self.assertEqual(cfg.provenance["repo_id"], src["repo_id"])
            self.assertEqual(cfg.provenance["revision"], src["revision"])
            self.assertEqual(cfg.provenance["unrecognized_fields"], [])
            self.assertEqual(len(cfg.provenance["config_sha256"]), 64)

    def test_param_count_matches_checkpoint(self):
        """Text decoder exactly, and text + MTP + vision against the whole index, within 1%."""
        for slug in MODELS:
            cfg = load_config(str(FIX / slug))
            tot = _totals(slug)
            dup = sum(d["params"] for d in tot.get("tied_duplicates", []))
            text_ckpt = tot["groups"]["text"]["params"] - dup
            self.assertLess(abs(cfg.text_params() - text_ckpt) / text_ckpt, 0.01, slug)
            self.assertEqual(cfg.text_params(), text_ckpt, slug)          # in fact exact
            self.assertLess(abs(cfg.total_params() - tot["unique_params"]) / tot["unique_params"], 0.01, slug)
            for g, attr in (("mtp", "mtp_params"), ("vision", "vision_params")):
                if g in tot["groups"]:
                    self.assertEqual(getattr(cfg, attr), tot["groups"][g]["params"], (slug, g))

    def test_tied_duplicate_is_documented(self):
        tot = _totals("qwen3_0p6b")
        self.assertTrue(_raw("qwen3_0p6b")["tie_word_embeddings"])
        self.assertEqual(tot["tied_duplicates"][0]["stored_as"], "lm_head.weight")
        self.assertEqual(tot["tied_duplicates"][0]["params"], 151936 * 1024)

    def test_qwen4_fields(self):
        cfg = load_config(str(FIX / "qwen4_35b_a3b"))
        self.assertFalse(cfg.tie_word_embeddings)
        self.assertEqual(cfg.n_streams, 4)
        gdn = [l for l in cfg.layers if isinstance(l.mixer, LinearAttentionSpec)]
        qsa = [l for l in cfg.layers if not isinstance(l.mixer, LinearAttentionSpec)]
        self.assertEqual((len(gdn), len(qsa)), (30, 10))
        self.assertEqual(gdn[0].mixer.state_fmt, "fp32")                      # mamba_ssm_dtype
        self.assertEqual(gdn[0].mixer.state_elems_per_seq, 32 * 128 * 128)
        a = qsa[0].mixer
        self.assertEqual(a.output_gate, "fused_q")
        self.assertEqual((a.indexer.compress_ratio, a.indexer.budget_tokens), (4, 2048))
        ng = cfg.layers[1].ngram
        self.assertIsNotNone(ng)
        self.assertEqual((ng.rows_per_token, ng.row_dim), (16, 128))
        self.assertEqual(ng.table_params, 128 * 1250028 * 128)               # 128 shards x [1250028, 128]
        self.assertEqual(cfg.layers[0].mlp.n_experts, 256)
        self.assertEqual(cfg.layers[0].mlp.n_shared_experts, 1)
        self.assertEqual(cfg.mtp_layers, 1)

    def test_inkling_fields(self):
        cfg = load_config(str(FIX / "inkling_2_mini"))
        self.assertEqual(cfg.layers[0].mixer.head_dim, 128)
        self.assertEqual(cfg.layers[0].mlp.intermediate, 1152)
        self.assertEqual(len(cfg.schedule), 48)
        self.assertEqual([l.index for l in cfg.layers if l.mixer.kind == "full"], [5, 11, 17, 23])
        self.assertEqual(cfg.weight_format("experts", 0), "nvfp4")
        self.assertEqual(cfg.weight_format("experts", 19), "nvfp4")
        self.assertEqual(cfg.weight_format("experts", 20), "mxfp8")
        self.assertEqual(cfg.weight_format("attn", 3), "bf16")
        self.assertEqual(cfg.weight_format("lm_head"), "bf16")
        self.assertEqual(cfg.unpadded_vocab_size, 200058)
        self.assertEqual(cfg.layers[0].mlp.router_score, "sigmoid")
        self.assertTrue(cfg.layers[0].mlp.act_softcap)

    def test_unknown_field_warns_or_raises(self):
        raw = _raw("smollm2_135m")
        raw["some_new_knob"] = 7
        with self.assertWarns(UnknownConfigFieldWarning):
            cfg = config_from_dict(raw)
        self.assertIn("some_new_knob", cfg.provenance["unrecognized_fields"])
        with self.assertRaises(UnknownConfigFieldError):
            config_from_dict(raw, strict=True)

    def test_unsupported_settings_raise(self):
        raw = _raw("inkling_2_mini")
        raw["text_config"]["loop_config"]["is_varloop"] = True
        with self.assertRaises(NotImplementedError):
            config_from_dict(raw, quant_config=json.loads((FIX / "inkling_2_mini" / "hf_quant_config.json").read_text()))
        raw = _raw("smollm2_135m")
        raw["quantization_config"] = {"quant_method": "some_new_method"}
        with self.assertRaises(NotImplementedError):
            config_from_dict(raw)
        raw = _raw("inkling_2_mini")   # modelopt quantization without its hf_quant_config.json
        with self.assertRaises(ValueError):
            config_from_dict(raw)
        with self.assertRaises(NotImplementedError):
            config_from_dict({"model_type": "some_future_arch", "hidden_size": 8})

    def test_defaults_are_recorded(self):
        cfg = load_config(str(FIX / "inkling_2_mini"))
        self.assertIn("text_config.scoring_func", cfg.provenance["defaults_applied"])


if __name__ == "__main__":
    unittest.main()


# Checkpoint tensor name (with layer indices as ".N.") -> ModelConfig.param_breakdown() key, first match wins.
_COMPONENT_RULES = {
    "llama": [
        (r"embed_tokens", "embed_tokens"), (r"^lm_head", "lm_head"), (r"^model\.norm\.", "model_vectors"),
        (r"self_attn\.q_proj", "q_proj"), (r"self_attn\.k_proj", "k_proj"), (r"self_attn\.v_proj", "v_proj"),
        (r"self_attn\.o_proj", "o_proj"), (r"self_attn\.[qk]_norm", "attn_vectors"),
        (r"mlp\.(gate|up|down)_proj", "mlp"), (r"(input|post_attention)_layernorm", "norms"),
    ],
    "qwen4_moe": [
        (r"^lm_head", "lm_head"), (r"embed_tokens", "embed_tokens"), (r"hyper_connection", "hyper_connections"),
        (r"linear_attn\.in_proj_qkv", "in_proj_qkv"), (r"linear_attn\.in_proj_z", "in_proj_z"),
        (r"linear_attn\.in_proj_[ab]\.", "in_proj_ab"), (r"linear_attn\.out_proj", "out_proj"),
        (r"linear_attn\.(conv1d|A_log|dt_bias|norm)", "gdn_vectors"),
        (r"mlp\.experts\.", "experts"), (r"mlp\.gate\.weight", "router"), (r"mlp\.shared_expert", "shared_expert"),
        (r"ple\.ple_embedding\.ngram_embedding", "ngram_table"), (r"ple\.(key|value)_proj", "ngram_proj"),
        (r"ple\.(norm_\w+|conv1d)", "ngram_vectors"), (r"ple\.ple_embedding\.", None),          # int64 buffers
        (r"self_attn\.indexer\.index_qk_proj", "indexer_proj"), (r"self_attn\.indexer\.[qk]_layernorm", "attn_vectors"),
        (r"self_attn\.q_proj", "q_proj"), (r"self_attn\.k_proj", "k_proj"), (r"self_attn\.v_proj", "v_proj"),
        (r"self_attn\.o_proj", "o_proj"), (r"self_attn\.[qk]_norm", "attn_vectors"),
    ],
    "inkling2_loop": [
        (r"llm\.embed\.weight", "embed_tokens"), (r"llm\.unembed", "lm_head"),
        (r"llm\.(embed_norm|norm)\.weight", "model_vectors"), (r"attn_res\.output_query", "model_vectors"),
        (r"attn\.wq_du", "q_proj"), (r"attn\.wk_dv", "k_proj"), (r"attn\.wv_dv", "v_proj"), (r"attn\.wo_ud", "o_proj"),
        (r"attn\.gate_attn", "gate_proj"), (r"attn\.wr_du", "rel_proj"), (r"attn\.attn_sink_proj", "sink_proj"),
        (r"attn\.(rel_logits_proj|rel_l2_clip|q_l2_clip)", "attn_vectors"), (r"attn\.[kv]_sconv\.weight_proj", "kv_conv_proj"),
        (r"attn\.[kv]_sconv\.", "attn_vectors"), (r"(attn_norm|mlp_norm|[qkv]_input_norm)", "norms"),
        (r"(attn_sconv|mlp_sconv)", "residual_convs"), (r"mlp\.gate\.", "router"),
        (r"mlp\.experts\.\w+_(scale|amax|outer_scale_denominator)$", None),                    # quantization scales
        (r"mlp\.experts\.w(13|2)_weight$", "experts"), (r"controllers\.", "loop_message_gates"),
        (r"attn_res\.(attn|mlp)_queries", "attn_res_queries"), (r"middle_cycle_cross_pass", "loop_message_queries"),
    ],
}


class TestComponentsMatchTensorHeaders(unittest.TestCase):
    """Every text-decoder tensor in the checkpoint lands in one ModelConfig component with the same count."""

    def test_param_breakdown_per_component(self):
        import math
        import re
        for slug in MODELS:
            cfg = load_config(str(FIX / slug))
            rules = _COMPONENT_RULES["llama" if cfg.model_type in ("llama", "qwen3") else cfg.model_type]
            dup = {d["stored_as"] for d in _totals(slug).get("tied_duplicates", [])}
            got, unmapped = {}, []
            for e in json.loads((FIX / slug / "tensor_patterns.json").read_text()):
                if e["group"] != "text" or e["pattern"] in dup:
                    continue
                key = next((k for pat, k in rules if re.search(pat, e["pattern"])), "unmapped")
                if key == "unmapped":
                    unmapped.append(e["pattern"])
                    continue
                if key is None:
                    self.assertIn(e["kind"], ("scale", "int_buffer"), e["pattern"])
                    continue
                n = math.prod(e["shape"]) * e["count"] * (2 if e["kind"] == "packed_fp4_x2" else 1)
                got[key] = got.get(key, 0) + n
            self.assertEqual(unmapped, [], slug)
            self.assertEqual(got, cfg.param_breakdown(), slug)
