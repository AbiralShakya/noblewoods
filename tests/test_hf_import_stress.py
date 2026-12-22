"""Bundled models and Hugging Face import under stress: every catalog model's parameters, cache and passes, and every way
a pasted model reference can go wrong. The Hub is a fake that answers like the real one; no test uses the network."""
import copy
import http.client
import json
import re
import threading
import time
import urllib.error
import warnings
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pytest

from vlsr import model_import, ui_compiler, ui_engine
from vlsr.ir import Parallelism, Precision, Scenario
from workloads import hf, hub
from workloads.builders import BuildOptions, build_workload, workload_param_count
from workloads.describe import uses_linear_attention

ROOT = Path(__file__).resolve().parents[1]
CATALOG = {m["id"]: m for m in json.loads((ROOT / "data/models/catalog.json").read_text())["models"]}
ORIGINAL = {"qwen3_8b", "llama3_1_70b", "qwen3_5_2b", "llama3_1_8b", "mixtral_8x7b", "llama3_2_1b", "qwen3_0p6b",
            "smollm2_135m", "qwen4_35b_a3b", "inkling_2_mini"}
NEW = {"muse_glimmer_30b", "deepseek_v4_1_flash", "deepseek_v4_pro", "nemotron_cascade3_30b_a3b", "kimi_k3_1_pro",
       "glm5_3_flash"}
CONTEXT = 4096
SHA, SHA2 = "a" * 40, "b" * 40
TOKEN = "hf_" + "StressTestTokenThatMustNeverAppear"


def raw_config(model_id):
    return json.loads((ROOT / CATALOG[model_id]["path"]).read_text())


def text_of(raw):
    return raw.get("text_config", raw)


def load(model_id):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hf.load_config(str(ROOT / CATALOG[model_id]["path"]))


def parse(raw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hf.config_from_dict(raw)


def build(cfg, phase="decode", batch=1, seq=CONTEXT, **kw):
    options = BuildOptions(gdn_chunk_size=64) if uses_linear_attention(cfg) else BuildOptions()
    return build_workload(cfg, Scenario(phase=phase, batch=batch, seq_len=seq,
                                        optimizer="adamw" if phase == "train" else None, **kw), options)


def held(workload, cls):
    return sum(t.bytes for t in workload.tensors().values() if t.cls == cls)


# ---------------------------------------------------------------------------------------------------------------------
# Every bundled model
# ---------------------------------------------------------------------------------------------------------------------

def test_catalog_keeps_the_original_models_and_features_four_new_labs():
    assert ORIGINAL | NEW == set(CATALOG)
    featured = [m for m in CATALOG.values() if m["featured"]]
    assert [m["id"] for m in featured] == ["muse_glimmer_30b", "qwen4_35b_a3b", "inkling_2_mini", "deepseek_v4_1_flash"]
    assert len({m["lab"] for m in featured}) == len({m["kind"] for m in featured}) == 4
    assert all(m["released"] >= "2026-05-01" for m in featured)
    assert all(CATALOG[m]["released"] >= "2026-05-01" for m in NEW)


@pytest.mark.parametrize("model_id", sorted(CATALOG))
def test_bundled_parameters_and_source(model_id):
    entry, cfg = CATALOG[model_id], load(model_id)
    tables = sum(layer.ngram.n_rows * layer.ngram.row_dim for layer in cfg.layers if layer.ngram is not None)
    assert entry["params_b"] == pytest.approx((cfg.text_params() - tables) / 1e9, abs=0.006)
    assert 0 < cfg.active_params() <= cfg.text_params()
    if "active_params_b" in entry:
        assert entry["active_params_b"] == pytest.approx(cfg.active_params() / 1e9, abs=0.006)
    assert entry["is_moe"] is cfg.is_moe and re.fullmatch(r"[0-9a-f]{40}", entry["revision"])
    source = json.loads((ROOT / entry["path"]).with_name("_source.json").read_text())
    assert (source["repo_id"], source["revision"]) == (entry["hf_repo"], entry["revision"])


@pytest.mark.parametrize("model_id", sorted(NEW))
def test_parameters_equal_the_checkpoint_headers(model_id):
    totals = json.loads((ROOT / CATALOG[model_id]["path"]).with_name("checkpoint_totals.json").read_text())
    assert load(model_id).text_params() == totals["groups"]["text"]["params"]


@pytest.mark.parametrize("model_id", sorted(CATALOG))
def test_forward_and_backward_passes_build(model_id):
    cfg = load(model_id)
    decode, prefill, train = build(cfg), build(cfg, "prefill"), build(cfg, "train", seq=256)
    for workload in (decode, prefill, train):
        assert workload_param_count(workload) == cfg.text_params()
        assert sum(op.flops for op in workload.ops) > 0
    # One decoded token multiplies by each active weight about once; a prompt costs far more than one token.
    flops = sum(op.flops for op in decode.ops)
    assert 0.5 * cfg.active_params() < flops < 12 * cfg.active_params()
    assert sum(op.flops for op in prefill.ops) > 100 * flops
    phases = {op.phase for op in train.ops}
    assert {"train_fwd", "train_bwd", "optimizer"} <= phases
    forward = sum(op.flops for op in train.ops if op.phase == "train_fwd")
    assert sum(op.flops for op in train.ops if op.phase == "train_bwd") > forward


@pytest.mark.parametrize("model_id", sorted(CATALOG))
def test_cache_never_exceeds_uncompressed_multi_head_attention(model_id):
    text = text_of(raw_config(model_id))
    heads = text["num_attention_heads"]
    layers = text["num_hidden_layers"]
    width = text.get("head_dim") or text["hidden_size"] // heads
    uncompressed = 2 * 2 * heads * width * layers * CONTEXT
    decode = build(load(model_id))
    cache = held(decode, "kv_cache")
    assert 0 < cache <= uncompressed
    # An attention cache grows with the context at most linearly.
    assert cache <= held(build(load(model_id), seq=2 * CONTEXT), "kv_cache") <= 2 * cache * 1.01


# ---------------------------------------------------------------------------------------------------------------------
# What makes each new architecture different, computed here from its config.json alone
# ---------------------------------------------------------------------------------------------------------------------

def bf16_cache():
    return {"precision": Precision(kv_cache="bf16")}


def test_muse_glimmer_sixteen_to_one_grouped_queries():
    text = text_of(raw_config("muse_glimmer_30b"))
    assert text["num_attention_heads"] // text["num_key_value_heads"] == 16
    full = text["layer_types"].count("full_attention")
    sliding = text["layer_types"].count("sliding_attention")
    positions = full * CONTEXT + sliding * min(CONTEXT, text["sliding_window"])
    row = 2 * 2 * text["num_key_value_heads"] * text["head_dim"]
    assert held(build(load("muse_glimmer_30b")), "kv_cache") == positions * row


def test_muse_glimmer_global_layers_have_no_rotary_embedding():
    text, cfg = text_of(raw_config("muse_glimmer_30b")), load("muse_glimmer_30b")
    for theta, layer in zip(text["layer_rope_theta"], cfg.layers):
        assert (layer.mixer.rotary_dim == 0) == (theta == 0)


@pytest.mark.parametrize("model_id,layers", [("kimi_k3_1_pro", 24), ("glm5_3_flash", 11)])
def test_latent_attention_caches_far_less_than_full_heads(model_id, layers):
    text, cfg = text_of(raw_config(model_id)), load(model_id)
    latent = [layer.mixer for layer in cfg.layers if isinstance(layer.mixer, hf.LatentAttentionSpec)]
    linear = [layer.mixer for layer in cfg.layers if isinstance(layer.mixer, hf.KimiDeltaAttentionSpec)]
    assert len(latent) == layers and len(latent) + len(linear) == text["num_hidden_layers"]
    assert all(m.latent_dim == text["kv_lora_rank"] + text["qk_rope_head_dim"] for m in latent)
    cache = held(build(cfg), "kv_cache")
    latent_bytes = 2 * CONTEXT * sum(m.latent_dim for m in latent)
    assert latent_bytes <= cache <= 1.3 * latent_bytes                  # the rest holds the sparse-attention index keys
    uncompressed = 2 * CONTEXT * sum(m.n_heads * (m.q_head_dim + m.v_head_dim) for m in latent)
    assert cache < uncompressed / 20


def test_linear_attention_and_mamba_states_do_not_grow_with_context():
    for model_id in ("kimi_k3_1_pro", "glm5_3_flash", "nemotron_cascade3_30b_a3b", "qwen4_35b_a3b"):
        cfg = load(model_id)
        short, long = build(cfg, seq=1024), build(cfg, seq=16384)
        assert held(short, "recurrent_state") == held(long, "recurrent_state") > 0, model_id
        assert held(long, "kv_cache") > held(short, "kv_cache"), model_id


def test_nemotron_is_a_mamba2_hybrid_and_not_quadratic_attention():
    text, cfg = text_of(raw_config("nemotron_cascade3_30b_a3b")), load("nemotron_cascade3_30b_a3b")
    pattern = text["hybrid_override_pattern"]
    mixers = [layer.mixer for layer in cfg.layers if layer.mixer is not None]
    mamba = [m for m in mixers if isinstance(m, hf.Mamba2Spec)]
    attention = [m for m in mixers if isinstance(m, hf.AttentionSpec)]
    assert (len(mamba), len(attention)) == (pattern.count("M"), pattern.count("*"))
    assert sum(layer.mlp is not None for layer in cfg.layers) == pattern.count("E")
    decode = build(cfg)
    assert held(decode, "kv_cache") == 4 * text["num_key_value_heads"] * text["head_dim"] * CONTEXT * len(attention)
    # Work in the state space layers is linear in the prompt: four times the tokens, four times the operations.
    def mamba_flops(seq):
        layers = {i for i, layer in enumerate(cfg.layers) if isinstance(layer.mixer, hf.Mamba2Spec)}
        return sum(op.flops for op in build(cfg, "prefill", seq=seq).ops
                   if (m := re.match(r"L(\d+)\.", op.name)) and int(m[1]) in layers)
    assert mamba_flops(4096) == pytest.approx(4 * mamba_flops(1024), rel=0.02)


def test_deepseek_v4_1_experts_and_compressed_cache():
    text, cfg = text_of(raw_config("deepseek_v4_1_flash")), load("deepseek_v4_1_flash")
    moe = [layer.mlp for layer in cfg.layers if layer.mlp.kind == "moe"]
    assert len(moe) == text["num_hidden_layers"] == 40
    assert {(m.n_experts, m.top_k, m.n_shared_experts, m.intermediate) for m in moe} == {(384, 6, 1, 2304)}
    assert all(isinstance(layer.mixer, hf.CompressedAttentionSpec) for layer in cfg.layers)
    # Layers share the compressed rows of a few source layers, so there is no cache per layer.
    assert {layer.mixer.kv_layer for layer in cfg.layers if layer.mixer.compress_ratio} == set(text["kv_source_layer_ids"])
    cache = held(build(cfg, **bf16_cache()), "kv_cache")
    one_row_per_layer = 2 * text["head_dim"] * CONTEXT * text["num_hidden_layers"]
    assert cache < one_row_per_layer / 4
    # The reference implementation stores these caches in narrower formats than bf16.
    assert held(build(cfg), "kv_cache") < cache


def test_deepseek_v4_pro_hash_routed_layers_and_native_fp4_experts():
    text, cfg = text_of(raw_config("deepseek_v4_pro")), load("deepseek_v4_pro")
    assert sum(layer.mlp.hash_rows > 0 for layer in cfg.layers) == text["num_hash_layers"]
    assert cfg.weight_format("experts") == "mxfp4" or "4" in cfg.weight_format("experts")
    assert cfg.hyper_connections.n_streams == text["hc_mult"]


def test_new_models_shard_over_a_node():
    for model_id in sorted(NEW):
        cfg = load(model_id)
        one, eight = build(cfg), build(cfg, parallelism=Parallelism(tp=8))
        assert held(eight, "weight") < 0.4 * held(one, "weight"), model_id


# Smallest configs of families that are imported and not bundled.
DEEPSEEK_V3 = dict(model_type="deepseek_v3", vocab_size=129280, hidden_size=7168, intermediate_size=18432,
                   moe_intermediate_size=2048, num_hidden_layers=61, num_attention_heads=128, num_key_value_heads=128,
                   n_shared_experts=1, n_routed_experts=256, kv_lora_rank=512, q_lora_rank=1536, qk_rope_head_dim=64,
                   v_head_dim=128, qk_nope_head_dim=128, num_experts_per_tok=8, first_k_dense_replace=3,
                   moe_layer_freq=1, hidden_act="silu", num_nextn_predict_layers=1, scoring_func="sigmoid",
                   topk_method="noaux_tc", n_group=8, topk_group=4, norm_topk_prob=True, routed_scaling_factor=2.5,
                   rms_norm_eps=1e-6, tie_word_embeddings=False, attention_bias=False, torch_dtype="bfloat16",
                   max_position_embeddings=163840)
LLAMA = dict(model_type="llama", vocab_size=32000, hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
             num_attention_heads=8, num_key_value_heads=2, hidden_act="silu", rms_norm_eps=1e-5,
             tie_word_embeddings=False, torch_dtype="bfloat16", max_position_embeddings=4096)


def test_deepseek_v3_imports_with_its_published_size():
    cfg = parse(DEEPSEEK_V3)
    assert cfg.text_params() == pytest.approx(671.03e9, rel=1e-4)
    assert held(build(cfg), "kv_cache") == 2 * CONTEXT * (512 + 64) * 61


# ---------------------------------------------------------------------------------------------------------------------
# Regressions found while bringing the new models up
# ---------------------------------------------------------------------------------------------------------------------

def run_on(model, chips, phase="decode", hardware="nvidia_b200", system=False, batch=1):
    config = {"hardware": {"extends": hardware, **({"system": {"chips": chips}} if system else {})},
              "workload": {"model": model, "phase": phase, "batch": batch, "context": CONTEXT,
                           "parallelism": {"tp": chips}}}
    resolved, _ = ui_engine.resolve(config)
    return ui_engine.run_point(ui_engine.evaluation_config(resolved, hosted=False, local_dir=None), "fast",
                               str(ui_engine.repo_root()))


@pytest.mark.parametrize("model_id,chips,phase,system", [
    ("deepseek_v4_1_flash", 8, "decode", False), ("glm5_3_flash", 8, "decode", False),
    ("nemotron_cascade3_30b_a3b", 1, "prefill", False), ("muse_glimmer_30b", 1, "decode", False),
    ("deepseek_v4_pro", 32, "decode", True), ("kimi_k3_1_pro", 32, "prefill", True)])
def test_new_models_evaluate_on_chip_node_and_rack(model_id, chips, phase, system):
    out = run_on(model_id, chips, phase, system=system)
    assert out["feasible"], out.get("refusal_reason")
    assert out["tokens_per_s"] > 0
    if model_id == "kimi_k3_1_pro":         # its residual mix is one matrix product, not one per token
        assert out["tokens_per_s"] > 2000


# ---------------------------------------------------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,repo,revision", [
    ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B", None),
    ("  Qwen/Qwen3-8B/ \n", "Qwen/Qwen3-8B", None),
    ("https://huggingface.co/Qwen/Qwen3-8B", "Qwen/Qwen3-8B", None),
    ("https://huggingface.co/Qwen/Qwen3-8B///", "Qwen/Qwen3-8B", None),
    ("HTTPS://HuggingFace.co/Qwen/Qwen3-8B?library=vllm#files", "Qwen/Qwen3-8B", None),
    ("huggingface.co/Qwen/Qwen3-8B", "Qwen/Qwen3-8B", None),
    ("https://huggingface.co/Qwen/Qwen3-8B/tree/main", "Qwen/Qwen3-8B", "main"),
    ("https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json", "Qwen/Qwen3-8B", "main"),
    (f"https://huggingface.co/Qwen/Qwen3-8B/resolve/{SHA}/config.json", "Qwen/Qwen3-8B", SHA),
    ("Qwen/Qwen3-8B@v1.0", "Qwen/Qwen3-8B", "v1.0"),
    (f"Qwen/Qwen3-8B@{SHA}", "Qwen/Qwen3-8B", SHA),
    ("Qwen/Qwen3-8B@refs/pr/3", "Qwen/Qwen3-8B", "refs/pr/3"),
])
def test_reference_forms(text, repo, revision):
    assert hub.parse_hub_reference(text) == (repo, revision)


BAD_REFERENCES = [
    "", "   ", "qwen", "a/b/c", "org/", "/repo", "org//repo", "org/re po", "org/repo@", "org/repo@../../etc",
    "../../etc/passwd", "org/..", "org/repo\x00", "org/repo\r\nHost: evil.com", "x" * 600,
    "http://huggingface.co/Qwen/Qwen3-8B", "https://evil.com/Qwen/Qwen3-8B", "https://huggingface.co.evil.com/a/b",
    "https://huggingface.co@evil.com/a/b", "https://user:pw@huggingface.co/a/b", "https://huggingface.co:8443/a/b",
    "https://evil.com/huggingface.co/a/b", "https://169.254.169.254/latest/meta-data", "http://localhost:8080/a/b",
    "https://[::1]/a/b", "//evil.com/a/b", "file:///etc/passwd", "ftp://huggingface.co/a/b", "gopher://huggingface.co/a/b",
    "https://huggingface.co/a/../../api/whoami", "https://huggingface.co/a/%2e%2e/%2e%2e/api", "https://huggingface.co/",
    "https://huggingface.co/datasets/org/repo", "https://huggingface.co/spaces/org/repo",
    "https://huggingface.co/org/repo/blob/main/model.safetensors", "https://huggingface.co/org/repo/tree/main/../..",
]


@pytest.mark.parametrize("text", BAD_REFERENCES, ids=range(len(BAD_REFERENCES)))
def test_bad_references_are_refused_without_a_request(text, monkeypatch):
    monkeypatch.setattr(hf._HUB_OPENER, "open", lambda *a, **k: pytest.fail("a refused reference reached the network"))
    with pytest.raises(model_import.ModelImportError) as refused:
        model_import.import_model(text, ui_engine.MODELS)
    assert refused.value.status in (400, 404) and not refused.value.retryable
    assert len(str(refused.value)) < 250 and "\n" not in str(refused.value)


@pytest.mark.parametrize("source", [None, 3, ["org/repo"], {"a": 1}])
def test_a_reference_must_be_text(source):
    with pytest.raises(model_import.ModelImportError) as refused:
        model_import.import_model(source, ui_engine.MODELS)
    assert refused.value.code == "invalid_reference"


def test_redirects_never_leave_public_https():
    handler = hf._HubRedirect()
    request = hf.urllib.request.Request("https://huggingface.co/a/b")
    for target in ("http://huggingface.co/a", "https://127.0.0.1/a", "https://169.254.169.254/", "https://localhost/x",
                   "https://metadata.internal/", "file:///etc/passwd"):
        with pytest.raises((urllib.error.URLError, OSError, ValueError)):
            handler.redirect_request(request, None, 302, "Found", {}, target)


# ---------------------------------------------------------------------------------------------------------------------
# A Hub that answers like the real one
# ---------------------------------------------------------------------------------------------------------------------

class Answer(BytesIO):
    def __init__(self, data, headers=None):
        super().__init__(data)
        self.headers = headers or {}


class FakeHub:
    """Repositories by name: a config (dict or raw bytes), an HTTP error ``(code, X-Error-Code)`` or an exception."""

    def __init__(self):
        self.repos, self.requests, self.tokens, self.delay = {}, [], [], 0.0
        self.lock = threading.Lock()

    def paths(self, part):
        return [url for url in self.requests if part in url]

    def __call__(self, request, timeout):
        assert timeout and timeout <= 30, "a Hub request has no strict timeout"
        url = request.full_url
        assert url.startswith("https://huggingface.co/")
        with self.lock:
            self.requests.append(url)
            self.tokens.append(request.get_header("Authorization") or request.unredirected_hdrs.get("Authorization"))
        time.sleep(self.delay)
        path = url.removeprefix("https://huggingface.co/")
        api = re.fullmatch(r"api/models/([^/]+/[^/]+)/revision/(.+)", path)
        file = re.fullmatch(r"([^/]+/[^/]+)/resolve/([^/]+)/(.+)", path)
        repo = (api or file)[1]
        if repo not in self.repos:              # the Hub answers 401 for a repository that does not exist
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
        answer = self.repos[repo]
        if isinstance(answer, BaseException):
            raise answer
        if api:
            return Answer(json.dumps({"sha": api[2] if re.fullmatch("[0-9a-f]{40}", api[2]) else SHA}).encode())
        if file[3] != "config.json":
            raise urllib.error.HTTPError(url, 404, "Not Found", {"X-Error-Code": "EntryNotFound"}, None)
        if isinstance(answer, tuple):
            raise urllib.error.HTTPError(url, answer[0], "refused", {"X-Error-Code": answer[1]}, None)
        if isinstance(answer, Answer):
            return Answer(answer.getvalue(), answer.headers)
        return Answer(answer if isinstance(answer, bytes) else json.dumps(answer).encode())


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """No cache, no token, no earlier import, and no way to the real Hub."""
    monkeypatch.setenv("VLSR_HF_CACHE", str(tmp_path / "vlsr"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
                 "HF_HUB_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    server = FakeHub()
    server.repos["org/tiny-llama"] = LLAMA
    monkeypatch.setattr(hf._HUB_OPENER, "open", server)
    monkeypatch.setattr(model_import, "_commits", {})
    monkeypatch.setattr(model_import, "_imported", type(model_import._imported)())
    return server


def refusal(source):
    with pytest.raises(model_import.ModelImportError) as refused:
        model_import.import_model(source, ui_engine.MODELS)
    error = refused.value
    text = str(error)
    assert text and "\n" not in text and "Traceback" not in text and "/Users" not in text and "/tmp" not in text
    assert "/private" not in text and TOKEN not in text and len(text) <= 600
    return error


def test_import_pins_the_commit_and_describes_the_model(fake_hub):
    model = model_import.import_model("https://huggingface.co/org/tiny-llama/blob/main/config.json", ui_engine.MODELS)
    assert model["id"] == f"org/tiny-llama@{SHA}" and model["name"] == "tiny-llama" and model["lab"] == "org"
    assert model["imported"] and not model["is_moe"] and model["kind"] == "Dense · 4:1 GQA"
    assert model["params_b"] == pytest.approx(parse(LLAMA).text_params() / 1e9, abs=1e-4)
    assert model["id"] in {m["id"] for m in ui_engine.model_list()}


def test_revisions_are_separate_models_and_repeats_use_the_cache(fake_hub):
    first = model_import.import_model("org/tiny-llama", ui_engine.MODELS)
    count = len(fake_hub.requests)
    for text in ("org/tiny-llama", " org/tiny-llama/ ", "https://huggingface.co/org/tiny-llama", f"org/tiny-llama@{SHA}"):
        assert model_import.import_model(text, ui_engine.MODELS) == first
    assert len(fake_hub.requests) == count
    other = model_import.import_model(f"org/tiny-llama@{SHA2}", ui_engine.MODELS)
    assert other["id"].endswith(SHA2) and fake_hub.paths(f"/resolve/{SHA2}/config.json")
    assert {first["id"], other["id"]} == {m["id"] for m in model_import.imported_models()}


def test_concurrent_imports_download_once_per_model(fake_hub):
    fake_hub.delay = 0.05
    for i in range(6):
        fake_hub.repos[f"org/model-{i}"] = {**LLAMA, "num_hidden_layers": i + 1}
    asked = [f"org/model-{i % 6}" for i in range(48)]
    with ThreadPoolExecutor(24) as pool:
        models = list(pool.map(lambda text: model_import.import_model(text, ui_engine.MODELS), asked))
    sizes = {}
    for text, model in zip(asked, models):
        assert model["hf_repo"] == text
        assert sizes.setdefault(text, model["params_b"]) == model["params_b"]
    assert len(set(sizes.values())) == 6                        # no model got another one's configuration
    assert len(fake_hub.paths("/resolve/")) == 12               # config.json and hf_quant_config.json, once each


def test_a_bundled_model_needs_no_request(fake_hub):
    model = model_import.import_model("https://huggingface.co/Qwen/Qwen3-8B/tree/main", ui_engine.MODELS)
    assert model["id"] == "qwen3_8b" and fake_hub.requests == []


@pytest.mark.parametrize("answer,code,status,retryable,says", [
    ((401, "GatedRepo"), "gated", 403, False, ("gated", "Request access", "HF_TOKEN", "huggingface-cli login")),
    ((403, "GatedRepo"), "gated", 403, False, ("gated", "HF_TOKEN")),
    ((403, ""), "gated", 403, False, ("Request access",)),
    ((404, "EntryNotFound"), "not_found", 404, False, ("no config.json",)),
    ((429, ""), "unavailable", 503, True, ("limiting requests",)),
    ((500, ""), "unavailable", 503, True, ("try again",)),
    (TimeoutError("timed out"), "unavailable", 503, True, ("try again",)),
    (urllib.error.URLError(TimeoutError("timed out")), "unavailable", 503, True, ("try again",)),
    (urllib.error.URLError(OSError(8, "nodename nor servname provided")), "unavailable", 503, True, ("can't be reached",)),
    (ConnectionResetError(54, "reset"), "unavailable", 503, True, ("try again",)),
    (http.client.IncompleteRead(b"x"), "unavailable", 503, True, ("try again",)),
    (b"{not json", "invalid_config", 400, False, ("JSON",)),
    (b"<html>login</html>", "invalid_config", 400, False, ("JSON",)),
    (b"", "invalid_config", 400, False, ("JSON",)),
    (b"\xff\xfe\x00", "invalid_config", 400, False, ()),
    (b"[1, 2]", "invalid_config", 400, False, ("object",)),
    (b"null", "invalid_config", 400, False, ("object",)),
    (b"[" * 200_000, "invalid_config", 400, False, ()),
    (b" " * (hf.MAX_CONFIG_BYTES + 1), "invalid_config", 400, False, ("2 MB",)),
    (Answer(b"{}", {"Content-Length": str(50 << 30)}), "invalid_config", 400, False, ("2 MB",)),
    ({**LLAMA, "model_type": "gpt2"}, "unsupported_model", 422, False, ("'gpt2'", "supported families", "DeepSeek")),
    ({k: v for k, v in LLAMA.items() if k != "model_type"}, "invalid_config", 400, False, ("model_type",)),
], ids=range(22))
def test_failed_imports_say_what_to_do(fake_hub, answer, code, status, retryable, says):
    fake_hub.repos["org/broken"] = answer
    error = refusal("org/broken")
    assert (error.code, error.status, error.retryable) == (code, status, retryable), error
    for part in says:
        assert part in str(error)
    assert model_import.imported_models() == []
    # Nothing unusable was cached: once the repository is repaired the same reference works.
    if not isinstance(answer, dict):
        fake_hub.repos["org/broken"] = LLAMA
        if answer != (404, "EntryNotFound"):        # a commit never gains a file, so that one stays missing
            assert model_import.import_model("org/broken", ui_engine.MODELS)["name"] == "broken"


def test_a_missing_repository_asks_to_check_the_spelling(fake_hub):
    error = refusal("org/no-such-model")
    assert (error.code, error.status) == ("not_found", 404) and "check the spelling" in str(error)


def test_a_slow_answer_is_cut_off(fake_hub, monkeypatch):
    class Trickle(Answer):
        def read1(self, size=-1):
            time.sleep(0.02)
            return b" "

    original = fake_hub.__call__
    monkeypatch.setattr(hf, "_CONFIG_DEADLINE_S", 0.2)
    monkeypatch.setattr(hf._HUB_OPENER, "open",
                        lambda request, timeout: Trickle(b"") if "/resolve/" in request.full_url
                        else original(request, timeout))
    started = time.monotonic()
    error = refusal("org/tiny-llama")
    assert error.retryable and error.code == "unavailable" and time.monotonic() - started < 5


def test_switched_off_hub_makes_no_request(fake_hub, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    error = refusal("org/tiny-llama")
    assert error.code == "unavailable" and "HF_HUB_OFFLINE" in str(error) and fake_hub.requests == []


# ---- the token ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("where", ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "file"])
def test_the_token_is_sent_and_never_shown(fake_hub, monkeypatch, tmp_path, where, capfd, caplog):
    if where == "file":
        (tmp_path / "hf").mkdir()
        (tmp_path / "hf" / "token").write_text(TOKEN + "\n")
    else:
        monkeypatch.setenv(where, TOKEN)
    model = model_import.import_model("org/tiny-llama", ui_engine.MODELS)
    assert set(fake_hub.tokens) == {f"Bearer {TOKEN}"}
    fake_hub.repos["org/gated"] = (403, "GatedRepo")
    said = [json.dumps(model), str(refusal("org/gated")), str(refusal("org/missing")), caplog.text, *capfd.readouterr()]
    assert not any(TOKEN in text for text in said)
    assert not any(TOKEN.encode() in path.read_bytes() for path in (tmp_path / "vlsr").rglob("*") if path.is_file())


def test_no_token_means_no_header(fake_hub):
    model_import.import_model("org/tiny-llama", ui_engine.MODELS)
    assert set(fake_hub.tokens) == {None}


def test_a_token_with_a_line_break_is_refused_without_showing_it(fake_hub, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN + "\nX-Injected: 1")
    error = refusal("org/tiny-llama")
    assert "HF_TOKEN" in str(error) and "X-Injected" not in str(error) and fake_hub.requests == []


def test_the_token_does_not_follow_a_redirect():
    request = hf.urllib.request.Request("https://huggingface.co/a")
    request.add_unredirected_header("Authorization", f"Bearer {TOKEN}")
    onward = hf._HubRedirect().redirect_request(request, None, 302, "Found", {}, "https://cdn-lfs.huggingface.co/x")
    assert onward is not None and "Authorization" not in {**onward.headers, **onward.unredirected_hdrs}


# ---------------------------------------------------------------------------------------------------------------------
# Damaged configurations
# ---------------------------------------------------------------------------------------------------------------------

REQUIRED = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads")


@pytest.mark.parametrize("field", REQUIRED)
@pytest.mark.parametrize("value", ["missing", None, 0, -4, 2.5, "8", [], {}, True, 10 ** 30], ids=str)
def test_bad_dimensions_name_the_field(field, value):
    raw = {k: v for k, v in LLAMA.items() if k != field or value != "missing"}
    if value != "missing":
        raw[field] = value
    with pytest.raises(ValueError) as refused:
        parse(raw)
    assert field in str(refused.value)


@pytest.mark.parametrize("raw", [[], None, "x", 3])
def test_a_config_must_be_an_object(raw):
    with pytest.raises(ValueError):
        parse(raw)


def test_a_multimodal_config_uses_its_text_model():
    wrapped = parse({"model_type": "llava", "text_config": LLAMA, "vision_config": {"model_type": "clip"}})
    assert wrapped.text_params() == parse(LLAMA).text_params()
    for broken in (3, [], "x"):
        with pytest.raises((ValueError, NotImplementedError)):
            parse({"model_type": "llava", "text_config": broken})


HUGE = 10 ** 12


@pytest.mark.parametrize("model_id", sorted(CATALOG))
def test_no_damaged_field_escapes_or_hangs(model_id):
    """Every field of a real configuration, damaged in turn, parses or is refused with a ValueError, promptly."""
    raw = raw_config(model_id)
    where = ("text_config",) if "text_config" in raw else ()
    slowest = 0.0
    for key in list(text_of(raw)):
        for value in (None, -1, "x", {}, HUGE, "delete"):
            damaged = copy.deepcopy(raw)
            node = damaged[where[0]] if where else damaged
            if value == "delete":
                del node[key]
            else:
                node[key] = value
            started = time.monotonic()
            try:
                assert parse(damaged).text_params() > 0
            except (ValueError, NotImplementedError) as error:
                assert str(error).strip(), (key, value)
            slowest = max(slowest, time.monotonic() - started)
    assert slowest < 5


def test_a_local_config_is_imported_by_its_path(fake_hub, tmp_path):
    folder = tmp_path / "my-model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(LLAMA))
    for text in (str(folder / "config.json"), str(folder)):
        model = model_import.import_model(text, ui_engine.MODELS)
        assert model["name"] == "my-model" and model["params_b"] > 0
    assert fake_hub.requests == []
    assert "'..'" in str(refusal(f"{folder}/../my-model/config.json"))
    assert refusal(str(tmp_path / "absent" / "config.json")).status == 404
    (folder / "config.json").write_text("{")
    assert refusal(str(folder / "config.json")).status == 400


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------

def test_the_command_line_model_reference_reads_links_and_revisions(fake_hub):
    from vlsr.run import ModelSource

    for text in (f"org/tiny-llama@{SHA}", f"https://huggingface.co/org/tiny-llama/tree/{SHA}"):
        source = ModelSource(text)
        assert (source.ref, source.revision) == ("org/tiny-llama", SHA)
        assert source.model_config().text_params() == parse(LLAMA).text_params()
    fake_hub.repos["org/gated"] = (403, "GatedRepo")
    with pytest.raises(PermissionError, match="Request access"):
        ModelSource("org/gated").model_config()
    with pytest.raises(ValueError, match="Only https://huggingface.co"):
        ModelSource("https://evil.com/org/repo")


# ---------------------------------------------------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    running = ui_engine.Engine(workers=2)
    yield running
    running.shutdown()


def workbench(engine, tmp_path, hosted=False):
    from fastapi.testclient import TestClient

    from vlsr.ui_server import create_app

    (tmp_path / "static").mkdir(exist_ok=True)
    (tmp_path / "presets").mkdir(exist_ok=True)
    return TestClient(create_app(hosted=hosted, engine=engine, presets_dir=tmp_path / "presets",
                                 static_dir=tmp_path / "static"))


def test_import_endpoint_then_evaluate(fake_hub, engine, tmp_path):
    with workbench(engine, tmp_path) as client:
        answer = client.post("/api/import-model", json={"source": " https://huggingface.co/org/tiny-llama/tree/main "})
        assert answer.status_code == 200 and answer.json()["ok"]
        model = answer.json()["model"]["id"]
        assert model in {m["id"] for m in client.get("/api/presets").json()["models"]}
        body = client.post("/api/frontier", json={"model": model, "phase": "decode", "context": 1024, "batches": [1],
                                                  "chips": ["fabric_hbm", "nvidia_b200"]}).json()
        assert all(s["points"][0]["feasible"] and s["points"][0]["throughput_tps"] > 0 for s in body["series"])
        config = body["series"][0]["points"][0]["config_yaml"]
        checked = client.post("/api/evaluate", json={"config_yaml": config, "include_sensitivity": False}).json()
        assert checked["feasible"] and checked["headline"]["tokens_per_s"] > 0


def test_import_endpoint_errors_are_clean(fake_hub, engine, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    fake_hub.repos.update({"org/gated": (403, "GatedRepo"), "org/damaged": b"{", "org/list": b"[]",
                           "org/zero": {**LLAMA, "hidden_size": 0}, "org/gpt": {**LLAMA, "model_type": "gpt2"},
                           "org/down": TimeoutError()})
    expected = {"org/gated": (403, "gated", False), "org/missing": (404, "not_found", False),
                "org/damaged": (400, "invalid_config", False), "org/list": (400, "invalid_config", False),
                "org/zero": (400, "invalid_config", False), "org/gpt": (422, "unsupported_model", False),
                "org/down": (503, "unavailable", True), "https://evil.com/a/b": (400, "invalid_reference", False),
                "": (400, "invalid_reference", False)}
    with workbench(engine, tmp_path) as client:
        for source, (status, code, retryable) in expected.items():
            answer = client.post("/api/import-model", json={"source": source})
            body = answer.json()
            assert (answer.status_code, body["code"], body["retryable"]) == (status, code, retryable), source
            assert body["ok"] is False and body["error"]
            assert not re.search(rf"Traceback|/Users|/private|/tmp|{TOKEN}", answer.text)
        for damaged in ({}, {"source": 3}, {"source": None}, {"source": ["a/b"]}, []):
            assert client.post("/api/import-model", json=damaged).status_code in (400, 422)
        # The server still works after every failure.
        assert client.post("/api/import-model", json={"source": "org/tiny-llama"}).json()["ok"]


def test_rapid_repeated_imports(fake_hub, engine, tmp_path):
    with workbench(engine, tmp_path) as client, ThreadPoolExecutor(12) as pool:
        asked = ["org/tiny-llama", "org/missing"] * 20
        answers = list(pool.map(lambda s: client.post("/api/import-model", json={"source": s}), asked))
        assert [a.status_code for a in answers] == [200, 404] * 20
        listed = [m["id"] for m in client.get("/api/presets").json()["models"]]
    assert listed.count(f"org/tiny-llama@{SHA}") == 1
    assert len(fake_hub.paths("tiny-llama/resolve/")) == 2


def test_hosted_workbench_imports_only_bundled_models(fake_hub, engine, tmp_path):
    with workbench(engine, tmp_path, hosted=True) as client:
        known = client.post("/api/import-model", json={"source": CATALOG["muse_glimmer_30b"]["hf_repo"]})
        assert known.json()["model"]["id"] == "muse_glimmer_30b"
        other = client.post("/api/import-model", json={"source": "org/tiny-llama"})
        assert (other.status_code, other.json()["code"]) == (403, "hosted")
    assert fake_hub.requests == []


def test_a_node_runs_a_model_one_accelerator_cannot_hold(engine, tmp_path):
    with workbench(engine, tmp_path) as client:
        body = client.post("/api/frontier", json={"model": "glm5_3_flash", "phase": "decode", "context": CONTEXT,
                                                  "batches": [1], "chips": ["nvidia_b200"]}).json()
        point = body["series"][0]["points"][0]
        assert point["feasible"] and (point["chips"], point["installed_chips"]) == (2, 8)
        small = client.post("/api/frontier", json={"model": "llama3_2_1b", "phase": "decode", "context": CONTEXT,
                                                   "batches": [1], "chips": ["nvidia_b200"]}).json()
        assert small["series"][0]["points"][0]["chips"] == 1


def test_a_rack_is_offered_when_no_node_holds_the_model(engine, tmp_path):
    config = "hardware: {extends: nvidia_b200}\nworkload: {model: kimi_k3_1_pro, phase: decode, batch: 1, context: 4096}\n"
    with workbench(engine, tmp_path) as client:
        body = client.post("/api/evaluate", json={"config_yaml": config, "include_sensitivity": False,
                                                  "check_fixes": True}).json()
        assert body["feasible"] is False
        patch = next(f["patch"] for f in body["feasibility_fixes"] if "Larger system" in f["label"])
        fixed = ui_engine.with_patch(ui_engine.parse_config(config), patch)
        again = client.post("/api/evaluate", json={"config_yaml": ui_engine.dump_yaml(fixed),
                                                   "include_sensitivity": False}).json()
        assert again["feasible"] and again["headline"]["tokens_per_s"] > 0


# ---------------------------------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("prompt,model_id", [
    ("run muse glimmer on b200", "muse_glimmer_30b"), ("deepseek v4 at batch 8", "deepseek_v4_1_flash"),
    ("deepseek v4 pro decode", "deepseek_v4_pro"), ("kimi k3 prefill", "kimi_k3_1_pro"),
    ("try nemotron cascade", "nemotron_cascade3_30b_a3b"), ("glm 5.3 with 8k context", "glm5_3_flash"),
    ("inkling on b200", "inkling_2_mini"), ("moonshotai/Kimi-K3.1-Pro on b200", "kimi_k3_1_pro"),
    ("https://huggingface.co/zai-org/GLM-5.3-Flash", "glm5_3_flash"),
])
def test_prompts_name_the_new_models(prompt, model_id, monkeypatch):
    monkeypatch.setattr(hf._HUB_OPENER, "open", lambda *a, **k: pytest.fail("a bundled model reached the network"))
    current = {"hardware": {"extends": "nvidia_b200"}, "workload": {"model": "qwen3_8b", "phase": "decode", "batch": 1,
                                                                    "context": 4096, "parallelism": {"tp": 1}}}
    assert ui_compiler.compile_prompt(prompt, current, provider="none")["config"]["workload"]["model"] == model_id
