"""Parsers for the 2026 model families of :mod:`workloads.hf`: latent attention, linear attention and SSM hybrids.

Each parser turns the text section of a ``config.json`` into :class:`~workloads.hf.ModelConfig` fields. The layer
layouts follow the reference implementations named in each docstring, and the resulting parameter counts are checked
component by component against the checkpoints' safetensors headers (tests/test_workloads_hf.py).
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from workloads.hf import (_LLAMA_LAYER_NORMS, AttentionSpec, AttnResidualSpec, CompressedAttentionSpec,
                          CompressedIndexerSpec, KimiDeltaAttentionSpec, LatentAttentionSpec, LatentIndexerSpec,
                          LayerSpec, Mamba2Spec, ManifoldHyperConnectionSpec, MLPSpec, ModelConfig,
                          NgramEmbeddingSpec, _expert_top_k, _fmt_from_dtype, _KeyTracker, _validate_expert_count,
                          hyper_connection_params, layer_params)

__all__ = ["FAMILIES", "SUPPORTED_MODEL_TYPES", "compressed_tensors_formats"]

_SILU = ("silu", "swish")
_ACTIVATIONS = _SILU + ("gelu", "gelu_new", "gelu_pytorch_tanh", "relu2", "situ")


def _positive(t: _KeyTracker, key: str, default: Optional[int] = None) -> int:
    value = t.get(key, default) if default is not None else t.req(key)
    if type(value) is not int or value < 1:
        raise ValueError(f"{t.section}{key}: expected a positive integer (got {value!r})")
    return value


def _count(t: _KeyTracker, key: str, default: int = 0) -> int:
    value = t.get(key, default)
    value = default if value is None else value
    if type(value) is not int or value < 0:
        raise ValueError(f"{t.section}{key}: expected a nonnegative integer (got {value!r})")
    return value


def _per_layer(t: _KeyTracker, key: str, n_layers: int, default: Optional[Sequence[Any]] = None) -> List[Any]:
    value = t.get(key)
    if value is None and default is not None:
        value = list(default)
    if not isinstance(value, list) or len(value) < n_layers:
        raise ValueError(f"{t.section}{key}: expected a list with one entry per layer ({n_layers})")
    return value


def _activation(t: _KeyTracker, key: str = "hidden_act", default: str = "silu") -> str:
    act = str(t.get(key, default))
    if act not in _ACTIVATIONS:
        raise NotImplementedError(f"activation {act!r} is not modelled")
    return act


def _refuse(t: _KeyTracker, **settings: str) -> None:
    """Settings whose truthy value changes the architecture in a way that is not modelled."""
    for key, why in settings.items():
        if t.get(key):
            raise NotImplementedError(f"{t.section}{key}={t.data[key]!r} is not modelled: {why}")


def _common(t: _KeyTracker, d: int, layers: Sequence[LayerSpec], **extra: Any) -> Dict[str, Any]:
    fields = dict(hidden_size=d, tie_word_embeddings=bool(t.get("tie_word_embeddings", False)), layers=tuple(layers),
                  schedule=tuple((layer.index, 0) for layer in layers), final_norm=True,
                  max_position_embeddings=t.get("max_position_embeddings"),
                  weight_dtype=_fmt_from_dtype(t.get("torch_dtype") or t.get("dtype")))
    fields.update(extra)
    return fields


# ---------------------------------------------------------------------------------------------------------------------
# Muse Glimmer (Meta)
# ---------------------------------------------------------------------------------------------------------------------

_MUSE_KNOWN = {"hidden_activation", "layer_rope_theta", "output_multiplier", "post_norm_eps", "qk_scale_factor"}
_MUSE_WRAPPER = {"out_hidden_size", "projector_hidden_act", "projector_hidden_size"}
_MUSE_NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")


def _parse_muse_glimmer(t: _KeyTracker) -> Dict[str, Any]:
    """Muse Glimmer (transformers/models/muse_glimmer): GQA with three sliding-window layers per global layer, a
    separate sigmoid output gate, weightless RMS norm on q and k, sandwich norms, and no rotary embedding (NoPE) where
    ``layer_rope_theta`` is zero."""
    d, n_layers = _positive(t, "hidden_size"), _positive(t, "num_hidden_layers")
    heads, kv, hd = (_positive(t, key) for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    _refuse(t, attention_bias="the reference checkpoints have no attention biases")
    types = _per_layer(t, "layer_types", n_layers)
    thetas = _per_layer(t, "layer_rope_theta", n_layers, [1.0] * n_layers)
    window = _positive(t, "sliding_window") if "sliding_attention" in types else None
    mlp = MLPSpec("dense", _positive(t, "intermediate_size"), activation=_activation(t, "hidden_activation"))
    layers = []
    for i, kind in enumerate(types[:n_layers]):
        if kind not in ("sliding_attention", "full_attention"):
            raise NotImplementedError(f"muse_glimmer layer type {kind!r}")
        sliding = kind == "sliding_attention"
        layers.append(LayerSpec(index=i, mixer=AttentionSpec(
            kind="sliding" if sliding else "full", n_heads=heads, n_kv_heads=kv, head_dim=hd,
            window=window if sliding else None, qk_norm=True, qk_norm_weights=False, output_gate="separate",
            rotary_dim=hd if thetas[i] else 0), mlp=mlp, n_hidden_norms=len(_MUSE_NORMS), post_norms=True))
    return _common(t, d, layers, embedding_norm=True, embedding_norm_weights=False,
                   logit_softcap=t.get("final_logit_softcapping"))


# ---------------------------------------------------------------------------------------------------------------------
# Latent attention: DeepSeek V2 / V3 / V3.2, Kimi K2, GLM 5.x
# ---------------------------------------------------------------------------------------------------------------------

_MLA_KEYS = {"kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "num_attention_heads",
             "num_key_value_heads", "attention_bias"}
_MOE_KEYS = {"n_group", "topk_group", "topk_method", "norm_topk_prob", "routed_scaling_factor", "scoring_func",
             "moe_layer_freq", "first_k_dense_replace", "seq_aux", "aux_loss_alpha", "ep_size", "moe_router_dtype"}
_DEEPSEEK_KNOWN = _MLA_KEYS | _MOE_KEYS | {
    "head_dim", "qk_head_dim", "rope_interleave", "indexer_rope_interleave", "index_share_for_mtp_iteration",
    "index_topk_freq", "index_skip_topk_offset", "index_topk_pattern"}


def _latent_attention(t: _KeyTracker, *, gate: bool = False,
                      indexer: Optional[LatentIndexerSpec] = None) -> LatentAttentionSpec:
    heads = _positive(t, "num_attention_heads")
    kv = t.get("num_key_value_heads")
    if kv not in (None, heads):
        raise NotImplementedError(f"{t.section}num_key_value_heads={kv}: latent attention shares one latent between all "
                                  "heads; grouped latent attention is not modelled")
    q_rank = t.get("q_lora_rank")
    if q_rank is not None:
        q_rank = _positive(t, "q_lora_rank")
    _refuse(t, attention_bias="biased latent-attention projections")
    return LatentAttentionSpec(
        n_heads=heads, q_nope_head_dim=_positive(t, "qk_nope_head_dim"), rope_head_dim=_count(t, "qk_rope_head_dim"),
        v_head_dim=_positive(t, "v_head_dim"), q_lora_rank=q_rank, kv_lora_rank=_positive(t, "kv_lora_rank"),
        rotate=not t.get("mla_use_nope", False), output_gate=gate, indexer=indexer)


def _deepseek_moe(t: _KeyTracker, *, score: str, count_key: str = "n_routed_experts") -> MLPSpec:
    experts = _validate_expert_count(t, count_key, t.req(count_key))
    width, shared = _positive(t, "moe_intermediate_size"), _count(t, "n_shared_experts")
    score = str(t.get("scoring_func", score))
    if score not in ("softmax", "sigmoid", "sqrtsoftplus"):
        raise NotImplementedError(f"{t.section}scoring_func={score!r}")
    # the reference merges the shared experts into one MLP of n_shared_experts x width
    return MLPSpec("moe", width, n_experts=experts, top_k=_expert_top_k(t, experts), router_bias=score != "softmax",
                   n_shared_experts=1 if shared else 0, shared_intermediate=shared * width, activation=_activation(t),
                   router_score=score, act_clamp=bool(t.get("swiglu_limit")))


def _dense_layers(t: _KeyTracker, n_layers: int) -> Set[int]:
    """Layers with a dense MLP: ``mlp_layer_types``, or the first_k_dense_replace / moe_layer_freq rule."""
    if t.has("mlp_layer_types"):
        kinds = _per_layer(t, "mlp_layer_types", n_layers)
        if set(kinds) - {"dense", "sparse"}:
            raise NotImplementedError(f"{t.section}mlp_layer_types {sorted(set(map(str, kinds)))}")
        t.get("first_k_dense_replace")
        return {i for i in range(n_layers) if kinds[i] == "dense"}
    first, step = _count(t, "first_k_dense_replace"), _positive(t, "moe_layer_freq", 1)
    return {i for i in range(n_layers) if i < first or i % step}


def _dsa_indexer(t: _KeyTracker) -> LatentIndexerSpec:
    return LatentIndexerSpec(_positive(t, "index_n_heads"), _positive(t, "index_head_dim"), _positive(t, "index_topk"))


def _parse_deepseek_latent(t: _KeyTracker, model_type: str) -> Dict[str, Any]:
    """DeepSeek V2 / V3 / V3.2, Kimi K2 and GLM 5.x (transformers deepseek_v2, deepseek_v3, deepseek_v32, glm_moe_dsa):
    MLA with a low-rank KV latent, optional DSA token selection, and MoE after the first dense layers."""
    d, n_layers = _positive(t, "hidden_size"), _positive(t, "num_hidden_layers")
    sparse = model_type in ("deepseek_v32", "glm_moe_dsa")
    indexer = _dsa_indexer(t) if sparse else None
    own = _latent_attention(t, indexer=indexer)
    kinds = _per_layer(t, "indexer_types", n_layers, ["full"] * n_layers) if sparse else ["full"] * n_layers
    if set(kinds) - {"full", "shared"}:
        raise NotImplementedError(f"{t.section}indexer_types {sorted(set(map(str, kinds)))}")
    shared = replace(own, indexer=None, shared_selection=indexer)
    dense_ids = _dense_layers(t, n_layers)
    moe = _deepseek_moe(t, score="softmax" if model_type == "deepseek_v2" else "sigmoid")
    dense = MLPSpec("dense", _positive(t, "intermediate_size"), activation=_activation(t),
                    bias=bool(t.get("mlp_bias", False)))
    layers = [LayerSpec(index=i, mixer=shared if kinds[i] == "shared" else own, mlp=dense if i in dense_ids else moe,
                        n_hidden_norms=len(_LLAMA_LAYER_NORMS)) for i in range(n_layers)]
    fields = _common(t, d, layers)
    fields.update(_latent_mtp(t, d, LayerSpec(0, own, moe, len(_LLAMA_LAYER_NORMS))))
    return fields


def _latent_mtp(t: _KeyTracker, d: int, layer: LayerSpec) -> Dict[str, Any]:
    """DeepSeek V3 multi-token prediction: per depth, one decoder layer without hyper-connections, eh_proj [d, 2d] and
    three norms (enorm, hnorm, shared_head.norm); embeddings and LM head are the model's."""
    depth = _count(t, "num_nextn_predict_layers")
    cfg = ModelConfig("mtp", "", d, 0, True, (), ())
    return dict(mtp_layers=depth, mtp_params=depth * (sum(layer_params(cfg, layer).values()) + 2 * d * d + 3 * d))


# ---------------------------------------------------------------------------------------------------------------------
# Kimi Linear / Kimi K3
# ---------------------------------------------------------------------------------------------------------------------

_KIMI_KNOWN = _MLA_KEYS | _MOE_KEYS | {
    "head_dim", "linear_attn_config", "mla_use_nope", "mla_use_output_gate", "num_expert_group", "num_experts",
    "num_experts_per_token", "num_shared_experts", "moe_renormalize", "use_grouped_topk", "moe_intermediate_size",
    "activation_situ_beta", "activation_situ_linear_beta", "num_nextn_predict_layers", "intermediate_size",
    "model_max_length"}
_KIMI_LINEAR = {"full_attn_layers", "kda_layers", "gate_lower_bound", "head_dim", "num_heads", "short_conv_kernel_size",
                "use_full_rank_gate"}
_KIMI_DSA = {"dsa_layers", "index_topk", "index_head_dim", "index_num_heads", "index_rope_dim", "index_k_norm_type",
             "index_topk_freq", "index_skip_topk_offset"}
# PretrainedConfig generation defaults that remote-code configs serialize; none reaches a decode step's op graph.
_GENERATION_KEYS = {
    "add_cross_attention", "bad_words_ids", "begin_suppress_tokens", "chunk_size_feed_forward",
    "cross_attention_hidden_size", "decoder_start_token_id", "diversity_penalty", "do_sample", "early_stopping",
    "encoder_no_repeat_ngram_size", "exponential_decay_length_penalty", "finetuning_task", "forced_bos_token_id",
    "forced_eos_token_id", "id2label", "is_decoder", "is_encoder_decoder", "label2id", "length_penalty", "max_length",
    "min_length", "no_repeat_ngram_size", "num_beam_groups", "num_beams", "num_return_sequences", "output_attentions",
    "output_hidden_states", "output_scores", "prefix", "problem_type", "pruned_heads", "remove_invalid_values",
    "repetition_penalty", "return_dict", "return_dict_in_generate", "sep_token_id", "suppress_tokens",
    "task_specific_params", "temperature", "tf_legacy_loss", "tie_encoder_decoder", "tokenizer_class", "top_k", "top_p",
    "torchscript", "typical_p", "use_bfloat16"}
_KIMI_WRAPPER = {"auto_map", "ignore_index", "image_placeholder", "media_placeholder", "media_placeholder_token_id",
                 "video_placeholder", "use_unified_vision_chunk"}


def _section(t: _KeyTracker, key: str, known: Set[str]) -> _KeyTracker:
    value = t.req(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{t.section}{key}: expected a mapping")
    return _KeyTracker(value, f"{t.section}{key}.", known)


def _kda(t: _KeyTracker, *, full_rank_gate: bool, state_fmt: str) -> KimiDeltaAttentionSpec:
    """Kimi Delta Attention: q/k/v projections with causal depthwise convolutions, a rank-``head_dim`` forget gate and
    a low-rank or full output gate."""
    heads, hd = _positive(t, "num_heads"), _positive(t, "head_dim")
    return KimiDeltaAttentionSpec(
        n_qk_heads=heads, n_v_heads=heads, k_head_dim=hd, v_head_dim=hd,
        conv_kernel=_positive(t, "short_conv_kernel_size"), state_fmt=state_fmt, gate_act="sigmoid", forget_rank=hd,
        gate_rank=0 if full_rank_gate else hd,
        # Kimi K3 (full-rank gate) stores head_dim A_log values, Kimi Linear and GLM 5.3 one per head
        decay_scales=hd if full_rank_gate else heads)


def _parse_kimi_linear(t: _KeyTracker) -> Dict[str, Any]:
    """Kimi Linear 48B and Kimi K3.x (moonshotai configuration_kimi_k3.py; sglang models/kimi_k3.py): Kimi Delta
    Attention with a latent-attention layer every few layers, latent MoE, DSA token selection and block attention
    residuals where the config asks for them."""
    d, n_layers = _positive(t, "hidden_size"), _positive(t, "num_hidden_layers")
    act = _activation(t)
    lin = _section(t, "linear_attn_config", _KIMI_LINEAR)
    full = set(lin.req("full_attn_layers"))              # one-based
    kda_layers = set(lin.req("kda_layers"))
    if full | kda_layers != set(range(1, n_layers + 1)) or full & kda_layers:
        raise ValueError(f"{lin.section}full_attn_layers and kda_layers must partition layers 1..{n_layers}")
    full_rank = bool(lin.get("use_full_rank_gate", False))
    kda = _kda(lin, full_rank_gate=full_rank, state_fmt="fp32")
    indexer, dsa_layers, unknown = None, set(), lin.unknown()
    if t.get("dsa_config"):
        dsa = _section(t, "dsa_config", _KIMI_DSA)
        dsa_layers = set(dsa.req("dsa_layers"))
        if dsa.get("index_topk_freq", 1) != 1:
            raise NotImplementedError(f"{dsa.section}index_topk_freq: shared token selections")
        indexer = LatentIndexerSpec(_positive(dsa, "index_num_heads"), _positive(dsa, "index_head_dim"),
                                    _positive(dsa, "index_topk"))
        unknown += dsa.unknown()
    mla = _latent_attention(t, gate=bool(t.get("mla_use_output_gate", False)))
    experts = _validate_expert_count(t, "num_experts", t.req("num_experts"))
    per_token = t.req("num_experts_per_token")
    if type(per_token) is not int or not 1 <= per_token <= experts:
        raise ValueError(f"{t.section}num_experts_per_token: expected an integer from 1 to {experts} (got {per_token!r})")
    score = str(t.get("moe_router_activation_func", "sigmoid"))
    if score not in ("sigmoid", "softmax"):
        raise NotImplementedError(f"{t.section}moe_router_activation_func={score!r}")
    width, shared = _positive(t, "moe_intermediate_size"), _count(t, "num_shared_experts")
    latent = _count(t, "routed_expert_hidden_size")
    moe = MLPSpec("moe", width, n_experts=experts, top_k=per_token, router_bias=True,
                  n_shared_experts=1 if shared else 0, shared_intermediate=shared * width, activation=act,
                  router_score=score, expert_dim=latent, latent_norm=bool(latent and t.get("latent_moe_use_norm")))
    dense = MLPSpec("dense", _positive(t, "intermediate_size"), activation=act)
    dense_ids = _dense_layers(t, n_layers)
    block = _count(t, "attn_res_block_size")
    layers = [LayerSpec(
        index=i, mixer=kda if i + 1 in kda_layers else replace(mla, indexer=indexer if i + 1 in dsa_layers else None),
        mlp=dense if i in dense_ids else moe, n_hidden_norms=len(_LLAMA_LAYER_NORMS),
        # one learned query and one norm scale for each of the attention and MLP inputs
        attn_res_queries=4 if block else 0) for i in range(n_layers)]
    if _count(t, "num_nextn_predict_layers"):
        raise NotImplementedError(f"{t.section}num_nextn_predict_layers: Kimi draft layers")
    dtype = _fmt_from_dtype(t.get("torch_dtype") or t.get("dtype"))
    return _common(t, d, layers, _unknown_extra=unknown,
                   conv_state_fmt="fp32" if full_rank else None,       # K3 stores and runs the convolutions in float32
                   attn_residual=AttnResidualSpec(block, dtype or "bf16", norm_weights=True) if block else None,
                   max_position_embeddings=t.get("max_position_embeddings") or t.get("model_max_length"))


# ---------------------------------------------------------------------------------------------------------------------
# GLM 5.3 Flash
# ---------------------------------------------------------------------------------------------------------------------

_GLM_KNOWN = (_DEEPSEEK_KNOWN - {"moe_layer_freq"}) | {
    "linear_attn_config", "mhc", "mla_use_nope", "index_kpool_compress", "hc_eps", "swiglu_limit"}
_GLM_WRAPPER = {"image_start_token_id", "image_end_token_id", "video_start_token_id", "video_end_token_id"}


def _mhc(t: _KeyTracker, final: str, weight_fmt: Optional[str]) -> ManifoldHyperConnectionSpec:
    t.get("hc_eps")
    return ManifoldHyperConnectionSpec(_positive(t, "hc_mult"), _positive(t, "hc_sinkhorn_iters"), final, weight_fmt)


def _parse_glm5_next(t: _KeyTracker) -> Dict[str, Any]:
    """GLM 5.3 Flash (transformers/models/glm5_next): three Kimi-Delta-Attention layers per latent sparse-attention
    layer, a DSA indexer over pooled keys, MoE, and manifold hyper-connections collapsed by a mean at the end."""
    d, n_layers = _positive(t, "hidden_size"), _positive(t, "num_hidden_layers")
    types = _per_layer(t, "layer_types", n_layers)
    lin = _section(t, "linear_attn_config", _KIMI_LINEAR)
    kda = _kda(lin, full_rank_gate=False, state_fmt="fp32")
    pool = _positive(t, "index_kpool", 1)
    if pool > 1 and not t.get("index_kpool_compress", True):
        raise NotImplementedError(f"{t.section}index_kpool_compress=False")
    indexer = replace(_dsa_indexer(t), compress_ratio=pool,
                      keep_tail=bool(t.get("index_kpool_always_select_tail", True)) and pool > 1)
    if set(_per_layer(t, "indexer_types", n_layers, ["full"] * n_layers)[:n_layers]) != {"full"}:
        raise NotImplementedError(f"{t.section}indexer_types: shared token selections")
    mla = _latent_attention(t, indexer=indexer)
    dense_ids, moe = _dense_layers(t, n_layers), _deepseek_moe(t, score="sigmoid")
    dense = MLPSpec("dense", _positive(t, "intermediate_size"), activation=_activation(t), act_clamp=moe.act_clamp)
    hyper = _mhc(t, "mean", None) if t.get("mhc", True) else None
    mixers = {"linear_attention": kda, "deepseek_sparse_attention": mla}
    layers = []
    for i, kind in enumerate(types[:n_layers]):
        if kind not in mixers:
            raise NotImplementedError(f"glm5_next layer type {kind!r}")
        layers.append(LayerSpec(index=i, mixer=mixers[kind], mlp=dense if i in dense_ids else moe,
                                n_hidden_norms=len(_LLAMA_LAYER_NORMS), hyper_connection=hyper is not None))
    fields = _common(t, d, layers, hyper_connections=hyper, _unknown_extra=lin.unknown())
    fields.update(_latent_mtp(t, d, LayerSpec(0, mla, moe, len(_LLAMA_LAYER_NORMS))))
    return fields


# ---------------------------------------------------------------------------------------------------------------------
# DeepSeek V4 / V4.1
# ---------------------------------------------------------------------------------------------------------------------

_V4_KNOWN = (_MOE_KEYS - {"moe_layer_freq", "first_k_dense_replace"}) | {
    "attention_bias", "num_key_value_heads", "expert_dtype", "hc_eps", "compress_rope_theta", "dspark_block_size",
    "dspark_noise_token_id", "num_nextn_predict_layers", "candidate_block_size", "engram_vocab_size",
    "engram_pad_token_id", "engram_compressed_vocab_size", "swiglu_limit"}
_V4_NORMS = ("attn_norm", "ffn_norm")
_DENSE_COMPRESSION = 4      # V4 pairs an indexer and overlapping pools with this ratio only (Attention.__init__)


def _parse_deepseek_v4(t: _KeyTracker, model_type: str) -> Dict[str, Any]:
    """DeepSeek V4 and V4.1 (deepseek-ai inference/model.py of each release).

    Every layer reads a 128-token window of raw rows; layers with a compression ratio also read rows that pool that
    many tokens. V4 pools in every such layer, and its ratio-4 layers select rows with an indexer; ratio-128 layers read
    them all. V4.1 pools in four source layers whose cache (and index keys, and row selection) later layers share.
    """
    d, n_layers = _positive(t, "hidden_size"), _positive(t, "num_hidden_layers")
    v41 = model_type == "deepseek_v41"
    if t.get("num_key_value_heads", 1) != 1:
        raise NotImplementedError(f"{t.section}num_key_value_heads: DeepSeek V4 shares one KV row between all heads")
    _refuse(t, attention_bias="the reference has no attention biases")
    heads, hd = _positive(t, "num_attention_heads"), _positive(t, "head_dim")
    ratios = _per_layer(t, "compress_ratios", n_layers)[:n_layers]
    if any(type(r) is not int or r < 0 for r in ratios):
        raise ValueError(f"{t.section}compress_ratios: expected nonnegative integers")
    base = CompressedAttentionSpec(
        n_heads=heads, head_dim=hd, q_lora_rank=_positive(t, "q_lora_rank"), o_lora_rank=_positive(t, "o_lora_rank"),
        o_groups=_positive(t, "o_groups"), window=_positive(t, "sliding_window"),
        rope_head_dim=_positive(t, "qk_rope_head_dim"), q_rms=not v41,
        window_fmt="fp8_e4m3" if v41 else None, compressed_fmt="nvfp4" if v41 else None,     # 16-element groups, E4M3 scales
        index_fmt="mxfp4" if v41 else None)
    if heads * hd % base.o_groups:
        raise ValueError(f"{t.section}o_groups must divide num_attention_heads * head_dim")
    ix_heads, ix_dim, topk = (_positive(t, key) for key in ("index_n_heads", "index_head_dim", "index_topk"))
    kv_sources = sorted(t.req("kv_source_layer_ids")) if v41 else []
    ix_sources = sorted(t.req("index_source_layer_ids")) if v41 else []
    if v41 and set(kv_sources) - set(ix_sources):
        raise NotImplementedError(f"{t.section}kv_source_layer_ids must all be index sources")
    candidate = t.get("candidate_source_layer_id", -1) if v41 else -1
    limit = (_positive(t, "candidate_topk_blocks") * _positive(t, "candidate_block_size")
             if v41 and candidate is not None and candidate >= 0 else None)

    def attention(i: int, ratio: int) -> CompressedAttentionSpec:
        if not ratio:
            return base
        if not v41:
            pooled = ratio == _DENSE_COMPRESSION
            indexer = CompressedIndexerSpec(ix_heads, ix_dim, topk, key_layer=i) if pooled else None
            return replace(base, compress_ratio=ratio, kv_layer=i, overlap=pooled, position_bias=True, indexer=indexer,
                           selection_layer=i if pooled else -1, selected_rows=topk if pooled else None)
        try:
            source = max(s for s in kv_sources if s <= i)
            selector = max(s for s in ix_sources if s <= i)
        except ValueError:
            raise ValueError(f"{t.section}kv_source_layer_ids: layer {i} reads a compressed cache no earlier layer "
                             "fills") from None
        if ratios[source] != ratio:
            raise ValueError(f"{t.section}compress_ratios: layer {i} and its source layer {source} disagree")
        indexer = CompressedIndexerSpec(
            ix_heads, ix_dim, topk, key_layer=source, keys_from_latent=True,
            candidate_rows=limit if limit is not None and i > candidate else None) if selector == i else None
        return replace(base, compress_ratio=ratio, kv_layer=source, indexer=indexer, selection_layer=selector,
                       selected_rows=topk)

    moe = replace(_deepseek_moe(t, score="sqrtsoftplus"), router_vectors=0)
    if v41:
        moe = replace(moe, router_vectors=moe.n_experts)               # a second routing bias for image tokens
    hashed = _count(t, "num_hash_layers")
    engrams = _engram_tables(t, d) if v41 else {}
    weight_fmt = "fp32"
    hyper = _mhc(t, "carried" if v41 else "learned", weight_fmt)
    layers = [LayerSpec(
        index=i, mixer=attention(i, ratio), n_hidden_norms=len(_V4_NORMS), hyper_connection=True, ngram=engrams.get(i),
        mlp=replace(moe, router_bias=False, hash_rows=t.data["vocab_size"]) if i < hashed else moe)
        for i, ratio in enumerate(ratios)]
    fields = _common(t, d, layers, hyper_connections=hyper)

    # DSpark draft stages (mtp.*): window-only decoder layers, plus projections of the target layers' hidden states,
    # a confidence head and a low-rank Markov head. Counted, not executed.
    targets = t.get("dspark_target_layer_ids") or []
    if targets:
        rank, stages, vocab = _positive(t, "dspark_markov_rank"), len(targets), t.data["vocab_size"]
        draft_moe = moe
        if t.has("dspark_n_routed_experts"):
            n = _positive(t, "dspark_n_routed_experts")
            draft_moe = replace(moe, n_experts=n, top_k=_positive(t, "dspark_num_experts_per_tok"),
                                router_vectors=n if v41 else 0)
        cfg = ModelConfig("mtp", "", d, 0, True, (), (), hyper_connections=hyper)
        layer = LayerSpec(0, base, draft_moe, len(_V4_NORMS), hyper_connection=True)
        fields.update(mtp_layers=stages, mtp_params=(
            stages * sum(layer_params(cfg, layer).values()) + stages * d * d + 2 * d + (d + rank) + 2 * vocab * rank
            + hyper_connection_params(hyper, d, with_inject=False)))
    return fields


def _engram_tables(t: _KeyTracker, d: int) -> Dict[int, NgramEmbeddingSpec]:
    ids = t.get("engram_layer_ids") or []
    if not ids:
        return {}
    rows = _per_layer(t, "engram_num_embeddings", len(ids))
    order, heads, dim = (_positive(t, key) for key in ("engram_max_ngram_size", "engram_n_heads", "engram_head_dim"))
    streams, cols = _positive(t, "hc_mult"), (order - 1) * heads
    # one projection emits a key per stream and one shared value; q_weight and k_weight are [streams, d]
    return {i: NgramEmbeddingSpec(layer=i, n_rows=n, row_dim=dim, rows_per_token=cols, embed_dim=cols * dim,
                                  key_out=streams * d, value_out=d, conv_kernel=0, conv_dilation=1, n_norms=2,
                                  ngram_size=order, heads_per_ngram=heads) for i, n in zip(ids, rows)}


# ---------------------------------------------------------------------------------------------------------------------
# Nemotron-H (NVIDIA Nemotron 3 / Cascade)
# ---------------------------------------------------------------------------------------------------------------------

_NEMOTRON_KNOWN = _MOE_KEYS | {
    "expand", "hybrid_override_pattern", "layer_norm_epsilon", "layers_block_type", "mamba_dropout", "mamba_n_groups",
    "mamba_hidden_act", "mlp_hidden_act", "moe_shared_expert_overlap", "mtp_hybrid_override_pattern", "mtp_layers_block_type",
    "n_groups", "norm_eps", "num_logits_to_keep", "rescale_prenorm_residual", "residual_in_fp32", "sliding_window",
    "time_step_floor", "time_step_limit", "time_step_max", "time_step_min", "time_step_rate", "time_step_scale",
    "time_step_init_scheme", "use_mamba_kernels", "moe_intermediate_size", "intermediate_size", "attn_implementation"}
_NEMOTRON_BLOCKS = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}


def _parse_nemotron_h(t: _KeyTracker) -> Dict[str, Any]:
    """Nemotron-H (nvidia modeling_nemotron_h.py): every block is ONE sublayer behind one RMSNorm: a Mamba-2 mixer, a
    GQA attention, a mixture of experts or a dense MLP. Mamba-2 blocks hold a fixed-size state instead of a KV cache."""
    d, n_layers = _positive(t, "hidden_size"), _positive(t, "num_hidden_layers")
    pattern = t.get("hybrid_override_pattern")
    kinds = [str(k) for k in t.get("layers_block_type")] if t.get("layers_block_type") else (
        [_NEMOTRON_BLOCKS.get(c, c) for c in str(pattern or "")])
    if len(kinds) != n_layers:
        raise ValueError(f"{t.section}hybrid_override_pattern: expected one block per layer ({n_layers}), got {len(kinds)}")
    bad = set(kinds) - set(_NEMOTRON_BLOCKS.values())
    if bad:
        raise NotImplementedError(f"nemotron_h block types {sorted(bad)}")
    if t.get("sliding_window"):
        raise NotImplementedError("nemotron_h sliding_window")
    _refuse(t, moe_shared_expert_overlap="shared expert running beside the routed experts' latent")
    act = _activation(t, "mlp_hidden_act", "relu2")
    if str(t.get("mamba_hidden_act", "silu")) not in _SILU:
        raise NotImplementedError(f"mamba_hidden_act={t.get('mamba_hidden_act')!r}")
    mamba = attention = moe = None
    if "mamba" in kinds:
        # The reference recurrence computes in float32; a config that declares no cache dtype gets that (recorded).
        state = t.get("mamba_ssm_cache_dtype") or t.get("mamba_ssm_dtype", "float32")
        mamba = Mamba2Spec(
            n_heads=_positive(t, "mamba_num_heads"), head_dim=_positive(t, "mamba_head_dim"),
            state_size=_positive(t, "ssm_state_size"),
            n_groups=_positive(t, "n_groups") if t.has("n_groups") else _positive(t, "mamba_n_groups", 8),
            conv_kernel=_positive(t, "conv_kernel"), chunk_size=_positive(t, "chunk_size", 128),
            state_fmt=_fmt_from_dtype(state) or "", proj_bias=bool(t.get("mamba_proj_bias", t.get("use_bias", False))),
            conv_bias=bool(t.get("use_conv_bias", True)))
    if "attention" in kinds:
        heads, bias = _positive(t, "num_attention_heads"), bool(t.get("attention_bias", False))
        attention = AttentionSpec(kind="full", n_heads=heads, n_kv_heads=_positive(t, "num_key_value_heads", heads),
                                  head_dim=_positive(t, "head_dim", d // heads), q_bias=bias, k_bias=bias, v_bias=bias,
                                  o_bias=bias)         # the reference applies no rotary embedding
    if "moe" in kinds:
        experts, shared = _validate_expert_count(t, "n_routed_experts", t.req("n_routed_experts")), _count(t, "n_shared_experts")
        moe = MLPSpec("moe", _positive(t, "moe_intermediate_size"), gated=False, n_experts=experts,
                      top_k=_expert_top_k(t, experts), router_bias=True, n_shared_experts=1 if shared else 0,
                      shared_intermediate=_positive(t, "moe_shared_expert_intermediate_size") if shared else 0,
                      activation=act, router_score="sigmoid", expert_dim=_count(t, "moe_latent_size"))
    _refuse(t, mlp_bias="biased Nemotron MLPs")
    dense = (MLPSpec("dense", _positive(t, "intermediate_size"), gated=False, activation=act) if "mlp" in kinds else None)
    parts: Dict[str, Tuple[Any, Any]] = {"mamba": (mamba, None), "attention": (attention, None), "moe": (None, moe),
                                         "mlp": (None, dense)}
    layers = [LayerSpec(index=i, mixer=parts[kind][0], mlp=parts[kind][1], n_hidden_norms=1)
              for i, kind in enumerate(kinds)]
    notes = []
    depth = _count(t, "num_nextn_predict_layers")
    if depth:
        notes.append(f"{depth} MTP draft layer(s) declared: not executed by a decode step and not counted")
    return _common(t, d, layers, mtp_layers=0, _notes=notes)


# ---------------------------------------------------------------------------------------------------------------------
# Gemma 4
# ---------------------------------------------------------------------------------------------------------------------

_GEMMA4_KNOWN = {"hidden_activation", "use_bidirectional_attention", "vocab_size_per_layer_input", "expert_intermediate_size",
                 "enable_moe_block", "chunk_size_feed_forward"}
_GEMMA4_WRAPPER = {"audio_config", "audio_token_id", "boa_token_id", "boi_token_id", "eoa_token_id", "eoa_token_index",
                   "eoi_token_id", "initializer_range", "vision_soft_tokens_per_image"}
_GEMMA4_NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
_GEMMA4_MOE_NORMS = ("post_feedforward_layernorm_1", "pre_feedforward_layernorm_2", "post_feedforward_layernorm_2")


def _parse_gemma4(t: _KeyTracker) -> Dict[str, Any]:
    """Gemma 4 dense and MoE (transformers/models/gemma4): sliding and global layers with their own head geometry,
    global values read from the key projection, sandwich norms, and a dense MLP beside the experts. The E2B/E4B
    variants (per-layer input embeddings, shared KV layers) are refused."""
    d, n_layers = _positive(t, "hidden_size"), _positive(t, "num_hidden_layers")
    _refuse(t, hidden_size_per_layer_input="per-layer input embeddings (Gemma 4 E2B/E4B)",
            num_kv_shared_layers="layers that share another layer's KV cache", attention_bias="attention biases",
            use_double_wide_mlp="double-wide MLPs")
    if t.get("use_bidirectional_attention") == "all":
        raise NotImplementedError(f"{t.section}use_bidirectional_attention='all': an encoder, not a decoder")
    default = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(n_layers)]
    types = _per_layer(t, "layer_types", n_layers, default)
    heads, kv, hd = (_positive(t, key) for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    k_eq_v = bool(t.get("attention_k_eq_v", False))
    global_kv = _count(t, "num_global_key_value_heads") if k_eq_v else None
    rope = t.get("rope_parameters") or {}
    fraction = float((rope.get("full_attention") or {}).get("partial_rotary_factor", 0.25)) if isinstance(rope, Mapping) else 0.25
    global_hd = _positive(t, "global_head_dim", 512)
    sliding = AttentionSpec(kind="sliding", n_heads=heads, n_kv_heads=kv, head_dim=hd, window=_positive(t, "sliding_window", 512),
                            qk_norm=True, v_norm=True, rotary_dim=hd)
    full = AttentionSpec(kind="full", n_heads=heads, n_kv_heads=global_kv or kv, head_dim=global_hd, qk_norm=True,
                         v_norm=True, rotary_dim=int(global_hd * fraction), shared_kv_proj=k_eq_v)
    act, width = _activation(t, "hidden_activation", "gelu_pytorch_tanh"), _positive(t, "intermediate_size")
    mlp, branch = MLPSpec("dense", width, activation=act), 0
    if t.get("enable_moe_block"):
        experts, top_k = _validate_expert_count(t, "num_experts", t.req("num_experts")), t.req("top_k_experts")
        if type(top_k) is not int or not 1 <= top_k <= experts:
            raise ValueError(f"{t.section}top_k_experts: expected an integer from 1 to {experts} (got {top_k!r})")
        # the dense MLP runs beside the experts, as a shared expert does; the router scales its input and its output
        mlp = MLPSpec("moe", _positive(t, "moe_intermediate_size"), n_experts=experts, top_k=top_k, n_shared_experts=1,
                      shared_intermediate=width, activation=act, router_score="softmax", router_vectors=d + experts)
        branch = len(_GEMMA4_MOE_NORMS)
    else:
        t.get("num_experts"), t.get("top_k_experts"), t.get("moe_intermediate_size")
    layers = []
    for i, kind in enumerate(types[:n_layers]):
        if kind not in ("sliding_attention", "full_attention"):
            raise NotImplementedError(f"gemma4 layer type {kind!r}")
        layers.append(LayerSpec(index=i, mixer=sliding if kind == "sliding_attention" else full, mlp=mlp,
                                n_hidden_norms=len(_GEMMA4_NORMS) + branch, post_norms=True, branch_norms=branch,
                                scale_params=1))
    return _common(t, d, layers, tie_word_embeddings=bool(t.get("tie_word_embeddings", True)),
                   logit_softcap=t.get("final_logit_softcapping"))


# ---------------------------------------------------------------------------------------------------------------------
# Phi-3 and Phi-4 (Microsoft), OLMo 2 (Ai2), gpt-oss (OpenAI)
# ---------------------------------------------------------------------------------------------------------------------

_PHI3_KNOWN = {"original_max_position_embeddings", "full_attn_mod", "interpolate_factor", "embedding_dropout"}


def _parse_phi3(t: _KeyTracker) -> Dict[str, Any]:
    """Phi-3 and Phi-4 (transformers/models/phi3): a Llama decoder whose checkpoint keeps q, k and v in one matrix and the
    MLP's gate and up in another. A window, where the config has one below its longest context, holds on every layer."""
    d, n_layers, heads = (_positive(t, key) for key in ("hidden_size", "num_hidden_layers", "num_attention_heads"))
    _refuse(t, attention_bias="the reference's projections have none", mlp_bias="the reference's MLP has none", lm_head_bias="a bias on the output head")
    hd = _positive(t, "head_dim", d // heads)
    window = _positive(t, "sliding_window") if t.get("sliding_window") else None
    if window and window >= (t.get("max_position_embeddings") or 0) > 0:
        window = None
    attention = AttentionSpec(kind="sliding" if window else "full", n_heads=heads, n_kv_heads=_positive(t, "num_key_value_heads", heads), head_dim=hd, window=window,
                              rotary_dim=int(hd * float(t.get("partial_rotary_factor", 1.0))))
    mlp = MLPSpec("dense", _positive(t, "intermediate_size"), activation=_activation(t))
    return _common(t, d, [LayerSpec(index=i, mixer=attention, mlp=mlp, n_hidden_norms=len(_LLAMA_LAYER_NORMS)) for i in range(n_layers)])


_OLMO2_NORMS = ("post_attention_layernorm", "post_feedforward_layernorm")


def _parse_olmo2(t: _KeyTracker) -> Dict[str, Any]:
    """OLMo 2 (transformers/models/olmo2): Llama's operations with the norms behind the attention and the MLP instead of
    before them, and an RMS norm of q and of k over all heads of a token at once."""
    d, n_layers, heads = (_positive(t, key) for key in ("hidden_size", "num_hidden_layers", "num_attention_heads"))
    hd, bias = _positive(t, "head_dim", d // heads), bool(t.get("attention_bias", False))
    attention = AttentionSpec(kind="full", n_heads=heads, n_kv_heads=_positive(t, "num_key_value_heads", heads), head_dim=hd, q_bias=bias, k_bias=bias, v_bias=bias, o_bias=bias,
                              qk_norm=True, qk_norm_full=True, rotary_dim=hd)
    mlp = MLPSpec("dense", _positive(t, "intermediate_size"), activation=_activation(t))
    return _common(t, d, [LayerSpec(index=i, mixer=attention, mlp=mlp, n_hidden_norms=len(_OLMO2_NORMS), input_norms=False, post_norms=True) for i in range(n_layers)])


_GPT_OSS_KNOWN = {"experts_per_token", "initial_context_length", "swiglu_limit"}


def _parse_gpt_oss(t: _KeyTracker) -> Dict[str, Any]:
    """gpt-oss (transformers/models/gpt_oss): windowed and full attention in turn, biases on every projection, one learned
    sink logit a head, and routed SwiGLU experts with biases, a bounded gate and no shared expert."""
    d, n_layers, heads = (_positive(t, key) for key in ("hidden_size", "num_hidden_layers", "num_attention_heads"))
    hd, bias = _positive(t, "head_dim", d // heads), bool(t.get("attention_bias", True))
    types = _per_layer(t, "layer_types", n_layers, ["full_attention" if i % 2 else "sliding_attention" for i in range(n_layers)])
    if bad := set(types[:n_layers]) - {"sliding_attention", "full_attention"}:
        raise NotImplementedError(f"{t.section}layer_types: {sorted(bad)} is not modelled for gpt-oss")
    experts = _positive(t, "num_local_experts")
    moe = MLPSpec("moe", _positive(t, "intermediate_size"), bias=True, n_experts=experts, top_k=_expert_top_k(t, experts), router_bias=True, activation=_activation(t),
                  router_score="softmax", act_clamp=True)
    window = _positive(t, "sliding_window") if "sliding_attention" in types else None
    kinds = {kind: AttentionSpec(kind=short, n_heads=heads, n_kv_heads=_positive(t, "num_key_value_heads", heads), head_dim=hd, window=window if short == "sliding" else None,
                                 q_bias=bias, k_bias=bias, v_bias=bias, o_bias=bias, rotary_dim=hd, sink_logits=True)
             for kind, short in (("sliding_attention", "sliding"), ("full_attention", "full"))}
    fields = _common(t, d, [LayerSpec(index=i, mixer=kinds[kind], mlp=moe, n_hidden_norms=len(_LLAMA_LAYER_NORMS)) for i, kind in enumerate(types[:n_layers])])
    if fields["weight_dtype"] is None:
        fields.update(weight_dtype="bf16", _notes=["the config states no torch_dtype; the tensors that are not quantized are BF16 in the released gpt-oss files"])
    return fields


def mxfp4_formats(qc: Mapping[str, Any]) -> Tuple[Dict[str, str], List[str]]:
    """Weight formats of transformers' ``quant_method: mxfp4``, which gpt-oss is released in: the experts, and nothing else."""
    kept = {str(name).replace("model.", "", 1).replace("layers.*.", "") for name in qc.get("modules_to_not_convert") or ()}
    if missing := sorted({"self_attn", "mlp.router", "embed_tokens", "lm_head"} - kept):
        raise NotImplementedError(f"quantization_config.modules_to_not_convert: MXFP4 weights in {', '.join(missing)} are not modelled; the releases convert the experts only")
    return {"experts": "mxfp4"}, ["MXFP4 checkpoint: expert weights in MXFP4, widened to the model dtype for the GEMM (no activation quantization)"]


# ---------------------------------------------------------------------------------------------------------------------
# Mamba-2 with attention: Granite 4 (IBM), Falcon-H1 (TII)
# ---------------------------------------------------------------------------------------------------------------------

_BAMBA_KNOWN = {"mamba_expand", "mamba_d_head", "num_logits_to_keep", "time_step_min", "time_step_max", "time_step_floor"}
_GRANITE_KNOWN = _BAMBA_KNOWN | {"attention_multiplier", "embedding_multiplier", "logits_scaling", "residual_multiplier", "intermediate_size", "num_experts_per_tok"}
_FALCON_KNOWN = _BAMBA_KNOWN | {"attention_in_multiplier", "attention_out_multiplier", "embedding_multiplier", "key_multiplier", "lm_head_multiplier", "mlp_multipliers",
                                "ssm_in_multiplier", "ssm_multipliers", "ssm_out_multiplier", "mamba_norm_before_gate", "mamba_use_mlp", "mlp_expansion_factor"}


def _bamba_mixer(t: _KeyTracker, d: int, inner: Optional[int] = None) -> Mamba2Spec:
    """The Mamba-2 mixer of transformers' Bamba, which Granite 4 and Falcon-H1 share, by its ``mamba_*`` keys."""
    inner = inner or _positive(t, "mamba_expand", 2) * d
    heads = _positive(t, "mamba_n_heads", 128)
    head = t.get("mamba_d_head", "auto")
    head = inner // heads if head in ("auto", None) else head
    if type(head) is not int or head * heads != inner:
        raise ValueError(f"{t.section}mamba_d_head: {head!r} x mamba_n_heads {heads} is not the mixer's width {inner}")
    _refuse(t, mamba_proj_bias="biased Mamba-2 projections", projectors_bias="biased Mamba-2 projections")
    state = t.get("mamba_ssm_dtype", "float32")          # as for Nemotron-H: the reference recurrence computes in float32
    return Mamba2Spec(n_heads=heads, head_dim=head, state_size=_positive(t, "mamba_d_state", 256), n_groups=_positive(t, "mamba_n_groups", 1), conv_kernel=_positive(t, "mamba_d_conv", 4),
                      chunk_size=_positive(t, "mamba_chunk_size", 256), state_fmt=_fmt_from_dtype(state) or "", conv_bias=bool(t.get("mamba_conv_bias", True)),
                      out_norm=bool(t.get("mamba_rms_norm", True)))


def _parse_granite_hybrid(t: _KeyTracker) -> Dict[str, Any]:
    """Granite 4 (transformers/models/granitemoehybrid): a Mamba-2 or an attention mixer in each layer, then routed experts
    beside one dense SwiGLU MLP, or that MLP alone where the config has no experts. Its scalar multipliers are not counted."""
    d, n_layers, heads = (_positive(t, key) for key in ("hidden_size", "num_hidden_layers", "num_attention_heads"))
    if (norm := t.get("normalization_function", "rmsnorm")) != "rmsnorm":
        raise NotImplementedError(f"{t.section}normalization_function={norm!r} is not modelled")
    if (positions := t.get("position_embedding_type")) not in (None, "nope", "rope"):
        raise NotImplementedError(f"{t.section}position_embedding_type={positions!r} is not modelled")
    types = _per_layer(t, "layer_types", n_layers, ["mamba"] * n_layers)
    if bad := set(types[:n_layers]) - {"mamba", "attention"}:
        raise NotImplementedError(f"{t.section}layer_types: {sorted(bad)} is not modelled for Granite 4")
    hd, bias, act = _positive(t, "head_dim", d // heads), bool(t.get("attention_bias", False)), _activation(t)
    attention = AttentionSpec(kind="full", n_heads=heads, n_kv_heads=_positive(t, "num_key_value_heads", heads), head_dim=hd, q_bias=bias, k_bias=bias, v_bias=bias, o_bias=bias,
                              rotary_dim=hd if positions == "rope" else 0)
    mixers = {"attention": attention, "mamba": _bamba_mixer(t, d) if "mamba" in types else None}
    if "mamba" not in types:
        for key in list(t.data):
            if key.startswith("mamba_"):
                t.get(key)
    shared, experts = _positive(t, "shared_intermediate_size"), _count(t, "num_local_experts")
    mlp = (MLPSpec("moe", _positive(t, "intermediate_size"), n_experts=experts, top_k=_expert_top_k(t, experts), n_shared_experts=1, shared_intermediate=shared, activation=act)
           if experts else MLPSpec("dense", shared, activation=act))
    return _common(t, d, [LayerSpec(index=i, mixer=mixers[kind], mlp=mlp, n_hidden_norms=len(_LLAMA_LAYER_NORMS)) for i, kind in enumerate(types[:n_layers])],
                   tie_word_embeddings=bool(t.get("tie_word_embeddings", True)))


def _parse_falcon_h1(t: _KeyTracker) -> Dict[str, Any]:
    """Falcon-H1 (transformers/models/falcon_h1): Mamba-2 and attention read one normed input and their outputs are added,
    then a SwiGLU MLP. Its scalar multipliers are not counted."""
    d, n_layers, heads = (_positive(t, key) for key in ("hidden_size", "num_hidden_layers", "num_attention_heads"))
    _refuse(t, mlp_bias="biased Falcon-H1 MLPs")
    hd, bias = _positive(t, "head_dim", d // heads), bool(t.get("attention_bias", False))
    attention = AttentionSpec(kind="full", n_heads=heads, n_kv_heads=_positive(t, "num_key_value_heads", heads), head_dim=hd, q_bias=bias, k_bias=bias, v_bias=bias, o_bias=bias, rotary_dim=hd)
    mamba = _bamba_mixer(t, d, _count(t, "mamba_d_ssm") or None)
    chosen = t.get("attn_layer_indices")
    chosen = set(range(n_layers)) if chosen is None else set(chosen)
    mlp = MLPSpec("dense", _positive(t, "intermediate_size"), activation=_activation(t))
    return _common(t, d, [LayerSpec(index=i, mixer=attention if i in chosen else mamba, beside=mamba if i in chosen else None, mlp=mlp, n_hidden_norms=len(_LLAMA_LAYER_NORMS))
                          for i in range(n_layers)])


# ---------------------------------------------------------------------------------------------------------------------
# Quantized checkpoints
# ---------------------------------------------------------------------------------------------------------------------

# transformers module paths (after "layers.N.") -> builder weight keys; () = a parameter that is not a weight matrix.
MODULE_KEYS = tuple((path, keys) for path, keys in (
    ("self_attn.q_proj", ("gdn.in_proj_qkv", "attn.q_proj")), ("self_attn.k_proj", ("gdn.in_proj_qkv",)),
    ("self_attn.v_proj", ("gdn.in_proj_qkv",)), ("self_attn.b_proj", ("gdn.beta_proj",)),
    ("self_attn.f_a_proj", ("gdn.forget_a",)), ("self_attn.f_b_proj", ("gdn.forget_b",)),
    ("self_attn.g_a_proj", ("gdn.gate_a",)), ("self_attn.g_b_proj", ("gdn.gate_b",)),
    ("self_attn.g_proj", ("gdn.in_proj_z", "attn.gate_proj")), ("self_attn.o_proj", ("gdn.out_proj", "attn.o_proj")),
    ("self_attn.q_a_proj", ("attn.q_a_proj",)), ("self_attn.q_b_proj", ("attn.q_b_proj",)),
    ("self_attn.kv_a_proj_with_mqa", ("attn.kv_a_proj",)),
    ("self_attn.kv_b_proj", ("attn.k_b_proj", "attn.v_b_proj")),
    ("self_attn.indexer.wq_b", ("attn.indexer_q_proj",)), ("self_attn.indexer.wk", ("attn.indexer_k_proj",)),
    ("self_attn.indexer.weights_proj", ("attn.indexer_weights",)),
    ("self_attn.indexer.index_kpool_compress_gate", ("attn.indexer_pool",)),
    ("mlp.gate", ("moe.router",)), ("mlp.experts", ("moe.experts.gate_up", "moe.experts.down")),
    ("mlp.shared_experts.gate_proj", ("moe.shared.gate_up",)), ("mlp.shared_experts.up_proj", ("moe.shared.gate_up",)),
    ("mlp.shared_experts.down_proj", ("moe.shared.down",)), ("mlp.gate_proj", ("mlp.gate_up",)),
    ("mlp.up_proj", ("mlp.gate_up",)), ("mlp.down_proj", ("mlp.down",)),
    ("hc_attn_fn", ("attn_hc.proj",)), ("hc_ffn_fn", ("mlp_hc.proj",)),
    *((name, ()) for name in (
        "eh_proj", "enorm", "hnorm", "shared_head.norm", "hc_attn_base", "hc_attn_scale", "hc_ffn_base", "hc_ffn_scale",
        "input_layernorm", "post_attention_layernorm", "mlp.gate.e_score_correction_bias", "self_attn.A_log",
        "self_attn.dt_bias", "self_attn.o_norm", "self_attn.q_conv1d", "self_attn.k_conv1d", "self_attn.v_conv1d",
        "self_attn.kv_a_layernorm", "self_attn.q_a_layernorm", "self_attn.indexer.k_norm",
        "self_attn.indexer.k_norm.bias", "self_attn.indexer.index_kpool_compress_ape")),
))
MODEL_KEYS = (("lm_head", ("lm_head",)), ("embed_tokens", ("embed_tokens",)), ("norm", ()))
# Entries of the GLM lists that name no module of the released checkpoints (other builds' fused projections), or
# that repeat, as a bare substring, modules the same list spells out layer by layer.
UNUSED_MODULE_PATTERNS = frozenset((
    "attn_mha", "attn_mqa", "dt_bias", "hyper_connection", "mapping_proj", "router", "weights_proj", "visual"))
UNUSED_MODULE_SUFFIXES = (".self_attn.qkv_proj", ".self_attn.fused_qkvbfg_a_proj", ".self_attn.indexers_proj")
# Weight matrices that are bare parameters or explicitly kept in the model dtype by every FP8 release of these
# families (DeepSeek V3/V4, Kimi K2, GLM 5.x), so no FP8Linear replaces them.
FP8_KEPT_COMPONENTS = ("router", "indexer", "compressor", "hc")

# One module name per builder component, to test a compressed-tensors ignore list against.
_COMPONENT_MODULES = {
    "attn": ("model.layers.0.self_attn.o_proj",), "linear_attn": ("model.layers.0.self_attn.o_proj",),
    "indexer": ("model.layers.0.self_attn.indexer.wk",), "lm_head": ("lm_head",),
    "mlp": ("model.layers.0.mlp.up_proj",),
    "router": ("model.layers.0.mlp.gate", "model.layers.0.block_sparse_moe.gate"),
    "experts": ("model.layers.0.mlp.experts.0.up_proj", "model.layers.0.block_sparse_moe.experts.0.w1"),
    "shared_expert": ("model.layers.0.mlp.shared_experts.up_proj",
                      "model.layers.0.block_sparse_moe.shared_experts.up_proj"),
    "moe_latent": ("model.layers.0.block_sparse_moe.routed_expert_up_proj",),
}


def compressed_tensors_formats(qc: Mapping[str, Any]) -> Tuple[Dict[str, str], List[str]]:
    """Weight formats of a compressed-tensors checkpoint whose linear layers hold MXFP4 weights (Kimi K3)."""
    groups = qc.get("config_groups")
    if not isinstance(groups, Mapping) or len(groups) != 1:
        raise NotImplementedError("compressed-tensors checkpoints with more than one config group")
    group = next(iter(groups.values()))
    weights = group.get("weights") or {}
    if (group.get("format") or qc.get("format")) != "mxfp4-pack-quantized" or group.get("targets") != ["Linear"] or (
            weights.get("num_bits"), weights.get("type"), weights.get("group_size")) != (4, "float", 32):
        raise NotImplementedError(f"compressed-tensors format {group.get('format') or qc.get('format')!r}")
    if group.get("input_activations") or qc.get("kv_cache_scheme"):
        raise NotImplementedError("compressed-tensors activation or KV-cache quantization")
    ignore = [str(pattern) for pattern in qc.get("ignore") or ()]

    def ignored(module: str) -> bool:
        return any(re.match(p[3:], module) if p.startswith("re:") else p == module for p in ignore)

    quantized = [part for part, modules in _COMPONENT_MODULES.items() if not any(map(ignored, modules))]
    return ({part: "mxfp4" for part in quantized},
            [f"compressed-tensors checkpoint: MXFP4 weights in {', '.join(quantized) or 'no component'}, widened to the "
             "model dtype for the GEMM (no activation quantization)"])


# ---------------------------------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------------------------------


class Family:
    """One parser, the keys it knows not to change compute or bytes, and its multimodal wrapper's keys."""

    def __init__(self, parse: Callable[[_KeyTracker], Dict[str, Any]], known: Set[str], wrapper: Set[str] = frozenset()):
        self.parse, self.known, self.wrapper = parse, known, wrapper


FAMILIES: Dict[str, Family] = {
    "muse_glimmer": Family(_parse_muse_glimmer, _MUSE_KNOWN, _MUSE_WRAPPER),
    "kimi_linear": Family(_parse_kimi_linear, _KIMI_KNOWN | _GENERATION_KEYS, _KIMI_WRAPPER),
    "glm5_next": Family(_parse_glm5_next, _GLM_KNOWN, _GLM_WRAPPER),
    "nemotron_h": Family(_parse_nemotron_h, _NEMOTRON_KNOWN),
    "gemma4": Family(_parse_gemma4, _GEMMA4_KNOWN, _GEMMA4_WRAPPER),
    "phi3": Family(_parse_phi3, _PHI3_KNOWN),
    "olmo2": Family(_parse_olmo2, set()),
    "gpt_oss": Family(_parse_gpt_oss, _GPT_OSS_KNOWN),
    "granitemoehybrid": Family(_parse_granite_hybrid, _GRANITE_KNOWN),
    "falcon_h1": Family(_parse_falcon_h1, _FALCON_KNOWN),
    **{name: Family(lambda t, name=name: _parse_deepseek_latent(t, name), _DEEPSEEK_KNOWN)
       for name in ("deepseek_v2", "deepseek_v3", "deepseek_v32", "glm_moe_dsa")},
    **{name: Family(lambda t, name=name: _parse_deepseek_v4(t, name), _V4_KNOWN)
       for name in ("deepseek_v4", "deepseek_v41")},
}

# config model_type (wrapper or text section) -> family
SUPPORTED_MODEL_TYPES = {
    **{name: name for name in FAMILIES}, "muse_glimmer_text": "muse_glimmer", "kimi_k2": "deepseek_v3",
    "kimi_k3": "kimi_linear", "kimi_k31": "kimi_linear", "glm5_next_text": "glm5_next", "gemma4_text": "gemma4",
    "deepseek_v41_text": "deepseek_v41",
}
