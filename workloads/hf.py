"""Hugging Face ``config.json`` -> normalized :class:`ModelConfig`.

This module is the single place where model architecture facts enter the tool.
It reads a real ``config.json`` (plus ``hf_quant_config.json`` when the repo ships
one) and produces a :class:`ModelConfig` whose fields say, layer by layer, what
each block computes and stores. The workload builders (``workloads.builders``)
turn a ``ModelConfig`` plus a :class:`vlsr.ir.Scenario` into a
:class:`vlsr.ir.Workload`; they never look at model names.

Supported families (``model_type``)
-----------------------------------
* dense GQA decoders: ``llama`` (incl. SmolLM/SmolLM2), ``mistral``, ``qwen2``, ``qwen3``
* MoE decoders: ``qwen2_moe``, ``qwen3_moe``, ``mixtral``
* ``qwen3_next`` (Qwen3-Next): Gated DeltaNet + gated full attention + MoE with a gated shared expert
* ``qwen4_moe`` (Qwen4-35B-A3B): Gated DeltaNet + Qwen Sparse Attention with a
  compressed-key indexer, 256-expert MoE with a gated shared expert, 4-stream gated
  residual ("hyper-connections"), a per-layer n-gram embedding table (PLE) and an MTP layer
* ``inkling2_loop`` (Thinking Machines Inkling 2 Mini): looped core layers, sliding +
  full attention with output gates, relative-position bias, attention sinks, short
  convolutions, block attention residuals, loop message gates, NVFP4/MXFP8 experts

Unknown fields
--------------
Every key of the parsed config sections is either consumed, or listed in a
per-family allowlist of keys known not to change FLOPs or bytes (token ids,
initializer ranges, dropout, rope base, ...). Any other key raises
:class:`UnknownConfigFieldWarning` (``strict=False``, the default) or
:class:`UnknownConfigFieldError` (``strict=True``), and is recorded in
``ModelConfig.provenance["unrecognized_fields"]``. Settings that are understood
but not modelled (e.g. a variable-loop Inkling) raise ``NotImplementedError``.
"""

from __future__ import annotations

import hashlib
from http import HTTPStatus
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

__all__ = [
    "IndexerSpec",
    "AttentionSpec",
    "LinearAttentionSpec",
    "MLPSpec",
    "HyperConnectionSpec",
    "NgramEmbeddingSpec",
    "LoopSpec",
    "AttnResidualSpec",
    "LayerSpec",
    "ModelConfig",
    "UnknownConfigFieldWarning",
    "UnknownConfigFieldError",
    "load_config",
    "config_from_dict",
]


class UnknownConfigFieldWarning(UserWarning):
    """A config key that the parser does not know; it may change compute or bytes."""


class UnknownConfigFieldError(ValueError):
    """Raised instead of :class:`UnknownConfigFieldWarning` when ``strict=True``."""


# HF dtype strings -> IR NumberFormat names
_HF_DTYPE_TO_FMT = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "half": "fp16", "float": "fp32",
    "float8_e4m3fn": "fp8_e4m3", "float8_e5m2": "fp8_e5m2",
}
# hf_quant_config.json compute_dtype -> IR NumberFormat names
_QUANT_DTYPE_TO_FMT = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
    "nvfp4": "nvfp4", "mxfp8": "mxfp8", "mxfp4": "mxfp4", "fp8": "fp8_e4m3",
}


# Structural facts of the reference implementations, written as the module names they count
# (transformers/models/<family>/modeling_*.py); counts are len() of these tuples.
_QKV = ("q", "k", "v")
_LLAMA_LAYER_NORMS = ("input_layernorm", "post_attention_layernorm")
_QWEN4_PLE_NORMS = ("norm_key", "norm_query", "norm_conv")                       # Qwen4MoeTextPLELayer
_INKLING_SLIDING_NORMS = ("input_layernorm", "post_attention_layernorm")       # checkpoint: attn_norm, mlp_norm
_INKLING_FULL_NORMS = ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm", "post_attention_layernorm")
_INKLING_MESSAGE_TARGETS = ("q", "k", "v", "mlp")                              # Inkling2Loop*LoopDecoderLayer gates

# --------------------------------------------------------------------------------------
# Specs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexerSpec:
    """Sparse-attention indexer (Qwen4 QSA): scores compressed key groups, selects a token budget.

    Per query it scores ``ceil(S / compress_ratio)`` compressed keys with ``n_heads`` heads of
    ``head_dim``; the attention then reads ``budget_tokens`` (+ up to ``compress_ratio - 1``
    tail tokens) of the full K/V cache.
    """

    n_heads: int
    n_kv_heads: int
    head_dim: int
    compress_ratio: int
    budget_tokens: int
    qk_norm: bool = True


@dataclass(frozen=True)
class AttentionSpec:
    """Softmax attention block (projections, cache and score/value products)."""

    kind: str                      # "full" | "sliding" | "sparse_indexed"
    n_heads: int
    n_kv_heads: int
    head_dim: int
    window: Optional[int] = None   # sliding window (tokens); None = global
    q_bias: bool = False
    k_bias: bool = False
    v_bias: bool = False
    o_bias: bool = False
    qk_norm: bool = False          # per-head RMSNorm weights on q and k (Qwen3/Qwen4)
    # Output gate: "fused_q" = q_proj emits 2x (query | gate) (Qwen4 QSA);
    # "separate" = gate_proj d -> H*hd (Inkling). Both apply sigmoid(gate) * attn_out.
    output_gate: Optional[str] = None
    rotary_dim: int = 0
    # Inkling extras
    rel_bias_dim: int = 0          # d_rel: per-head relative states mixed into a [d_rel, rel_extent] bank
    rel_extent: int = 0
    sinks: bool = False            # per-head sink logit projected from the hidden state
    q_clip_scale: bool = False     # learned [H, hd] scale before L2 clip
    kv_short_conv: int = 0         # causal depthwise conv kernel on K and V (0 = none)
    kv_short_conv_dynamic: bool = False  # taps = static + per-token projection (Inkling full layers)
    separate_qkv_inputs: bool = False    # q, k, v read different hidden states (Inkling full layers)
    indexer: Optional[IndexerSpec] = None


@dataclass(frozen=True)
class LinearAttentionSpec:
    """Gated DeltaNet block (Qwen3-Next / Qwen4 ``linear_attention`` layers)."""

    n_qk_heads: int
    n_v_heads: int
    k_head_dim: int
    v_head_dim: int
    conv_kernel: int
    state_fmt: str                 # recurrent-state storage format from the config (mamba_ssm_dtype)
    gate_act: str                  # activation of the output gate in the gated RMSNorm ("sigmoid" | "silu")
    output_gate: bool = True       # in_proj_z + gated RMSNorm

    @property
    def state_elems_per_seq(self) -> int:
        return self.n_v_heads * self.k_head_dim * self.v_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.n_qk_heads * self.k_head_dim + self.n_v_heads * self.v_head_dim


@dataclass(frozen=True)
class MLPSpec:
    """Dense FFN or MoE block."""

    kind: str                      # "dense" | "moe"
    intermediate: int              # dense FFN width, or per-expert width for MoE
    gated: bool = True             # gate+up+down (SwiGLU) vs up+down
    bias: bool = False
    n_experts: int = 0
    top_k: int = 0
    router_bias: bool = False
    n_shared_experts: int = 0
    shared_intermediate: int = 0
    shared_gate: bool = False      # sigmoid gate on the shared expert (Qwen2-MoE/Qwen4)
    activation: str = "silu"       # hidden_act
    router_score: str = "softmax"  # "softmax" (Qwen/Mixtral) | "sigmoid" (scoring_func)
    act_softcap: bool = False      # tanh softcaps on gate and up (mlp_gate_softcap / mlp_up_softcap)


@dataclass(frozen=True)
class HyperConnectionSpec:
    """Multi-stream gated residual (Qwen4 ``hc_count`` / ``hc_lowrank``).

    The residual state is ``n_streams * hidden`` wide. Before each attention / MoE block a
    low-rank gate mixes the streams into one input; after the block every stream adds a
    learned per-stream scale of the output.
    """

    n_streams: int
    lowrank: int


@dataclass(frozen=True)
class NgramEmbeddingSpec:
    """Hashed n-gram embedding table read by gather (Qwen4 PLE, DeepSeek Engram-style)."""

    layer: int                     # 0-based decoder layer that owns it
    n_rows: int                    # padded table rows
    row_dim: int
    rows_per_token: int            # gathers per token (ngram heads)
    embed_dim: int                 # concatenated width = rows_per_token * row_dim
    key_out: int                   # key_proj output width (n_streams * hidden)
    value_out: int                 # value_proj output width (hidden)
    conv_kernel: int
    conv_dilation: int
    n_norms: int                   # RMSNorm weight vectors, each key_out wide (reference: key, query, conv)
    ngram_size: int                # n-grams of order 2..ngram_size are hashed
    heads_per_ngram: int

    @property
    def context_tokens(self) -> int:  # token ids kept per sequence
        return self.ngram_size - 1

    @property
    def table_params(self) -> int:
        return self.n_rows * self.row_dim


@dataclass(frozen=True)
class LoopSpec:
    """Looped core: layers ``[start, end)`` run ``passes`` times with shared weights."""

    start: int
    end: int
    passes: int
    gate_rank: int                 # message-gate rank
    n_message_gates: int           # message gates per core layer (reference: q, k, v, mlp)
    message_queries_per_layer: int # learned message queries per core layer (one per gate)
    query_fmt: str = "fp32"        # message queries are float32 parameters in the reference implementation


@dataclass(frozen=True)
class AttnResidualSpec:
    """Block attention residuals (Inkling): inputs are learned softmax mixes of block outputs."""

    block_size: int                # n_layers_per_attn_res_block
    query_fmt: str = "fp32"        # residual queries are float32 parameters in the reference implementation


@dataclass(frozen=True)
class LayerSpec:
    index: int
    mixer: Union[AttentionSpec, LinearAttentionSpec]
    mlp: MLPSpec
    n_hidden_norms: int            # hidden-size RMSNorm weight vectors owned by the layer
    residual_convs: int = 0        # post-attention / post-MLP depthwise convs on the hidden state
    residual_conv_kernel: int = 0
    ngram: Optional[NgramEmbeddingSpec] = None
    hyper_connection: bool = False
    attn_res_queries: int = 0      # d-sized fp32 query vectors (attention_input + mlp_input)
    looped: bool = False

    @property
    def is_linear_attention(self) -> bool:
        return isinstance(self.mixer, LinearAttentionSpec)


def _score_vocab_size(vocab_size: int, score_width: int, prefix: str = "") -> int:
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError(f"{prefix}vocab_size must be a positive integer; got {vocab_size!r}")
    if type(score_width) is not int or not 0 < score_width <= vocab_size:
        raise ValueError(f"{prefix}unpadded_vocab_size must be a positive integer no greater than "
                         f"{prefix}vocab_size ({vocab_size}); got {score_width!r}")
    return score_width


@dataclass(frozen=True)
class ModelConfig:
    """Normalized, model-name-free description of a decoder LM.

    ``layers`` holds one :class:`LayerSpec` per *stored* decoder layer; ``schedule`` is the
    execution order as ``(layer_index, pass_index)`` pairs (loops unrolled).
    ``checkpoint_formats`` maps a component key (``"experts"``, ``"experts@3"``, ...) to the
    storage format found in the checkpoint; ``weight_format()`` resolves it.
    """

    name: str
    model_type: str
    hidden_size: int
    vocab_size: int
    tie_word_embeddings: bool
    layers: Tuple[LayerSpec, ...]
    schedule: Tuple[Tuple[int, int], ...]
    weight_dtype: Optional[str] = None           # config torch_dtype (None: not declared; precision must be given)
    embedding_norm: bool = False
    final_norm: bool = True
    hyper_connections: Optional[HyperConnectionSpec] = None
    loop: Optional[LoopSpec] = None
    attn_residual: Optional[AttnResidualSpec] = None
    logit_softcap: Optional[float] = None
    unpadded_vocab_size: Optional[int] = None
    max_position_embeddings: Optional[int] = None
    conv_state_fmt: Optional[str] = None         # None = activation format
    checkpoint_formats: Mapping[str, str] = field(default_factory=dict)
    checkpoint_compute_formats: Mapping[str, str] = field(default_factory=dict)
    # transformers fine-grained FP8 checkpoints (quant_method "fp8"): how its FP8Linear / FP8Experts run the weights
    # stored in ``fmt``: {"fmt", "block_n", "block_k" (None = per-tensor weight scale), "activation_scheme"}.
    fp8_linear: Optional[Mapping[str, Any]] = None
    # Modules stored in the checkpoint that text decoding does not execute (counted only).
    mtp_params: int = 0
    mtp_layers: int = 0
    vision_params: int = 0
    provenance: Mapping[str, Any] = field(default_factory=dict)

    # ---- convenience -------------------------------------------------------------------
    @property
    def score_vocab_size(self) -> int:
        """Number of valid output scores, bounded by the stored vocabulary."""
        width = self.vocab_size if self.unpadded_vocab_size is None else self.unpadded_vocab_size
        return _score_vocab_size(self.vocab_size, width)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def n_streams(self) -> int:
        return self.hyper_connections.n_streams if self.hyper_connections else 1

    @property
    def is_moe(self) -> bool:
        return any(l.mlp.kind == "moe" for l in self.layers)

    def weight_format(self, component: str, layer: Optional[int] = None, key: Optional[str] = None) -> str:
        """Checkpoint storage format of a weight matrix: the most specific entry of ``checkpoint_formats`` among
        ``key@layer``, ``key``, ``component@layer``, ``component``, ``__linear__`` (the default of a quantization
        method that converts every linear layer), then the model dtype. ``key`` is the builder's weight key
        (e.g. ``"attn.q_proj"``)."""
        f = self.checkpoint_formats
        for cand in ((f"{key}@{layer}" if key and layer is not None else None), key,
                     (f"{component}@{layer}" if layer is not None else None), component):
            if cand is not None and cand in f:
                return f[cand]
        fmt = f.get("__linear__", self.weight_dtype) if component not in _NEVER_LINEAR_QUANTIZED else self.weight_dtype
        if fmt is None:
            raise ValueError(f"{self.name}: config declares no torch_dtype and no quantization for {component!r}; "
                             "set Scenario.precision.weights")
        return fmt

    def compute_format(self, component: str, layer: Optional[int] = None) -> Optional[str]:
        """Checkpoint compute format (from hf_quant_config) or None if not specified."""
        if layer is not None:
            key = f"{component}@{layer}"
            if key in self.checkpoint_compute_formats:
                return self.checkpoint_compute_formats[key]
        return self.checkpoint_compute_formats.get(component)

    # ---- parameter accounting ----------------------------------------------------------
    def param_breakdown(self) -> Dict[str, int]:
        """Parameters of the text decoder by component (stored tensors, each counted once)."""
        return _param_breakdown(self)

    def text_params(self) -> int:
        return sum(self.param_breakdown().values())

    def total_params(self) -> int:
        """Text decoder + MTP + vision encoder (what the checkpoint stores)."""
        return self.text_params() + self.mtp_params + self.vision_params


# --------------------------------------------------------------------------------------
# Parameter accounting (one formula per spec; the builder's tensors must agree with it)
# --------------------------------------------------------------------------------------


def attention_params(a: AttentionSpec, d: int) -> Dict[str, int]:
    q_out = a.n_heads * a.head_dim
    kv_out = a.n_kv_heads * a.head_dim
    out: Dict[str, int] = {}
    out["q_proj"] = d * q_out * (2 if a.output_gate == "fused_q" else 1) + (q_out if a.q_bias else 0)
    out["k_proj"] = d * kv_out + (kv_out if a.k_bias else 0)
    out["v_proj"] = d * kv_out + (kv_out if a.v_bias else 0)
    out["o_proj"] = q_out * d + (d if a.o_bias else 0)
    if a.output_gate == "separate":
        out["gate_proj"] = d * q_out
    vec = 0
    if a.qk_norm:
        vec += 2 * a.head_dim
    if a.q_clip_scale:
        vec += a.n_heads * a.head_dim
    if a.rel_bias_dim:
        out["rel_proj"] = d * a.n_heads * a.rel_bias_dim
        vec += a.rel_bias_dim * a.rel_extent + a.n_heads * a.rel_bias_dim
    if a.sinks:
        out["sink_proj"] = d * a.n_heads
    if a.kv_short_conv:
        if a.kv_short_conv_dynamic:
            vec += 2 * a.kv_short_conv * kv_out
            out["kv_conv_proj"] = 2 * d * a.n_kv_heads * a.kv_short_conv
        else:
            vec += 2 * kv_out * a.kv_short_conv
    if a.indexer is not None:
        ix = a.indexer
        out["indexer_proj"] = d * (ix.n_heads + ix.n_kv_heads) * ix.head_dim
        if ix.qk_norm:
            vec += 2 * ix.head_dim
    out["attn_vectors"] = vec
    return out


def linear_attention_params(g: LinearAttentionSpec, d: int) -> Dict[str, int]:
    vdim = g.n_v_heads * g.v_head_dim
    out = {
        "in_proj_qkv": d * g.conv_dim,
        "in_proj_ab": 2 * d * g.n_v_heads,
        "out_proj": vdim * d,
        "gdn_vectors": g.conv_dim * g.conv_kernel + 2 * g.n_v_heads + g.v_head_dim,
    }
    if g.output_gate:
        out["in_proj_z"] = d * vdim
    return out


def mlp_params(m: MLPSpec, d: int) -> Dict[str, int]:
    n_mats = 3 if m.gated else 2
    if m.kind == "dense":
        b = (2 * m.intermediate + d if m.gated else m.intermediate + d) if m.bias else 0
        return {"mlp": n_mats * d * m.intermediate + b}
    out = {
        "experts": m.n_experts * n_mats * d * m.intermediate,
        "router": m.n_experts * d + (m.n_experts if m.router_bias else 0),
    }
    if m.n_shared_experts:
        out["shared_expert"] = m.n_shared_experts * n_mats * d * m.shared_intermediate
        if m.shared_gate:
            out["shared_expert"] += d
    return out


def hyper_connection_params(hc: HyperConnectionSpec, d: int, with_inject: bool = True) -> int:
    w = hc.n_streams * d
    return w + 2 * w * hc.lowrank + (hc.n_streams * w if with_inject else 0)


def ngram_params(ng: NgramEmbeddingSpec) -> Dict[str, int]:
    return {
        "ngram_table": ng.table_params,
        "ngram_proj": ng.embed_dim * ng.key_out + ng.embed_dim * ng.value_out,
        "ngram_vectors": ng.n_norms * ng.key_out + ng.key_out * ng.conv_kernel,
    }


def layer_params(cfg: ModelConfig, layer: LayerSpec) -> Dict[str, int]:
    d = cfg.hidden_size
    out: Dict[str, int] = {}

    def add(k: str, v: int) -> None:
        out[k] = out.get(k, 0) + int(v)

    mix = (linear_attention_params(layer.mixer, d) if isinstance(layer.mixer, LinearAttentionSpec)
           else attention_params(layer.mixer, d))
    for k, v in mix.items():
        add(k, v)
    for k, v in mlp_params(layer.mlp, d).items():
        add(k, v)
    add("norms", layer.n_hidden_norms * d)
    if layer.residual_convs:
        add("residual_convs", layer.residual_convs * d * layer.residual_conv_kernel)
    if layer.hyper_connection and cfg.hyper_connections is not None:
        add("hyper_connections", 2 * hyper_connection_params(cfg.hyper_connections, d))
    if layer.ngram is not None:
        for k, v in ngram_params(layer.ngram).items():
            add(k, v)
    if layer.attn_res_queries:
        add("attn_res_queries", layer.attn_res_queries * d)
    if layer.looped and cfg.loop is not None:
        lp = cfg.loop
        add("loop_message_gates", lp.n_message_gates * (lp.gate_rank * 2 * d + 2 * d * lp.gate_rank))
        add("loop_message_queries", lp.message_queries_per_layer * d)
    return out


def _param_breakdown(cfg: ModelConfig) -> Dict[str, int]:
    d = cfg.hidden_size
    out: Dict[str, int] = {"embed_tokens": cfg.vocab_size * d}
    if not cfg.tie_word_embeddings:
        out["lm_head"] = cfg.vocab_size * d
    vec = (d if cfg.embedding_norm else 0) + (d if cfg.final_norm else 0)
    if cfg.attn_residual is not None:
        vec += d  # output query of the final block residual
    out["model_vectors"] = vec
    if cfg.hyper_connections is not None:
        out["hyper_connections"] = hyper_connection_params(cfg.hyper_connections, d, with_inject=False)
    for layer in cfg.layers:
        for k, v in layer_params(cfg, layer).items():
            out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v}


# --------------------------------------------------------------------------------------
# Strict key accounting
# --------------------------------------------------------------------------------------

# Keys that never change FLOPs or bytes of a decode/prefill/train step.
_COMMON_IGNORABLE = {
    "architectures", "model_type", "bos_token_id", "eos_token_id", "pad_token_id", "initializer_range",
    "rms_norm_eps", "layer_norm_eps", "use_cache", "transformers_version", "attention_dropout",
    "hidden_dropout", "rope_theta", "rope_scaling", "rope_parameters", "rope_interleaved", "output_router_logits",
    "router_aux_loss_coef", "router_z_loss_coef", "is_llama_config", "pretraining_tp", "_name_or_path",
    "auto_map", "initializer_factor", "partial_rotary_factor", "embd_pdrop", "resid_pdrop", "attn_pdrop",
    "torch_dtype", "dtype", "max_position_embeddings", "tie_word_embeddings", "hidden_act",
    "router_jitter_noise", "use_qk_norm", "seed", "image_token_id", "video_token_id",
    "vision_start_token_id", "vision_end_token_id", "vision_token_id", "language_model_only",
    "max_window_layers", "num_hidden_layers", "hidden_size", "vocab_size", "model_max_length",
    "quantization_config",   # parsed by config_from_dict (formats per weight), wherever it sits
}


class _KeyTracker:
    def __init__(self, data: Mapping[str, Any], section: str, ignorable: Iterable[str]):
        self.data = dict(data)
        self.section = section
        self.used: Set[str] = set()
        self.defaults: Dict[str, Any] = {}
        self.ignorable = set(ignorable) | _COMMON_IGNORABLE
        # Unsloth marks saved checkpoints with this boolean metadata flag.
        if type(self.data.get("unsloth_fixed")) is bool:
            self.ignorable.add("unsloth_fixed")

    def get(self, key: str, default: Any = None) -> Any:
        self.used.add(key)
        if key not in self.data and default is not None:
            # a documented default of the reference config class; recorded in provenance
            self.defaults[f"{self.section}{key}"] = default
        return self.data.get(key, default)

    def req(self, key: str) -> Any:
        self.used.add(key)
        if key not in self.data:
            raise ValueError(f"{self.section}: required config field {key!r} is missing")
        return self.data[key]

    def has(self, key: str) -> bool:
        return key in self.data

    def unknown(self) -> List[str]:
        return sorted(f"{self.section}{k}" for k in self.data if k not in self.used and k not in self.ignorable)


def _report_unknown(unknown: List[str], strict: bool, model_type: str) -> None:
    if not unknown:
        return
    msg = (f"{model_type}: config fields not understood by workloads.hf (they may change compute or bytes "
           f"and are NOT modelled): {', '.join(unknown)}")
    if strict:
        raise UnknownConfigFieldError(msg)
    warnings.warn(msg, UnknownConfigFieldWarning, stacklevel=4)


def _fmt_from_dtype(s: Optional[str]) -> Optional[str]:
    """IR format of an HF dtype string; None when the config does not declare one."""
    if s is None:
        return None
    s = str(s).replace("torch.", "")
    if s not in _HF_DTYPE_TO_FMT:
        raise ValueError(f"unsupported dtype {s!r}")
    return _HF_DTYPE_TO_FMT[s]


# --------------------------------------------------------------------------------------
# Family parsers
# --------------------------------------------------------------------------------------


# Config-class defaults of transformers (5.27.0) that decide which layers get a sliding window.
_MISTRAL_SLIDING_WINDOW = 4096          # MistralConfig.sliding_window
_QWEN_SLIDING_WINDOW = 4096             # Qwen2/Qwen3/Qwen2Moe/Qwen3MoeConfig.sliding_window (used only when enabled)
_QWEN_MAX_WINDOW_LAYERS = 28            # Qwen2/Qwen3/Qwen2MoeConfig.max_window_layers


def _layer_windows(t: "_KeyTracker", model_type: str, n_layers: int) -> List[Optional[int]]:
    """Per-layer sliding window, following each transformers architecture's own rule (transformers 5.27.0):

    * ``mistral``: ``sliding_window`` (class default 4096 when the key is absent; ``null`` disables it) on EVERY layer;
      the attention reads ``config.sliding_window`` at call time and the cache builds sliding layers for all of them.
    * ``mixtral``: the same, with class default ``None``.
    * ``qwen3_moe``: ``sliding_window`` on every layer when ``use_sliding_window`` (default False), else none.
    * ``qwen2`` / ``qwen3``: when ``use_sliding_window``: layers with index ``>= max_window_layers`` (default 28).
    * ``qwen2_moe``: when ``use_sliding_window``: EVEN layers with index ``< max_window_layers`` (default 28) -- the
      reverse of qwen2's rule, as ``Qwen2MoeConfig.__post_init__`` builds ``layer_types``.
    * ``llama``: no sliding window.

    An explicit ``layer_types`` is honoured by qwen2 / qwen3 / qwen2_moe (whose attention reads it); a sliding entry gets
    the window only when ``use_sliding_window`` enables it, as ``config.sliding_window`` is cleared otherwise. Mistral,
    Mixtral and Qwen3-MoE configs have no ``layer_types`` field (their attention ignores it), so one is refused.
    """
    layer_types = t.get("layer_types")
    if layer_types is not None and len(layer_types) != n_layers:
        raise ValueError(f"layer_types has {len(layer_types)} entries for {n_layers} layers")
    if model_type in ("mistral", "mixtral", "qwen3_moe", "llama"):
        if layer_types is not None and any(x != "full_attention" for x in layer_types):
            raise NotImplementedError(f"{model_type}: layer_types {sorted(set(layer_types))} is not a field of this "
                                      "transformers config (its attention ignores it); not modelled")
        if model_type == "llama":
            return [None] * n_layers
        if model_type == "mistral":
            w = t.get("sliding_window", _MISTRAL_SLIDING_WINDOW)     # an explicit null stays None
        elif model_type == "mixtral":
            w = t.get("sliding_window")
        else:
            w = t.get("sliding_window", _QWEN_SLIDING_WINDOW) if bool(t.get("use_sliding_window", False)) else None
        return [int(w) if w else None for _ in range(n_layers)]
    if model_type not in ("qwen2", "qwen3", "qwen2_moe"):
        raise NotImplementedError(f"sliding-window rule for model_type {model_type!r}")
    use = bool(t.get("use_sliding_window", False))
    w = t.get("sliding_window", _QWEN_SLIDING_WINDOW) if use else None
    w = int(w) if w else None
    if layer_types is None:
        if not use:
            return [None] * n_layers
        mwl = int(t.get("max_window_layers", _QWEN_MAX_WINDOW_LAYERS))
        if model_type == "qwen2_moe":
            layer_types = ["sliding_attention" if (i % 2 == 0 and i < mwl) else "full_attention" for i in range(n_layers)]
        else:
            layer_types = ["sliding_attention" if (w is not None and i >= mwl) else "full_attention"
                           for i in range(n_layers)]
    out: List[Optional[int]] = []
    for lt in layer_types:
        if lt not in ("full_attention", "sliding_attention"):
            raise NotImplementedError(f"layer type {lt!r} is not supported for this model family")
        out.append(w if lt == "sliding_attention" else None)
    return out


def _validate_expert_count(t: _KeyTracker, key: str, value, *, allow_zero=False) -> int:
    minimum = int(not allow_zero)
    if type(value) is not int or value < minimum:
        raise ValueError(f"workload.model.{t.section}{key}: expected an integer at least {minimum} (got {value!r})")
    return value


def _expert_count(t: _KeyTracker, key: str, *, allow_zero=False) -> int:
    return _validate_expert_count(t, key, t.get(key), allow_zero=allow_zero)


def _expert_top_k(t: _KeyTracker, experts: int) -> int:
    value = t.get("num_experts_per_tok")
    if type(value) is not int or not 1 <= value <= experts:
        raise ValueError(f"workload.model.{t.section}num_experts_per_tok: expected an integer "
                         f"from 1 to {experts} (got {value!r})")
    return value


ROUTED_GEOMETRY = {
    **dict.fromkeys(("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                     "head_dim", "vocab_size", "unpadded_vocab_size", "intermediate_size",
                     "moe_intermediate_size", "decoder_sparse_step", "num_local_experts",
                     "full_attention_interval", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim",
                     "indexer_compress_ratio", "indexer_budget", "linear_num_key_heads",
                     "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                     "linear_conv_kernel_dim", "hc_count", "hc_lowrank", "ngram_size", "heads_per_ngram",
                     "ple_embed_dim", "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by",
                     "ple_conv_kernel_size"), 1),
    **dict.fromkeys(("shared_expert_intermediate_size", "num_experts",
                     "max_window_layers", "mtp_num_hidden_layers"), 0),
}


def _validate_routed_geometry(text, prefix):
    for key, value in text.items():
        path = f"workload.model.{prefix}{key}"
        if key in ROUTED_GEOMETRY:
            minimum = ROUTED_GEOMETRY[key]
            if type(value) is not int or value < minimum:
                raise ValueError(f"{path}: expected an integer at least {minimum} (got {value!r})")
        elif key in ("max_position_embeddings", "sliding_window") and value is not None:
            if type(value) is not int or value < 1:
                raise ValueError(f"{path}: expected a positive integer or null")
        elif key in ("mlp_only_layers", "ple_layer_ids") and value is not None:
            minimum = int(key == "ple_layer_ids")
            if (not isinstance(value, list) or any(type(i) is not int or i < minimum for i in value)
                    or len(set(value)) != len(value)):
                raise ValueError(f"{path}: expected distinct integer layer IDs at least {minimum}")
        elif key == "layer_types" and value is not None:
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ValueError(f"{path}: expected a list of attention type names")
        elif key in ("attention_bias", "qkv_bias", "mlp_bias", "use_sliding_window", "norm_topk_prob",
                     "tie_word_embeddings", "mtp_use_dedicated_embeddings"):
            if type(value) is not bool:
                raise ValueError(f"{path}: expected a boolean")
        elif key == "partial_rotary_factor":
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError(f"{path}: expected a number in (0, 1]")


def _parse_dense_or_moe(t: _KeyTracker, model_type: str) -> Dict[str, Any]:
    d = int(t.req("hidden_size"))
    n_layers = int(t.req("num_hidden_layers"))
    n_heads = int(t.req("num_attention_heads"))
    n_kv = int(t.get("num_key_value_heads", n_heads) or n_heads)
    head_dim = int(t.get("head_dim") or d // n_heads)
    act = str(t.get("hidden_act", "silu"))
    if act not in ("silu", "swish", "gelu", "gelu_pytorch_tanh", "gelu_new"):
        raise NotImplementedError(f"{model_type}: hidden_act {act!r}")

    # attention biases differ by family (transformers 5.27.0 attention modules):
    # llama, qwen3, qwen3_moe: q/k/v/o_proj all take bias=config.attention_bias;
    # qwen2: q/k/v bias=True (hard-coded), o_proj none; qwen2_moe: q/k/v bias=config.qkv_bias (default True), o none;
    # mistral, mixtral: no projection bias (their configs have no attention_bias field).
    if model_type == "qwen2":
        qkv_bias, o_bias = True, False
    elif model_type == "qwen2_moe":
        qkv_bias, o_bias = bool(t.get("qkv_bias", True)), False
    elif model_type in ("mistral", "mixtral"):
        qkv_bias = o_bias = False
    else:
        qkv_bias = o_bias = bool(t.get("attention_bias", False))
    qk_norm = model_type in ("qwen3", "qwen3_moe")
    mlp_bias = bool(t.get("mlp_bias", False))

    windows = _layer_windows(t, model_type, n_layers)
    # rotary dims: head_dim unless the config declares a partial rotary factor
    rot = int(head_dim * float(t.get("partial_rotary_factor"))) if t.has("partial_rotary_factor") else head_dim

    # MLP / MoE
    mlp_specs: List[MLPSpec] = []
    if model_type in ("qwen2_moe", "qwen3_moe"):
        n_exp = _expert_count(t, "num_experts", allow_zero=True)
        top_k = _expert_top_k(t, n_exp) if n_exp else _expert_count(t, "num_experts_per_tok", allow_zero=True)
        moe_ff = int(t.req("moe_intermediate_size"))
        dense_ff = int(t.get("intermediate_size") or 0)
        # decoder_sparse_step: MoE every `step` layers; absent = every layer is MoE
        step = int(t.get("decoder_sparse_step")) if t.has("decoder_sparse_step") else None
        mlp_only = set(t.get("mlp_only_layers") or [])
        t.get("norm_topk_prob")
        sh_ff = int(t.get("shared_expert_intermediate_size", 0) or 0)
        for i in range(n_layers):
            if i in mlp_only or not n_exp or (step is not None and (i + 1) % step):
                mlp_specs.append(MLPSpec("dense", dense_ff, gated=True, bias=mlp_bias, activation=act))
            else:
                mlp_specs.append(MLPSpec("moe", moe_ff, gated=True, n_experts=n_exp, top_k=top_k,
                                         n_shared_experts=1 if sh_ff else 0, shared_intermediate=sh_ff,
                                         shared_gate=bool(sh_ff), activation=act, router_score="softmax"))
    elif model_type == "mixtral":
        n_exp = _expert_count(t, "num_local_experts")
        top_k = _expert_top_k(t, n_exp)
        ff = int(t.req("intermediate_size"))
        mlp_specs = [MLPSpec("moe", ff, gated=True, n_experts=n_exp, top_k=top_k, activation=act,
                             router_score="softmax") for _ in range(n_layers)]
    else:
        ff = int(t.req("intermediate_size"))
        mlp_specs = [MLPSpec("dense", ff, gated=True, bias=mlp_bias, activation=act) for _ in range(n_layers)]

    layers = []
    for i in range(n_layers):
        attn = AttentionSpec(
            kind="sliding" if windows[i] else "full", n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim,
            window=windows[i], q_bias=qkv_bias, k_bias=qkv_bias, v_bias=qkv_bias, o_bias=o_bias,
            qk_norm=qk_norm, rotary_dim=rot,
        )
        layers.append(LayerSpec(index=i, mixer=attn, mlp=mlp_specs[i], n_hidden_norms=len(_LLAMA_LAYER_NORMS)))
    tie = bool(t.get("tie_word_embeddings", False))
    return dict(hidden_size=d, tie_word_embeddings=tie, layers=tuple(layers),
                schedule=tuple((i, 0) for i in range(n_layers)), final_norm=True,
                max_position_embeddings=t.get("max_position_embeddings"))


_DENSE_OR_MOE_KNOWN = {
    "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "attention_bias", "mlp_bias",
    "sliding_window", "use_sliding_window", "layer_types", "num_experts", "num_experts_per_tok",
    "moe_intermediate_size", "decoder_sparse_step", "mlp_only_layers", "norm_topk_prob",
    "shared_expert_intermediate_size", "num_local_experts", "qkv_bias",
}


def _nth_prime_after(start: int, count: int) -> int:
    def is_prime(v: int) -> bool:
        if v < 2:
            return False
        if v % 2 == 0:
            return v == 2
        for div in range(3, math.isqrt(v) + 1, 2):
            if v % div == 0:
                return False
        return True

    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def _qwen4_ngram_rows(base: int, n_heads: int, ple_layer_index: int, divisor: int) -> int:
    total = 0
    for h in range(n_heads):
        total += _nth_prime_after(base - 1, ple_layer_index * n_heads + h + 1)
    return int(math.ceil(total / divisor) * divisor)


def _qwen4_layer_specs(t: _KeyTracker, layer_types: Sequence[str], state_fmt: str,
                       ple_ids: Sequence[int]) -> Tuple[List[LayerSpec], int]:
    d = int(t.req("hidden_size"))
    n_heads = int(t.req("num_attention_heads"))
    n_kv = int(t.req("num_key_value_heads"))
    head_dim = int(t.req("head_dim"))
    gate_type = t.get("output_gate_type")
    if gate_type not in (None, "sigmoid"):
        raise NotImplementedError(f"qwen4_moe output_gate_type={gate_type!r}")
    rot = int(head_dim * float(t.get("partial_rotary_factor"))) if t.has("partial_rotary_factor") else head_dim
    indexer = IndexerSpec(
        n_heads=int(t.req("indexer_n_heads")), n_kv_heads=int(t.req("indexer_kv_heads")),
        head_dim=int(t.req("indexer_head_dim")), compress_ratio=int(t.req("indexer_compress_ratio")),
        budget_tokens=int(t.req("indexer_budget")),
    )
    gdn = LinearAttentionSpec(
        n_qk_heads=int(t.req("linear_num_key_heads")), n_v_heads=int(t.req("linear_num_value_heads")),
        k_head_dim=int(t.req("linear_key_head_dim")), v_head_dim=int(t.req("linear_value_head_dim")),
        conv_kernel=int(t.req("linear_conv_kernel_dim")), state_fmt=state_fmt, output_gate=True,
        gate_act=str(gate_type or t.get("hidden_act", "silu")),      # Qwen4MoeTextRMSNormGated(activation=...)
    )
    if bool(t.get("attention_bias", False)):
        raise NotImplementedError("qwen4_moe attention_bias=True")
    n_exp = _expert_count(t, "num_experts")
    mlp = MLPSpec("moe", int(t.req("moe_intermediate_size")), gated=True, n_experts=n_exp,
                  top_k=_expert_top_k(t, n_exp),
                  n_shared_experts=1 if t.get("shared_expert_intermediate_size") else 0,
                  shared_intermediate=int(t.get("shared_expert_intermediate_size") or 0), shared_gate=True,
                  activation=str(t.get("hidden_act", "silu")), router_score="softmax")
    t.get("norm_topk_prob")

    # PLE / n-gram tables
    hc_n = int(t.req("hc_count"))
    ple_ids = sorted(set(ple_ids))
    ngram_size = int(t.req("ngram_size")) if ple_ids else 0
    heads_per_ngram = int(t.req("heads_per_ngram")) if ple_ids else 0
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ple_dim = int(t.get("ple_embed_dim") or d)
    base = int(t.req("ngram_vocab_size_base")) if ple_ids else 0
    divisor = int(t.req("make_ngram_vocab_size_divisible_by")) if ple_ids else 0
    t.get("split_ngram_parts")  # storage sharding only
    ple_kernel = int(t.req("ple_conv_kernel_size")) if ple_ids else 0
    ple_layers: Dict[int, NgramEmbeddingSpec] = {}
    for ple_index, one_based in enumerate(sorted(set(ple_ids))):
        rows = _qwen4_ngram_rows(base, ngram_heads, ple_index, divisor)
        ple_layers[one_based - 1] = NgramEmbeddingSpec(
            layer=one_based - 1, n_rows=rows, row_dim=ple_dim // ngram_heads, rows_per_token=ngram_heads,
            embed_dim=ple_dim, key_out=hc_n * d, value_out=d, conv_kernel=ple_kernel, conv_dilation=ngram_size,
            ngram_size=ngram_size, heads_per_ngram=heads_per_ngram, n_norms=len(_QWEN4_PLE_NORMS),
        )

    layers = []
    for i, lt in enumerate(layer_types):
        if lt == "linear_attention":
            mixer: Union[AttentionSpec, LinearAttentionSpec] = gdn
        elif lt == "full_attention":
            mixer = AttentionSpec(kind="sparse_indexed", n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim,
                                  qk_norm=True, output_gate="fused_q", rotary_dim=rot, indexer=indexer)
        else:
            raise NotImplementedError(f"qwen4_moe layer type {lt!r}")
        layers.append(LayerSpec(index=i, mixer=mixer, mlp=mlp, n_hidden_norms=len(()), hyper_connection=True,
                                ngram=ple_layers.get(i)))
    return layers, d


def _parse_qwen4_moe(t: _KeyTracker) -> Dict[str, Any]:
    n_layers = int(t.req("num_hidden_layers"))
    layer_types = list(t.req("layer_types"))
    if len(layer_types) != n_layers:
        raise ValueError("qwen4_moe: layer_types length != num_hidden_layers")
    interval = t.get("full_attention_interval")
    if interval:
        expect = ["full_attention" if (i + 1) % int(interval) == 0 else "linear_attention" for i in range(n_layers)]
        if expect != layer_types:
            warnings.warn("qwen4_moe: layer_types disagrees with full_attention_interval; using layer_types",
                          UnknownConfigFieldWarning)
    # The HF reference runs the gated-delta recurrence in float32 (torch_*_gated_delta_rule cast to fp32), which is
    # the state dtype used when a config does not declare mamba_ssm_dtype; the default is recorded in provenance.
    state_fmt = _fmt_from_dtype(t.get("mamba_ssm_dtype", "float32")) or ""
    layers, d = _qwen4_layer_specs(t, layer_types, state_fmt, t.get("ple_layer_ids") or [])
    hc = HyperConnectionSpec(n_streams=int(t.req("hc_count")), lowrank=int(t.req("hc_lowrank")))

    # MTP: one or more extra decoder layers sharing embeddings/LM head. HF transformers drops
    # mtp.* on load, so the layout follows the checkpoint's tensor list: one decoder layer of the
    # listed type + fc_embedding [d,d] + fc_hidden [d,d] + pre-fc norms (d and n*d) + stream mixer.
    mtp = t.get("mtp") or {}
    n_mtp = int(t.get("mtp_num_hidden_layers", mtp.get("num_hidden_layers", 0)) or 0)
    if t.get("mtp_use_dedicated_embeddings"):
        raise NotImplementedError("qwen4_moe mtp_use_dedicated_embeddings=True")
    mtp_params = 0
    if n_mtp:
        mtp_types = mtp.get("layer_types") or ["full_attention"] * n_mtp
        tmp_cfg = ModelConfig(name="mtp", model_type="qwen4_moe", hidden_size=d, vocab_size=0,
                              tie_word_embeddings=True, layers=(), schedule=(), hyper_connections=hc)
        mtp_layers, _ = _qwen4_layer_specs(t, mtp_types, state_fmt, [])
        for ls in mtp_layers:
            mtp_params += sum(layer_params(tmp_cfg, ls).values())
        mtp_params += 2 * d * d + d + hc.n_streams * d
        mtp_params += hyper_connection_params(hc, d, with_inject=False)
    return dict(hidden_size=d,
                tie_word_embeddings=bool(t.get("tie_word_embeddings", False)), layers=tuple(layers),
                schedule=tuple((i, 0) for i in range(n_layers)), final_norm=False, hyper_connections=hc,
                mtp_params=mtp_params, mtp_layers=n_mtp, max_position_embeddings=t.get("max_position_embeddings"),
                weight_dtype=_fmt_from_dtype(t.get("dtype") or t.get("torch_dtype")))


def _parse_qwen3_next(t: _KeyTracker) -> Dict[str, Any]:
    """Qwen3-Next: Gated DeltaNet + gated full attention (q_proj emits query | gate), MoE with a gated shared
    expert, two RMSNorms per layer (transformers/models/qwen3_next)."""
    d = int(t.req("hidden_size"))
    n_layers = int(t.req("num_hidden_layers"))
    if t.has("layer_types"):
        layer_types = list(t.get("layer_types"))
    else:   # Qwen3NextConfig: every full_attention_interval-th layer is full attention
        interval = int(t.req("full_attention_interval"))
        layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n_layers)]
    if len(layer_types) != n_layers:
        raise ValueError("qwen3_next: layer_types length != num_hidden_layers")
    if t.get("use_sliding_window"):
        raise NotImplementedError("qwen3_next use_sliding_window=True")
    if bool(t.get("attention_bias", False)):
        raise NotImplementedError("qwen3_next attention_bias=True")
    n_heads, n_kv, head_dim = int(t.req("num_attention_heads")), int(t.req("num_key_value_heads")), int(t.req("head_dim"))
    rot = int(head_dim * float(t.get("partial_rotary_factor"))) if t.has("partial_rotary_factor") else head_dim
    gdn = LinearAttentionSpec(
        n_qk_heads=int(t.req("linear_num_key_heads")), n_v_heads=int(t.req("linear_num_value_heads")),
        k_head_dim=int(t.req("linear_key_head_dim")), v_head_dim=int(t.req("linear_value_head_dim")),
        conv_kernel=int(t.req("linear_conv_kernel_dim")),
        # the reference recurrence runs in float32 when the config declares no mamba_ssm_dtype (recorded)
        state_fmt=_fmt_from_dtype(t.get("mamba_ssm_dtype", "float32")) or "",
        gate_act="silu",                          # Qwen3NextRMSNormGated hard-codes silu
    )
    attn = AttentionSpec(kind="full", n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim, qk_norm=True,
                         output_gate="fused_q", rotary_dim=rot)
    act = str(t.get("hidden_act", "silu"))
    n_exp = _expert_count(t, "num_experts", allow_zero=True) if t.has("num_experts") else 0
    step = int(t.get("decoder_sparse_step")) if t.has("decoder_sparse_step") else None
    mlp_only = set(t.get("mlp_only_layers") or [])
    t.get("norm_topk_prob")
    sh_ff = int(t.get("shared_expert_intermediate_size") or 0)
    moe = MLPSpec("moe", int(t.req("moe_intermediate_size")) if n_exp else 0, gated=True, n_experts=n_exp,
                  top_k=_expert_top_k(t, n_exp) if n_exp else 0, n_shared_experts=1 if sh_ff else 0,
                  shared_intermediate=sh_ff, shared_gate=bool(sh_ff), activation=act, router_score="softmax")
    layers = []
    for i, lt in enumerate(layer_types):
        if lt == "linear_attention":
            mixer: Union[AttentionSpec, LinearAttentionSpec] = gdn
        elif lt == "full_attention":
            mixer = attn
        else:
            raise NotImplementedError(f"qwen3_next layer type {lt!r}")
        dense = i in mlp_only or not n_exp or (step is not None and (i + 1) % step)
        mlp = MLPSpec("dense", int(t.req("intermediate_size")), gated=True, activation=act) if dense else moe
        layers.append(LayerSpec(index=i, mixer=mixer, mlp=mlp, n_hidden_norms=len(_LLAMA_LAYER_NORMS)))
    return dict(hidden_size=d,
                tie_word_embeddings=bool(t.get("tie_word_embeddings", False)), layers=tuple(layers),
                schedule=tuple((i, 0) for i in range(n_layers)), final_norm=True,
                max_position_embeddings=t.get("max_position_embeddings"),
                weight_dtype=_fmt_from_dtype(t.get("torch_dtype") or t.get("dtype")))


_QWEN3_NEXT_KNOWN = {
    "full_attention_interval", "layer_types", "use_sliding_window", "sliding_window", "attention_bias",
    "num_attention_heads", "num_key_value_heads", "head_dim", "partial_rotary_factor", "linear_num_key_heads",
    "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
    "mamba_ssm_dtype", "num_experts", "decoder_sparse_step", "mlp_only_layers", "norm_topk_prob",
    "shared_expert_intermediate_size", "moe_intermediate_size", "num_experts_per_tok", "intermediate_size",
}


# Qwen3.5 text keys beyond Qwen3-Next's: the output gate flag, the MTP draft head (not executed by a decode step)
# and the rope parameter block (its partial_rotary_factor is read; mrope sections do not change the op graph).
_QWEN3_5_EXTRA = {"attn_output_gate", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings", "rope_parameters"}


_QWEN4_KNOWN = {
    "full_attention_interval", "hc_count", "hc_lowrank", "head_dim", "heads_per_ngram", "indexer_budget",
    "indexer_compress_ratio", "indexer_head_dim", "indexer_kv_heads", "indexer_n_heads", "layer_types",
    "linear_conv_kernel_dim", "linear_key_head_dim", "linear_num_key_heads", "linear_num_value_heads",
    "linear_value_head_dim", "make_ngram_vocab_size_divisible_by", "mamba_ssm_dtype", "moe_intermediate_size",
    "mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings", "ngram_size", "ngram_vocab_size_base",
    "num_attention_heads", "num_experts", "num_experts_per_tok", "num_key_value_heads", "output_gate_type",
    "ple_conv_kernel_size", "ple_embed_dim", "ple_layer_ids", "shared_expert_intermediate_size",
    "split_ngram_parts", "attention_bias", "norm_topk_prob",
}


def _parse_inkling2_loop(t: _KeyTracker) -> Dict[str, Any]:
    d = int(t.req("hidden_size"))
    n_layers = int(t.req("num_hidden_layers"))
    local_ids = set(int(i) for i in t.req("local_layer_ids"))
    if t.has("layer_types"):
        lt = t.get("layer_types")
        if [x == "hybrid_sliding" for x in lt] != [i in local_ids for i in range(n_layers)]:
            raise ValueError("inkling2_loop: layer_types and local_layer_ids disagree")
    window = int(t.get("sliding_window_size") if t.has("sliding_window_size") else t.req("sliding_window"))
    kernel = int(t.get("sconv_kernel_size") if t.has("sconv_kernel_size") else t.req("conv_kernel_size"))
    d_rel = int(t.get("d_rel", 0))
    rel_extent = int(t.get("rel_extent", 0))
    if t.get("q_bias") or t.get("o_bias"):
        raise NotImplementedError("inkling2_loop q_bias/o_bias")
    if _validate_expert_count(t, "n_shared_experts", t.get("n_shared_experts", 0), allow_zero=True):
        raise NotImplementedError("inkling2_loop n_shared_experts > 0")
    score = str(t.get("scoring_func", "sigmoid"))      # Inkling2LoopTextConfig default
    if score not in ("sigmoid", "softmax"):
        raise NotImplementedError(f"inkling2_loop scoring_func={score!r}")
    softcap = t.get("mlp_gate_softcap") is not None or t.get("mlp_up_softcap") is not None
    n_exp = _expert_count(t, "n_routed_experts" if t.has("n_routed_experts") else "num_local_experts")
    mlp = MLPSpec("moe", int(t.get("intermediate_size") if t.has("intermediate_size") else t.req("moe_intermediate_size")),
                  gated=True, n_experts=n_exp,
                  top_k=_expert_top_k(t, n_exp), router_bias=bool(t.get("use_gate_bias", True)),
                  activation=str(t.get("hidden_act", "silu")), router_score=score, act_softcap=softcap)
    lc = dict(t.req("loop_config"))
    if lc.get("is_varloop"):
        raise NotImplementedError("inkling2_loop is_varloop=True (variable loop count) is not modelled")
    unknown_lc = set(lc) - {"core_start", "core_end", "num_passes", "gate_rank", "is_varloop"}
    loop = LoopSpec(start=int(lc["core_start"]), end=int(lc["core_end"]), passes=int(lc["num_passes"]),
                    gate_rank=int(lc["gate_rank"]), n_message_gates=len(_INKLING_MESSAGE_TARGETS),
                    message_queries_per_layer=len(_INKLING_MESSAGE_TARGETS))
    block = int(t.req("n_layers_per_attn_res_block"))
    layers = []
    for i in range(n_layers):
        sliding = i in local_ids
        if sliding:
            attn = AttentionSpec(kind="sliding", n_heads=int(t.get("swa_num_attention_heads")),
                                 n_kv_heads=int(t.get("swa_num_key_value_heads")), head_dim=int(t.get("swa_head_dim")),
                                 window=window, output_gate="separate", rel_bias_dim=d_rel, rel_extent=window,
                                 sinks=True, q_clip_scale=True, kv_short_conv=kernel)
            norms, q_rows = len(_INKLING_SLIDING_NORMS), len(("hidden",))
        else:
            attn = AttentionSpec(kind="full", n_heads=int(t.req("num_attention_heads")),
                                 n_kv_heads=int(t.req("num_key_value_heads")), head_dim=int(t.req("head_dim")),
                                 output_gate="separate", rel_bias_dim=d_rel, rel_extent=rel_extent, sinks=True,
                                 q_clip_scale=True, kv_short_conv=kernel, kv_short_conv_dynamic=True,
                                 separate_qkv_inputs=True)
            norms, q_rows = len(_INKLING_FULL_NORMS), len(_QKV)
        layers.append(LayerSpec(index=i, mixer=attn, mlp=mlp, n_hidden_norms=norms, residual_convs=2,
                                residual_conv_kernel=kernel, attn_res_queries=(q_rows if i > 0 else 0) + 1,
                                looped=loop.start <= i < loop.end))
    schedule = [(i, 0) for i in range(loop.start)]
    for p in range(loop.passes):
        schedule += [(i, p) for i in range(loop.start, loop.end)]
    schedule += [(i, 0) for i in range(loop.end, n_layers)]
    # known-but-cost-free knobs (vector-op details already covered by the op model)
    # Known knobs whose cost is already in the op model (scalar thresholds / scales of vector ops):
    for k in ("log_scaling_n_floor", "log_scaling_alpha", "qk_l2_clip_threshold", "rel_l2_clip_threshold",
              "use_value_norm_no_gamma", "attn_res_normalize_values", "route_scale"):
        t.get(k)
    return dict(hidden_size=d, tie_word_embeddings=bool(t.get("tie_word_embeddings", False)),
                layers=tuple(layers), schedule=tuple(schedule), embedding_norm=True, final_norm=True,
                loop=loop, attn_residual=AttnResidualSpec(block_size=block),
                logit_softcap=t.get("final_logit_softcapping"),
                max_position_embeddings=t.get("model_max_length") if t.has("model_max_length")
                else t.get("max_position_embeddings"),
                # the reference's short convolutions run in float32 (Inkling2LoopShortConvolution(...).to(float32)),
                # so their cached states are FP32 (the model oracle's cache inventory agrees)
                conv_state_fmt="fp32", weight_dtype=_fmt_from_dtype(t.get("torch_dtype") or t.get("dtype")),
                _unknown_extra=[f"text_config.loop_config.{k}" for k in sorted(unknown_lc)])


_INKLING_KNOWN = {
    "local_layer_ids", "sliding_window_size", "sconv_kernel_size", "conv_kernel_size", "d_rel", "rel_extent",
    "q_bias", "o_bias", "n_shared_experts", "intermediate_size", "moe_intermediate_size", "n_routed_experts",
    "num_local_experts", "num_experts_per_tok", "use_gate_bias", "loop_config", "n_layers_per_attn_res_block",
    "swa_num_attention_heads", "swa_num_key_value_heads", "swa_head_dim", "num_attention_heads",
    "num_key_value_heads", "head_dim", "final_logit_softcapping", "layer_types",
    "log_scaling_n_floor", "log_scaling_alpha", "qk_l2_clip_threshold", "rel_l2_clip_threshold",
    "use_value_norm_no_gamma", "attn_res_normalize_values", "mlp_gate_softcap", "mlp_up_softcap", "route_scale",
    "scoring_func",
}


# --------------------------------------------------------------------------------------
# Vision encoders (counted for checkpoint-total verification; not executed by text workloads)
# --------------------------------------------------------------------------------------


def _vision_params(vc: Mapping[str, Any], text_hidden: int) -> Tuple[int, List[str]]:
    mt = vc.get("model_type", "")
    if mt == "qwen4_moe_vision" or mt.startswith("qwen3_vl") or mt.startswith("qwen3_5"):
        h = int(vc["hidden_size"]); f = int(vc["intermediate_size"]); depth = int(vc["depth"])
        p = int(vc["patch_size"]); tp = int(vc.get("temporal_patch_size", 1)); cin = int(vc.get("in_channels", 3))
        m = int(vc.get("spatial_merge_size", 1)); out = int(vc["out_hidden_size"])
        npos = int(vc.get("num_position_embeddings", 0))
        if vc.get("deepstack_visual_indexes"):
            return 0, ["vision_config.deepstack_visual_indexes"]
        block = (3 * h * h + 3 * h) + (h * h + h) + (f * h + f) + (h * f + h) + 4 * h
        merged = h * m * m
        merger = 2 * h + (merged * merged + merged) + (out * merged + out)
        return cin * tp * p * p * h + h + npos * h + depth * block + merger, []
    if mt == "inkling2_vision":
        h = int(vc["hidden_size"]); depth = int(vc["num_hidden_layers"]); r = float(vc.get("mlp_ratio", 4.0))
        f = int(h * r); p = int(vc["native_patch_size"]); g = int(vc["posemb_grid_size"])
        m = int(vc["adapter_merge_size"]); ph = int(vc["projection_hidden_dim"]); th = int(vc["text_hidden_size"])
        bias = bool(vc.get("projector_bias", False))
        block = 4 * (h * h + h) + (f * h + f) + (h * f + h) + 4 * h + 2 * h  # attn, mlp, 2 LN, 2 layer-scales
        emb = 2 * h + 3 * p * p * h + g * g * h
        proj = ph * h * m * m + th * ph + ((ph + th) if bias else 0)
        return emb + depth * block + 2 * h + proj, []
    return 0, [f"vision_config (model_type={mt!r}) not counted"]


# --------------------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------------------


def _inkling_component(name: str) -> Optional[Tuple[str, Optional[int]]]:
    parts = name.split(".")
    layer = None
    if "layers" in parts:
        try:
            layer = int(parts[parts.index("layers") + 1])
        except (ValueError, IndexError):
            layer = None
    if ".mlp.experts." in name:
        return "experts", layer
    if name.endswith("unembed.weight"):
        return "lm_head", None
    if name.endswith("embed.weight"):
        return "embed_tokens", None
    if ".mlp.gate." in name:
        return "router", layer
    if ".attn." in name and name.endswith("weight") and "sconv" not in name:
        return "attn", layer
    return None


# Components that quantization of linear layers never converts (embedding tables).
_NEVER_LINEAR_QUANTIZED = ("embed_tokens", "ngram_table")

# transformers module paths (after "...layers.N.") -> builder weight keys (workloads/builders.py)
_HF_MODULE_KEYS = (
    ("self_attn.q_proj", ("attn.q_proj",)), ("self_attn.k_proj", ("attn.k_proj",)),
    ("self_attn.v_proj", ("attn.v_proj",)), ("self_attn.o_proj", ("attn.o_proj",)),
    ("self_attn.indexer.index_qk_proj", ("attn.indexer_proj",)),
    ("linear_attn.in_proj_qkvz", ("gdn.in_proj_qkv", "gdn.in_proj_z")), ("linear_attn.in_proj_qkv", ("gdn.in_proj_qkv",)),
    ("linear_attn.in_proj_z", ("gdn.in_proj_z",)), ("linear_attn.in_proj_ba", ("gdn.in_proj_ab",)),
    ("linear_attn.in_proj_a", ("gdn.in_proj_ab",)), ("linear_attn.in_proj_b", ("gdn.in_proj_ab",)),
    ("linear_attn.out_proj", ("gdn.out_proj",)), ("linear_attn.conv1d", ()),
    ("mlp.gate", ("moe.router",)), ("mlp.experts", ("moe.experts.gate_up", "moe.experts.down")),
    ("mlp.shared_expert.gate_proj", ("moe.shared.gate_up",)), ("mlp.shared_expert.up_proj", ("moe.shared.gate_up",)),
    ("mlp.shared_expert.down_proj", ("moe.shared.down",)), ("mlp.shared_expert_gate", ("moe.shared_gate",)),
    ("mlp.gate_proj", ("mlp.gate_up",)), ("mlp.up_proj", ("mlp.gate_up",)), ("mlp.down_proj", ("mlp.down",)),
    ("attn_hyper_connection.input_mix_weight_down", ("attn_hc.mix_down",)),
    ("attn_hyper_connection.input_mix_weight_up", ("attn_hc.mix_up",)),
    ("attn_hyper_connection.block_inject_weight", ("attn_hc.inject",)),
    ("mlp_hyper_connection.input_mix_weight_down", ("mlp_hc.mix_down",)),
    ("mlp_hyper_connection.input_mix_weight_up", ("mlp_hc.mix_up",)),
    ("mlp_hyper_connection.block_inject_weight", ("mlp_hc.inject",)),
    ("ple.key_proj", ("ple.key_proj",)), ("ple.value_proj", ("ple.value_proj",)), ("ple.conv1d", ()),
)
_HF_MODEL_KEYS = (
    ("lm_head", ("lm_head",)), ("embed_tokens", ("embed_tokens",)),
    ("hyper_connection_mixer.input_mix_weight_down", ("final_hc.mix_down",)),
    ("hyper_connection_mixer.input_mix_weight_up", ("final_hc.mix_up",)),
)


def _modules_not_converted(modules: Sequence[str]) -> Tuple[List[str], List[str], List[str]]:
    """Map ``modules_to_not_convert`` to builder weight keys (``key`` or ``key@layer``).

    Returns (keys, modules outside the text decoder, modules that could not be mapped).
    """
    keys: List[str] = []
    outside: List[str] = []
    unmapped: List[str] = []
    for mod in modules:
        name = str(mod)
        for pre in ("model.language_model.", "model.llm.", "model."):
            if name.startswith(pre):
                name = name[len(pre):]
                break
        if name.startswith(("visual.", "vision_tower.", "mtp.")) or str(mod).startswith(("mtp.", "model.visual")):
            outside.append(str(mod))
            continue
        parts = name.split(".")
        if parts[0] == "layers" and len(parts) > 2 and parts[1].isdigit():
            suffix, layer = ".".join(parts[2:]), int(parts[1])
            hit = next((ks for pat, ks in _HF_MODULE_KEYS if suffix == pat), None)
            if hit is None:
                unmapped.append(str(mod))
            keys += [f"{k}@{layer}" for k in hit or ()]
            continue
        hit = next((ks for pat, ks in _HF_MODEL_KEYS if name == pat), None)
        if hit is None and parts[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            hit = next((ks for pat, ks in _HF_MODULE_KEYS if pat.endswith("." + parts[-1])), None)
            hit = tuple(hit or ())                     # a bare projection name applies to every layer
        if hit is None:
            unmapped.append(str(mod))
        keys += list(hit or ())
    return sorted(set(keys)), outside, unmapped


def _apply_hf_quant_config(model_type: str, qc: Mapping[str, Any]) -> Tuple[Dict[str, str], Dict[str, str], List[str]]:
    """Map an hf_quant_config.json (modelopt/inkling2 style) to per-component formats."""
    fmts: Dict[str, str] = {}
    compute: Dict[str, str] = {}
    notes: List[str] = []
    groups = (qc.get("model") or {}).get("parameter_groups") if isinstance(qc.get("model"), Mapping) else None
    if groups is None:
        raise ValueError("hf_quant_config.json: expected model.parameter_groups")
    for g in groups:
        cd = str(g.get("compute_dtype"))
        if cd not in _QUANT_DTYPE_TO_FMT:
            raise ValueError(f"hf_quant_config.json: unknown compute_dtype {cd!r}")
        f = _QUANT_DTYPE_TO_FMT[cd]
        for name in g.get("tensors", []):
            comp = _inkling_component(name) if model_type == "inkling2_loop" else None
            if comp is None:
                continue
            c, layer = comp
            key = c if layer is None else f"{c}@{layer}"
            if f in ("nvfp4", "mxfp8", "mxfp4"):
                fmts[key] = f
                compute[key] = f
                if f == "mxfp8" and g.get("weight_block_shape") not in (None, [], [1, 32], [32, 32]):
                    notes.append(f"{key}: weight_block_shape {g.get('weight_block_shape')}")
            else:
                compute[key] = f
    return fmts, compute, notes


# --------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------


_TOP_LEVEL_KNOWN = {"text_config", "vision_config", "quantization_config", "mtp_config", "architectures",
                    "model_type", "tie_word_embeddings", "dtype", "torch_dtype", "transformers_version",
                    "eos_token_id", "bos_token_id", "pad_token_id", "image_token_id", "video_token_id",
                    "vision_start_token_id", "vision_end_token_id", "language_model_only"}

_TEXT_MODEL_TYPES = {
    "llama": "llama", "mistral": "mistral", "qwen2": "qwen2", "qwen3": "qwen3", "qwen2_moe": "qwen2_moe",
    "qwen3_moe": "qwen3_moe", "mixtral": "mixtral", "qwen4_moe": "qwen4_moe", "qwen4_moe_text": "qwen4_moe",
    "qwen3_next": "qwen3_next", "qwen3_5": "qwen3_5", "qwen3_5_text": "qwen3_5",
    "inkling2_loop": "inkling2_loop", "inkling2_loop_text": "inkling2_loop",
}


def config_from_dict(
    config: Mapping[str, Any],
    *,
    quant_config: Optional[Mapping[str, Any]] = None,
    name: Optional[str] = None,
    provenance: Optional[Mapping[str, Any]] = None,
    strict: bool = False,
    routed: bool = False,
) -> ModelConfig:
    """Parse an in-memory ``config.json`` dict (and optional ``hf_quant_config.json``)."""
    if routed and "model_type" in config and not isinstance(config["model_type"], str):
        raise ValueError("workload.model.model_type: expected a model type name")
    top_type = str(config.get("model_type", ""))
    is_wrapper = "text_config" in config
    if routed and is_wrapper and not isinstance(config["text_config"], Mapping):
        raise ValueError("workload.model.text_config: expected a mapping")
    text = dict(config["text_config"]) if is_wrapper else dict(config)
    if routed and is_wrapper and "model_type" in text and not isinstance(text["model_type"], str):
        raise ValueError("workload.model.text_config.model_type: expected a model type name")
    text_type = str(text.get("model_type", top_type))
    family = _TEXT_MODEL_TYPES.get(text_type) or _TEXT_MODEL_TYPES.get(top_type)
    if family is None:
        raise NotImplementedError(f"model_type {text_type or top_type!r} is not supported by workloads.hf")
    # Wrapper-level settings that apply to the text model
    if is_wrapper and "tie_word_embeddings" in config and "tie_word_embeddings" not in text:
        text["tie_word_embeddings"] = config["tie_word_embeddings"]
    if is_wrapper and "torch_dtype" not in text and "dtype" not in text and ("dtype" in config or "torch_dtype" in config):
        text["dtype"] = config.get("dtype", config.get("torch_dtype"))

    unknown: List[str] = []
    prefix = "text_config." if is_wrapper else ""
    if routed:
        _validate_routed_geometry(text, prefix)
    if family in ("llama", "mistral", "qwen2", "qwen3", "qwen2_moe", "qwen3_moe", "mixtral"):
        t = _KeyTracker(text, prefix, _DENSE_OR_MOE_KNOWN)
        fields = _parse_dense_or_moe(t, family)
        fields["weight_dtype"] = _fmt_from_dtype(t.get("torch_dtype") or t.get("dtype"))
    elif family == "qwen4_moe":
        t = _KeyTracker(text, prefix, _QWEN4_KNOWN)
        fields = _parse_qwen4_moe(t)
    elif family == "qwen3_next":
        t = _KeyTracker(text, prefix, _QWEN3_NEXT_KNOWN)
        fields = _parse_qwen3_next(t)
    elif family == "qwen3_5":
        # Qwen3.5 text: the Qwen3-Next layout (Gated DeltaNet + gated full attention, two RMSNorms per layer) with
        # dense MLPs when the config declares no experts (transformers/models/qwen3_5). The rotary fraction sits in
        # rope_parameters; the MTP head is a speculative-decoding module and is not executed by a plain decode step.
        rope = text.get("rope_parameters") or {}
        if "partial_rotary_factor" not in text and "partial_rotary_factor" in rope:
            text["partial_rotary_factor"] = rope["partial_rotary_factor"]
        if text.get("attn_output_gate", True) is not True:
            raise NotImplementedError("qwen3_5 attn_output_gate=False")
        t = _KeyTracker(text, prefix, _QWEN3_NEXT_KNOWN | _QWEN3_5_EXTRA)
        fields = _parse_qwen3_next(t)
    else:
        t = _KeyTracker(text, prefix, _INKLING_KNOWN)
        fields = _parse_inkling2_loop(t)
        unknown += fields.pop("_unknown_extra", [])
    stored_vocab = t.req("vocab_size")
    unpadded_vocab = t.get("unpadded_vocab_size")
    score_width = unpadded_vocab if t.has("unpadded_vocab_size") else stored_vocab
    _score_vocab_size(stored_vocab, score_width, prefix)
    fields.update(vocab_size=stored_vocab, unpadded_vocab_size=unpadded_vocab)
    unknown += t.unknown()
    if family == "qwen4_moe":
        unknown += [f"text_config.mtp.{k}" for k in (text.get("mtp") or {})
                    if k not in ("hybrid", "layer_types", "mtp_use_hidden_state_from_layer",
                                 "num_hidden_layers", "rope_theta")]

    notes: List[str] = []
    if is_wrapper:
        unknown += sorted(k for k in config if k not in _TOP_LEVEL_KNOWN)
        vc = config.get("vision_config")
        if vc:
            vp, vnotes = _vision_params(vc, fields["hidden_size"])
            fields["vision_params"] = vp
            notes += vnotes
        if config.get("mtp_config"):
            notes.append("mtp_config present: the MTP drafter ships in a separate file and is not modelled or counted")

    # Quantization
    qcfg = config.get("quantization_config") or text.get("quantization_config")
    ck_fmts: Dict[str, str] = {}
    ck_compute: Dict[str, str] = {}
    fp8_linear: Optional[Dict[str, Any]] = None
    if qcfg:
        method = str(qcfg.get("quant_method", ""))
        if method in ("modelopt", "inkling2") or (quant_config is not None):
            if quant_config is None:
                raise ValueError(
                    f"quantization_config ({qcfg}) needs the repo's hf_quant_config.json to know which tensors are "
                    "quantized; pass quant_config= or load the repo with load_config()")
            ck_fmts, ck_compute, qn = _apply_hf_quant_config(family, quant_config)
            notes += qn
        elif method == "fp8":
            # transformers' fine-grained FP8: every linear layer is FP8-E4M3 with one FP32 scale per weight block,
            # except the modules listed in modules_to_not_convert and the output embedding (lm_head, kept by
            # get_keys_to_not_convert); embedding tables are not linear layers.
            fmt8 = {"e4m3": "fp8_e4m3", "e5m2": "fp8_e5m2"}.get(str(qcfg.get("fmt", "e4m3")))
            if fmt8 is None:
                raise NotImplementedError(f"fp8 quantization fmt={qcfg.get('fmt')!r}")
            ck_fmts["__linear__"] = fmt8
            keep = fields["weight_dtype"]
            if keep is None:
                raise ValueError("fp8 checkpoint without torch_dtype: the dtype of its unconverted modules is unknown")
            ck_fmts["lm_head"] = keep
            mapped, outside, unmapped = _modules_not_converted(qcfg.get("modules_to_not_convert") or [])
            for k in mapped:
                ck_fmts[k] = keep
            if unmapped:
                unknown += [f"quantization_config.modules_to_not_convert: {u}" for u in unmapped]
            # How transformers runs them (5.27.0, integrations/finegrained_fp8.py, on GPUs of compute capability
            # >= 8.9): FP8Linear.forward -> fp8_linear -> DeepGEMM (SM90+, 128x128 blocks) or the Triton
            # finegrained-fp8 matmul, both an FP8 x FP8 GEMM with fp32 accumulation that quantizes the activation on
            # the fly (activation_scheme "dynamic": per token and block_k inputs; "static": the checkpoint's
            # per-tensor scale) and rescales each block_k partial sum by both scales; FP8Experts call the same
            # fp8_linear per expert. Older GPUs and CPUs dequantize the checkpoint to bf16 on load instead.
            scheme = str(qcfg.get("activation_scheme", "dynamic"))
            if scheme not in ("dynamic", "static"):
                raise NotImplementedError(f"fp8 activation_scheme={scheme!r}")
            wbs = qcfg.get("weight_block_size")
            if wbs is not None and len(wbs) != 2:
                raise ValueError(f"fp8 weight_block_size={wbs!r}: expected [block_n, block_k]")
            fp8_linear = {"fmt": fmt8, "block_n": int(wbs[0]) if wbs else None, "block_k": int(wbs[1]) if wbs else None,
                          "activation_scheme": scheme}
            notes.append(f"fp8 checkpoint ({fmt8}, weight_block_size={wbs}, activation_scheme={scheme}): FP8 GEMMs "
                         "with on-the-fly activation quantization, as transformers' fp8_linear runs them on GPUs of "
                         "compute capability >= 8.9; block scales (one fp32 per block) are not counted; "
                         f"{len(mapped)} text weights kept in {keep}, {len(outside)} vision/MTP modules outside the "
                         "text decoder")
        else:
            raise NotImplementedError(f"quantization_config.quant_method={method!r} is not supported")
    elif quant_config is not None:
        ck_fmts, ck_compute, qn = _apply_hf_quant_config(family, quant_config)
        notes += qn

    prov = dict(provenance or {})
    prov["unrecognized_fields"] = sorted(set(unknown))
    prov["defaults_applied"] = dict(t.defaults)
    prov["notes"] = notes
    prov["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if routed and unknown:
        raise UnknownConfigFieldError("unknown model fields: " + ", ".join(
            f"workload.model.{key}" for key in sorted(set(unknown))))
    _report_unknown(sorted(set(unknown)), strict, family)

    if name is None:
        name = str(prov.get("repo_id") or (config.get("architectures") or [family])[0])
    return ModelConfig(name=name, model_type=family, checkpoint_formats=ck_fmts,
                       checkpoint_compute_formats=ck_compute, fp8_linear=fp8_linear, provenance=prov, **fields)


# ---- I/O ------------------------------------------------------------------------------

_SOURCE_SIDECAR = "_source.json"   # written next to fixture copies: {"repo_id": ..., "revision": ...}


def _read_json(p: Path) -> Dict[str, Any]:
    from vlsr.config_json import load_json

    try:
        result = load_json(p.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"workload.model: {p.name}: {exc}") from None
    if not isinstance(result, dict):
        raise ValueError(f"workload.model: {p.name}: expected a JSON object")
    return result


class _HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        origin = urllib.parse.urlsplit(newurl)
        if origin.scheme != "https":
            raise urllib.error.HTTPError(newurl, code, "Hub downloads require HTTPS", headers, fp)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        auth = req.get_header("Authorization")
        if redirected is not None and auth and (origin.scheme, origin.netloc) == ("https", "huggingface.co"):
            redirected.add_unredirected_header("Authorization", auth)
        return redirected


_HUB_OPENER = urllib.request.build_opener(_HubRedirect())


def _hub_request(endpoint: str) -> urllib.request.Request:
    request = urllib.request.Request(f"https://huggingface.co/{endpoint}")
    if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").lower() in {"1", "true", "yes", "on"}:
        return request
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        token_path = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token")).expanduser()
        try:
            token = token_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            pass
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token.strip()}")
    return request


_COMMIT = re.compile(r"[0-9a-fA-F]{40}")


class HubCacheMiss(FileNotFoundError):
    """A Hub file or revision needed offline is absent from every local cache."""


class HubUnreachable(urllib.error.URLError):
    """No network path to the Hub, and the model config is in no local cache."""

    def __str__(self) -> str:
        return str(self.reason)


def hub_offline() -> bool:
    """Hugging Face's own switch: HF_HUB_OFFLINE=1 forbids every Hub request."""
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


def _own_cache(repo_id: str) -> Path:
    cache = Path(os.environ.get("VLSR_HF_CACHE", Path.home() / ".cache" / "vlsr" / "hf"))
    return cache / repo_id.replace("/", "--")


def _hf_cache(repo_id: str) -> Path:
    """The repository folder of the standard Hugging Face cache (HF_HUB_CACHE, else HF_HOME/hub)."""
    root = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if not root:
        root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return Path(root).expanduser() / f"models--{repo_id.replace('/', '--')}"


def _prefetch_hint(repo_id: str, revision: str) -> str:
    return (f"prefetch it by running the same command once with network access and the same VLSR_HF_CACHE "
            f"(default ~/.cache/vlsr/hf; use a shared filesystem path for compute nodes). That run records "
            f"{repo_id}@{revision} and the files the revision lacks, so offline runs give identical results"
            + _bundled_hint(repo_id))


def _bundled_hint(repo_id: str) -> str:
    """Name the copy of this model's config that ships with VLSR. It is offered, not substituted: the revision asked
    for may differ from the bundled commit."""
    from vlsr import bundled
    from vlsr._resources import resource_path

    row = bundled.model_for_repo(repo_id)
    if row is None:
        return ""
    return (f". VLSR ships this model's config at commit {row['revision'][:12]}, which needs no network: give "
            f"{row['id']} on the command line, or {resource_path(row['path'])} in a YAML")


def _hub_fetch(repo_id: str, filename: str, revision: str) -> Optional[Path]:
    """Download one file from the Hub over HTTPS, or read it from a local cache.

    A file that a commit does not contain is recorded as absent, so later runs make
    the same decision without the network.
    """
    revision = urllib.parse.quote(revision, safe="")
    if revision in {".", ".."}:
        raise ValueError("expected a named Hub revision or commit")
    dest = _own_cache(repo_id) / revision / filename
    absent = _own_cache(repo_id) / revision / ".no_exist" / filename
    if dest.is_file():
        return dest
    if absent.is_file():
        return None
    if _COMMIT.fullmatch(revision):
        hub = _hf_cache(repo_id)
        if (hub / "snapshots" / revision / filename).is_file():
            return hub / "snapshots" / revision / filename
        if (hub / ".no_exist" / revision / filename).exists():
            return None
    if hub_offline():
        raise HubCacheMiss(f"{repo_id}@{revision}: {filename} is not in the local cache and HF_HUB_OFFLINE is set; "
                           + _prefetch_hint(repo_id, revision))
    endpoint = f"{urllib.parse.quote(repo_id, safe='/')}/resolve/{revision}/{filename}"
    try:
        with _HUB_OPENER.open(_hub_request(endpoint), timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            if _COMMIT.fullmatch(revision) and (e.headers or {}).get("X-Error-Code") == "EntryNotFound":
                # A commit is immutable, so a file it lacks stays missing. A missing
                # or private repository is not recorded.
                _write_atomic(absent, b"")
            return None
        raise
    _write_atomic(dest, data)
    return dest


def _write_atomic(path: Path, data: bytes) -> None:
    """Concurrent runs sharing a cache see either no file or the whole file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_bytes(data)
    os.replace(partial, path)


def _cached_revision(repo_id: str, revision: Optional[str]) -> Optional[str]:
    """Commit for a revision from local refs, or the commit itself, when its config is cached."""
    name = revision or "main"
    sha = name.lower() if _COMMIT.fullmatch(name) else None
    if sha is None:
        for ref in (_own_cache(repo_id) / "refs" / urllib.parse.quote(name, safe=""), _hf_cache(repo_id) / "refs" / name):
            try:
                value = ref.read_text(encoding="utf-8").strip()
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
                continue
            if _COMMIT.fullmatch(value):
                sha = value.lower()
                break
    if sha is None:
        return None
    cached = ((_own_cache(repo_id) / sha / "config.json").is_file() or
              (_hf_cache(repo_id) / "snapshots" / sha / "config.json").is_file())
    return sha if cached else None


def _network_failure(e: BaseException) -> bool:
    """Connection-level failures (offline, refused, timeout, DNS, 5xx): the revision stays symbolic."""
    if isinstance(e, (ConnectionError, TimeoutError, urllib.error.URLError)):
        return not isinstance(e, urllib.error.HTTPError) or e.code >= HTTPStatus.INTERNAL_SERVER_ERROR
    return False


def _resolve_revision(repo_id: str, revision: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """(commit sha, None), or (None, why) when the Hub cannot be reached. A repo or revision that does not exist
    (or is gated) raises.

    A pinned commit whose config is cached resolves locally. Offline (HF_HUB_OFFLINE) a branch or tag resolves
    through the commit it named at the last networked run, and a revision missing from the cache raises instead
    of changing the result. Pin a commit for results that cannot drift.
    """
    name = revision or "main"
    cached = _cached_revision(repo_id, revision)
    if cached is not None and (_COMMIT.fullmatch(name) or hub_offline()):
        return cached, None
    if hub_offline():
        raise HubCacheMiss(f"{repo_id}@{name} is not in the local cache and HF_HUB_OFFLINE is set; "
                           + _prefetch_hint(repo_id, name))
    rev = urllib.parse.quote(name, safe="")
    endpoint = f"api/models/{urllib.parse.quote(repo_id, safe='/')}/revision/{rev}"
    try:
        with _HUB_OPENER.open(_hub_request(endpoint), timeout=30) as r:
            sha = json.load(r).get("sha")
        if not isinstance(sha, str) or not _COMMIT.fullmatch(sha):
            raise ValueError("Hub response did not contain a valid commit SHA")
    except Exception as e:
        if _network_failure(e):
            return None, f"{type(e).__name__}: {e}"
        raise
    if not _COMMIT.fullmatch(name):
        _write_atomic(_own_cache(repo_id) / "refs" / rev, sha.encode())
    return sha, None


# REPO_ID_REGEX in huggingface_hub v2.6.0 limits the repository name segment.
_HUB_REPO_NAME_MAX_LENGTH = 96


def is_hub_repo_id(source: str) -> bool:
    """Recognize a namespaced Hub ID without looking at files or contacting the Hub."""
    namespace, slash, name = source.partition("/")
    return (bool(slash) and all(re.fullmatch(r"\w(?:[\w.-]*\w)?", part) for part in (namespace, name))
            and len(name) <= _HUB_REPO_NAME_MAX_LENGTH
            and "--" not in source and ".." not in source and not name.endswith(".git"))


def _validate_training_attention(config):
    """Validate declared head and rotary geometry before adapting model fields."""
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("workload.model.text_config must be a mapping")
    dtype_sources = [(config, "")]
    if text is not config:
        dtype_sources.append((text, "text_config."))
    for cfg, prefix in dtype_sources:
        for key in ("dtype", "torch_dtype"):
            if key in cfg:
                try:
                    _fmt_from_dtype(cfg[key])
                except ValueError as exc:
                    raise ValueError(f"workload.model.{prefix}{key}: {exc}") from exc
    fields = {}
    for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim"):
        if key in text:
            value = text[key]
            if type(value) is not int or value <= 0:
                raise ValueError(f"workload.model.{key} must be a positive integer")
            fields[key] = value
    query = fields.get("num_attention_heads")
    if query is None:
        return
    kv = fields.get("num_key_value_heads", query)
    if query % kv:
        raise ValueError("workload.model.num_key_value_heads must divide num_attention_heads")
    width = fields.get("hidden_size")
    head = fields.get("head_dim")
    if head is None and width is not None:
        head, remainder = divmod(width, query)
        if remainder:
            raise ValueError("workload.model.hidden_size must divide evenly across num_attention_heads or specify head_dim")
    rotary_dims = head
    if "partial_rotary_factor" in text:
        rotary = text["partial_rotary_factor"]
        if type(rotary) not in (int, float) or not 0 < rotary <= 1:
            raise ValueError("workload.model.partial_rotary_factor must be a number in (0, 1]")
        if head is not None:
            rotary_dims = int(head * rotary)
    if rotary_dims is not None and (rotary_dims <= 0 or rotary_dims % 2):
        raise ValueError("workload.model.head_dim and partial_rotary_factor must give complete rotary pairs")


def load_config(source: str, revision: Optional[str] = None, *, strict: bool = False,
                base_dir: Optional[Path] = None, routed: bool = False, training: bool = False) -> ModelConfig:
    """Load a :class:`ModelConfig` from an HF repo id, a local directory, or a ``config.json`` path.

    ``hf_quant_config.json`` next to the config (or in the repo) is read when present.
    The repo id and the resolved commit SHA are recorded in ``provenance``.
    When supplied, ``base_dir`` anchors relative local paths.
    """
    src = str(source)
    p = Path(src).expanduser()
    if base_dir is not None:
        p = base_dir / p
    prov: Dict[str, Any] = {"source": src}
    quant: Optional[Dict[str, Any]] = None
    if p.is_file():
        cfg_path = p
        d = p.parent
    elif p.is_dir():
        cfg_path = d = p
        cfg_path = d / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"{d} has no config.json")
    else:
        if not is_hub_repo_id(src):
            raise FileNotFoundError(f"{src!r} is neither a file, a directory, nor an HF repo id 'org/name'")
        sha, why = _resolve_revision(src, revision)
        rev = sha or revision or "main"
        try:
            fetched = _hub_fetch(src, "config.json", rev)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if isinstance(e, urllib.error.HTTPError):
                raise
            raise HubUnreachable(f"cannot reach huggingface.co for {src} ({getattr(e, 'reason', None) or e})"
                                 + _bundled_hint(src)) from e
        if fetched is None:
            raise FileNotFoundError(f"{src}@{rev} has no config.json")
        qp = _hub_fetch(src, "hf_quant_config.json", rev)
        quant = _read_json(qp) if qp is not None else None
        if qp is not None:
            prov["quant_config_file_sha256"] = hashlib.sha256(qp.read_bytes()).hexdigest()
        prov.update(repo_id=src, revision=sha or revision or "main", revision_resolved=sha is not None)
        if why:
            prov["revision_unresolved_reason"] = why
            warnings.warn(f"{src}: revision {revision or 'main'!r} not resolved to a commit ({why}); provenance "
                          "records the symbolic name", UnknownConfigFieldWarning)
        prov["config_file_sha256"] = hashlib.sha256(fetched.read_bytes()).hexdigest()
        cfg = _read_json(fetched)
        if training:
            _validate_training_attention(cfg)
        return config_from_dict(cfg, quant_config=quant, provenance=prov, strict=strict, name=src, routed=routed)

    cfg = _read_json(cfg_path)
    if training:
        _validate_training_attention(cfg)
    prov["config_file_sha256"] = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    qp = d / "hf_quant_config.json"
    if qp.is_file():
        quant = _read_json(qp)
        prov["quant_config_file_sha256"] = hashlib.sha256(qp.read_bytes()).hexdigest()
    side = d / _SOURCE_SIDECAR
    if side.is_file():
        s = _read_json(side)
        prov.update(repo_id=s.get("repo_id"), revision=s.get("revision"), sidecar=str(side))
        hashes = s.get("files_sha256") or {}
        for filename, key in ((cfg_path.name, "config_file_sha256"), (qp.name, "quant_config_file_sha256")):
            if filename not in hashes:
                continue
            if prov.get(key) != hashes[filename]:
                raise ValueError(f"{filename}: sha256 {prov.get(key, 'missing')} differs from {hashes[filename]} "
                                 f"recorded in {side.name} for {s.get('repo_id')}@{s.get('revision')}")
        if revision is not None and s.get("revision") not in (None, revision):
            raise ValueError(f"{d}: local copy is revision {s.get('revision')}, requested {revision}")
    elif revision is not None:
        prov["revision"] = revision
    return config_from_dict(cfg, quant_config=quant, provenance=prov, strict=strict, routed=routed,
                            name=prov.get("repo_id") or d.name)
