"""A model's architecture in a few words, read from its layers and never from its name."""

from __future__ import annotations

from typing import List

from workloads.hf import (AttentionSpec, CompressedAttentionSpec, KimiDeltaAttentionSpec, LatentAttentionSpec,
                          LinearAttentionSpec, Mamba2Spec, ModelConfig)

__all__ = ["architecture_kind", "is_moe", "uses_linear_attention"]


def is_moe(cfg: ModelConfig) -> bool:
    return any(layer.mlp is not None and layer.mlp.n_experts > 0 for layer in cfg.layers)


def uses_linear_attention(cfg: ModelConfig) -> bool:
    """True when prefill needs a chunk length for a recurrent linear-attention state (BuildOptions.gdn_chunk_size)."""
    return any(isinstance(layer.mixer, LinearAttentionSpec) for layer in cfg.layers)


def architecture_kind(cfg: ModelConfig) -> str:
    """"MoE · linear attention + MLA": the feed-forward kind, then the attention kinds that set the cache and the work."""
    mixers = [layer.mixer for layer in cfg.layers if layer.mixer is not None]
    kinds: List[str] = []
    if any(isinstance(m, KimiDeltaAttentionSpec) for m in mixers):
        kinds.append("linear attention")
    elif any(isinstance(m, LinearAttentionSpec) for m in mixers):
        kinds.append("Gated DeltaNet")
    if any(isinstance(m, Mamba2Spec) for m in mixers):
        kinds.append("Mamba-2")
    if any(isinstance(m, LatentAttentionSpec) for m in mixers):
        kinds.append("MLA")
    if any(isinstance(m, CompressedAttentionSpec) for m in mixers):
        kinds.append("compressed attention")
    attention = [m for m in mixers if isinstance(m, AttentionSpec)]
    if any(m.kind == "sparse_indexed" for m in attention):
        kinds.append("sparse attention")
    if attention and not kinds:
        shared = max(m.n_heads // m.n_kv_heads for m in attention)
        if shared > 1:
            kinds.append("multi-query attention" if any(m.n_kv_heads == 1 for m in attention) else f"{shared}:1 GQA")
        if any(m.kind == "sliding" for m in attention):
            kinds.append("sliding window")
    base = ("Looped " if cfg.loop is not None else "") + ("MoE" if is_moe(cfg) else "Dense")
    return " · ".join([base, *([" + ".join(kinds)] if kinds else [])])
