"""Lowering of the 2026 model families' blocks to IR ops: latent attention with and without token selection, DeepSeek
V4 compressed attention, Mamba-2, manifold hyper-connections and sandwich norms.

Same conventions as :mod:`workloads.builders`, whose ``_forward`` calls these: per-chip shapes after tensor
parallelism, one read of K and V per attention, fusion groups named ``<app>.<block>``, and forward ops the generic
backward pass can differentiate.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from vlsr.ir import Access, Tensor
from workloads.builders import (_Builder, _causal_rows, _fb, _floor_sum, _heads_per_chip, _dim, _norm, _rms,
                                _sigmoid, _softmax, _sp_tokens, _v, _vadd)
from workloads.hf import (CompressedAttentionSpec, LatentAttentionSpec, LayerSpec, Mamba2Spec,
                          ManifoldHyperConnectionSpec)

_Rows = Sequence[Tuple[Tensor, float]]      # (tensor, bytes read)


def _vector_weight(b: _Builder, key: str, numel: float, full: float, fmt: Optional[str] = None,
                   layer: Optional[int] = -1) -> Tensor:
    return b.weight(key, "vector", numel, full, is_matrix=False, vec_fmt=fmt, tp_sharded=numel != full, layer=layer)


def _linear(b: _Builder, nm: str, key: str, component: str, x: Tensor, out: Tensor, *, cols: int, full_cols: int, k: int,
            rows: Optional[float] = None, x_bytes: Optional[float] = None, out_bytes: Optional[float] = None,
            count: int = 1, transposed: bool = False, full_k: Optional[int] = None, cfmt: Optional[str] = None,
            fusion: Optional[str] = None) -> Tensor:
    """One linear layer: ``out[rows, cols] = x[rows, k] W``. ``transposed`` marks a row-parallel layer (its input
    dimension is sharded); ``count`` independent blocks each map k inputs to cols outputs."""
    full_k = k if full_k is None else full_k
    full = full_cols * full_k * count
    w = b.weight(key, component, cols * k * count, full, matrices=[(full_cols, full_k, count)],
                 tp_sharded=cols != full_cols or (transposed and k != full_k))
    b.matmul(nm, b.c.tok if rows is None else rows, cols, k, count, w=w, component=component,
             ins=[(x, x.bytes if x_bytes is None else x_bytes)], outs=[(out, out.bytes if out_bytes is None else out_bytes)],
             fusion=b.name(fusion or f"{nm}.gemm_epilogue"), cfmt=cfmt)
    return w


def _rope(b: _Builder, nm: str, rows: float, width: int, tensors: Sequence[Tensor]) -> None:
    """Rotate ``rows`` vectors of ``width`` in place (a slice of each tensor's last dimension)."""
    c = b.c
    total = sum(t.bytes for t in tensors)
    share = min(1.0, rows * width * _fb(tensors[0].fmt) / total)
    extra = ()
    if not c.training:
        table = Tensor(f"rope_coefficients.{width}", "weight", c.S * width * _fb("fp32"), "fp32", shared_across_batch=True)
        extra = (Access(table, read_bytes=2 * rows * width * _fb("fp32")),)
    b.vector(nm, _v(rotate=rows * width), shape=(rows, width), ins=[(t, t.bytes * share) for t in tensors],
             outs=[(t, t.bytes * share) for t in tensors], fusion=b.name(nm), vector_extra_accesses=extra)


def _state_cls(b: _Builder, cls: str) -> str:
    return "activation" if b.c.training else cls


def _cache_fmt(b: _Builder, fmt: Optional[str]) -> str:
    """A cache format of the reference implementation, unless the scenario names one."""
    c = b.c
    return fmt if fmt and c.sc.precision.kv_cache is None and not c.training else c.kv


def _note(b: _Builder, text: str) -> None:
    if text not in b.assumptions:
        b.assumptions.append(text)


def _attend(b: _Builder, *, heads: int, shared_kv: bool, key_sum: float, n_keys: float, kdim: int, vdim: int,
            q: Tensor, keys: _Rows, values: Optional[_Rows], out: Tensor, sinks: Optional[Tensor] = None) -> None:
    """Scores, softmax and value product in one fusion group.

    ``shared_kv``: every head reads the same rows (latent rows, DeepSeek V4 K = V rows), one GEMM per sequence.
    ``values=None``: V is a slice of the rows the scores read. The fused kernel holds each tile of rows until its
    values are used, so their traffic is on the score GEMM and the value GEMM only declares the operand.
    """
    c = b.c
    B, T = c.B, c.T
    grp = b.name("attention")
    af = c.act_gemm_fmt
    rows = B * heads * T
    held = values is None and not c.training
    values = keys if values is None else values
    casts = [(q.fmt, q.bytes / _fb(q.fmt))] + [(t.fmt, n / _fb(t.fmt)) for t, n in (*keys, *(() if held else values))]
    casts = [(fmt, n) for fmt, n in casts if fmt != af and n]
    if casts:
        total = sum(n for _, n in casts)
        b.vector("attn_operand_convert", _v(convert=total), shape=(total / kdim, kdim), fusion=grp,
                 conversions=tuple((fmt, af, n, fmt in ("int4", "int8")) for fmt, n in casts))
    scores = b.act("attn_scores", rows * n_keys, fmt=c.opt.score_fmt, transient=True)
    probs = scores if scores.fmt == af else b.act("attn_probs", rows * n_keys, fmt=af, transient=True)
    mean = max(1, _dim(key_sum / T))
    m, count = (heads * T, B) if shared_kv else (T, B * heads)
    b.matmul("qk", m, mean, kdim, count, flops=2.0 * B * heads * kdim * key_sum, ins=[(q, q.bytes), *keys],
             outs=[(scores, scores.bytes)], fusion=grp, token_dim=False, recompute=True, cfmt=af)
    n = B * heads * (key_sum + (T if sinks is not None else 0))
    cast = _v(convert=B * heads * key_sum) if probs is not scores else {}
    b.vector("softmax", _vadd(_v(compare=n, add=n, exp=n, reduce=n, div=rows, mul=2 * B * heads * key_sum), cast),
             shape=(rows, n / rows), outs=[(probs, probs.bytes)], fusion=grp,
             ins=[(scores, scores.bytes)] + ([(sinks, sinks.bytes)] if sinks is not None else []),
             conversions=((scores.fmt, probs.fmt, B * heads * key_sum, False),) if cast else ())
    b.matmul("pv", m, vdim, mean, count, flops=2.0 * B * heads * vdim * key_sum,
             ins=[(probs, probs.bytes), *(() if held else values)], outs=[(out, out.bytes)], fusion=grp, token_dim=False,
             cfmt=af, held=[(t, nb * vdim / kdim) for t, nb in values] if held else ())


def _index_scores(b: _Builder, *, heads: int, all_heads: int, head_dim: int, query: Tensor, weights: Tensor, keys: Tensor,
                  key_groups: float, group_sum: float, output_rows: float, extra_compares: float = 0.0) -> None:
    """Token selection of a sparse-attention layer: every query scores each visible key with every head, rectifies,
    combines the heads with per-token weights and keeps the best rows."""
    c = b.c
    B, T, grp = c.B, c.T, b.name("indexer")
    scores = b.act("index_scores", B * T * heads * max(1.0, key_groups), fmt=c.opt.score_fmt, transient=True)
    b.matmul("indexer_scores", heads * T, max(1, _dim(group_sum / T)), head_dim, B,
             flops=2.0 * B * heads * head_dim * group_sum,
             ins=[(query, query.bytes), (keys, B * key_groups * head_dim * _fb(keys.fmt))], outs=[(scores, scores.bytes)],
             fusion=grp, token_dim=False, cfmt="fp32")
    total = b.act("index_score_sum", B * T * max(1.0, key_groups), fmt=c.opt.score_fmt, transient=True)
    n = B * group_sum
    b.vector("indexer_combine", _v(compare=n * heads, mul=n * heads, add=n * heads), shape=(B * T, group_sum / T),
             ins=[(scores, scores.bytes), (weights, weights.bytes)], outs=[(total, total.bytes)], fusion=grp)
    if all_heads != heads:
        b.collective("indexer.tp_allreduce", "all_reduce", total.bytes, c.tp, "tp")
    outs = []
    if not c.training:
        selection = b.act("kv_selection", B * T * output_rows, fmt="int32")
        outs = [(selection, selection.bytes)]
    b.vector("indexer_topk", _v(compare=n * (1 + extra_compares)), shape=(B * T, group_sum / T),
             ins=[(total, total.bytes)], outs=outs, fusion=grp)


def _index_query(b: _Builder, x: Tensor, low: Tensor, d: int, rank: int, heads: int, head_dim: int) -> Tuple[int, Tensor, Tensor]:
    h = _heads_per_chip(heads, b.c.tp, "index_n_heads")
    q = b.act("index_q", b.c.tok * h * head_dim)
    _linear(b, "indexer_q_proj", "attn.indexer_q_proj", "attn", low, q, cols=h * head_dim, full_cols=heads * head_dim, k=rank)
    weights = b.act("index_weights", b.c.tok * h)
    _linear(b, "indexer_weights", "attn.indexer_weights", "indexer", x, weights, cols=h, full_cols=heads, k=d)
    return h, q, weights


def _output(b: _Builder, x: Tensor, ao: Tensor, out: Tensor, h: int, heads: int, width: int, gate: bool) -> None:
    """Optional sigmoid output gate, then the row-parallel output projection."""
    tok, d = b.c.tok, b.cfg.hidden_size
    if gate:
        gt = b.act("attn_gate", tok * h * width, transient=True)
        _linear(b, "gate_proj", "attn.gate_proj", "attn", x, gt, cols=h * width, full_cols=heads * width, k=d)
        b.vector("out_gate", _vadd(_sigmoid(tok * h * width), _v(mul=tok * h * width)), shape=(tok, h * width),
                 ins=[(ao, ao.bytes), (gt, gt.bytes)], outs=[(ao, ao.bytes)], fusion=b.name("gate_proj.gemm_epilogue"))
    _linear(b, "o_proj", "attn.o_proj", "attn", ao, out, cols=d, full_cols=d, k=h * width, full_k=heads * width,
            transposed=True)
    if b.c.tp > 1 and h != heads:
        b.collective("attn.tp_allreduce", "all_reduce", out.bytes, b.c.tp, "tp", operand=out)


def latent_attention(b: _Builder, ls: LayerSpec, a: LatentAttentionSpec, x: Tensor, out: Tensor) -> None:
    """MLA. Decode multiplies the query by each head's K up-projection and scores the cached latents themselves, then
    maps the pooled latent through the V up-projection (the absorbed form FlashMLA and serving stacks run); prefill and
    training expand K and V per head."""
    c, d = b.c, b.cfg.hidden_size
    tok, B, T, S = c.tok, c.B, c.T, c.S
    h = _heads_per_chip(a.n_heads, c.tp, "num_attention_heads")
    rank, rope, nope, qhd, vhd = a.kv_lora_rank, a.rope_head_dim, a.q_nope_head_dim, a.q_head_dim, a.v_head_dim
    q = b.act("attn_q", tok * h * qhd)
    low = x
    if a.q_lora_rank is None:
        _linear(b, "q_proj", "attn.q_proj", "attn", x, q, cols=h * qhd, full_cols=a.n_heads * qhd, k=d)
    else:
        low = b.act("attn_q_low", tok * a.q_lora_rank)
        _linear(b, "q_a_proj", "attn.q_a_proj", "attn", x, low, cols=a.q_lora_rank, full_cols=a.q_lora_rank, k=d)
        _norm(b, "q_a_norm", tok, a.q_lora_rank, low, low, _vector_weight(b, "attn.q_a_norm", a.q_lora_rank, a.q_lora_rank))
        _linear(b, "q_b_proj", "attn.q_b_proj", "attn", low, q, cols=h * qhd, full_cols=a.n_heads * qhd, k=a.q_lora_rank)
    latent = b.act("attn_latent", tok * a.latent_dim)
    _linear(b, "kv_a_proj", "attn.kv_a_proj", "attn", x, latent, cols=a.latent_dim, full_cols=a.latent_dim, k=d)
    wn = _vector_weight(b, "attn.kv_a_norm", rank, rank)
    part = latent.bytes * rank / a.latent_dim
    b.vector("kv_a_norm", _rms(tok, rank), shape=(tok, rank), ins=[(latent, part), (wn, wn.bytes * c.mb)],
             outs=[(latent, part)], fusion=b.name("kv_a_norm.norm"))
    if rope and a.rotate:
        _rope(b, "rope", tok * (h + 1), rope, (q, latent))

    row = a.latent_dim * _fb(c.kv)
    cache = b.tensor(f"{b.prefix}.kv", _state_cls(b, "kv_cache"), B * S * row, c.kv, shared=False)
    if not c.training:
        b.kv_growth[cache.name] = {"bytes_per_group": B * row, "positions_per_group": 1, "window": None}
    b.vector("kv_append", _v(convert=tok * a.latent_dim) if c.kv != c.act else {}, shape=(tok, a.latent_dim),
             ins=[(latent, latent.bytes)], outs=[(cache, tok * row)], fusion=b.name("kv_append"))

    decode = c.phase == "decode"
    sel = a.selection
    ratio, budget, tail = (sel.compress_ratio, sel.budget_tokens, sel.keep_tail) if sel is not None else (1, S, False)

    def visible(n: int) -> float:
        return min(n // ratio * ratio, budget) + (n % ratio if tail else 0)
    if decode and T == 1:
        n_keys = float(visible(S))
        key_sum = n_keys
    else:
        n_keys = float(S)
        key_sum = _causal_rows(S, budget, ratio, tail) - _causal_rows(S - T, budget, ratio, tail)
    if a.indexer is not None:
        _token_indexer(b, a, x, low, n_keys if decode else min(S, budget))
    ao = b.act("attn_out", tok * h * vhd)
    if decode:
        k_up = rank * h * nope
        ql = b.act("attn_q_latent", tok * h * a.latent_dim)
        wk = b.weight("attn.k_b_proj", "attn", k_up, rank * a.n_heads * nope, matrices=[(a.n_heads * nope, rank, 1)],
                      tp_sharded=h != a.n_heads)
        b.matmul("q_absorb", tok, rank, nope, h, w=wk, component="attn", ins=[(q, q.bytes)], outs=[(ql, ql.bytes)],
                 fusion=b.name("q_absorb.gemm_epilogue"))
        src, nbytes = cache, B * n_keys * row
        if sel is not None:
            src = b.act("attn_selected_kv", B * T * n_keys * a.latent_dim, fmt=c.kv, transient=True)
            index = b.act("kv_selection", B * T * n_keys, fmt="int32")
            b.gather("kv_select", B * T * n_keys, row, src=[(cache, nbytes), (index, index.bytes)], outs=[(src, src.bytes)],
                     fusion=b.name("attention"))
        pooled = b.act("attn_latent_out", tok * h * rank)
        _attend(b, heads=h, shared_kv=True, key_sum=key_sum, n_keys=n_keys, kdim=a.latent_dim, vdim=rank, q=ql,
                keys=[(src, nbytes)], values=None, out=pooled)
        wv = b.weight("attn.v_b_proj", "attn", rank * h * vhd, rank * a.n_heads * vhd,
                      matrices=[(a.n_heads * vhd, rank, 1)], tp_sharded=h != a.n_heads)
        b.matmul("v_absorb", tok, vhd, rank, h, w=wv, component="attn", ins=[(pooled, pooled.bytes)],
                 outs=[(ao, ao.bytes)], fusion=b.name("v_absorb.gemm_epilogue"))
        _note(b, "latent attention decodes in the absorbed form: scores and values read one shared latent row per token, "
                 "counted once per layer")
    else:
        k = b.act("attn_k", tok * h * qhd)
        v = b.act("attn_v", tok * h * vhd)
        _linear(b, "k_b_proj", "attn.k_b_proj", "attn", latent, k, cols=h * nope, full_cols=a.n_heads * nope, k=rank,
                x_bytes=part, out_bytes=k.bytes * nope / qhd)
        _linear(b, "v_b_proj", "attn.v_b_proj", "attn", latent, v, cols=h * vhd, full_cols=a.n_heads * vhd, k=rank,
                x_bytes=part)
        if rope:     # every head's key ends in the one shared rotary key
            b.vector("k_concat", {}, shape=(tok * h, rope), ins=[(latent, latent.bytes - part)],
                     outs=[(k, k.bytes * rope / qhd)], fusion=b.name("k_concat"))
        _attend(b, heads=h, shared_kv=False, key_sum=key_sum, n_keys=n_keys, kdim=qhd, vdim=vhd, q=q, keys=[(k, k.bytes)],
                values=[(v, v.bytes)], out=ao)
    _output(b, x, ao, out, h, a.n_heads, vhd, a.output_gate)


def _token_indexer(b: _Builder, a: LatentAttentionSpec, x: Tensor, low: Tensor, output_rows: float) -> None:
    """DeepSeek Sparse Attention indexer: one shared key per token, or per learned pool of ``compress_ratio`` tokens."""
    c, d, ix = b.c, b.cfg.hidden_size, a.indexer
    assert ix is not None
    tok, B, T, S, r, hd = c.tok, c.B, c.T, c.S, ix.compress_ratio, ix.head_dim
    grp = b.name("indexer")
    h, q, weights = _index_query(b, x, low, d, a.q_lora_rank or d, ix.n_heads, hd)
    key = b.act("index_k_new", tok * hd)
    _linear(b, "indexer_k_proj", "attn.indexer_k_proj", "attn", x, key, cols=hd, full_cols=hd, k=d)
    vectors = 2 * hd + (r * hd if r > 1 else 0)
    wn = _vector_weight(b, "attn.indexer_vectors", vectors, vectors)
    b.vector("indexer_k_norm", _v(mul=2 * tok * hd, add=2 * tok * hd, reduce=2 * tok * hd, rsqrt=tok), shape=(tok, hd),
             ins=[(key, key.bytes), (wn, wn.bytes)], outs=[(key, key.bytes)], fusion=b.name("indexer_k_norm.norm"))
    if a.rotate:
        _rope(b, "indexer_rope", tok * (h + 1), min(a.rope_head_dim, hd), (q, key))
    cache = b.tensor(f"{b.prefix}.index_k", _state_cls(b, "kv_cache"), B * math.ceil(S / r) * hd * _fb(c.kv), c.kv,
                     shared=False)
    if not c.training:
        b.kv_growth[cache.name] = {"bytes_per_group": B * hd * _fb(c.kv), "positions_per_group": r, "window": None}
    if r == 1:
        b.vector("indexer_append", _v(convert=tok * hd) if c.kv != c.act else {}, shape=(tok, hd), ins=[(key, key.bytes)],
                 outs=[(cache, tok * hd * _fb(c.kv))], fusion=grp)
    else:
        gate = b.act("index_pool_gate", tok * hd)
        _linear(b, "indexer_pool", "attn.indexer_pool", "indexer", x, gate, cols=hd, full_cols=hd, k=d)
        state = b.tensor(f"{b.prefix}.index_tail", _state_cls(b, "recurrent_state"), B * r * 2 * hd * _fb(c.act), c.act,
                         shared=False)
        _pool(b, "indexer_compress", tok, hd, r, [(key, key.bytes), (gate, gate.bytes)], cache, tok / r * hd * _fb(c.kv),
              state, 2 * hd, grp)
    if c.phase == "decode":
        groups, group_sum = float(S // r), float(S // r) * T
    else:
        groups, group_sum = float(S // r), _floor_sum(S, r) - _floor_sum(S - T, r)
    _index_scores(b, heads=h, all_heads=ix.n_heads, head_dim=hd, query=q, weights=weights, keys=cache, key_groups=groups,
                  group_sum=group_sum, output_rows=output_rows)


def _pool(b: _Builder, nm: str, tok: float, width: int, ratio: int, ins: _Rows, out: Tensor, out_bytes: float,
          state: Tensor, state_cols: int, grp: str, *, span: int = 1, extra: Optional[Dict[str, float]] = None) -> None:
    """Softmax-weighted pooling of every ``ratio`` tokens into one row (``span`` = 2: each row also reads the previous
    group). Decode writes one token's slot per step and pools once every ``ratio`` steps (amortized)."""
    c = b.c
    n = tok * width * span
    vops = _vadd(_v(add=n), _softmax(n / ratio, ratio), _v(fma=n), extra or {})
    if c.phase == "decode":
        rw = [(state, state.bytes / ratio * (c.T if c.T > 1 else 1), c.B * c.T * state_cols * _fb(state.fmt))]
    else:
        rw = [(state, 0.0, state.bytes)]
    b.vector(nm, vops, shape=(tok, width * span), ins=ins, outs=[(out, out_bytes)], rw=rw, fusion=grp)


# ---- DeepSeek V4 / V4.1 --------------------------------------------------------------


def _foreign(b: _Builder, name: str, cls: str, nbytes: float, fmt: str, row: float, ratio: int) -> Tensor:
    """A cache that another layer fills. In a pipeline whose stage boundary separates the two, this stage keeps its own
    copy and receives the new rows with the hidden states."""
    known = name in b.t
    cache = b.tensor(name, _state_cls(b, cls), nbytes, fmt, shared=False)
    if not known:
        c, new = b.c, b.c.B * b.c.T / ratio * row
        short = name.rpartition(".")[2]
        b.vector(f"{short}.receive", {}, shape=(max(1.0, c.B * c.T / ratio), row), outs=[(cache, new)],
                 fusion=b.name(f"{short}.receive"))
        b.collective(f"{short}.pp_receive", "p2p", new, 2, "pp")
        if not c.training:
            b.kv_growth[name] = {"bytes_per_group": c.B * row, "positions_per_group": ratio, "window": None}
        _note(b, "a pipeline stage that reads another stage's compressed KV rows keeps its own copy of them")
    return cache


def _compress(b: _Builder, x: Tensor, *, key: str, width: int, ratio: int, overlap: bool, position_bias: bool,
              cache: Tensor, rope: int) -> Optional[Tensor]:
    """One learned compressor: project tokens to rows (and pooling gates), pool each group, normalize, rotate, store.
    Returns the unrotated rows (index keys are projected from them)."""
    c, d = b.c, b.cfg.hidden_size
    tok, span = c.tok, 2 if overlap else 1
    cols = width * span * (2 if ratio > 1 else 1)
    fmt = "fp32" if ratio > 1 else c.act                    # the reference pools in fp32
    raw = b.act(f"{key}_rows", tok * cols, fmt=fmt)
    _linear(b, f"{key}_proj", f"attn.{key}", "compressor", x, raw, cols=cols, full_cols=cols, k=d,
            cfmt="fp32" if ratio > 1 else None)
    vectors = width + (ratio * width * span if position_bias else 0)
    wv = _vector_weight(b, f"attn.{key}_vectors", vectors, vectors)
    new = tok / ratio
    row = width * _fb(cache.fmt)
    latent = b.act(f"{key}_latent", new * width)
    finish = _vadd(_rms(new, width), _v(rotate=new * min(rope, width), convert=new * width))
    ins = [(raw, raw.bytes), (wv, wv.bytes)]
    if ratio > 1:
        state = b.tensor(f"{b.prefix}.{key}_state", _state_cls(b, "recurrent_state"), c.B * ratio * span * cols * _fb("fp32"),
                         "fp32", shared=False)
        _pool(b, f"{key}_pool", tok, width, ratio, ins, latent, latent.bytes, state, cols, b.name(key), span=span,
              extra=_rms(new, width))
        finish = _v(rotate=new * min(rope, width), convert=new * width)
        ins = [(latent, latent.bytes)]
    else:
        b.vector(f"{key}_norm", _rms(new, width), shape=(new, width), ins=ins, outs=[(latent, latent.bytes)],
                 fusion=b.name(key))
        finish = _v(rotate=new * min(rope, width), convert=new * width)
        ins = [(latent, latent.bytes)]
    b.vector(f"{key}_append", finish, shape=(max(1.0, new), width), ins=ins, outs=[(cache, new * row)], fusion=b.name(key))
    return latent


def compressed_attention(b: _Builder, ls: LayerSpec, a: CompressedAttentionSpec, x: Tensor, out: Tensor) -> None:
    """DeepSeek V4 attention: one K = V row per token for all heads, read from the last ``window`` tokens and from
    pooled rows (all of them, or the ones an indexer selected)."""
    c, d = b.c, b.cfg.hidden_size
    tok, B, T, S, hd = c.tok, c.B, c.T, c.S, a.head_dim
    h = _heads_per_chip(a.n_heads, c.tp, "num_attention_heads")
    decode, ratio = c.phase == "decode", a.compress_ratio
    if decode and T != 1:
        raise ValueError("compressed attention decodes one token per step")
    low = b.act("attn_q_low", tok * a.q_lora_rank)
    _linear(b, "q_a_proj", "attn.q_a_proj", "attn", x, low, cols=a.q_lora_rank, full_cols=a.q_lora_rank, k=d)
    _norm(b, "q_a_norm", tok, a.q_lora_rank, low, low, _vector_weight(b, "attn.q_a_norm", a.q_lora_rank, a.q_lora_rank))
    q = b.act("attn_q", tok * h * hd)
    _linear(b, "q_b_proj", "attn.q_b_proj", "attn", low, q, cols=h * hd, full_cols=a.n_heads * hd, k=a.q_lora_rank)
    if a.q_rms:
        b.vector("q_norm", _rms(tok * h, hd), shape=(tok * h, hd), ins=[(q, q.bytes)], outs=[(q, q.bytes)],
                 fusion=b.name("q_norm.norm"))
    kv = b.act("attn_kv", tok * hd)
    _linear(b, "kv_proj", "attn.kv_proj", "attn", x, kv, cols=hd, full_cols=hd, k=d)
    _norm(b, "kv_norm", tok, hd, kv, kv, _vector_weight(b, "attn.kv_norm", hd, hd))
    _rope(b, "rope", tok * (h + 1), a.rope_head_dim, (q, kv))

    window_fmt = _cache_fmt(b, a.window_fmt)
    slots = min(S, a.window)
    if not c.training:
        row = hd * _fb(window_fmt)
        window = b.tensor(f"{b.prefix}.kv", "kv_cache", B * slots * row, window_fmt, shared=False)
        b.kv_growth[window.name] = {"bytes_per_group": B * row, "positions_per_group": 1, "window": a.window}
        stored = B * min(T, slots)
        b.vector("kv_append", _v(convert=stored * hd) if window_fmt != c.act else {}, shape=(stored, hd),
                 ins=[(kv, kv.bytes * stored / tok)], outs=[(window, stored * row)], fusion=b.name("kv_append"))

    rows: List[Tuple[Tensor, float]] = [(window, B * slots * row)] if decode else [(kv, kv.bytes)]
    n_keys = float(slots) if decode else float(S)
    key_sum = n_keys if decode else _causal_rows(S, a.window, 1, False) - _causal_rows(S - T, a.window, 1, False)
    if ratio:
        pooled = S // ratio
        fmt = _cache_fmt(b, a.compressed_fmt)
        row = hd * _fb(fmt)
        name, nbytes = f"L{a.kv_layer}.kv_compressed", B * math.ceil(S / ratio) * row
        latent = None
        if a.kv_layer == ls.index:
            cache = b.tensor(name, _state_cls(b, "kv_cache"), nbytes, fmt, shared=False)
            if not c.training:
                b.kv_growth[name] = {"bytes_per_group": B * row, "positions_per_group": ratio, "window": None}
            latent = _compress(b, x, key="compressor", width=hd, ratio=ratio, overlap=a.overlap,
                               position_bias=a.position_bias, cache=cache, rope=a.rope_head_dim)
        else:
            cache = _foreign(b, name, "kv_cache", nbytes, fmt, row, ratio)
        picked = pooled if a.selected_rows is None else min(pooled, a.selected_rows)
        if a.indexer is not None:
            _row_indexer(b, ls, a, x, low, latent, float(max(1, picked)))
        if decode:
            src, nb = cache, B * pooled * row
            if a.selected_rows is not None and picked:
                if "buf.kv_selection" not in b.t:      # selected by a layer of an earlier pipeline stage
                    b.collective("kv_selection.pp_receive", "p2p", B * T * picked * _fb("int32"), 2, "pp")
                index = b.act("kv_selection", B * T * picked, fmt="int32")
                src = b.act("attn_selected_kv", B * T * picked * hd, fmt=fmt, transient=True)
                nb = src.bytes
                b.gather("kv_select", B * T * picked, row, src=[(cache, nb), (index, index.bytes)], outs=[(src, nb)],
                         fusion=b.name("attention"))
            if picked:
                rows.append((src, nb))
            n_keys += picked
            key_sum += picked
        elif pooled:
            joined = b.act("attn_kv_joined", B * (S + pooled) * hd)
            b.vector("kv_concat", _v(convert=B * pooled * hd) if fmt != c.act else {}, shape=(B * (S + pooled), hd),
                     ins=[*rows, (cache, B * pooled * row)], outs=[(joined, joined.bytes)], fusion=b.name("kv_concat"))
            rows = [(joined, joined.bytes)]
            n_keys += pooled
            limit = pooled if a.selected_rows is None else a.selected_rows
            key_sum += _pooled_rows(S, ratio, limit) - _pooled_rows(S - T, ratio, limit)
    sinks = _vector_weight(b, "attn.sinks", h, a.n_heads, fmt="fp32")
    ao = b.act("attn_out", tok * h * hd)
    _attend(b, heads=h, shared_kv=True, key_sum=key_sum, n_keys=n_keys, kdim=hd, vdim=hd, q=q, keys=rows, values=None,
            out=ao, sinks=sinks)
    if not c.training:
        _note(b, "DeepSeek V4 attention: keys and values are the same row, read once per layer")
    _rope(b, "out_rope", tok * h, a.rope_head_dim, (ao,))
    # grouped low-rank output projection: each group of heads has its own o_a block; the summed o_b output is reduced
    groups = max(1, a.o_groups // c.tp) if a.o_groups % c.tp == 0 or c.tp % a.o_groups == 0 else 0
    if not groups or (h * hd) % groups:
        raise ValueError(f"o_groups={a.o_groups} cannot be split over tp={c.tp}")
    cols = h * hd // groups
    lo = b.act("attn_o_low", tok * groups * a.o_lora_rank)
    full = a.n_heads * hd * a.o_lora_rank
    wa = b.weight("attn.o_a_proj", "attn", h * hd * a.o_lora_rank, full,
                  matrices=[(a.o_lora_rank, a.n_heads * hd // a.o_groups, groups)], tp_sharded=c.tp > 1)
    b.matmul("o_a_proj", tok, a.o_lora_rank, cols, groups, w=wa, component="attn", ins=[(ao, ao.bytes)],
             outs=[(lo, lo.bytes)], fusion=b.name("o_a_proj.gemm_epilogue"))
    _linear(b, "o_b_proj", "attn.o_b_proj", "attn", lo, out, cols=d, full_cols=d, k=groups * a.o_lora_rank,
            full_k=a.o_groups * a.o_lora_rank, transposed=True)
    if c.tp > 1:
        b.collective("attn.tp_allreduce", "all_reduce", out.bytes, c.tp, "tp", operand=out)


def _pooled_rows(n: int, ratio: int, limit: int) -> float:
    """sum_{i=1..n} min(floor(i / ratio), limit)."""
    full = limit * ratio
    return _floor_sum(n, ratio) if n <= full else _floor_sum(full, ratio) + float(n - full) * limit


def _row_indexer(b: _Builder, ls: LayerSpec, a: CompressedAttentionSpec, x: Tensor, low: Tensor, latent: Optional[Tensor],
                 picked: float) -> None:
    """Selects compressed rows: 4-bit query heads against one key per row, built here or by an earlier layer."""
    c, d, ix = b.c, b.cfg.hidden_size, a.indexer
    assert ix is not None
    B, T, S, r, hd = c.B, c.T, c.S, a.compress_ratio, ix.head_dim
    h, q, weights = _index_query(b, x, low, d, a.q_lora_rank, ix.n_heads, hd)
    _rope(b, "indexer_rope", c.tok * h, min(a.rope_head_dim, hd), (q,))
    fmt = _cache_fmt(b, a.index_fmt)
    row = hd * _fb(fmt)
    name, nbytes = f"L{ix.key_layer}.index_k", B * math.ceil(S / r) * row
    if ix.key_layer != ls.index:
        cache = _foreign(b, name, "kv_cache", nbytes, fmt, row, r)
    else:
        cache = b.tensor(name, _state_cls(b, "kv_cache"), nbytes, fmt, shared=False)
        if not c.training:
            b.kv_growth[name] = {"bytes_per_group": B * row, "positions_per_group": r, "window": None}
        if ix.keys_from_latent:
            assert latent is not None
            new = c.tok / r
            key = b.act("index_k_new", new * hd)
            _linear(b, "indexer_k_proj", "attn.indexer_k_proj", "indexer", latent, key, cols=hd, full_cols=hd,
                    k=a.head_dim, rows=new)
            wn = _vector_weight(b, "attn.indexer_k_norm", hd, hd)
            b.vector("indexer_append", _vadd(_rms(new, hd), _v(rotate=new * min(a.rope_head_dim, hd), convert=new * hd)),
                     shape=(max(1.0, new), hd), ins=[(key, key.bytes), (wn, wn.bytes)], outs=[(cache, new * row)],
                     fusion=b.name("indexer"))
        else:
            _compress(b, x, key="indexer_compressor", width=hd, ratio=r, overlap=a.overlap, position_bias=a.position_bias,
                      cache=cache, rope=a.rope_head_dim)
    groups = float(S // r)
    group_sum = groups * T if c.phase == "decode" else _floor_sum(S, r) - _floor_sum(S - T, r)
    if ix.candidate_rows is not None:
        _note(b, "candidate-restricted indexers score every compressed row and mask, as the reference does")
    if groups:
        _index_scores(b, heads=h, all_heads=ix.n_heads, head_dim=hd, query=q, weights=weights, keys=cache,
                      key_groups=groups, group_sum=group_sum, output_rows=picked,
                      extra_compares=1.0 if ix.candidate_rows is not None else 0.0)


# ---- Mamba-2 -------------------------------------------------------------------------


def _replay_window(b: _Builder) -> int:
    window, where = b.c.opt.recurrent_replay_window, b.c.opt.recurrent_replay_products
    if type(window) is not int or window < 1 or where not in ("vector", "matrix"):
        raise ValueError("recurrent_replay_window is a whole number of steps, at least 1, and recurrent_replay_products vector or matrix")
    _note(b, f"ReplaySSM: the state is read every step and written once in {window}; each step stands for the average of a window, "
             f"with {(window - 1) / 2:g} buffered inputs, outer products on the {where} units.")
    return window


def replay_gated_deltanet(b: _Builder, heads: int, kheads: int, dk: int, dv: int, decays: int, state: Tensor, qkv: Tensor, core: Tensor, norms) -> None:
    """ReplaySSM's Gated DeltaNet step (its Algorithm 6). The step needs the state at two vectors, k and q, so it rebuilds it from the checkpoint and the h buffered (u, k) pairs,
    reads both, and writes the state back when the buffer is full. ``heads`` and ``kheads`` count every user's."""
    window, act, grp = _replay_window(b), b.c.act, b.name("gdn_recurrent")
    h, cells = (window - 1) / 2.0, heads * dk * dv
    row = (heads * (dv + decays) + kheads * dk) * _fb(act)
    buffer = b.tensor(f"{b.prefix}.gdn_replay", "recurrent_state", window * row, act, shared=False)
    matrix = b.c.opt.recurrent_replay_products == "matrix"
    # decay and read at k and at q; the new pair adds its own part of the output (k . q) u
    ops = _vadd(_v(exp=heads * decays, mul=cells + 2 * heads * dv, add=heads * dv, fma=(2 + (0 if matrix else h)) * cells + heads * (dk + dv)), norms)
    if matrix and h:
        b.matmul("replay_state", dk, dv, max(1, round(h)), heads, flops=2.0 * h * cells, ins=[(buffer, h * row)], fusion=grp, token_dim=False)
    b.vector("state_replayed", ops, shape=(heads * dv, dk), ins=[(qkv, qkv.bytes)], outs=[(core, core.bytes)], fusion=grp,
             rw=[(state, state.bytes, state.bytes / window), (buffer, 0.0 if matrix and h else h * row, row)])


def _replay_mamba2(b: _Builder, groups: int, h: int, hd: int, N: int, state: Tensor, proj: Tensor, share: float, y: Tensor, grp: str) -> None:
    """ReplaySSM's Mamba-2 step (its Algorithm 2): y = decay (S0 q) + sum over the buffer of v (k . q), and once a window the state takes the buffer in."""
    window, act, B = _replay_window(b), b.c.act, b.c.B
    past, inner, cells = (window - 1) / 2.0, B * h * hd, B * h * hd * N
    row = (inner + B * groups * N + B * h) * _fb(act)
    buffer = b.tensor(f"{b.prefix}.ssm_replay", "recurrent_state", window * row, act, shared=False)
    matrix = b.c.opt.recurrent_replay_products == "matrix"
    b.vector("ssm_replayed", _v(mul=2 * inner + (past + 1) * B * h, fma=cells + (past + 1) * (B * groups * N + inner) + inner), shape=(inner, N),
             ins=[(proj, proj.bytes * share)], rw=[(state, state.bytes, 0.0), (buffer, past * row, row)], outs=[(y, y.bytes)], fusion=grp)
    # the flush, spread over its window: the outer products of ``window`` inputs, one decay
    if matrix:
        b.matmul("ssm_flush", hd, N, window, max(1, round(B * h / window)), flops=2.0 * cells, fusion=grp, token_dim=False)
    b.vector("ssm_flush_store", _v(mul=cells / window, fma=0 if matrix else cells), shape=(inner, N), rw=[(state, 0.0, state.bytes / window)], fusion=grp)


def mamba2(b: _Builder, ls: LayerSpec, m: Mamba2Spec, x: Tensor, out: Tensor) -> None:
    """Mamba-2 mixer. Decode updates and reads the fixed-size state in one pass over it; prefill and training run the
    state-space-duality form, whose chunk products are GEMMs (Dao and Gu, 2024; mamba_ssm ssd_combined)."""
    c, d = b.c, b.cfg.hidden_size
    tok, B, T, tp = c.tok, c.B, c.T, c.tp
    h = _heads_per_chip(m.n_heads, tp, "mamba_num_heads")
    groups = _heads_per_chip(m.n_groups, tp, "mamba_n_groups")
    hd, N, inner = m.head_dim, m.state_size, h * m.head_dim
    conv = inner + 2 * groups * N
    sharded = h != m.n_heads
    full = m.inner + m.conv_dim + m.n_heads
    cols = inner + conv + h
    grp = b.name("ssm")
    proj = b.act("ssm_in", tok * cols)
    _linear(b, "ssm_in_proj", "ssm.in_proj", "linear_attn", x, proj, cols=cols, full_cols=full, k=d)
    wv = _vector_weight(b, "ssm.vectors", conv * (m.conv_kernel + bool(m.conv_bias)) + 3 * h + inner * m.out_norm,
                        m.conv_dim * (m.conv_kernel + bool(m.conv_bias)) + 3 * m.n_heads + m.inner * m.out_norm)
    if m.proj_bias:
        raise NotImplementedError("biased Mamba-2 projections")
    conv_fmt = b.cfg.conv_state_fmt or c.act
    conv_state = b.tensor(f"{b.prefix}.ssm_conv_state", _state_cls(b, "recurrent_state"),
                          B * m.conv_kernel * conv * _fb(conv_fmt), conv_fmt, shared=False)
    share = proj.bytes * conv / cols
    decode = c.phase == "decode"
    n = tok * conv
    b.vector("ssm_conv1d", _vadd(_v(fma=n * m.conv_kernel, add=n if m.conv_bias else 0), _sigmoid(n), _v(mul=n)),
             shape=(tok, conv), ins=[(proj, share), (wv, wv.bytes)], outs=[(proj, share)],
             rw=[(conv_state, conv_state.bytes if decode else 0.0, conv_state.bytes)], fusion=b.name("ssm_conv1d"))
    state_fmt = c.state or m.state_fmt
    elems = B * h * hd * N
    state = b.tensor(f"{b.prefix}.ssm_state", _state_cls(b, "recurrent_state"), elems * _fb(state_fmt), state_fmt, shared=False)
    y = b.act("ssm_out", tok * inner)
    # dt = softplus(dt + bias), A = -exp(A_log): one step and one decay per head and token
    b.vector("ssm_step", _v(exp=3 * tok * h, add=2 * tok * h, mul=tok * h), shape=(tok, h), fusion=grp,
             ins=[(proj, proj.bytes * h / cols), (wv, 0.0)], outs=[(proj, proj.bytes * h / cols)])
    xbytes, bc_bytes = proj.bytes * inner / cols, proj.bytes * 2 * groups * N / cols
    if decode and c.opt.recurrent_replay_window:
        if T != 1:
            raise ValueError("recurrent_replay_window: one token a step")
        _replay_mamba2(b, groups, h, hd, N, state, proj, (inner + 2 * groups * N) / cols, y, grp)
    elif decode:
        steps = elems * T
        b.vector("ssm_update", _v(mul=steps + tok * inner, fma=2 * steps + tok * inner), shape=(B * h * hd, N),
                 ins=[(proj, xbytes + bc_bytes)], rw=[(state, state.bytes, state.bytes)], outs=[(y, y.bytes)], fusion=grp)
    else:
        L = min(m.chunk_size, T)
        chunks = B * math.ceil(T / L)
        cells = chunks * h
        gram = b.act("ssm_gram", chunks * groups * L * L, fmt=c.opt.score_fmt, transient=True)
        b.matmul("ssm_chunk_gram", L, L, N, chunks * groups, ins=[(proj, bc_bytes)], outs=[(gram, gram.bytes)], fusion=grp,
                 token_dim=False, recompute=True)
        kernel = b.act("ssm_kernel", cells * L * L, fmt=c.opt.score_fmt, transient=True)
        half = cells * L * (L + 1) / 2.0
        b.vector("ssm_chunk_decay", _v(add=half, exp=half, mul=half), shape=(cells * L, L), ins=[(gram, gram.bytes)],
                 outs=[(kernel, kernel.bytes)], fusion=grp)
        b.matmul("ssm_chunk_mix", L, hd, L, cells, ins=[(kernel, kernel.bytes), (proj, xbytes)], outs=[(y, y.bytes)],
                 fusion=grp, token_dim=False)
        carry = b.act("ssm_chunk_states", cells * hd * N, fmt=state_fmt, transient=True)
        b.matmul("ssm_chunk_state", N, hd, L, cells, ins=[(proj, xbytes + bc_bytes / 2)], outs=[(carry, carry.bytes)],
                 fusion=grp, token_dim=False)
        b.vector("ssm_chunk_scan", _v(exp=cells, fma=cells * hd * N), shape=(cells * hd, N), fusion=grp,
                 rw=[(carry, carry.bytes, carry.bytes)], outs=[(state, state.bytes)])
        carried = b.act("ssm_carried", tok * inner, transient=True)
        b.matmul("ssm_chunk_readout", L, hd, N, cells, ins=[(proj, bc_bytes / 2), (carry, carry.bytes)],
                 outs=[(carried, carried.bytes)], fusion=grp, token_dim=False)
        b.vector("ssm_chunk_add", _v(exp=tok * h, fma=2 * tok * inner), shape=(tok, inner), ins=[(carried, carried.bytes)],
                 rw=[(y, y.bytes, y.bytes)], fusion=grp)
        if c.training:      # products of two slices of the input projection: each has a second gradient
            for leaf in ("ssm_chunk_gram", "ssm_chunk_state"):
                op = next(o for o in reversed(b.ops) if o.name == b.name(leaf))
                b.second_gradients[op.name] = (op.k, op.n, op.m, op.flops)
    # RMSNorm(y * silu(gate)): one norm over all heads, so its sum of squares is reduced over the TP group
    n = tok * inner
    if sharded and m.out_norm:
        b.collective("ssm_norm.tp_allreduce", "all_reduce", tok * _fb("fp32"), tp, "tp")
    b.vector("ssm_gated_norm", _vadd(_sigmoid(n), _v(mul=2 * n), _rms(tok, inner) if m.out_norm else {}), shape=(tok, inner),
             ins=[(y, y.bytes), (proj, xbytes), (wv, 0.0)], outs=[(y, y.bytes)], fusion=b.name("ssm_gated_norm.norm"))
    _linear(b, "ssm_out_proj", "ssm.out_proj", "linear_attn", y, out, cols=d, full_cols=d, k=inner, full_k=m.inner,
            transposed=True)
    if sharded:
        b.collective("ssm.tp_allreduce", "all_reduce", out.bytes, tp, "tp", operand=out)


# ---- manifold hyper-connections --------------------------------------------------------


def mhc_pre(b: _Builder, key: str, hyper: Tensor, mixed: Tensor, layer: Optional[int]) -> None:
    """Block input of an mHC sublayer: project the normalized streams to the mixing weights, make the stream mixing
    matrix doubly stochastic, and collapse the streams."""
    c, hc, d = b.c, b.cfg.hyper_connections, b.cfg.hidden_size
    assert isinstance(hc, ManifoldHyperConnectionSpec)
    n, tok, w = hc.n_streams, _sp_tokens(c), hc.n_streams * d
    grp = b.name(key)
    part = hyper.bytes * tok / c.tok
    if layer is None and hc.final != "learned":     # the streams' mean, or the collapse the last block already mixed
        b.vector(f"{key}.collapse", _v(fma=tok * w), shape=(tok * d, n), ins=[(hyper, part)], outs=[(mixed, mixed.bytes)],
                 fusion=grp)
        return
    rows = hc.mix_dim if layer is not None else n
    normed = b.act("hc_normed", tok * w, fmt="fp32", transient=True)
    b.vector(f"{key}.norm", _v(mul=2 * tok * w, reduce=tok * w, rsqrt=tok), shape=(tok, w), ins=[(hyper, part)],
             outs=[(normed, normed.bytes)], fusion=grp)
    proj = b.weight(f"{key}.proj", "hc", rows * w, rows * w, matrices=[(rows, w, 1)], layer=layer)
    raw = b.act("hc_raw", tok * rows, fmt="fp32", transient=True)
    b.matmul(f"{key}.proj", tok, rows, w, w=proj, component="hc", ins=[(normed, normed.bytes)], outs=[(raw, raw.bytes)],
             fusion=grp, cfmt="fp32")
    vectors = rows + (3 if layer is not None else 1)
    wv = _vector_weight(b, f"{key}.vectors", vectors, vectors, fmt="fp32", layer=layer)
    mix = b.act("hc_mix" if layer is not None else "hc_final_mix", tok * rows, fmt="fp32")
    vops = _vadd(_v(fma=tok * rows), _sigmoid(tok * (2 * n if layer is not None else n)))
    if layer is not None:
        cells = tok * n * n
        vops = _vadd(vops, _softmax(tok * n, n), _v(reduce=2 * hc.sinkhorn_iters * cells, div=2 * hc.sinkhorn_iters * cells))
    b.vector(f"{key}.weights", vops, shape=(tok, rows), ins=[(raw, raw.bytes), (wv, wv.bytes)], outs=[(mix, mix.bytes)],
             fusion=grp, cfmt="fp32")
    b.vector(f"{key}.collapse", _v(fma=tok * w), shape=(tok * d, n), ins=[(hyper, part), (mix, mix.bytes * n / rows)],
             outs=[(mixed, mixed.bytes)], fusion=grp)


def mhc_post(b: _Builder, key: str, hyper: Tensor, block_out: Tensor) -> None:
    """streams <- mixing matrix x streams + output gates x block output."""
    c, hc, d = b.c, b.cfg.hyper_connections, b.cfg.hidden_size
    n, tok = hc.n_streams, _sp_tokens(c)
    mix = b.act("hc_mix", tok * hc.mix_dim, fmt="fp32")
    part = hyper.bytes * tok / c.tok
    b.vector(f"{key}.inject", _v(fma=tok * n * d * (n + 1)), shape=(tok * d, n),
             ins=[(block_out, block_out.bytes), (mix, mix.bytes * (n * n + n) / hc.mix_dim)], rw=[(hyper, part, part)],
             fusion=b.name(f"{key}.inject"))
