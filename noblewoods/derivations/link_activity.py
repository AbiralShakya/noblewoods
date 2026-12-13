"""Bit-toggle activity of the data that actually crosses the tile links (replaces ``activity: 0.5``).

The constant
------------
Every link in the 45 nm tile presets (``sram_bus``, ``die_xing``, ``hbm_phy``, ``sedram_if``) and the
silicon tech default (``silicon/presets/45nm_legacy.yaml link_defaults.activity``) is characterized at
a bit-toggle probability of 0.5, i.e. i.i.d. uniform random bits. A derived link's dynamic energy is
linear in that probability (``fixed_pj_per_bit + activity x switching_pj_per_toggle``), so the value
the workload really has sets the link energy.

The mechanism
-------------
A lane of a ``W``-lane synchronous link carries bit ``b`` of word ``j`` of every beat (words packed
contiguously, ``W / word_bits`` words per beat; the packing of ``weight_stats._pack_beats``
``word_contiguous``). Its toggle probability is ``P(bit b of word i != bit b of word i + W/word_bits)``
over the stream of words *in the order the hardware moves them*. :func:`toggle_stats` computes it
exactly (every lane, every beat) for a word stream; the rest of this module produces those streams from
real tensors:

* weights (:func:`weight_stream`): read from the safetensors checkpoint, quantized to the stored
  format (int8 symmetric per output channel, fp8 e4m3 per output channel, bf16 as stored; mxfp8/nvfp4
  with in-band block scales via ``workloads.weight_stats``), then ordered as the 256x256
  weight-stationary array loads them (``ws_tile``, the default, see :data:`WEIGHT_ORDERS`);
* KV cache (:func:`kv_stream`): the K (after k-norm and RoPE) and V a real forward pass caches, read
  per layer as a decode step reads them (head-major ``[kv_head, token, head_dim]``, the Hugging Face
  cache layout; token-major as the sensitivity);
* activations (:func:`decode_activation_stream`): the inputs and stored outputs of every linear layer
  of one token, in execution order, i.e. what a batch-1 decode step moves over the SRAM bus.

The result per tensor class and format is published in ``data/derivations/link_activity.json`` and turned
into the evaluator's ``link_activity`` mapping (``{tensor name: p}``) for a workload by :func:`activity_map`.

Run ``python -m noblewoods.derivations.link_activity publish`` from the source checkout to
summarize the cached measurements and verify the stored checkpoint slice. The ``headline`` stage
also measures slabs of pinned checkpoints by HTTP range requests. Activation and KV provenance
records the original forward-pass measurements. :func:`summarize_runtime` accepts captured arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from noblewoods._resources import resource_path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = resource_path("data", "derivations", "link_activity.json")
CHECK_SLICE_PATH = REPO / "data" / "derivations" / "link_activity_check_slice.npy"
TEXT_PATH = REPO / "data" / "derivations" / "link_activity_text.json"

WORD_BITS = {"int8": 8, "fp8_e4m3": 8, "bf16": 16, "fp32": 32, "mxfp8": 8, "nvfp4": 4}
# Lane counts of the links the tile presets model (characterization reference widths).
LINK_LANES = {
    "hbm_phy": 1024,          # JEDEC HBM3 DQ
    "sram_bus_25d": 4096,     # interposer trace lane group
    "sram_bus_2d": 8192,      # M8 distribution wire lane group
    "sram_bus_3d": 32768,     # hybrid bond lane group (512 banks x 64 bit)
}
ARRAY_DIM = 256               # the tiles' 256x256 weight-stationary array
# Stream orders of a weight matrix W[n_out, k_in] (Hugging Face layout):
#   ws_tile        256x256 tiles (n-block outer, k-block inner); inside a tile one array row per k, i.e.
#                  W[n0:n0+256, k] for k = k0..k0+255. PE(i, j) of a TPU-style weight-stationary array
#                  holds W[n=j, k=i] (inputs enter row i, partial sums run down column j) and the weight
#                  FIFO shifts one row per cycle, so this is the order the array consumes; the default.
#   ws_tile_nmajor same tiles, rows = output channels (the transposed array orientation).
#   row_major      the checkpoint's own order (W[n, k], k fastest).
#   col_major      W^T flattened (n fastest over the whole matrix).
WEIGHT_ORDERS = ("ws_tile", "ws_tile_nmajor", "row_major", "col_major")
KV_ORDERS = ("head_major", "token_major")


# --------------------------------------------------------------------------------------
# Formats -> transmitted words
# --------------------------------------------------------------------------------------

def encode_words(x: Any, fmt: str) -> np.ndarray:
    """Words a link carries for tensor ``x`` in ``fmt``, same shape as ``x``.

    Scaled formats are scaled per row (the last axis): per output channel for a ``[n_out, k_in]``
    weight, per token for a ``[tokens, d]`` activation, per (token, head) for ``[..., head_dim]`` KV.
    int8: symmetric, ``round(x / amax * 127)`` clipped to +-127, two's complement (the quantizer of
    ``workloads.weight_stats.quantize_tensor_to_bits``). fp8_e4m3: ``x / (amax / 448)`` cast to
    ``float8_e4m3fn`` (round to nearest even). bf16 / fp32: IEEE bits (bf16 rounded to nearest even;
    a bf16 checkpoint passes unchanged). Scale words (one per row) are not included.
    """
    from workloads.weight_stats import _quantize_fp8_e4m3_positive

    if fmt not in ("int8", "fp8_e4m3", "bf16", "fp32"):
        raise ValueError(f"encode_words: fmt {fmt!r} not one of int8, fp8_e4m3, bf16, fp32 "
                         "(mxfp8/nvfp4 go through workloads.weight_stats, see block_format_words)")
    if fmt == "int8":
        w = np.asarray(x, dtype=np.float64)
        amax = np.maximum(np.max(np.abs(w), axis=-1, keepdims=True), 1e-30)
        return np.clip(np.round(w / amax * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    w = np.asarray(x, dtype=np.float32)
    if fmt == "fp32":
        return w.view(np.uint32)
    if fmt == "bf16":
        bits = w.view(np.uint32)
        rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        return np.where(np.isnan(w), np.uint16(0x7FC0), rounded)
    amax = np.maximum(np.max(np.abs(w), axis=-1, keepdims=True), np.float32(1e-30))
    with np.errstate(invalid="ignore"):
        scaled = w / (amax / np.float32(448.0))
    codes, _ = _quantize_fp8_e4m3_positive(scaled)
    codes = np.where(np.isnan(scaled), np.uint8(0x7F), codes)
    return codes | (np.signbit(scaled).astype(np.uint8) << 7)


def block_format_words(w2d: np.ndarray, fmt: str) -> np.ndarray:
    """mxfp8 / nvfp4 words of a row-major weight stream with the block scales in band
    (``workloads.weight_stats.quantize_tensor_to_bits``: E8M0 byte after every 32 mxfp8 elements; two
    E4M3 nibbles after every 16 nvfp4 nibbles). The blocks run along k, so only ``row_major`` order."""
    from workloads.weight_stats import quantize_tensor_to_bits

    bits, _ = quantize_tensor_to_bits(np.asarray(w2d, dtype=np.float64).reshape(-1), fmt)  # type: ignore[arg-type]
    wb = bits.shape[1]
    return (bits.astype(np.uint16) << np.arange(wb, dtype=np.uint16)[None, :]).sum(axis=1).astype(np.uint8)


# --------------------------------------------------------------------------------------
# Toggle statistics of a word stream on a link
# --------------------------------------------------------------------------------------

def _bit_fraction(words: np.ndarray, word_bits: int) -> np.ndarray:
    """Fraction of ``words`` with each bit (LSB first) set."""
    n = max(int(words.size), 1)
    return np.array([np.count_nonzero(words & words.dtype.type(1 << b)) / n for b in range(word_bits)])


def toggle_stats(words: np.ndarray, word_bits: int, lanes: int) -> Dict[str, Any]:
    """Exact per-lane toggle probability of ``words`` (1-D, in stream order) on a ``lanes``-wide link.

    Beat ``t`` carries words ``t*K .. t*K+K-1`` (``K = lanes / word_bits``), bit ``b`` of word ``j`` on
    lane ``j*word_bits + b``; the lane toggles between beats when the bit differs. Returns the mean over
    all lanes and beat pairs (``toggle``), the mean per bit position (``per_bit``, LSB first), the
    probability each bit position is 1 (``p_one``) and the toggle i.i.d. bits with those
    probabilities would have, ``mean(2 p (1-p))`` (``iid_toggle``: what reordering cannot beat on
    average; the gap to ``toggle`` is the correlation between beat-neighbours).
    """
    if lanes % word_bits:
        raise ValueError(f"lanes={lanes} is not a multiple of the {word_bits}-bit word")
    k = lanes // word_bits
    w = np.asarray(words).reshape(-1)
    n_beats = w.size // k
    if n_beats < 2:
        raise ValueError(f"need at least two beats: {w.size} words, {k} words per beat")
    w = w[: n_beats * k]
    if word_bits == 4:
        x = (w[k:] ^ w[:-k]) & 0xF
    else:
        x = w[k:] ^ w[:-k]
    per_bit = _bit_fraction(x, word_bits)
    p_one = _bit_fraction(w, word_bits)
    return {"toggle": float(per_bit.mean()), "per_bit": [round(float(v), 5) for v in per_bit],
            "p_one": [round(float(v), 5) for v in p_one], "iid_toggle": float(np.mean(2 * p_one * (1 - p_one))),
            "beats": int(n_beats), "lanes": int(lanes), "word_bits": int(word_bits)}


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount(x: np.ndarray, word_bits: int) -> np.ndarray:
    if word_bits == 4:
        return _POP8[x & 0xF]
    b = np.ascontiguousarray(x).view(np.uint8).reshape(x.shape + (word_bits // 8,))
    return _POP8[b].sum(axis=-1)


def bus_invert_toggle(words: np.ndarray, word_bits: int, lanes: int) -> float:
    """Toggles per payload bit-slot with Bus-Invert coding (Stan & Burleson 1995) per word, one flag lane per
    word: a word is sent inverted when more than half its lanes would otherwise toggle against what the
    lanes last carried. Flag-lane toggles are counted; the codec's own energy is not (the caller prices it)."""
    k = lanes // word_bits
    w = np.asarray(words).reshape(-1)
    n_beats = w.size // k
    beats = w[: n_beats * k].reshape(n_beats, k)
    mask = np.array((1 << word_bits) - 1, dtype=beats.dtype)
    prev, prev_f = beats[0].copy(), np.zeros(k, dtype=bool)
    tog = 0
    for t in range(1, n_beats):
        h = _popcount(beats[t] ^ prev, word_bits)
        inv = h > word_bits // 2
        tx = np.where(inv, (~beats[t]) & mask, beats[t])
        tog += int(_popcount(tx ^ prev, word_bits).sum()) + int(np.count_nonzero(inv != prev_f))
        prev, prev_f = tx, inv
    return tog / float((n_beats - 1) * k * word_bits)


# --------------------------------------------------------------------------------------
# Stream orders
# --------------------------------------------------------------------------------------

def weight_stream(words2d: np.ndarray, order: str = "ws_tile", tile: int = ARRAY_DIM) -> np.ndarray:
    """1-D word stream of a ``[n_out, k_in]`` weight matrix in ``order`` (:data:`WEIGHT_ORDERS`).
    Edge tiles smaller than ``tile`` are sent as they are (shorter rows), not padded."""
    w = np.asarray(words2d)
    if order == "row_major":
        return w.reshape(-1)
    if order == "col_major":
        return np.ascontiguousarray(w.T).reshape(-1)
    if order not in ("ws_tile", "ws_tile_nmajor"):
        raise ValueError(f"order must be one of {WEIGHT_ORDERS}, got {order!r}")
    n, kk = w.shape
    parts = []
    for n0 in range(0, n, tile):
        for k0 in range(0, kk, tile):
            blk = w[n0:n0 + tile, k0:k0 + tile]
            parts.append((blk.T if order == "ws_tile" else blk).reshape(-1))
    return np.concatenate(parts)


def kv_stream(k_words: np.ndarray, v_words: np.ndarray, order: str = "head_major") -> np.ndarray:
    """One layer's cache read in a decode step: all of K then all of V, each ``[kv_heads, tokens, head_dim]``
    words. head_major keeps that layout (Hugging Face cache, one head's keys contiguous); token_major is
    ``[tokens, kv_heads, head_dim]`` (vLLM-style paged blocks)."""
    if order == "head_major":
        return np.concatenate([k_words.reshape(-1), v_words.reshape(-1)])
    if order == "token_major":
        return np.concatenate([np.ascontiguousarray(k_words.transpose(1, 0, 2)).reshape(-1),
                               np.ascontiguousarray(v_words.transpose(1, 0, 2)).reshape(-1)])
    raise ValueError(f"order must be one of {KV_ORDERS}, got {order!r}")


def decode_activation_stream(per_layer: Sequence[Sequence[np.ndarray]], t: int) -> np.ndarray:
    """Token ``t``'s activations in execution order: for each layer the listed tensors' row ``t``
    (each ``[tokens, d]`` words), concatenated, as a batch-1 decode step moves them."""
    return np.concatenate([a[t].reshape(-1) for layer in per_layer for a in layer])


# --------------------------------------------------------------------------------------
# Real data
# --------------------------------------------------------------------------------------

ROLES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_o", "mlp.gate_proj": "mlp_gate", "mlp.up_proj": "mlp_up",
         "mlp.down_proj": "mlp_down"}
MAX_SLAB = 1 << 20            # weights per tensor measured (whole 256-row tiles, from row 0)


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def _slab(path: Path, key: str, header: dict, data_base: int, max_elems: int = MAX_SLAB) -> np.ndarray:
    from workloads.weight_stats import _safetensors_array, _safetensors_values

    tensor, dtype = _safetensors_array(path, key, header, data_base)
    _, cols = tensor.shape
    rows = max(ARRAY_DIM, max_elems // cols // ARRAY_DIM * ARRAY_DIM)
    return _safetensors_values(tensor[:rows], dtype)


def _stats_all(words: np.ndarray, wb: int) -> Dict[str, Dict[str, Any]]:
    return {ln: toggle_stats(words, wb, lanes) for ln, lanes in LINK_LANES.items()}


def measure_weights(path: str, fmts: Sequence[str] = ("int8", "fp8_e4m3", "bf16"),
                    order_every: int = 4, bi_every: int = 8, block_every: int = 4,
                    log: Any = print) -> Dict[str, Any]:
    """Toggle stats of every projection of every layer (slab of <= MAX_SLAB weights each) in ``ws_tile``
    order for each fmt and link; other orders every ``order_every`` layers, Bus-Invert (hbm_phy, die_xing
    width) every ``bi_every`` layers, mxfp8/nvfp4 (row_major, in-band scales) every ``block_every`` layers."""
    from workloads.weight_stats import _safetensors_header

    checkpoint = Path(path)
    header, data_base = _safetensors_header(checkpoint)
    n_layers = 1 + max(int(k.split(".")[2]) for k in header if k.startswith("model.layers."))
    items = [(li, f"model.layers.{li}.{suf}.weight", role) for li in range(n_layers) for suf, role in ROLES.items()]
    head = "lm_head.weight" if "lm_head.weight" in header else "model.embed_tokens.weight"
    items.append((-1, head, "lm_head"))
    out: List[Dict[str, Any]] = []
    for li, key, role in items:
        w = _slab(checkpoint, key, header, data_base)
        rec: Dict[str, Any] = {"layer": li, "key": key, "role": role, "shape_measured": list(w.shape),
                               "fmt": {}}
        for fmt in fmts:
            wd = encode_words(w, fmt)
            wb = WORD_BITS[fmt]
            st = _stats_all(weight_stream(wd, "ws_tile"), wb)
            r: Dict[str, Any] = {"ws_tile": {ln: s["toggle"] for ln, s in st.items()},
                                 "iid": st["sram_bus_2d"]["iid_toggle"], "per_bit_2d": st["sram_bus_2d"]["per_bit"]}
            if li % order_every == 0 or li < 0:
                for o in WEIGHT_ORDERS[1:]:
                    r[o] = {ln: s["toggle"] for ln, s in _stats_all(weight_stream(wd, o), wb).items()}
            if li % bi_every == 0 and li >= 0:
                s = weight_stream(wd, "ws_tile")
                r["bus_invert"] = {ln: bus_invert_toggle(s, wb, LINK_LANES[ln]) for ln in ("hbm_phy", "sram_bus_2d")}
            rec["fmt"][fmt] = r
        if li % block_every == 0 and li >= 0:
            w32 = np.asarray(w, dtype=np.float32)
            for bf in ("mxfp8", "nvfp4"):
                wd = block_format_words(w32, bf)
                rec["fmt"][bf] = {"row_major": {ln: s["toggle"] for ln, s in _stats_all(wd, WORD_BITS[bf]).items()}}
        out.append(rec)
        log(f"  {key} {list(w.shape)} " + " ".join(f"{fm}={rec['fmt'][fm]['ws_tile']['sram_bus_2d']:.3f}"
                                                     for fm in fmts))
    return {"tensors": out}


def load_text(n_tokens: int) -> Dict[str, Any]:
    """The token text: data/derivations/link_activity_text.json (prose and code passages, with their source)."""
    d = json.loads(TEXT_PATH.read_text())
    return d


ACT_SEQ = ("attn_in", "q", "k", "v", "o_in", "o_out", "mlp_in", "down_in", "down_out")


def summarize_runtime(A: Mapping[str, Any], kv: Sequence[Tuple[Any, Any]], logits: Any, n_layers: int,
                      act_fmts: Sequence[str] = ("bf16", "int8", "fp8_e4m3"),
                      kv_fmts: Sequence[str] = ("bf16", "fp8_e4m3", "int8"), n_tok_sample: int = 64,
                      log: Any = print) -> Dict[str, Any]:
    out: Dict[str, Any] = {"activation": {}, "kv_cache": {}, "activation_fp32_logits": {}}
    T = A["0.attn_in"].shape[0]
    toks = list(range(T // 4, T, max(1, (T - T // 4) // n_tok_sample)))[:n_tok_sample]   # skip the first quarter (attention-sink rows)
    for fmt in act_fmts:
        wb = WORD_BITS[fmt]
        per_layer = [[encode_words(A[f"{li}.{n}"], fmt) for n in ACT_SEQ] for li in range(n_layers)]
        dec = {ln: [] for ln in LINK_LANES}
        for t in toks:
            s = decode_activation_stream(per_layer, t)
            for ln, lanes in LINK_LANES.items():
                dec[ln].append(toggle_stats(s, wb, lanes)["toggle"])
        # batched/prefill order: each tensor [tokens, d] row-major, tensor after tensor
        bat = {ln: float(np.mean([toggle_stats(per_layer[li][j][T // 4:].reshape(-1), wb, lanes)["toggle"]
                                  for li in range(n_layers) for j in range(len(ACT_SEQ))]))
               for ln, lanes in LINK_LANES.items()}
        per_tensor = {n: float(np.mean([toggle_stats(per_layer[li][j][toks].reshape(-1), wb, LINK_LANES["sram_bus_2d"])["toggle"]
                                        for li in range(n_layers)])) for j, n in enumerate(ACT_SEQ)}
        per_layer_dec = [float(np.mean([toggle_stats(np.concatenate([per_layer[li][j][t] for j in range(len(ACT_SEQ))]),
                                                     wb, LINK_LANES["sram_bus_2d"])["toggle"] for t in toks[:16]]))
                         for li in range(n_layers)]
        out["activation"][fmt] = {"decode": {ln: float(np.mean(v)) for ln, v in dec.items()},
                                  "decode_token_spread_2d": [float(np.min(dec["sram_bus_2d"])), float(np.max(dec["sram_bus_2d"]))],
                                  "batched": bat, "per_tensor_2d": per_tensor, "per_layer_2d": per_layer_dec}
        log(f"    activation {fmt}: decode 2D {out['activation'][fmt]['decode']['sram_bus_2d']:.3f} "
            f"batched {bat['sram_bus_2d']:.3f}")
        del per_layer
    for fmt in kv_fmts:
        wb = WORD_BITS[fmt]
        recs = {o: {ln: [] for ln in LINK_LANES} for o in KV_ORDERS}
        bi = []
        for li, (k, v) in enumerate(kv):
            kw, vw = encode_words(k, fmt), encode_words(v, fmt)
            for o in KV_ORDERS:
                s = kv_stream(kw, vw, o)
                for ln, lanes in LINK_LANES.items():
                    recs[o][ln].append(toggle_stats(s, wb, lanes)["toggle"])
            if li % 4 == 0:
                bi.append(bus_invert_toggle(kv_stream(kw, vw, "head_major"), wb, LINK_LANES["sram_bus_2d"]))
        out["kv_cache"][fmt] = {o: {ln: float(np.mean(v)) for ln, v in r.items()} for o, r in recs.items()}
        out["kv_cache"][fmt]["per_layer_2d"] = [round(x, 4) for x in recs["head_major"]["sram_bus_2d"]]
        out["kv_cache"][fmt]["bus_invert_2d"] = float(np.mean(bi))
        log(f"    kv {fmt}: head_major 2D {out['kv_cache'][fmt]['head_major']['sram_bus_2d']:.3f} "
            f"token_major {out['kv_cache'][fmt]['token_major']['sram_bus_2d']:.3f}")
    lw = encode_words(logits, "fp32")
    out["activation_fp32_logits"] = {ln: toggle_stats(lw.reshape(-1), 32, lanes)["toggle"] for ln, lanes in LINK_LANES.items()}
    return out


def measure_embedding_gather(path: str, ids: Sequence[int], fmts: Sequence[str] = ("int8", "fp8_e4m3", "bf16")) -> Dict[str, Any]:
    """Embedding rows gathered for the text's tokens, one row per token (decode), row after row."""
    from workloads.weight_stats import _safetensors_array, _safetensors_header, _safetensors_values

    checkpoint = Path(path)
    header, data_base = _safetensors_header(checkpoint)
    tensor, dtype = _safetensors_array(checkpoint, "model.embed_tokens.weight", header, data_base)
    rows = _safetensors_values(tensor[list(ids)], dtype)
    return {fmt: {ln: toggle_stats(encode_words(rows, fmt).reshape(-1), WORD_BITS[fmt], lanes)["toggle"]
                  for ln, lanes in LINK_LANES.items()} for fmt in fmts}


# --------------------------------------------------------------------------------------
# Headline models' weights, read by HTTP range requests (no full download)
# --------------------------------------------------------------------------------------

HEADLINE = {
    "Qwen/Qwen4-35B-A3B": {
        "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        "prefix": "model.language_model.layers.",
        "layers": (3, 20, 39),
        "keys": ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                 "self_attn.o_proj.weight", "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
                 "linear_attn.out_proj.weight", "mlp.shared_expert.gate_proj.weight",
                 "mlp.shared_expert.down_proj.weight", "mlp.experts.gate_up_proj", "mlp.experts.down_proj"),
        "experts": (0, 101),
    },
    "thinkingmachines/Inkling-2-Mini": {
        "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
        "prefix": "model.llm.layers.",
        "layers": (3, 11, 19),
        "keys": ("attn.wq_du.weight", "attn.wk_dv.weight", "attn.wv_dv.weight", "attn.wo_ud.weight",
                 "mlp.experts.w13_weight", "mlp.experts.w2_weight",
                 "mlp.experts.w13_weight_scale", "mlp.experts.w2_weight_scale"),
        "experts": (0, 77),
    },
}


class _RemoteSafetensors:
    """Read tensor rows of a Hugging Face safetensors shard with HTTP range requests."""

    def __init__(self, url: str) -> None:
        import struct

        self.url = url
        n = struct.unpack("<Q", self._get(0, 8))[0]
        self.header = json.loads(self._get(8, 8 + n))
        self.base = 8 + n

    def _get(self, a: int, b: int) -> bytes:
        import urllib.request

        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                if len(data) == b - a:
                    return data
            except OSError:
                if attempt == 3:
                    raise
            time.sleep(2 ** attempt)
        raise IOError(f"short read {self.url} [{a}, {b})")

    def rows(self, key: str, max_elems: int = MAX_SLAB, expert: Optional[int] = None) -> Tuple[np.ndarray, str, List[int]]:
        """(raw words [rows, cols], dtype, full shape) of the leading whole-tile rows (of one expert for 3-D)."""
        h = self.header[key]
        dt, shape, (o0, _) = h["dtype"], h["shape"], h["data_offsets"]
        item = {"BF16": 2, "U8": 1, "F8_E4M3": 1, "F32": 4}[dt]
        npdt = {"BF16": np.uint16, "U8": np.uint8, "F8_E4M3": np.uint8, "F32": np.uint32}[dt]
        n, k = shape[-2], shape[-1]
        rows = min(n, max(ARRAY_DIM, (max_elems // k) // ARRAY_DIM * ARRAY_DIM))
        off = self.base + o0 + (expert or 0) * n * k * item
        raw = self._get(off, off + rows * k * item)
        return np.frombuffer(raw, dtype=npdt).reshape(rows, k), dt, list(shape)


def measure_headline_weights(log: Any = print) -> Dict[str, Any]:
    """Toggle stats of slabs of the headline models' real weights, in their checkpoint format (bf16, and
    Inkling's stored NVFP4 bytes + E4M3 block scales) and re-quantized to int8 / fp8 (bf16 tensors)."""
    from workloads.weight_stats import _bf16_to_float

    out: Dict[str, Any] = {}
    for mid, spec in HEADLINE.items():
        base = f"https://huggingface.co/{mid}/resolve/{spec['revision']}/"
        import urllib.request
        with urllib.request.urlopen(base + "model.safetensors.index.json", timeout=120) as r:
            wmap = json.loads(r.read())["weight_map"]
        shards: Dict[str, _RemoteSafetensors] = {}
        recs = []
        for li in spec["layers"]:
            for suf in spec["keys"]:
                key = spec["prefix"] + f"{li}." + suf
                if key not in wmap:
                    continue
                sh = wmap[key]
                if sh not in shards:
                    shards[sh] = _RemoteSafetensors(base + sh)
                is3d = len(shards[sh].header[key]["shape"]) == 3
                for e in (spec["experts"] if is3d else (None,)):
                    raw, dt, shape = shards[sh].rows(key, expert=e)
                    rec: Dict[str, Any] = {"key": key, "expert": e, "dtype": dt, "shape": shape,
                                           "measured_rows": int(raw.shape[0]), "fmt": {}}
                    if dt == "BF16":
                        w = _bf16_to_float(raw)
                        for fmt in ("bf16", "int8", "fp8_e4m3"):
                            wd = encode_words(w, fmt)
                            rec["fmt"][fmt] = {o: {ln: toggle_stats(weight_stream(wd, o), WORD_BITS[fmt], lanes)["toggle"]
                                                   for ln, lanes in LINK_LANES.items()} for o in ("ws_tile", "row_major")}
                    else:   # stored bytes as they are: nvfp4 nibble pairs (U8) or E4M3 block scales
                        name = "nvfp4_stored" if dt == "U8" else "e4m3_block_scale"
                        rec["fmt"][name] = {o: {ln: toggle_stats(weight_stream(raw, o), 8, lanes)["toggle"]
                                                for ln, lanes in LINK_LANES.items()} for o in ("ws_tile", "row_major")}
                    recs.append(rec)
                    f0 = next(iter(rec["fmt"]))
                    log(f"  {key}{'' if e is None else f'[{e}]'} {dt} {list(raw.shape)} {f0}="
                        f"{rec['fmt'][f0]['ws_tile']['sram_bus_2d']:.3f}")
        out[mid] = {"revision": spec["revision"], "tensors": recs}
    return out


def summarize_headline(h: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mid, d in h.items():
        per: Dict[str, Dict[str, List[float]]] = {}
        for r in d["tensors"]:
            for fmt, od in r["fmt"].items():
                for o, lv in od.items():
                    per.setdefault(fmt, {}).setdefault(o, []).append(_mean(lv[ln] for ln in ("hbm_phy", "sram_bus_2d")))
        out[mid] = {fmt: {o: {"mean": round(_mean(v), 4), "min": round(min(v), 4), "max": round(max(v), 4), "n": len(v)}
                          for o, v in od.items()} for fmt, od in per.items()}
    return out


# --------------------------------------------------------------------------------------
# Summary -> evaluator mapping
# --------------------------------------------------------------------------------------

def _mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return float(sum(xs) / len(xs))


def summarize(measured: Mapping[str, Any]) -> Dict[str, Any]:
    """Per class and format: the value for the evaluator (the mean over the two models and the link
    widths the class crosses) and its spread (min/max over models, layers, links, texts)."""
    models = [m for m in measured if m in ("Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolLM2-135M")]
    summ: Dict[str, Dict[str, Any]] = {"weight": {}, "embedding_table": {}, "kv_cache": {}, "activation": {}}
    weight_links = ("hbm_phy", "sram_bus_2d")          # die_xing has sram_bus_2d's 8192 lanes
    for fmt in ("int8", "fp8_e4m3", "bf16"):
        per_model = {}
        per_role: Dict[str, List[float]] = {}
        all_vals = []
        for m in models:
            vals = []
            for r in measured[m]["weights"]["tensors"]:
                v = _mean(r["fmt"][fmt]["ws_tile"][ln] for ln in weight_links)
                vals.append(v)
                per_role.setdefault(r["role"], []).append(v)
                all_vals += [r["fmt"][fmt]["ws_tile"][ln] for ln in LINK_LANES]
            per_model[m] = _mean(vals)
        orders = {o: _mean(r["fmt"][fmt][o]["sram_bus_2d"] for m in models for r in measured[m]["weights"]["tensors"]
                           if o in r["fmt"][fmt]) for o in WEIGHT_ORDERS}
        bi = [r["fmt"][fmt]["bus_invert"] for m in models for r in measured[m]["weights"]["tensors"] if "bus_invert" in r["fmt"][fmt]]
        summ["weight"][fmt] = {
            "value": round(_mean(per_model.values()), 4), "per_model": per_model,
            "per_role": {k: [round(min(v), 4), round(_mean(v), 4), round(max(v), 4)] for k, v in per_role.items()},
            "range_all_tensors_links": [round(min(all_vals), 4), round(max(all_vals), 4)],
            "order_sensitivity_2d": orders,
            "bus_invert": {ln: _mean(b[ln] for b in bi) for ln in ("hbm_phy", "sram_bus_2d")} if bi else None,
        }
        emb = {m: _mean(measured[m]["embedding_gather"][fmt][ln] for ln in weight_links) for m in models}
        summ["embedding_table"][fmt] = {"value": round(_mean(emb.values()), 4), "per_model": emb}
    for fmt in ("mxfp8", "nvfp4"):
        per_model = {m: _mean(_mean(r["fmt"][fmt]["row_major"][ln] for ln in weight_links)
                              for r in measured[m]["weights"]["tensors"] if fmt in r["fmt"]) for m in models}
        summ["weight"][fmt] = {"value": round(_mean(per_model.values()), 4), "per_model": per_model,
                               "order": "row_major with in-band block scales"}
    texts = sorted({t for m in models for t in measured[m]["runtime"] if not t.startswith("_")})
    for fmt in ("bf16", "int8", "fp8_e4m3"):
        cells = {(m, t): measured[m]["runtime"][t]["activation"][fmt] for m in models for t in texts}
        dec = {f"{m}|{t}": _mean(c["decode"][ln] for ln in ("sram_bus_2d", "sram_bus_3d")) for (m, t), c in cells.items()}
        layer_vals = [v for c in cells.values() for v in c["per_layer_2d"]]
        summ["activation"][fmt] = {
            "value": round(_mean(dec.values()), 4), "per_model_text": dec,
            "per_link_decode": {ln: _mean(c["decode"][ln] for c in cells.values()) for ln in LINK_LANES},
            "batched_order": {ln: _mean(c["batched"][ln] for c in cells.values()) for ln in LINK_LANES},
            "per_layer_range_2d": [round(min(layer_vals), 4), round(max(layer_vals), 4)],
            "per_tensor_2d": {n: _mean(c["per_tensor_2d"][n] for c in cells.values()) for n in ACT_SEQ},
        }
    summ["activation"]["fp32"] = {"value": round(_mean(measured[m]["runtime"][t]["activation_fp32_logits"][ln]
                                                       for m in models for t in texts for ln in LINK_LANES), 4),
                                  "basis": "fp32 logits (the IR's fp32 activations are attention scores and logits)"}
    for fmt in ("bf16", "fp8_e4m3", "int8"):
        cells = {(m, t): measured[m]["runtime"][t]["kv_cache"][fmt] for m in models for t in texts}
        hm = {f"{m}|{t}": _mean(c["head_major"][ln] for ln in weight_links) for (m, t), c in cells.items()}
        layer_vals = [v for c in cells.values() for v in c["per_layer_2d"]]
        summ["kv_cache"][fmt] = {
            "value": round(_mean(hm.values()), 4), "per_model_text": hm,
            "token_major": _mean(_mean(c["token_major"][ln] for ln in weight_links) for c in cells.values()),
            "per_layer_range_2d": [round(min(layer_vals), 4), round(max(layer_vals), 4)],
            "bus_invert_2d": _mean(c["bus_invert_2d"] for c in cells.values()),
        }
    return summ


def table_from_json(path: Path = JSON_PATH) -> Dict[str, Dict[str, float]]:
    """``{class: {fmt: activity}}`` from the published JSON."""
    d = json.loads(Path(path).read_text())
    return {cls: {fmt: float(v["value"]) for fmt, v in per.items()} for cls, per in d["evaluator"]["by_class_fmt"].items()}


def activity_map(wl: Any, table: Optional[Mapping[str, Mapping[str, float]]] = None,
                 strict: bool = False) -> Dict[str, float]:
    """The evaluator's ``link_activity`` for workload ``wl``: ``{tensor name: toggle probability}`` from
    each tensor's class and format (``table``: :func:`table_from_json` by default). Classes or formats the
    table has no measurement for are left out (charged at the link's characterized activity), or raise
    with ``strict``. recurrent_state (DeltaNet/SSM state) is not measured and is left out."""
    table = table if table is not None else table_from_json()
    out: Dict[str, float] = {}
    for op in wl.ops:
        for a in op.accesses:
            t = a.tensor
            v = table.get(t.cls, {}).get(t.fmt)
            if v is None:
                if strict:
                    raise KeyError(f"no measured link activity for {t.name} ({t.cls}, {t.fmt})")
                continue
            out[t.name] = float(v)
    return out


def scenario_activity(weights: str, activations: str, kv_cache: str,
                      table: Optional[Mapping[str, Mapping[str, float]]] = None) -> Dict[str, float]:
    """Class-level mapping (``{"cls:weight": .., ...}``) for one precision scenario."""
    table = table if table is not None else table_from_json()
    return {"cls:weight": table["weight"][weights], "cls:embedding_table": table["embedding_table"].get(weights, table["weight"][weights]),
            "cls:kv_cache": table["kv_cache"][kv_cache], "cls:activation": table["activation"][activations]}


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def check_slice_stats(slice_bf16: np.ndarray) -> Dict[str, Dict[str, float]]:
    """The values the JSON publishes for the cached check slice (``ws_tile`` order, every link)."""
    from workloads.weight_stats import _bf16_to_float

    w = _bf16_to_float(slice_bf16)
    return {fmt: {ln: round(toggle_stats(weight_stream(encode_words(w, fmt), "ws_tile"), WORD_BITS[fmt], lanes)["toggle"], 6)
                  for ln, lanes in LINK_LANES.items()} for fmt in ("int8", "fp8_e4m3", "bf16")}


RAW_PATH = REPO / "data" / "derivations" / "link_activity_raw.json"
HEADLINE_RAW_PATH = REPO / "data" / "derivations" / "link_activity_headline_raw.json"


def publish(raw: Mapping[str, Any], headline_raw: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The published JSON from the raw measurements (no recomputation)."""
    summ = summarize(raw)
    text = json.loads(TEXT_PATH.read_text())
    hl = summarize_headline(headline_raw) if headline_raw else None
    by_cls = {cls: {fmt: {"value": v["value"], "basis": "Qwen3-0.6B + SmolLM2-135M"} for fmt, v in per.items()}
              for cls, per in summ.items()}
    if hl:
        # weights the headline models store or would be quantized to: the mean over all four models
        for fmt in ("int8", "fp8_e4m3", "bf16"):
            vals = dict(summ["weight"][fmt]["per_model"])
            vals.update({m: d[fmt]["ws_tile"]["mean"] for m, d in hl.items() if fmt in d})
            by_cls["weight"][fmt] = {"value": round(_mean(vals.values()), 4),
                                     "basis": "mean of the per-model means of " + ", ".join(sorted(vals)),
                                     "per_model": {k: round(v, 4) for k, v in vals.items()}}
    if hl and "thinkingmachines/Inkling-2-Mini" in hl:
        ink = hl["thinkingmachines/Inkling-2-Mini"]
        # stored NVFP4 expert weights: 2 elements per byte + one E4M3 scale byte per 16 elements (8 data bytes)
        v = (8 * ink["nvfp4_stored"]["ws_tile"]["mean"] + ink["e4m3_block_scale"]["ws_tile"]["mean"]) / 9.0
        by_cls["weight"]["nvfp4"] = {"value": round(v, 4), "basis": "Inkling-2-Mini stored NVFP4 expert bytes and "
                                     "E4M3 block scales (byte-weighted 8:1), ws_tile order"}
    pub = {
        "kind": "noblewoods.derivations.link_activity/1",
        "constant": ("link bit-toggle activity: characterize independent random data at activity 0.5 ("
                     "sram_bus, die_xing, hbm_phy, sedram_if; nvidia_h100_sxm / google_tpu_v5e hbm_phy) and "
                     "silicon/presets/45nm_legacy.yaml link_defaults.activity"),
        "definition": ("probability that a link lane carries a different bit in consecutive beats; words packed "
                       "contiguously (lanes/word_bits words per beat); the evaluator's link_activity unit"),
        "links": LINK_LANES,
        "orders": {"weight": "ws_tile (256x256 tiles, one array row = one k, 256 output channels); sensitivity "
                             "ws_tile_nmajor, row_major (checkpoint), col_major",
                   "kv_cache": "head_major [kv_head, token, head_dim], K then V per layer; sensitivity token_major",
                   "activation": "decode b1: per token, per layer, in execution order: attn input, q, k, v outputs, "
                                 "o_proj input and output, MLP input, down_proj input and output; sensitivity batched "
                                 "(each tensor [tokens, d] row-major)"},
        "value_rule": ("weights, embedding_table, kv_cache: mean of the two models of the mean over hbm_phy (1024 "
                       "lanes) and the 8192-lane die_xing / 2D sram_bus that carry them; activations: mean over "
                       "models x texts of the 2D (8192) and 3D (32768) sram_bus"),
        "evaluator": {"by_class_fmt": by_cls},
        "detail": summ,
        "validation": {"headline_model_weights": hl},
        "check": {"slice_file": str(CHECK_SLICE_PATH.relative_to(REPO)), "slice_sha256": sha256_file(CHECK_SLICE_PATH),
                  "slice_source": "Qwen/Qwen3-0.6B model.layers.0.self_attn.q_proj.weight[0:256, 0:256] (bf16 bits as uint16)",
                  "toggle_ws_tile": check_slice_stats(np.load(CHECK_SLICE_PATH))},
        "provenance": {"code": "noblewoods/derivations/link_activity.py (python -m noblewoods.derivations.link_activity)",
                       "models": {k: v for k, v in raw.get("_provenance", {}).items()},
                       "headline_models": ({m: {"revision": d["revision"], "read": "HTTP range requests of the "
                                                "safetensors shards at that revision"} for m, d in headline_raw.items()}
                                           if headline_raw else None),
                       "text": {k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in text["passages"].items()},
                       "text_file": str(TEXT_PATH.relative_to(REPO)),
                       "raw": [str(RAW_PATH.relative_to(REPO))] + ([str(HEADLINE_RAW_PATH.relative_to(REPO))] if headline_raw else []),
                       "date": time.strftime("%Y-%m-%d")},
    }
    return pub


# Typed links that cannot follow a workload's activity until their preset splits the energy. hbm_phy: O'Connor
# et al. MICRO 2017 model the HBM2 I/O energy as switching-driven ("influenced by the data switching activity",
# Table 3 "at 50% activity"), so 0.40 pJ/bit at 0.5 = 0 + 0.5 x 0.80. sedram_if: Bai et al. IEDM 2020 give no
# split; "all switching" (0 + 0.5 x 1.76) is the bound opposite to the presets' "all fixed".
HBM_SPLIT = {"links.hbm_phy.fixed_pj_per_bit": 0.0, "links.hbm_phy.switching_pj_per_toggle": 0.80}
SEDRAM_SPLIT = {"links.sedram_if.fixed_pj_per_bit": 0.0, "links.sedram_if.switching_pj_per_toggle": 1.76}
EFFECT_CASES = (("activity_0.5", {}, False), ("derived", {}, True), ("derived+hbm_phy_split", HBM_SPLIT, True),
                ("derived+hbm_phy+sedram_if_split", {**HBM_SPLIT, **SEDRAM_SPLIT}, True))


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("headline", "publish"))
    args = ap.parse_args(argv)
    if args.stage == "headline":
        HEADLINE_RAW_PATH.write_text(json.dumps(measure_headline_weights()))
    raw = json.loads(RAW_PATH.read_text())
    hraw = json.loads(HEADLINE_RAW_PATH.read_text()) if HEADLINE_RAW_PATH.exists() else None
    pub = publish(raw, hraw)
    JSON_PATH.write_text(json.dumps(pub, indent=1))
    print(json.dumps(pub["evaluator"], indent=1))


if __name__ == "__main__":
    main()
