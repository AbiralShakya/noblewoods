"""Capture FP32 arithmetic operands from the TinyStories 15M Llama checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from qwen_operands import TEXT, sha256

MODEL = "karpathy/tinyllamas"
REVISION = "0bd21da7698eaf29a0d7de3992de8a46ef624add"


def weights(path):
    with path.open("rb") as source:
        d, h, layers, heads, kv, vocab, context = struct.unpack("<7i", source.read(28))
    values = np.memmap(path, dtype="<f4", mode="r", offset=28)
    cursor = 0

    def take(*shape):
        nonlocal cursor
        size = int(np.prod(shape))
        array = values[cursor:cursor + size].reshape(shape)
        cursor += size
        return array

    kv_dim = d * kv // heads
    table = take(abs(vocab), d)
    blocks = [
        take(layers, d), take(layers, d, d), take(layers, kv_dim, d), take(layers, kv_dim, d),
        take(layers, d, d), take(layers, d), take(layers, h, d), take(layers, d, h), take(layers, h, d),
    ]
    final_scale = take(d)
    take(context, d // heads)  # stored frequencies, computed from position by the inference implementation
    return table, list(zip(*blocks)), final_scale, table if vocab > 0 else take(-vocab, d), heads, kv


def capture(table, blocks, final_scale, classifier, heads, kv, ids, samples, matrix=None):
    rng = np.random.default_rng(42)
    out = {}

    def record(op, *operands):
        aligned = np.broadcast_arrays(*operands)
        at = rng.choice(aligned[0].size, samples, replace=aligned[0].size < samples)
        codes = []
        for a in aligned:
            array = a.reshape(-1)[at]
            codes.append(array.astype("<f4").view("<u4") if array.dtype.kind == "f" else array.astype("<u4"))
        codes.extend(np.zeros(samples, dtype="<u4") for _ in range(4 - len(codes)))
        out.setdefault(op, []).extend(np.stack(codes, axis=1).tolist())

    def rms(x, weight):
        squares = x * x
        partial = np.cumsum(squares, axis=-1, dtype=np.float32)
        mean = partial[:, -1:] / np.float32(x.shape[-1]) + np.float32(1e-5)
        rms_recip = np.float32(1) / np.sqrt(mean)
        record("mul", x, x)
        record("reduce", squares, np.pad(partial[:, :-1], ((0, 0), (1, 0))))
        record("rsqrt", mean)
        return x * rms_recip * weight

    x = table[ids].copy()
    num_tokens, d = x.shape
    dim = d // heads
    positions = np.arange(num_tokens, dtype="float32")
    angle = positions[:, None, None] / (np.float32(10000) ** (np.arange(0, dim, 2, dtype="float32") / dim))
    cosine, sine = np.cos(angle), np.sin(angle)

    def rotate(x):
        a, b = x[..., ::2], x[..., 1::2]
        record("rotate", a, cosine, b, sine)
        record("rotate", b, cosine, a, -sine)
        record("fma", a, cosine, -b * sine)
        y = np.empty_like(x)
        y[..., ::2] = a * cosine - b * sine
        y[..., 1::2] = b * cosine + a * sine
        return y

    for layer, (norm, wq, wk, wv, wo, ffn_norm, w1, w2, w3) in enumerate(blocks):
        y = rms(x, norm)
        if matrix is not None and layer in (0, len(blocks) // 2):
            matrix[f"layer{layer}.q.input"] = y
            matrix[f"layer{layer}.q.weight"] = wq
        q = rotate((y @ wq.T).reshape(num_tokens, heads, dim))
        k = rotate((y @ wk.T).reshape(num_tokens, kv, dim)).repeat(heads // kv, axis=1)
        v = (y @ wv.T).reshape(num_tokens, kv, dim).repeat(heads // kv, axis=1)
        raw = np.einsum("thd,shd->hts", q, k) / np.sqrt(np.float32(dim))
        lower = np.tri(num_tokens, dtype=bool)
        scores = np.where(lower, raw, -np.inf)
        maxima = scores.max(axis=-1, keepdims=True)
        shifted = scores - maxima
        mass = np.exp(shifted)
        totals = mass.sum(axis=-1, keepdims=True, dtype="float32")
        record("exp", shifted[:, lower])
        record("recip", totals)
        record("div", mass[:, lower], np.broadcast_to(totals, mass.shape)[:, lower])
        record("add", scores[:, lower], -np.broadcast_to(maxima, scores.shape)[:, lower])
        record("max", scores[:, lower], np.broadcast_to(maxima, scores.shape)[:, lower])
        record("compare", scores[:, lower], np.broadcast_to(maxima, scores.shape)[:, lower])
        # A prefix of causal keys followed by the remaining keys uses an online
        # max merge and reweights the prefix mass at the new reference score.
        cut = num_tokens // 2
        old_max = scores[:, cut:, :cut].max(axis=-1)
        record("exp", old_max - maxima[:, cut:, 0])
        context = np.einsum("hts,shd->thd", mass / totals, v).reshape(num_tokens, d)
        x = x + context @ wo.T
        y = rms(x, ffn_norm)
        gate = y @ w1.T
        gate_exp = np.exp(-gate)
        record("exp", -gate)
        record("div", np.ones((), dtype="float32"), 1 + gate_exp)
        ffn = (gate / (1 + gate_exp)) * (y @ w3.T)
        if matrix is not None and layer in (0, len(blocks) // 2):
            matrix[f"layer{layer}.down.input"] = ffn
            matrix[f"layer{layer}.down.weight"] = w2
        x = x + ffn @ w2.T

        peak = np.maximum(np.max(np.abs(wq), axis=1, keepdims=True), np.finfo(np.float32).tiny)
        normalized = wq * (np.float32(7) / peak)
        rounded = np.rint(normalized)
        record("float_to_int", normalized)
        record("int_to_float", rounded.astype("int32"))
        nibbles = rounded.astype("int32") & 15
        record("int4_to_float", nibbles | (np.roll(nibbles, 1, axis=1) << 4), 0, 0, ids[0] & 1)
        record("int8_to_float", np.rint(wq * (np.float32(127) / peak)).astype("int32"))
        record("float_to_int4", normalized)
        record("float_to_int8", wq * (np.float32(127) / peak))
        record("float_to_bf16", x)
        u = x.astype("<f4").view("<u4")
        rounded_bf = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        record("bf16_to_float", rounded_bf)

    logits = rms(x, final_scale) @ classifier.T
    ids = np.broadcast_to(np.arange(logits.shape[-1], dtype="int32"), logits.shape)
    score = logits - logits.max(axis=-1, keepdims=True)
    masses = np.exp(score)
    prefix = np.cumsum(masses, axis=-1, dtype="float32")
    uniform = rng.random((num_tokens, 1), dtype=np.float32)
    winner = (prefix > uniform * prefix[:, -1:]).argmax(axis=-1).astype("int32")
    selected = winner[:, None] == ids
    record("expm1", -2 * np.abs(logits))
    record("exp", score)
    record("compare", prefix, uniform * prefix[:, -1:])
    record("int_add", ids, -winner[:, None])
    record("int_mul", ids, selected)
    record("int_max", ids * selected, -np.ones_like(ids))
    record("select", selected, ids, -np.ones_like(ids))
    record("int_compare", ids, winner[:, None])
    record("predicate", selected, np.roll(selected, 1, axis=-1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--samples", default=64, type=int, help="samples per capture site")
    p.add_argument("--matrix-operands", type=Path, help="capture matrix activations and weights as a NumPy archive")
    args = p.parse_args()
    import sentencepiece

    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(args.tokenizer))
    text = TEXT if args.matrix_operands is None else "\n".join((TEXT, TEXT, TEXT))
    token_count = 128 if args.matrix_operands is None else 384
    ids = [tokenizer.bos_id(), *tokenizer.encode(text)][:token_count]
    assert len(ids) == token_count
    matrix = {} if args.matrix_operands is not None else None
    operands = capture(*weights(args.checkpoint), ids, args.samples, matrix)
    provenance = {
        "model": MODEL, "revision": REVISION, "checkpoint": "stories15M.bin",
        "checkpoint_sha256": sha256(args.checkpoint), "tokenizer_sha256": sha256(args.tokenizer),
        "text_source": "Jane Austen, Pride and Prejudice (1813), opening",
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "token_ids": ids,
        "numpy": np.__version__, "sentencepiece": sentencepiece.__version__, "samples": args.samples,
    }
    args.output.write_text(json.dumps({"provenance": provenance, "operands": operands}, separators=(",", ":")) + "\n")
    if args.matrix_operands is not None:
        np.savez(args.matrix_operands, **matrix)
        args.matrix_operands.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print({op: len(samples) for op, samples in operands.items()})


if __name__ == "__main__":
    main()
