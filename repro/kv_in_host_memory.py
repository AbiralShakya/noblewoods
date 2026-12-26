"""Llama-3-8B generating for one user with its whole KV cache in host memory, on an RTX 4090: vlsr.memory_tiers.streamed against HeadInfer's Table 7.

The GPU's own time comes from bytes over its memory rate, since no chip file of an RTX 4090 exists. The cache's time is the link's. The same function gives the rows of ``vlsr memory``."""
import json
from pathlib import Path

from vlsr.memory_tiers import streamed

LAYERS, KV_A_TOKEN = 32, 2 * 8 * 128 * 2                       # a layer: keys and values of 8 heads of 128, BF16
LAYER_WEIGHTS = 2 * (2 * 4096 * 4096 + 2 * 4096 * 1024 + 3 * 4096 * 14336)     # bytes: q and o, k and v, the three of the MLP
HEAD_WEIGHTS = 2 * 128256 * 4096
GDDR = 1008e9                                                  # bytes a second: NVIDIA's RTX 4090 specification, 384 bits at 21 Gb/s
LINK = 25.0e9                                                  # bytes a second: measured by the authors, section 6.1
CONTEXTS = {"1K": 1e3, "10K": 1e4, "20K": 2e4, "40K": 4e4, "100K": 1e5, "200K": 2e5, "400K": 4e5, "1M": 1e6, "2M": 2e6, "4M": 4e6}


def predicted(tokens: float) -> dict:
    cache = tokens * KV_A_TOKEN
    own = {"layers": [{"seconds": (LAYER_WEIGHTS + cache) / GDDR, "whole": cache, "picked": 0.0}] * LAYERS, "outside_s": HEAD_WEIGHTS / GDDR}
    link = {"bytes_per_s": LINK, "first_byte_s": 1.3e-6, "first_byte_p99_s": 1.3e-6}
    return {"in_gpu_s": own["outside_s"] + sum(r["seconds"] for r in own["layers"]), "in_host_s": streamed(own, link, 1.0)["seconds"], "one_after_the_other_s": own["outside_s"] + sum(r["seconds"] + r["whole"] / LINK for r in own["layers"])}


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "validation" / "kv_in_host_memory.json"
    measured = json.loads(path.read_text())["seconds_a_token"] if path.exists() else {}
    print("| Cached tokens | Cache | In GPU memory, predicted | In host memory, predicted | " + " | ".join(f"{k}, measured | Error" for k in measured) + ("" if not measured else " |"))
    print("|---|---:|---:|---:|" + "---:|---:|" * len(measured))
    for name, tokens in CONTEXTS.items():
        p = predicted(tokens)
        cells = [f"{row[name]:.3g} s | {p['in_host_s'] / row[name] - 1:+.0%}" if row.get(name) else "- | -" for row in measured.values()]
        print(f"| {name} | {tokens * KV_A_TOKEN * LAYERS / 1e9:.2f} GB | {p['in_gpu_s'] * 1e3:.1f} ms | {p['in_host_s']:.3g} s | " + " | ".join(cells) + (" |" if cells else ""))
