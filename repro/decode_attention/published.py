"""One decode step or prompt of a published or measured case, with the attention kernel's loads and compute in turn ("true") or overlapped ("tiled").

    python repro/decode_attention/published.py OUT.json CASE true|tiled        # 20 to 60 s; every case: repro/decode_attention/run.sh
    python repro/decode_attention/score.py                                    # the table in docs/results/decode_attention_overlap.md
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vlsr.run import make_scenario, run  # noqa: E402

S = REPO / "examples/systems"
H100, A100 = S / "nvidia_h100_sxm_vllm_graph.yaml", S / "nvidia_a100_sxm4_80gb_vllm_graph.yaml"
LLAMA, QWEN = "llama3_1_8b", "qwen3_5_2b"
# NVIDIA, TensorRT-LLM v0.20.0, docs/source/performance/perf-overview.md, "Llama 3.1 8B FP8", H100 80GB: (prompt, output) -> output tokens/s
TABLE = {(128, 128): 27688.36, (128, 2048): 21841.15, (128, 4096): 13730.89, (500, 2000): 17833.34, (1000, 1000): 15270.62, (1000, 2000): 13798.08,
         (1024, 2048): 13385.50, (2048, 128): 3414.67, (5000, 500): 3394.54, (20000, 2000): 1345.42}
# The same page in v1.0.0, newer software: the rows both have
TABLE_V1 = {(128, 2048): 22714, (128, 4096): 14325, (500, 2000): 17660, (1000, 1000): 15220, (1000, 2000): 13899, (2048, 128): 3450, (5000, 500): 3459, (20000, 2000): 1351}
MEMORY, FRACTION, MOST_USERS, MOST_TOKENS = 81559 * 2**20, 0.95, 2048, 8192     # nvidia-smi's total; the page's --kv_cache_free_gpu_mem_fraction; the tool's caps (assumed)


def users(prompt, output, cache_bytes=1):
    """Requests at once: GUARANTEED_NO_EVICT keeps room for each one's full length. Weights: FP8 body, bf16 embedding and head."""
    c = json.loads((REPO / f"data/models/{LLAMA}/config.json").read_text())
    d, h, kv, layers, ff, v = (c[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers", "intermediate_size", "vocab_size"))
    head = d // h
    weights = layers * (d * d + 2 * d * kv * head + d * d + 3 * d * ff) + 2 * 2 * v * d
    token = layers * 2 * kv * head * cache_bytes
    return min(MOST_USERS, int(FRACTION * (MEMORY - weights) // (token * (prompt + output))))


def cases():
    out = {f"slope_{c}_{f}": (H100, LLAMA, "decode", 1, c, f) for c in (8192, 65536) for f in ("fp8", "fp8-kv8")}
    out |= {f"table_{p}_{o}": (H100, LLAMA, "decode", users(p, o), p + o // 2, "fp8-kv8") for p, o in TABLE}
    out |= {f"prompt_{p}": (H100, LLAMA, "prefill", max(1, MOST_TOKENS // p), p, "fp8-kv8") for p in sorted({p for p, _ in TABLE})}
    measured = json.loads((REPO / "data/validation/a100_vllm_graph.json").read_text())["sets"]
    out |= {f"a100_{p['batch']}_{p['context']}": (A100, QWEN, "decode", p["batch"], p["context"], None) for s in measured for p in s["points"]}
    return out


def evaluate(case, overlap):
    chip, model, phase, batch, seq, fmt = cases()[case]
    r = run(str(chip), str(REPO / f"data/models/{model}/config.json"), [make_scenario(phase, batch, seq)], overrides={"fusion.overlap.attention": True if overlap == "true" else "tiled"},
            options={"mapper": "analytic", "exclude_terms": ["launch"]}, build={"sampling_implementation": "gumbel_max", **({"format_recipe": fmt} if fmt else {})})["results"][0]
    if "error" in r:
        return {"case": case, "overlap": overlap, "error": r["error"][:300]}
    r = r["report"]
    kernels = [k for k in r["ops"] if re.search(r"\.attention$", k["name"])]
    return {"case": case, "overlap": overlap, "batch": batch, "tokens": seq, "step_ms": r["step_time_s"] * 1e3, "attention_ms": sum(k["time_s"] for k in kernels) * 1e3,
            "attention_terms_us": {n: round(t * 1e6, 2) for n, t in kernels[0]["terms_s"].items()} if kernels else {}}


if __name__ == "__main__":
    out, case, overlap = sys.argv[1:4]
    result = evaluate(case, overlap)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
