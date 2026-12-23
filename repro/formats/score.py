"""The recipes beside published runs. python repro/formats/score.py RUNS_DIR     RUNS_DIR holds published.py's files, CASE_FORMAT.json or CASE.json"""
import json
import sys
from pathlib import Path

rows = {}
for path in Path(sys.argv[1]).glob("*.json"):
    rows.update(json.loads(path.read_text()))
P = lambda case, fmt, key: rows[f"{case}/{fmt}"].get(key, 0.0)          # noqa: E731

out = []


def add(what, ours, published, note=""):
    out.append((what, ours, published, ours / published - 1, note))


for users, table in ((32, {"bf16": 80.3, "fp8": 49.4, "nvfp4": 34.9}), (128, {"bf16": 98.3, "fp8": 57.5, "nvfp4": 39.6})):       # arXiv 2612.19167, Table 25, full step, us a layer
    case = f"llama8b_b200_{users}"
    for fmt, us in table.items():
        add(f"Llama-3.1-8B, B200, {users} users: matrix kernels, {fmt}, us a layer", P(case, fmt, "products") / 32, us)
    speed = {32: {"fp8": (1.63, 1.38, 1.23), "nvfp4": (2.30, 1.76, 1.48)}, 128: {"fp8": (1.71, 1.48, 1.24), "nvfp4": (2.48, 1.87, 1.58)}}[users]     # Table 21: S1, S3, S4
    for fmt, (products, glue, kernels) in speed.items():
        base = P(case, "bf16", "products")
        add(f"  speedup of {fmt} over bf16, matrix kernels", base / P(case, fmt, "products"), products)
        add("    with the kernels that quantize", base / (P(case, fmt, "products") + P(case, fmt, "quantize")), glue)
        add("    all kernels of the step", P(case, "bf16", "kernels_ms") / P(case, fmt, "kernels_ms"), kernels, "their context length is not stated; ours 2,048")
a, b = (P("qwen8b_b200_1", f, "step_ms") for f in ("bf16", "nvfp4"))
add("Qwen3-8B, B200, 1 user: bf16, ms a token", a, 3.9154); add("  nvfp4", b, 2.5837); add("  speedup", a / b, 3.9154 / 2.5837)
for card, one, two, x, y in (("H100", "fp8", "int4-gptq", 32.8, 28.6), ("A100", "int8", "int4-gptq", 54.3, 35.0)):               # ACL 2025 long 1304, Table 5, 256 + 1,024 tokens
    case = f"llama70b_{card.lower()}_1"
    if f"{case}/{two}" in rows and f"{case}/{one}" in rows:
        a, b = P(case, one, "step_ms"), P(case, two, "step_ms")
        add(f"Llama-3.1-70B, {card}, 1 user: {one}, ms a token", a, x / 1.024); add(f"  {two}", b, y / 1.024); add("  speedup", a / b, x / y)
for card, bf16, fp8 in (("h100", 4.37e-5, 2.37e-5), ("b200", 1.80e-5, 9.72e-6)):                                                  # vLLM blog, Apr 22 2026
    if f"kv_{card}_65536/fp8-kv8" in rows:
        slope = {f: (P(f"kv_{card}_65536", f, "step_ms") - P(f"kv_{card}_8192", f, "step_ms")) / (65536 - 8192) for f in ("fp8", "fp8-kv8")}
        add(f"Llama-3.1-8B, {card.upper()}: ms for each token of context, bf16 cache, x 1e5", slope["fp8"] * 1e5, bf16 * 1e5); add("  FP8 cache and attention", slope["fp8-kv8"] * 1e5, fp8 * 1e5)
        add("  share of bf16", slope["fp8-kv8"] / slope["fp8"], fp8 / bf16)
for what, ours, published, error, note in out:
    print(f"| {what} | {ours:.3g} | {published:.3g} | {error:+.0%} | {note}")
speedups = [abs(e) for w, _, _, e, _ in out if "speedup" in w or w.startswith("    ") or "share" in w]
print(f"\n{len(speedups)} ratios between formats: median error {sorted(speedups)[len(speedups) // 2]:.0%}, worst {max(speedups):.0%}")
