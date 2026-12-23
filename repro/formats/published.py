"""Number-format recipes beside published runs of one model in two formats on one card. python repro/formats/published.py OUT.json CASE [CASE ...]

CASES lists them. Only ratios between formats test the recipes; the absolute times also test the card's file."""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vlsr.run import make_scenario, run  # noqa: E402

B200, H100, A100 = (str(REPO / f"examples/systems/{n}_vllm_graph.yaml") for n in ("nvidia_b200_sxm", "nvidia_h100_sxm", "nvidia_a100_sxm4_80gb"))
CASES = {  # name: (chip, model, users, context, formats)
    "llama8b_b200_32": (B200, "llama3_1_8b", 32, 2048, ("bf16", "fp8", "nvfp4")), "llama8b_b200_128": (B200, "llama3_1_8b", 128, 2048, ("bf16", "fp8", "nvfp4")),
    "qwen8b_b200_1": (B200, "qwen3_8b", 1, 1024, ("bf16", "nvfp4")), **{f"kv_{n}_{c}": (chip, "llama3_1_8b", 1, c, ("fp8", "fp8-kv8")) for n, chip in (("h100", H100), ("b200", B200)) for c in (8192, 65536)},      # time for each token of context
    "llama70b_a100_1": (A100, "llama3_1_70b", 1, 768, ("int8", "int4-gptq")), "llama70b_h100_1": (H100, "llama3_1_70b", 1, 768, ("fp8", "int4-gptq"))}


def step(chip, model, users, context, fmt):
    r = run(chip, str(REPO / f"data/models/{model}/config.json"), [make_scenario("decode", users, context)], options={"mapper": "analytic", "exclude_terms": ["launch"]},
            build={"sampling_implementation": "gumbel_max", "format_recipe": fmt})["results"][0]
    if "error" in r:
        return {"error": r["error"][:300]}
    r, out = r["report"], {}
    for k in r["ops"]:
        name = re.sub(r"^L\d+\.", "", k["name"])
        kind = "quantize" if name.endswith("quantize_input") else "products" if re.match(r"(q|k|v|o)_proj|mlp\.(gate_up|down)", name) else "attention" if name.startswith("attention") else "head" if name.startswith("lm_head") else "other"
        out[kind] = out.get(kind, 0.0) + k["time_s"] * 1e6
        if kind == "products":
            site = "qkv" if name[0] in "qkv" else name.split(".library")[0]
            out[f"site {site}"] = out.get(f"site {site}", 0.0) + k["time_s"] * 1e6
    return {"step_ms": r["step_time_s"] * 1e3, "kernels_ms": sum(k["time_s"] for k in r["ops"]) * 1e3, **{k: round(v, 1) for k, v in out.items()}}


if __name__ == "__main__":
    result = {}
    for case in sys.argv[2:]:
        chip, model, users, context, formats = CASES[case]
        for fmt in formats:
            result[f"{case}/{fmt}"] = step(chip, model, users, context, fmt)
            print(case, fmt, result[f"{case}/{fmt}"], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + "\n")
