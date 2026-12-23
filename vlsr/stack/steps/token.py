"""One token: published serving figures beside this run's, and the A100 decode points the engine was checked on before they were measured."""
import json
import statistics

# Opened and read on Dec 22 2026. The ML.ENERGY rows are the lowest-energy configuration of each model and GPU in its data file.
_MLE = "The ML.ENERGY Leaderboard v3, University of Michigan, 2026, task gpqa, https://ml.energy/leaderboard/data/tasks/gpqa.json (method: Chung et al., NeurIPS Datasets and Benchmarks 2025, arXiv:2505.06371)"
PUBLISHED = [
    {"what": "Qwen3-8B on one NVIDIA B200, bf16, up to 128 sequences", "tokens_per_s": 2729.0, "j_per_token": 0.1732, "who": "ML.ENERGY, 2026", "cite": _MLE,
     "quote": "Qwen/Qwen3-8B, B200, max_num_seqs 128: energy_per_token_joules 0.17317, output_throughput_tokens_per_sec 2729.0"},
    {"what": "Qwen3-8B on one NVIDIA H100, bf16, up to 96 sequences", "tokens_per_s": 3117.4, "j_per_token": 0.2211, "who": "ML.ENERGY, 2026", "cite": _MLE,
     "quote": "Qwen/Qwen3-8B, H100, max_num_seqs 96: energy_per_token_joules 0.22106, output_throughput_tokens_per_sec 3117.4"},
    {"what": "Qwen3-30B-A3B on one NVIDIA B200, bf16, up to 512 sequences", "tokens_per_s": 6212.7, "j_per_token": 0.0876, "who": "ML.ENERGY, 2026", "cite": _MLE,
     "quote": "Qwen 3 30B A3B Thinking, B200, max_num_seqs 512: energy_per_token_joules 0.08765, output_throughput_tokens_per_sec 6212.7"},
    {"what": "DeepSeek-V3, a node of eight H800s, decode", "tokens_per_s": 14800.0, "j_per_token": None, "who": "DeepSeek, 2025",
     "cite": "DeepSeek-AI, DeepSeek-V3/R1 Inference System Overview, open-infra-index, 2025, https://github.com/deepseek-ai/open-infra-index",
     "quote": "Each H800 node delivers an average throughput of ~73.7k tokens/s input (including cache hits) during prefilling or ~14.8k tokens/s output during decoding."},
]


def data():
    from vlsr._resources import resource_path
    held = next(s for s in json.loads(resource_path("data", "validation", "a100_vllm_graph.json").read_text())["sets"] if s["name"] == "held-out")
    errors = [abs(p["predicted_over_measured"] - 1) for p in held["points"]]
    return {"published": PUBLISHED, "a100": {"model": held["model"], "points": len(errors), "median": statistics.median(errors), "worst": max(errors)}}
