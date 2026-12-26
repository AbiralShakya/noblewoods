"""A prompt whose KV cache waits in host memory, Llama-3.1-8B on an H100 under vLLM: the load of ``vlsr memory`` plus one step of the simulator, against vLLM's own benchmark."""
import json
from pathlib import Path

from vlsr import memory_tiers
from vlsr.ideas.circuits import _resolved

KV_A_TOKEN = 2 * 128 * 8 * 2 * 32                              # as in the benchmark's own code
LINK = 50e9                                                    # bytes a second, one way: the authors' own copy test
PROMPTS = (1, *range(10, 101, 10))                             # thousands of 1,024 tokens
REQUESTS, TOKENS = 10_000, 512                                 # the throughput test: every prompt found in host memory


def first_token(thousands: int) -> dict:
    tokens = thousands * 1024
    load = memory_tiers.in_turns(2, 2, tokens * KV_A_TOKEN, LINK)["load_s"]
    return {"load_s": load, "step_s": memory_tiers.step(*_resolved("llama3_1_8b", "nvidia_h100_sxm"), 1, tokens)["seconds"]}


def tokens_per_s() -> float:
    """Loads and steps overlap, and 10,000 loads one after another fill the time."""
    return (TOKENS + 1) / (TOKENS * KV_A_TOKEN / LINK)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "validation" / "kv_loaded_from_host.json"
    seen = json.loads(path.read_text()) if path.exists() else {}
    print("| Prompt | Cache | Load | One step | First token, predicted |" + (" Measured | Error |" if seen else "") + "\n|---|---:|---:|---:|---:|" + ("---:|---:|" if seen else ""))
    for k in PROMPTS:
        p = first_token(k)
        total = p["load_s"] + p["step_s"]
        real = seen.get("first_token_ms", {}).get(f"{k}K")
        print(f"| {k}K | {k * 1024 * KV_A_TOKEN / 1e9:.2f} GB | {p['load_s'] * 1e3:.1f} ms | {p['step_s'] * 1e3:.1f} ms | {total * 1e3:.0f} ms |" + (f" {real:.0f} ms | {total * 1e3 / real - 1:+.0%} |" if real else ""))
    real = seen.get("tokens_per_s_all_hits")
    print(f"\nEvery prompt of 512 tokens found in host memory: {tokens_per_s():,.0f} tokens/s predicted" + (f", {real:,.0f} measured, {tokens_per_s() / real - 1:+.0%}." if real else "."))
    if by := seen.get("tokens_per_s_by_hit_percent"):
        # not a prediction: what the measured curve says about loads and work at the same time
        work, load = 1 / by["0"], 1 / by["100"]
        print("\n| Prompts found | Measured, tokens/s | If loading and computing took turns | If they ran at once |\n|---:|---:|---:|---:|")
        for percent, real in by.items():
            a = int(percent) / 100
            print(f"| {percent}% | {real:,} | {1 / ((1 - a) * work + a * load):,.0f} | {1 / max((1 - a) * work, a * load):,.0f} |")
