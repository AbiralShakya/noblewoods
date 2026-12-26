"""Llama-3.2-1B under vLLM V1 of January 2025 with the host time published for that version, which no scored run went into.
    python repro/traffic/predict_small.py requests_v12298.csv [file to write]      (the requests of repro/traffic/sharegpt.py, 6,000 with seed 0)

v12298 was opened before this was written, so its row explains a miss and predicts nothing. v12287 had not been opened: 400 users at once, 8,192 tokens a step."""
import json
import sys
from pathlib import Path

from predict import table

from vlsr import bundled, traffic
from vlsr.traffic_prices import engine_steps, memory

model, chip = bundled.model("llama3_2_1b"), bundled.chip("a100_vllm_graph")
held, drawn = memory(model, chip), table(sys.argv[1])
found = {}
for name, how, tokens, most in (("v12298", {"rate": 60}, 2048, 256), ("v12287", {"rate": None, "at_once": 400}, 8192, 512)):
    steps = engine_steps(model, chip, most, 2048, 2048)
    for host in ("0.35", "0.7"):
        server = traffic.Server(slots=1024, tokens=tokens, memory_tokens=(0.9 * held["capacity"] - held["weights"]) / held["token"], request_tokens=8, host_s=traffic.VLLM[host][0], host_request_s=traffic.VLLM[host][1])
        seen = traffic.measure(drawn, how["rate"], steps, server, skip=0.0, at_once=how.get("at_once"))
        found[f"{name}, " + ("no host time" if host == "0.35" else "host of vLLM 0.7")] = {k: seen[k] for k in ("first_token_s", "per_token_s", "between_tokens_s", "tokens_per_s", "in_the_batch", "steps")}
Path(__file__).with_name(sys.argv[2] if len(sys.argv) > 2 else "small_predictions.json").write_text(json.dumps(found, indent=1) + "\n")
for name, f in found.items():
    print(f"{name:26s} first {1e3 * f['first_token_s']['mean']:.1f} {1e3 * f['first_token_s']['p50']:.1f} {1e3 * f['first_token_s']['p99']:.1f} | per token {1e3 * f['per_token_s']['mean']:.2f} {1e3 * f['per_token_s']['p50']:.2f} "
          f"{1e3 * f['per_token_s']['p99']:.2f} | gaps {1e3 * f['between_tokens_s']['p50']:.2f} {1e3 * f['between_tokens_s']['p99']:.2f} ms | {f['tokens_per_s']:.0f} tokens/s, {f['in_the_batch']:.0f} in the batch")
