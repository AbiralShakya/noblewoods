"""What VLSR says for the runs of later.json, all with the command's own defaults on one A100 SXM: nothing is set by hand. Reads no measurement.  python repro/traffic/predict_later.py"""
import json
from pathlib import Path

from predict_busy import DRAWS, average

from vlsr import bundled, traffic
from vlsr.traffic_prices import engine_steps, memory

HERE, CHIP = Path(__file__).resolve().parent, bundled.chip("a100_vllm_graph")


def run(setup, **now):
    model, n, size = bundled.model(setup["model"]), setup["requests"], (setup["prompt"], setup["answer"])
    held, steps = memory(model, CHIP), engine_steps(model, CHIP, 256, 1152, 1152)
    server = traffic.Server(slots=setup["slots"], tokens=setup["tokens"], memory_tokens=(0.9 * held["capacity"] - held["weights"]) / held["token"], request_tokens=8, mixed=traffic.mixed_reads(model, CHIP), **now)
    rows = []
    for seed in range(DRAWS if "rate" in setup else 1):
        arrive, prompt, output = traffic.draw([size], n, seed)
        arrive = [x * n / arrive[-1] for x in arrive]
        seen = traffic.measure((arrive, prompt, output), setup.get("rate"), steps, server, skip=0.0, at_once=setup.get("at_once"))
        rows.append({k: seen[k] for k in ("first_token_s", "per_token_s", "between_tokens_s", "requests_per_s", "tokens_per_s")})
    out = average(rows)
    return {**out, "prompt_tokens_per_s": out["requests_per_s"] * size[0], "all_s": n / out["requests_per_s"]}


if __name__ == "__main__":
    found = {name: run(setup) for name, setup in json.loads((HERE / "later.json").read_text()).items()}
    (HERE / "later_predictions.json").write_text(json.dumps(found, indent=1) + "\n")
    for name, f in found.items():
        ms = lambda k: " ".join("-" if f[k][q] is None else f"{1e3 * f[k][q]:.1f}" for q in ("mean", "p50", "p99"))
        print(f"{name:9s} first {ms('first_token_s')} | per token {ms('per_token_s')} | gaps {ms('between_tokens_s')} ms | {f['requests_per_s']:.2f} req/s, {f['tokens_per_s']:.0f} out/s, {f['prompt_tokens_per_s']:.0f} in/s, all in {f['all_s']:.2f} s")
