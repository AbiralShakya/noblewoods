"""What VLSR says for the busy servers of busy.json. Reads no measurement.  python repro/traffic/predict_busy.py

Arrivals are drawn five times and the results averaged; the last arrival is at requests / rate, as vllm bench serve scales them."""
import json
from pathlib import Path

from vlsr import bundled, traffic
from vlsr.traffic_prices import engine_steps, memory

HERE = Path(__file__).resolve().parent
CHIP = str(HERE / "a100_pcie_80gb.yaml")
DRAWS = 5


def average(rows):
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    return None if rows[0] is None else sum(rows) / len(rows)


def run(setup):
    model, n = bundled.model(setup["model"]), setup["requests"]
    longest = setup["prompt"] + setup["answer"]
    held = memory(model, CHIP)
    steps = engine_steps(model, CHIP, 256, longest, longest)
    server = traffic.Server(slots=256, tokens=setup["tokens"], memory_tokens=(0.9 * held["capacity"] - held["weights"]) / held["token"], request_tokens=8)
    rows = []
    for seed in range(DRAWS if setup.get("rate") not in (None, "all") else 1):
        arrive, prompt, output = traffic.draw([(setup["prompt"], setup["answer"])], n, seed)
        if setup.get("rate") == "all":
            arrive, rate = [0.0] * n, 1.0
        else:
            rate = setup.get("rate") or 1.0
            arrive = [x * n / arrive[-1] for x in arrive]
        seen = traffic.measure((arrive, prompt, output), rate, steps, server, skip=0.0, at_once=setup.get("at_once"))
        rows.append({k: seen[k] for k in ("first_token_s", "per_token_s", "between_tokens_s", "requests_per_s", "tokens_per_s", "in_the_batch")})
    out = average(rows)
    return {**out, "all_tokens_per_s": out["requests_per_s"] * longest}


if __name__ == "__main__":
    found = {name: run(setup) for name, setup in json.loads((HERE / "busy.json").read_text()).items()}
    (HERE / "busy_predictions.json").write_text(json.dumps(found, indent=1) + "\n")
    for name, f in found.items():
        ms = lambda k: " ".join(f"{1e3 * f[k][q]:.1f}" for q in ("mean", "p50", "p99"))
        print(f"{name:14s} first {ms('first_token_s')} | per token {ms('per_token_s')} | gaps {ms('between_tokens_s')} ms | {f['requests_per_s']:.3f} req/s {f['tokens_per_s']:.0f} out/s {f['all_tokens_per_s']:.0f} all/s | {f['in_the_batch']:.0f} in the batch")
