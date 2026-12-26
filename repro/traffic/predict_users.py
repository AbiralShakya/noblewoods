"""What VLSR says for the users of users.json. Reads no measurement.  python repro/traffic/predict_users.py"""
import json
from pathlib import Path

from vlsr import bundled, traffic
from vlsr.traffic_prices import engine_steps, memory

HERE = Path(__file__).resolve().parent

def run(setup, **now):
    chip, found = str(HERE / "a100_40gb.yaml"), {}
    model = bundled.model(setup["model"])
    held, steps = memory(model, chip), engine_steps(model, chip, 64, 1152, 1152, say=print)
    for n in setup["users"]:
        server = traffic.Server(memory_tokens=(0.9 * held["capacity"] - held["weights"]) / held["token"], request_tokens=8, mixed=traffic.mixed_reads(model, chip), **now)
        seen = traffic.measure(([0.0] * (20 * n), [setup["prompt"]] * (20 * n), [setup["answer"]] * (20 * n)), None, steps, server, skip=0.0, at_once=n)
        found[str(n)] = {k: seen[k] for k in ("first_token_s", "per_token_s", "between_tokens_s", "requests_per_s", "tokens_per_s")}
    return found


if __name__ == "__main__":
    found = run(json.loads((HERE / "users.json").read_text()))
    (HERE / "users_predictions.json").write_text(json.dumps(found, indent=1) + "\n")
    for n, f in found.items():
        ms = lambda k: " ".join(f"{1e3 * f[k][q]:.1f}" for q in ("mean", "p50", "p99"))
        print(f"{n:>3s} users  first {ms('first_token_s')} | per token {ms('per_token_s')} | gaps {ms('between_tokens_s')} ms | {f['requests_per_s']:.2f} req/s, {f['tokens_per_s']:.0f} out/s")
