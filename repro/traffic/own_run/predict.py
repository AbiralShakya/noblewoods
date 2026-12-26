"""The requests, and VLSR's numbers for them. Run and commit before the measurement.  python repro/traffic/own_run/predict.py"""
import csv
import json
from pathlib import Path

from vlsr import bundled, traffic
from vlsr.traffic_prices import engine_steps, idle_watts, memory

HERE = Path(__file__).resolve().parent
MODEL, CHIP, REQUESTS, SEED = "llama3_1_8b", "a100_vllm_graph", 1500, 1
SHARES = (0.25, 0.5, 0.75, 0.9, 1.1)            # of the highest rate VLSR gives
LIMIT = {"first_token_s": 2.0, "per_token_s": 0.1}
USERS, FIXED = (1, 16, 64), (1024, 256)
KEEP = ("first_token_s", "per_token_s", "between_tokens_s", "tokens_per_s", "requests_per_s", "j_per_token")

if __name__ == "__main__":
    model, chip = bundled.model(MODEL), bundled.chip(CHIP)
    rows = [(p, o) for p, o in traffic.lengths("azure-conv")[0] if p + o <= 8000]          # run.sh gives the server 8,192 tokens a request
    drawn = traffic.draw(rows, REQUESTS, SEED)
    held, steps = memory(model, chip), engine_steps(model, chip, 256, 14089, 14089, say=print)
    server = traffic.Server(memory_tokens=(0.9 * held["capacity"] - held["weights"]) / held["token"], request_tokens=8, idle_w=idle_watts(model, chip), mixed=traffic.mixed_reads(model, chip), ahead=True)
    best = traffic.highest_rate(rows, REQUESTS, SEED, steps, server, LIMIT)
    out = {"highest_rate": best, "limit": LIMIT, "rates": {}, "users": {}}
    for share in SHARES:
        rate = round(share * best, 2)
        out["rates"][str(rate)] = {k: v for k, v in traffic.measure(drawn, rate, steps, server, skip=0.0).items() if k in KEEP}
    for n in USERS:
        count = max(10, 4 * n)
        out["users"][str(n)] = {k: v for k, v in traffic.measure(([0.0] * count, [FIXED[0]] * count, [FIXED[1]] * count), None, steps, server, skip=0.0, at_once=n).items() if k in KEEP}
    with open(HERE / "requests.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arrival", "prompt", "output"])
        w.writerows((f"{t:.6f}", p, o) for t, p, o in zip(*drawn))
    (HERE / "predictions.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"highest rate {best:.2f} a second; rates to run: {' '.join(out['rates'])}")
