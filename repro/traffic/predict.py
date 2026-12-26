"""What VLSR says for each published run of setups.json. Reads no measurement.  python repro/traffic/predict.py requests_v12298.csv"""
import csv
import json
import sys
from pathlib import Path

from vlsr import bundled, traffic
from vlsr.traffic_prices import engine_steps, memory

HERE = Path(__file__).resolve().parent
HOSTS_MS = (0.0, 1.0)


def table(path):
    with open(path, newline="") as f:
        rows = [(float(r["arrival"]), int(r["prompt"]), int(r["output"])) for r in csv.DictReader(f)]
    return [list(v) for v in zip(*rows)]


def run(name, path):
    setup = json.loads((HERE / "setups.json").read_text())[name]
    drawn = table(path)
    assert (sum(drawn[1]), sum(drawn[2])) == (setup["printed_prompt_tokens"], setup["printed_answer_tokens"]), "these are not the requests of that run"
    model, chip = bundled.model(setup["model"]), bundled.chip("a100_vllm_graph")
    held = memory(model, chip)
    steps = engine_steps(model, chip, 256, 2048, 2048)
    out = {}
    for host in HOSTS_MS:
        server = traffic.Server(setup["slots"], setup["tokens"], (0.9 * held["capacity"] - held["weights"]) / held["token"], 8, host / 1e3)
        seen = traffic.measure(drawn, setup["rate"], steps, server, skip=0.0)
        out[f"host {host:g} ms"] = {k: seen[k] for k in ("first_token_s", "per_token_s", "tokens_per_s", "busy", "in_the_batch", "why_first", "why_per_token")}
    return out


if __name__ == "__main__":
    print(json.dumps({"v12298": run("v12298", sys.argv[1])}, indent=1))
