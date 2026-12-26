"""What VLSR says for each published run of setups.json. Reads no measurement.  python repro/traffic/predict.py requests_v12298.csv v12298"""
import csv
import json
import sys
from pathlib import Path

from vlsr import bundled, traffic
from vlsr.traffic_prices import engine_steps, memory

HERE = Path(__file__).resolve().parent


class Memory:
    """Decoding ``by`` times as long: a decode step of a 7B model waits on memory, and the 40 GB A100 has 1,555 GB/s of it where the 80 GB one has 2,039."""

    def __init__(self, steps, by):
        self.steps, self.by, self.piece, self.start = steps, by, steps.piece, steps.start

    def decode(self, batch, context):
        s, j = self.steps.decode(batch, context)
        return self.by * s, j


def table(path):
    with open(path, newline="") as f:
        rows = [(float(r["arrival"]), int(r["prompt"]), int(r["output"])) for r in csv.DictReader(f)]
    return [list(v) for v in zip(*rows)]


def run(name, path):
    setup = json.loads((HERE / "setups.json").read_text())[name]
    drawn = table(path)
    assert sum(drawn[1]) == setup["printed"]["prompt"], "these are not the requests of that run"
    model, chip = str(HERE / setup["model"]) if setup["model"].endswith(".json") else bundled.model(setup["model"]), bundled.chip("a100_vllm_graph")
    held = memory(model, chip)
    steps = Memory(engine_steps(model, chip, 256, 2048, 2048), setup["decode_scale"])
    out = {}
    for host in setup["hosts_ms"]:
        server = traffic.Server(setup["slots"], setup["tokens"], (0.9 * held["capacity"] - held["weights"]) / held["token"], 8, host / 1e3, prompt_first=setup["prompt_first"])
        seen = traffic.measure(drawn, setup["rate"], steps, server, skip=0.0)
        out[f"host {host:g} ms"] = {k: seen[k] for k in ("first_token_s", "per_token_s", "tokens_per_s", "busy", "in_the_batch", "why_first", "why_per_token")}
    return out


if __name__ == "__main__":
    file, name = HERE / "predictions.json", sys.argv[2]
    found = {**json.loads(file.read_text()), name: run(name, sys.argv[1])}
    file.write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found[name], indent=1))
