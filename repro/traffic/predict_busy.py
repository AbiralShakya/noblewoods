"""What VLSR says for the busy servers of busy.json. Reads no measurement.  python repro/traffic/predict_busy.py [name ...]

Arrivals are drawn five times and the results averaged; the last arrival is at requests / rate, as vllm bench serve scales them."""
import json
import sys
from pathlib import Path

from vlsr import bundled, traffic
from vlsr.traffic_prices import engine_steps, memory

HERE = Path(__file__).resolve().parent
# The board: at NVIDIA's own 90% of the SXM module when it reads prompts, which is what its 300 W limit holds back (the prediction); or with VLSR's own power limit.
BOARDS = {"nvidia 90%": ("a100_pcie_80gb_unthrottled.yaml", 1 / 0.9), "vlsr 300 W": ("a100_pcie_80gb.yaml", 1.0)}
DRAWS = 5


class Reads:
    """Reading prompts ``by`` times as long."""

    def __init__(self, steps, by):
        self.decode, self._steps, self._by = steps.decode, steps, by

    def piece(self, a, b):
        s, j = self._steps.piece(a, b)
        return self._by * s, j

    def start(self):
        s, j = self._steps.start()
        return self._by * s, j


def average(rows):
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    return None if rows[0] is None else sum(rows) / len(rows)


def run(setup, board, mixed=1.0):
    file, by = BOARDS[board]
    CHIP = str(HERE / file)
    model, n = bundled.model(setup["model"]), setup["requests"]
    longest = setup["prompt"] + setup["answer"]
    held = memory(model, CHIP)
    steps = Reads(engine_steps(model, CHIP, 256, longest, longest), by)
    server = traffic.Server(slots=256, tokens=setup["tokens"], memory_tokens=(0.9 * held["capacity"] - held["weights"]) / held["token"], request_tokens=8, mixed=mixed)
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
    file = HERE / "busy_predictions.json"
    setups, found = json.loads((HERE / "busy.json").read_text()), {}
    for name in sys.argv[1:] or setups:
        for board in BOARDS:
            f = found.setdefault(name, {})[board] = run(setups[name], board)
            ms = lambda k: " ".join(f"{1e3 * f[k][q]:.1f}" for q in ("mean", "p50", "p99"))
            print(f"{name:13s}{board:11s} first {ms('first_token_s')} | per token {ms('per_token_s')} | gaps {ms('between_tokens_s')} ms | {f['requests_per_s']:.3f} req/s {f['tokens_per_s']:.0f} out/s "
                  f"{f['all_tokens_per_s']:.0f} all/s | {f['in_the_batch']:.0f} in the batch", flush=True)
    found = {**(json.loads(file.read_text()) if file.is_file() else {}), **found}
    file.write_text(json.dumps(found, indent=1) + "\n")
