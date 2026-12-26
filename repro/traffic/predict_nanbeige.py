"""What VLSR says for the capacity searches of nanbeige.json, by the source's own search. Reads no measurement.  python repro/traffic/predict_nanbeige.py [int4 bf16] ["nvidia 90%" "vlsr 300 W"]"""
import json
import sys
from pathlib import Path

from predict_busy import DRAWS, Reads

from vlsr import traffic
from vlsr.traffic_prices import engine_steps

HERE = Path(__file__).resolve().parent
BOARDS = {"nvidia 90%": ("a100_pcie_80gb_unthrottled.yaml", 1 / 0.9), "vlsr 300 W": ("a100_pcie_80gb.yaml", 1.0),
          "its clock": ("a100_pcie_80gb_unthrottled.yaml", 1410 / 1202)}         # the mean clock of the 4-bit run under load, at 300 W; for runs opened after it
SETUP = json.loads((HERE / "nanbeige.json").read_text())


def run(variant, board):
    v, (file, by), size = SETUP["variants"][variant], BOARDS[board], (SETUP["prompt"], SETUP["answer"])
    steps = Reads(engine_steps(str(HERE / "nanbeige" / "config.json"), str(HERE / "nanbeige" / file), v["most"], sum(size), sum(size), room=v["cache_tokens"], fmt=v["format"]), by)
    server = traffic.Server(slots=SETUP["slots"], tokens=SETUP["tokens"], memory_tokens=v["cache_tokens"], request_tokens=8, mixed=traffic.repeated(56 / 8), ahead=True)
    rungs = {}

    def met(rate):
        rows, n = [], max(SETUP["least"], int(rate * SETUP["seconds"]))
        for seed in range(DRAWS):
            arrive, prompt, output = traffic.draw([size], n, seed)
            rows.append(traffic.measure(([x * n / arrive[-1] for x in arrive], prompt, output), rate, steps, server, skip=0.0, limit=SETUP["limit"]))
        mean = lambda f: sum(f(r) for r in rows) / len(rows)
        rungs[f"{rate:.4f}"] = {"met": mean(lambda r: r["met"]), "tokens_per_s": mean(lambda r: r["tokens_per_s"]), **{f"{k} {q}": mean(lambda r: r[k][q]) for k in ("first_token_s", "per_token_s") for q in ("p50", "p99")}}
        return rungs[f"{rate:.4f}"]["met"] >= SETUP["share"]

    low, high = 0.0, 0.5
    while met(high):
        low, high = high, 1.5 * high
    for _ in range(4 if low else 0):
        middle = (low * high) ** 0.5
        low, high = (middle, high) if met(middle) else (low, middle)
    return {"capacity": low, "first_failing": high, "rungs": rungs}


if __name__ == "__main__":
    file = HERE / "nanbeige_predictions.json"
    for variant in [a for a in sys.argv[1:] if a in SETUP["variants"]] or SETUP["variants"]:
        for board in [b for b in BOARDS if b in sys.argv] or list(BOARDS)[:2]:
            found = json.loads(file.read_text()) if file.is_file() else {}
            f = found[f"{variant}, {board}"] = run(variant, board)
            file.write_text(json.dumps(found, indent=1) + "\n")
            print(f"{variant}, {board}: {f['capacity']:.3f} a second (fails at {f['first_failing']:.3f})")
            for rate, r in f["rungs"].items():
                print(f"   {rate}: {r['met']:4.0%} meet both; first {1e3 * r['first_token_s p50']:.0f} {1e3 * r['first_token_s p99']:.0f}, per token {1e3 * r['per_token_s p50']:.1f} {1e3 * r['per_token_s p99']:.1f} ms; {r['tokens_per_s']:.0f} tokens/s", flush=True)
