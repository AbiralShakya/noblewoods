"""The committed predictions beside the published measurements: python repro/layer_blind/score.py"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table():
    said = {(p["model"], p.get("state"), p["tokens"]): p["ms"] for p in json.loads((HERE / "predictions.json").read_text())}
    out = {}
    for r in json.loads((HERE / "measured.json").read_text())["rows"]:
        ms = said.get((r["model"], r["state"], r["tokens"])) or said[r["model"], None, r["tokens"]]
        out.setdefault(r["model"], []).append((r["tokens"], r["state"], r["median_ms"], ms, ms / r["median_ms"]))
    return out


if __name__ == "__main__":
    for model, rows in table().items():
        off = [max(x, 1 / x) for *_, x in rows]
        print(f"{model}: {len(rows)} points, off by x {statistics.median(off):.2f} at the median, x {max(off):.2f} at worst")
        for tokens, state, measured, said, ratio in sorted(rows):
            print(f"  {tokens:5} tokens, state {state:3}: measured {measured:9.3f} ms, predicted {said:9.3f}, ratio {ratio:.2f}")
