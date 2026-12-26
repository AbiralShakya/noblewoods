"""Measured beside predicted.  python repro/traffic/own_run/score.py [folder of the measured files]"""
import json
import sys
from pathlib import Path

from vlsr.latency import _summarize

HERE = Path(__file__).resolve().parent
LIMIT = {"first_token_s": 2.0, "per_token_s": 0.1}           # as in predict.py


def read(path):
    """The quantities of traffic.measure from one file of client.py. Tokens that came in one piece of the stream count as one gap."""
    run = json.loads(Path(path).read_text())
    rows = run["requests"]
    cut = lambda values: {q: getattr(s, f"{q}_s") for s in [_summarize(values)] for q in ("mean", "p50", "p95", "p99")}
    tokens = sum(r["output"] for r in rows)
    return {"first_token_s": cut([r["tokens_at"][0] - r["sent"] for r in rows]), "per_token_s": cut([(r["tokens_at"][-1] - r["tokens_at"][0]) / (r["output"] - 1) for r in rows if r["output"] > 1]),
            "between_tokens_s": cut([b - a for r in rows for a, b in zip(r["tokens_at"], r["tokens_at"][1:])]), "tokens_per_s": tokens / run["seconds"], "requests_per_s": len(rows) / run["seconds"],
            "j_per_token": run["joules"] and run["joules"] / tokens,
            "met": sum(r["tokens_at"][0] - r["sent"] <= LIMIT["first_token_s"] and (r["tokens_at"][-1] - r["tokens_at"][0]) / max(1, r["output"] - 1) <= LIMIT["per_token_s"] for r in rows) / len(rows)}


if __name__ == "__main__":
    folder, said = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "measured", json.loads((HERE / "predictions.json").read_text())
    good, bad = [], []
    for kind in ("users", "rates"):
        for name, told in said[kind].items():
            path = folder / f"{kind.rstrip('s') if kind == 'rates' else kind}_{name}.json"
            if not path.is_file():
                print(f"{path.name}: not measured")
                continue
            was = read(path)
            print(f"\n{name} {'users' if kind == 'users' else 'requests a second'}")
            for what in ("first_token_s", "per_token_s", "between_tokens_s"):
                for q in ("p50", "p95", "p99"):
                    if was[what][q]:
                        print(f"  {what[:-2].replace('_', ' '):16s}{q}  measured {1e3 * was[what][q]:10.1f} ms   VLSR {1e3 * told[what][q]:10.1f} ms   {told[what][q] / was[what][q] - 1:+5.0%}")
            for what in ("tokens_per_s", "j_per_token"):
                if was[what]:
                    print(f"  {what:19s}  measured {was[what]:10.3g}      VLSR {told[what]:10.3g}      {told[what] / was[what] - 1:+5.0%}")
            if kind == "rates":
                (good if was["met"] >= 0.99 else bad).append(float(name))
    print(f"\nHighest rate: VLSR {said['highest_rate']:.2f}; measured, {max(good, default=0):g} met the limits and {min(bad, default=float('inf')):g} did not")
