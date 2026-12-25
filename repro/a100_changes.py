"""Does VLSR predict what an edit does? Every one-edit change inside our A100 runs, predicted against measured.

usage: python repro/a100_changes.py            the tables of docs/results/a100_changes.md, in a second

Reads data/validation/a100_training_steps.json and a100_vllm_graph.json. Each step was predicted before it was measured; the changes between steps were scored
afterwards, on 25 December 2026. A change is a time after an edit over the time before it. Changes that share a step are not independent."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "validation"


def forward_flop(model, batch, tokens):
    """Matrix products and causal attention of one forward pass, by hand: what a reader would count without a simulator."""
    c = json.loads((ROOT / "data" / "models" / model / "config.json").read_text())
    h, layers = c["hidden_size"], c["num_hidden_layers"]
    head = c.get("head_dim") or h // c["num_attention_heads"]
    q, kv = c["num_attention_heads"] * head, c["num_key_value_heads"] * head
    weights = layers * (2 * h * q + 2 * h * kv + 3 * h * c["intermediate_size"]) + h * c["vocab_size"]
    return batch * (2 * weights * tokens + 2 * layers * q * tokens * tokens)


def training():
    points = {(p["model"], p["batch"], p["context"]): p for p in json.loads((DATA / "a100_training_steps.json").read_text())["points"]}
    q, l = "qwen3_0p6b", "llama3_2_1b"
    edits = [("longer context", (q, 1, 2048), (q, 1, 8192)), ("longer context", (l, 1, 2048), (l, 1, 4096)), ("batch 1 to 2", (l, 1, 4096), (l, 2, 4096)),
             ("the same tokens in one sequence, not two", (q, 2, 4096), (q, 1, 8192)), ("another model", (q, 1, 2048), (l, 1, 2048)), ("another model", (q, 2, 4096), (l, 2, 4096))]
    rows = []
    for edit, a, b in edits:
        for phase in ("forward", "backward"):
            real, ours = (points[b][k][phase] / points[a][k][phase] for k in ("measured_ms", "predicted_ms"))
            rows.append({"edit": edit, "before": a, "after": b, "part": phase, "measured": real, "vlsr": ours, "count": forward_flop(*b) / forward_flop(*a)})
    for key, p in points.items():
        real, ours = ((p[k]["forward"] + p[k]["backward"] + p[k]["muon"]) / (p[k]["forward"] + p[k]["backward"] + p[k]["adamw"]) for k in ("measured_ms", "predicted_ms"))
        rows.append({"edit": "AdamW to Muon", "before": key, "after": key, "part": "whole step", "measured": real, "vlsr": ours, "count": None})
    return rows


def serving(name):
    found = next(s for s in json.loads((DATA / "a100_vllm_graph.json").read_text())["sets"] if s["name"].startswith(name))
    points = {(p["batch"], p["context"]): (p["measured_step_s"], p["predicted_step_s"]) for p in found["points"]}
    rows = []
    for a in sorted(points):
        for b in sorted(points):
            if a < b and (a[0] == b[0]) != (a[1] == b[1]):
                rows.append({"edit": "larger batch" if a[1] == b[1] else "longer context", "before": a, "after": b, "part": "decode step",
                             "measured": points[b][0] / points[a][0], "vlsr": points[b][1] / points[a][1], "count": None})
    return rows


def error(rows, who="vlsr"):
    """Median and worst factor between a predicted change and the measured one, as percentages."""
    logs = [abs(math.log(r[who] / r["measured"])) for r in rows if r[who]]
    return tuple(100 * (math.exp(f(logs)) - 1) for f in (statistics.median, max))


def main():
    train = training()
    counted = [r for r in train if r["count"]]
    for title, rows in (("Training steps", train), ("Serving, held out", serving("held-out")), ("Serving, the first attempt", serving("calibration"))):
        print(f"\n### {title}\n\n| Edit | From | To | Part | Measured | VLSR | Error | Counting operations |\n|---|---|---|---|---:|---:|---:|---:|")
        for r in rows:
            show = lambda k: f"{k[0]}, {k[1]} x {k[2]:,}" if len(k) == 3 else f"{k[0]} users, {k[1]:,}"
            after = "the same" if r["before"] == r["after"] else show(r["after"])
            print(f"| {r['edit']} | {show(r['before'])} | {after} | {r['part']} | {r['measured']:.3f} | {r['vlsr']:.3f} | {100 * (r['vlsr'] / r['measured'] - 1):+.1f}% | {'' if not r['count'] else format(r['count'], '.3f')} |")
        print("\nVLSR: median {:.1f}%, worst {:.1f}%, {} changes.".format(*error(rows), len(rows)))
    print("\nThe {} training changes that can be counted by hand: VLSR median {:.1f}%, worst {:.1f}%; counting operations {:.1f}%, {:.1f}%.".format(len(counted), *error(counted), *error(counted, "count")))


if __name__ == "__main__":
    main()
