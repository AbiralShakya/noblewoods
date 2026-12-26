"""Measured router choices of Qwen4-35B-A3B, read from a public trace and set beside the binomial law.

The trace: "An X-ray of Qwen4-35B-A3B: the experts that write your code" by Adrian Ciprian Iancu, https://github.com/ArtyomITA/qwen4-expert-xray at commit 3c99d09
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/), 8 chosen experts a token in each of 40 layers, recorded with
llama.cpp on a 3-bit file of the model; 24 prompts (code with and without reasoning, chat, mathematics) of up to 700 generated tokens. Nothing of it is stored here
but counts made from it.

usage: python repro/expert_tokens/traces.py FOLDER_OF_THE_CLONE        writes traces.json (statistics) and picks.json (how often each expert was chosen, by layer)
"""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
LAYERS, EXPERTS, TOP = 40, 256, 8
TASKS = ("coding", "code", "chat", "math")
USERS = (1, 16, 64, 128)
CREDIT = ("Counts made from \"An X-ray of Qwen4-35B-A3B: the experts that write your code\" by Adrian Ciprian Iancu, "
          "https://github.com/ArtyomITA/qwen4-expert-xray (3c99d09), CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changed: choices added up by layer and expert.")


def read(path):
    """[token, layer, 8] of the decode steps of one trace file."""
    data = path.read_bytes()
    if data[:4] != b"MCT1":
        raise ValueError(f"{path}: not a trace of llama.cpp's expert cache")
    _, used, groups = struct.unpack_from("<3I", data, 4)
    at = 16
    for _ in range(groups):
        layers = struct.unpack_from("<3I", data, at)[2]
        at += 12 + 4 * layers + 16 + 24
        at += 4 + 8 * struct.unpack_from("<I", data, at)[0]
    rows, token = [], None
    while at < len(data):
        layer, _, count = struct.unpack_from("<3i", data, at)
        at += 12
        ids = struct.unpack_from(f"<{count}i", data, at)
        at += 4 * count
        if layer >= LAYERS or count != used:            # the draft head, and prompts read many tokens at a time
            continue
        if layer == 0:
            token = {}
            rows.append(token)
        if token is not None:
            token[layer] = ids
    whole = [r for r in rows if len(r) == LAYERS]
    return np.array([[r[layer] for layer in range(LAYERS)] for r in whole], dtype=np.int16), len(rows) - len(whole)


def cost(counts, floor):
    """Sum over touched experts of max(tokens, floor): clocks a tile on an array that loads in 8 and takes 8 / floor clocks a token."""
    return (np.maximum(counts, floor) * (counts > 0)).sum(-1)


def batches(pool, users, draws, rng):
    """[draw, layer, expert] tokens an expert gets when ``users`` requests, each at a random place of the trace, step together."""
    out = np.zeros((draws, LAYERS, EXPERTS), dtype=np.int32)
    for d in range(draws):
        picked = pool[rng.choice(len(pool), users, replace=False)]
        for layer in range(LAYERS):
            out[d, layer] = np.bincount(picked[:, layer].ravel(), minlength=EXPERTS)
    return out


def main(folder):
    from workloads.expert_routing import token_histogram
    traces = {}
    for task in TASKS:
        parts = [read(Path(folder) / "data/traces" / f"f1-{task}-{half}.trace") for half in "AB"]
        traces[task] = np.concatenate([p[0] for p in parts])
        print(f"{task}: {len(traces[task])} tokens, {sum(p[1] for p in parts)} incomplete steps left out")
    pools = {"all four": np.concatenate(list(traces.values())), "code only": np.concatenate([traces["coding"], traces["code"]]), "chat only": traces["chat"], "mathematics only": traces["math"]}
    rng, found = np.random.default_rng(1), {}
    for name, pool in pools.items():
        q = np.stack([np.bincount(pool[:, layer].ravel(), minlength=EXPERTS) for layer in range(LAYERS)]) / len(pool)       # inclusion probability
        assert np.allclose(q.sum(1), TOP) and q.max() <= 1
        order = np.sort(q, axis=1)[:, ::-1]
        found[name] = {"tokens": len(pool), "share_of_busiest_tenth": float((order[:, :26].sum(1) / TOP).mean()), "busiest_over_average": float((order[:, 0] / (TOP / EXPERTS)).mean()), "users": {}}
        for users in USERS:
            drawn = batches(pool, users, 100, rng)
            law = [token_histogram(tuple(row), users) for row in q]
            row = {"distinct_drawn": float((drawn > 0).sum(-1).mean()), "distinct_binomial": float(np.mean([sum(h.values()) for h in law])),
                   "distinct_uniform": EXPERTS * (1 - (1 - TOP / EXPERTS) ** users)}
            for floor in (4, 8):
                row[f"cost{floor}_drawn"] = float(cost(drawn, floor).mean())
                row[f"cost{floor}_binomial"] = float(np.mean([sum(c * max(m, floor) for m, c in h.items()) for h in law]))
                row[f"cost{floor}_uniform"] = sum(c * max(m, floor) for m, c in token_histogram((TOP / EXPERTS,) * EXPERTS, users).items())
            for kind in ("drawn", "binomial", "uniform"):              # 64 rows: 2 clocks a token, 32 folds; 128 rows: 1 clock, 16 folds, half the arrays
                row[f"taller_{kind}"] = 2 * row[f"cost4_{kind}"] / row[f"cost8_{kind}"]
            found[name]["users"][users] = row
            print(f"{name:17s} {users:4d} users: distinct {row['distinct_drawn']:.1f} drawn, {row['distinct_binomial']:.1f} binomial, {row['distinct_uniform']:.1f} uniform; "
                  f"128 rows over 64 on experts {row['taller_drawn']:.3f} drawn, {row['taller_binomial']:.3f} binomial, {row['taller_uniform']:.3f} uniform", flush=True)
    (HERE / "traces.json").write_text(json.dumps(found, indent=1) + "\n")
    pool = pools["all four"]
    picks = {str(layer): np.bincount(pool[:, layer].ravel(), minlength=EXPERTS).tolist() for layer in range(LAYERS)}
    (HERE / "picks.json").write_text(json.dumps({"credit": CREDIT, "tokens": len(pool), "picks_by_layer_and_expert": picks}) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
