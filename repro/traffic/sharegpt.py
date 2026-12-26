"""The requests vLLM's benchmark_serving.py sends for ShareGPT, rebuilt from its own steps (vllm v0.6.6, benchmarks/benchmark_serving.py): shuffle with the seed, first two turns,
4 to 1,024 prompt tokens, at most 2,048 with the answer, gaps drawn at random from the same seed. The token totals it prints say whether the rebuild is exact.

    pip install "tokenizers<1" numpy
    python repro/traffic/sharegpt.py ShareGPT_V3_unfiltered_cleaned_split.json tokenizer.json --requests 6000 --seed 0 --out requests.csv

The data set is not in this repository: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered, Apache-2.0 on its card. Only lengths and times are written."""
import argparse
import csv
import json
import random

import numpy as np
from tokenizers import Tokenizer

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("data")
p.add_argument("tokenizer")
p.add_argument("--requests", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
tokens = Tokenizer.from_file(a.tokenizer)
random.seed(a.seed)
np.random.seed(a.seed)
talks = [(t["conversations"][0]["value"], t["conversations"][1]["value"]) for t in json.load(open(a.data, encoding="utf-8")) if len(t["conversations"]) >= 2]
random.shuffle(talks)
rows = []
for prompt, reply in talks:
    if len(rows) == a.requests:
        break
    n, m = len(tokens.encode(prompt).ids), len(tokens.encode(reply).ids)
    if n >= 4 and m >= 4 and n <= 1024 and n + m <= 2048:
        rows.append((n, m))
now = 0.0
with open(a.out, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["arrival", "prompt", "output"])          # arrival: at one request a second; divide by the rate
    for n, m in rows:
        w.writerow([f"{now:.6f}", n, m])
        now += np.random.gamma(shape=1.0, scale=1.0)
print(f"{len(rows)} requests, {sum(n for n, _ in rows)} prompt tokens, {sum(m for _, m in rows)} answer tokens")
