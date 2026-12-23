"""The table in docs/results/decode_attention_overlap.md, from repro/decode_attention/runs. No simulation: seconds."""
import json
import statistics
from pathlib import Path

import published as p

RUNS = Path(__file__).resolve().parent / "runs"
R = {(r["case"], r["overlap"]): r for r in (json.loads(f.read_text()) for f in sorted(RUNS.glob("*.json")))}
VLLM = {"fp8": 4.37, "fp8-kv8": 2.37}          # ms for each token of context x 1e5, H100, https://vllm.ai/blog/2026-04-22-fp8-kvcache
MODES = ("true", "tiled")


def line(name, published, ours, note=""):
    cells = " | ".join(f"{ours[m]:,.4g} | {ours[m] / published - 1:+.0%}" for m in MODES)
    print(f"| {name} | {published:,.5g} | {cells} |{note}")


def errors(name, pairs):
    for m in MODES:
        e = [abs(ours[m] / published - 1) for published, ours in pairs]
        print(f"  {name}, {m}: median {statistics.median(e):.0%}, worst {max(e):.0%}, {len(e)} points")


print("H100, Llama-3.1-8B, one user: ms for each cached token x 1e5 | published | in turn | error | overlapped | error")
for fmt, published in VLLM.items():
    line(fmt, published, {m: (R[f"slope_65536_{fmt}", m]["step_ms"] - R[f"slope_8192_{fmt}", m]["step_ms"]) / (65536 - 8192) * 1e5 for m in MODES})

print("\nH100, Llama-3.1-8B FP8, tokens/s | published | in turn | error | overlapped | error | users, attention's share of the step")
pairs = []
for (prompt, output), published in p.TABLE.items():
    rate, share = {}, {}
    for m in MODES:
        step, first = R[f"table_{prompt}_{output}", m], R[f"prompt_{prompt}", m]
        rate[m] = 1e3 * output / (output * step["step_ms"] / step["batch"] + first["step_ms"] / first["batch"])
        share[m] = step["attention_ms"] / step["step_ms"]
    pairs.append((published, rate))
    line(f"{prompt} in, {output} out", published, rate, f" {step['batch']}, {share['true']:.0%} and {share['tiled']:.0%}")
errors("rates, v0.20 page", pairs)
long = [(q, r) for (case, q), (_, r) in zip(p.TABLE.items(), pairs) if case[1] >= 1000]
errors("rates, 1,000 or more tokens out", long)
errors("the same, v1.0 page", [(p.TABLE_V1[case], r) for case, (_, r) in zip(p.TABLE, pairs) if case[1] >= 1000 and case in p.TABLE_V1])

print("\nA100, Qwen3.5-2B, our runs, step in ms | measured | in turn | error | overlapped | error")
measured = {(q["batch"], q["context"]): (s["name"], q["measured_step_s"] * 1e3) for s in json.loads((p.REPO / "data/validation/a100_vllm_graph.json").read_text())["sets"] for q in s["points"]}
steps = {}
for (batch, context), (kind, ms) in sorted(measured.items()):
    steps[batch, context] = ms, {m: R[f"a100_{batch}_{context}", m]["step_ms"] for m in MODES}
    line(f"{batch} users, {context} ({kind})", *steps[batch, context])
errors("steps, 8 users or more", [v for (b, _), v in steps.items() if b >= 8])
print("\nA100, ns for each cached token of each user | measured | in turn | error | overlapped | error")
pairs = []
for batch in sorted({b for b, _ in steps}):
    low, high = sorted(c for b, c in steps if b == batch)
    slope = lambda x, y: (y - x) * 1e6 / (batch * (high - low))
    (a, ours_a), (b, ours_b) = steps[batch, low], steps[batch, high]
    pairs.append((slope(a, b), {m: slope(ours_a[m], ours_b[m]) for m in MODES}))
    line(f"{batch} users, {low} to {high}", *pairs[-1])
errors("per token", pairs)
