"""The attention schedule beside every published forward bar. python schedule_score.py [--fit]   (seconds)

``--fit`` finds row_cycles on lengths 512, 2,048 and 8,192 of one curve (H100, 128-wide heads, no mask) and prints it. Without it the value stored in the hardware files is used.
"""
import json
import math
import sys
from pathlib import Path
from statistics import median

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent)]
from attention_limits import BARS  # noqa: E402
from vlsr import gpu_attention_schedule as schedule  # noqa: E402

FILES = {"A100": "a100_flash_attention.yaml", "H100": "h100_flash_attention.yaml", "B200": "b200_flash_attention.yaml"}
TOKENS = {"A100": 16384, "H100": 16384, "B200": 32768}
CLOCK = {"A100": 1.41, "H100": 1.83, "B200": 1.8557987}       # the presets' tensor clocks
FIT = ("H100", 128, False), (512, 2048, 8192)
# FlashAttention-4, Figure 6, B200, 128-wide heads. Read after the predictions in docs/predictions/gpu_attention_schedule.md were committed.
BACKWARD = {False: (936, 1166, 1331, 1430, 1457, 1412), True: (614, 887, 1102, 1284, 1402, 1446)}


def spec_of(gpu):
    return yaml.safe_load((REPO / "examples/systems/calibrated" / FILES[gpu]).read_text())["meta"]["attention_schedule"]


def speed(gpu, spec, d, causal, s, fp8=False):
    k = schedule.kernel(spec, "forward", d, causal)
    r = schedule.attention_cycles(spec, k, (2048 // d) * (TOKENS[gpu] // s), s, causal, fp8)
    flops = (2 if causal else 4) * s * s * 2048 * (TOKENS[gpu] // s)
    return flops / (r["cycles"] / (CLOCK[gpu] * 1e9)) / 1e12, r


def backward():
    spec = spec_of("B200")
    print("\nB200 backward: published, schedule (time error); the schedule was committed first")
    for causal, bars in BACKWARD.items():
        for s, bar in zip((1024, 2048, 4096, 8192, 16384, 32768), bars):
            heads, k = 16 * (32768 // s), schedule.kernel(spec, "backward", 128, causal)
            cycles = schedule.attention_cycles(spec, k, heads, s, causal)["cycles"]
            v = 2.5 * (2 if causal else 4) * s * s * 2048 * (32768 // s) / (cycles / (CLOCK["B200"] * 1e9)) / 1e12
            print(f"  {'causal' if causal else 'none':6s} {s:6d} {bar:5d} {v:6.0f} {bar / v - 1:+.0%}")


def ablation():
    """FlashAttention-3's Table 2: 4 x 8,448 tokens, 16 heads of 128, no mask. Without pipelining a warpgroup runs Q K^T, softmax and P V in order."""
    spec = spec_of("H100")
    full = schedule.kernel(spec, "forward", 128, False)
    print("\nH100 ablation (published 661 full, 582 without pipelining)")
    for name, k in (("full", full), ("no pipelining", {**full, "loop": "in_order", "block_m": 64, "slots": 2})):
        cycles = schedule.attention_cycles(spec, k, 64, 8448, False)["cycles"]
        print(f"  {name:14s} {4 * 8448 ** 2 * 128 * 64 / (cycles / 1.83e9) / 1e12:.0f}")


def fit():
    (gpu, d, causal), lengths = FIT
    bars = dict(zip(*BARS[gpu, d, causal]))
    spec = spec_of(gpu)
    return min(range(0, 12001, 10), key=lambda c: sum(math.log(speed(gpu, {**spec, "row_cycles": c}, d, causal, s)[0] / bars[s]) ** 2 for s in lengths))


def main():
    row = fit() if "--fit" in sys.argv else None
    if row is not None:
        print("row_cycles fitted:", row)
    errors, rows = {}, []
    print("gpu   d    mask       S  published  schedule  time error | busy share of a block: tensor, exponential, fp32, shared memory")
    for (gpu, d, causal), (lengths, bars) in BARS.items():
        spec = spec_of(gpu)
        if row is not None:
            spec["row_cycles"] = row
        for s, bar in zip(lengths, bars):
            if bar is None:
                continue
            v, r = speed(gpu, spec, d, causal, s)
            fitted = (gpu, d, causal) == FIT[0] and s in FIT[1]
            e = bar / v - 1
            errors.setdefault((gpu, d, causal), []).append((e, fitted))
            share = {u: c / r["block_cycles"] for u, c in r["block_busy"].items()}
            rows.append(dict(gpu=gpu, d=d, causal=causal, S=s, published=bar, schedule=v, time_error=e, fitted=fitted, share=share))
            print(f"{gpu} {d:4d} {'causal' if causal else 'none':>6s} {s:7d} {bar:9d} {v:9.0f} {e:+9.0%}{' fit' if fitted else '    '}| " + "  ".join(f"{x:.2f}" for x in share.values()))
    print("\nTime error on points not used in the fit: median, worst")
    for key, es in errors.items():
        held = [e for e, f in es if not f]
        print(f"  {key[0]} {key[1]:4d} {'causal' if key[2] else 'none':6s} n={len(held)}  {median(held):+.0%}  {max(held, key=abs):+.0%}")
    for gpu in FILES:
        held = [e for key, es in errors.items() if key[0] == gpu for e, f in es if not f]
        print(f"  {gpu} all    n={len(held):2d}  median |e| {median(map(abs, held)):.0%}  worst {max(held, key=abs):+.0%}")
    backward()
    ablation()
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
