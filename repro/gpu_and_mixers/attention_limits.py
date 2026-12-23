"""Attention kernels by hand beside every published bar and beside VLSR. python attention_limits.py [--json OUT]   (under a second)

Cycles of one 128 x 128 block of scores on one processor (SM), head width d:
    tensor  2 products x 128 x 128 x d multiply-adds / (dense bf16 multiply-adds a clock)        exponential  128 x 128 / 16
A block of 128 query rows costs (blocks of keys) x (cycles a block) + FIXED. FIXED is fitted on one curve and then held.
Published bars, read from the vector figures: FlashAttention-2 Figure 5 (A100), FlashAttention-3 Figure 5 (H100), FlashAttention-4 Figure 4 (B200). TFLOP/s, forward.
Benchmark: 2,048 wide, batch x length = 16k tokens (32k on the B200); FLOP = 4 S^2 x width, half under a causal mask.
"""
import json
import math
import sys
from pathlib import Path
from statistics import median

RUNS = Path(__file__).resolve().parent / "runs"
GPUS = {  # processors, dense bf16 multiply-adds a clock, GHz, exponentials a clock, tokens in the benchmark
    "A100": (108, 1024, 1.41, 16, 16384), "H100": (132, 2048, 1.83, 16, 16384), "B200": (148, 4096, 1.8558, 16, 32768)}
S16, S32 = (512, 1024, 2048, 4096, 8192, 16384), (1024, 2048, 4096, 8192, 16384, 32768)
BARS = {
    ("A100", 64, False): (S16, (178, 191, 193, 192, 192, 192)), ("A100", 64, True): (S16, (115, 146, 167, 177, 181, 183)),
    ("A100", 128, False): (S16, (209, 224, 227, 222, 224, 223)), ("A100", 128, True): (S16, (132, 168, 187, 198, 200, 197)),
    ("H100", 64, False): (S16, (333, 392, 460, 476, 496, 497)), ("H100", 64, True): (S16, (197, 265, 371, 420, 460, 473)),
    ("H100", 128, False): (S16, (467, 565, 625, 638, 646, 648)), ("H100", 128, True): (S16, (292, 423, 521, 579, 602, 616)),
    ("H100", 256, False): (S16, (482, None, 707, 736, 746, 756)), ("H100", 256, True): (S16, (286, 427, 537, 612, 628, 642)),
    ("B200", 128, False): (S32, (1355, 1468, 1532, 1579, 1601, 1613)), ("B200", 128, True): (S32, (744, 1053, 1279, 1426, 1526, 1576)),
}


def cycles(gpu, d):
    _, macs, _, exps, _ = GPUS[gpu]
    return 2 * 128 * 128 * d / macs, 128 * 128 / exps


def speed(gpu, d, s, causal, join, fixed=0.0):
    sms, _, ghz, _, tokens = GPUS[gpu]
    tensor, exponential = cycles(gpu, d)
    block = {"tensor": tensor, "max": max(tensor, exponential), "sum": tensor + exponential}[join]
    n = s // 128
    rows = [(i + 1 if causal else n) * block + fixed for i in range(n)]
    total = sum(rows) * (2048 // d) * (tokens // s) / sms         # an even share: no waves, no imbalance
    flops = (2 if causal else 4) * s * s * 2048 * (tokens // s)
    return flops / (total / (ghz * 1e9)) / 1e12


def fit_fixed(gpu, d, causal):
    lengths, bars = BARS[gpu, d, causal]
    return min(range(0, 20000, 20), key=lambda f: sum(abs(math.log(speed(gpu, d, s, causal, "sum", f) / b)) for s, b in zip(lengths, bars) if b))


def main():
    fixed, rows = fit_fixed("H100", 128, False), []
    vlsr = {}
    for gpu, name in (("H100", "attn_h100"), ("A100", "attn_a100"), ("B200", "attn_b200")):
        path = RUNS / f"{name}.json"
        for r in json.loads(path.read_text())[name] if path.is_file() else ():
            if "causal_tflops" in r:
                vlsr[gpu, r["head_dim"], r["length"]] = r["causal_tflops"]
    print(f"FIXED = {fixed} cycles a block of query rows, fitted on H100 / 128 wide / no mask\n")
    print("gpu   d    mask    S      published | tensor only | max(tensor, exp) | tensor + exp | + FIXED (error) | VLSR (error)")
    for (gpu, d, causal), (lengths, bars) in BARS.items():
        for s, bar in zip(lengths, bars):
            if bar is None:
                continue
            t, m, a, f = (speed(gpu, d, s, causal, j, x) for j, x in (("tensor", 0), ("max", 0), ("sum", 0), ("sum", fixed)))
            v = vlsr.get((gpu, d, s)) if causal else None
            rows.append({"gpu": gpu, "d": d, "causal": causal, "S": s, "published": bar, "tensor": t, "max": m, "sum": a, "fixed": f, "vlsr": v})
            print(f"{gpu} {d:4d} {'causal' if causal else 'none':>6s} {s:6d} {bar:8d}    | {t:8.0f}    | {m:8.0f}         | {a:8.0f}     | {f:6.0f} ({f / bar - 1:+.0%})  | "
                  + (f"{v:6.0f} ({v / bar - 1:+.0%})" if v else ""))
    print("\nTime error (predicted time / measured - 1), median and worst")
    for gpu in GPUS:
        for key in ("max", "sum", "fixed", "vlsr"):
            e = [r["published"] / r[key] - 1 for r in rows if r["gpu"] == gpu and r[key]]
            held = [r["published"] / r[key] - 1 for r in rows if r["gpu"] == gpu and r[key] and not (gpu == "H100" and r["d"] == 128 and not r["causal"])]
            if e:
                print(f"  {gpu} {key:6s} n={len(e):2d}  median {median(e):+.0%}  worst {max(e, key=abs):+.0%}   without the fitted curve: median |e| {median(map(abs, held)):.0%}, worst {max(held, key=abs):+.0%}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps({"fixed_cycles": fixed, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
