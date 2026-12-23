"""Prints the tables of docs/results/eager_small_kernels.md from repro/eager_score.py's output and the measured runs.

usage: eager_table.py RUNS SCORE.json   (repository root)"""
import collections
import json
import re
import statistics as st
import sys
from pathlib import Path

RULES = [("matrix products", "gemm|cublas|nvjet"), ("attention", "flash_"), ("log-softmax", "SoftMax"), ("SiLU", "silu"),
         ("AdamW", "FusedOptimizer|multi_tensor"), ("powers", "pow_tensor|rsqrt|Memcpy DtoD"), ("reductions", "reduce_kernel"),
         ("casts, copies, fills", "copy_kernel|CatArray|FillFunctor|Memset"), ("add", "Functor_add|OnSelf_add"), ("multiply, negate", "MulFunctor|neg_kernel")]
OURS = [("casts, copies, fills", "to_fp32|to_bf16|from_fp32|to_input|cat|repeat_[kv]$|contiguous|zero|high|low|_cast|_to_"), ("log-softmax", "log_softmax"),
        ("SiLU", "silu"), ("powers", "^square$|^rsqrt$|rsqrt_cube|square_x1"), ("reductions", "^mean$|_sum$"), ("add", "eps|accumulate|^sum$|_add$|halves|tied"),
        ("multiply, negate", "normalize|scale|rsqrt_|mean_dx|square_|gate|_cos|_sin|_neg")]
SMALL = ["casts, copies, fills", "multiply, negate", "add", "powers", "reductions", "SiLU", "log-softmax", "other"]


def bin_(name, rules):
    return next((kind for kind, pattern in rules if re.search(pattern, name)), "other")


def predicted(row, phase):
    out = collections.Counter()
    for k, v in row["classes_ms"].items():
        if k.startswith("small: "):
            name = re.sub(r"_\d+$", "", k[7:])
            # The repeated key and value heads are copies forward and sums backward.
            out["reductions" if phase == "backward" and name.startswith("repeat_") else bin_(name, OURS)] += v
        elif k != "small":
            out[k] += v
    return out


rows = json.loads(Path(sys.argv[2]).read_text())
index = {(r["model"], r["batch"], r["context"], r["phase"], r["style"]): r for r in rows}
runs = {(r["model"], r["run"]) for r in rows}
errors, whole, sums = collections.defaultdict(list), [], collections.defaultdict(lambda: [0.0, 0.0, 0.0])
steps = {}
for model, run in sorted(runs):
    for point in json.loads((Path(sys.argv[1]) / run / "train_steps.json").read_text())["points"]:
        b, t = point["batch"], point["context"]
        total = [0.0, 0.0, 0.0]
        for phase in ("forward", "backward", "adamw"):
            m = collections.Counter()
            for k in point["profile"][phase]["kernels"]:
                m["none" if "Optimizer.step" in k["name"] else bin_(k["name"], RULES)] += k["us"] / 1e3
            del m["none"]
            measured = sum(m.values())
            before, after = (index[model, b, t, phase, s] for s in ("compiled", "eager"))
            total = [x + y for x, y in zip(total, (measured, before["step_ms"], after["step_ms"]))]
            errors[phase, "before"].append(before["step_ms"] / measured - 1)
            errors[phase, "after"].append(after["step_ms"] / measured - 1)
            whole.append(f"| {model} | {b} x {t:,} | {phase} | {measured:.1f} | {before['step_ms']:.1f} ({before['step_ms'] / measured - 1:+.0%}) | "
                         f"{after['step_ms']:.1f} ({after['step_ms'] / measured - 1:+.0%}) | {after['kernels']:.0f} / {point['profile'][phase]['kernel_calls']} |")
            p = predicted(after, phase)
            if phase != "adamw":
                small = sum(m[c] for c in SMALL)
                errors[phase, "small"].append(sum(p[c] for c in SMALL) / small - 1)
            for c in {*m, *p}:
                sums[phase, c][0] += m[c]
                sums[phase, c][1] += p[c]
                if m[c] > 0.05:
                    errors[phase, c].append(p[c] / m[c] - 1)
        steps[model, b, t] = total
        errors["step", "before"].append(total[1] / total[0] - 1)
        errors["step", "after"].append(total[2] / total[0] - 1)
print("| Model | Batch x tokens | Measured, ms | Before | After |\n|---|---|---|---|---|")
for (model, b, t), (m, x, y) in steps.items():
    print(f"| {model} | {b} x {t:,} | {m:.1f} | {x:.1f} ({x / m - 1:+.0%}) | {y:.1f} ({y / m - 1:+.0%}) |")
print("\n| Model | Batch x tokens | Pass | Measured, ms | Before | After | Kernels, ours / measured |\n|---|---|---|---|---|---|---|")
print("\n".join(whole))
print("\n| Pass | Kernel class | Measured, ms, all points | Predicted | Median error | Worst |\n|---|---|---|---|---|---|")
for (phase, c), (m, p, _) in sorted(sums.items(), key=lambda kv: (kv[0][0] != "forward", kv[0][0] != "backward", -kv[1][0])):
    e = errors[phase, c]
    if e:
        print(f"| {phase} | {c} | {m:.1f} | {p:.1f} | {st.median(e):+.0%} | {max(e, key=abs):+.0%} |")
print()
for key in (("step", "before"), ("step", "after"), *((p, w) for p in ("forward", "backward", "adamw") for w in ("before", "after")), ("forward", "small"), ("backward", "small")):
    e = errors[key]
    print(key, f"median {st.median(map(abs, e)):.1%}, worst {max(e, key=abs):+.1%}, within 15%: {sum(max(1 + x, 1 / (1 + x)) <= 1.15 for x in e)} of {len(e)}")
