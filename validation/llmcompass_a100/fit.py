"""Fit the A100 measured inputs on the FIT half of LLMCompass's published A100 measurements only.
Split (fixed before fitting): sweeps alternate by index (even = fit, odd = held out); of the GPT-3 layer ops only the
decode allreduce is used for fitting (it alone pins the per-step latency), every other layer op is held out.
Model (linear in the inputs, checked with two probe runs): matmul t = t_ideal / eff + c_t; softmax t = raw + c_v;
layernorm t = raw + n_ln c_v; gelu t = raw + n_ge c_v; allreduce (TP 4) t = 12 L + b + c_v."""
import csv, json, math, itertools
from pathlib import Path
H = Path(__file__).resolve().parent; S = H.parent / "src/ae/figure5"
A = json.loads((H / "probe_A.json").read_text())       # c = 0, eff = 1, L = 1
def mm_csv(p): return {int(r[0]): float(r[3].strip().rstrip("ms")) * 1e-3 for r in csv.reader(open(p)) if r}
def thr(p, two):
    out = {}
    for r in csv.reader(open(p)):
        if not r: continue
        r = [float(x) for x in r]
        out[int(r[1] if two else r[0])] = (r[0] * r[1] / (r[2] * 1e9)) if two else r[0] / (r[1] * 1e9)
    return out
meas = {"matmul": mm_csv(S / "ab/real_hardware/matmul_A100.csv"), "softmax": thr(S / "cf/real_hardware/softmax_A100.csv", True),
        "layernorm": thr(S / "de/real_hardware/layernorm_A100.csv", True), "gelu": thr(S / "g/real_hardware/gelu_A100.csv", False)}
raw = {"matmul": {r["M"]: r["time_s"] for r in A["matmul"]}, "softmax": {r["N"]: r["time_s"] for r in A["softmax"]},
       "layernorm": {r["N"]: r["time_s"] for r in A["layernorm"]}, "gelu": {r["M"]: r["time_s"] for r in A["gelu"]}}
split = {}
for k in meas:
    xs = sorted(x for x in meas[k] if x in raw[k])
    split[k] = {"fit": xs[0::2], "held_out": xs[1::2]}
sq = lambda m, p: math.log(m / p) ** 2
# matmul: eff, c_t
best = None
for eff in [x / 1000 for x in range(600, 1001)]:
    for c in [x / 10 for x in range(0, 600)]:
        e = sum(sq(meas["matmul"][M], raw["matmul"][M] / eff + c * 1e-6) for M in split["matmul"]["fit"])
        if best is None or e < best[0]: best = (e, eff, c)
_, eff, c_t = best
# vector: c_v, n_ln, n_ge (kernels per call, integers 1..8)
best = None
for c in [x / 10 for x in range(0, 600)]:
    for n_ln, n_ge in itertools.product(range(1, 9), range(1, 9)):
        e = sum(sq(meas["softmax"][N], raw["softmax"][N] + c * 1e-6) for N in split["softmax"]["fit"])
        e += sum(sq(meas["layernorm"][N], raw["layernorm"][N] + n_ln * c * 1e-6) for N in split["layernorm"]["fit"])
        e += sum(sq(meas["gelu"][M], raw["gelu"][M] + n_ge * c * 1e-6) for M in split["gelu"]["fit"])
        if best is None or e < best[0]: best = (e, c, n_ln, n_ge)
_, c_v, n_ln, n_ge = best
ar_meas = [float(x) for x in open(S / "ijkl/real_hardware/transformerAR_A100.csv").read().replace(",", "\n").split()][10]
b = A["gpt3_decode"]["allreduce"]["time_s"] - 12 * 1e-6
L = (ar_meas - b - c_v * 1e-6) / 12 * 1e6
fit = {"eff_matmul": eff, "c_t_us": c_t, "c_v_us": c_v, "kernels": {"layernorm": n_ln, "gelu": n_ge},
       "allreduce_step_latency_us": round(L, 3), "split": split, "fit_points": sum(len(v["fit"]) for v in split.values()) + 1}
(H / "fit.json").write_text(json.dumps(fit, indent=1)); print(json.dumps({k: v for k, v in fit.items() if k != "split"}))
