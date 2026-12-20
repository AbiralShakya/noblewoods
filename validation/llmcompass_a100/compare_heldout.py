"""Held-out comparison: LLMCompass (its published constants) vs Noble Woods with the A100 measured inputs fitted on the
other half (fit/fit.json), against LLMCompass's A100 measurements. Only held-out points are scored."""
import csv, json, math
from pathlib import Path
H = Path(__file__).resolve().parent; S = H / "src/ae/figure5"
FIT = json.loads((H / "fit/fit.json").read_text()); NW = json.loads((H / "nw/nw_a100_measured.json").read_text())
NW0 = json.loads((H / "nw/nw_a100.json").read_text())
OVH = {"matmul": 21e-6, "softmax": 12e-6, "layernorm": 45e-6, "gelu": 45e-6}   # LLMCompass's scripts add these
def mm_csv(p): return {int(r[0]): float(r[3].strip().rstrip("ms")) * 1e-3 for r in csv.reader(open(p)) if r}
def thr(p, two):
    out = {}
    for r in csv.reader(open(p)):
        if not r: continue
        r = [float(x) for x in r]
        out[int(r[1] if two else r[0])] = (r[0] * r[1] / (r[2] * 1e9)) if two else r[0] / (r[1] * 1e9)
    return out
src = {"matmul": ("ab", None), "softmax": ("cf", True), "layernorm": ("de", True), "gelu": ("g", False)}
key = {"matmul": "M", "softmax": "N", "layernorm": "N", "gelu": "M"}
g = lambda e: math.exp(sum(e) / len(e)) if e else float("nan")
f = lambda v: "--" if v is None else f"{v * 1e6:.1f}"
L = ["# LLMCompass vs Noble Woods on the held-out half of LLMCompass's A100 measurements", "",
     f"Noble Woods' A100 inputs were fitted on the other half only (`fit/fit.py`, {FIT['fit_points']} points):",
     f"* sustained fp16 GEMM efficiency {FIT['eff_matmul']};",
     f"* launch cost per kernel: {FIT['c_t_us']} µs on the tensor cores, {FIT['c_v_us']} µs on the vector units;",
     f"* kernels per call: layernorm {FIT['kernels']['layernorm']}, GELU {FIT['kernels']['gelu']};",
     f"* allreduce per-step latency {FIT['allreduce_step_latency_us']} µs.",
     "",
     "LLMCompass's numbers are its own simulations with the per-call overheads its scripts add. Those overheads were "
     "set on all of these measurements, so LLMCompass is not held out.", ""]
summ = {}
for k, (d, two) in src.items():
    meas = mm_csv(S / "ab/real_hardware/matmul_A100.csv") if k == "matmul" else thr(S / d / f"real_hardware/{k}_A100.csv", two)
    llmc = mm_csv(S / "ab/matmul_A100_sim.csv") if k == "matmul" else thr(S / d / f"{k}_A100_sim.csv", two)
    nw = {r[key[k]]: r["time_s"] for r in NW[k]}; nw0 = {r[key[k]]: r["time_s"] for r in NW0[k]}
    L += [f"## {k} (held out: {', '.join(map(str, FIT['split'][k]['held_out']))})", "",
          "| size | measured (µs) | LLMCompass (µs) | Noble Woods (µs) | Noble Woods before (µs) | meas/LLMC | meas/NW |",
          "|---:|---:|---:|---:|---:|---:|---:|"]
    el, en, en0 = [], [], []
    for x in FIT["split"][k]["held_out"]:
        m, l, n, n0 = meas[x], llmc.get(x), nw.get(x), nw0.get(x)
        el.append(abs(math.log(m / l))); en.append(abs(math.log(m / n))); en0.append(abs(math.log(m / n0)))
        L.append(f"| {x} | {f(m)} | {f(l)} | {f(n)} | {f(n0)} | {m / l:.2f} | {m / n:.2f} |")
    summ[k] = {"n": len(el), "llmcompass": g(el), "noblewoods": g(en), "noblewoods_before": g(en0)}
    if k == "matmul":
        keep = [i for i, x in enumerate(FIT["split"][k]["held_out"]) if x != 8192]
        summ[k]["without_M8192"] = {"llmcompass": g([el[i] for i in keep]), "noblewoods": g([en[i] for i in keep])}
    L.append("")
names = ["qkv", "q_mul_k", "a_mul_v", "h_matmul0", "h1_matmul1", "h2_matmul2", "softmax", "layernorm", "layernorm", "gelu", "allreduce", "allreduce"]
for ph, fn in (("prefill", "transformer"), ("decode", "transformerAR")):
    meas = [float(x) for x in open(S / f"ijkl/real_hardware/{fn}_A100.csv").read().replace(",", "\n").split()]
    llmc = [float(x) for x in (S / f"ijkl/{fn}_A100_sim.csv").read_text().split(",")]
    L += [f"## GPT-3 175B layer, TP 4, {ph}" + (" (allreduce used for fitting, not scored)" if ph == "decode" else ""), "",
          "| op | measured (µs) | LLMCompass (µs) | Noble Woods (µs) | Noble Woods before (µs) | meas/LLMC | meas/NW |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    el, en, en0 = [], [], []
    for i, nm in enumerate(names):
        if i in (8, 11): continue
        m, l = meas[i], llmc[i]; n = NW[f"gpt3_{ph}"][nm]["time_s"]; n0 = NW0[f"gpt3_{ph}"][nm]["time_s"]
        scored = not (ph == "decode" and nm == "allreduce")
        if scored:
            el.append(abs(math.log(m / l))); en.append(abs(math.log(m / n))); en0.append(abs(math.log(m / n0)))
        L.append(f"| {nm}{'' if scored else ' (fit)'} | {f(m)} | {f(l)} | {f(n)} | {f(n0)} | {m / l:.2f} | {m / n:.2f} |")
    tm = sum(v for i, v in enumerate(meas)); tl = sum(llmc)
    tn = sum(NW[f"gpt3_{ph}"][nm]["time_s"] for nm in names)
    L += [f"| **layer total** | {tm * 1e6:.0f} | {tl * 1e6:.0f} | {tn * 1e6:.0f} | | {tm / tl:.2f} | {tm / tn:.2f} |", ""]
    summ[f"gpt3_{ph}"] = {"n": len(el), "llmcompass": g(el), "noblewoods": g(en), "noblewoods_before": g(en0),
                          "total_measured_s": tm, "total_llmcompass_s": tl, "total_noblewoods_s": tn}
L += ["## Geometric-mean error factor on the held-out points", "", "| suite | n | LLMCompass | Noble Woods | Noble Woods before |",
      "|---|---:|---:|---:|---:|"]
for k, v in summ.items():
    L.append(f"| {k} | {v['n']} | ×{v['llmcompass']:.2f} | ×{v['noblewoods']:.2f} | ×{v['noblewoods_before']:.2f} |")
    if "without_M8192" in v:
        w = v["without_M8192"]; L.append(f"| {k} without M = 8192 | {v['n'] - 1} | ×{w['llmcompass']:.2f} | ×{w['noblewoods']:.2f} | |")
(H / "COMPARISON.md").write_text("\n".join(L) + "\n"); (H / "comparison_heldout.json").write_text(json.dumps(summ, indent=1))
print("\n".join(L[-12:]))
