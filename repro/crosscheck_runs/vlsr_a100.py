# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
"""Noble Woods on LLMCompass's A100 validation workloads (LLMCompass ae/figure5: matmul, softmax, layernorm, gelu, and
a GPT-3 175B layer with TP=4, prefill bs 8 x 2048 and decode bs 8 at KV 3072), each op its own one-op workload on
the released A100 SXM4 80GB preset. Shapes follow LLMCompass's software_model exactly. fp16 throughout.
usage: python nw_a100.py OUT.json"""
import json, math, sys, time
from vlsr.ir import Op, Tensor, Access, Workload
from vlsr.spec import load_hardware
from vlsr.evaluate import evaluate
import vlsr, pathlib
import os
HW = load_hardware(os.environ.get("NW_A100") or pathlib.Path(vlsr.__file__).parent / "presets/hw/real/nvidia_a100_sxm4_80gb.yaml")
NET = load_hardware(os.environ.get("NW_NET") or pathlib.Path(vlsr.__file__).parent / "presets/hw/real/nvidia_a100_sxm4_80gb.yaml")
F = "fp16"; B2 = 2

def mm(name, m, k, n, count=1, w_kind="weight"):
    a = Tensor(f"{name}.A", "activation", count * m * k * B2, F, shared_across_batch=False)
    b = Tensor(f"{name}.B", w_kind, count * k * n * B2, F, shared_across_batch=(w_kind == "weight"))
    c = Tensor(f"{name}.C", "activation", count * m * n * B2, F, shared_across_batch=False)
    return Op(name, "matmul", "prefill", 2.0 * m * n * k * count, F,
              (Access(a, a.bytes), Access(b, b.bytes), Access(c, write_bytes=c.bytes)), m=m, n=n, k=k, count=count)

def vec(name, rows, width, vops):
    x = Tensor(f"{name}.x", "activation", rows * width * B2, F, shared_across_batch=False)
    y = Tensor(f"{name}.y", "activation", rows * width * B2, F, shared_across_batch=False)
    return Op(name, "vector", "prefill", 0.0, F, (Access(x, x.bytes), Access(y, write_bytes=y.bytes)),
              m=int(rows), n=int(width), vector_ops={k: float(v) for k, v in vops.items() if v})

softmax = lambda r, w: {"compare": r * w, "add": r * w, "exp": r * w, "reduce": r * w, "div": r * w}
layernorm = lambda r, w: {"reduce": 2 * r * w, "add": 2 * r * w, "mul": 3 * r * w, "rsqrt": r}   # mean, var, (x-mu)*rstd*g+b
gelu = lambda n: {"mul": 6 * n, "add": 3 * n, "exp": n, "div": n}                                  # tanh form

def time_op(op):
    wl = Workload(op.name, "prefill", 1, 1, 1, [op])
    try:
        r = evaluate(HW, wl)
        return {"time_s": r.step_time_s, "op_time_s": r.ops[0].time_s if r.ops else None,
                "bound_by": getattr(r.ops[0], "bound_by", None) if r.ops else None}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}

def gpt3(phase):
    d, h, dev, dh = 12288, 96, 4, 128
    bs, s = 8, 2048
    if phase == "prefill":
        T, q, kv = bs * s, s, s
    else:
        T, q, kv = bs, 1, s + 1024
    hd = h // dev
    return [("qkv", [mm("q_proj", T, d, d // dev), mm("k_proj", T, d, d // dev), mm("v_proj", T, d, d // dev)]),
            ("q_mul_k", [mm("q_mul_k", q, dh, kv, count=bs * hd, w_kind="kv_cache" if phase == "decode" else "activation")]),
            ("a_mul_v", [mm("a_mul_v", q, kv, dh, count=bs * hd, w_kind="kv_cache" if phase == "decode" else "activation")]),
            ("h_matmul0", [mm("h_matmul0", T, d // dev, d)]),
            ("h1_matmul1", [mm("h1", T, d, 4 * d // dev)]),
            ("h2_matmul2", [mm("h2", T, 4 * d // dev, d)]),
            ("softmax", [vec("softmax", bs * hd * q, kv, softmax(bs * hd * q, kv))]),
            ("layernorm", [vec("layernorm", T, d, layernorm(T, d))]),
            ("gelu", [vec("gelu", T, 4 * d // dev, gelu(T * 4 * d // dev))])]

if __name__ == "__main__":
    out = {"preset": "nvidia_a100_sxm4_80gb", "matmul": [], "softmax": [], "layernorm": [], "gelu": []}
    t0 = time.time()
    for e in range(5, 16):
        M = 2 ** e; out["matmul"].append({"M": M, "K": 12288, "N": 12288, **time_op(mm("mm", M, 12288, 12288))})
    for e in range(5, 16):
        N = 2 ** e; out["softmax"].append({"M": 4096, "N": N, **time_op(vec("softmax", 4096, N, softmax(4096, N)))})
        out["layernorm"].append({"M": 4096, "N": N, **time_op(vec("layernorm", 4096, N, layernorm(4096, N)))})
    for e in range(10, 30):
        M = 2 ** e; out["gelu"].append({"M": M, **time_op(vec("gelu", 1, M, gelu(M)))})
    for ph in ("prefill", "decode"):
        out[f"gpt3_{ph}"] = {}
        for key, ops in gpt3(ph):
            rs = [time_op(o) for o in ops]
            out[f"gpt3_{ph}"][key] = {"time_s": sum(r["time_s"] for r in rs) if all("time_s" in r and r["time_s"] is not None for r in rs) else None,
                                      "parts": rs}
    for ph, T in (("prefill", 8 * 2048), ("decode", 8)):
        pay = T * 12288 * 2
        x = Tensor("x", "activation", pay, F, shared_across_batch=False)
        op = Op("tp_allreduce", "collective", "prefill", 0.0, F, (Access(x, pay, pay),), collective="all_reduce",
                collective_bytes=float(pay))
        wl = Workload("ar", "prefill", 1, 1, 1, [op], meta={"collectives": {"tp_allreduce": {"axis": "tp", "group_size": 4,
                      "payload_bytes": float(pay)}}, "parallelism": {"tp": 4, "dp": 1, "pp": 1, "ep": 1}, "chips": 4})
        out[f"gpt3_{ph}"]["allreduce"] = {"time_s": evaluate(NET, wl).step_time_s, "parts": []}
    out["wall_s"] = time.time() - t0
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=str); print("done", out["wall_s"])
