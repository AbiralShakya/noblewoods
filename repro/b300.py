"""B300 (Blackwell Ultra) prediction with the B300 lessons (kernel floors, stream efficiency, split-K, kernel counts),
Qwen4-35B-A3B decode at context 4096, batch 1 and 16 (graph mode: GPU time, no host launch), scored against the
34 graph-timed kernels of run 20261217_210015. usage: python b300.py OUT.json"""
import json, math, sys, time
from pathlib import Path
from noblewoods.design import evaluate_config
REPO = Path(__file__).resolve().parents[1]; IN = Path(__file__).resolve().parent / "inputs"
MODEL = str(REPO / "tests/fixtures/hf_configs/qwen4_35b_a3b")
MAP = json.loads((IN / "b300_kernel_map.json").read_text())
MAP["moe.routed_top8"] = MAP["moe.routed_top8"] + ["L0.experts.gate_up.rest", "L0.experts.down.rest"]
MEAS = json.loads((IN / "b300_measured_kernels.json").read_text())["kernels"]
out, ops = {}, {}
for B in (1, 16):
    t = time.time()
    wl = {"model": MODEL, "phase": "decode", "batch": B, "context": 4096,
          "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
    r = evaluate_config({"hardware": str(IN / "b300_lessons.yaml"), "workload": wl}, detail="operation_times")
    ops[B] = {o["name"]: o["time_s"] for o in r["report"]["ops"]}
    out[f"b{B}"] = {"tokens_per_s": r["results"]["tokens_per_s"], "kernels_per_step": r["results"].get("kernels_per_step"),
                    "wall_s": time.time() - t}
rows, errs = [], []
for k in MEAS:
    names = [n for n in MAP.get(k["kernel"], []) if n in ops[k["B"]] or not n.endswith(".rest")]
    if k["measured_s"] is None or not names or not all(n in ops[k["B"]] for n in names):
        continue
    p = sum(ops[k["B"]][n] for n in names)
    rows.append({"kernel": k["kernel"], "B": k["B"], "measured_us": k["measured_s"] * 1e6, "predicted_us": p * 1e6,
                 "ratio": k["measured_s"] / p}); errs.append(abs(math.log(k["measured_s"] / p)))
out["kernels"] = rows
out["kernel_gmean_error"] = math.exp(sum(errs) / len(errs)); out["kernel_median_error"] = math.exp(sorted(errs)[len(errs) // 2])
out["n_kernels_scored"] = len(rows)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k != "kernels"})
