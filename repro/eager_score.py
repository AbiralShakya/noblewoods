"""Whole eager training steps on an A100, before and after execution_style="eager", against every measured point.

usage: eager_score.py RUNS OUT.json   (repository root; about a minute on 4 cores)
RUNS: the folder of measured runs (a100_train/results/... and so on). They are not in the public repository. Read for the points only; eager_table.py scores."""
import collections
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("Qwen3-0.6B", "data/models/qwen3_0p6b", "a100_train/results/run_20342467/train"),
        ("Qwen3-0.6B", "data/models/qwen3_0p6b", "a100_train_blind/results/run_20358469/qwen3_0p6b"),
        ("SmolLM2-135M", "data/models/smollm2_135m", "a100_train_blind/results/run_20358469/smollm2_135m"),
        ("SmolLM2-360M", "data/eager_trace/smollm2_360m", "a100_train_blind2/results/run_20362470/smollm2_360m")]
PHASES = {"forward": "train_fwd", "backward": "train_bwd", "adamw": "optimizer"}


def predict(job):
    model, phase, batch, context, style = job
    import vlsr.asserted
    from vlsr.design import evaluate_config
    vlsr.asserted.sensitivities = lambda *a, **k: {}
    file = "calibrated/a100_train_" + ("eager" if style == "eager" else "kernels")
    r = evaluate_config({"hardware": str(ROOT / f"examples/systems/{file}.yaml"),
                         "workload": {"model": str(ROOT / model), "phase": PHASES[phase], "batch": batch, "context": context, "optimizer": "adamw",
                                      "precision": {"weights": "bf16", "compute": "bf16", "optimizer": "fp32"},
                                      "build": {"hybrid_training": True, "execution_style": style}},
                         "options": {"exclude_terms": ["launch"]}}, detail="operation_times")
    out = collections.Counter()
    for o in r["report"]["ops"]:
        n = re.sub(r"^L\d+\.", "", o["name"])
        kind = ("AdamW" if n.startswith("opt.") else "attention" if n in ("attention", "attention.bwd") else
                "matrix products" if re.match(r"(q_proj|k_proj|v_proj|o_proj|mlp\.(gate_up|down)|lm_head)(\.bwd_d[xw])?$", n) else
                "small")
        out[kind] += o["time_s"] * 1e3
        if kind == "small":
            out["small: " + o["name"].rsplit(".", 1)[-1]] += o["time_s"] * 1e3
    return dict(out), r["results"]["step_time_s"] * 1e3, r["results"]["kernels_per_step"], r["results"].get("power_w")


if __name__ == "__main__":
    jobs, rows = [], []
    for name, model, run in RUNS:
        for point in json.loads((Path(sys.argv[1]) / run / "train_steps.json").read_text())["points"]:
            for phase in PHASES:
                for style in ("compiled", "eager"):
                    jobs.append((model, phase, point["batch"], point["context"], style))
                    rows.append((name, run))
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(predict, jobs))
    table = [{"model": n, "run": run, "phase": j[1], "batch": j[2], "context": j[3], "style": j[4], "classes_ms": g[0], "step_ms": g[1],
              "kernels": g[2], "watts": g[3]} for (n, run), j, g in zip(rows, jobs, got)]
    out = Path(sys.argv[2])
    out.write_text(json.dumps(table, indent=1) + "\n")
    for t in table:
        print(t["model"], t["batch"], t["context"], t["phase"], t["style"], f"{t['step_ms']:.2f} ms", t["kernels"])
