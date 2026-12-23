"""One training step on an A100 by kernel class, as compiled and as eager PyTorch runs it: a few seconds a run.

usage: eager_step.py MODEL [--batch 1] [--context 4096] [--optimizer adamw|muon|sgdm|lion] [--layer N]   (repository root)
MODEL: a folder with a config.json, such as data/models/qwen3_0p6b. --layer lists every eager kernel of that layer."""
import argparse
import collections
from pathlib import Path

import vlsr.asserted
from vlsr.design import evaluate_config
from workloads.optimizers import ALL, MUON_STEPS

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--batch", type=int, default=1)
p.add_argument("--context", type=int, default=4096)
p.add_argument("--optimizer", default="adamw", choices=ALL)
p.add_argument("--layer", type=int)
a = p.parse_args()
vlsr.asserted.sensitivities = lambda *args, **kwargs: {}      # the study of every asserted input, which takes minutes here
total = collections.Counter()
for phase in ("train_fwd", "train_bwd", "optimizer"):
    for style in ("compiled", "eager"):
        build = {"hybrid_training": True, "execution_style": style, **({"muon_ns_iterations": MUON_STEPS} if a.optimizer == "muon" else {})}
        r = evaluate_config({"hardware": str(ROOT / "examples/systems/calibrated/a100_train_eager.yaml"),
                             "workload": {"model": str(Path(a.model).resolve()), "phase": phase, "batch": a.batch, "context": a.context, "build": build,
                                          "optimizer": a.optimizer, "precision": {"weights": "bf16", "compute": "bf16", "optimizer": "fp32"}},
                             "options": {"exclude_terms": ["launch"]}}, detail="operation_times")
        large = sum(o["time_s"] for o in r["report"]["ops"] if o["kind"] == "matmul" or o["name"].endswith(("attention", "attention.bwd")))
        t = r["results"]["step_time_s"]
        total[style] += t
        print(f"{phase:10} {style:9} {t * 1e3:8.2f} ms   {large * 1e3:8.2f} ms products and attention   {r['results']['kernels_per_step']:6.0f} kernels")
        if style == "eager" and a.layer is not None:
            for o in r["report"]["ops"]:
                if o["layer"] == a.layer:
                    print(f"    {o['name']:60} {o['time_s'] * 1e6:8.2f} us")
print("whole step " + ", ".join(f"{k} {v * 1e3:.1f} ms" for k, v in total.items()))
