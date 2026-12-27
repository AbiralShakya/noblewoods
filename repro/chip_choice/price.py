"""Price the serving steps of every chip and model with the engine and keep them in prices/ (simulation; docs/results/chip_choice_traffic.md).

    python repro/chip_choice/price.py [accelforge|analytic] [model ...]

A step is what vlsr/traffic_prices.py prices for ``vlsr traffic``: the same grid of batches, contexts and prompts, the same call. It takes minutes; run.py reads the stored prices."""
import json
import multiprocessing
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
CHIPS = {"base": ROOT / "examples/chips/nw45_vlsr_realistic.yaml", "tall": ROOT / "examples/chips/nw45_vlsr_realistic_128.yaml", "vlsr2": ROOT / "examples/chips/nw45_vlsr2.yaml", "D": HERE / "nw45_split_d.yaml"}
MODELS = ("qwen4_35b_a3b", "qwen3_8b")
PROMPTS = (1, 128, 512, 2048, 4096)


def one(job):
    from vlsr.asserted import studied
    from vlsr.api import run
    from vlsr.ideas.circuits import _without_ranges
    mapper, model, chip, phase, batch, context = job
    spec = yaml.safe_load(CHIPS[chip].read_text())
    spec["options"] = {**spec.get("options", {}), "mapper": mapper}
    began = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{spec['chip']}.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
        with studied(False), _without_ranges():
            card = run(model, str(path), batch=batch, context=context, phase=phase)
    if card.infeasible or not card.step_time_s or not card.energy_j_per_token:
        return job, {"refused": str(card.infeasible)[:300]}
    return job, {"s": card.step_time_s, "j": card.power_w * card.step_time_s, "static_w": dict(card.energy_split).get("static (leakage, standby)", 0.0) * (batch if phase == "decode" else context) / card.step_time_s, "took_s": round(time.time() - began, 1)}


def main():
    mapper = sys.argv[1] if len(sys.argv) > 1 else "analytic"
    models = sys.argv[2:] or MODELS
    out = HERE / "prices" / f"{mapper}.json"
    kept = json.loads(out.read_text()) if out.exists() else {}
    # A decode step of these models hardly moves with context (0.5% from 2,048 to 8,192), so AccelForge, which is slower, prices the two ends.
    points = [("decode", b, c) for c in ((8192, 256) if mapper == "accelforge" else (2048, 8192, 256)) for b in (32, 8, 64, 1)] + [("prefill", 1, n) for n in PROMPTS]
    jobs = [(mapper, m, chip, *p) for m in models for p in sorted(points, key=lambda p: (p[0] != "prefill", -p[2])) for chip in CHIPS]
    jobs = [j for j in jobs if "|".join(map(str, j[1:])) not in kept]
    out.parent.mkdir(exist_ok=True)
    with multiprocessing.get_context("fork").Pool(int(os.environ.get("WORKERS", 4))) as pool:
        for job, got in pool.imap_unordered(one, jobs):
            kept["|".join(map(str, job[1:]))] = got
            out.write_text(json.dumps(dict(sorted(kept.items())), indent=0) + "\n")
            print(len(kept), got.get("took_s"), "refused" if "refused" in got else "", flush=True)


if __name__ == "__main__":
    main()
