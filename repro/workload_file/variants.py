"""Qwen4-35B-A3B as released, with all 40 layers recurrent and with all 40 attention, as workload files on three machines: docs/experiments/workload_file.md.
    python repro/workload_file/variants.py files DIR      # the three one-chip files, 16 users and 4,096 tokens, seconds
    python repro/workload_file/variants.py compare        # what each change does on each machine, about ten minutes on 9 cores
    python repro/workload_file/variants.py turns          # which is faster over context and users, about three minutes on 16 cores"""
import json
import multiprocessing
import sys
import tempfile
import warnings
from pathlib import Path

import yaml

from vlsr import workload_file as wf

ROOT = Path(__file__).resolve().parents[2]
SPLIT_D = yaml.safe_load((ROOT / "repro/chip_choice/nw45_split_d.yaml").read_text())
A100 = {"chip": "a100", "base": "preset:nvidia_a100_sxm4_80gb", "options": {"mapper": "analytic"}}
FUSED = {**A100, "chip": "a100_no_launches", "options": {"mapper": "analytic", "exclude_terms": ["launch", "min_kernel", "kernel_fixed"]}}          # a compiler that launches the step once
MACHINES = {"D, estimate": lambda: wf.Estimate(SPLIT_D), "A100, each kernel launched": lambda: wf.Engine(A100, reuse=True), "A100, launches free": lambda: wf.Engine(FUSED, reuse=True)}
LAYERS = {"released": None, "recurrent": "linear_attention", "attention": "full_attention"}
PAIRS = (("released", "recurrent"), ("released", "attention"), ("attention", "recurrent"))
warnings.filterwarnings("ignore", message=".*layer_types.*")


def config(name, folder):
    """The released config with its 40 layers changed. An arithmetic object: nothing here says how well it would learn."""
    source = json.loads((ROOT / "data/models/qwen4_35b_a3b/config.json").read_text())
    text = source.get("text_config", source)
    text["layer_types"] = [LAYERS[name]] * 40 if LAYERS[name] else text["layer_types"]
    path = Path(folder) / f"{name}.json"
    path.write_text(json.dumps(source))
    return str(path)


def made(name, users=16, context=4096, **split):
    with tempfile.TemporaryDirectory() as folder:
        return wf.build(config(name, folder), SPLIT_D, "decode", users, context, **split)          # D's formats: INT8 weights, BF16 cache, FP32 state


def compared(job):
    (before, after), machine = job
    split = tuple(made(n, split="tp", chips=8) for n in (before, after)) if machine.startswith("D") else None
    return job, wf.compare(made(before), made(after), MACHINES[machine](), split=split, close=0.05)


def priced(job):
    name, users, context, machine = job
    try:
        return job, MACHINES[machine]().price(made(name, users, context))["step_s"]
    except ValueError as refused:
        return job, "does not fit" if "CapacityError" in str(refused) else str(refused)[:200]


def main():
    if sys.argv[1] == "files":
        for name in LAYERS:
            (Path(sys.argv[2]) / f"{name}_step.json").write_text(wf.dump(made(name)))
        return
    with multiprocessing.get_context("fork").Pool() as pool:
        if sys.argv[1] == "compare":
            for (pair, machine), found in pool.imap_unordered(compared, [(p, m) for m in MACHINES for p in PAIRS]):
                print(f"\n## {pair[0]} to {pair[1]}, {machine}\n\n{wf.page(found)}", flush=True)
            return
        contexts = (256, 512, 768, 1024, 2048, 4096, 8192, 16384, 32768)
        seconds = dict(pool.imap_unordered(priced, [(n, u, s, m) for m in MACHINES for u in (1, 16, 64) for s in contexts for n in LAYERS]))
    for machine in MACHINES:
        for users in (1, 16, 64):
            print(f"\n{machine}, {users} users: ms released, recurrent, attention; attention over recurrent")
            for s in contexts:
                ms = [seconds[n, users, s, machine] for n in LAYERS]
                print(f"  {s:6,d} ", *(f"{x * 1e3:8.2f}" if isinstance(x, float) else x for x in ms), f"  {ms[2] / ms[1]:.3f}" if all(isinstance(x, float) for x in ms[1:]) else "")


if __name__ == "__main__":
    main()
