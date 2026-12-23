"""Look for answers a practitioner would laugh at: every bundled model on every chip preset, checked for the mistakes
that are visible at a glance once somebody looks.

    python repro/sanity_sweep.py run --grid quick                  # 2 small models x every chip, minutes
    python repro/sanity_sweep.py run --grid full --workers 4       # everything, hours; stop and rerun to resume
    python repro/sanity_sweep.py check                             # the flags, from what has been run so far

``run`` evaluates points and appends one JSON line per point to ``--out`` (default ``sanity_sweep/points.jsonl``), so it
can be stopped and started again. ``check`` reads that file and prints every flag. Nothing is filtered out: a point that
was refused, or that failed with an error, is a line too. A flag is a question, not a verdict; the answers for the
bundled chips are in docs/results/sanity_sweep.md.

What is checked
  a  weight bytes against the published checkpoint
  b  more memory bandwidth, more arrays, a faster clock or a shorter context making a step slower; more users lowering
     total tokens per second
  c  a narrower number format slower than a wider one
  d  kernels that last more than 1.15 times their slowest part, or less than it
  e  parts that do not add up to the step, in time and in energy
  f  zeros, NaN, negative or missing values
  g  refusals: what was refused, and whether the text says what to do
  h  a memory, link or compute unit above its peak; power above the chip's limit, or far below it
  i  tokens per second against published throughput (repro/sanity_benchmarks.json)

The evaluation is the one behind ``vlsr roofline``, less the replays that only feed its sensitivity table.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(os.environ.get("SANITY_TREE") or Path(__file__).resolve().parents[1])     # the checkout under test
OUT = Path("sanity_sweep/points.jsonl")
CHIP_SPECS = {"nw45_vlsr": "examples/chips/nw45_vlsr.yaml", "nw7_vlsr": "examples/chips/nw7_vlsr.yaml"}
PHASES = ("decode", "prefill", "train")
USERS = (1, 16, 64)
CONTEXT = 4096
# What people run, by name (docs/NUMBER_FORMATS.md), and what they can type role by role: the whole product in the format,
# or ("w_") only the stored weights, which then have to be widened before the product.
RECIPES = ("bf16", "fp8", "int8", "nvfp4", "mxfp4", "int4-awq", "nvfp4-weights")
FORMATS = {
    **{f"recipe:{name}": {"recipe": name} for name in RECIPES},
    "default": None,
    "bf16": {"weights": "bf16", "activations": "bf16", "compute": "bf16"},
    "fp8": {"weights": "fp8_e4m3", "activations": "fp8_e4m3", "compute": "fp8_e4m3"},
    "int8": {"weights": "int8", "activations": "int8", "compute": "int8"},
    "nvfp4": {"weights": "nvfp4", "activations": "nvfp4", "compute": "nvfp4"},
    "w_int4": {"weights": "int4", "activations": "bf16", "compute": "bf16"},
    "w_fp8": {"weights": "fp8_e4m3", "activations": "bf16", "compute": "bf16"},
    "w_nvfp4": {"weights": "nvfp4"},
}
# The vendor's quantized checkpoints also store the KV cache in 8 bits; only the benchmarks use these.
WITH_KV8 = {f"{name}_kv8": {**FORMATS[name], "kv_cache": "fp8_e4m3"} for name in ("fp8", "nvfp4")}
TRAIN_FORMATS = {"default": None, "bf16": dict.fromkeys(("weights", "activations", "compute"), "bf16"),
                 "fp8": dict.fromkeys(("weights", "activations", "compute"), "fp8_e4m3")}
VARIANTS = ("hbm2x", "arrays2x", "clock1.25x", "half_context")
FUSED = 1.15            # a kernel this much longer than its slowest part


def models():
    catalog = json.loads((ROOT / "data/models/catalog.json").read_text())["models"]
    return {m["id"]: m for m in catalog}


def chips():
    from vlsr.api import preset_names
    return [*CHIP_SPECS, *preset_names()]


# ---------------------------------------------------------------------------------------------------------------------
# one point

def choices():
    """(build, options) of the run, from --sampler and --mapper; each worker inherits them in its environment."""
    sampler, mapper = os.environ.get("SANITY_SAMPLER"), os.environ.get("SANITY_MAPPER")
    return ({"sampling_implementation": sampler} if sampler else None), ({"mapper": mapper} if mapper else None)


def _plain(value, factory):
    """dataclasses.asdict without its deep copy of every leaf: the sweep only reads the report."""
    import dataclasses
    kind = type(value)
    if kind in (float, int, str, bool, type(None)):
        return value
    if dataclasses.is_dataclass(value):
        return factory([(f.name, _plain(getattr(value, f.name), factory)) for f in dataclasses.fields(value)])
    if isinstance(value, dict):
        return {k: _plain(v, factory) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, factory) for v in value]
    return value


@contextmanager
def lean():
    """The same evaluation without the sensitivity replays and without copying the finished report twice."""
    import dataclasses
    from types import SimpleNamespace
    from vlsr import evaluate

    class NoReplay:
        def __init__(self, report, attach):
            self.result, self.views = {}, []

        def resolve(self):
            return {}
    kept = evaluate._AssertionReplay, evaluate.dataclasses
    evaluate._AssertionReplay = NoReplay
    evaluate.dataclasses = SimpleNamespace(**{**vars(dataclasses), "asdict": lambda obj, *, dict_factory=dict:
                                              _plain(obj, dict_factory)})
    try:
        yield
    finally:
        evaluate._AssertionReplay, evaluate.dataclasses = kept


@contextmanager
def changed(variant):
    """The declared hardware with one resource scaled, everything else as declared."""
    import vlsr.design as design
    from dataclasses import replace
    if variant in (None, "half_context"):
        yield
        return
    load = design._load_design_hardware

    def scaled(*args, **kwargs):
        hw = load(*args, **kwargs)
        if variant == "hbm2x":
            top = max((m for m in hw.memory if m.kind != "cache"), key=lambda m: m.capacity_bytes)
            links = {top.link} if isinstance(top.link, str) else set(top.link or ())
            links |= set(top.request_path or ())        # a faster DRAM is asked faster too; its PHY is one of its links
            grow = {f: 2 * getattr(top, f) for f in ("bandwidth_bytes_per_s", "shared_ceiling_bytes_per_s") if getattr(top, f, None)}
            return replace(hw, memory=[replace(m, **grow) if m is top else m for m in hw.memory],
                           links={n: replace(x, lanes=2 * x.lanes) if n in links and x.lanes else x for n, x in hw.links.items()})
        matrix = ("systolic", "tensor_core", "matrix")
        if variant == "arrays2x":
            # A GPU's or TPU's units also own its scratchpads, so its matrix rate doubles instead of its unit count.
            return replace(hw, compute=[replace(u, macs_per_pe_per_cycle={f: 2 * v for f, v in u.macs_per_pe_per_cycle.items()})
                                        if u.kind in matrix else u for u in hw.compute])
        return replace(hw, compute=[replace(u, freq_ghz=1.25 * u.freq_ghz) for u in hw.compute])
    design._load_design_hardware = scaled
    try:
        yield
    finally:
        design._load_design_hardware = load


def spec_variant(path, variant):
    """The chip spec with one of its own knobs turned: what a user of the spec would edit."""
    import yaml
    data = yaml.safe_load((ROOT / path).read_text())
    if variant == "hbm2x":
        data["memory"]["hbm"]["stacks"] *= 2
    elif variant == "arrays2x":
        data["compute"]["arrays"]["count"] *= 2
    return data


def kernels(ops):
    """Per kernel: its time over its slowest part's. Kept: the share of kernel time out of bounds, and the worst few."""
    total = sum(o["time_s"] for o in ops) or 1.0
    long_s = short_s = 0.0
    worst = {}
    for o in ops:
        parts = {k: v for k, v in (o.get("terms_s") or {}).items() if v}
        if not parts:
            continue
        name, top = max(parts.items(), key=lambda kv: kv[1])
        ratio = o["time_s"] / top if top else math.inf
        if ratio > FUSED:
            long_s += o["time_s"]
        elif ratio < 1 - 1e-6:
            short_s += o["time_s"]
        else:
            continue
        what = re.sub(r"\d+", "#", o["name"])
        row = worst.setdefault((what, name), {"kernel": what, "slowest": name, "ratio": ratio, "time_s": 0.0,
                                              "parts": dict(sorted(parts.items(), key=lambda kv: -kv[1])[:4]),
                                              "one_s": o["time_s"], "bound_by": o.get("bound_by")})
        row["time_s"] += o["time_s"]
    top = sorted(worst.values(), key=lambda r: -r["time_s"])[:6]
    return {"long_share": long_s / total, "short_share": short_s / total, "worst": top}


def bad_numbers(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from bad_numbers(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from bad_numbers(v, f"{path}[{i}]")
    elif isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        yield f"{path}={value}"
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0 and not re.search(
            r"gap|margin|unattributed", path):
        yield f"{path}={value:.3g}"


def covered(ops):
    """Wall-clock time with at least one kernel running."""
    end = total = 0.0
    for start, stop in sorted((o.get("start_s") or 0.0, (o.get("start_s") or 0.0) + o["time_s"]) for o in ops):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total, end


def evaluate_point(chip, model, phase, users, fmt, context, variant):
    from vlsr import roofline
    formats = TRAIN_FORMATS if phase == "train" else FORMATS
    ref = CHIP_SPECS.get(chip)
    where, loader = (str(ROOT / ref), None) if ref else (chip, variant)
    if ref and variant == "clock1.25x":
        loader = variant
    elif ref and variant:
        where = spec_variant(ref, variant)
    path = str(ROOT / models()[model]["path"])
    context = context // 2 if variant == "half_context" else context
    build, options = (None, None) if ref else choices()
    precision = {**formats, **WITH_KV8}[fmt]
    if precision and "recipe" in precision:
        build, precision = {**(build or {}), "format_recipe": precision["recipe"]}, None
    with lean(), changed(loader):
        hw, result, name, _ = roofline._evaluate_one(path, where, phase, users, context, None if phase == "train" else build,
                                                     options, precision)
    res = result["results"]
    ops = roofline._ops(result)
    row = {"choices": {**(build or {}), **(options or {})}, "feasible": res.get("feasible"), "tokens_per_s": res.get("tokens_per_s"), "step_s": res.get("step_time_s"),
           "why": [*(res.get("infeasibility_reasons") or ()), *(res.get("unverified_reasons") or ())][:4],
           "range": (res.get("bounded_inputs") or {}).get("tokens_per_s"), "power_limit_w": hw.package.power_limit_w, "tdp_w": (hw.meta.get("system_power") or {}).get("tdp_w"),
           "missing": {k: v[:3] for k, v in (res.get("metric_coverage") or {}).items() if v},
           "throttle": res.get("throttle_factor"), "kernels": kernels(ops), "n_kernels": len(ops)}
    held = defaultdict(float)
    for t in result["report"]["residency"]:
        held[f"{t['cls']}@{t['level']}"] += float(t.get("allocated_bytes") or t["bytes"])
    row["held_bytes"] = dict(held)
    row["capacity"] = {lv["name"]: lv["capacity_bytes"] for lv in result["report"]["levels"]}
    busy, end = covered(ops)
    row["kernels_end_over_step"], row["kernels_cover_over_step"] = end / row["step_s"], busy / row["step_s"]
    row["host_s"], row["launch_s"] = res.get("host_issue_s") or 0.0, result["report"].get("launch_overhead_s") or 0.0
    try:
        rep = roofline.report_from_result(hw, result, model=path, chip=name, phase=phase, batch=users, context=context)
    except Exception as error:                      # noqa: BLE001 - the sweep records every failure
        row["report_error"] = f"{type(error).__name__}: {error}"
        return row
    s = rep["summary"]
    row.update(energy_j=s["step_energy_j"], power_w=s["power_w"], j_per_token=s["j_per_token"], floor_by=s["binding_floor"],
               bound_by=s["time_bound_by"], unattributed_j=s["energy_unattributed_j"], energy_floor_j=s["energy_floor_j"],
               static_w=rep["background"]["static_power_w"], tokens_per_step=rep["tokens_per_step"])
    step = s["step_time_s"]
    row["use"] = {r["name"]: round(r["time_floor_s"] / step, 4) for r in rep["boundaries"] if r["time_floor_s"]}
    row["use"].update({f"compute:{c['unit']}": round(c["time_floor_s"] / step, 4) for c in rep["compute"] if c["time_floor_s"]})
    row["bad"] = list(itertools.islice(bad_numbers({"summary": s, "rows": rep["boundaries"], "compute": rep["compute"],
                                                    "held": row["held_bytes"]}), 12))
    row["free"] = [r["name"] for r in rep["boundaries"] if r["present"] and r["bytes_per_step"] and not r["actual_energy_j"]]
    return row


def _task(point):
    started = time.time()
    try:
        row = evaluate_point(*point)
    except Exception as error:                      # noqa: BLE001 - a refusal is a result here
        row = {"refused": str(error), "kind": type(error).__name__}
    gc.collect()
    keys = ("chip", "model", "phase", "users", "format", "context", "variant")
    return {**dict(zip(keys, point)), **row, "wall_s": round(time.time() - started, 1)}


# ---------------------------------------------------------------------------------------------------------------------
# which points

CORE = ("llama3_1_8b", "qwen4_35b_a3b", "llama3_1_70b", "qwen3_0p6b")    # dense, mixture of experts, large, small: their
# formats, users and scaled chips run before the other models', so a sweep that is stopped early has every kind of point


def grid(kind, args):
    """Every point asked for, the most telling first."""
    chosen_models = args.models or (["qwen3_0p6b", "llama3_1_8b"] if kind == "quick" else list(models()))
    ranks = {}
    for model, chip, phase in itertools.product(chosen_models, args.chips or chips(), args.phases or PHASES):
        table = TRAIN_FORMATS if phase == "train" else FORMATS
        # A chip spec carries its own format, in its cells; vlsr.number_formats changes it.
        formats = ["default"] if chip in CHIP_SPECS else [f for f in (args.formats or table) if f in table]
        later = 0 if model in CORE else 4
        for f, users in itertools.product(formats, args.users or USERS):
            rank = (0 if users == 16 else 2) if f == "default" else (1 if users == 16 else 9)
            ranks[chip, model, phase, users, f, args.context, None] = rank + (later if rank else 0)
        if not args.no_variants and "default" in formats:
            for v in VARIANTS:
                ranks[chip, model, phase, 16, "default", args.context, v] = 3 + later
    size = {m: models()[m]["params_b"] for m in chosen_models}
    return sorted(ranks, key=lambda p: (ranks[p], size[p[1]]))


def read(path):
    rows = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            rows[tuple(row[k] for k in ("chip", "model", "phase", "users", "format", "context", "variant"))] = row
    return rows


def out_of_memory(row):
    from vlsr.roofline import out_of_memory as is_capacity
    return "refused" in row and (row["kind"] == "CapacityError" or is_capacity(row["refused"]))


def run(args):
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    import multiprocessing
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in ("sampler", "mapper"):
        if getattr(args, name):
            os.environ[f"SANITY_{name.upper()}"] = getattr(args, name)
    done = read(args.out)
    todo = [p for p in grid(args.grid, args) if p not in done]
    smallest = defaultdict(lambda: math.inf)            # fewest users already refused for memory, per setup
    for k, r in done.items():
        if out_of_memory(r) and not k[6]:
            key = k[:3] + k[4:6]
            smallest[key] = min(smallest[key], k[3])
    print(f"{len(done)} points done, {len(todo)} to run", flush=True)
    stop = time.time() + args.minutes * 60 if args.minutes else math.inf
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context, max_tasks_per_child=40) as pool, open(args.out, "a") as sink:
        queue, running = iter(todo), {}

        def feed():
            for point in queue:
                key = point[:3] + point[4:6]
                if point[3] > smallest[key] or (point[6] in ("hbm2x", "arrays2x", "clock1.25x") and point[3] >= smallest[key]):
                    sink.write(json.dumps({**dict(zip(("chip", "model", "phase", "users", "format", "context", "variant"),
                                                      point)), "skipped": f"refused for memory at {smallest[key]} users"}) + "\n")
                    continue
                running[pool.submit(_task, point)] = point
                return True
            return False
        while len(running) < args.workers and time.time() < stop and feed():
            pass
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                point = running.pop(f)
                try:
                    row = f.result()
                except Exception as error:          # noqa: BLE001 - a worker that died is a row, and the run goes on
                    row = {**dict(zip(("chip", "model", "phase", "users", "format", "context", "variant"), point)),
                           "refused": f"worker died: {error}", "kind": "Crash"}
                if out_of_memory(row) and not point[6]:
                    key = point[:3] + point[4:6]
                    smallest[key] = min(smallest[key], point[3])
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                if time.time() < stop:
                    feed()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="evaluate points")
    r.add_argument("--grid", choices=("quick", "full"), default="quick")
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--minutes", type=float, help="start no new point after this long")
    r.add_argument("--no-variants", action="store_true")
    r.add_argument("--sampler", help="sampling_implementation, e.g. gumbel_max: what GPU serving stacks launch (docs/GPU_SAMPLER.md); "
                   "one kernel in place of thousands, so the sweep is also several times faster. Default: the engine's own default")
    r.add_argument("--mapper", choices=("accelforge", "analytic"), help="analytic trades the mapper's search for closed forms, "
                   "which covers the grid in hours where the search takes days. Default: the engine's own default")
    r.add_argument("--context", type=int, default=CONTEXT)
    for name in ("models", "chips", "phases", "formats"):
        r.add_argument(f"--{name}", nargs="+")
    r.add_argument("--users", nargs="+", type=int)
    c = sub.add_parser("check", help="print the flags")
    c.add_argument("--weights", action="store_true", help="also check (a), which needs no run")
    c.add_argument("--benchmarks", action="store_true", help="also run check (i): a few minutes")
    c.add_argument("--all", action="store_true", help="every flagged point, not one line per kind")
    for p in (r, c):
        p.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
    from sanity_checks import print_benchmarks, print_weights, report
    if args.weights:
        print_weights()
    if args.benchmarks:
        for name, value in (("sampler", "gumbel_max"),):        # what the measured servers launch
            os.environ.setdefault(f"SANITY_{name.upper()}", value)
        print_benchmarks()
    return report(read(args.out), every=args.all)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
    raise SystemExit(main())
