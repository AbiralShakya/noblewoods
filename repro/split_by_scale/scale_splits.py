"""Five splits of the 840 mm2 die, from one chip to a rack, forward and backward. docs/results/split_by_scale.md says what came of it.

    python repro/split_by_scale/scale_splits.py equation      # every point by the whole-step equation -> equation.json
    python repro/split_by_scale/scale_splits.py engine        # every point by the engine (vlsr.split_step, what `vlsr rack --formats chip` runs) and its network times -> engine.json
    python repro/split_by_scale/scale_splits.py network       # seconds of the collectives of each point, estimates -> network.json
    python repro/split_by_scale/scale_splits.py controls      # runs that could refute the reasons -> controls.json
    python repro/split_by_scale/scale_splits.py score         # the tables of the page

The equation is the second version of repro/what_vlsr_adds (step_sheet_fitted.py). It gets the compiled chip and one rank's list of operations, and no time from the engine."""
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("sheet_or_engine", ROOT / "repro/what_vlsr_adds/sheet_or_engine.py")
one_chip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(one_chip)
study, total, chip_cells = one_chip.study, one_chip.fitted.total, one_chip.sheet.chip

_spec = importlib.util.spec_from_file_location("array_area_split", ROOT / "repro/array_area/array_area_split.py")
area = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(area)

# Complete chips of repro/array_area: refresh buffer, skew registers and a region of local SRAM an array in each. An array's area decides what fits and not how fast it is.
SPLITS = {"A": area.BASE, "ports": {**area.BASE, "ports": 512}, "128x64": dict(rows=128, arrays=4, load=16, shared=14), "D": area.D, "D, old loader": {**area.D, "load": 8},
          "10 arrays": dict(arrays=10, ports=640, local=2.5, vector=8, shared=2),
          "E": area.FINAL["8 of 128x64, 16 rows, lanes x3"][0], "E, old loader": {**area.FINAL["8 of 128x64, 16 rows, lanes x3"][0], "load": 8},
          "11 of 128x64": {**area.FINAL["11 of 128x64, 8 rows, lanes x1.5"][0], "ports": 704, "local": 3, "vector": 10}}
EXTRA = {"1.5 times the ports": {**area.BASE, "ports": 384}, "D, old ports": {**area.D, "ports": 256}, "D, old lanes": {**area.D, "vector": 8}}          # for the controls only
MODELS = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B"}
CONTEXT = 4096
NO_WAIT = ", no wait"
# name: (split, chips, sequences one chip's graph is built for: a tensor group shares its batch, so there it is the group's)
SCALES = {"1 chip": ("tp", 1, 16), "tp 8": ("tp", 8, 16), "tp 16": ("tp", 16, 16), "tp 8, 16 users a chip": ("tp", 8, 128), "ep 64": ("ep", 64, 16), "pp 8": ("pp", 8, 16)}
MAP = tuple(SCALES)
SCALES.update({f"ep {n}": ("ep", n, 16) for n in (2, 4, 8, 16, 32)})          # for the controls only
PASSES = {"1 chip": ("tp", 1, 1), "tp 8": ("tp", 8, 8), "ep 64": ("ep", 64, 1), "pp 8": ("pp", 8, 1)}


def points():
    """(model, phase, scale) of every point. A training pass has one sequence of 4,096 tokens a chip."""
    for model in MODELS:
        for phase, scales in (("decode", MAP), ("train_fwd", PASSES), ("train_bwd", PASSES)):
            for scale in scales:
                if not (scale.startswith("ep") and model == "qwen3_8b"):
                    yield model, phase, scale


def edits(model, phase, scale):
    """[(stage, StepEdit)] of the ranks that differ: every stage of a pipeline, else one."""
    from vlsr import split_step
    from workloads.hf import load_config
    split, chips, _ = (SCALES if phase == "decode" else PASSES)[scale]
    par = split_step.layout(load_config(str(ROOT / "data/models" / model / "config.json")), split, chips, 1, 1)
    return [(s, split_step.StepEdit(parallelism=par, stage=s if par["pp"] > 1 else None)) for s in range(par["pp"])]


def chip_file(name, mapper, folder):
    path = Path(folder) / "chip.yaml"
    split, off, _ = name.partition(NO_WAIT)
    d = {**SPLITS, **EXTRA}[split]
    area.set_buffer(d)
    spec = area.chip(d, mapper=mapper)
    if off:
        spec["accuracy"]["sum_readback"] = None                    # sums may be read back before they are written: the control on the wait
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return str(path)


def graph(model, phase, scale, edit):
    """One rank's operations without its collectives, and the collectives. Nothing is priced: the evaluator is stopped as it is entered."""
    from vlsr import evaluate, split_step
    batch = (SCALES if phase == "decode" else PASSES)[scale][2]
    inner = evaluate._evaluate

    def stop(*_, **__):
        raise one_chip._Stop
    evaluate._evaluate = stop
    try:
        with tempfile.TemporaryDirectory() as tmp:
            split_step.priced_report(str(ROOT / "data/models" / model / "config.json"), chip_file("A", "analytic", tmp), phase=phase, batch=batch, context=CONTEXT, edit=edit)
    except one_chip._Stop:
        pass
    finally:
        evaluate._evaluate = inner
    return edit.whole.ops, split_step.rank_collectives(edit.workload)


def by_equation(job):
    (model, phase, scale), cells = job
    out = {}
    for stage, edit in edits(model, phase, scale):
        ops, collectives = graph(model, phase, scale, edit)
        for name, c in cells.items():
            s, j, rows = total(c, ops)
            key = f"{model} | {phase} | {scale} | {name}"
            if key not in out or s > out[key]["chip_s"]:                        # a pipeline goes at the pace of its slowest stage
                binds = defaultdict(float)
                for r in rows:
                    binds[r["by"]] += r["s"] / s
                out[key] = {"chip_s": s, "chip_j": j, "stage": stage, "binds": dict(sorted(binds.items(), key=lambda x: -x[1])), "kinds": one_chip.kinds(rows, lambda r: r["by"], 1)}
    return out


def network(point):
    """Seconds of the slowest rank's collectives, by the two latencies the repository has: fitted on A100s, and published for a GB200 rack. Both are estimates for this chip."""
    from vlsr import arch_scale, rack, split_step
    model, phase, scale = point
    split, chips, _ = (SCALES if phase == "decode" else PASSES)[scale]
    ranks = [graph(model, phase, scale, e)[1] for _, e in edits(model, phase, scale)] if chips > 1 else [[]]
    out = {"calls": [[k, b, g, n] for k, b, g, n, _ in max(ranks, key=lambda r: sum(x[1] * x[3] for x in r))]}
    for name, latency, algorithm in (("a100_ring_s", "a100", "ring"), ("gb200_ring_s", "gb200", "ring"), ("gb200_switch_s", "gb200", "switch")):
        with arch_scale.collective_times(latency):
            out[name] = max(split_step.network_time(r, chips, "nvl72", algorithm, 1.0, rack.levels("nvl72", chips))["seconds"] for r in ranks) if chips > 1 else 0.0
    return " | ".join(point), out


def _cells(name):
    area.set_buffer(SPLITS[name])
    with area.arrays_at(1):
        return name, chip_cells(one_chip.inputs(area.chip(SPLITS[name]), "qwen3_5_2b", "decode", 1)[0])


def by_engine(job):
    """Seconds and joules of the slowest rank, by the engine: ``vlsr rack --formats chip`` without its network and without its refusal where a chip's memory is too small."""
    (model, phase, scale), name, mapper = job
    from vlsr import split_step
    known, best = {}, None
    batch = (SCALES if phase == "decode" else PASSES)[scale][2]
    key = f"{model} | {phase} | {scale} | {name} | {mapper}"
    held = study.CACHE.parent / "split_by_scale" / (re.sub(r"[^A-Za-z0-9]+", "_", key) + ".json")
    if held.exists():
        return key, json.loads(held.read_text())
    try:
        with area.arrays_at(1), tempfile.TemporaryDirectory() as tmp:
            path = chip_file(name, None if mapper == "accelforge" else mapper, tmp)
            for stage, edit in edits(model, phase, scale):
                report = split_step._priced_stage(str(ROOT / "data/models" / model / "config.json"), path, edit, known, phase=phase, batch=batch, context=CONTEXT, options=None, precision=None,
                                                   build={"optimizer": "adamw"} if phase != "decode" and scale.startswith("pp") else None)          # a stage's graph wants an optimizer named, also for one pass
                s = report["summary"]
                if best is None or s["step_time_s"] > best["chip_s"]:
                    memory = report["hooks"]["split_step"]
                    best = {"chip_s": s["step_time_s"], "chip_j": s["step_energy_j"], "stage": stage, "needs_gb": memory["needed_bytes"] / 1e9, "has_gb": memory["capacity_bytes"] / 1e9,
                            "binds": {b: round(x / s["step_time_s"], 4) for b, x in sorted(s["time_bound_by_row_s"].items(), key=lambda q: -q[1])}}
    except Exception as error:                       # a refusal is a row of the table, not the end of the run
        best = {"refused": f"{type(error).__name__}: {error}"[:300]}
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_text(json.dumps(best))
    return key, best


TODAY, SLICES = ("A", "ports", "128x64", "D", "D, old loader", "10 arrays"), ("E", "E, old loader", "11 of 128x64")


def gains(answers, tail=""):
    """{(model, phase, scale): {split: times as fast as A}} of a table of answers; ``tail`` picks the mapper."""
    out = {}
    for point in points():
        row = {n: answers.get(f"{' | '.join(point)} | {n}{tail}", {}) for n in SPLITS}
        if "chip_s" in row["A"]:
            out[point] = {n: row["A"]["chip_s"] / r["chip_s"] for n, r in row.items() if "chip_s" in r}
    return out


def tie(a, b, close=0.03):
    """Seconds of network, added to both chips, at which the faster is less than ``close`` ahead: (slow + n) / (fast + n) = 1 + close."""
    slow, fast = max(a, b), min(a, b)
    return max(0.0, (slow - (1 + close) * fast) / close)


def score():
    import statistics as st
    equation, engine, net = (json.loads((HERE / f"{n}.json").read_text()) for n in ("equation", "engine", "network"))
    said, apart, same = gains(equation), [], defaultdict(list)
    for mapper in ("analytic", "accelforge"):
        print(f"\n{mapper}: times as fast as A\n| Model, pass, scale | A, ms | " + " | ".join(n for n in SPLITS if n != "A") + " | best today | best at the slices | equation's best |\n|---|" + "---:|" * len(SPLITS) + "---|---|---|")
        for point, row in gains(engine, f" | {mapper}").items():
            best = [max((n for n in group if n in row), key=row.get) for group in (TODAY, TODAY + SLICES)]
            mine = [max(group, key=said[point].get) for group in (TODAY, TODAY + SLICES)]
            for i in (0, 1):
                same[mapper, i].append((best[i] == mine[i], row[mine[i]] / row[best[i]]))
            apart += [abs(math.log(row[n] / said[point][n])) for n in row if n != "A"]
            a = engine[f"{' | '.join(point)} | A | {mapper}"]["chip_s"]
            print(f"| {MODELS[point[0]]}, {point[1]}, {point[2]} | {a * 1e3:.4g} | " + " | ".join(f"{row.get(n, math.nan):.2f}" for n in SPLITS if n != "A") + f" | {best[0]} | {best[1]} | {mine[0]}; {mine[1]} |")
        for i, group in enumerate(("today's area", "the slices' area")):
            print(f"  {group}: the equation names the winner at {sum(x for x, _ in same[mapper, i])} of {len(same[mapper, i])}; its choice loses at most {1 - min(y for _, y in same[mapper, i]):.1%}")
    print(f"\nequation against engine, gain over A: median {math.expm1(st.median(apart)):.1%} apart, nine in ten within {math.expm1(st.quantiles(apart, n=10)[-1]):.1%}")
    print("\nNETWORK: ms, by three estimates; the ms at which D over A, and E over D, fall under 3%; D over A with each network")
    for point in points():
        k = " | ".join(point)
        a, d, e = (engine[f"{k} | {n} | analytic"].get("chip_s", math.nan) for n in ("A", "D", "E"))
        n = [net[k][x] for x in ("a100_ring_s", "gb200_ring_s", "gb200_switch_s")]
        print(f"  {k:40s} {[round(x * 1e3, 2) for x in n]}  tie D/A {tie(a, d) * 1e3:.4g}, E/D {tie(d, e) * 1e3:.4g}   D/A {a / d:.2f} -> {[round((a + x) / (d + x), 2) for x in n]}  E/D {d / e:.2f} -> {[round((d + x) / (e + x), 2) for x in n]}")
    print("\nWHAT BINDS, share of the chip's time (analytic)")
    for point in points():
        for name in ("A", "D", "E"):
            r = engine[f"{' | '.join(point)} | {name} | analytic"]
            print(f"  {' | '.join(point):40s} {name:3s} {r.get('binds')}")
    print("\nONE CHIP FOR BOTH: share of the time a serving chip spends training from which the training chip is faster")
    for mapper in ("analytic", "accelforge"):
        for model in MODELS:
            for serve, train in (("D", "10 arrays"), ("E", "11 of 128x64")):
                g = {p: [engine[f"{model} | {p} | 1 chip | {n} | {mapper}"]["chip_s"] for n in (serve, train)] for p in ("decode", "train_fwd", "train_bwd")}
                lose = g["decode"][1] / g["decode"][0] - 1
                win = 1 - (g["train_fwd"][1] + g["train_bwd"][1]) / (g["train_fwd"][0] + g["train_bwd"][0])
                print(f"  {mapper:10s} {MODELS[model]:14s} {train} for {serve}: decode takes {lose:+.1%}, a forward and backward pass {-win:+.1%}; " + (f"even at {lose / (lose + win):.0%} training" if win > 0 and lose > 0 else "no crossing"))


def controls():
    """Runs that could refute the reasons: the wait for a sum taken away, and the experts dealt over more and more chips."""
    q4, q3 = MODELS
    yield from (((m, "decode", scale), name + off, "analytic") for m in (q4, q3) for scale in ("1 chip", "tp 8", "tp 16") for name in ("A", "D", "E") for off in ("", NO_WAIT))
    yield from (((q4, "decode", f"ep {n}" if n > 1 else "1 chip"), name, "analytic") for n in (1, 2, 4, 8, 16, 32, 64) for name in ("A", "ports", "D", "D, old loader"))
    # Is it the sums that want ports in training, or the activations read from the same SRAM? And what does D win with?
    yield from (((m, phase, "1 chip"), name, mapper) for m in (q4, q3) for phase in ("train_fwd", "train_bwd") for name in ("A", "1.5 times the ports", "ports") for mapper in ("analytic", "accelforge"))
    yield from (((q4, phase, scale), name, "analytic") for phase, scale in (("decode", "1 chip"), ("decode", "tp 8"), ("decode", "ep 64"), ("train_fwd", "1 chip"), ("train_bwd", "1 chip"), ("train_bwd", "tp 8")) for name in ("D", *EXTRA) if name != "1.5 times the ports")


def main():
    what = sys.argv[1]
    processes = int(os.environ.get("SPLIT_BY_SCALE_PROCESSES", os.cpu_count() or 4))
    if what == "equation":
        with ProcessPoolExecutor(processes) as pool:
            cells = dict(pool.map(_cells, SPLITS))
            out = {k: v for part in pool.map(by_equation, [(p, cells) for p in points()]) for k, v in part.items()}
        (HERE / "equation.json").write_text(json.dumps(out, separators=(",", ":")).replace('},"', '},\n"') + "\n")
    elif what == "network":
        with ProcessPoolExecutor(processes) as pool:
            (HERE / "network.json").write_text(json.dumps(dict(pool.map(network, points())), indent=1) + "\n")
    elif what == "score":
        score()
    elif what == "controls":
        with ProcessPoolExecutor(processes) as pool:
            out = dict(pool.map(by_engine, dict.fromkeys(controls()), chunksize=1))
        (HERE / "controls.json").write_text(json.dumps(out, separators=(",", ":")).replace('},"', '},\n"') + "\n")
    elif what == "engine":
        only = os.environ.get("SPLIT_BY_SCALE_ONLY", "")
        jobs = [j for j in ((p, n, m) for m in ("analytic", "accelforge") for p in points() for n in SPLITS) if re.search(only, f"{' | '.join(j[0])} | {j[1]} | {j[2]}")]
        with ProcessPoolExecutor(processes) as pool:
            out = dict(pool.map(by_engine, jobs, chunksize=1))
        if not only:
            (HERE / "engine.json").write_text(json.dumps(out, separators=(",", ":")).replace('},"', '},\n"') + "\n")


if __name__ == "__main__":
    main()
