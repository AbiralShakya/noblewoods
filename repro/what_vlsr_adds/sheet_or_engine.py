"""The spreadsheet of step_sheet.py against the engine, design by design. docs/results/what_vlsr_adds.md says what came of it.

    python repro/what_vlsr_adds/sheet_or_engine.py sheet      # every point by the spreadsheet -> sheet.json, about a minute
    python repro/what_vlsr_adds/sheet_or_engine.py fitted     # the second version, fitted after the fact -> fitted.json
    python repro/what_vlsr_adds/sheet_or_engine.py engine     # the same points by the engine -> engine.json, about twenty minutes on 16 cores; WHAT_VLSR_ADDS_PROCESSES, _ONLY (a regular expression) and _OUT narrow it
    python repro/what_vlsr_adds/sheet_or_engine.py requests   # the engine with smaller read requests on the controller bus, ten seconds
    python repro/what_vlsr_adds/sheet_or_engine.py score      # both files -> the tables of the page; score fitted: for the second version

The spreadsheet gets two things from the package: the compiled chip (its numbers, before any step is priced) and the model's list of operations. Both are taken as the evaluator is entered, and the evaluator is stopped there."""
import importlib.util
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area")]
import predict  # noqa: E402  (repro/fixed_area/predict.py: the named splits)
import study  # noqa: E402

_spec = importlib.util.spec_from_file_location("step_sheet", HERE / "step_sheet.py")
sheet = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sheet)
_spec = importlib.util.spec_from_file_location("step_sheet_fitted", HERE / "step_sheet_fitted.py")
fitted = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fitted)

D = dict(ports=512, load=16, vector=20, shared=2)
MODELS = ("qwen4_35b_a3b", "qwen3_8b", "muse_glimmer_30b", "qwen3_5_2b")
POINTS = study.POINTS


def edited(d, **edits):
    """A split with entries of its chip file changed: ``memory__hbm__stacks=1``."""
    spec = study.design(**d)
    for path, value in edits.items():
        *heads, last = path.split("__")
        at = spec
        for h in heads:
            at = at.setdefault(h, {})
        at[last] = value
    return spec


def designs():
    """{name: (the design it is compared with, chip file, sums a block)}. The first group is every split of repro/fixed_area; the second changes HBM, bus, lanes and buffers."""
    out = {}
    for group in predict.SETS.values():
        for name, d in group.items():
            if d not in [v[3] for v in out.values()]:
                out[name] = ("base", study.design(**d), d.get("sums") or sheet.SUMS, d)
    out = {k: v[:3] for k, v in out.items()}
    best = "4 lanes x2.5"
    for tag, start, d in (("A", "base", {}), ("D", best, D)):
        for name, spec in {
            "one HBM stack": edited(d, memory__hbm__stacks=1),
            "half the bus": edited(d, floorplan__bus_clock_ratio=1),
            "1.5 times the bus": edited(d, floorplan__bus_clock_ratio=3),
            "bus on one metal layer": study.design(**d, bus_cross_section="m8"),
            "512 KiB stream buffer": study.design(**d, hbm_refresh_gap="counted_512k"),
            "HBM stack gap 2 clocks": edited(d, memory__hbm__timing="ramulator_gap_2"),
            **({"half the lanes": study.design(**{**d, "vector": 4}), "lanes x1.5": study.design(**{**d, "vector": 12, "shared": 2})} if tag == "A" else
               {"three HBM stacks": edited(d, memory__hbm__stacks=3), "lanes x1.5": study.design(**{**d, "vector": 12}), "lanes x2": study.design(**{**d, "vector": 16}), "lanes x3": study.design(**{**d, "vector": 24}),
                "4 MiB shared": study.design(**{**d, "shared": 4}), "1 MiB local, old ports": study.design(**{**d, "local": 1, "ports": 256}), "2 MiB local, 3/4 ports": study.design(**{**d, "ports": 384}),
                "8 rows loaded": study.design(**{**d, "load": 8}), "old ports": study.design(**{**d, "ports": 256})}),
        }.items():
            out[f"{tag}, {name}"] = (start, spec, sheet.SUMS)
    return out


class _Stop(BaseException):
    pass


def inputs(spec, model, phase, batch):
    """(compiled chip, operations, tokens a step), with nothing priced."""
    from vlsr import compare, evaluate, step_memo
    step_memo.clear()
    inner, seen = evaluate._evaluate, []

    def stop(hw, wl, **_):
        seen.append((hw, wl))
        raise _Stop
    evaluate._evaluate = stop
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chip.yaml"
            path.write_text(yaml.safe_dump(spec, sort_keys=False))
            compare.price((str(ROOT / "data/models" / model / "config.json"), str(path), phase, batch, study.CONTEXT))
    except _Stop:
        return seen[0][0], seen[0][1].ops, seen[0][1].tokens_per_step
    except ValueError:
        return None
    finally:
        evaluate._evaluate = inner
    return None


def kinds(rows, limit, tokens):
    """Milliseconds of each kind of operation and what limits most of it."""
    out = {}
    for r in rows:
        k = out.setdefault(re.sub(r"^L\d+\.", "", r["name"]), {})
        k[limit(r)] = k.get(limit(r), 0.0) + r["s"] * 1e3
    return {n: [round(sum(k.values()), 5), max(k, key=k.get)] for n, k in out.items()}


def _by_sheet(job):
    head, table, total = job[0], job[1], (fitted if job[2] == "fitted" else sheet).total
    model, phase, batch = head
    _, ops, tokens = inputs(study.design(), *head)
    out = {}
    for name, c in table.items():
        s, j, rows = total(c, ops)
        out[f"{name} | {model} {phase} {batch}"] = {"rate": tokens / s, "mj": j / tokens * 1e3, "kinds": kinds(rows, lambda r: r["by"], tokens)}
    return out


def _chip(item):
    name, (_, spec, sums) = item
    got = inputs(spec, "qwen3_5_2b", "decode", 1)
    return name, sheet.chip(got[0], sums) if got else None


def _by_engine(job):
    name, mapper, spec, (model, phase, batch) = job
    spec = {**spec, "options": {"mapper": mapper}} if mapper else spec
    try:
        p = study.point((spec, model, phase, batch))
    except Exception as error:                       # an engine failure is a row of the table, not the end of the run
        p = {"refused": f"{type(error).__name__}: {error}"[:300]}
    key = f"{name} | {model} {phase} {batch} | {mapper or 'accelforge'}"
    if "refused" in p:
        return key, {"refused": p["refused"]}
    return key, {"rate": p["tokens"] / p["step_s"], "mj": p["energy_j"] / p["tokens"] * 1e3,
                 "kinds": {n: [round(k["time_s"] * 1e3, 5), max(k["bound"], key=k["bound"].get)] for n, k in p["kinds_of_op"].items()}}


def _with_requests(job):
    """A control on the engine: D and A with a request of ``bits`` for each 32-byte read. 8 bits stand for one 64-bit request a 256-byte stripe."""
    bits, name, d = job
    from vlsr import compare, fabric_path_timing
    fabric_path_timing.timing_profiles()["controller"]["command_flit_bits"] = bits
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "chip.yaml"
        path.write_text(yaml.safe_dump(study.design(**d, mapper="analytic"), sort_keys=False))
        p = compare.price((str(ROOT / "data/models/qwen4_35b_a3b/config.json"), str(path), "decode", 16, study.CONTEXT))
    return f"{name}, {bits}-bit request for each 32 bytes: {p['tokens'] / p['step_s']:.1f} tokens/s"


def main():
    what = sys.argv[1]
    if what == "requests":
        with ProcessPoolExecutor(4, max_tasks_per_child=1) as pool:
            print("\n".join(pool.map(_with_requests, [(b, n, d) for b in (64, 8) for n, d in (("A", {}), ("D", D))])))
        return
    heads = [(m, *p) for m in MODELS for p in POINTS]
    processes = int(os.environ.get("WHAT_VLSR_ADDS_PROCESSES", os.cpu_count() or 4))
    if what in ("sheet", "fitted"):
        with ProcessPoolExecutor(processes) as pool:
            chips = dict(pool.map(_chip, designs().items()))
            table = {n: c for n, c in chips.items() if c}
            out = {k: v for part in pool.map(_by_sheet, [(h, table, what) for h in heads]) for k, v in part.items()}
        print("no chip:", [n for n, c in chips.items() if not c])
        (HERE / f"{what}.json").write_text(json.dumps(out, indent=None, separators=(",", ":")).replace('},"', '},\n"') + "\n")
    elif what == "engine":
        # AccelForge needs minutes and gigabytes for a dense prompt, so prompts of the dense models have the analytic mapper only.
        jobs = [(n, m, spec, h) for m in ("analytic", None) for h in heads for n, (_, spec, _) in designs().items() if m or h[1] == "decode" or h[0] == "qwen4_35b_a3b"]
        only = os.environ.get("WHAT_VLSR_ADDS_ONLY")
        jobs = [j for j in jobs if not only or re.search(only, f"{j[0]} | {' '.join(map(str, j[3]))} | {j[1] or 'accelforge'}")]
        with ProcessPoolExecutor(processes) as pool:
            out = dict(pool.map(_by_engine, jobs, chunksize=1))
        path = Path(os.environ.get("WHAT_VLSR_ADDS_OUT") or HERE / "engine.json")
        out = {**(json.loads(path.read_text()) if path.exists() else {}), **out}
        path.write_text(json.dumps(out, separators=(",", ":")).replace('},"', '},\n"') + "\n")
    else:
        import score_sheet
        score_sheet.main(*sys.argv[2:])


if __name__ == "__main__":
    main()
