"""Run the stored sweeps and anchors of the first answer again (tests/data/firstanswer), after an engine default has changed what they hold.

    python repro/firstanswer_sweep.py --workers 8            # the spec as written needs HotSpot (VLSR_HOTSPOT): about 10 minutes a cell
    python repro/firstanswer_sweep.py --only accelforge analytic

Three sweeps of examples/chips/nw45_final.yaml with Qwen4-35B-A3B, 20 cells each: as written, and with each contraction mapper at a fixed 25 C. Every cell is simulated; a grid filled from
five anchors is then checked against them by tests/test_firstanswer_e2e.py."""
import argparse
import json
import os
import subprocess
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "firstanswer"
os.environ["VLSR_CACHE"] = str(DATA / "anchor_cache")
CHIP, MODEL = ROOT / "examples" / "chips" / "nw45_final.yaml", ROOT / "examples" / "chips" / "qwen4_35b_a3b_config.json"


def chip_of(name):
    from vlsr.chipspec import compile_chip, load_spec
    if name == "written":
        return compile_chip(CHIP)
    stored, spec = json.loads((DATA / f"nw45_stored_sweep.{name}.json").read_text()), load_spec(CHIP)
    spec["options"] = {**(spec.get("options") or {}), "mapper": name}
    if stored.get("spec_thermal"):
        spec["thermal"] = stored["spec_thermal"]
    return compile_chip(spec)


def cell(job):
    name, batch, context = job
    warnings.simplefilter("ignore")
    from vlsr import firstanswer
    from vlsr.chipspec import cache
    chip = chip_of(name)
    anchor = (batch, context) in firstanswer.DEFAULT_ANCHORS
    row = chip.evaluate(str(MODEL), batch, context, keep_ops=True) if anchor else chip.evaluate(str(MODEL), batch, context)
    if anchor:
        cache.save(cache.path(firstanswer.anchor_key(chip), str(MODEL), "decode", batch, context), row)
    fine = bool(row.get("feasible"))
    return job, {"batch": batch, "context": context, "feasible": fine, "tokens_per_s": row["tokens_per_s"] if fine else 0,
                 "energy_j_per_token": row["energy_j_per_token"] if fine else 0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", nargs="*", default=["written", "accelforge", "analytic"])
    a = p.parse_args()
    files = {n: DATA / ("nw45_stored_sweep.json" if n == "written" else f"nw45_stored_sweep.{n}.json") for n in a.only}
    stored = {n: json.loads(f.read_text()) for n, f in files.items()}
    jobs = [(n, c["batch"], c["context"]) for n in a.only for c in stored[n]["cells"]]
    found = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for job, row in pool.map(cell, jobs):
            found[job] = row
            print(job, row["tokens_per_s"], row["energy_j_per_token"], flush=True)
    from vlsr import engine_behaviour, firstanswer
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for name, file in files.items():
        chip, sweep = chip_of(name), stored[name]
        sweep["cells"] = [found[(name, c["batch"], c["context"])] for c in sweep["cells"]]
        sweep.update(source=f"repro/firstanswer_sweep.py, exact simulator at each cell on examples/chips/nw45_final.yaml (spec {chip.hash}), Qwen4-35B-A3B decode, engine {commit}, run {date.today():%b %d %Y}",
                     engine_behaviour=engine_behaviour.ENGINE_BEHAVIOUR, cache_tag=engine_behaviour.tag())
        file.write_text(json.dumps(sweep, indent=1) + "\n")
        firstanswer.grid(chip, str(MODEL), run_missing=True, log=print)          # the residency checks beside the anchors


if __name__ == "__main__":
    main()
