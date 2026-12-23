"""Circuit ideas followed into one step of a model, and the ceiling of every block. One model and phase a run, so several can run side by side.

    python repro/ideas_circuits/steps.py MODEL PHASE BATCH OUT.json [ideas | ceilings | both] [CONTEXT]        1 to 4 minutes on 4 cores
"""
import copy
import json
import sys
import time
from pathlib import Path

from vlsr.ideas import Idea
from vlsr.ideas.circuits import _resolved, _spec, ceiling, clock, compiled, installed, runs, swap
from vlsr.ideas.library import circuits_cells as cells, circuits_links as links, circuits_supplies as supplies

CHIP = "nw45_vlsr_realistic"


def scaled(block, name, **factors):
    return Idea(name, chip=lambda spec: swap(spec, block, installed(spec)[block].scaled(name, source="a what-if, not a circuit", **factors)))


IDEAS = [
    scaled("mac:bf16", "E1 BF16 cell, energy x 0.7", energy_pj=0.7),
    scaled("mac:bf16", "E2 BF16 cell, delay x 0.8", period_ns=0.8),
    cells.shared_clock_flip_flops(),
    cells.measured_multiply_add(),
    links.low_swing_pair(2),
    links.low_swing_pair(4),
    links.charge_recycling(2),
    links.charge_recycling(4),
    links.measured_interface("intel4"),
    links.measured_interface("soi32"),
    links.measured_interface("soi45"),
    supplies.no_faster_than_needed("mac:int8", "lane"),
]


def main(model, phase, batch, out, what="both", context=4096):
    start, point = time.time(), dict(phase=phase, batch=int(batch), context=int(context))
    path, spec = _resolved(model, CHIP)[0], _spec(CHIP)
    result = {"model": model, "chip": CHIP, **point}
    if what in ("ideas", "both"):
        edited = [spec] + [idea.chip(copy.deepcopy(spec)) for idea in IDEAS]
        seen = runs([(path, chip, None, point) for chip in edited])
        base = seen[0][0]
        result["base"] = {k: base[k] for k in ("step_time_s", "step_energy_j", "tokens_per_s", "j_per_token")}
        result["ideas"] = []
        for idea, chip, (row, why) in zip([Idea("as it is"), *IDEAS], edited, seen):
            r = {"idea": idea.name, "clock": str(clock(chip)), "refused": why}
            if row:
                r.update(speed=row["tokens_per_s"] / base["tokens_per_s"], energy=row["j_per_token"] / base["j_per_token"])
            result["ideas"].append(r)
            print(f"{idea.name:52s}" + (f"speed x{r['speed']:.3f}  energy x{r['energy']:.3f}" if row else f"refused: {why[:90]}"), flush=True)
    if what in ("ceilings", "both"):
        result["ceilings"] = ceiling(model, CHIP, **point)
        for r in result["ceilings"]:
            print(f"{r['block']:10s}{r['limit']:18s}" + (f"speed x{r['speed']:.3f}  energy x{r['energy']:.3f}" if r["speed"] else f"refused: {r['refused'][:90]}"), flush=True)
    print(f"{time.time() - start:.0f} s")
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
