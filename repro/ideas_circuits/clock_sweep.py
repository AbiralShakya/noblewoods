"""How much a faster chip is worth: every logic period (both arrays and the lanes) times a factor, at constant energy an operation, until something else is in the way: with our bus, and with low-swing pairs.

    python repro/ideas_circuits/clock_sweep.py OUT.json        about 3 minutes
"""
import json
import sys
from pathlib import Path

from vlsr.ideas.circuits import _resolved, _spec, clock, installed, runs, swap
from vlsr.ideas.library.circuits_links import low_swing_pair

CHIP, FACTORS = "nw45_vlsr_realistic", (1.0, 0.8, 0.6, 0.48, 0.25)
STEPS = (("qwen3_0p6b", "decode", 16), ("qwen3_8b", "decode", 16), ("qwen3_8b", "train_fwd", 1), ("qwen3_0p6b", "train_bwd", 1))

if __name__ == "__main__":
    spec, have = _spec(CHIP), installed(CHIP)
    chips = []
    for f in FACTORS:
        chip = spec
        for block in ("mac:int8", "mac:bf16", "lane"):
            chip = swap(chip, block, have[block].scaled(f"{block}, period x {f:g}", source="a what-if, not a circuit", period_ns=f))
        chips.append(chip)
    chips += [low_swing_pair(4).chip(chip) for chip in chips]
    clocks = [clock(c) for c in chips]
    jobs = [(_resolved(m, CHIP)[0], chip, None, dict(phase=p, batch=b, context=4096)) for m, p, b in STEPS for chip in chips]
    seen, out = runs(jobs), []
    print(f"{'ns':26s}" + "".join(f"{c.period_ns:9.2f}" for c in clocks) + "\n" + f"{'set by':26s}" + "".join(f"{c.set_by:>9s}" for c in clocks))
    for k, (m, p, b) in enumerate(STEPS):
        rows = [r[0] for r in seen[k * len(chips):(k + 1) * len(chips)]]
        out.append({"model": m, "phase": p, "batch": b, "period_ns": [c.period_ns for c in clocks], "set_by": [c.set_by for c in clocks], "speed": [r["tokens_per_s"] / rows[0]["tokens_per_s"] for r in rows],
                    "energy": [r["j_per_token"] / rows[0]["j_per_token"] for r in rows]})
        print(f"{m:12s}{p:14s}" + "".join(f"{x:9.2f}" for x in out[-1]["speed"]) + f"\n{'':12s}{'energy':14s}" + "".join(f"{x:9.2f}" for x in out[-1]["energy"]), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
