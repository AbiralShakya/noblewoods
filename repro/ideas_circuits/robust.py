"""Do the ideas survive our own errors, a hot die and a faster chip? And what a smaller cell does when the die follows it.

    python repro/ideas_circuits/robust.py errors|hot|fast|die OUT.json          errors takes about 8 minutes on 4 cores, the others 1
"""
import json
import sys
import time
from pathlib import Path

from vlsr.ideas.circuits import _spec, ceiling, installed, robust, swap
from vlsr.ideas.library import circuits_cells as cells, circuits_links as links

CHIP = "nw45_vlsr_realistic"

if __name__ == "__main__":
    what, out, start = sys.argv[1], sys.argv[2], time.time()
    spec = _spec(CHIP)
    if what == "errors":
        rows = [robust(idea, model, CHIP, phase=phase, batch=batch) for model, phase, batch in (("qwen3_0p6b", "decode", 16),)
                for idea in (cells.shared_clock_flip_flops(), links.charge_recycling(2))]
        for r in rows:
            print(f"{r['idea']:48s}" + "; ".join(f"{k} x{r[k]['ratio']:.3f} ({r[k]['low']:.3f} to {r[k]['high']:.3f}, most from {r[k]['most_from']})" for k in ("speed", "energy")), flush=True)
    elif what == "die":
        from vlsr.ideas.circuits import _resolved, compiled, runs
        from vlsr.ideas.library.circuits_links import low_swing_pair
        cell = installed(CHIP)["mac:bf16"].scaled("BF16 cell, area and leakage x 0.8", source="a what-if", area_um2=0.8, leakage_w=0.8)
        chips = {"as it is": spec, "smaller cell, same die": swap(spec, "mac:bf16", cell), "smaller cell, die follows": swap(spec, "mac:bf16", cell, die="fit")}
        chips["smaller cell, die follows, low-swing pairs"] = low_swing_pair(4).chip(chips["smaller cell, die follows"])
        steps = [("qwen3_0p6b", "decode", 16), ("qwen3_8b", "decode", 16), ("qwen3_0p6b", "train_bwd", 1)]
        seen = runs([(_resolved(m, CHIP)[0], c, None, dict(phase=p, batch=b, context=4096)) for m, p, b in steps for c in chips.values()])
        rows = []
        for j, (name, c) in enumerate(chips.items()):
            record = compiled(c)
            row = {"chip": name, "die_mm2": 840 + record["area_added_mm2"] * (record["die"] == "fit"), "bus_lanes": record["blocks"]["bus"]["copies"], "bus_mm": record["blocks"]["bus"]["length_mm"]}
            for i, (m, p, _) in enumerate(steps):
                a, z = seen[i * len(chips)][0], seen[i * len(chips) + j][0]
                row[f"{m} {p}"] = [z["tokens_per_s"] / a["tokens_per_s"], z["j_per_token"] / a["j_per_token"]]
            rows.append(row)
            print("; ".join(f"{k}: {v}" if isinstance(v, str) else f"{k} x{v[0]:.3f} x{v[1]:.3f}" if isinstance(v, list) else f"{k} {v:.4g}" for k, v in row.items()), flush=True)
    else:
        if what == "hot":
            spec["thermal"] = {"mode": "fixed", "junction_c": 85}
        else:                                                              # both arrays and the lanes at the bus's clock: twice as fast
            have = installed(CHIP)
            for block in ("mac:int8", "mac:bf16", "lane"):
                spec = swap(spec, block, have[block].scaled(f"{block}, period x 0.48", source="a what-if", period_ns=0.48))
        rows = ceiling("qwen3_0p6b", spec, phase="decode", batch=16)
        for r in rows:
            print(f"{r['block']:10s}{r['limit']:18s}" + (f"speed x{r['speed']:.3f}  energy x{r['energy']:.3f}" if r["speed"] else f"refused: {r['refused'][:90]}"), flush=True)
    print(f"{time.time() - start:.0f} s")
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")
