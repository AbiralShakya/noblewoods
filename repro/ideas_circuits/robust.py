"""Do the ideas survive our own errors, a hot die and a faster chip?

    python repro/ideas_circuits/robust.py errors|hot|fast OUT.json          errors takes about 8 minutes on 4 cores, the others 1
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
