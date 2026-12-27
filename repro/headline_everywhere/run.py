"""The pair of docs/results/fair_baseline.md in every kind of work: docs/results/headline_everywhere.md says what came of it.

    python repro/headline_everywhere/run.py predict            # the equations, 30 seconds -> predictions.json, written before the runs
    python repro/headline_everywhere/run.py energy             # one chip, 1, 16 and 64 users, both energies
    python repro/headline_everywhere/run.py work               # a prompt, a forward and a backward pass, a whole training step
    python repro/headline_everywhere/run.py scale              # 1 to 64 chips: each chip's own share by the engine, the network estimated
    python repro/headline_everywhere/run.py map [MODEL ...]    # users by context
    python repro/headline_everywhere/run.py                    # the tables, and the figure (headline_everywhere.svg)

Two chips that differ in the ports of their partial sums and in nothing else. Simulations by this repository's engine; nobody has built them.
Every run resumes: results.json holds what was run. JOBS processes at once, 2 unless told."""
from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
JOBS = int(os.environ.get("JOBS", 2))
MODELS = {"qwen3_8b": "Qwen3-8B", "muse_glimmer_30b": "Muse Glimmer 30B", "qwen4_35b_a3b": "Qwen4-35B-A3B"}
PLAIN = {"arrays": 11, "array.ports": 32, "local_sram.size": "2816KiB", "shared_sram.size": "2MiB"}
USERS, CONTEXTS = (1, 2, 4, 5, 6, 8, 16, 32, 64, 128), (1024, 4096, 16384, 65536)
PAYS = 1.05
CHIPS = (1, 2, 4, 8, 16, 32, 64)
# Routed slices of 8 columns, one port (A) and two (C), the same width and the same margin of repair, with every glitch counted: docs/results/array_layout.md, "C through the common flow".
# pJ a multiply-add at 16 and at 2 vectors a tile, pJ a clock at rest, share of the multipliers in use at 16 and at 2 vectors.
SLICE = {32: dict(at16=3.10, at2=4.78, rest=177.0, used=(0.5, 0.25)), 64: dict(at16=2.79, at2=4.90, rest=184.0, used=(1.0, 0.25))}


def pair(model, users=16, context=4096, work="generate", mapper=None, layers=None):
    """(32 ports an array, 64 ports)."""
    import vlsr
    s = vlsr.study("nw45_vlsr_realistic", model, users=users, context=context, work=work).change(chip=PLAIN, model={"layers": layers} if layers else None)
    if mapper:
        s = s.replace("mapper", mapper)
    return s, s.change(chip={"array.ports": 64})


# ---- before the runs: equations only ------------------------------------------------------------------------------------------------------------------------

def estimated(model, phase, users, context, **split):
    """Both chips by the whole-step equation of vlsr/estimate.py. None where the memory is too small."""
    from vlsr import estimate, knobs
    try:
        a, b = (estimate.estimate(knobs.plain(s.chip), model, phase, users, context, **split) for s in pair(model))
    except ValueError as error:
        return {"refused": str(error)[:160]}
    nets = {k: v["seconds"] for k, v in a["networks"].items()}
    return {"ratio": a["chip_s"] / b["chip_s"], "ms": [1e3 * a["chip_s"], 1e3 * b["chip_s"]], "fits": a["memory"]["fits"], "network_ms": {k: 1e3 * v for k, v in nets.items()}}


def split_of(way, chips):
    return {} if chips == 1 else {"split": way, "chips": chips}


def predict():
    contexts = sorted({*CONTEXTS, 2048, 8192, 12288, 24576, 32768, 49152})
    users = sorted({*USERS, 3, 7, 10, 12, 24, 48, 96})
    out = {"map": {m: {f"{u},{c}": estimated(m, "decode", u, c) for u in users for c in contexts} for m in MODELS},
           "work": {m: {w: estimated(m, w, 1, 4096) for w in ("prompt", "train_fwd", "train_bwd")} for m in MODELS},
           "scale": {m: {f"{way} {n}": estimated(m, "decode", 16 * n if way == "tp, 16 users a chip" else 16, 4096, **split_of(way[:2], n)) for way in ("tp", "tp, 16 users a chip", "ep") for n in CHIPS} for m in MODELS}}
    (HERE / "predictions.json").write_text(json.dumps(out, indent=0) + "\n")
    for m in MODELS:
        print(m, {w: round(v.get("ratio", 0), 2) for w, v in out["work"][m].items()})
        for c in contexts:
            print(f"{c:7,}", " ".join(f"{u}:{v['ratio']:.2f}" if (v := out["map"][m][f"{u},{c}"]).get("fits") else f"{u}:-" for u in users))
        for k, v in out["scale"][m].items():
            if "ratio" in v:
                nets = v["network_ms"]
                print(f"  {k}: chip {v['ratio']:.2f}", *(f"{n} {(v['ms'][0] + t) / (v['ms'][1] + t):.2f}" for n, t in nets.items()))


if __name__ == "__main__":
    if sys.argv[1:] == ["predict"]:
        predict()
