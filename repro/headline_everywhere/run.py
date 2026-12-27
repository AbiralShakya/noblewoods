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

import fcntl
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


# ---- the engine ---------------------------------------------------------------------------------------------------------------------------------------------

HELD = HERE / "results.json"


def held():
    return json.loads(HELD.read_text()) if HELD.exists() else {}


def side(r):
    """What the page needs of one answer of the engine."""
    parts = {k: v[0] for k, v in r.raw["priced"]["energy"].items()}
    ms = {}
    for o in r.operations:
        kind = ms.setdefault(o["layer"], [0.0, 0.0])
        kind[0] += 1e3 * o["time_s"]
        kind[1] += o["flops"] / 2 if o["layer"] in ("dense", "experts", "attention", "mixing") else 0.0
    return {"tokens": r.raw["tokens"], "s": r.step_s, "j": r.raw["energy_j"], "idle_w": r.raw["idle_w"], "mm2": r.used_mm2, "parts_j": parts, "ms": ms, "mapper_note": r.raw["mappers"]}


def priced(job):
    """Both chips by the engine, and vlsr compare's verdicts on the three numbers."""
    import numpy as np
    from vlsr.compare import judge
    from vlsr.study import StudyError, run_all
    name, asked = job
    try:
        a, b = run_all(pair(**asked), workers=1)
    except StudyError as error:
        return name, {"asked": asked, "refused": str(error).splitlines()[0][:300]}
    sides = [{**r.raw["priced"], "name": n, "table": np.array(r.raw["priced"]["table"]), "count": np.array(r.raw["priced"]["count"])} for n, r in (("32", a), ("64", b))]
    found = judge(*sides)
    verdict = {k: {f"{x['side']:.2f}": [None if x["share_of_draws"] is None else math.floor(100 * x["share_of_draws"] + 1e-9), x["needs_gap"]] for x in found[k]["sizes"]} | {"ratio": found[k]["b_over_a"]}
               for k in ("speed", "energy", "energy_same_traffic") if k in found}
    return name, {"asked": asked, "ratio": b.tokens_per_s / a.tokens_per_s, "32": side(a), "64": side(b), "verdict": verdict}


def shared(job):
    """One chip's own share of the model (vlsr.split_step, what ``vlsr rack --formats chip`` runs), both chips, without the network. A study divides the one-chip step evenly, so it cannot see this."""
    import tempfile
    import yaml
    from vlsr import knobs, split_step
    from workloads.hf import load_config
    name, asked = job
    model, way, chips, users = (asked[k] for k in ("model", "way", "chips", "users"))
    config, out = str(ROOT / "data/models" / model / "config.json"), {"asked": asked}
    try:
        for s, ports in zip(pair(model), ("32", "64")):
            with tempfile.TemporaryDirectory() as tmp:
                chip = Path(tmp) / "chip.yaml"
                chip.write_text(yaml.safe_dump(knobs.plain(s.chip), sort_keys=False))
                edit = split_step.StepEdit(parallelism=split_step.layout(load_config(config), way, chips, 1, 1), stage=None)
                r = split_step.priced_report(config, str(chip), phase="decode", batch=users, context=4096, edit=edit)
            by = sorted(r["summary"]["time_bound_by_row_s"].items(), key=lambda x: -x[1])
            out[ports] = {"s": r["summary"]["step_time_s"], "j": r["summary"]["step_energy_j"], "waits": {k: v / r["summary"]["step_time_s"] for k, v in by[:4]}}
    except ValueError as error:
        return name, {"asked": asked, "refused": str(error)[:300]}
    return name, {**out, "ratio": out["32"]["s"] / out["64"]["s"]}


def go(jobs, work):
    """Runs what is not held yet, and writes after each."""
    todo = [(n, a) for n, a in jobs if n not in held()]
    print(len(jobs), "asked,", len(todo), "to run", flush=True)
    with ProcessPoolExecutor(JOBS) as pool:
        for name, found in pool.map(work, todo):
            with open(HERE / ".lock", "w") as lock:              # two commands may run beside each other
                fcntl.flock(lock, fcntl.LOCK_EX)
                HELD.write_text(json.dumps({**held(), name: found}, indent=0, sort_keys=True) + "\n")
            print(name, f"{found['ratio']:.3f}" if "ratio" in found else found["refused"][:140], flush=True)


def standing(job):
    """What the chip draws when it waits with nothing to do. ``idle_w`` of a study is the mean leakage DURING the step, so it falls with every pause in which the engine switches the arrays off,
    and it charges a chip that waits as if its arrays stayed on. Here: all leakage, standby and refresh, and the same with the arrays switched off as the engine does in a pause."""
    import tempfile
    from vlsr import export
    from vlsr.study import _files, _installed
    name, asked = job
    out = {"asked": asked, "ratio": 1.0}
    for s, ports in zip(pair(**asked), ("32", "64")):
        with tempfile.TemporaryDirectory() as tmp, _installed(s) as machines:
            chip, model = _files(s, Path(tmp))
            _, found = export.capture(model, chip, phase="decode", batch=s.users, context=s.context)
        modes = found["report"]["options"]["array_clock_gating"]["power_modes"]
        arrays = next(u.leakage_w for u in machines[-1].compute if u.name == "mxu")
        out[ports] = {"all_on_w": modes["static_old_j"] / modes["span_s"], "arrays_w": arrays, "off_share_of_step": modes["power_gated_s"] / modes["span_s"]}
    return name, out


def point(model, users=16, context=4096, work="generate", **more):
    return " | ".join([model, work, f"{users} users", f"{context} tokens", *(f"{k} {v}" for k, v in more.items())]), dict(model=model, users=users, context=context, work=work, **more)


def energy():
    go([point(m, u) for m in MODELS for u in (16, 1, 64)], priced)
    go([(f"{m} | waiting", dict(model=m)) for m in MODELS], standing)


def work():
    go([point(m, 1, 4096, w) for w in ("prompt", "forward", "backward") for m in MODELS] + [point("qwen3_8b", 1, 4096, "train")] + [point("qwen3_8b", 1, 4096, w, mapper="analytic") for w in ("prompt", "forward", "backward")], priced)


def scale():
    ways = [(m, "tp", n, 16) for m in MODELS for n in (8, 2, 16)] + [("qwen4_35b_a3b", "ep", n, 16) for n in (8, 64, 16)] + [(m, "tp", 64, 16) for m in ("qwen3_8b", "muse_glimmer_30b")] + [("qwen3_8b", "tp", 8, 128)]
    go([(f"{m} | {way} {n} | {u} users", dict(model=m, way=way, chips=n, users=u)) for m, way, n, u in ways], shared)


def map_(models):
    said = json.loads((HERE / "predictions.json").read_text())["map"]
    go([point(m, u, c) for m in models or MODELS for c in (4096, 16384, 1024, 32768, 65536) for u in (4, 5, 8, 6, 16, 1, 2, 32, 64, 128) if said[m][f"{u},{c}"].get("fits")], priced)


if __name__ == "__main__":
    what, *more = sys.argv[1:] or ["tables"]
    if what == "map":
        map_(more)
    else:
        {"predict": predict, "energy": energy, "work": work, "scale": scale}[what]()
