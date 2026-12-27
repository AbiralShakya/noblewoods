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
# EPILOGUE=fused: every product in one kernel with its activation function, as these runs first had it (results_fused.json). faster: in the faster of the two forms (vlsr/epilogue.py).
EPILOGUE = os.environ.get("EPILOGUE", "faster")
PLAIN = {"plan.epilogue": EPILOGUE, "arrays": 11, "array.ports": 32, "local_sram.size": "2816KiB", "shared_sram.size": "2MiB"}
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
        return {"refused": str(error).replace(f"{ROOT}/", "")[:160]}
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


ONCE = ("lm_head", "embed", "final", "loss", "cross_entropy", "sampl", "logit")                      # what a model does once and not in each layer


def side(r):
    """What the page needs of one answer of the engine."""
    parts = {k: v[0] for k, v in r.raw["priced"]["energy"].items()}
    ms = {}
    for o in r.operations:
        kind = ms.setdefault(o["layer"], [0.0, 0.0])
        kind[0] += 1e3 * o["time_s"]
        kind[1] += o["flops"] / 2 if o["layer"] in ("dense", "experts", "attention", "mixing") else 0.0
    return {"tokens": r.raw["tokens"], "s": r.step_s, "j": r.raw["energy_j"], "idle_w": r.raw["idle_w"], "mm2": r.used_mm2, "parts_j": parts, "ms": ms, "mapper_note": r.raw["mappers"],
            "once_s": sum(o["time_s"] for o in r.operations if o["name"].startswith(ONCE)), "analytic_s": sum(o["time_s"] for o in r.operations if o["mapper"] == "analytic")}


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


def slice_line(ports):
    """(a, b): with every glitch, a multiply-add of the slice takes a + b / vectors pJ, through its two measured points (as repro/the_chip/layout_energy.py does)."""
    s = SLICE[ports]
    b = (s["at2"] - s["at16"]) / (1 / 2 - 1 / 16)
    return s["at16"] - b / 16, b


def standing(job):
    """What a study does not keep. (1) What the chip draws when it waits with nothing to do. ``idle_w`` is the mean leakage DURING the step, so it falls with every pause in which the engine switches
    the arrays off, and it charges a chip that waits as if its arrays stayed on. Here: all leakage, standby and refresh, and the arrays' share of it, which the engine switches off in a pause.
    (2) The joules of the INT8 products, multipliers, weights and the arrays' clock, by the engine, and by the routed slices: 88 of 8 columns make eleven arrays.
    A feed-forward product fused with its activation function is marked bf16/int8 and is an INT8 product: repro/the_chip/layout_energy.py leaves it out."""
    import tempfile
    from vlsr import export
    from vlsr.study import _files, _installed
    name, asked = job
    out = {"asked": asked, "ratio": 1.0}
    for s, ports in zip(pair(**asked), ("32", "64")):
        with tempfile.TemporaryDirectory() as tmp, _installed(s) as machines:
            chip, model = _files(s, Path(tmp))
            _, found = export.capture(model, chip, phase="decode", batch=s.users, context=s.context)
        r, hw = found["report"], machines[-1]
        modes, unit = r["options"]["array_clock_gating"]["power_modes"], next(u for u in hw.compute if u.name == "mxu")
        hz, clock_j = unit.freq_ghz * 1e9, hw.meta["compute_powered_idle_w"]["mxu"] / (unit.freq_ghz * 1e9)
        engine, slices, macs_ = 0.0, 0.0, 0.0
        each, tile = slice_line(int(ports))
        for o in r["ops"]:
            busy = o["terms_s"].get("compute:mxu", 0.0)
            if "int8" not in o["compute_fmt"] or not o["mapper"] or not busy:
                continue
            macs, expert, read = o["flops"] / 2, ".experts." in o["name"], (o["bytes_by_link"].get("hbm_attachment") or {}).get("read_bytes", 0)
            vectors = max(1.0, macs / read) if expert and read else s.users
            engine += 1e-12 * macs * (unit.energy_pj_per_mac["int8"] + unit.stationary_write_energy_pj["int8"] / vectors) + clock_j * busy * hz
            slices += 1e-12 * (macs * (each + tile / vectors) + SLICE[int(ports)]["rest"] * 88 * (max(0.0, o["time_s"] - busy) * hz if expert else 0.0))
            macs_ += macs
        out[ports] = {"all_on_w": modes["static_old_j"] / modes["span_s"], "arrays_w": unit.leakage_w, "off_share_of_step": modes["power_gated_s"] / modes["span_s"], "engine_int8_j": engine, "slices_int8_j": slices, "int8_macs": macs_}
    return name, out


def point(model, users=16, context=4096, work="generate", **more):
    return " | ".join([model, work, f"{users} users", f"{context} tokens", *(f"{k} {v}" for k, v in sorted(more.items()))]), dict(model=model, users=users, context=context, work=work, **more)


def energy():
    go([point(m, u) for m in MODELS for u in (16, 1, 64)], priced)
    go([(f"{m} | waiting | {u} users", dict(model=m, users=u)) for m in MODELS for u in (16, 1, 64)], standing)


DEPTH = 4                                                       # one group of layers of each model: every kind it has, in the checkpoint's mix


def work():
    """Prompts and training passes of the first DEPTH layers. A whole pass takes the engine a quarter of an hour, and layers of a kind take the same time: the table
    repeats them to the model's depth and takes the output head once. The one prompt that was also run whole has the same ratio to three digits."""
    ways = [("prompt", None), ("forward", None), ("backward", None), ("train", None), ("forward", "analytic"), ("backward", "analytic")]
    go([point(m, 1, 4096, w, **({"mapper": k} if k else {}), layers=DEPTH) for w, k in ways for m in MODELS], priced)


def scale():
    ways = [(m, "tp", n, 16) for m in MODELS for n in (8, 2, 16)] + [("qwen4_35b_a3b", "ep", n, 16) for n in (8, 64, 16)] + [(m, "tp", 64, 16) for m in ("qwen3_8b", "muse_glimmer_30b")] + [("qwen3_8b", "tp", 8, 128)]
    go([(f"{m} | {way} {n} | {u} users", dict(model=m, way=way, chips=n, users=u)) for m, way, n, u in ways], shared)


def map_(models):
    """The corners first, then closer to the line the equation draws; the rest of the grid where there is time (USERS by CONTEXTS)."""
    said = json.loads((HERE / "predictions.json").read_text())["map"]
    first = [(u, c) for c in (16384, 32768, 65536, 1024) for u in (5, 8, 3, 64)] + [(u, 4096) for u in (3, 2, 8, 5)] + [(u, c) for c in (16384, 32768, 65536, 1024) for u in (16, 4, 1)] + [(4, 4096), (128, 1024), (128, 4096), (32, 16384)]
    go([point(m, u, c) for u, c in first for m in models or MODELS if said[m][f"{u},{c}"].get("fits")], priced)


# ---- the page's tables and its figure -----------------------------------------------------------------------------------------------------------------------

PAGE = ROOT / "docs/results/headline_everywhere.md"
SVG = ROOT / "docs/results/headline_everywhere.svg"
KEEPS = ("1.04", "1.10", "1.22")


def kept_of(v, key):
    return ", ".join("-" if v["verdict"][key][s][0] is None else str(v["verdict"][key][s][0]) for s in KEEPS)


def both_energies(r, m, u):
    """Millijoules a token, 32 and 64 ports, by four accounts. Same traffic: both make their tokens at the slower one's pace."""
    v, w = r[point(m, u)[0]], r[f"{m} | waiting | {u} users"]
    a, b = v["32"], v["64"]
    pace, out = max(a["s"], b["s"]), {}
    off = {p: w[p]["all_on_w"] - w[p]["arrays_w"] for p in ("32", "64")}
    swap = {p: w[p]["slices_int8_j"] - w[p]["engine_int8_j"] for p in ("32", "64")}
    for name, of in (("busy", lambda x, p: x["j"]), ("idle_w", lambda x, p: x["j"] + x["idle_w"] * (pace - x["s"])), ("off", lambda x, p: x["j"] + off[p] * (pace - x["s"])),
                     ("slices, busy", lambda x, p: x["j"] + swap[p]), ("slices, off", lambda x, p: x["j"] + swap[p] + off[p] * (pace - x["s"]))):
        out[name] = [1e3 * of(x, p) / x["tokens"] for x, p in ((a, "32"), (b, "64"))]
    return out


def table_energy(r):
    out = ["| | Users | Speed | mJ a token, never idle | Same traffic, arrays off while it waits | The same, INT8 products as the slices were laid out | Same traffic, as `against` printed it |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m, name in MODELS.items():
        for u in (1, 16, 64):
            e = both_energies(r, m, u)
            said = lambda k: f"{e[k][0]:,.1f}, {e[k][1]:,.1f}: {e[k][1] / e[k][0]:.3f}"
            out.append(f"| {name if u == 1 else ''} | {u} | {r[point(m, u)[0]]['ratio']:.2f} | {said('busy')} | {said('off')} | {said('slices, off')} | {e['idle_w'][1] / e['idle_w'][0]:.3f} |")
    return out


LAYERS = {"qwen3_8b": 36, "muse_glimmer_30b": 52, "qwen4_35b_a3b": 40}


def table_work(r):
    said = json.loads((HERE / "predictions.json").read_text())["work"]
    out = ["| | Work | Equation | Engine, AccelForge where it has a plan: s, 32 and 64 ports | Times as fast | Of the 32-port chip's time, planned by the analytic mapper | Analytic mapper for all | Energy, never idle, four layers |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    deep = lambda m, x: x["once_s"] + (x["s"] - x["once_s"]) * LAYERS[m] / DEPTH
    for m, name in MODELS.items():
        for w, eq in (("prompt", "prompt"), ("forward", "train_fwd"), ("backward", "train_bwd"), ("train", None)):
            v, other = (r.get(point(m, 1, 4096, w, **more, layers=DEPTH)[0]) for more in ({}, {"mapper": "analytic"}))
            label = f"| {name if w == 'prompt' else ''} | {'forward, backward, optimizer' if w == 'train' else w} | {format(said[m][eq]['ratio'], '.2f') if eq else '-'} |"
            if not v or "refused" in v:
                out.append(f"{label} does not fit | | | | |")
                continue
            a, b = v["32"], v["64"]
            out.append(f"{label} {deep(m, a):.2f}, {deep(m, b):.2f} | **{deep(m, a) / deep(m, b):.2f}** | {100 * a['analytic_s'] / a['s']:.0f}% | {format(deep(m, other['32']) / deep(m, other['64']), '.2f') if other and 'ratio' in other else '-'} | {v['verdict']['energy']['ratio']:.2f} |")
    return out


WAITS = {"compute:mxu": "multipliers", "compute:vpu": "lanes", "memory:local": "sum ports", "memory:sram": "shared SRAM", "link:logic_controller_to_bank": "bus"}


def table_scale(r):
    said = json.loads((HERE / "predictions.json").read_text())["scale"]
    out = ["| | Chips | Equation | One chip's share, ms: 32 ports, 64 | Chips alone | With the A100 fit | With GB200's published times | 32 ports wait for | 64 ports wait for |", "|---|---|---:|---:|---:|---:|---:|---|---|"]
    order = [(m, way, n, u) for m in MODELS for way, u in (("tp", 16), ("ep", 16), ("tp", 128)) for n in (1, 2, 8, 16, 64)]
    for m, way, n, u in order:
        if n == 1:
            if (way, u) != ("tp", 16):
                continue
            v = r[point(m, 16)[0]]
            out.append(f"| {MODELS[m]} | 1 | {said[m]['tp 1']['ratio']:.2f} | {1e3 * v['32']['s']:.1f}, {1e3 * v['64']['s']:.1f} | **{v['ratio']:.2f}** | | | | |")
            continue
        v = r.get(f"{m} | {way} {n} | {u} users")
        if not v:
            continue
        eq = said[m][f"{way} {n}" if u == 16 else f"tp, 16 users a chip {n}"]
        a, b = 1e3 * v["32"]["s"], 1e3 * v["64"]["s"]
        with_ = lambda k: f"{(a + eq['network_ms'][k]) / (b + eq['network_ms'][k]):.2f} ({eq['network_ms'][k]:.1f} ms)"
        waits = lambda x: ", ".join(f"{WAITS.get(k, WAITS.get(f"memory:{k}", WAITS.get(f"link:{k}", k)))} {100 * q:.0f}%" for k, q in sorted(x["waits"].items(), key=lambda kv: -kv[1])[:2])
        out.append(f"| | {n}, {'tensors cut' if way == 'tp' else 'experts dealt out'}{', 16 users a chip' if u != 16 else ''} | {eq['ratio']:.2f} | {a:.1f}, {b:.1f} | **{v['ratio']:.2f}** | {with_('a100_ring')} | {with_('gb200_ring')} | {waits(v['32'])} | {waits(v['64'])} |")
    return out


def points_of(r, m):
    return {(v["asked"]["users"], v["asked"]["context"]): v for v in r.values() if v["asked"].get("work") == "generate" and v["asked"]["model"] == m and not v["asked"].get("mapper") and "ratio" in v}


# The second prediction, fitted to the first 38 points: 5% from so many users on, or from so many cached tokens over all users. Qwen4-35B-A3B reads selected tokens only, and keeps the first equation.
DENSE, CACHED = 6, {"qwen3_8b": 10_000, "muse_glimmer_30b": 50_000}


def table_map(r):
    said, out, right, all_ = json.loads((HERE / "predictions.json").read_text())["map"], [], 0, 0
    seen = {m: points_of(r, m) for m in MODELS}
    users = sorted({u for p in seen.values() for u, _ in p})
    out += ["| Engine, then the equation | Context | " + " | ".join(f"{u}" for u in users) + " |", "|---|---:|" + "---:|" * len(users)]
    missed = []
    for m, name in MODELS.items():
        for i, c in enumerate(sorted({c for _, c in seen[m]})):
            row = []
            for u in users:
                eq, v = said[m].get(f"{u},{c}", {}), seen[m].get((u, c))
                if v:
                    same = (v["ratio"] >= PAYS) == (eq["ratio"] >= PAYS)
                    all_, right = all_ + 1, right + same
                    if not same:
                        missed.append(f"{name}, {u} users, {c:,}: {v['ratio']:.3f} against {eq['ratio']:.3f}")
                    row.append(f"{v['ratio']:.2f}, {eq['ratio']:.2f}" + ("" if same else " (!)"))
                else:
                    row.append("" if eq.get("fits") else "no room")
            out.append(f"| {name if not i else ''} | {c:,} | " + " | ".join(row) + " |")
    rule = [(v["ratio"] >= PAYS) == (u >= DENSE or u * c >= CACHED[m]) for m in CACHED for (u, c), v in seen[m].items()]
    print("missed by the first equation:", *missed, sep="\n  ")
    return out + ["", f"The first equation is on the right side of 5% at {right} of {all_} points (! marks the others). The second rule, on the two models it is for, at {sum(rule)} of {len(rule)}."]


def table_verdict(r):
    out = ["| 64 ports over 32 | Users | Speed | kept | Energy, never idle | kept | Energy, same traffic | kept |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, name in MODELS.items():
        for u in (1, 16, 64):
            v = r[point(m, u)[0]]
            out.append(f"| {name if u == 1 else ''} | {u} | {v['ratio']:.3f} | {kept_of(v, 'speed')} | {v['verdict']['energy']['ratio']:.3f} | {kept_of(v, 'energy')} | {v['verdict']['energy_same_traffic']['ratio']:.3f} | {kept_of(v, 'energy_same_traffic')} |")
    return out


def edge(said, m, contexts):
    """[(context, users at which the equation crosses 5%)], between whole numbers of users along a straight line."""
    out = []
    for c in contexts:
        row = sorted((int(k.split(",")[0]), v["ratio"]) for k, v in said[m].items() if k.endswith(f",{c}") and v.get("fits"))
        out += [(c, u0 + (PAYS - r0) / (r1 - r0) * (u1 - u0)) for (u0, r0), (u1, r1) in zip(row, row[1:]) if r0 < PAYS <= r1][:1]
    return out


STEPS = ((1.05, "#ffffff", "under 1.05"), (1.2, "#dcd3eb", "1.05 to 1.2"), (1.5, "#a88fd0", "1.2 to 1.5"), (99, "#5b3799", "1.5 and more"))


def draw(r):
    said = json.loads((HERE / "predictions.json").read_text())["map"]
    W, PW, PH, TOP, LEFT, GAP = 1000, 270, 330, 92, 62, 32
    ink, soft, line = "#1f2328", "#59636e", "#d0d7de"
    out = []
    text = lambda x, y, s, size=12, fill=ink, anchor="middle", more="": out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" {more}>{s}</text>')
    contexts = sorted({int(k.split(",")[1]) for k in said["qwen3_8b"]})
    x_of = lambda x0, c: x0 + 14 + (PW - 54) * math.log(c / 1024) / math.log(64)
    y_of = lambda u: TOP + PH - 16 - (PH - 34) * math.log(u) / math.log(128)
    text(LEFT, 22, "Twice the partial-sum ports: how many times as fast, by users and context", 15, anchor="start", more='font-weight="600"')
    x = LEFT
    for i, (_, fill, name) in enumerate(STEPS):
        out.append(f'<circle cx="{x + 7}" cy="46" r="7" fill="{fill}" stroke="#6842a8" stroke-width="1.2"/>')
        text(x + 20, 50, name, 12, soft, "start")
        x += 102 if i else 96
    out.append(f'<path d="M{x + 6} 46h30" stroke="{ink}" stroke-width="2"/>')
    text(x + 42, 50, "1.05, first equation", 12, soft, "start")
    out.append(f'<path d="M{x + 168} 46h30" stroke="{ink}" stroke-width="1.6" stroke-dasharray="5 4"/>')
    text(x + 204, 50, "second, with attention", 12, soft, "start")
    out.append(f'<rect x="{x + 340}" y="39" width="22" height="14" fill="#eef1f4"/>')
    text(x + 368, 50, "no room", 12, soft, "start")
    for i, (m, name) in enumerate(MODELS.items()):
        x0 = LEFT + i * (PW + GAP)
        out.append(f'<rect x="{x0}" y="{TOP}" width="{PW}" height="{PH}" fill="#ffffff" stroke="{line}"/>')
        text(x0, TOP - 9, name, 13, anchor="start", more='font-weight="600"')
        full = []                                                   # the most users that fit, context by context
        for c in contexts:
            fit = [int(k.split(",")[0]) for k, v in said[m].items() if k.endswith(f",{c}") and v.get("fits")]
            full.append((c, max(fit, default=0)))
        for (c, most), nxt in zip(full, [*full[1:], None]):
            if most < 128:
                left = (x_of(x0, c) + x_of(x0, contexts[contexts.index(c) - 1])) / 2
                right = (x_of(x0, c) + x_of(x0, nxt[0])) / 2 if nxt else x0 + PW - 0.5
                bottom = TOP + PH - 0.5 if not most else y_of(most * 1.18)
                out.append(f'<rect x="{left:.1f}" y="{TOP + 0.5}" width="{right - left + 0.3:.1f}" height="{bottom - TOP - 0.5:.1f}" fill="#eef1f4"/>')
        for u in (1, 2, 4, 8, 16, 32, 64, 128):
            out.append(f'<path d="M{x0} {y_of(u):.1f}h{PW}" stroke="{line}" stroke-width="0.6"/>')
            if not i:
                text(x0 - 8, y_of(u) + 4, u, 11, soft, "end")
        for c in (1024, 4096, 16384, 65536):
            text(x_of(x0, c), TOP + PH + 17, f"{c:,}", 11, soft)
        line_ = edge(said, m, contexts)
        out.append('<path d="' + " ".join(f"{'L' if n else 'M'}{x_of(x0, c):.1f} {y_of(u):.1f}" for n, (c, u) in enumerate(line_)) + f'" fill="none" stroke="{ink}" stroke-width="2"/>')
        if m in CACHED:
            ends = [(1024, DENSE), (CACHED[m] / DENSE, DENSE), (min(65536, CACHED[m]), max(1, CACHED[m] / 65536))]
            out.append('<path d="' + " ".join(f"{'L' if n else 'M'}{x_of(x0, c):.1f} {y_of(u):.1f}" for n, (c, u) in enumerate(ends)) + f'" fill="none" stroke="{ink}" stroke-width="1.6" stroke-dasharray="5 4"/>')
        for (u, c), v in sorted(points_of(r, m).items()):
            fill = next(f for top, f, _ in STEPS if v["ratio"] < top)
            out.append(f'<circle cx="{x_of(x0, c):.1f}" cy="{y_of(u):.1f}" r="5.5" fill="{fill}" stroke="#6842a8" stroke-width="1.2"><title>{name}, {u} users, {c:,} tokens: {v["ratio"]:.3f}</title></circle>')
            text(x_of(x0, c) + 7.5, y_of(u) + 3.5, f"{v['ratio']:.2f}", 9.5, ink, "start", 'stroke="#ffffff" stroke-width="3" paint-order="stroke"')
    text(LEFT + (3 * PW + 2 * GAP) / 2, TOP + PH + 38, "Context, tokens a user", 12)
    text(18, TOP + PH / 2, "Users at once", 12, more=f'transform="rotate(-90 18 {TOP + PH / 2})"')
    H = TOP + PH + 52
    SVG.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Inter, Helvetica, Arial, sans-serif" role="img" aria-label="Speed of a chip with 64 sum ports an array over one with 32, by users and context, three models"><rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(out) + "</svg>\n")


def tables():
    """Prints each table, writes it into the page where the page has its marks, and draws the figure."""
    import re
    r, page = held(), PAGE.read_text() if PAGE.exists() else ""
    for name, make in (("energy", table_energy), ("work", table_work), ("scale", table_scale), ("map", table_map), ("verdict", table_verdict)):
        rows = "\n".join(make(r))
        print(f"\n{name}\n{rows}")
        page = re.sub(rf"(<!-- table:{name} -->)(?:(?!<!-- ).)*(<!-- end -->)", lambda m: f"{m[1]}\n\n{rows}\n\n{m[2]}", page, flags=re.S)
    if page:
        PAGE.write_text(page)
    draw(r)


if __name__ == "__main__":
    what, *more = sys.argv[1:] or ["tables"]
    if what == "map":
        map_(more)
    else:
        {"predict": predict, "energy": energy, "work": work, "scale": scale, "tables": tables}[what]()
