"""The machine and the model together: which split of 840 mm2 suits which family of language model, and what is lost if the family changes (docs/studies/codesign.md).

    python repro/codesign/codesign_study.py screen                               every split on every corner by the whole-step equation -> screen.json
    OMP_NUM_THREADS=1 python repro/codesign/codesign_study.py engine [WORKERS]   the corners the page states, by the engine -> engine.json
    python repro/codesign/codesign_study.py [--write]                            the tables

The equation is repro/what_vlsr_adds/step_sheet_fitted.py, worked out for all splits at once (tests/test_codesign_study.py holds the two equal). Areas: repro/array_area.
The families are edits of one model (vlsr_swap, workloads/architecture_swap.py). They have no weights: nothing here says how well one learns."""
import functools
import hashlib
import importlib.util
import json
import math
import multiprocessing
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("array_area_split", ROOT / "repro/array_area/array_area_split.py")
area = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(area)
study = area.study
area.slice_cells = functools.lru_cache(None)(area.slice_cells)
CACHE = study.CACHE.parent / "codesign"
MODEL = ROOT / "data/models/qwen4_35b_a3b/config.json"
LEVELS = {"the slices'": 1, "today's": 0}

# ---- the families: one part of Qwen4-35B-A3B changed, the mixers of equal parameters
GQA = dict(type="gqa", n_heads=20, n_kv_heads=2, head_dim=256, qk_norm=True, output_gate="fused_q", rotary_dim=64)                                  # its own attention without the index; 20 heads for 16
MLA = dict(type="mla", n_heads=30, q_nope_head_dim=128, rope_head_dim=64, v_head_dim=128, q_lora_rank=None, kv_lora_rank=512, output_gate=True)     # DeepSeek V2's sizes; the head count is free
GDN = dict(type="gdn", n_qk_heads=16, n_v_heads=32, k_head_dim=128, v_head_dim=128, conv_kernel=4, gate_act="sigmoid")                               # its own recurrent layer
MIXERS = {"grouped": GQA, "latent": MLA, "hybrid": None, "recurrent": GDN}
ACTIVE, TOTAL = 9 * 512, 257 * 512                           # a token uses 8 experts and the shared one, 512 wide; there are 256 and the shared one
FORWARD = {"experts": None, "thin": dict(kind="dense", intermediate=ACTIVE, gated=True, activation="silu"), "full": dict(kind="dense", intermediate=TOTAL, gated=True, activation="silu")}


def config(mixer, forward):
    """Path of the family's config.json, and nothing changed for the model as released."""
    swap = {**({"mixer": MIXERS[mixer]} if MIXERS[mixer] else {}), **({"mlp": FORWARD[forward]} if FORWARD[forward] else {})}
    if not swap:
        return MODEL
    path = CACHE / "configs" / f"{mixer}_{forward}" / "config.json"
    text = json.dumps({**json.loads(MODEL.read_text()), "vlsr_swap": swap}, indent=1)
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{hashlib.sha256(str(multiprocessing.current_process().pid).encode()).hexdigest()[:8]}")
        part.write_text(text)
        part.replace(path)
    return path


def parameters(mixer, forward):
    """(all, active in a token), of mixers and feed-forward blocks, millions."""
    from workloads.hf import load_config, mixer_params, mlp_params
    c = load_config(str(config(mixer, forward)))
    mix = sum(sum(mixer_params(x.mixer, x.index, c.hidden_size).values()) for x in c.layers)
    ff = sum(sum(mlp_params(x.mlp, c.hidden_size).values()) for x in c.layers)
    active = sum(sum(v * (x.mlp.top_k / x.mlp.n_experts if k == "experts" else 1) for k, v in mlp_params(x.mlp, c.hidden_size).items()) for x in c.layers)
    return (mix + ff) / 1e6, (mix + active) / 1e6, mix / 1e6


HEADS = [(m, f, phase, users, ctx) for f in FORWARD for m in MIXERS for phase, users, ctx in
         [("decode", u, s) for u in (1, 16, 64) for s in (4096, 32768, 131072)] + [("prefill", 1, s) for s in (4096, 32768, 131072)]]


STACK_GB, OUTSIDE_GB = 51.5, 22.8                            # an HBM4 stack of 12 dice; INT8 weights outside mixers and feed-forward: embeddings, n-gram tables, output (113 GB in BF16, all)
CACHE_BYTES = {"grouped": (40 * 2048, 0), "latent": (40 * 1152, 0), "hybrid": (10 * (2048 + 128 * 2 / 4), 30 * 2 ** 21), "recurrent": (0, 40 * 2 ** 21)}          # a token of context, and a sequence


def needs_gb(head):
    """Weights and caches of one step, all on one chip."""
    mixer, forward, _, users, ctx = head
    a, b = CACHE_BYTES[mixer]
    return OUTSIDE_GB + parameters(mixer, forward)[0] / 1e3 + users * (a * ctx + b) / 1e9


def label(head):
    return "|".join(map(str, head))


# ---- one step's operations, each distinct one once
def operations(head):
    """[(operation, how often)] of a step on one chip, with nothing priced."""
    from vlsr import compare, evaluate, step_memo
    sheets = area._sheets()
    mixer, forward, phase, users, ctx = head
    step_memo.clear()
    inner, seen = evaluate._evaluate, []

    def stop(hw, wl, **_):
        seen.append(wl)
        raise sheets._Stop
    evaluate._evaluate = stop
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chip.yaml"
            path.write_text(yaml.safe_dump(area.chip(area.D), sort_keys=False))
            compare.price((str(config(mixer, forward)), str(path), phase, users, ctx))
    except sheets._Stop:
        pass
    finally:
        evaluate._evaluate = inner
    return distinct(seen[0].ops)


def distinct(ops):
    same = {}
    for op in ops:
        here = [(re.sub(r"L\d+\.", "", x.tensor.name), x.read_bytes, x.write_bytes, x.tensor.bytes, x.tensor.cls, x.tensor.transient) for x in op.accesses]
        key = repr((re.sub(r"^L\d+\.", "", op.name), op.kind, op.compute_fmt, op.fusion_kind, op.m, op.n, op.k, op.count, sorted(op.vector_ops.items()), op.vector_dependency, here))
        same.setdefault(key, [op, 0])[1] += 1
    return list(same.values())


# ---- the equation for all splits at once
# ADDED AFTER THE FIRST ENGINE RUN: cached keys pass the local SRAM's ports on their way into the arrays. Times the bytes read, measured off the engine on two chips with few ports: grouped keys 1.0 to 1.1
# with the analytic mapper and 1.9 to 2.0 with AccelForge, so 1.5; latent keys 5.1 to 5.4 with both. The sums of these products are inside.
KEYS_THROUGH_LOCAL = {"grouped": 1.5, "latent": 5.2}


NAMES = ("tokens", "loader", "sums", "bus", "hbm", "shared", "wait", "lanes")


def keys_factor(op):
    """Bytes of cached keys that pass local SRAM in this product: many query heads on one of 256, or on a latent of 576, whose two products carry half each."""
    if op.fusion_kind != "attention":
        return 0.0
    if any("latent" in x.tensor.name for x in op.accesses):
        keys = 2 * (op.n * op.k if op.name.endswith("qk") else op.n * op.k * 576 / 512) * op.count
        return keys * KEYS_THROUGH_LOCAL["latent"] / 2
    return sum(x.read_bytes for x in op.accesses if x.tensor.cls == "kv_cache") * KEYS_THROUGH_LOCAL["grouped"]


def seconds(c, ops, binds=False, keys=True):
    """Seconds of a step for every split: ``c`` holds arrays, one entry a split. step_sheet_fitted.total, line by line."""
    sheets = area._sheets()
    zero = np.zeros_like(c["arrays"], float)
    whole, by = zero.copy(), {k: zero.copy() for k in NAMES}
    bus = c["bus"] / 1.25
    for op, often in ops:
        at = sheets.sheet.places(op, {"shared_bytes": c["shared_bytes"]}, op.kind == "matmul")
        if op.kind == "matmul":
            fmt, passes = ("bf16", 3) if op.compute_fmt == "fp32" else (op.compute_fmt, 1)
            R, C, m = c["rows"], c["columns"][fmt], op.m * passes
            folds, blocks = np.ceil(op.k / R), np.ceil(op.n / C) * op.count
            A = blocks / np.ceil(blocks / c["arrays"])
            tiles = np.ceil(folds * blocks / A)
            local = at["local"] + 8 * m * op.n * folds * op.count + (m * op.k * blocks if "experts." in op.name else 0)
            local = np.maximum(local, keys_factor(op)) if keys else local
            row = {"tokens": tiles * m, "loader": tiles * R / c["load"], "sums": local / c["local"], "bus": at["hbm"] / bus, "hbm": at["hbm"] / c["hbm"], "shared": at["shared"] / c["shared"]}
            t = np.maximum.reduce([zero + v for v in row.values()]) / tiles
            turn, f = np.where(blocks >= A, blocks / A, 1), np.where(blocks >= A, folds, np.ceil(folds * blocks / A))
            s = np.minimum(8, f)
            row["wait"] = np.where(f > 1, (np.ceil(f / s) - 1) * (c["row_clocks"][fmt] * R + 2) + ((f - 1) % s + 1) * turn * t, 0)
            late = c["fill"][fmt]
        else:
            parts = [(k, n) for name, n in op.vector_ops.items() for k in sheets.sheet.EXTRA.get(name, (name,))]
            rate = {**c["rate"], "reduce": c["rate"]["reduce"] / c["late"]["reduce"]}
            chain = [k for name in (op.vector_dependency or op.vector_ops) for k in sheets.sheet.EXTRA.get(name, (name,))]
            row = {"lanes": sum(n / rate[k] for k, n in parts) / c["banks"], "sums": at["local"] / c["local"], "bus": at["hbm"] / bus, "hbm": at["hbm"] / c["hbm"], "shared": at["shared"] / c["shared"]}
            late = sum(c["late"][k] for k in chain)
        values = np.array([zero + v for v in row.values()])
        clocks = values.max(axis=0)
        if op.kind == "matmul" and at["hbm"]:
            waits = np.maximum(0.0, c["gap"] - c["buffer"] * clocks / at["hbm"])
            stretched = np.where(row["hbm"] < clocks, c["gap_every"] / (c["gap_every"] - waits), 1)
        else:
            stretched = 1
        took = often * (clocks * stretched + late) / c["hz"]
        whole += took
        if binds:
            which = values.argmax(axis=0)
            for i, k in enumerate(row):
                by[k] += np.where(which == i, took, 0)
    return (whole, by) if binds else whole


# ---- the splits: repro/array_area's, with the bus's clock and the number of HBM stacks
def buffer_kib(d):
    """512 KiB up to 4,096 bytes of weights a clock, 768 to today's bus, 1 MiB behind the bus at three times the core clock (docs/results/hbm_replay.md, the_chip.md)."""
    rate = min(area.BUS * d.get("ratio", 2) / 2, d.get("arrays", 8) * d.get("columns", 64) * d.get("load", 8))
    return 512 if rate <= 4096 else 768 if rate <= area.BUS else 1024


def used(d, level):
    plain = {k: v for k, v in d.items() if k not in ("ratio", "stacks")}
    return area.used(plain, level) + area.BUFFER * (buffer_kib(d) - area.buffer_kib(plain)) - (area.CONTROLLER - 0.39) * (2 - d.get("stacks", 2)) / 2


def usable(d):
    """The engine stages 2.5 MB in local SRAM for the hybrid's index. And it finds arrays under 4,096 multipliers 10 to 20% slower than the equation does, twice at one user, so they are left out."""
    return d["local"] >= 2.5 and d["rows"] * d["columns"] >= 4096


def all_splits():
    out = []
    for d in area.splits():
        if not usable(d):
            continue
        for ratio in (2, 3):
            for stacks in (1, 2):
                x = {**d, "ratio": ratio, "stacks": stacks}
                if used(x, 1) <= study.DIE:
                    out.append(x)
    return out


def cells(splits):
    """The sheet's figures of every split, as arrays."""
    starts = json.loads((CACHE / "starts.json").read_text()) if (CACHE / "starts.json").exists() else None
    if starts is None:
        sheets = area._sheets()
        starts = {f"{r}x{k}": sheets.sheet.chip(sheets.inputs(area.chip(dict(rows=r, columns=k, arrays=4, load=8, shared=2)), "qwen4_35b_a3b", "decode", 1)[0]) for r, k in area.SHAPES}
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / "starts.json").write_text(json.dumps(starts))
    per = [starts[f"{d.get('rows', 64)}x{d.get('columns', 64)}"] for d in splits]
    get = lambda f: np.array([f(d, s) for d, s in zip(splits, per)], float)
    first = per[0]
    pj = {"mac": first["pj_mac"], "load": first["pj_load"], "lane": first["pj_lane"], "local": first["pj_local"], "shared": first["pj_shared"], "hbm": first["pj_hbm"],
          "bank_w": 0.0, "mib_w": 0.0}
    pj.update(standing())
    return {"pj": pj, **{k: first[k] for k in ("hz", "row_clocks", "rate", "late", "gap", "gap_every", "shared", "shared_bytes")},
            "arrays": get(lambda d, s: d.get("arrays", 8)), "rows": get(lambda d, s: s["rows"]), "columns": {f: get(lambda d, s: s["columns"][f]) for f in ("int8", "bf16")},
            "fill": {f: get(lambda d, s: s["fill"][f]) for f in ("int8", "bf16")}, "load": get(lambda d, s: d.get("load", 8)), "local": get(lambda d, s: 8 * d.get("ports", 256)),
            "banks": get(lambda d, s: s["banks"] * d.get("vector", 8) / 8), "bus": get(lambda d, s: s["bus"] * d.get("ratio", 2) / 2), "hbm": get(lambda d, s: s["hbm"] * d.get("stacks", 2) / 2),
            "buffer": get(lambda d, s: buffer_kib(d) * 1024), "stacks": get(lambda d, s: d.get("stacks", 2))}


_field = {}


def field():
    """Every split, its cells and its area, worked out once and inherited by the workers."""
    if not _field:
        splits = all_splits()
        _field.update(splits=splits, cells=cells(splits), areas={n: np.array([used(d, x) for d in splits]) for n, x in LEVELS.items()})
    return _field["splits"], _field["cells"], _field["areas"]


@functools.lru_cache(None)
def standing():
    """Leakage of one vector bank and of a MiB of SRAM, W, from the compiled chip D."""
    hw = area._sheets().inputs(area.chip(area.D), "qwen4_35b_a3b", "decode", 1)[0]
    lanes, level = next(u for u in hw.compute if u.kind == "vector"), {m.name: m for m in hw.memory}
    return {"bank_w": lanes.leakage_w / lanes.count, "mib_w": level["local"].leakage_w / 2}


def _one(head):
    splits, c, areas = field()
    s, by = seconds(c, operations(head), binds=True)
    out = {"needs_gb": round(needs_gb(head), 1)}
    for name in LEVELS:
        one_is_enough = needs_gb(head) <= STACK_GB
        fits = np.flatnonzero((areas[name] <= study.DIE) & (one_is_enough | (c["stacks"] == 2)))
        order = fits[np.argsort(s[fits], kind="stable")]
        best = [order[0]]
        for i in order[1:]:                                  # the runner-up is another kind of split, not the same with a little less of something
            if all((splits[i]["rows"], splits[i]["columns"], splits[i]["arrays"]) != (splits[j]["rows"], splits[j]["columns"], splits[j]["arrays"]) for j in best):
                best.append(i)
            if len(best) == 4:
                break
        out[name] = [{"design": splits[i], "ms": 1e3 * s[i], "used": round(float(areas[name][i]), 1), "binds": {k: round(float(v[i] / s[i]), 3) for k, v in by.items() if v[i] / s[i] > 0.02}} for i in best]
        out[name + " near"] = int((s[fits] <= 1.03 * s[order[0]]).sum())
    return label(head), out


def screen(workers=14):
    field()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        rows = dict(pool.map(_one, HEADS))
    (HERE / "screen.json").write_text(json.dumps({"label": "analytical estimate: the whole-step equation", "splits": len(field()[0]), "corners": rows}, indent=1) + "\n")
    return rows


# ---- the engine at the corners the page states
def _m(rows, columns, arrays, load, ports, lanes, local, ratio=3):
    return dict(rows=rows, columns=columns, arrays=arrays, load=load, ports=ports, vector=int(8 * lanes), local=local, shared=2, ratio=ratio, stacks=2)


MACHINES = {
    "D": _m(64, 64, 8, 16, 512, 2.5, 2, 2), "E": _m(128, 64, 8, 16, 1024, 3, 4, 2),                                                                     # the best splits so far, as controls
    "ports": _m(64, 64, 16, 8, 2048, 2.5, 8),                                                                                                            # the screen's first for grouped attention from 32k on
    "balanced": _m(128, 32, 16, 16, 1024, 2.5, 4), "balanced, wide arrays": _m(128, 64, 8, 16, 1024, 2.5, 4),                                            # for the hybrid
    "lanes": _m(128, 32, 11, 32, 704, 4, 3),                                                                                                             # for the recurrent
    "multipliers": _m(128, 64, 10, 16, 640, 1.5, 2.5), "multipliers, 64 rows": _m(64, 64, 19, 8, 1216, 2, 5, 2),                                         # for latent attention, before and after the keys' term
}
PROMPT_MACHINES = {"prompt": _m(128, 64, 8, 8, 1024, 3.5, 4), "prompt, latent": _m(64, 64, 16, 8, 1024, 3.5, 4, 2)}
SMALL = {"ports, small arrays": _m(64, 32, 32, 8, 2048, 2.5, 8)}                                                                                         # why small arrays are left out
TODAY = {"today": _m(64, 64, 8, 16, 1024, 2, 4), "today, latent": _m(64, 64, 9, 8, 576, 2, 2.5, 2)}                                                    # the screen's first at the engine's own array area
FEW_PORTS = {"half ports": _m(128, 32, 16, 16, 512, 3, 2), "half ports, 64 rows": _m(64, 64, 17, 8, 544, 3, 2.5)}                                      # where the keys' term was measured


PINNED = "accelforge, pinned"                                # the same mapper with recurrent state and caches held in HBM: its planner puts state into shared SRAM before partial sums, which can be the slower plan


def chip_file(d, mapper=None, mixer=None):
    """The split as a complete chip for the engine. ``mapper``: analytic, accelforge, or PINNED."""
    from vlsr import array_corrections
    s = area.chip({k: v for k, v in d.items() if k not in ("ratio", "stacks")}, mapper="analytic" if mapper == "analytic" else None)
    if mapper == PINNED:
        s["memory"]["placement"] = [{"class": x, "level": "hbm"} for x in ("recurrent_state", "kv_cache") if x != "kv_cache" or mixer != "recurrent"]       # a rule that picks nothing is refused
    s["floorplan"]["bus_clock_ratio"], s["memory"]["hbm"]["stacks"] = d["ratio"], d["stacks"]
    array_corrections.REQUESTS = buffer_kib(d) // 2 // d["stacks"]                  # the module sizes its buffer by the stack
    return s


def by_engine(job):
    """(machine, head, mapper) -> seconds, joules and what binds. A step whose caches do not fit the chip's HBM is priced as if they did, and says so."""
    name, head, mapper = job
    from contextlib import nullcontext
    from vlsr import compare, roofline, step_memo
    from vlsr.ideas.circuits import _without_ranges
    mixer, forward, phase, users, ctx = head
    d = {**MACHINES, **PROMPT_MACHINES, **FEW_PORTS, **SMALL, **TODAY}[name]
    spec, enlarge = chip_file(d, mapper, mixer), needs_gb(head) > STACK_GB * d["stacks"]
    key = hashlib.sha256(json.dumps([spec, buffer_kib(d), config(mixer, forward).read_text(), phase, users, ctx, enlarge], sort_keys=True).encode()).hexdigest()[:24]
    held = CACHE / "engine" / f"{key}.json"
    if held.exists():
        return job, json.loads(held.read_text())
    step_memo.clear()
    seen, inner = [], roofline._evaluate_one

    def watch(*a, **k):
        seen.append(inner(*a, **k))
        return seen[-1]
    with tempfile.TemporaryDirectory() as tmp, _without_ranges(), area.arrays_at(1), (roofline._enlarged_memory() if enlarge else nullcontext()):
        path = Path(tmp) / "chip.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
        roofline._evaluate_one = watch
        try:
            r = compare.price((str(config(mixer, forward)), str(path), phase, users, ctx))
        except ValueError as error:
            return job, {"refused": str(error)[:300]}
        finally:
            roofline._evaluate_one = inner
    bound = {}
    for o in seen[-1][1]["report"]["ops"]:
        b = ":".join(o["bound_by"].split(":")[:2])
        bound[b] = bound.get(b, 0.0) + o["time_s"] / r["step_s"]
    out = {"ms": 1e3 * r["step_s"], "j": r["energy_j"], "idle_w": r["idle_w"], "as_if_it_fit": enlarge, "bound": {k: round(v, 3) for k, v in sorted(bound.items(), key=lambda x: -x[1]) if v > 0.03}}
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_text(json.dumps(out))
    return job, out


def engine_jobs():
    both = ("analytic", "accelforge")
    jobs = [(n, (m, "experts", "decode", 16, s), mapper) for s in (4096, 32768, 131072) for m in MIXERS for n in MACHINES for mapper in (*both, PINNED)]
    jobs += [(n, (m, "experts", "decode", u, 4096), mapper) for u in (1, 64) for m in MIXERS for n in MACHINES for mapper in both]
    jobs += [(n, (m, "thin", "decode", 16, s), mapper) for s in (4096, 32768) for m in MIXERS for n in (*MACHINES, "prompt") for mapper in both]
    jobs += [(n, (m, "experts", "decode", 16, 32768), mapper) for m in ("grouped", "latent") for n in FEW_PORTS for mapper in both]
    jobs += [(n, (m, "experts", "decode", 16, 32768), mapper) for m in MIXERS for n in SMALL for mapper in both]
    jobs += [(n, (m, "experts", "decode", 16, s), mapper) for s in (4096, 32768) for m in MIXERS for n in TODAY for mapper in both]
    return jobs + [(n, (m, "experts", "prefill", 1, 32768), "analytic") for m in MIXERS for n in ("E", "ports", "balanced", "lanes", *PROMPT_MACHINES)]


def engine(workers):
    out = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        for (n, h, m), r in pool.map(by_engine, engine_jobs()):
            out[f"{n}|{label(h)}|{m}"] = r
            print(f"{n}|{label(h)}|{m}", r.get("refused", "")[:160] or f"{r['ms']:.2f} ms {r['bound']}", flush=True)
    (HERE / "engine.json").write_text(json.dumps({"label": "simulation", "points": out}, indent=1) + "\n")


# ---- (b) the price of bandwidth
# A byte a clock of bandwidth is a share of an HBM stack's controllers, bus lanes and refresh buffer in area, and of its standby in power; a byte read is the device's, link's and bus's energy. All of them divided by ``cheaper``.
# The die's edge is not a limit here, or nothing could be bought: that is part of what "cheaper" means. Capacity stays that of two stacks at least.
CHEAPER = (1, 1.5, 2, 3, 5, 7, 10)
WIDTHS = (0.5, 0.75, 1, 1.5, 2, 3, 4)                       # times the bus of today, 6,792 bytes a clock with requests. Four times needs four stacks, the most the engine's interposer has an edge for
RAW, STACK_RATE = 6792.0, 8420.0                             # bytes a clock: today's bus; a sequential stream from one stack (68% of its pins)
KIB_A_BYTE = 768 / area.BUS                                  # refresh buffer a weight byte a clock (docs/results/hbm_replay.md: 768 KiB at 5,431)
STACK_MM2, BUS_MM2, STACK_W = (area.CONTROLLER - 0.39) / 2, 0.39, 10.8
POWER_W = 90.0                                               # the cap: what the best split at today's prices draws


def interface(width, cheaper):
    """(mm2, standing W, stacks) of ``width`` times today's bus with HBM enough behind it."""
    stacks = max(2.0, width * RAW / STACK_RATE)
    return (STACK_MM2 * stacks + BUS_MM2 * width + area.BUFFER * KIB_A_BYTE * area.BUS * width) / cheaper, STACK_W * stacks / cheaper, stacks


def joules(c, ops, cheaper):
    """Dynamic joules of a step: what a price of bandwidth divides, and the rest. The sheet's own prices (step_sheet.py), 23 to 35% under the engine's."""
    sheets, p = area._sheets(), c["pj"]
    far = near = 0.0
    for op, often in ops:
        at = sheets.sheet.places(op, {"shared_bytes": c["shared_bytes"]}, op.kind == "matmul")
        if op.kind == "matmul":
            fmt, passes = ("bf16", 3) if op.compute_fmt == "fp32" else (op.compute_fmt, 1)
            local = np.maximum(at["local"] + 8 * op.m * passes * op.n * np.ceil(op.k / c["rows"]) * op.count, keys_factor(op))
            work = op.m * op.n * op.k * op.count * passes * p["mac"][fmt] + op.n * op.k * op.count * p["load"][fmt]
        else:
            local, work = at["local"], sum(n * p["lane"][k] for name, n in op.vector_ops.items() for k in sheets.sheet.EXTRA.get(name, (name,)))
        near = near + often * (work + local * p["local"] + at["shared"] * p["shared"])
        far += often * at["hbm"] * p["hbm"]
    return 1e-12 * near, 1e-12 * far / cheaper


_wide = {}


def bandwidth_field():
    """The splits that fit with next to no area for the interface, their cells, and the area of everything but the interface."""
    if not _wide:
        chips = [d for d in area.splits() if usable(d)]
        rest = np.array([area.used(d, 1) - area.CONTROLLER - area.BUFFER * area.buffer_kib(d) for d in chips])
        keep = np.flatnonzero(rest < study.DIE - 5)
        chips = [chips[i] for i in keep]
        _wide.update(chips=chips, cells=cells(chips), rest=rest[keep])
    return _wide["chips"], _wide["cells"], _wide["rest"]


FASTER = (1, 2, 4, 8, 16, 32)                               # everything on the die this many times faster in the same area and at the same energy a second: a newer node, roughly


def _price_of_bandwidth(job):
    """Best machine at each price of bandwidth, for one family on a die ``faster`` times as fast."""
    head, faster = job
    chips, c, rest = bandwidth_field()
    ops, once = operations(head), chips
    leaks = np.array([d["arrays"] * sum(area.slice_cells(d["rows"], d["columns"], d["load"]).values()) * area.LEAK for d in chips]) + c["banks"] * c["pj"]["bank_w"] + np.array([d["local"] + d["shared"] for d in chips]) * c["pj"]["mib_w"]
    found = {}
    widths = WIDTHS if faster == 1 else WIDTHS + (6, 8, 12, 16, 24, 32, 48)
    speeds = {w: seconds({**c, "hz": c["hz"] * faster, "bus": np.full(len(once), RAW * w / faster), "hbm": np.full(len(once), STACK_RATE * interface(w, 1)[2] / faster), "gap": 0.0}, ops, binds=True) for w in widths}
    near, _ = joules(c, ops, 1)
    near = near / faster
    for x in CHEAPER:
        best = None
        for w in widths:
            mm2, standing, stacks = interface(w, x)
            _, far = joules(c, ops, x)
            left = POWER_W - standing - leaks
            s = np.where((rest + mm2 <= study.DIE) & (left > 1), np.maximum(speeds[w][0], (near + far) / np.maximum(left, 1)), np.inf)
            i = int(np.argmin(s))
            if best is None or s[i] < best["ms"] / 1e3:
                binds = {k: round(float(v[i] / speeds[w][0][i]), 2) for k, v in speeds[w][1].items() if v[i] / speeds[w][0][i] > 0.1}
                best = {"ms": 1e3 * float(s[i]), "design": chips[i], "width": w, "interface_mm2": round(mm2, 1), "used": round(float(rest[i] + mm2), 1), "power_holds_it": bool(s[i] > speeds[w][0][i] * 1.001), "binds": binds,
                        "watts": round(float((near[i] + far) / s[i] + leaks[i] + standing), 1)}
        found[str(x)] = best
    return f"{label(head)}|{faster}", found


BANDWIDTH_HEADS = [(m, f, "decode", 16, s) for f in ("experts", "thin") for m in MIXERS for s in (4096, 32768, 131072)] + [(m, "experts", "prefill", 1, 32768) for m in MIXERS]


def bandwidth(workers=12):
    bandwidth_field()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        rows = dict(pool.map(_price_of_bandwidth, [(h, 1) for h in BANDWIDTH_HEADS] + [((m, "experts", "decode", 16, s), y) for y in FASTER[1:] for m in MIXERS for s in (4096, 32768, 131072)]))
    (HERE / "bandwidth.json").write_text(json.dumps({"label": "analytical estimate: the whole-step equation, 840 mm2 and 90 W", "corners": rows}, indent=1) + "\n")
    return rows


@contextmanager
def interface_of(width, mm2):
    """The engine with ``width`` times the bus's lanes, whatever the die's edge allows, and ``mm2`` of the interface not charged: what a cheaper one gives back. For speeds only."""
    from vlsr import fabric_routes
    from vlsr.chipspec import runner
    import vlsr.logic as logic
    policy, scope = fabric_routes._controller_policy, runner._design_scope

    @contextmanager
    def given(edits):
        with scope(edits):
            inner = logic.logic_profile

            def profile(*a, **k):
                p = inner(*a, **k)
                p["compute"][0]["area_mm2"] -= mm2
                p["logic_area_estimate_mm2"] -= mm2
                return p
            logic.logic_profile = profile
            try:
                yield
            finally:
                logic.logic_profile = inner
    fabric_routes._controller_policy = lambda technology=None: {**policy(technology), "maximum_track_share": policy(technology)["maximum_track_share"] * width}
    runner._design_scope = given
    try:
        yield
    finally:
        fabric_routes._controller_policy, runner._design_scope = policy, scope


PRICES, PRICED_AT = ("1", "3", "10"), (4096, 32768)


def candidates():
    """{name: (split, width)} the engine chooses from at every price: the equation's choice for each family, price and context, and the machines of (a) with a wider interface."""
    corners, out = json.loads((HERE / "bandwidth.json").read_text())["corners"], {}
    for m in MIXERS:
        for ctx in PRICED_AT:
            for x in PRICES:
                b = corners[f"{m}|experts|decode|16|{ctx}|1"][x]
                out[json.dumps([b["design"], b["width"]], sort_keys=True)] = (b["design"], b["width"])
    for n in ("ports", "balanced, wide arrays", "lanes", "multipliers, 64 rows"):
        d = {k: v for k, v in MACHINES[n].items() if k not in ("ratio", "stacks")}
        for w in (1.5, 3, 4):
            out[json.dumps([d, w], sort_keys=True)] = (d, w)
    return out


def affordable(d, width, cheaper):
    """The split and its interface on 840 mm2 at this price. The 90 W are the equation's, which held at these points."""
    return area.used(d, 1) - area.CONTROLLER - area.BUFFER * area.buffer_kib(d) + interface(width, float(cheaper))[0] <= study.DIE


def bandwidth_by_engine(job):
    """(candidate, head, mapper) -> milliseconds by the engine. The refresh gap is covered by its buffer, as the sweep assumes; area is not charged here."""
    name, head, mapper = job
    d, width = json.loads(name)
    stacks = max(2, math.ceil(interface(width, 1)[2] - 1e-9))
    d = {**d, "ratio": 2, "stacks": stacks}
    from vlsr import array_corrections, compare, step_memo
    from vlsr.ideas.circuits import _without_ranges
    spec = chip_file(d, mapper)
    spec["compute"]["arrays"]["bus_bytes_per_cycle"] = 1 << 20
    kib = max(512, KIB_A_BYTE * area.BUS * width)
    array_corrections.REQUESTS = math.ceil(kib / 4 * 2 / stacks)
    held = CACHE / "engine_bandwidth" / (hashlib.sha256(json.dumps([spec, width, config(*head[:2]).read_text(), *head[2:]], sort_keys=True).encode()).hexdigest()[:24] + ".json")
    if held.exists():
        return job, json.loads(held.read_text())
    spare = max(0.0, used({**d, "stacks": 2}, 1) + area.BUFFER * (kib - buffer_kib(d)) + STACK_MM2 * (stacks - 2) + 20 - study.DIE)
    step_memo.clear()
    with tempfile.TemporaryDirectory() as tmp, _without_ranges(), area.arrays_at(1), interface_of(width, spare):
        path = Path(tmp) / "chip.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
        try:
            r = compare.price((str(config(*head[:2])), str(path), head[2], head[3], head[4]))
        except ValueError as error:
            return job, {"refused": str(error)[:300]}
    out = {"ms": 1e3 * r["step_s"]}
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_text(json.dumps(out))
    return job, out


def bandwidth_engine(workers):
    jobs = [(n, (m, "experts", "decode", 16, s), mapper) for n in candidates() for m in MIXERS for s in PRICED_AT for mapper in ("analytic", "accelforge")]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        out = {f"{n}|{label(h)}|{m}": r for (n, h, m), r in pool.map(bandwidth_by_engine, jobs)}
    fits = {n: [x for x in PRICES if affordable(*c, x)] for n, c in candidates().items()}
    (HERE / "bandwidth_engine.json").write_text(json.dumps({"label": "simulation", "fits_at": fits, "points": out}, indent=1) + "\n")
    return out


# ---- (c) 64 chips, the experts dealt over them, everything else copied; ``users`` sequences on each chip
CHIPS = 64
SCALE_HEADS = [(m, "experts", "decode", u, s) for m in MIXERS for u, s in ((16, 4096), (16, 32768), (16, 131072), (1, 4096), (64, 4096))]


def _edit(head):
    from vlsr import split_step
    from workloads.hf import load_config
    return split_step.StepEdit(parallelism=split_step.layout(load_config(str(config(*head[:2]))), "ep", CHIPS, 1, 1), stage=None)


def rank_operations(head):
    """One chip's operations of the 64 (its own experts, for all chips' tokens that picked them), and its collectives: [(kind, bytes, chips, calls)]."""
    from vlsr import evaluate, split_step
    sheets, edit = area._sheets(), _edit(head)
    inner = evaluate._evaluate

    def stop(*_, **__):
        raise sheets._Stop
    evaluate._evaluate = stop
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chip.yaml"
            path.write_text(yaml.safe_dump(area.chip(area.D, mapper="analytic"), sort_keys=False))
            split_step.priced_report(str(config(*head[:2])), str(path), phase=head[2], batch=head[3], context=head[4], edit=edit)
    except sheets._Stop:
        pass
    finally:
        evaluate._evaluate = inner
    return distinct(edit.whole.ops), split_step.rank_collectives(edit.workload)


def network_ms(collectives):
    """Milliseconds of them by the repository's two latencies: fitted on A100s, and published for a GB200 rack. Estimates; both add to the chip's time."""
    from vlsr import arch_scale, rack, split_step
    out = {}
    for name in ("a100", "gb200"):
        with arch_scale.collective_times(name):
            out[name] = 1e3 * split_step.network_time(collectives, CHIPS, "nvl72", "ring", 1.0, rack.levels("nvl72", CHIPS))["seconds"]
    return out


def _one_of_64(head):
    splits, c, areas = field()
    ops, collectives = rank_operations(head)
    s, by = seconds(c, ops, binds=True)
    a, b = CACHE_BYTES[head[0]]
    held = OUTSIDE_GB + parameters(*head[:2])[2] / 1e3 + 32.4 / CHIPS + head[3] * (a * head[4] + b) / 1e9
    fits = np.flatnonzero((areas["the slices'"] <= study.DIE) & ((held <= STACK_GB) | (c["stacks"] == 2)))
    order = fits[np.argsort(s[fits], kind="stable")]
    best = [order[0]]
    for i in order[1:]:
        if all((splits[i]["rows"], splits[i]["columns"], splits[i]["arrays"]) != (splits[j]["rows"], splits[j]["columns"], splits[j]["arrays"]) for j in best):
            best.append(i)
        if len(best) == 3:
            break
    return label(head), {"needs_gb": round(held, 1), "network_ms": network_ms(collectives), "best": [{"design": splits[i], "ms": 1e3 * s[i], "binds": {k: round(float(v[i] / s[i]), 3) for k, v in by.items() if v[i] / s[i] > 0.03}} for i in best],
                         "near": int((s[fits] <= 1.03 * s[order[0]]).sum())}


def scale(workers=14):
    field()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        rows = dict(pool.map(_one_of_64, SCALE_HEADS))
    (HERE / "scale.json").write_text(json.dumps({"label": "analytical estimate: one of 64 chips by the whole-step equation; network times are estimates", "corners": rows}, indent=1) + "\n")
    return rows


def rank_by_engine(job):
    """(machine, head, mapper): one of the 64 chips by the engine, as ``vlsr rack --formats chip`` prices it, without its network."""
    name, head, mapper = job
    from vlsr import split_step
    spec = chip_file({**MACHINES, **PROMPT_MACHINES}[name], mapper, head[0])
    key = hashlib.sha256(json.dumps([spec, config(*head[:2]).read_text(), *head[2:], CHIPS], sort_keys=True).encode()).hexdigest()[:24]
    held = CACHE / "engine64" / f"{key}.json"
    if held.exists():
        return job, json.loads(held.read_text())
    try:
        with area.arrays_at(1), tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chip.yaml"
            path.write_text(yaml.safe_dump(spec, sort_keys=False))
            r = split_step._priced_stage(str(config(*head[:2])), str(path), _edit(head), {}, phase=head[2], batch=head[3], context=head[4], options=None, precision=None, build=None)
        s, memory = r["summary"], r["hooks"]["split_step"]
        out = {"ms": 1e3 * s["step_time_s"], "j": s["step_energy_j"], "needs_gb": memory["needed_bytes"] / 1e9, "bound": {b: round(x / s["step_time_s"], 3) for b, x in sorted(s["time_bound_by_row_s"].items(), key=lambda q: -q[1]) if x / s["step_time_s"] > 0.03}}
    except Exception as error:                               # a refusal is a row of the table
        return job, {"refused": f"{type(error).__name__}: {error}"[:300]}
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_text(json.dumps(out))
    return job, out


def rack_engine(workers):
    jobs = [(n, (m, "experts", "decode", 16, s), mapper) for s in (4096, 32768, 131072) for m in MIXERS for n in (*[x for x in MACHINES if x not in ("balanced", "multipliers")], "prompt") for mapper in ("analytic", "accelforge", PINNED)]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        out = {f"{n}|{label(h)}|{m}": r for (n, h, m), r in pool.map(rank_by_engine, jobs)}
    (HERE / "scale_engine.json").write_text(json.dumps({"label": "simulation of one of 64 chips, no network", "points": out}, indent=1) + "\n")
    return out


def short(d):
    return f"{d['arrays']} of {d['rows']}x{d['columns']}, {d['load']} rows, ports {d['ports']}, lanes x{d['vector'] / 8:g}, bus x{d['ratio'] / 2:g}, {d['stacks']} HBM"


if __name__ == "__main__":
    if sys.argv[1:2] == ["screen"]:
        for k, r in screen().items():
            for name in LEVELS:
                b = r[name]
                print(f"{k:38s} {name:12s} {b[0]['ms']:9.2f} ms  {short(b[0]['design']):78s} {b[0]['binds']}  next x{b[1]['ms'] / b[0]['ms']:.3f} {short(b[1]['design'])}  within 3%: {r[name + ' near']}")
    elif sys.argv[1:2] == ["engine"]:
        engine(int(sys.argv[2]) if len(sys.argv) > 2 else 14)
    elif sys.argv[1:2] == ["bandwidth"]:
        for k, r in bandwidth().items():
            print(k)
            for x, b in r.items():
                print(f"   x{x:4s} {b['ms']:9.2f} ms  bus x{b['width']:<4} {b['interface_mm2']:6.1f} mm2  {b['watts']:5.1f} W {'POWER' if b['power_holds_it'] else '     '} {b['design']['arrays']} of {b['design']['rows']}x{b['design']['columns']} {b['design']['load']}r p{b['design']['ports']} v{b['design']['vector'] / 8:g}  {b['binds']}")
    elif sys.argv[1:2] == ["bandwidth_engine"]:
        for k, r in bandwidth_engine(int(sys.argv[2]) if len(sys.argv) > 2 else 14).items():
            print(k, r)
    elif sys.argv[1:2] == ["scale_engine"]:
        for k, r in rack_engine(int(sys.argv[2]) if len(sys.argv) > 2 else 14).items():
            print(k, r)
    elif sys.argv[1:2] == ["scale"]:
        for k, r in scale().items():
            b = r["best"]
            print(f"{k:36s} {b[0]['ms']:8.2f} ms  {short(b[0]['design']):78s} {b[0]['binds']}  next x{b[1]['ms'] / b[0]['ms']:.3f} {short(b[1]['design'])}  near {r['near']} net {r['network_ms']} {r['needs_gb']}")
    else:
        import codesign_tables
        codesign_tables.main("--write" in sys.argv)
