"""One 840 mm2 chip, its area split in different ways: designs, their area, and one priced point (docs/results/fixed_area.md).

Everything here is a simulation by this repository's engine. No chip exists. ``area`` is a compile only (2 s); ``point`` prices one step (3 to 60 s)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import re
import sys
import tempfile
import warnings
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
BASE = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text())
MODELS = {"qwen3_8b": "Qwen3-8B", "qwen4_35b_a3b": "Qwen4-35B-A3B", "muse_glimmer_30b": "Muse Glimmer 30B"}
POINTS = (("decode", 1), ("decode", 16), ("decode", 64), ("prefill", 1))
CONTEXT = 4096
DIE = 840.0
CACHE = Path(os.environ.get("FIXED_AREA_CACHE") or Path.home() / ".cache/vlsr/fixed_area")


def design(rows=64, columns=64, arrays=8, load=8, ports=256, sums="best", local=2, shared=16, vector=8, regions=None, mapper=None, **accuracy):
    """A chip file. ``ports``: 8-byte accesses a clock of the whole local SRAM (its 4 KiB macros have one each). ``local``, ``shared``: MiB.
    ``vector``: vector lanes, in eighths of the published chip's (the die's lanes follow banks_per_array and not the number of arrays: vlsr/chipspec/runner.py)."""
    s = copy.deepcopy(BASE)
    s["chip"] = "fixed_area"
    a = s["compute"]["arrays"]
    a["count"], a["sums_per_block"], a["weight_load"]["rows_per_cycle"] = arrays, sums, load
    if (rows, columns) != (64, 64):
        a["shape"] = [rows, columns]
    s["compute"]["vector"]["banks_per_array"] = vector
    o = {}
    # An array reaches the ports of one region, so there is one region an array up to 8 (vlsr/array_design.py). What does not divide evenly stays idle.
    regions = regions or min(8, arrays)
    macros = int(local * 256) // regions * regions
    if ports != 256 or regions != 8:
        o["hardware.tiers.local.regions"], o["hardware.tiers.local.active_banks_per_region"] = regions, min(ports // regions, macros // regions)
    if macros != 512:
        o["hardware.tiers.local.size"] = f"{macros * 4}KiB"
    if regions != 8:
        o["hardware.tiers.sram.regions"], o["hardware.tiers.sram.active_banks_per_region"] = regions, 512 // regions
    if shared != 16 or 4096 % regions:
        o["hardware.tiers.sram.size"] = f"{int(shared * 256) // regions * regions * 4}KiB"
    if o:
        s["overrides"] = o
    if accuracy:
        s["accuracy"] = {"use": "corrected", **accuracy}
    if mapper:
        s["options"] = {"mapper": mapper}
    return s


def area(spec):
    """{part: mm2} of the die and ``used``; ``error`` where it does not fit."""
    from vlsr import node_scaling
    from vlsr import packaging_compare as pc
    from vlsr.chipspec import compile_chip, runner
    from vlsr.design import inspect_config
    chip = compile_chip(spec)
    path = chip.base_path.with_name(f"{chip.design_edits.get('package_kind', chip.base_path.stem)}.yaml")
    try:
        with runner._design_scope(chip.design_edits), node_scaling.use(None, clock_basis=None):
            d = pc._design(str(path), "decode", "shared", None, 1)
            runner._mutate(d, chip, str(ROOT / "data/models/qwen4_35b_a3b/config.json"))
            found = inspect_config(d, config_dir=path.parent)
    except ValueError as error:
        used = re.search(r"needs ([\d.]+) mm", str(error))
        return {"used": float(used[1]) if used else None, "error": str(error)[:300]}
    budget = runner._find(found, "placement_budget")
    out = {c["name"]: c["area_mm2"] for c in found["compute"]}
    out.update({m["name"]: m["area_mm2"] for m in found["memory"] if m["name"] != "hbm"})
    return {**out, "controller": budget["controller_core_mm2"] + budget["controller_route_mm2"], "used": budget["die_used_mm2"],
            "local_bytes_per_clock": next(m["bandwidth_bytes_per_s"] for m in found["memory"] if m["name"] == "local") / (found["compute"][0]["freq_ghz"] * 1e9)}


def key(spec, model, phase, batch):
    return hashlib.sha256(json.dumps([spec, model, phase, batch, CONTEXT], sort_keys=True).encode()).hexdigest()[:20]


def point(job):
    """One step of one design: (spec, model, phase, batch) -> what ``vlsr.compare`` needs, plus each kind of operation's time, energy, limit and mapper."""
    spec, model, phase, batch = job
    held = CACHE / f"{key(spec, model, phase, batch)}.pkl"
    if held.exists() and "refused" not in (stored := pickle.loads(held.read_bytes())):     # a refusal may be a tool that has been installed since
        return stored
    from vlsr import compare, roofline, step_memo
    from vlsr.ideas.circuits import _without_ranges
    step_memo.clear()
    seen, inner = [], roofline._evaluate_one

    def watch(*a, **k):
        seen.append(inner(*a, **k))
        return seen[-1]
    with tempfile.TemporaryDirectory() as tmp, _without_ranges():
        path = Path(tmp) / "chip.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
        roofline._evaluate_one = watch
        try:
            out = compare.price((str(ROOT / "data/models" / model / "config.json"), str(path), phase, batch, CONTEXT))
        except ValueError as error:
            out = {"refused": str(error)[:400]}
        finally:
            roofline._evaluate_one = inner
    if "refused" not in out:
        kinds = {}
        for o in seen[-1][1]["report"]["ops"]:
            name = re.sub(r"^L\d+\.", "", o["name"])
            row = kinds.setdefault(name, {"count": 0, "time_s": 0.0, "energy_j": 0.0, "flops": 0.0, "bound": {}, "mapper": o["mapper"], "fmt": o["compute_fmt"], "terms_s": {}, "units": o["units"]})
            row["count"] += 1
            for k in ("time_s", "energy_j", "flops"):
                row[k] += o[k] or 0.0
            bound = ":".join(o["bound_by"].split(":")[:2])
            row["bound"][bound] = row["bound"].get(bound, 0.0) + o["time_s"]
            for k, v in o["terms_s"].items():
                row["terms_s"][k] = row["terms_s"].get(k, 0.0) + v
        out["kinds_of_op"] = kinds
        out["mapper"] = seen[-1][1]["contraction_mapper"]
    CACHE.mkdir(parents=True, exist_ok=True)
    held.write_bytes(pickle.dumps(out))
    return out
