"""Keep the operation lists that the studies in this folder read.

usage: python repro/architecture_review/points.py [JOBS] [NAME ...]      about a minute a point; finished points are skipped
Output: runs/<name>.json.gz: tokens/s, energy, and each operation's time, terms and bytes"""
import copy
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT)]
MODELS = {"qwen4": ROOT / "examples/chips/qwen4_35b_a3b_config.json", "qwen3_8b": ROOT / "examples/chips/qwen3_8b_config.json"}
CHIPS = ROOT / "examples/chips"


def chip(name):
    """A chip file, with this study's edits after a plus sign."""
    base, *edits = name.split("+")
    spec = yaml.safe_load((CHIPS / f"{base}.yaml").read_text())
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    if isinstance(spec.get("accuracy"), str):
        spec["accuracy"] = {"use": spec["accuracy"]}
    for e in edits:
        if e == "128":
            spec["compute"]["arrays"].update(count=4, shape=[128, 64], weight_load={"rows_per_cycle": 16, "mode": "broadcast"})
        elif e.startswith("hbm"):
            spec["memory"]["hbm"]["stacks"] = int(e[3:])
        elif e == "tiles":
            spec["compute"]["arrays"]["weight_load"] = {"rows_per_cycle": 32, "mode": "broadcast"}
            spec["accuracy"]["weight_load"] = "dot_tiles"
        elif e[0] == "v" and e[1:].isdigit():
            spec["compute"]["vector"]["banks_per_array"] = int(e[1:]) * 8 // spec["compute"]["arrays"]["count"]      # vN: N x 8 banks on the chip
        elif e[0] == "a" and e[1:].isdigit():
            spec["compute"]["arrays"]["count"] = int(e[1:])
        elif e == "att":
            spec["choices"]["attention_folds"] = "overlapped"
            spec["accuracy"]["fused_stages"] = "in_series"
        elif e in ("gap", "gap512"):
            spec["accuracy"]["hbm_refresh_gap"] = "counted_512k" if e == "gap512" else "counted"
        elif e.startswith("sram"):
            spec.setdefault("overrides", {})["hardware.tiers.sram.size"] = f"{int(e[4:])}MiB"
        else:
            raise SystemExit(f"unknown edit {e}")
    spec["chip"] = name.replace("+", "_")
    return spec


def point(name):
    """name: CHIP[+edit...]:MODEL:BATCH"""
    from vlsr.chipspec import compile_chip
    out = HERE / "runs" / (name.replace(":", "__") + ".json.gz")
    if out.exists():
        return name, "kept"
    c, model, batch = name.split(":")
    try:
        r = compile_chip(copy.deepcopy(chip(c))).evaluate(str(MODELS[model]), int(batch), 4096, keep_ops=True)
    except ValueError as e:
        r = {"error": str(e)[:600]}
    keep = ("name", "kind", "units", "time_s", "bound_by", "terms_s", "bytes_by_level", "energy_by_component", "flops")
    row = {k: r.get(k) for k in ("tokens_per_s", "energy_j_per_token", "step_time_s", "error", "energy_j_per_token_by_component", "dies", "power_w",
                                 "interposer_outline_mm2")}
    row["ops"] = [{k: o[k] for k in keep if k in o} for o in r.get("ops") or ()]
    out.write_bytes(gzip.compress(json.dumps(row, default=str).encode(), mtime=0))
    return name, row["tokens_per_s"] or row["error"]


def load(name):
    d = json.loads(gzip.decompress((HERE / "runs" / (name.replace(":", "__") + ".json.gz")).read_bytes()))
    if not d["ops"]:
        raise SystemExit(f"{name}: {d['error']}")
    return d


REAL = "nw45_vlsr_realistic"
NAMES = [f"{REAL}{e}:qwen4:{b}" for b in (16, 1, 64) for e in ("", "+128")] + \
        [f"{c}{e}:qwen3_8b:{b}" for b in (16, 1) for c in (REAL, "nw45_vlsr") for e in ("", "+hbm1")]

if __name__ == "__main__":
    (HERE / "runs").mkdir(exist_ok=True)
    names = sys.argv[2:] or NAMES
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        for f in as_completed([pool.submit(point, n) for n in names]):
            print(*f.result(), flush=True)
