"""Sweep the matrix array itself (vlsr/array_design.py) on nw45_vlsr at 25 C, 4,096 context unless stated.

    python tools/array_sweep.py shape --models qwen4_35b_a3b --batches 16 --jobs 3
    python tools/array_sweep.py base shape buffer dataflow n7      # everything: about 40 minutes on 4 cores
    python tools/array_sweep.py shape --phase prefill --contexts 4096 32768 --batches 1
    python tools/array_sweep.py base shape buffer dataflow tall --chip realistic --batches 16 --out docs/results/arch_arrays_realistic.json

Each point holds 32,768 int8 multipliers (65,536 for n7), 1,024 vector lanes, the SRAM, the HBM and the requested bus. One JSON row
per point is written to --out. Predictions: docs/predictions/arch_arrays.md. Results: docs/results/arch_arrays.md.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE, ROWS, IN_USE = "nw45_vlsr", 32, None             # --chip realistic: nw45_vlsr_realistic, whose loader writes 8 rows a cycle, with as many arrays at work as are fastest
MODELS = ("qwen4_35b_a3b", "qwen3_5_2b")
BATCHES = (1, 16, 64)
# name: (arrays, rows, columns, vector banks per array, lanes field). lanes x banks_per_array = 1,024 lanes in all.
SHAPES = {
    "16x16": (128, 16, 16, 1, 1024), "32x32": (32, 32, 32, 2, 512), "64x64": (8, 64, 64, 8, 128), "128x128": (2, 128, 128, 8, 128),
    "32x64": (16, 32, 64, 4, 256), "32x128": (8, 32, 128, 8, 128), "64x32": (16, 64, 32, 4, 256), "64x128": (4, 64, 128, 8, 128),
    "128x32": (8, 128, 32, 8, 128), "128x64": (4, 128, 64, 8, 128), "128x256": (1, 128, 256, 8, 128),
    "256x32": (4, 256, 32, 8, 128), "256x128": (1, 256, 128, 8, 128)}
BUFFERS = {
    "16 rows": {"rows_per_cycle": 16, "mode": "broadcast"},
    "8 rows": {"rows_per_cycle": 8, "mode": "broadcast"}, "4 rows": {"rows_per_cycle": 4, "mode": "broadcast"},
    "1 row": {"mode": "shift_chain"}, "double": {"rows_per_cycle": 32, "mode": "broadcast", "buffer": "double"},
    "single": {"rows_per_cycle": 32, "mode": "broadcast", "buffer": "single"}}


def chip(count, rows, columns, banks=8, lanes=128, bus=16384, load=None, **arrays):
    spec = yaml.safe_load((ROOT / f"examples/chips/{BASE}.yaml").read_text())
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    spec["compute"]["arrays"] = {"count": count, "shape": [rows, columns], "accumulator": "hand", "bus_bytes_per_cycle": bus, **arrays}
    if arrays.get("dataflow") != "output_stationary":
        spec["compute"]["arrays"]["weight_load"] = load or {"rows_per_cycle": min(ROWS, rows), "mode": "broadcast"}
    spec["compute"]["vector"] = {"lanes": lanes, "banks_per_array": banks}
    if IN_USE:
        spec["compute"]["arrays"]["in_use"] = IN_USE
    return spec


def seven(count, rows, columns):
    """Twice the multipliers at 7 nm (predictive), where 256x256 fits; twice the local SRAM and bus to match."""
    spec = chip(count, rows, columns, bus=32768)
    spec["process"] = {"node": 7}
    spec["overrides"] = {"hardware.tiers.local.size": "4MiB", "hardware.tiers.local.regions": min(8, count),
                         "hardware.tiers.local.active_banks_per_region": 512 // min(8, count)}
    return spec


def points(study):
    if study == "base":             # the chip file as it ships, at 25 C
        spec = {**yaml.safe_load((ROOT / f"examples/chips/{BASE}.yaml").read_text()), "thermal": {"mode": "fixed", "junction_c": 25}}
        if IN_USE:
            spec["compute"]["arrays"]["in_use"] = IN_USE
        return {BASE: spec}
    if study == "shape":
        return {name: chip(*s) for name, s in SHAPES.items()}
    if study == "buffer":
        return {name: chip(8, 64, 64, load=load) for name, load in BUFFERS.items()}
    if study == "dataflow":
        return {"output_stationary": chip(8, 64, 64, dataflow="output_stationary")}
    if study == "tall":             # 128 rows with a loader that keeps pace: 16 rows a cycle in place of the chip file's 8
        load = {"rows_per_cycle": 16, "mode": "broadcast"}
        return {"128x64, 16 rows": chip(4, 128, 64, load=load), "128x128, 16 rows": chip(2, 128, 128, load=load)}
    if study == "n7":
        return {"64x64 x16": seven(16, 64, 64), "128x128 x4": seven(4, 128, 128), "256x256 x1": seven(1, 256, 256)}
    raise SystemExit(f"unknown study {study!r}: base, shape, buffer, dataflow, tall, n7")


def boundary(term):
    return "compute:vpu" if term.startswith("compute:vpu") else term


def row(study, name, model, batch, result, phase="decode", context=4096):
    out = {"study": study, "design": name, "model": model, "batch": batch, "phase": phase, "context": context, "tokens_per_s": result.get("tokens_per_s"),
           "j_per_token": result.get("energy_j_per_token"), "error": result.get("error")}
    if result.get("arrays_in_use"):
        out["arrays_in_use"], out["arrays_installed"] = result["arrays_in_use"], result["arrays_installed"]
    if result.get("ops"):
        bound, kinds = {}, {}
        for op in result["ops"]:
            key = boundary(str(op["bound_by"]))
            bound[key] = bound.get(key, 0.0) + op["time_s"] * 1e3
            if "compute:mxu" in op["terms_s"]:
                kind = re.sub(r"^L\d+\.", "", op["name"])
                kinds[kind] = kinds.get(kind, 0.0) + op["time_s"] * 1e3
        out["step_ms"] = result["step_time_s"] * 1e3
        out["bound_ms"] = {k: round(v, 4) for k, v in sorted(bound.items(), key=lambda x: -x[1])}
        out["matrix_kernels_ms"] = {k: round(v, 4) for k, v in sorted(kinds.items(), key=lambda x: -x[1])}
        out["energy_mj"] = {k: round(v * 1e3, 4) for k, v in result["energy_j_per_token_by_component"].items() if v > 1e-6}
    return out


def evaluate(job):
    from vlsr.chipspec import compile_chip
    study, name, model, batch, spec, phase, context = job
    try:
        result = compile_chip(copy.deepcopy(spec)).evaluate(
            str(ROOT / f"tests/fixtures/hf_configs/{model}/config.json"), batch, context, phase, keep_ops=True)
    except ValueError as error:
        result = {"error": str(error)}
    return row(study, name, model, batch, result, phase, context)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("studies", nargs="+", help="base, shape, buffer, dataflow, tall, n7")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--batches", nargs="+", type=int, default=list(BATCHES))
    ap.add_argument("--phase", default="decode", choices=("decode", "prefill"))
    ap.add_argument("--contexts", nargs="+", type=int, default=[4096])
    ap.add_argument("--designs", nargs="+", help="only these designs of the study, e.g. 64x32 128x128")
    ap.add_argument("--chip", choices=("realistic",), help="sweep examples/chips/nw45_vlsr_realistic.yaml in place of nw45_vlsr")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    global BASE, ROWS, IN_USE
    if args.chip:
        BASE, ROWS, IN_USE = "nw45_vlsr_realistic", 8, "best"
    jobs = [(s, n, m, b, c, args.phase, k) for s in args.studies for m in args.models for k in args.contexts
            for b in args.batches for n, c in points(s).items()
            if not args.designs or n in args.designs]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for r in pool.map(evaluate, jobs):
            rows.append(r)
            top = ", ".join(f"{k} {v:.2f}" for k, v in list(r.get("bound_ms", {}).items())[:3])
            speed = f"{r['tokens_per_s']:9.1f} tok/s  {r['j_per_token']:.4f} J/token" if r["tokens_per_s"] else f"  refused: {r['error']}"
            print(f"{r['design']:>18} {r['model']:>14} {r['context'] // 1024}k b{r['batch']:<3}{speed}  ms bound by: {top}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
