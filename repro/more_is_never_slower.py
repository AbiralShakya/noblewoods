"""Does more hardware ever make the chip slower? One chip, one change at a time, with ``compute.arrays.in_use: best``.

    python repro/more_is_never_slower.py --workers 8            # 2 models x 1 and 16 users; about 15 minutes
    python repro/more_is_never_slower.py --table                # what has been run

The chip is nw45_vlsr_realistic with 128x64 arrays (four of them), one HBM stack (two for Qwen4-35B-A3B), 4 MiB of shared and 2 MiB of local SRAM.
Every step is run with each number of arrays in use that the option would try, so the table also shows what the chip does
without the option (every array in use, the base design's SRAM regions).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS, USERS, CONTEXT = ("qwen3_8b", "qwen4_35b_a3b"), (16, 1), 4096
SIZE = "hardware.tiers.{}.size"
CHANGES = {"as it is": {}, "5 arrays": {"arrays": 5}, "6 arrays": {"arrays": 6}, "local SRAM 4 MiB": {"local": "4MiB"},
           "shared SRAM 8 MiB": {"sram": "8MiB"}, "twice the HBM stacks": {"stacks": 2}, "bus twice as wide": {"bus": 32768}}


STACKS = {"qwen3_8b": 1, "qwen4_35b_a3b": 2}       # the second model's 41 GB lookup table does not fit beside its weights on one


def chip(change, model):
    import yaml
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text())
    arrays = spec["compute"]["arrays"]
    arrays.update(shape=[128, 64], count=change.get("arrays", 4), bus_bytes_per_cycle=change.get("bus", 16384), in_use="best")
    arrays["weight_load"]["rows_per_cycle"] = 16
    spec["memory"]["hbm"]["stacks"] = change.get("stacks", 1) * STACKS[model]
    spec["choices"]["attention_folds"] = "overlapped"
    spec["accuracy"] = {"use": "corrected", "fused_stages": "in_series"}
    spec["overrides"] = {**(spec.get("overrides") or {}), SIZE.format("local"): change.get("local", "2MiB"),
                         SIZE.format("sram"): change.get("sram", "4MiB")}
    return spec


def one(task):
    from vlsr.chipspec import arrays_in_use, compile_chip
    from vlsr.chipspec.runner import evaluate, hardware_spec
    name, model, users, count = task
    built = compile_chip(chip(CHANGES[name], model))
    path = str(ROOT / "data/models" / model / "config.json")
    if count == "today":                        # without the option: every array, the base design's regions
        edits = {k: v for k, v in built.design_edits.items() if k != "arrays_in_use"}
        from dataclasses import replace
        part = replace(built, design_edits=edits)
    else:
        part = arrays_in_use._with(built, count)
    try:
        row = evaluate(part, path, users, CONTEXT)
        hw = hardware_spec(part, path, users, CONTEXT)
        clock = next(u.freq_ghz for u in hw.compute if u.kind == "systolic")
    except ValueError as error:
        row, clock = {"error": str(error)}, None
    return {"change": name, "model": model, "users": users, "in_use": count, "tokens_per_s": row.get("tokens_per_s"),
            "mj_per_token": row.get("energy_j_per_token") and 1e3 * row["energy_j_per_token"], "clock_ghz": clock,
            "error": None if row.get("tokens_per_s") else str(row.get("error"))[:300]}


def tasks():
    from vlsr.chipspec.arrays_in_use import counts
    for users in USERS:
        for model in MODELS:
            for name, change in CHANGES.items():
                for count in ("today", *counts(change.get("arrays", 4))):
                    yield name, model, users, count


def table(rows):
    best, today = {}, {}
    for r in sorted(rows, key=lambda r: r["in_use"] == "today"):
        key = r["model"], r["users"], r["change"]
        if r["in_use"] == "today":
            today[key] = r              # the option also tries this one: every array, the base design's regions
        if r["tokens_per_s"] and r["tokens_per_s"] > best.get(key, {"tokens_per_s": 0})["tokens_per_s"]:
            best[key] = r
    broken = 0
    print("| Model | Users | Change | Today, tok/s | Best, tok/s | Arrays in use | Against no change |\n|---|---:|---|---:|---:|---:|---:|")
    for model in MODELS:
        for users in sorted(USERS):
            base = best.get((model, users, "as it is"))
            for name in CHANGES:
                b, t = best.get((model, users, name)), today.get((model, users, name)) or {}
                if not b or not base or "mm²" in (t.get("error") or ""):        # the die must hold every array, idle or not
                    print(f"| {model} | {users} | {name} | {t.get('error') or 'not run'} | | | |")
                    continue
                gain = b["tokens_per_s"] / base["tokens_per_s"] - 1
                broken += gain < -1e-9
                print(f"| {model} | {users} | {name} | {t.get('tokens_per_s') or 0:.2f} | {b['tokens_per_s']:.2f} | {'all, base regions' if b['in_use'] == 'today' else b['in_use']} | "
                      f"{gain:+.4%}{' **slower**' if gain < -1e-9 else ''} |")
    print(f"\n{broken} cases are slower with more hardware.")
    return broken


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--out", type=Path, default=ROOT / "docs/results/more_is_never_slower.jsonl")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    done = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    if not args.table:
        have = {(r["change"], r["model"], r["users"], r["in_use"]) for r in done}
        todo = [t for t in tasks() if t not in have]
        with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=4) as pool, open(args.out, "a") as sink:
            for row in pool.imap_unordered(one, todo):
                done.append(row)
                sink.write(json.dumps(row) + "\n")
                sink.flush()
    return 1 if table(done) else 0


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT)]
    raise SystemExit(main())
