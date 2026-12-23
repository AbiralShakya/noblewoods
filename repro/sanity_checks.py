"""The checks of repro/sanity_sweep.py: rows in, flags out. Each flag is (check, chip, text of the kind, point, size)."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ("chip", "model", "phase", "users", "format", "context", "variant")
SLOW = 1.005            # a step this much longer than it should be; below it is the rounding of tiles
FUSED_SHARE = 0.05      # of the kernel time, in kernels that last more than 1.15 times their slowest part
SUM = 1e-3              # parts against the whole
LOW_POWER = 0.25        # of the chip's limit, with a memory or a unit busy more than half the step
# wider -> narrower recipes that hold the rest of the product fixed (sanity_sweep.FORMATS)
NARROWER = [("bf16", "fp8"), ("bf16", "int8"), ("bf16", "w_fp8"), ("bf16", "w_int4"), ("w_fp8", "w_int4"),
            ("fp8", "nvfp4"), ("int8", "nvfp4"), ("bf16", "nvfp4"), ("bf16", "w_nvfp4"),
            *((f"recipe:{wide}", f"recipe:{narrow}") for wide, narrow in (
                ("bf16", "fp8"), ("bf16", "int8"), ("fp8", "nvfp4"), ("fp8", "mxfp4"), ("bf16", "nvfp4"),
                ("bf16", "int4-awq"), ("bf16", "nvfp4-weights"), ("int4-awq", "nvfp4")))]
# A refusal helps when it names something the reader can do. These are words of advice, not of diagnosis.
ADVICE = re.compile(r"\b(use|give|set|install|add|adjust|reduce|raise|lower|choose|try|split|run it on|needs? at least|"
                    r"state|supply|declare|select|pass|fits on|chips)\b", re.I)


def _name(row):
    return " ".join(str(row[k]) for k in KEYS if row[k] not in (None, "default"))


def _short(text):
    """A refusal with its numbers and names taken out, so the same refusal of two models counts once."""
    text = re.sub(r"'[^']*'", "'…'", text)
    text = re.sub(r"\([^()]*free[^()]*\)|\[\(.*?\)\]", "(…)", text)          # the free bytes of each level; the formats of each unit
    return re.sub(r"[\d.]+(e[+-]?\d+)?", "#", text)[:260]


def _ran(row):
    return bool(row and row.get("step_s") and "report_error" not in row)


def flags(rows):
    at = lambda row, **change: rows.get(tuple({**row, **change}[k] for k in KEYS))      # noqa: E731
    for key, row in rows.items():
        point = _name(row)
        def flag(check, text, size=0.0, detail=""):
            return {"check": check, "chip": row["chip"], "kind": text, "point": point, "size": size, "detail": detail}
        if "skipped" in row:
            continue
        if "refused" in row:
            help_ = "" if ADVICE.search(row["refused"]) else " [no advice in the text]"
            yield flag("g", f"{row['kind']}: {_short(row['refused'])}{help_}", detail=row["refused"])
            continue
        if "report_error" in row:
            yield flag("f", f"no report: {_short(row['report_error'])}", detail=row["report_error"])
            continue
        if not row.get("feasible"):
            yield flag("g", "ran, but not feasible: " + _short("; ".join(row.get("why") or ["no reason given"])),
                       detail="; ".join(row.get("why") or []))
        # b: one resource better, the rest the same
        if not row["variant"]:
            for v, better in (("hbm2x", "twice the memory bandwidth"), ("arrays2x", "twice the matrix rate"),
                              ("clock1.25x", "a clock 1.25 times as fast"), ("half_context", "half the context")):
                other = at(row, variant=v)
                if _ran(other):
                    same = other["step_s"] / row["step_s"]
                    if same > SLOW:
                        yield flag("b", f"{better} makes the step longer", same - 1, f"{same:.3f} times as long")
            for fewer, more in ((1, 16), (16, 64)):
                if row["users"] == fewer and _ran(other := at(row, users=more)):
                    r = other["tokens_per_s"] / row["tokens_per_s"] if row["tokens_per_s"] and other["tokens_per_s"] else None
                    if r is not None and r < 1 / SLOW:
                        yield flag("b", f"{row['phase']}: more users lower total tokens per second", 1 - r,
                                   f"{fewer} to {more} users: {row['tokens_per_s']:,.0f} to {other['tokens_per_s']:,.0f}")
            if row["phase"] == "prefill" and _ran(other := at(row, phase="decode")) and row["tokens_per_s"] and other["tokens_per_s"]:
                r = row["tokens_per_s"] / other["tokens_per_s"]
                if r < 1:                           # a prompt is the same work in larger batches
                    yield flag("b", "prefill gives fewer tokens per second than decode", 1 / r,
                               f"{row['tokens_per_s']:,.0f} against {other['tokens_per_s']:,.0f}; prefill bound by {row.get('bound_by')}")
            for wide, narrow in NARROWER:           # c
                if row["format"] == wide and _ran(other := at(row, format=narrow)) and other["step_s"] > SLOW * row["step_s"]:
                    r = other["step_s"] / row["step_s"]
                    yield flag("c", f"{narrow} slower than {wide}", r - 1, f"{r:.3f} times as long; {wide} bound by "
                               f"{row.get('bound_by')}, {narrow} by {other.get('bound_by')}")
        # d
        k = row["kernels"]
        if k["long_share"] > FUSED_SHARE:
            w = next((w for w in k["worst"] if w["ratio"] > 1), k["worst"][0])
            yield flag("d", f"{row['phase']}: {w['kernel']} lasts longer than 1.15 times its slowest part", k["long_share"],
                       f"{k['long_share']:.0%} of kernel time; {w['kernel']} {w['ratio']:.2f} times {w['slowest']}")
        if k["short_share"] > 1e-6:
            w = min(k["worst"], key=lambda w: w["ratio"])
            yield flag("d", f"{w['kernel']} is shorter than its slowest part", k["short_share"],
                       f"{k['short_share']:.1%} of kernel time; {w['kernel']} {w['ratio']:.3f} times {w['slowest']}")
        # e
        gap = 1 - row["kernels_cover_over_step"] - (row.get("host_s") or 0) / row["step_s"]
        if gap > SUM:                               # the host and the kernels may overlap, so only a hole is a flag
            yield flag("e", "part of the step has neither a kernel nor the host in it", gap, f"{gap:.2%} of the step")
        if row["kernels_end_over_step"] > 1 + SUM:
            yield flag("e", "kernels end after the step does", row["kernels_end_over_step"] - 1,
                       f"{row['kernels_end_over_step']:.4f} of the step")
        if row["energy_j"] and abs(row["unattributed_j"] or 0) > SUM * row["energy_j"]:
            yield flag("e", "energy parts do not add up to the step", abs(row["unattributed_j"]) / row["energy_j"],
                       f"{row['unattributed_j'] / row['energy_j']:.2%} unattributed")
        # f
        for bad in row["bad"]:
            yield flag("f", re.sub(r"\[\d+\]|=.*", "", bad) + " is negative or not a number", detail=bad)
        if row["energy_j"] is None:
            why = next(iter((row.get("missing") or {}).get("step_energy") or ["no reason given"]))
            yield flag("f", f"no energy: {why}")
        if row.get("free"):
            yield flag("f", f"bytes that cost no energy: {', '.join(sorted(row['free']))}")
        # h
        for what, use in row["use"].items():
            if use > 1 + 1e-6 and not row["variant"]:       # the report reads the declared peak, not the sweep's scaled one
                yield flag("h", f"{what} above its peak", use - 1, f"{use:.1%} of peak")
        limit = row.get("power_limit_w") or row.get("tdp_w")
        if row["power_w"] and limit:
            r = row["power_w"] / limit
            busiest = max(row["use"].items(), key=lambda kv: kv[1], default=("", 0.0))
            if r > 1 + 1e-3:
                yield flag("h", "power above the limit", r - 1, f"{row['power_w']:.0f} W of {limit:.0f} W")
            elif r < LOW_POWER and busiest[1] > 0.5:
                yield flag("h", f"{row['phase']}: power under a quarter of the limit at full load", 1 - r,
                           f"{row['power_w']:.0f} W of {limit:.0f} W with {busiest[0]} at {busiest[1]:.0%}")


TITLES = {"b": "More of something makes it slower", "c": "A narrower format is slower",
          "d": "Kernels against their slowest part", "e": "Parts against the whole", "f": "Zeros and missing values",
          "g": "Refusals", "h": "Peaks and power"}


def report(rows, *, every=False):
    ran = sum(_ran(r) for r in rows.values())
    refused = sum("refused" in r for r in rows.values())
    skipped = sum("skipped" in r for r in rows.values())
    print(f"{len(rows)} points: {ran} ran, {refused} refused, {skipped} not run because fewer users already did not fit\n")
    groups = defaultdict(list)
    for f in flags(rows):
        groups[f["check"], f["kind"]].append(f)
    for check, title in TITLES.items():
        mine = sorted(((k, v) for k, v in groups.items() if k[0] == check), key=lambda kv: -len(kv[1]))
        print(f"({check}) {title}: {sum(len(v) for _, v in mine)} flags of {len(mine)} kinds")
        for (_, kind), found in mine:
            chips = defaultdict(int)
            for f in found:
                chips[f["chip"]] += 1
            worst = max(found, key=lambda f: f["size"])
            print(f"  {len(found):4d}  {kind}\n        on {', '.join(f'{c} ({n})' for c, n in chips.items())}\n"
                  f"        worst: {worst['point']}: {worst['detail'][:300]}")
            if every:
                for f in found:
                    print(f"          {f['point']}: {f['detail'][:200]}")
        print()
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# a: the weights a model holds, against the checkpoint it names

def weights():
    """Bytes of every bundled model as the simulator loads it, in the checkpoint's own formats, against the checkpoint."""
    from sanity_sweep import ROOT, models
    from vlsr.run import make_scenario
    from workloads.builders import build_workload, workload_param_count
    from workloads.hf import load_config
    published = json.loads((HERE / "sanity_benchmarks.json").read_text())["checkpoints"]
    out = []
    for name, entry in models().items():
        path = ROOT / entry["path"]
        workload = build_workload(load_config(str(path)), make_scenario("decode", 1, 128, None))
        held = {a.tensor.name: a.tensor.bytes for op in workload.ops for a in op.accesses
                if a.tensor.cls in ("weight", "embedding_table")}
        totals = path.with_name("checkpoint_totals.json")
        text = json.loads(totals.read_text())["groups"]["text"] if totals.exists() else published[name]
        out.append({"model": name, "params": workload_param_count(workload), "bytes": sum(held.values()),
                    "published_params": text["params"], "published_bytes": text["bytes"]})
    return out


def print_weights():
    print("(a) Weights in the checkpoint's own formats, text model only (no vision tower, no draft layers)")
    for r in weights():
        off = r["bytes"] / r["published_bytes"] - 1
        print(f"  {'FLAG' if abs(off) > 0.005 else '  ok'}  {r['model']:28s} {r['bytes'] / 1e9:9.3f} GB against "
              f"{r['published_bytes'] / 1e9:9.3f} GB ({off:+.2%}); {r['params'] / 1e9:.3f} against "
              f"{r['published_params'] / 1e9:.3f} billion parameters")
    print()


# ---------------------------------------------------------------------------------------------------------------------
# i: public benchmarks

def serving_rate(chip, model, fmt, given, out, share=0.9, most=2048, users=None, counts_prompt=False, kv_cache="fp8"):
    """Output tokens per second of a server kept full: every sequence in flight takes one decode step per token, and each
    request also takes its share of the chip for its prompt. Sequences in flight: what ``share`` of the memory holds
    beside the weights at the mean length, at most ``most`` (the benchmark's own batch limit), unless ``users`` states them.
    Nothing is fitted."""
    from sanity_sweep import _task
    recipe = fmt if kv_cache == "bf16" else f"{fmt}_kv8"
    length = given + out // 2
    one = _task((chip, model, "decode", 1, recipe, length, None))
    if "refused" in one:
        return {"refused": one["refused"]}
    held = one["held_bytes"]
    level = max((k.split("@")[1] for k in held), key=lambda lv: sum(b for k, b in held.items() if k.endswith(lv)))
    cache = sum(b for k, b in held.items() if k.startswith("kv_cache"))
    weights_ = sum(b for k, b in held.items() if not k.startswith("kv_cache"))
    users = users or max(1, min(most, int((share * one["capacity"][level] - weights_) / cache)))
    many = _task((chip, model, "decode", users, recipe, length, None))
    while "refused" in many and users > 1:                  # staging and scratch space also take room
        users = int(users * 0.95)
        many = _task((chip, model, "decode", users, recipe, length, None))
    prompt = _task((chip, model, "prefill", 8, recipe, given, None))
    if "refused" in many or "refused" in prompt:
        return {"refused": many.get("refused") or prompt.get("refused")}
    a_request = out * many["step_s"] / users + prompt["step_s"] / 8
    return {"users": users, "tokens_per_s": (out + given * counts_prompt) / a_request, "decode_step_ms": many["step_s"] * 1e3,
            "prompt_ms": prompt["step_s"] / 8 * 1e3, "power_w": many["power_w"]}


def benchmark_rows():
    data = json.loads((HERE / "sanity_benchmarks.json").read_text())
    from sanity_sweep import _task
    for b in data["serving"]:
        yield b, serving_rate(b["chip"], b["model"], b["format"], b["input"], b["output"],
                              **{k: b[k] for k in ("users", "counts_prompt", "kv_cache") if k in b})
    for b in data["training"]:
        row = _task((b["chip"], b["model"], "train", b["users"] or 1, b["format"], b["context"], None))
        yield b, ({"refused": row["refused"]} if "refused" in row else
                  {"tokens_per_s": row["tokens_per_s"], "power_w": row["power_w"]})


def print_benchmarks(out=None):
    print("(i) Against published throughput. A server kept full is one decode step per token shared by the sequences in "
          "flight,\n    plus each request's prompt; no launch, scheduling or tokenizer time, so it should read high.")
    for b, r in benchmark_rows():
        where = f"{b['chip']} {b['model']} {b['format']} " + (f"{b['input']} in {b['output']} out" if "input" in b else
                                                              f"train {b['users'] or 1} x {b['context']}")
        if "refused" in r:
            print(f"  FLAG  {where}: published {b['tokens_per_s']:,}; refused: {r['refused'][:200]}", flush=True)
        else:
            ratio = r["tokens_per_s"] / b["tokens_per_s"]
            print(f"  {'  ok' if 0.5 <= ratio <= 2 else 'FLAG'}  {where}: {r['tokens_per_s']:,.0f} against {b['tokens_per_s']:,} "
                  f"({ratio:.2f} times)  {b['source']}", flush=True)
        if out:
            with open(out, "a") as sink:
                sink.write(json.dumps({**b, "simulated": r}) + "\n")
    print()
