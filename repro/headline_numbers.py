"""Every headline number, before and after a change of a default: six chips, two models, decode at 1, 16 and 64 users, a prompt, a forward and a backward pass, at 4,096 tokens.

    python repro/headline_numbers.py run after.jsonl [chip ...]        # one line a point, resumable; GPUs a few minutes, our arrays about an hour
    python repro/headline_numbers.py table before.jsonl after.jsonl    # Markdown, a row a point; with --moved only those that differ
    python repro/headline_numbers.py grid after.jsonl                  # Markdown, a row a chip and model: tokens/s and mJ a token

``clocks`` holds the clocks tried wherever the engine searched for one (vlsr/thermal.py), an empty list where it did not have to."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

CHIPS = {"nw45_vlsr_realistic": None, "nw45_vlsr2": None, "A100": "nvidia_a100_sxm4_80gb", "H100": "nvidia_h100_sxm", "B200": "nvidia_b200", "MI300X": "amd_mi300x"}
MODELS = {"Qwen3-8B": "qwen3_8b", "Qwen4-35B-A3B": "qwen4_35b_a3b"}
STEPS = [("decode", 1), ("decode", 16), ("decode", 64), ("prefill", 1), ("train_fwd", 1), ("train_bwd", 1)]
KEY = ("chip", "model", "phase", "batch")


def point(job):
    chip, model, phase, batch, options = job
    import vlsr.thermal as thermal
    from vlsr import api, bundled, roofline
    from vlsr.evaluate import without_assertion_replays
    clocks, search = [], thermal.select_operating_point

    def watched(*args, **kwargs):
        found = search(*args, **kwargs)
        clocks.append([trial["factor"] for trial in found[2]["clock_search"]["trials"]])
        return found

    thermal.select_operating_point = watched
    started, described = time.time(), CHIPS[chip]
    if described is None:
        described = dict(api._read(bundled.chip(chip))[0])
        if options:
            described["accuracy"] = {**(described.get("accuracy") or {}), **options}
    try:
        with without_assertion_replays():
            got = roofline.roofline_report(bundled.model(MODELS[model]), described, phase=phase, batch=batch, context=4096)["summary"]
        row = {"step_ms": got["step_time_s"] * 1e3, "mJ": None if got.get("step_energy_j") is None else got["step_energy_j"] * 1e3, "tokens_per_s": got.get("tokens_per_s"), "W": got.get("power_w")}
    except Exception as error:                                  # a model that does not fit is a result
        row = {"refused": f"{type(error).__name__}: {error}"[:240]}
    finally:
        thermal.select_operating_point = search
    return {**dict(zip(KEY, job)), "clocks": clocks, "seconds": round(time.time() - started), **row}


def read(path):
    if not os.path.exists(path):
        return {}
    with open(path) as lines:
        return {tuple(row[k] for k in KEY): row for row in map(json.loads, lines)}


def run(path, chips, options=None):
    done = read(path)
    jobs = [(c, m, phase, batch, options) for phase, batch in STEPS for m in MODELS for c in chips or CHIPS if (c, m, phase, batch) not in done]
    with ProcessPoolExecutor(2) as pool:
        for finished in as_completed([pool.submit(point, job) for job in jobs]):
            with open(path, "a") as out:
                out.write(json.dumps(finished.result()) + "\n")


def table(before, after, moved=False):
    a, b = read(before), read(after)
    lines = ["| Chip | Model | Step | Tokens/s | after | mJ a step | after |", "|---|---|---|---:|---:|---:|---:|"]
    for phase, batch in STEPS:
        for m in MODELS:
            for c in CHIPS:
                x, y = a.get((c, m, phase, batch)), b.get((c, m, phase, batch))
                if x is None or y is None or moved and all(x.get(k) == y.get(k) for k in ("step_ms", "mJ")):
                    continue
                show = lambda r, k: "does not fit" if "refused" in r else "-" if r.get(k) is None else f"{r[k]:,.4g}"
                lines.append(f"| {c} | {m} | {phase} {batch} | {show(x, 'tokens_per_s')} | {show(y, 'tokens_per_s')} | {show(x, 'mJ')} | {show(y, 'mJ')} |")
    return "\n".join(lines)


def grid(path):
    rows = read(path)

    def cell(r):
        if r is None or "refused" in r:
            return "not run" if r is None else "does not fit"
        number = lambda v: f"{v:,.0f}" if v >= 1000 else f"{v:.3g}"
        return number(r["tokens_per_s"]) + ("" if r.get("mJ") is None else f"; {number(r['mJ'] / (r['tokens_per_s'] * r['step_ms'] / 1e3))}")

    names = [f"{phase.replace('train_fwd', 'forward').replace('train_bwd', 'backward')} {batch}" for phase, batch in STEPS]
    return "\n".join(["| Chip | Model | " + " | ".join(names) + " |", "|---|---|" + "---:|" * len(STEPS)] +
                     [f"| {c} | {m} | " + " | ".join(cell(rows.get((c, m, *step))) for step in STEPS) + " |" for c in CHIPS for m in MODELS])


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or ["-h"]
    if what == "run" and rest:
        run(rest[0], rest[1:])
    elif what == "table" and len(rest) >= 2:
        print(table(rest[0], rest[1], "--moved" in rest))
    elif what == "grid" and rest:
        print(grid(rest[0]))
    else:
        print(__doc__)
