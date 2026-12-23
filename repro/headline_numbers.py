"""The numbers the README, the quickstart and the chip files quote, from one command, and a table of what a change did to them.

    python repro/headline_numbers.py run data/results/headline_numbers.json --workers 8     # about 25 minutes on 16 cores; stop and rerun to resume
    python repro/headline_numbers.py run OUT.json --only nw45_vlsr_realistic --phases decode
    python repro/headline_numbers.py table BEFORE.json AFTER.json                           # Markdown, only the rows that moved unless --all
    python repro/headline_numbers.py quoted data/results/headline_numbers.json              # every quoted number that no longer matches

Speed and energy are ``vlsr roofline``'s, of the chips that run the step, at 4,096 tokens of context and in the format each run prints. A step that is refused is kept with its reason."""
import argparse
import json
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OURS = ("nw45_vlsr_realistic", "nw45_vlsr_realistic_128", "nw45_vlsr2")
PUBLISHED = ("nvidia_a100_sxm4_80gb", "nvidia_h100_sxm", "nvidia_b200", "amd_mi300x")
MODELS = ("qwen3_8b", "qwen4_35b_a3b")
INT8 = {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"}
POINTS = (("decode", 1), ("decode", 16), ("decode", 64), ("prefill", 1), ("train_fwd", 1), ("train_bwd", 1))


def point(job, folder=None, precision=None):
    chip, model, phase, batch, context = job
    warnings.simplefilter("ignore")
    from vlsr.roofline import roofline_report
    path = Path(folder or ROOT / "examples" / "chips") / f"{chip}.yaml"
    try:
        found = roofline_report(str(ROOT / "data" / "models" / model / "config.json"), str(path) if path.exists() else chip, phase=phase, batch=batch, context=context,
                                **({"precision": precision} if precision and phase in ("decode", "prefill") else {}))
    except ValueError as error:
        return job, {"refused": str(error)[:300]}
    s = found["summary"]
    return job, {"tokens_per_s": s["tokens_per_s"], "j_per_token": s["j_per_token"], "power_w": s["power_w"], "step_s": s["step_time_s"],
                 "formats": (found.get("hooks") or {}).get("precision")}


def key(job):
    return "|".join(map(str, job))


def run(args):
    out = Path(args.file)
    held = json.loads(out.read_text()) if out.exists() else {}
    chips = args.only or (*OURS, *PUBLISHED)
    jobs = [(c, m, p, b, args.context) for c in chips for m in (args.models or MODELS) for p, b in POINTS if not args.phases or p in args.phases]
    jobs = [job for job in jobs if key(job) not in held]
    jobs.sort(key=lambda job: (job[0] not in ("nw45_vlsr2",), job[2] == "decode"))       # the slow ones first
    with ProcessPoolExecutor(args.workers) as pool:
        for done in as_completed([pool.submit(point, job, args.chips, INT8 if args.int8 else None) for job in jobs]):
            job, row = done.result()
            held[key(job)] = row
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(held, indent=1, sort_keys=True) + "\n")
            print(key(job), row.get("tokens_per_s"), row.get("refused", "")[:90], flush=True)


def said(row):
    if row is None:
        return "not run"
    if "refused" in row:
        return "does not fit" if re.search(r"fits in no|B free|does not fit|needs [\d.,]+ GB", row["refused"]) else "refused"
    four = lambda x: f"{x:,.0f}" if x >= 1000 else f"{x:.4g}"
    energy = "" if row["j_per_token"] is None else f", {four(1e3 * row['j_per_token'])} mJ"
    return f"{four(row['tokens_per_s'])}{energy}"


def table(args):
    before, after = (json.loads(Path(f).read_text()) for f in (args.before, args.after))
    print("| Chip | Model | Step | Before: tokens/s, energy a token | After | Speed | Energy |\n|---|---|---|---:|---:|---:|---:|")
    order = lambda k: ([*OURS, *PUBLISHED].index(k.split("|")[0]) if k.split("|")[0] in (*OURS, *PUBLISHED) else 99, k.split("|")[1], [p for p, _ in POINTS].index(k.split("|")[2]), int(k.split("|")[3]))
    same = 0
    for k in sorted(set(before) & set(after), key=order):
        a, b = before[k], after[k]
        chip, model, phase, batch, _ = k.split("|")
        if said(a) == said(b) and not args.all:
            same += 1
            continue
        ratio = lambda name: f"x {b[name] / a[name]:.3f}" if a.get(name) and b.get(name) else ""
        print(f"| `{chip}` | {model} | {phase}, {batch} | {said(a)} | {said(b)} | {ratio('tokens_per_s')} | {ratio('j_per_token')} |")
    print(f"\n{same} of {len(set(before) & set(after))} points are the same to four digits.")


# file -> [(what the text says, as a pattern with one or two groups, point, fields)]. The pattern is the check: a number that moves makes the line go red with its new value.
QUOTED = json.loads((ROOT / "repro" / "headline_quoted.json").read_text()) if (ROOT / "repro" / "headline_quoted.json").exists() else []


def quoted(args):
    held, bad = json.loads(Path(args.file).read_text()), 0
    for row in QUOTED:
        text = (ROOT / row["file"]).read_text(encoding="utf-8")
        found = re.search(row["pattern"], text)
        now = held.get(row["point"]) or {}
        if not found:
            bad += 1
            print(f"{row['file']}: the text no longer reads {row['pattern']!r}")
            continue
        for shown, (field, scale) in zip(found.groups(), row["fields"]):
            value, digits = now.get(field), len(shown.split(".")[1]) if "." in shown else 0
            fresh = None if value is None else f"{value * scale:,.{digits}f}"
            if fresh is None or fresh.replace(",", "") != shown.replace(",", ""):
                bad += 1
                print(f"{row['file']}: {found.group(0)!r} is now {fresh} ({row['point']}, {field})")
    print(f"{len(QUOTED)} quotations, {bad} out of date")
    return 1 if bad else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("file")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--only", nargs="*")
    r.add_argument("--models", nargs="*")
    r.add_argument("--phases", nargs="*")
    r.add_argument("--context", type=int, default=4096)
    r.add_argument("--chips", metavar="DIR", help="chip files to use in place of examples/chips: an earlier version, for the table")
    r.add_argument("--int8", action="store_true", help="state INT8 weights and products and a BF16 cache in decode and prefill, for published chips")
    t = sub.add_parser("table")
    t.add_argument("before")
    t.add_argument("after")
    t.add_argument("--all", action="store_true")
    q = sub.add_parser("quoted")
    q.add_argument("file")
    a = p.parse_args()
    sys.exit({"run": run, "table": table, "quoted": quoted}[a.what](a))
