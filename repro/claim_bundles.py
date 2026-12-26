"""The bundles behind the project's main claims: bundles/<chip>.<model>.b<users>, and bundles/README.md, one table of them.

usage: python repro/claim_bundles.py [--workers 2] [--only TEXT]      about 25 minutes on 2 cores; needs AccelForge
       python repro/claim_bundles.py --table                          only the table, from the bundles that are there"""
import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FOLDER = ROOT / "bundles"


def group(names):
    """One model at one number of users on every chip, in one process: the reference's step is run once."""
    warnings.simplefilter("ignore")
    from vlsr import bundle
    for name in names:
        bundle.write(FOLDER / name, bundle.make(bundle.experiments()[name], name=name))
        print(name, flush=True)


def value(held, quantity):
    return next((q["value"] for q in held["quantities"] if q["quantity"] == quantity), None)


def table():
    from vlsr.bundle import experiments
    held = {name: json.loads((FOLDER / name / "bundle.json").read_text()) for name in experiments() if (FOLDER / name / "bundle.json").exists()}
    by = {tuple(b["experiment"][k] for k in ("chip", "model", "batch")): b for b in held.values()}
    lines = ["# Bundles", "", "One folder an experiment, made by `python repro/claim_bundles.py`. What is in one: [docs/BUNDLES.md](../docs/BUNDLES.md). Run one again and compare every number: "
             "`vlsr bundle --check bundles/NAME`.", "",
             "Generating text at 4,096 tokens of context, INT8 with a BF16 cache, 25 C. Speed and energy are estimates, the floor is a floor. *Same traffic*: both chips get a batch at the pace of the "
             "slower one, and the one that waits pays leakage and memory standby. The last column is the share of the step that the analytic mapper planned although AccelForge is installed: work of the arrays, and work of the vector lanes.", "",
             "| Model | Users | Chip | tokens/s | Over `nw45_vlsr_realistic` | Floor, share of the step | mJ a token, never idle | Same traffic | `nw45_vlsr_realistic` then | Share of the step not planned by AccelForge |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (chip, model, users), b in by.items():
        base = by.get((b["experiment"]["reference"], model, users))
        e = b["energy"]
        mj = lambda v: "" if v is None else f"{v * 1e3:,.1f}"
        ratio = "" if base is None else f"{value(b, 'tokens_per_s') / value(base, 'tokens_per_s'):.3f}"
        other = sum(r["share_of_time"] for r in b["mapper"]["used"] if r["mapper"] != "accelforge" and r["work"] == "arrays")
        lines.append(f"| {model} | {users} | [`{chip}`]({b['name']}/README.md) | {value(b, 'tokens_per_s'):,.1f} | {ratio} | {value(b, 'time_floor_s') / value(b, 'step_time_s'):.0%} | {mj(e['busy_j_per_token'])} | "
                     f"{mj(e.get('same_traffic_j_per_token'))} | {mj(e.get('reference_same_traffic_j_per_token'))} | {other:.0%} arrays, {sum(r['share_of_time'] for r in b['mapper']['used'] if r['work'] == 'vector'):.0%} vector |")
    engines = {(b["engine"]["behaviour"], b["engine"]["source_sha256"][:12], str(b["mapper"]["default_for_arrays"])) for b in held.values()}
    lines += ["", "Engine: " + "; ".join(f"behaviour {a}, source {s}, {m}" for a, s, m in sorted(engines)) + (". **More than one engine: make them all again.**" if len(engines) > 1 else ".")]
    (FOLDER / "README.md").write_text("\n".join(lines) + "\n")
    return len(engines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", default="")
    p.add_argument("--table", action="store_true")
    a = p.parse_args()
    FOLDER.mkdir(exist_ok=True)
    if not a.table:
        from vlsr.bundle import experiments
        from vlsr.design import missing_mapper_note
        if missing_mapper_note():
            sys.exit(missing_mapper_note())
        names = sorted((n for n in experiments() if a.only in n), key=lambda n: (experiments()[n]["model"], experiments()[n]["batch"]))
        with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as pool:
            for done in as_completed([pool.submit(group, list(g)) for _, g in groupby(names, key=lambda n: (experiments()[n]["model"], experiments()[n]["batch"]))]):
                done.result()
    sys.exit(0 if table() == 1 else "the bundles come from more than one engine")
