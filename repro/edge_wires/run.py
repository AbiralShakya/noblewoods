"""Chips priced with the bus counted from the memory stacks (accuracy.bus_edge) and on a die of stated outline (docs/results/edge_wires.md).

    python repro/edge_wires/run.py published     the chip files the README quotes, now and with the new count
    python repro/edge_wires/run.py sizes         docs/results/die_size.md: every chip the count touches
    python repro/edge_wires/run.py nodes         docs/results/split_by_node.md: the best chips at 7 nm and at 5 nm on the small die
    python repro/edge_wires/run.py tables        this page's tables from the stored rows

Two workers; every point is kept as it ends (~/.cache/vlsr/edge_wires), so it resumes. Simulations by this repository's engine; no chip exists."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import re
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = Path.home() / ".cache/vlsr/edge_wires"
os.environ["FIXED_AREA_CACHE"] = str(CACHE / "steps")
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area"), str(ROOT / "repro/die_size")]
warnings.simplefilter("ignore")
MODELS = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B", "muse_glimmer_30b": "Muse Glimmer 30B"}
WIDE, TALL = [32.3, 26.0], [26.0, 32.3]          # 840 mm2 that one exposure prints; memory stands on the sides of the first number
NEW = {"bus_edge": "stacks"}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def with_edge(spec, count="stacks", outline=None):
    stated = spec.get("accuracy")
    if count:
        spec["accuracy"] = {**({"use": "corrected"} if stated in (None, "corrected") else stated), "bus_edge": count}
    if outline:
        spec["floorplan"]["outline_mm"] = outline
    return spec


def kept(job, make):
    held = CACHE / f"{hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:20]}.pkl"
    if not held.exists():
        row = make()
        CACHE.mkdir(parents=True, exist_ok=True)
        held.write_bytes(pickle.dumps(row))
    return pickle.loads(held.read_bytes())


# ---------------------------------------------------------------- the chip files

def published(job):
    chip, model, count, outline = job

    def make():
        import yaml
        from vlsr.roofline import roofline_report
        spec = with_edge(yaml.safe_load((ROOT / f"examples/chips/{chip}.yaml").read_text()), count, outline)
        with tempfile.TemporaryDirectory() as tmp:
            at = Path(tmp) / f"{chip}.yaml"
            at.write_text(yaml.safe_dump(spec, sort_keys=False))
            found = roofline_report(str(ROOT / f"data/models/{model}/config.json"), str(at), phase="decode", batch=16, context=4096)["summary"]
        return {"chip": chip, "model": model, "count": count, "outline": outline, "tokens_per_s": found["tokens_per_s"], "mj_per_token": 1e3 * found["j_per_token"]}
    return kept(["published", *job], make)


def published_jobs():
    out = []
    for m in ("qwen4_35b_a3b", "qwen3_8b"):
        for chip in ("nw45_vlsr_realistic", "nw45_vlsr2", "nw45_vlsr_realistic_128", "nw7_vlsr_realistic"):
            out += [(chip, m, None, None), (chip, m, "stacks", None)]
            out += [(chip, m, "outline", None)] if chip.startswith("nw7") else [(chip, m, "stacks", o) for o in (WIDE, TALL)] if not chip.endswith("128") else []
    return out


# ---------------------------------------------------------------- die_size.md

def size(job):
    row, model, outline = job

    def make():
        import chips
        spec = with_edge(chips.chip(model=model, **{k: row[k] for k in ("die", "arrays", "stacks", "ports", "load", "lanes", "regions") if k in row}), outline=outline)
        if outline:
            spec["overrides"].pop("hardware.dies.logic.area_mm2")
        p = chips.study.point((spec, model, "decode", 16))
        out = {k: v for k, v in row.items() if k in ("way", "die", "arrays", "stacks", "ports", "load", "lanes", "regions", "area")} | {"model": model, "outline": outline, "was": None if outline else row["tokens_per_s"]}
        if "refused" in p:
            return {**out, "refused": p["refused"]}
        bound = {}
        for kind in p["kinds_of_op"].values():
            for b, t in kind["bound"].items():
                bound[b] = bound.get(b, 0) + t
        edge = sum(t for b, t in bound.items() if b.split(":")[0] in ("controller", "link", "memory") and b not in ("memory:local", "memory:sram"))
        return {**out, "tokens_per_s": 16 / p["step_s"], "mj_per_token": 1e3 * p["energy_j"] / 16, "step_ms": 1e3 * p["step_s"], "idle_w": p["idle_w"], "edge_share": edge / p["step_s"], "bound_ms": {b: 1e3 * t for b, t in bound.items()}}
    return kept(["size", {k: row.get(k) for k in ("die", "arrays", "stacks", "ports", "load", "lanes", "regions")}, model, outline], make)


def size_jobs():
    """Two stacks (Qwen4-35B-A3B) and one (Qwen3-8B), as the page has them; without the layout that shares eight regions."""
    rows = [r for r in json.loads((ROOT / "repro/die_size/rows_one.json").read_text()) if "tokens_per_s" in r and "regions" not in r and r["stacks"] == {"qwen4_35b_a3b": 2, "qwen3_8b": 1}[r["model"]]]
    out = [(r, r["model"], None) for r in rows]
    for die, outlines in ((720, ([26.0, 27.692],)), (840, (TALL, WIDE))):
        out += [(r, r["model"], o) for o in outlines for r in rows if r["die"] == die and r["model"] == "qwen4_35b_a3b"]
    return out


# ---------------------------------------------------------------- split_by_node.md

def node(job):
    knobs, outline, model = job

    def make():
        study = load("split_by_node_run", ROOT / "repro/split_by_node/run.py")
        if knobs.get("node") == 5:                                         # the engine has no 5 nm wire; the study brings 7 nm's and the count
            return {**study.point((knobs, 201.64, model)), "outline": outline}
        inner = study.design
        study.design = lambda **k: with_edge(inner(**k), outline=outline)
        return {**study.point((knobs, None, model)), "die": round(outline[0] * outline[1], 2), "outline": outline}
    row = kept(["node", *job], make)
    return {k: v for k, v in row.items() if k not in ("by_name", "budget")}


def node_jobs():
    kinds = {"plain": dict(ports=32, load=8, lanes=1), "rebalanced": dict(ports=64, load=16, lanes=2)}
    counts = {(14.2, 14.2): {"plain": (8, 12, 16, 20, 24, 28), "rebalanced": (4, 8, 12, 16, 20, 23)}, (20.0, 20.0): {"plain": (16, 24, 32, 40, 48, 56), "rebalanced": (8, 12, 16, 24, 32, 48)},
              tuple(TALL): {"plain": (16, 32, 48, 64, 96, 120), "rebalanced": (8, 16, 32, 48, 64, 96)}}
    out = [(dict(arrays=a, **kinds[k]), list(o), m) for o, by in counts.items() for m in MODELS for k, some in by.items() for a in some]
    return out + [(dict(arrays=a, **kinds[k], node=5, kit="asap5", sides=2), [14.2, 14.2], m) for m in MODELS for k, some in (("plain", (32, 48, 64)), ("rebalanced", (16, 24, 32, 48, 64))) for a in some]


STUDIES = {"published": (published, published_jobs), "sizes": (size, size_jobs), "nodes": (node, node_jobs)}


def main(name):
    point, jobs = STUDIES[name][0], STUDIES[name][1]()
    rows = [None] * len(jobs)
    with ProcessPoolExecutor(2) as pool:
        futures = {pool.submit(point, j): i for i, j in enumerate(jobs)}
        for f in as_completed(futures):
            r = rows[futures[f]] = f.result()
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("chip", "way", "die", "outline", "model", "count", "arrays", "lanes", "ports", "node", "was", "tokens_per_s", "edge_share", "refused")}, flush=True)
    (HERE / f"{name}.json").write_text(json.dumps(rows, indent=0) + "\n")


def stored(name):
    return json.loads((HERE / f"{name}.json").read_text())


def change(new, old):
    return "the same" if abs(new / old - 1) < 5e-5 else f"{new:.1f} ({100 * (new / old - 1):+.2f}%)"


def tables():
    out = {}
    rows = {(r["chip"], r["model"], r["count"], str(r["outline"])): r["tokens_per_s"] for r in stored("published")}
    t = ["| 16 users, tokens/s | Model | As published | Counted from the stacks | 32.3 mm wide, 26.0 high | 26.0 wide, 32.3 high |", "|---|---|---:|---:|---:|---:|"]
    for chip in ("nw45_vlsr_realistic", "nw45_vlsr_realistic_128", "nw45_vlsr2", "nw7_vlsr_realistic"):
        for m in ("qwen4_35b_a3b", "qwen3_8b"):
            was = rows[chip, m, None, "None"]
            t.append(f"| {chip} | {MODELS[m]} | {was:.1f} | " + " | ".join(change(rows[k], was) if (k := (chip, m, "stacks", str(o))) in rows else "-" for o in (None, WIDE, TALL)) + " |")
    out["published"] = t
    rows = [r for r in stored("sizes") if "tokens_per_s" in r]
    top = lambda some: max(some, key=lambda r: r["tokens_per_s"], default=None)
    t = ["| Die, mm2 | Model | Plain: before, now | Rebalanced: before, now | Waits for the edge, before, now | Rebalanced, 26.0 mm wide |", "|---:|---|---:|---:|---:|---:|"]
    first = {(r["model"], r["way"], r["die"], r["arrays"], r["stacks"], r.get("lanes")): r for r in json.loads((ROOT / "repro/die_size/rows_one.json").read_text()) if "tokens_per_s" in r and "regions" not in r}
    for m in ("qwen4_35b_a3b", "qwen3_8b"):
        for die in sorted({r["die"] for r in rows}):
            mine = {w: [r for r in rows if (r["model"], r["die"], r["way"], r["outline"]) == (m, die, w, None)] for w in ("plain", "rebalanced")}
            old = max((r for k, r in first.items() if k[:3] == (m, "rebalanced", die) and k[4] == mine["plain"][0]["stacks"]), key=lambda r: r["tokens_per_s"])
            cells = [f"{max(r['was'] for r in mine[w]):.1f}, {top(mine[w])['tokens_per_s']:.1f}" for w in mine]
            tall = top([r for r in rows if (r["model"], r["die"], r["way"]) == (m, die, "rebalanced") and r["outline"] and r["outline"][0] == 26.0])
            t.append(f"| {die} | {MODELS[m]} | {cells[0]} | {cells[1]} | {100 * old['edge_share']:.0f}%, {100 * top(mine['rebalanced'])['edge_share']:.0f}% | {'%.1f' % tall['tokens_per_s'] if tall else '-'} |")
    out["sizes"] = t
    rows = [r for r in stored("nodes") if "tokens_per_s" in r]
    study = load("split_by_node_run", ROOT / "repro/split_by_node/run.py")
    before = [{**r, "node": r.get("node", 7)} for n in ("sweep", "nodes") for r in json.loads((ROOT / f"repro/split_by_node/{n}.json").read_text()) if "tokens_per_s" in r and r["die"]]
    t = ["| Model | Node, die mm2 | Best plain: arrays, tokens/s | Best rebalanced | Ratio | Ratio before | Plain waits for | Rebalanced waits for |", "|---|---|---:|---:|---:|---:|---|---|"]
    said = lambda r: ", ".join(f"{n} {100 * p:.0f}%" for n, p in study.share(r)[:2])
    for m in MODELS:
        for n, die, was in ((7, 202, 201.64), (5, 202, 201.64), (7, 400, 400.0), (7, 840, 840.0)):
            pick = lambda some, d: [top([r for r in some if (r["model"], r.get("node", 7), r["ports"]) == (m, n, p) and abs(r["die"] - d) < 1]) for p in (32, 64)]
            (a, b), (c, d) = pick(rows, was), pick(before, was)
            t.append(f"| {MODELS[m]} | {n} nm, {die} | {a['arrays']}, {a['tokens_per_s']:.0f} | {b['arrays']}, {b['tokens_per_s']:.0f} | {b['tokens_per_s'] / a['tokens_per_s']:.2f} | {d['tokens_per_s'] / c['tokens_per_s']:.2f} | {said(a)} | {said(b)} |")
    out["nodes"] = t
    return {k: "\n".join(v) for k, v in out.items()}


def fill(page, found):
    text = page.read_text()
    for k, v in found.items():
        text = re.sub(rf"(<!-- table:{k} -->\n).*?(<!-- end -->)", lambda m: m[1] + "\n" + v + "\n\n" + m[2], text, flags=re.S)
    page.write_text(text)


if __name__ == "__main__":
    if sys.argv[1] == "tables":
        fill(ROOT / "docs/results/edge_wires.md", tables())
        print("\n\n".join(tables().values()))
    else:
        main(sys.argv[1])
