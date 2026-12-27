"""Prices the chips of docs/results/die_size.md: every die size, filled both ways, on both models.

    python repro/die_size/run.py [one|two]      two workers; every priced step is kept in ~/.cache/vlsr/die_size_*, so it resumes. Writes rows_one.json or rows_two.json.

"one": the engine's rule, the whole bus crosses one side of the die. "two": a stack on each of two sides, so twice the wires cross (two-stack chips only)."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TWO = sys.argv[1:2] == ["two"] or os.environ.get("DIE_SIZE_SIDES") == "two"
if TWO:
    os.environ["DIE_SIZE_SIDES"] = "two"            # for the workers
os.environ["FIXED_AREA_CACHE"] = str(Path.home() / f".cache/vlsr/die_size_{'two' if TWO else 'one'}")
sys.path[:0] = [str(HERE)]
SIZES = (210, 400, 600, 840) if TWO else (100, 200, 210, 300, 400, 500, 600, 720, 840)
MODELS = ("qwen4_35b_a3b", "qwen3_8b")
USERS = 16


def sides():
    if TWO:
        from vlsr import fabric_routes
        fabric_routes.CROSS_SECTION_UM["m8_m10"] = (0.8, 1.6, 0.8, 1.6)


def candidates(die):
    """(way, chip arguments). Plain: as many arrays as fit. Rebalanced: as many as fit at each share of lanes."""
    out = []
    for stacks in ((2,) if TWO else (1, 2)):
        out.append(("plain", dict(stacks=stacks)))
        for lanes in ((1.5, 2.0) if TWO or die in (300, 500, 720) else (1.5, 2.0, 2.5)):
            out.append(("rebalanced", dict(stacks=stacks, ports=64, load=16, lanes=lanes)))
    return [(way, dict(die=die, **k)) for way, k in out]


def filled(job):
    """The chip with the most arrays that the engine accepts, or why there is none."""
    import chips
    sides()
    way, k = job
    most = int(k["die"] / (73 if way == "plain" else 80)) + 1
    for n in range(most, 0, -1):
        area = chips.study.area(chips.chip(arrays=n, **k))
        if "error" not in area:
            return {"way": way, **k, "arrays": n, "area": area}
    return {"way": way, **k, "arrays": 0, "refused": area["error"]}


def price(job):
    import chips
    sides()
    row, model = job
    spec = chips.chip(model=model, **{k: row[k] for k in ("die", "arrays", "stacks", "ports", "load", "lanes", "regions") if k in row})
    p = chips.study.point((spec, model, "decode", USERS))
    if "refused" in p:
        return {**row, "model": model, "refused": p["refused"]}
    edge = sum(t for kind in p["kinds_of_op"].values() for b, t in kind["bound"].items() if b.split(":")[0] in ("controller", "link", "memory") and b != "memory:local" and b != "memory:sram")
    bound = {}
    for kind in p["kinds_of_op"].values():
        for b, t in kind["bound"].items():
            bound[b] = bound.get(b, 0) + t
    return {**row, "model": model, "tokens_per_s": USERS / p["step_s"], "step_ms": 1e3 * p["step_s"], "mj_per_token": 1e3 * p["energy_j"] / USERS, "idle_w": p["idle_w"],
            "bound_ms": {b: 1e3 * t for b, t in bound.items()}, "edge_share": edge / p["step_s"]}


def main():
    out = HERE / f"rows_{'two' if TWO else 'one'}.json"
    with ProcessPoolExecutor(2) as pool:
        shapes = list(pool.map(filled, [c for die in SIZES for c in candidates(die)]))
        rows = [s for s in shapes if not s["arrays"]]
        shapes += [{**s, "regions": 8} for s in shapes if s["arrays"] > 8]          # the other layout: arrays share eight regions; the faster counts
        for r in pool.map(price, [(s, m) for m in MODELS for s in shapes if s["arrays"] and not (m == "qwen4_35b_a3b" and s["stacks"] == 1)]):
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("area", "bound_ms")}, flush=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
