"""One chip, its parts run against each other: the layout's clock into the step and the memory replay, the stalls back into the step (docs/results/closed_loop.md).

    python repro/closed_loop/loop.py run       Ramulator replays at each clock -> replays.json; minutes. Needs physical/ramulator/install.sh once
    python repro/closed_loop/loop.py           the tables, from replays.json and one engine step a chip

The steps are simulations by this repository's engine, the stalls by Ramulator, two of the clocks come from layouts. No chip exists."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "repro/what_if"), str(ROOT / "repro/fixed_area")]
ENGINE_NS = 6.0248                    # the engine's slow clock of both chips
CLOCKS = {"engine": ENGINE_NS, "INT8 slices, routed": 6.30, "one more register": 6.80, "BF16 cell, routed": 8.35, "vector lane today": 10.77}
BUFFERS = (256, 512, 768)
CHIPS = {"base": "baseline", "D": "the split"}
OFF_CLOCK = ("memory:hbm", "link:hbm_attachment", "hbm_refresh")          # these run on the memory's own time


def replay_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("hbm_replay_run", ROOT / "repro/hbm_replay/run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def replays():
    r = replay_module()
    r.os.cpu_count = lambda: int(os.environ.get("JOBS", 4))
    given, lines, names = json.loads((ROOT / "repro/hbm_replay/inputs.json").read_text()), [], []
    for clock, ns in CLOCKS.items():
        data = {c: {**given[c], "clock_ghz": 1 / ns} for c in CHIPS}
        for c in CHIPS:
            for kib in BUFFERS:
                lines.append(r.case(c, "experts", kib, data=data)); names.append((clock, c, kib))
    found, _ = r.run(lines)
    out = []
    for (clock, c, kib), f in zip(names, found):
        least = max(f["rounds"] * r.ideal(c, "experts", False), f["bytes"] / given[c]["bus_bytes_per_clock"])
        out.append({"clock": clock, "chip": c, "kib": kib, "extra": f["clocks"] / least - 1})
    (HERE / "replays.json").write_text(json.dumps(out, indent=1) + "\n")


def stretched(ops, scale, stall):
    """Seconds of a step whose die runs ``scale`` times slower; experts wait ``stall`` of their own time for weights in place of the engine's refresh."""
    total, flipped = 0.0, []
    for o in ops:
        die = max((v for k, v in o["terms_s"].items() if k not in OFF_CLOCK), default=0.0) * scale
        off = max((v for k, v in o["terms_s"].items() if k in OFF_CLOCK[:2]), default=0.0)
        refresh = o["terms_s"].get("hbm_refresh", 0.0)
        rest = max(o["time_s"] - max(die / scale, off) - refresh, 0.0) * scale
        if off > die and off > 1e-6:
            flipped.append(o["name"])
        total += max(die, off) * (1 + stall) + rest if "experts." in o["name"] and refresh else max(die, off) + refresh + rest
    return total, flipped


def tables():
    import what_if
    stalls = {(r["clock"], r["chip"], r["kib"]): r["extra"] for r in json.loads((HERE / "replays.json").read_text())}
    with ProcessPoolExecutor(2) as pool:
        steps = {n: a["operations"]["by_name"] for n, a in pool.map(what_if.step, [(n, "qwen4_35b_a3b", 16) for n in CHIPS.values()])}
    rows = []
    for clock, ns in CLOCKS.items():
        for c, name in CHIPS.items():
            for kib in BUFFERS:
                t, flipped = stretched(steps[name], ns / ENGINE_NS, stalls[clock, c, kib])
                rows.append({"clock": clock, "ns": ns, "chip": c, "kib": kib, "extra": stalls[clock, c, kib], "tokens_per_s": 16 / t, "memory_binds": flipped})
    (HERE / "loop.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("| Clock, ns | KiB | baseline: extra clocks, tokens/s | the split: extra clocks, tokens/s | ratio |\n|---|---:|---:|---:|---:|")
    for clock, ns in CLOCKS.items():
        for kib in BUFFERS:
            b, d = ([r for r in rows if (r["clock"], r["chip"], r["kib"]) == (clock, c, kib)][0] for c in CHIPS)
            print(f"| {clock}, {ns:.2f} | {kib} | {100 * b['extra']:.1f}%, {b['tokens_per_s']:.1f} | {100 * d['extra']:.1f}%, {d['tokens_per_s']:.1f} | {d['tokens_per_s'] / b['tokens_per_s']:.2f} |")
    print("operations that memory binds:", sorted({n for r in rows for n in r["memory_binds"]}) or "none")
    return rows


if __name__ == "__main__":
    replays() if sys.argv[1:] == ["run"] else tables()
