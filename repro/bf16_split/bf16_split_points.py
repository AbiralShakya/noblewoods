"""Base and split D with BF16 weights and activations, and at the BF16 cell's own period: python repro/bf16_split/bf16_split_points.py OUT.json [JOBS]   (docs/results/array_layout_bf16.md)

Simulations by this repository's engine; no chip exists. The designs are repro/fixed_area/study.py's: A, A with all 512 ports, D without its extra lanes, D without its ports, D.
Qwen4-35B-A3B in BF16 is 113 GB and two HBM4 stacks of 12 dice here hold 103: its BF16 rows, for every design alike, have stacks of 16 dice, whose timing Ramulator works out (sh physical/ramulator/install.sh, once). A period is the BF16 cell's at the slow corner, which sets the die's clock when it is the longest."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixed_area"))
import study  # noqa: E402

DESIGNS = {"A": {}, "A + ports": dict(ports=512), "A, 2 MiB shared": dict(shared=2), "A, loader, 2 MiB shared": dict(load=16, shared=2), "A, lanes, 2 MiB shared": dict(vector=20, shared=2),
           "D without its lanes": dict(ports=512, load=16, shared=2), "D without its loader": dict(ports=512, vector=20, shared=2), "D without its ports": dict(load=16, vector=20, shared=2), "D": dict(ports=512, load=16, vector=20, shared=2)}
BF16 = {f"workload.precision.{role}": "bf16" for role in ("weights", "activations", "compute")}
FORMATS = {"INT8 weights": {}, "BF16": BF16}


@contextmanager
def cell_period(ns):
    """The BF16 mesh at this period in the slow corner; the engine divides a typical clock by its corner factor. Results are kept apart from the engine's own."""
    from vlsr import array_design
    from vlsr.array_corrections import CORNER
    mesh, cache = array_design.mesh, study.CACHE

    def slower(*a, **k):
        row = dict(mesh(*a, **k))
        return {**row, "fmax_ghz": CORNER["slow"] / ns} if row["format"] == "bf16" else row
    if ns:
        array_design.mesh, study.CACHE = slower, cache / f"bf16_{ns}"
    try:
        yield
    finally:
        array_design.mesh, study.CACHE = mesh, cache


def job(j):
    name, fmt, model, batch, period = j
    s = study.design(**DESIGNS[name])
    o = {**s.get("overrides", {}), **FORMATS[fmt]}
    if fmt == "BF16" and model == "qwen4_35b_a3b":
        s["memory"]["hbm"]["stack_dice"] = 16
    if o:
        s["overrides"] = o
    with cell_period(period):
        r = study.point((s, model, "decode", batch))
    row = {"design": name, "format": fmt, "model": model, "users": batch, "period_ns": period or "engine's"}
    if "refused" in r:
        return {**row, "refused": r["refused"]}
    kinds = sorted(((k, v["time_s"], v["bound"]) for k, v in r["kinds_of_op"].items()), key=lambda x: -x[1])[:8]
    bound = {}
    for v in r["kinds_of_op"].values():
        for b, t in v["bound"].items():
            bound[b] = bound.get(b, 0.0) + t
    return {**row, "formats": r["formats"], "tokens_per_s": round(r["tokens"] / r["step_s"], 1), "mj_a_token": round(1e3 * r["energy_j"] / r["tokens"], 1),
            "ms_by_limit": {b: round(1e3 * t, 2) for b, t in sorted(bound.items(), key=lambda x: -x[1])}, "slowest_ms": {k: round(1e3 * t, 2) for k, t, _ in kinds}}


if __name__ == "__main__":
    models = ("qwen4_35b_a3b", "qwen3_8b")
    jobs = [(d, f, m, 16, None) for m in models for f in FORMATS for d in DESIGNS] + [(d, f, m, 16, p) for m in models for f in FORMATS for d in ("A", "D") for p in (8.35,)]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as pool:
        rows = list(pool.map(job, jobs))
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r["model"], r["format"], r["design"], r["period_ns"], r.get("tokens_per_s"), r.get("mj_a_token"), r.get("refused", "")[:300], sep=" | ")
