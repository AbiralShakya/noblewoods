"""What if one part of the chip were free? Each operation takes the slowest of its terms; take a term away and see what is next (docs/results/what_if.md).

    python repro/what_if/what_if.py [--model qwen4_35b_a3b] [--users 16] [--json FILE]      about a minute for both chips

A simulation by this repository's engine, then arithmetic on its per-operation times. The schedule is not planned again, so each figure is the most
that part could give under the plan the chip has now."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area")]
CHIPS = {"baseline": {}, "all ports": {"ports": 512}, "the split": {"ports": 512, "load": 16, "vector": 20, "shared": 2}}
ADDED = ("hbm_refresh",)                                       # not a rival of the other terms: a wait on top of the slowest
HBM = ("memory:hbm", "link:hbm_attachment", "hbm_refresh")
BUS = ("link:logic_controller_to_bank",)
FREE = (("memory bandwidth", HBM), ("memory bandwidth and the bus", HBM + BUS), ("the SRAM beside the arrays", ("memory:local",)),
        ("the shared SRAM", ("memory:sram",)), ("multipliers and their loader", ("compute:mxu",)), ("vector lanes", ("compute:vpu", "compute:vector", "compute:lanes")))


def without(ops, gone):
    """Seconds of a step whose operations no longer wait for the terms that start with one of ``gone``."""
    total = 0.0
    for o in ops:
        rivals = {k: v for k, v in o["terms_s"].items() if k not in ADDED}
        added = {k: v for k, v in o["terms_s"].items() if k in ADDED}
        rest = max(o["time_s"] - max(rivals.values()) - sum(added.values()), 0.0)          # fills and starts, which stay
        keep = lambda terms: [v for k, v in terms.items() if not k.startswith(tuple(gone))]
        total += min(o["time_s"], max(keep(rivals), default=0.0) + sum(keep(added)) + rest)
    return total


def step(job):
    name, model, users = job
    import study
    from vlsr.stack import point
    spec = study.yaml.safe_dump(study.design(**CHIPS[name]), sort_keys=False)
    import subprocess
    ask = {"spec": spec, "model": model, "phase": "decode", "batch": users, "context": study.CONTEXT}
    out = subprocess.run([sys.executable, "-m", point.__name__], input=json.dumps(ask), capture_output=True, text=True, cwd=ROOT)
    return name, json.loads(out.stdout.splitlines()[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="qwen4_35b_a3b"); ap.add_argument("--users", default="16", help="comma-separated"); ap.add_argument("--json")
    a = ap.parse_args(argv)
    everything = {u: table(a.model, int(u)) for u in a.users.split(",")}
    if a.json:
        Path(a.json).write_text(json.dumps({"model": a.model, "users": everything}, indent=1) + "\n")
    return everything


def table(model, users):
    with ProcessPoolExecutor(3) as pool:
        found = dict(pool.map(step, [(c, model, users) for c in CHIPS]))
    rows = {}
    for chip, r in found.items():
        if "summary" not in r:
            print(chip, r.get("reason") or r); continue
        ops, t = r["operations"]["by_name"], r["summary"]["step_time_s"] if "step_time_s" in r["summary"] else users / r["summary"]["tokens_per_s"]
        waits = {}
        for o in ops:
            slowest = max((k for k in o["terms_s"] if k not in ADDED), key=o["terms_s"].get)
            waits[slowest] = waits.get(slowest, 0.0) + o["time_s"] * 1e3
        rows[chip] = {"step_ms": t * 1e3, "sum_of_operations_ms": sum(o["time_s"] for o in ops) * 1e3, "waits_for_ms": waits,
                      "free": {n: t / (t - sum(o["time_s"] for o in ops) + without(ops, g)) for n, g in FREE},
                      "summary": r["summary"]}
    print(f"\n{model}, {users} users: times as fast when a part is free")
    print(f"{'free':34s}" + "".join(f"{c:>14s}" for c in rows))
    print(f"{'step, ms (sum of operations)':34s}" + "".join(f"{r['step_ms']:7.2f} ({r['sum_of_operations_ms']:.1f})" for r in rows.values()))
    for n, _ in FREE:
        print(f"{n:34s}" + "".join(f"{r['free'][n]:14.2f}" for r in rows.values()))
    for c, r in rows.items():
        print(f"{c} waits, ms:", ", ".join(f"{k} {v:.1f}" for k, v in sorted(r["waits_for_ms"].items(), key=lambda kv: -kv[1]) if v > 0.05))
    return rows


if __name__ == "__main__":
    main()
