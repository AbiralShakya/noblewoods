"""Every bundled model on our chips with both orders of the die's SRAM: state first, as before, and working room first (vlsr/working_room.py).

    OMP_NUM_THREADS=1 python repro/placement/placement_grid.py run [--workers 12] [--only TEXT]      prices what grid.json lacks
    python repro/placement/placement_grid.py                                                         prints the tables

One run gives both: with ``memory.placement_order: faster`` the engine prices both orders and says what the slower one takes. Everything is a simulation."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "repro/the_chip")) if p not in sys.path]
GRID = HERE / "grid.json"
FILES = ("nw45_vlsr_realistic", "nw45_vlsr2", "nw45_vlsr3", "nw45_vlsr_realistic_128")
SPLITS = {"ports": dict(ports=512), "tall": dict(rows=128, arrays=4, load=16), "split": dict(ports=512, load=16, vector=20, shared=2), "loader, 15 MiB": dict(shared=15, load=16)}
MODELS = ("qwen4_35b_a3b", "qwen3_8b", "qwen3_5_2b", "muse_glimmer_30b", "nemotron_cascade3_30b_a3b", "llama3_1_8b", "llama3_2_1b", "qwen3_0p6b", "smollm2_135m", "mixtral_8x7b", "llama3_1_70b",
          "deepseek_v4_1_flash", "glm5_3_flash", "deepseek_v4_pro", "kimi_k3_1_pro")
USERS = (1, 4, 16, 64)


def chip(name):
    if name in FILES:
        return yaml.safe_load((ROOT / f"examples/chips/{name}.yaml").read_text())
    if name in SPLITS:
        from repro.fixed_area.study import design
        return design(**SPLITS[name])
    import complete_chip
    spec, kib = complete_chip.chip(**complete_chip.CHIPS[name.removeprefix("complete ")])
    complete_chip.sized(kib)
    return spec


def price(job):
    from vlsr.asserted import sensitivities  # noqa: F401
    import vlsr.asserted
    vlsr.asserted.sensitivities = lambda *a, **k: {}
    from vlsr.chipspec import compile_chip, runner
    name, model, phase, users, mapper, home = job
    start = time.time()
    try:
        spec = chip(name)
        spec["compute"]["arrays"]["sums_in"] = home
        spec["memory"] = {**(spec.get("memory") or {}), "placement_order": "faster"}
        if mapper == "analytic":
            spec["options"] = {**(spec.get("options") or {}), "mapper": "analytic"}
        r = runner.evaluate(compile_chip(spec), str(ROOT / f"data/models/{model}/config.json"), users, 4096, phase, keep_result=True, options={"estimate_range": False})
    except Exception as error:  # a model that does not fit, or a refusal: kept with its words
        return {"refused": f"{type(error).__name__}: {error}"[:200]}
    if not r.get("tokens_per_s") or not r.get("result"):
        return {"refused": str(r.get("error"))[:200]}
    order = r["result"]["report"]["provenance"].get("placement_order") or {"kept": "nothing to choose", "today_over_kept": 1.0}
    return {"tokens_per_s": r["tokens_per_s"], "before": r["tokens_per_s"] / order["today_over_kept"], "joules_a_token": r["energy_j_per_token"], "kept": order["kept"],
            "memories": order.get("memories"), "sums": r["result"]["report"]["provenance"].get("partial_sums", {}).get("by_memory"), "seconds": round(time.time() - start, 1)}


def jobs():
    """Chip, model, phase, users, mapper, where sums may live. The analytic mapper keeps sums beside the arrays whatever is stated, so it is run once."""
    q, homes = "qwen4_35b_a3b", ("beside", "shared")
    first = [(c, m, p, b, "accelforge", h) for h in homes for c in ("nw45_vlsr_realistic", "ports", "tall", "nw45_vlsr2", "split", "complete A", "complete D") for m, p, b in
             ((q, "decode", 1), (q, "decode", 16), (q, "decode", 64), (q, "prefill", 1), ("qwen3_8b", "decode", 1), ("qwen3_8b", "decode", 16), ("qwen3_8b", "decode", 64))]
    first += [(c, q, "prefill", 1, "accelforge", h) for h in homes for c in ("loader, 15 MiB",)]
    rest = [(c, m, p, b, mapper, h) for p in ("decode", "prefill") for mapper, h in (("accelforge", "beside"), ("accelforge", "shared"), ("analytic", "beside")) for m in MODELS for c in FILES for b in USERS]
    return list(dict.fromkeys(first + rest))


def load():
    return json.loads(GRID.read_text()) if GRID.exists() else {}


def run(workers, only):
    held = load()
    todo = [j for j in jobs() if "|".join(map(str, j)) not in held and only in "|".join(map(str, j))]
    print(len(todo), "points", flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=8) as pool:
        waiting = {pool.submit(price, j): "|".join(map(str, j)) for j in todo}
        for f in as_completed(waiting):
            name = waiting[f]
            try:
                held[name] = f.result()
            except Exception as error:
                print(name, "died", error, flush=True)
                continue
            r = held[name]
            GRID.write_text(json.dumps(held, indent=0, sort_keys=True) + "\n")
            print(name, r.get("refused") or f"{r['before']:.1f} -> {r['tokens_per_s']:.1f} ({r['tokens_per_s'] / r['before']:.3f}) {r['seconds']} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", nargs="?", default="tables")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--only", default="")
    a = p.parse_args()
    if a.command == "run":
        run(a.workers, a.only)
    else:
        import placement_tables
        placement_tables.main()
