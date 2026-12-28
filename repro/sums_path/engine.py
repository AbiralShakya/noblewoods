"""A longer wait for partial sums kept in the shared SRAM: an experiment in one process, not a switch of the engine (docs/results/sums_in_shared_sram.md).

python repro/sums_path/engine.py OUT.json [users]. A dense product whose sums the mapper puts in the tier called ``sram`` waits E clocks longer before a block's next fold and before its drain ends.
Placement as in docs/results/fixed_area.md: recurrent state and caches in HBM, so that sums find room."""
import json
import re
import sys
from contextvars import ContextVar
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixed_area"))
import study  # noqa: E402

FIRST = [{"class": "recurrent_state", "level": "hbm"}, {"class": "kv_cache", "level": "hbm"}]
NOW = {"extra": 0, "banned": False}
BEST = dict(load=16, ports=512, vector=20, shared=2)
SEEN = {}


def patch():
    from vlsr.mappers import accelforge, sum_readback
    here, build, delay, turns = ContextVar("here", default=None), accelforge._Gemm.build, sum_readback.delay, sum_readback.turns

    def with_level(self, m, n, level, budget, cache_input):
        token = here.set(level.name if level is not None else None)
        try:
            return build(self, m, n, level, budget, cache_input)
        finally:
            here.reset(token)

    def longer(rows, fmt):
        return delay(rows, fmt) + (NOW["extra"] if here.get() == "sram" else 0)

    def told(folds, blocks, tile, rows, fmt, stripes, filler=0):
        t = turns(folds, blocks, tile, rows, fmt, stripes, filler)
        if here.get() == "sram":
            t = sum_readback.Turns(t.cycles + NOW["extra"], t.stripes, t.sums, t.additions)
        SEEN[here.get(), folds, blocks, tile, fmt] = (t.cycles, folds * blocks * tile, t.stripes, t.sums)
        return t
    accelforge._Gemm.build, sum_readback.delay, sum_readback.turns = with_level, longer, told
    inner = accelforge._local_sram
    accelforge._local_sram = lambda hw, level: inner(hw, level) and not (NOW["banned"] and level.name == "sram")


def price(job):
    name, design, first, extra, users = job
    if not hasattr(study, "patched"):
        patch(); study.patched = True
    spec = study.design(**design)
    if first:
        spec.setdefault("memory", {})["placement"] = FIRST
    study.CACHE = Path.home() / f".cache/vlsr/sums_path/{'no' if extra is None else extra}"       # the wait is not in the chip file, so each has a store of its own
    NOW.update(extra=extra or 0, banned=extra is None)
    out = study.point((spec, "qwen4_35b_a3b", "decode", users))
    if "refused" in out:
        return {"name": name, "extra": extra, "users": users, **out}
    kinds = {k: {"ms": v["time_s"] * 1e3, "mj": v["energy_j"] * 1e3, "bound": v["bound"], "count": v["count"]} for k, v in out["kinds_of_op"].items()}
    return {"name": name, "sums_first": first, "extra": extra, "users": users, "tokens_s": out["tokens"] / out["step_s"], "mj_a_token": out["energy_j"] / out["tokens"] * 1e3,
            "ms_waiting_for_shared": sum(sum(t for b, t in v["bound"].items() if b == "memory:sram") for v in kinds.values()) * 1e3, "kinds": kinds}


if __name__ == "__main__":
    import multiprocessing
    users = [int(u) for u in sys.argv[2:]] or [16]
    jobs = [(n, d, True, e, u) for u in users for n, d in (("A", {}), ("D", BEST)) for e in (0, 2, 6, 8, 16, 32, 64, 128, 256, None)]
    jobs += [("A as published", {}, False, 0, u) for u in users] + [("Ports", dict(ports=512), True, e, u) for u in users for e in (0, None)]
    with multiprocessing.get_context("spawn").Pool(max(1, multiprocessing.cpu_count() // 2), maxtasksperchild=1) as pool:     # a process a job: the engine keeps plans, and their key does not know E
        rows = pool.map(price, jobs, chunksize=1)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r["name"], r["users"], "sums stay local" if r["extra"] is None else f"+{r['extra']}", r.get("refused") or (round(r["tokens_s"], 1), round(r["mj_a_token"], 1), round(r["ms_waiting_for_shared"], 2)))
