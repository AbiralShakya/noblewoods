"""The best split as one complete chip against a complete baseline, and the width of the bus behind it (docs/results/the_chip.md).

    OMP_NUM_THREADS=1 python repro/the_chip/complete_chip.py run [--workers 12]     prices what is missing: about ten minutes on 16 cores, AccelForge installed -> points.json
    python repro/the_chip/complete_chip.py judge                                    the comparisons again from the points priced on this computer, after a change of vlsr/compare.py
    OMP_NUM_THREADS=1 python repro/the_chip/complete_chip.py requests               D and the wider bus with small read requests -> requests.json, under a minute
    python repro/the_chip/complete_chip.py                                          prints every table from points.json

Everything is a simulation by this repository's engine, areas are its analytical estimates. The engine has a switch for a refresh buffer of 256 or 512 KiB. Other sizes are priced
here by setting its constant (requests in flight a channel) in this process: same formula for the wait, the area, the leakage and the energy. The engine itself is not changed."""
import argparse
import copy
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "repro/fixed_area")) if p not in sys.path]
import study  # noqa: E402

CHIP, POINTS, REQUESTS = ROOT / "examples/chips/nw45_vlsr3.yaml", HERE / "points.json", HERE / "requests.json"
QWEN4, QWEN3, MUSE = "qwen4_35b_a3b", "qwen3_8b", "muse_glimmer_30b"
SHORT = {QWEN4: "Qwen4-35B-A3B", QWEN3: "Qwen3-8B", MUSE: "Muse Glimmer"}
MAPPERS = ("accelforge", "analytic")
CELLS = [(m, p, b) for m in (QWEN4, QWEN3, MUSE) for p, b in (("decode", 1), ("decode", 16), ("decode", 64), ("prefill", 1))]
WIDE = (1536, 2048, 2720, 3396, 4096, 4608, 5120, 6144)      # bus_bytes_per_cycle asks for 8 lanes a byte; 3,396 is today's 27,168 lanes
CACHE = study.CACHE.parent / "the_chip"
KIB_NOW = 512                                                # what counted_512k is


def chip(shared=None, lanes=None, ratio=None, bus=None, buffer=512, base=False):
    """(chip file, buffer KiB). The base is nw45_vlsr_realistic with the same two corrections and 14 MiB of shared SRAM: with 16 it needs 848 mm2."""
    if base:
        s = study.design(shared=shared or 14, array_feeding="laid_out", hbm_refresh_gap="counted_512k")
        s["chip"] = "base_complete"
        return s, buffer
    s = yaml.safe_load(CHIP.read_text())
    if shared:
        s["overrides"]["hardware.tiers.sram.size"] = f"{shared}MiB"
        if shared < 2:
            s["overrides"]["hardware.tiers.sram.active_banks_per_region"] = shared * 32          # 256 macros a MiB in 8 regions, one port each
    if lanes:
        s["compute"]["vector"]["banks_per_array"] = lanes
    if ratio:
        s["floorplan"]["bus_clock_ratio"] = ratio
    if bus:                                                  # any width, whether its tracks fit past the die edge or not
        s["compute"]["arrays"]["bus_bytes_per_cycle"] = bus
        s["accuracy"]["bus_cross_section"] = None
    return s, buffer


CHIPS = {
    "A": dict(base=True), "D": dict(buffer=768), "D, 640 KiB": dict(buffer=640), "D, the file as it is": dict(),
    "A, 256 KiB": dict(base=True, buffer=256), "D, 256 KiB": dict(buffer=256),
    "D + bus": dict(ratio=3, lanes=19, buffer=1024), "D + bus, 1 MiB shared": dict(ratio=3, shared=1, buffer=1024),
    "D + bus, 768 KiB": dict(ratio=3, buffer=768),
}
SWEEP = {f"bus {b}": dict(bus=b, lanes=19, buffer=1024) for b in WIDE}
SWEEP_CELLS = [(m, "decode", b) for m in (QWEN4, QWEN3) for b in (1, 16)]


def sized(kib):
    from vlsr import array_corrections
    array_corrections.REQUESTS = 128 * kib // KIB_NOW


def name_of(name, cell, mapper):
    return "|".join(map(str, (name, *cell, mapper)))


def go(job):
    name, cell, mapper = job
    s, kib = chip(**{**CHIPS, **SWEEP}[name])
    s = copy.deepcopy(s)
    if mapper == "analytic":
        s["options"] = {"mapper": mapper}
    sized(kib)
    study.CACHE = CACHE / str(kib)
    start = time.time()
    r = study.point((s, *cell))
    return job, r, time.time() - start


def jobs():
    out = [(n, c, m) for n in CHIPS for c in CELLS for m in MAPPERS]
    main = ("A", "D", "D + bus")
    out = [(n, c, m) for n, c, m in out if n in main or (c[1:] == ("decode", 16)) or (n == "D + bus, 1 MiB shared" and m == "analytic") or c[0] == QWEN4 and c[1] == "decode"]
    return out + [(n, c, m) for n in SWEEP for c in SWEEP_CELLS for m in MAPPERS]


def heavy(job):
    return job[1][1] == "prefill" and job[2] == "accelforge" and job[1][0] != QWEN4


def keep(r):
    """What the tables need of a priced point."""
    if "refused" in r:
        return r
    bus = "link:logic_controller_to_bank"
    kinds = r["kinds_of_op"]
    experts = [o for n, o in kinds.items() if n.startswith("experts.") and "act" not in n]
    return {"tokens": r["tokens"], "step_s": r["step_s"], "energy_j": r["energy_j"], "idle_w": r["idle_w"], "mapper": r["mapper"],
            "experts_s": sum(o["time_s"] for o in experts), "refresh_s": sum(o["terms_s"].get("hbm_refresh", 0) for o in kinds.values()),
            "bus_bound_s": sum(v for o in kinds.values() for k, v in o["bound"].items() if k == bus), "bus_j": r["energy"].get(bus, (0,))[0]}


def run(workers, only_light=False):
    todo = jobs()
    done, context = {}, multiprocessing.get_context("spawn")
    light, slow = [j for j in todo if not heavy(j)], [j for j in todo if heavy(j)]
    print(len(light), "points,", len(slow), "slow ones", flush=True)
    with ProcessPoolExecutor(workers, mp_context=context, max_tasks_per_child=1) as a, ProcessPoolExecutor(3, mp_context=context, max_tasks_per_child=1) as b:
        waiting = [a.submit(go, j) for j in light] + ([] if only_light else [b.submit(go, j) for j in slow])
        for f in as_completed(waiting):
            job, r, seconds = f.result()
            done[name_of(*job)] = r
            print(name_of(*job), r.get("refused", "")[:150] or f"{r['tokens'] / r['step_s']:.2f} tokens/s", f"{seconds:.0f} s", flush=True)
    write(done, workers)


def small_requests(job):
    """A point with one 8-byte request for each 256 bytes read from HBM, not for each 32: 8 bits for each 32-byte read, as repro/what_vlsr_adds/sheet_or_engine.py sets it."""
    from vlsr import fabric_path_timing
    fabric_path_timing.timing_profiles()["controller"]["command_flit_bits"] = 8
    global CACHE
    CACHE = CACHE / "small_requests"
    return go(job)


REQUEST_CELLS = [(m, "decode", b) for m in (QWEN4, QWEN3) for b in (1, 16, 64)]


def requests(workers):
    """D, D with 1.5 times the bus, and A, with small read requests -> requests.json."""
    todo = [(n, cell, m) for n in ("A", "D", "D + bus") for cell in REQUEST_CELLS for m in MAPPERS]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        small = {job: r for job, r, _ in pool.map(small_requests, todo)}
    points, pairs = {}, {}
    for cell in REQUEST_CELLS:
        for m in MAPPERS:
            for n in ("A", "D", "D + bus"):
                points[name_of(n, cell, m)] = keep(small[n, cell, m])
            pairs["D + bus over D|" + "|".join(map(str, (*cell, m)))] = verdict(small["D", cell, m], small["D + bus", cell, m])
            pairs["D over A|" + "|".join(map(str, (*cell, m)))] = verdict(small["A", cell, m], small["D", cell, m])
    REQUESTS.write_text(json.dumps({"label": "simulation: one 8-byte request for each 256 bytes read", "points": points, "pairs": pairs}, indent=1) + "\n")


def verdict(a, b):
    """{what: B over A, and the share of the assumed scenarios that keep the order at each size of a side's own error}. None: the engine gives both the same number."""
    from vlsr.compare import judge
    j = judge({**a, "name": "A"}, {**b, "name": "B"})
    return {k: [j[k]["b_over_a"], [r["share_of_draws"] for r in j[k]["sizes"]]] for k in ("speed", "energy", "energy_same_traffic")}


def mark(found):
    """repro/fixed_area/report.py's rule: how large an error of its own each side may have before fewer than 95 of 100 assumed scenarios keep the order. Nothing: x1.22, b: x1.10, a: x1.04, =: less."""
    from vlsr.compare import CLEAR
    if found[1][0] is None:
        return " same"
    return ("=", "a", "b", "")[sum(x >= CLEAR for x in found[1])]


PAIRS = (("A", "D"), ("A", "D + bus"), ("D", "D + bus"), ("D", "D + bus, 1 MiB shared"), ("A, 256 KiB", "D, 256 KiB"))


def cached(name, cell, mapper):
    """A point priced before on this computer, whole, or None."""
    s, kib = chip(**{**CHIPS, **SWEEP}[name])
    if mapper == "analytic":
        s["options"] = {"mapper": mapper}
    path = CACHE / str(kib) / f"{study.key(s, *cell)}.pkl"
    return study.pickle.loads(path.read_bytes()) if path.exists() else None


def paired(job):
    x, y, cell, mapper = job
    a, b = cached(x, cell, mapper), cached(y, cell, mapper)
    return None if not a or not b or "refused" in a or "refused" in b else (f"{y} over {x}|" + "|".join(map(str, (*cell, mapper))), verdict(a, b))


def judge_all(workers=12):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return dict(p for p in pool.map(paired, [(x, y, cell, m) for cell in CELLS for m in MAPPERS for x, y in PAIRS]) if p)


def sizes(names):
    out = {}
    for n in names:
        s, kib = chip(**{**CHIPS, **SWEEP}[n])
        sized(kib)
        out[n] = {**{k: v for k, v in study.area(s).items()}, "buffer_kib": kib, "bus": wires(s)}
    return out


def wires(s):
    """The bus as the engine lays it: lanes, their silicon and their tracks."""
    from vlsr import fabric_routes
    seen, inner = [], fabric_routes.controller_route
    fabric_routes.controller_route = lambda *a, **k: seen.append(inner(*a, **k)) or seen[-1]
    try:
        study.area(s)
    finally:
        fabric_routes.controller_route = inner
    d = seen[-1][1]
    return {"lanes": d["lane_count"], "ratio": s["floorplan"]["bus_clock_ratio"], "raw_bytes_per_clock": d["lane_count"] * s["floorplan"]["bus_clock_ratio"] / 8,
            "silicon_mm2": d["area_mm2"], "tracks_mm2": d["track_area_mm2"], "core_ghz": d["clock_ghz"], "pj_per_bit_at_core_clock": d["energy_pj_per_bit"]}


def write(done, workers):
    POINTS.write_text(json.dumps({"label": "simulation, areas analytical estimates", "areas": sizes([*CHIPS, *SWEEP]), "points": {k: keep(r) for k, r in sorted(done.items())}, "pairs": judge_all(workers)}, indent=1) + "\n")


def held():
    return json.loads(POINTS.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="?", default="tables", choices=("run", "judge", "requests", "tables"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--light", action="store_true", help="without the prompts of the dense models with AccelForge")
    a = p.parse_args()
    if a.what == "run":
        run(a.workers, a.light)
    elif a.what == "requests":
        requests(a.workers)
    elif a.what == "judge":
        POINTS.write_text(json.dumps({**held(), "pairs": judge_all(a.workers)}, indent=1) + "\n")
    else:
        import chip_tables
        chip_tables.main()
