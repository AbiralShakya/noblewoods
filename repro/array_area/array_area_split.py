"""The split of 840 mm2 again, with the arrays at the area of our own laid-out slices (docs/results/array_area.md).

    python repro/array_area/array_area_split.py screen                              every split by the spreadsheet of repro/what_vlsr_adds, at three array areas -> screen.json, a minute
    OMP_NUM_THREADS=1 python repro/array_area/array_area_split.py price [WORKERS]   the finalists by the engine, both mappers -> priced.json, a few minutes on 14 cores
    python repro/array_area/array_area_split.py [--write]                           the tables; --write puts them in the page

Areas are estimates from slices of 8 INT8 or 4 BF16 columns, 60% cell use: INT8 routed, BF16 from synthesis. Speeds are simulations (price) and analytical estimates (screen).
Nothing in the engine is changed: an array's area and leakage are replaced in this process. ``level`` 0 is the engine's area, 1 the slices', 0.5 halfway."""
import copy
import importlib.util
import itertools
import json
import math
import multiprocessing
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "repro/fixed_area")) if p not in sys.path]
import study  # noqa: E402

SCREEN, PRICED, PAGE = HERE / "screen.json", HERE / "priced.json", ROOT / "docs/results/array_area.md"
CACHE = study.CACHE.parent / "array_area"
QWEN4, QWEN3 = "qwen4_35b_a3b", "qwen3_8b"
SHORT = {QWEN4: "Qwen4-35B-A3B", QWEN3: "Qwen3-8B"}
LEVELS = {"today's": 0.0, "halfway": 0.5, "the slices'": 1.0}
HEADS = [(QWEN4, 16, "int8"), (QWEN4, 1, "int8"), (QWEN4, 64, "int8"), (QWEN3, 16, "int8"), (QWEN4, 16, "bf16"), (QWEN3, 16, "bf16")]
BF16 = {f"workload.precision.{role}": "bf16" for role in ("weights", "activations", "compute")}
LANES, MIB, CONTROLLER, BUFFER = 68.420987392 / 8, 24.504357504 / 2, 41.7395531520, 18.825365100055517 / 256       # mm2: an eighth of the lanes, a MiB of SRAM, the HBM controllers and bus, a KiB of refresh buffer
UTIL, LEAK = 0.6, 1.85e-8                                    # cell use of the slices; W a um2 of cells (data/openroad/nangate45_array_slice.json)
BUS = 5431                                                   # weight bytes a clock the bus from the controllers delivers (repro/hbm_replay/inputs.json)
BASE, D = dict(shared=14), dict(load=16, ports=512, shared=2, vector=20)


# ---- an array as laid out
def bits(fmt, columns, load):
    """Bits of the loader's skew: column c of ``load`` lanes holds load (c + 1) + hop load (load - 1) / 2 weights."""
    hop, b = (1, 8) if fmt == "int8" else (3, 16)
    return b * (load * columns * (columns + 1) // 2 + hop * columns * load * (load - 1) // 2)


def slice_cells(rows, columns, load):
    """um2 of standard cells of one array, both meshes with everything that feeds them, from the slice with today's loader (8 rows) or the 16-row one."""
    wide = load > 8
    a = json.loads((ROOT / f"physical/openroad/array_slice/results/{'d_flat8r30' if wide else 'a_wide30'}.json").read_text())[0]["area_um2"]
    get = lambda *k: sum(v for n, v in a.items() if n.removeprefix("repeaters, ") in k)
    int8 = (get("cell") / 512 * rows * columns + get("activation skew") / 16640 * 8 * rows * (rows + 1) / 2 + get("weight skew") / bits("int8", 8, 16 if wide else 8) * bits("int8", columns, load)
            + get("sums") / 8 * columns + get("control", "clock", "tap") / 8 * columns * rows / 64)
    # BF16, mm2 of a 64 x 32 mesh by synthesis (docs/results/array_layout_bf16.md): cells, activation skew, loader skew, all
    cells, act, skew, whole = (10.00, 0.45, 1.45, 12.1) if wide else (10.16, 0.45, 0.51, 11.2)
    half = columns // 2
    bf16 = 1e6 * (cells / 2048 * rows * half + act / 97792 * 16 * (rows + 3 * rows * (rows - 1) / 2) + skew / bits("bf16", 32, 16 if wide else 8) * bits("bf16", half, load) + (whole - cells - act - skew) / 32 * half * rows / 64)
    return {"int8": int8, "bf16": bf16}


def slice_mm2(rows=64, columns=64, load=8):
    return sum(slice_cells(rows, columns, load).values()) / UTIL / 1e6


@contextmanager
def arrays_at(level):
    """The engine with an array's area and leakage moved ``level`` of the way from its own to the slices'. The refresh buffer inside the same figure stays."""
    from vlsr import array_corrections
    from vlsr.chipspec import runner
    import vlsr.logic as logic
    scope = runner._design_scope

    @contextmanager
    def moved(edits):
        with scope(edits):
            inner = logic.logic_profile

            def profile(*a, **k):
                p = inner(*a, **k)
                m = p["compute"][0]
                load, n, held = m["weight_load_rows_per_cycle"], m["count"], array_corrections.stream_buffer(int(edits.get("hbm_stacks", 4)))
                own, meshes = (m["area_mm2"] - held["area_mm2"]) / n, p["matrix"]["meshes"]
                cells = sum(slice_cells(m["shape"][0], m["systolic_columns_by_format"]["int8"], load).values())
                add = level * n * (cells / UTIL / 1e6 - own)
                m["area_mm2"] += add
                p["logic_area_estimate_mm2"] += add
                m["leakage_w"] += level * (n * cells * LEAK - (m["leakage_w"] - held["leakage_w"]))
                assert m["leakage_w"] > 0 and meshes
                return p
            logic.logic_profile = profile
            try:
                yield
            finally:
                logic.logic_profile = inner
    runner._design_scope = moved
    try:
        yield
    finally:
        runner._design_scope = scope


def buffer_kib(d):
    """What the replay asks for behind today's bus: 512 KiB for the baseline's 4,096 bytes a clock of experts, 768 from the bus's own rate on (docs/results/the_chip.md)."""
    rate = min(BUS, d.get("arrays", 8) * d.get("columns", 64) * d.get("load", 8))
    return 512 if rate <= 4096 else 768


def chip(d, fmt="int8", mapper=None, model=QWEN4):
    """A complete chip: its refresh buffer and skew registers with it."""
    d = dict(d)
    if d.get("arrays", 8) > 8:
        d["regions"] = d["arrays"]                           # an array reaches the ports of one region
    s = study.design(**d, mapper=mapper, array_feeding="laid_out", hbm_refresh_gap="counted_512k")
    if fmt == "bf16":
        s["overrides"] = {**s.get("overrides", {}), **BF16}
        if model == QWEN4:
            s["memory"]["hbm"]["stack_dice"] = 16            # 113 GB of weights: stacks of 16 dice, for every design alike
    return s


def set_buffer(d):
    from vlsr import array_corrections
    array_corrections.REQUESTS = buffer_kib(d) // 4          # counted_512k is 512 KiB with the module's 128 requests in flight


def used(d, level):
    """mm2 of the die by hand: linear in everything. ``engine`` holds what the engine charges for one array of each shape and loader."""
    n, key = d.get("arrays", 8), f"{d.get('rows', 64)}x{d.get('columns', 64)}|{d.get('load', 8)}"
    own = engine_arrays()[key]
    laid = slice_mm2(d.get("rows", 64), d.get("columns", 64), d.get("load", 8))
    return CONTROLLER + LANES * d.get("vector", 8) + MIB * (d.get("local", 2) + d.get("shared", 16)) + BUFFER * buffer_kib(d) + n * (own + level * (laid - own))


SHAPES = ((64, 64), (128, 64), (128, 32), (64, 32), (32, 64))
LOADS = (8, 16, 32)
_held = {}


def engine_arrays():
    if not _held:
        store = CACHE / "engine_arrays.json"
        if store.exists():
            _held.update(json.loads(store.read_text()))
        else:
            from vlsr import array_corrections
            for (r, k), load in itertools.product(SHAPES, LOADS):
                d = dict(rows=r, columns=k, arrays=4, load=load, shared=2)
                array_corrections.REQUESTS = 128
                _held[f"{r}x{k}|{load}"] = (study.area(chip(d))["mxu"] - BUFFER * 512) / 4
            store.parent.mkdir(parents=True, exist_ok=True)
            store.write_text(json.dumps(_held))
    return _held


# ---- the screen: every split by the fitted spreadsheet
def _sheets():
    spec = importlib.util.spec_from_file_location("whole_step_sheet", ROOT / "repro/what_vlsr_adds/sheet_or_engine.py")
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "repro/what_vlsr_adds"))
    spec.loader.exec_module(m)
    return m


def _operations(head):
    """[(operation, how many layers have the same one)] of a step: a layer's operations repeat, so each distinct one is worked out once."""
    model, users, fmt = head
    ops = _sheets().inputs(chip(D, fmt, model=model), model, "decode", users)[1]
    same = {}
    for op in ops:
        here = [(re.sub(r"L\d+\.", "", x.tensor.name), x.read_bytes, x.write_bytes, x.tensor.bytes, x.tensor.cls, x.tensor.transient) for x in op.accesses]
        key = repr((re.sub(r"^L\d+\.", "", op.name), op.kind, op.compute_fmt, op.fusion_kind, op.m, op.n, op.k, op.count, sorted(op.vector_ops.items()), op.vector_dependency, here))
        same.setdefault(key, [op, 0])[1] += 1
    return list(same.values())


def _start(shape):
    """The sheet's cells for a chip of this shape: clock, fill, rates. Counts are set by the split."""
    r, k = shape
    m = _sheets()
    out = {}
    for fmt in ("int8", "bf16"):
        got = m.inputs(chip(dict(rows=r, columns=k, arrays=4, load=8, shared=2), fmt), QWEN4, "decode", 1)
        out[fmt] = m.sheet.chip(got[0])
    return out


def splits():
    for (r, k), load, n, v, fill in itertools.product(SHAPES, LOADS, range(3, 33), (4, 6, 8, 12, 16, 20, 24, 28, 32, 40), (0.5, 1, 2)):
        ports = int(k * fill) * n                            # 1: a read and a write of a sum for each column in every clock
        local = max(2, math.ceil(ports / 128) / 2)           # one port a 4 KiB macro
        if ports < 128 or load > r:
            continue
        yield dict(rows=r, columns=k, arrays=n, load=load, ports=ports, vector=v, local=local, shared=2)


def _screen(job):
    head, starts, ops = job
    m, fmt = _sheets(), head[2]
    out = []
    for d in splits():
        areas = [used(d, x) for x in LEVELS.values()]
        if areas[-1] > study.DIE:
            continue
        s = starts[d["rows"], d["columns"]][fmt]
        c = {**s, "arrays": d["arrays"], "load": d["load"], "local": 8 * d["ports"], "banks": s["banks"] * d["vector"] / 8, "buffer": buffer_kib(d) * 1024}
        t = _seconds(m, c, ops)
        out.append((t, d, [round(a, 1) for a in areas]))
    best = {}
    for i, name in enumerate(LEVELS):
        fits = sorted((x for x in out if x[2][i] <= study.DIE), key=lambda x: x[0])
        best[name] = [{"tokens_per_s": round(head[1] / t, 1), "design": d, "used": a} for t, d, a in fits[:12]]
    s = starts[64, 64][fmt]
    d = {**D, "arrays": 8, "local": 2}
    t = _seconds(m, {**s, "arrays": 8, "load": 16, "local": 4096, "banks": s["banks"] * 2.5, "buffer": 768 * 1024}, ops)
    return "|".join(map(str, head)), {"D": round(head[1] / t, 1), "splits": len(out), "best": best}


def _seconds(m, c, ops):
    return sum(n * m.fitted.total(c, [op])[0] for op, n in ops)


def screen():
    engine_arrays()
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn")) as pool:
        starts = dict(zip(SHAPES, pool.map(_start, SHAPES)))
        ops = list(pool.map(_operations, HEADS))
        rows = dict(pool.map(_screen, [(h, starts, o) for h, o in zip(HEADS, ops)]))
    SCREEN.write_text(json.dumps({"label": "analytical estimate: the fitted spreadsheet of repro/what_vlsr_adds", "heads": rows}, indent=1) + "\n")


# ---- the finalists by the engine: {name: (split, the levels it is priced at)}. The best of the screen at each level, D and its relatives, and controls
FINAL = {
    "A": (BASE, (0, 1)), "D": ({**D, "local": 2}, (0, 0.5, 1)),
    "8 of 64x64, twice D's ports, lanes x2": (dict(load=16, ports=1024, local=4, vector=16, shared=2), (0,)),
    "16 of 64x32, 16 rows, lanes x2": (dict(columns=32, arrays=16, load=16, ports=1024, local=4, vector=16, shared=2), (0,)),
    "8 of 128x32, 32 rows, lanes x2": (dict(rows=128, columns=32, load=32, ports=512, vector=16, shared=2), (0,)),
    "10 of 64x64, 16 rows, lanes x2.5": (dict(arrays=10, load=16, ports=640, local=2.5, vector=20, shared=2), (0.5, 1)),
    "11 of 64x64, 8 rows, lanes x2.5": (dict(arrays=11, load=8, ports=704, local=3, vector=20, shared=2), (0.5, 1)),
    "11 of 128x32, 16 rows, lanes x2.5": (dict(rows=128, columns=32, arrays=11, load=16, ports=704, local=3, vector=20, shared=2), (0.5,)),
    "6 of 128x64, 16 rows, lanes x2": (dict(rows=128, arrays=6, load=16, ports=768, local=3, vector=16, shared=2), (0.5,)),
    "8 of 64x64, twice D's ports, lanes x5.5": (dict(load=16, ports=1024, local=4, vector=44, shared=2), (1,)),
    "12 of 64x64, 8 rows, lanes x4": (dict(arrays=12, load=8, ports=768, local=3, vector=32, shared=2), (1,)),
    "14 of 64x64, 16 rows, lanes x3": (dict(arrays=14, load=16, ports=896, local=3.5, vector=24, shared=2), (1,)),
    "16 of 64x64, 8 rows, lanes x3.5": (dict(arrays=16, load=8, ports=1024, local=4, vector=28, shared=2), (1,)),
    "16 of 64x64, 16 rows, lanes x2.5": (dict(arrays=16, load=16, ports=1024, local=4, vector=20, shared=2), (1,)),
    "16 of 128x32, 16 rows, lanes x2.5": (dict(rows=128, columns=32, arrays=16, load=16, ports=1024, local=4, vector=20, shared=2), (1,)),
    "8 of 128x64, 16 rows, lanes x3": (dict(rows=128, load=16, ports=1024, local=4, vector=24, shared=2), (1,)),
    "8 of 128x64, 16 rows, lanes x2": (dict(rows=128, load=16, ports=1024, local=4, vector=16, shared=2), (1,)),
    "11 of 128x64, 8 rows, lanes x1.5": (dict(rows=128, arrays=11, load=8, ports=352, vector=12, shared=2), (1,)),
    "20 of 64x64, old ports and lanes": (dict(arrays=20, load=8, ports=320, local=2.5, vector=8, shared=2), (1,)),
}


def cached(job):
    name, level, head, mapper = job
    d, (model, users, fmt) = FINAL[name][0], head
    folder = CACHE / f"{level}_{buffer_kib(d)}"
    s = chip(d, fmt, None if mapper == "accelforge" else mapper, model)
    return s, folder, folder / f"{study.key(s, model, 'decode', users)}.pkl"


def _price(job):
    s, folder, _ = cached(job)
    set_buffer(FINAL[job[0]][0])
    study.CACHE = folder
    with arrays_at(job[1]):
        r = study.point((s, job[2][0], "decode", job[2][1]))
    return job, r


def label(job):
    return "|".join(map(str, (job[0], job[1], *job[2], job[3])))


def _verdict(job):
    """This split against D at the same array area."""
    sys.path.insert(0, str(ROOT / "repro/the_chip"))
    from complete_chip import verdict
    two = [study.pickle.loads(cached((n, *job[1:]))[2].read_bytes()) for n in ("D", job[0]) if cached((n, *job[1:]))[2].exists()]
    return label(job), None if len(two) < 2 or any("refused" in x for x in two) else verdict(*two)


def price(workers):
    jobs = [(n, level, h, m) for n, (_, levels) in FINAL.items() for level in levels for h in HEADS for m in ("accelforge", "analytic")]
    points = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        for job, r in pool.map(_price, jobs):
            points[label(job)] = {"refused": r["refused"]} if "refused" in r else {"tokens_per_s": r["tokens"] / r["step_s"], "mj": 1e3 * r["energy_j"] / r["tokens"], "watts": r["energy_j"] / r["step_s"],
                                                                                           "bus_share": sum(o["bound"].get("link:logic_controller_to_bank", 0.0) for o in r["kinds_of_op"].values()) / r["step_s"]}
            print(label(job), r.get("refused", "")[:200] or round(r["tokens"] / r["step_s"], 1), flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        over = {k: v for k, v in pool.map(_verdict, [j for j in jobs if j[0] != "D"]) if v}
    PRICED.write_text(json.dumps({"label": "simulation", "used": {n: [round(used(d, x), 1) for x in LEVELS.values()] for n, (d, _) in FINAL.items()}, "points": points, "over_D": over}, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["screen"]:
        screen()
        for h, r in json.loads(SCREEN.read_text())["heads"].items():
            print("\n", h, "D", r["D"], r["splits"])
            for n, best in r["best"].items():
                for b in best[:4]:
                    d = b["design"]
                    print(f"  {n:12s} {b['tokens_per_s']:7.1f} x{b['tokens_per_s'] / r['D']:.2f}  {d['arrays']} of {d['rows']}x{d['columns']} load {d['load']} ports {d['ports']} lanes x{d['vector'] / 8} local {d['local']}  used {b['used']}")
    elif sys.argv[1:2] == ["price"]:
        price(int(sys.argv[2]) if len(sys.argv) > 2 else 14)
    else:
        import array_area_tables
        array_area_tables.main("--write" in sys.argv)
