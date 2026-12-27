"""How 840 mm2 divide between multipliers, sum ports, loader, bus and lanes in each number format (docs/results/split_by_format.md).

    export OMP_NUM_THREADS=1
    python repro/split_by_format/format_split.py equation          the block-time equation at each format's widths, no engine
    python repro/split_by_format/format_split.py screen [WORKERS]  every split of repro/array_area by the spreadsheet, in each format -> screen.json, about five minutes on 8 cores
    python repro/split_by_format/format_split.py price [WORKERS]   the splits of FINAL by the engine, both mappers -> priced.json; needs AccelForge and, for BF16, Ramulator
    python repro/split_by_format/format_split.py [--write]         the tables; --write puts them in the page

The splits, the slices' area of an array and the spreadsheet are those of repro/array_area/array_area_split.py; this file adds the format: vlsr.number_formats for the engine, and a format's cells,
feet, loader and skew for the area. ``level`` 0 is the engine's area of an array, 1 the slices'. Simulations and analytical estimates; no chip exists, and the engine is not changed."""
import json
import math
import multiprocessing
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "repro/fixed_area"), str(ROOT / "repro/array_area")) if p not in sys.path]
import array_area_split as aas  # noqa: E402
import study  # noqa: E402

SCREEN, PRICED, PAGE = HERE / "screen.json", HERE / "priced.json", ROOT / "docs/results/split_by_format.md"
CACHE = study.CACHE.parent / "split_by_format"
QWEN4, QWEN3 = aas.QWEN4, aas.QWEN3
MAPPERS = ("accelforge", "analytic")
# weights, activations: stored bits an element, a block's scale shared out. cell: routed block of data/number_formats over that file's INT8 cell; foot: the block that scales and
# adds a finished block of ``block`` rows. row: clocks a sum takes to pass a row. share: columns of the mesh over the INT8 mesh's.
FORMATS = {
    "INT8": dict(use={}, weights=8, activations=8, row=1, share=1),
    "INT4 weights": dict(use=dict(weights="int4"), weights=4, activations=8, row=1, share=1),
    "NVFP4": dict(use=dict(weights="nvfp4", activations="nvfp4"), weights=4.5, activations=4.5, cell="nvfp4", foot="f_nvfp4", block=16, row=1, share=1),
    "MXFP4": dict(use=dict(weights="mxfp4", activations="mxfp4"), weights=4.25, activations=4.25, cell="fp4", foot="f_mxfp4", block=32, row=1, share=1),
    "FP8": dict(use=dict(weights="fp8_e4m3", activations="fp8_e4m3"), weights=8, activations=8, cell="fp8", foot="f_mxfp8", block=64, row=1, share=1),
    "BF16": dict(use=dict(weights="bf16", activations="bf16"), weights=16, activations=16, row=3, share=0.5, alone=True),          # its own mesh only: nothing runs in INT8
    "BF16, both meshes": dict(use=dict(weights="bf16", activations="bf16"), weights=16, activations=16, row=3, share=0.5),
}
HEADS = [(QWEN4, 16), (QWEN3, 16), (QWEN4, 1), (QWEN4, 64)]
LEVELS = {"the slices'": 1.0, "today's": 0.0}
A, D = dict(shared=14), {**aas.D, "local": 2}


# ---- the equation
def limits(fmt, d):
    """Weights a clock the experts can be given, by what gives them. loader: r rows of C columns in each of A arrays. bus: 5,431 bytes for the die, b bits a weight."""
    f = FORMATS[fmt]
    c = int(d.get("columns", 64) * f["share"])
    return {"loader": d.get("arrays", 8) * c * d.get("load", 8), "bus": aas.BUS * d.get("bus", 1) * 8 / f["weights"]}


def wait(fmt, d):
    """Weights a clock from which an expert's larger product, 2,048 inputs and N = 1,024 outputs, would wait for its own sums if experts followed each other: 8 sums a block, h R + 2 clocks."""
    r = d.get("rows", 64)
    return 8 * 1024 * r / (FORMATS[fmt]["row"] * r + 2)


EXPERTS, PERIOD_NS = 40 * (54505725 + 159324427 + 27252863 + 79662214), 6.02          # weights a step of Qwen4-35B-A3B at 16 users moves for its experts; the slow period


def experts_ms(fmt, d, bits=None):
    """Milliseconds of a step's experts by the equation. ``bits``: the whole bits a block format was priced at."""
    l = limits(fmt, d)
    return EXPERTS / min(l["loader"], l["bus"] * FORMATS[fmt]["weights"] / (bits or FORMATS[fmt]["weights"])) * PERIOD_NS * 1e-6


def dense(fmt, d, tokens=16):
    """Clocks of a dense tile: the tokens, and the sums' ports, 4-byte sums read and written."""
    c = int(d.get("columns", 64) * FORMATS[fmt]["share"])
    return {"tokens": tokens, "loader": d.get("rows", 64) / d.get("load", 8), "ports": 8 * c * tokens * d.get("arrays", 8) / (8 * d.get("ports", 256))}


# ---- area
def cells(fmt, rows, columns, load):
    """um2 of standard cells of one array in this format: the slices' own (INT8 routed, BF16 synthesis), with the INT8 cell, its skews and its loader changed for the format's."""
    f, whole = FORMATS[fmt], aas_cells(rows, columns, load)
    if f.get("alone"):
        return {"narrow": 0.0, "bf16": whole["bf16"]}
    wide = load > 8
    a = json.loads((ROOT / f"physical/openroad/array_slice/results/{'d_flat8r30' if wide else 'a_wide30'}.json").read_text())[0]["area_um2"]
    get = lambda k: sum(v for n, v in a.items() if n.removeprefix("repeaters, ") == k)
    mesh = get("cell") / 512 * rows * columns
    act = get("activation skew") / 16640 * 8 * rows * (rows + 1) / 2
    skew = get("weight skew") / aas.bits("int8", 8, 16 if wide else 8) * aas.bits("int8", columns, load)
    other = whole["int8"] - mesh - act - skew
    blocks = json.loads((ROOT / "data/number_formats/nangate45_format_blocks.json").read_text())["blocks"]
    ratio = blocks[f["cell"]]["area_um2"] / blocks["w32"]["area_um2"] if "cell" in f else 1.0
    feet = columns * rows / f["block"] * blocks[f["foot"]]["area_um2"] if "foot" in f else 0.0
    act_bits = 8 if f["activations"] == 8 or f["share"] != 1 else 4               # block scales travel to the feet, not through the cells
    load_bits = 8 if f["weights"] == 8 or f["share"] != 1 else 4
    return {"narrow": mesh * ratio + feet + act * act_bits / 8 + skew * load_bits / 8 + other, "bf16": whole["bf16"]}


aas_cells = aas.slice_cells


def array_mm2(fmt, d):
    return sum(cells(fmt, d.get("rows", 64), d.get("columns", 64), d.get("load", 8)).values()) / aas.UTIL / 1e6


@contextmanager
def arrays_at(fmt, level):
    """As aas.arrays_at, for a format: an array's area and leakage moved ``level`` of the way from the engine's to the slices'. A BF16-only chip leaves the INT8 mesh out at either area."""
    from vlsr import array_corrections
    from vlsr.array_design import DRIVER_UM2, MUX_UM2
    from vlsr.array_feeding import edge
    from vlsr.chipspec import runner
    from vlsr.weight_arrival import registers
    import vlsr.logic as logic
    scope = runner._design_scope

    @contextmanager
    def moved(edits):
        with scope(edits):
            inner = logic.logic_profile

            def profile(*a, **k):
                p = inner(*a, **k)
                m = p["compute"][0]
                rows, columns, load, n = m["shape"][0], max(m["systolic_columns_by_format"].values()), m["weight_load_rows_per_cycle"], m["count"]      # shape's second entry is not the INT8 columns on every array
                held = array_corrections.stream_buffer(int(edits.get("hbm_stacks", 4)))
                area, leak = 0.0, 0.0
                if FORMATS[fmt].get("alone"):
                    mesh, late, side = p["matrix"]["meshes"]["int8"], registers("int8", columns, load, 1), edge("int8", rows, columns, 1)
                    area -= n * (mesh["area_mm2"] + (rows * columns * MUX_UM2 + load * columns * DRIVER_UM2) * 8e-6 + late["area_mm2"] + side["area_mm2"])
                    leak -= n * (mesh["leakage_w"] + late["leakage_w"] + side["leakage_w"])
                    p["powered_idle_w"][m["name"]] -= n * p["matrix"]["clock_ghz"] / 1000 * mesh["idle_pj_per_cycle"]
                um2 = sum(cells(fmt, rows, columns, load).values())
                area += level * (n * um2 / aas.UTIL / 1e6 - (m["area_mm2"] + area - held["area_mm2"]))
                leak += level * (n * um2 * aas.LEAK - (m["leakage_w"] + leak - held["leakage_w"]))
                m["area_mm2"] += area
                p["logic_area_estimate_mm2"] += area
                m["leakage_w"] += leak
                assert m["leakage_w"] > 0 and m["area_mm2"] > 0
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


def buffer_kib(fmt, d):
    """aas.buffer_kib with the format's bytes: 512 KiB up to 4,096 bytes a clock from HBM for the experts, 768 from there to the bus's own 5,431, 1,024 behind a wider bus."""
    rate = min(aas.BUS * d.get("bus", 1), limits(fmt, d)["loader"] * FORMATS[fmt]["weights"] / 8)
    return 512 if rate <= 4096 else 768 if rate <= aas.BUS else 1024


def chip(fmt, d, model, mapper=None):
    d = dict(d)
    bus, placed = d.pop("bus", 1), d.pop("placed", False)
    if d.get("arrays", 8) > 8:
        d["regions"] = d["arrays"]
    s = study.design(**d, mapper=None if mapper == "accelforge" else mapper, array_feeding="laid_out", hbm_refresh_gap="counted_512k")
    s["floorplan"]["bus_clock_ratio"] = {1: 2, 1.5: 3}[bus]
    if placed:                                               # recurrent state and cache kept out of the shared SRAM, so that AccelForge may put a dense product's sums there
        s["memory"]["placement"] = [{"class": c, "level": "hbm"} for c in ("recurrent_state", "kv_cache")]
    if fmt.startswith("BF16") and model == QWEN4:
        s["memory"]["hbm"]["stack_dice"] = 16                # 113 GB of weights: stacks of 16 dice, for every split alike
    return s


@contextmanager
def built(fmt, d, level, bits="exact"):
    from vlsr import array_corrections
    from vlsr.number_formats import Formats, scope
    was, array_corrections.REQUESTS = array_corrections.REQUESTS, buffer_kib(fmt, d) // 4
    use = FORMATS[fmt]["use"]
    try:
        with scope(Formats(**use, **({"block_bits": bits} if "foot" in FORMATS[fmt] else {}))), arrays_at(fmt, level):
            yield
    finally:
        array_corrections.REQUESTS = was


def engine_area(job):
    """mm2 of one array as the engine charges it, buffer left out."""
    fmt, (r, k), load = job
    d = dict(rows=r, columns=k, arrays=4, load=load, shared=2)
    with built(fmt, d, 0.0):
        return job, (study.area(chip(fmt, d, QWEN3))["mxu"] - aas.BUFFER * buffer_kib(fmt, d)) / 4


def used(fmt, d, level, engine):
    n = d.get("arrays", 8)
    shape = (d.get("rows", 64), d.get("columns", 64))
    own = engine[fmt, shape, d.get("load", 8)]
    return aas.CONTROLLER + aas.LANES * d.get("vector", 8) + aas.MIB * (d.get("local", 2) + d.get("shared", 16)) + aas.BUFFER * buffer_kib(fmt, d) + n * (own + level * (array_mm2(fmt, d) - own))


# ---- the screen
def _start(job):
    fmt, (r, k) = job
    m = aas._sheets()
    d = dict(rows=r, columns=k, arrays=4, load=8, shared=2)
    with built(fmt, d, 0.0):
        c = m.sheet.chip(m.inputs(chip(fmt, d, QWEN3), QWEN3, "decode", 1)[0])
    return job, {**c, "row_clocks": {**dict.fromkeys(c["columns"], 1), "bf16": 3}}


class Seen(BaseException):
    """Raised as the evaluator is entered: nothing is priced."""


def _step(spec, model, users):
    """The step's operations as the evaluator gets them. INT4 weights are widened in the arrays' load path, so their widening on the lanes goes (vlsr.weight_unpack), as the evaluator does first."""
    from vlsr import compare, evaluate, step_memo
    from vlsr.weight_unpack import apply
    inner, seen = evaluate._evaluate, []

    def stop(hw, wl, **options):
        seen.append(apply(wl, options.get("weight_unpack"))[0])
        raise Seen
    step_memo.clear()
    evaluate._evaluate = stop
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chip.yaml"
            path.write_text(yaml.safe_dump(spec, sort_keys=False))
            compare.price((str(ROOT / "data/models" / model / "config.json"), str(path), "decode", users, study.CONTEXT))
    except Seen:
        return seen[0].ops
    finally:
        evaluate._evaluate = inner


def _operations(job):
    fmt, model, users = job
    with built(fmt, D, 0.0):
        ops = _step(chip(fmt, D, model), model, users)
    same = {}
    for op in ops:
        here = [(re.sub(r"L\d+\.", "", x.tensor.name), x.read_bytes, x.write_bytes, x.tensor.bytes, x.tensor.cls, x.tensor.transient) for x in op.accesses]
        key = repr((re.sub(r"^L\d+\.", "", op.name), op.kind, op.compute_fmt, op.fusion_kind, op.m, op.n, op.k, op.count, sorted(op.vector_ops.items()), op.vector_dependency, here))
        same.setdefault(key, [op, 0])[1] += 1
    return job, list(same.values())


def one_at_a_time(c, op):
    """Clocks of an expert product whose experts follow each other: only its own output blocks fill the wait for a sum. The spreadsheet lets all experts take turns, and so, it turned out, does the engine."""
    fmt = op.compute_fmt
    rows, columns, arrays = c["rows"], c["columns"][fmt], c["arrays"]
    folds, blocks = math.ceil(op.k / rows), math.ceil(op.n / columns)
    turn, f = (math.ceil(blocks / arrays), folds) if blocks >= arrays else (1, math.ceil(folds * blocks / arrays))
    sums = min(c["sums"], f)
    weights = next(x.read_bytes for x in op.accesses if x.tensor.cls == "weight") / op.count
    tile = max(op.m, rows / c["load"], weights / (c["bus"] / 1.25) / (f * turn))
    return op.count * ((math.ceil(f / sums) - 1) * (c["row_clocks"][fmt] * rows + 2) + ((f - 1) % sums + 1) * turn * tile)


def seconds(m, c, ops):
    """A step by the fitted spreadsheet of repro/what_vlsr_adds, experts one at a time."""
    out = 0.0
    for op, n in ops:
        t = m.fitted.total(c, [op])[0]
        if op.kind == "matmul" and "experts." in op.name:
            t = max(t, one_at_a_time(c, op) / c["hz"])
        out += n * t
    return out


def cells_of(starts, fmt, d):
    """The spreadsheet's cells for a split."""
    s = starts[fmt, (d.get("rows", 64), d.get("columns", 64))]
    return {**s, "arrays": d.get("arrays", 8), "load": d.get("load", 8), "local": 8 * d.get("ports", 256), "banks": s["banks"] * d.get("vector", 8) / 8,
            "buffer": buffer_kib(fmt, d) * 1024, "bus": s["bus"] * d.get("bus", 1)}


def _screen(job):
    (fmt, model, users), starts, ops, engine = job
    m, out = aas._sheets(), []
    for bus in (1, 1.5):
        for d in aas.splits():
            d = {**d, "bus": bus}
            areas = {name: used(fmt, d, level, engine) for name, level in LEVELS.items()}
            if min(areas.values()) <= study.DIE:
                out.append((seconds(m, cells_of(starts, fmt, d), ops), d, areas))
    best = {}
    for name in LEVELS:
        for bus in (1, 1.5):
            fits = sorted((x for x in out if x[2][name] <= study.DIE and x[1]["bus"] == bus), key=lambda x: x[0])[:12]
            best[f"{name}|{bus}"] = [{"tokens_per_s": round(users / t, 1), "design": d, "used": round(a[name], 1)} for t, d, a in fits]
    rate = lambda d: round(users / seconds(m, cells_of(starts, fmt, d), ops), 1)
    named = {n: rate(d) for n, (d, _) in {"A": (A, 0), "D": (D, 0), **FINAL}.items()}
    return "|".join(map(str, (fmt, model, users))), {"named": named, "splits": len(out), "best": best}


def screen(workers, only=None):
    names = [f for f in FORMATS if not only or f in only]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        engine = {(f, s, l): a for (f, s, l), a in pool.map(engine_area, [(f, s, l) for f in names for s in aas.SHAPES for l in aas.LOADS])}
        starts = dict(pool.map(_start, [(f, s) for f in names for s in aas.SHAPES]))
        ops = dict(pool.map(_operations, [(f, *h) for f in names for h in HEADS]))
        rows = json.loads(SCREEN.read_text())["heads"] if SCREEN.exists() else {}
        for name, row in pool.map(_screen, [(j, starts, o, engine) for j, o in ops.items()]):
            rows[name] = row
            print(name, row["named"]["A"], row["named"]["D"], {k: (v[0]["tokens_per_s"], short(v[0]["design"]), v[0]["used"]) for k, v in row["best"].items() if v}, flush=True)
    SCREEN.write_text(json.dumps({"label": "analytical estimate: the fitted spreadsheet of repro/what_vlsr_adds at each format's widths", "heads": rows}, indent=1) + "\n")


def short(d):
    return f"{d.get('arrays', 8)} of {d.get('rows', 64)}x{d.get('columns', 64)}, {d.get('load', 8)} rows, ports {d.get('ports', 256)}, lanes x{d.get('vector', 8) / 8:g}" + (f", bus x{d['bus']}" if d.get("bus", 1) != 1 else "")


# ---- the finalists by the engine
def _split(rows, columns, arrays, load, lanes, ports=None, bus=1):
    """Every array with a port for a read and a write of each sum in every clock, unless ``ports`` says otherwise. The local SRAM has one port a 4 KiB macro."""
    ports = ports or arrays * columns
    return dict(rows=rows, columns=columns, arrays=arrays, load=load, ports=ports, vector=int(8 * lanes), local=max(2, math.ceil(ports / 128) / 2), shared=2, **({"bus": bus} if bus != 1 else {}))


# {name: (split, the array areas it is priced at)}: the best of the screen in each format, and the same split with one thing changed
FINAL = {
    "8 of 128x64, 16 rows, lanes x3": (_split(128, 64, 8, 16, 3, 1024), (1,)),
    "8 of 128x64, 32 rows, lanes x3": (_split(128, 64, 8, 32, 3, 1024), (1,)),
    "8 of 128x64, 32 rows, lanes x2.375": (_split(128, 64, 8, 32, 2.375, 1024), (1,)),
    "8 of 128x64, 32 rows, lanes x2.5": (_split(128, 64, 8, 32, 2.5, 1024), (1,)),
    "16 of 128x32, 32 rows, lanes x2.5": (_split(128, 32, 16, 32, 2.5, 1024), (1,)),
    "16 of 128x32, 32 rows, lanes x3": (_split(128, 32, 16, 32, 3, 1024), (1,)),
    "11 of 128x64, 8 rows, lanes x2.5": (_split(128, 64, 11, 8, 2.5), (1,)),
    "23 of 64x64, 8 rows, lanes x3": (_split(64, 64, 23, 8, 3), (1,)),
    "16 of 128x32, 16 rows, lanes x2.5, bus x1.5": (_split(128, 32, 16, 16, 2.5, 1024, 1.5), (1,)),
    "16 of 128x32, 32 rows, lanes x2.5, bus x1.5": (_split(128, 32, 16, 32, 2.5, 1024, 1.5), (1,)),
    "8 of 128x32, 32 rows, lanes x2.5": (_split(128, 32, 8, 32, 2.5, 512), (0,)),
    "16 of 64x32, 16 rows, lanes x2.5": (_split(64, 32, 16, 16, 2.5, 1024), (0,)),
    "8 of 64x64, twice D's ports, lanes x3": (_split(64, 64, 8, 16, 3, 1024), (0,)),
    "11 of 64x64, 8 rows, lanes x2": (_split(64, 64, 11, 8, 2), (0,)),
    "8 of 128x64, 16 rows, lanes x2": (_split(128, 64, 8, 16, 2, 1024), (1,)),          # the controls: one thing changed, and small enough for every format
    "8 of 128x64, 32 rows, lanes x2": (_split(128, 64, 8, 32, 2, 1024), (1,)),
    "16 of 128x32, 16 rows, lanes x2.5": (_split(128, 32, 16, 16, 2.5, 1024), (1,)),
}
CONTROLS = tuple(FINAL)[-3:]
# The baseline both ways. AccelForge puts a dense product's sums in the shared SRAM where it has room, at a rate no RTL or layout has checked; our RTL has them beside the arrays.
# With 2 MiB there is no room for them, in any format; with 14 and the recurrent state kept in HBM there is.
BESIDE, SHARED = "A, sums beside the arrays", "A, sums in the shared SRAM"
FINAL.update({BESIDE: (dict(shared=2), (1,)), SHARED: (dict(shared=14, placed=True), (1,)), "D, state kept in HBM": ({**D, "placed": True}, (1,))})
BITS = {"NVFP4": ("floor", "ceil"), "MXFP4": ("floor", "ceil")}          # the tile mapper takes whole bits: 4 and 5 bracket 4.5 and 4.25


def label(job):
    return "|".join(map(str, job))


def jobs():
    """(split, format, model, users, mapper, whole bits, level), 16 users first. FP8 takes INT8's time, so only the splits its area may change are priced; one and 64 users at the slices' area
    and today's bus only, without MXFP4, which takes NVFP4's time. A split that does not fit is left out."""
    out = []
    for h in HEADS:
        for name, (d, levels) in {"A": (A, (1, 0)), "D": (D, (1, 0)), **FINAL}.items():
            for level in levels:
                for fmt in FORMATS:
                    if fmt == "BF16, both meshes" or fmt == "FP8" and name not in ("A", "D", BESIDE, SHARED, INT8_BEST, "8 of 128x64, 32 rows, lanes x3"):          # both meshes: docs/results/array_area.md
                        continue
                    if name in CONTROLS and (h != HEADS[0] or fmt == "MXFP4"):
                        continue
                    if h[1] != 16 and (level == 0 or d.get("bus", 1) != 1 or fmt == "MXFP4"):
                        continue
                    out += [(name, fmt, *h, m, bits, level) for bits in BITS.get(fmt, ("exact",)) for m in MAPPERS]
    return out


def splits_named():
    return {"A": A, "D": D, **{n: d for n, (d, _) in FINAL.items()}}


def _held(job):
    name, fmt, model, users, mapper, bits, level = job
    d = splits_named()[name]
    s = chip(fmt, d, model, mapper)
    folder = CACHE / f"{fmt.replace(' ', '_')}_{bits}_{level}_{buffer_kib(fmt, d)}"
    return s, folder, folder / f"{study.key(s, model, 'decode', users)}.pkl"


def _price(job):
    s, folder, _ = _held(job)
    study.CACHE = folder
    with built(job[1], splits_named()[job[0]], job[6], job[5]):
        try:
            return job, study.point((s, job[2], "decode", job[3]))
        except Exception as error:                                    # an engine failure is a row, not the end of the run
            return job, {"refused": f"{type(error).__name__}: {error}"[:300]}


def _over(pair):
    """Speed, energy never idle and at the same traffic of the second over the first, and the scenarios of 100 that keep the order."""
    from vlsr.compare import judge
    one, two = (_held(j)[2] for j in pair)
    if not one.exists() or not two.exists():
        return pair, None
    a, b = (study.pickle.loads(x.read_bytes()) for x in (one, two))
    if "refused" in a or "refused" in b:
        return pair, None
    j = judge({**a, "name": "A"}, {**b, "name": "B"})
    return pair, {k: [j[k]["b_over_a"], [r["share_of_draws"] for r in j[k]["sizes"]]] for k in ("speed", "energy", "energy_same_traffic")}


def keep(r):
    if "refused" in r:
        return {"refused": r["refused"]}
    bound = {}
    for o in r["kinds_of_op"].values():
        for k, v in o["bound"].items():
            bound[k] = bound.get(k, 0.0) + v
    experts = {n: 1e3 * o["time_s"] for n, o in r["kinds_of_op"].items() if n.startswith("experts.") and "act" not in n}
    return {"tokens_per_s": r["tokens"] / r["step_s"], "mj": 1e3 * r["energy_j"] / r["tokens"], "watts": r["energy_j"] / r["step_s"], "bound": {k: round(v / r["step_s"], 3) for k, v in sorted(bound.items(), key=lambda x: -x[1])[:5]},
            "experts_ms": round(sum(experts.values()), 3)}


def _fits(job):
    name, fmt, level = job
    d = splits_named()[name]
    with built(fmt, d, level):
        a = study.area(chip(fmt, d, QWEN3))
    return "|".join(map(str, job)), {"used": a["used"], "fits": "error" not in a, "array_mm2": array_mm2(fmt, d), "buffer_kib": buffer_kib(fmt, d)}


def price(workers):
    points, wanted = {}, sorted({(j[0], j[1], j[6]) for j in jobs()})
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        areas = dict(pool.map(_fits, wanted))
    todo = sorted((j for j in jobs() if areas[label((j[0], j[1], j[6]))]["fits"]), key=lambda j: (HEADS.index((j[2], j[3])) > 1, -j[6]))       # 16 users at the slices' area first
    print(len(todo), "points", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for f in as_completed([pool.submit(_price, j) for j in todo]):          # no max_tasks_per_child: Python's pool can hang as its workers retire
            job, r = f.result()
            points[label(job)] = keep(r)
            print(label(job), r.get("refused", "")[:200] or round(r["tokens"] / r["step_s"], 1), flush=True)
    pairs = [((first, *j[1:]), j) for j in todo for first in (BESIDE, SHARED, "D") if not j[0].startswith("A") and j[0] != first]
    pairs += [((INT8_BEST, *j[1:]), j) for j in todo if INT8_BEST in splits_named() and not j[0].startswith("A") and j[0] not in ("D", INT8_BEST) and j[6] == 1]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        over = {f"{label(b)} over {a[0]}": v for (a, b), v in pool.map(_over, pairs, chunksize=8) if v}
    PRICED.write_text(json.dumps({"label": "simulation; areas are analytical estimates", "splits": {n: short(d) for n, d in splits_named().items()}, "areas": areas, "points": points, "over": over}, indent=1) + "\n")


INT8_BEST = "8 of 128x64, 16 rows, lanes x3"

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if what == "equation":
        for n, d in splits_named().items():
            for f in FORMATS:
                print(f"{n:34s} {f:18s} {array_mm2(f, d):5.1f} mm2 an array ", {k: round(v) for k, v in limits(f, d).items()}, dense(f, d))
    elif what == "screen":
        screen(workers, sys.argv[3].split("|") if len(sys.argv) > 3 else None)
    elif what == "price":
        price(workers)
    else:
        import format_tables
        format_tables.main("--write" in sys.argv)
