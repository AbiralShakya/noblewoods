"""Machines and nests of the user's own (vlsr/ideas/machine, memory, nest): counted against a walk of every element, hand counts, RTL and published chips."""
import itertools
import math
import random
from dataclasses import replace

import pytest

from vlsr import export
from vlsr.ideas import compare
from vlsr.ideas import memory as M
from vlsr.ideas import nest as N
from vlsr.ideas.library import machine_published as P
from vlsr.ideas.library.machine_five import FIVE, WEIGHTS, two_arrays, wide
from vlsr.ideas.library.machine_two_units import share
from vlsr.ideas.machine import add, dram, machine, mesh, parts_table, remove, resize, simd, sram
from vlsr.memory_views import product_curve, working_set

MODEL = "data/models/smollm2_135m"
SMALL = dict(phase="train_fwd", batch=1, context=256)                                  # no sampler, so a second a run


# ---- the counting, against a walk that knows nothing of the formulas -----------------

def walk(steps, problem):
    """Bytes at every level when every turn of every loop is taken and every element is named."""
    order, units = [], set()
    for i, s in enumerate(steps):
        order += [(i, d, n, False) for d, n in s.loops]
        units |= {len(order) + q for q, (_, _, axis) in enumerate(s.spread) if axis == "units"}
        order += [(i, d, n, True) for d, n, _ in s.spread]
    left, loops = dict(problem.dims), []
    for i, d, n, space in order:
        left[d] //= n
        loops.append((i, d, n, space, left[d]))

    def elements(t, below, at):
        low, size = dict.fromkeys(problem.dims, 0), dict(problem.dims)
        for (i, d, _, _, step), v in zip(loops, at):
            if i < below:
                low[d] += v * step
                size[d] = step
        axes = [{sum(k * v for (_, k), v in zip(c, vs)) for vs in itertools.product(*(range(low[d], low[d] + size[d]) for d, _ in c))} for c in t.index]
        return frozenset(itertools.product(*axes))

    out = {}
    for role, t in problem.tensors.items():
        chain = [i for i, s in enumerate(steps) if s.keep is None or role in s.keep] + ["unit"]
        for p, c in zip(chain, chain[1:]):
            below = len(steps) if c == "unit" else c
            turn = [j for j, l in enumerate(loops) if not l[3] and l[0] < below]
            above = [j for j, l in enumerate(loops) if l[3] and l[0] < p]
            fan = [j for j, l in enumerate(loops) if l[3] and p <= l[0] < below]
            child = parent = again = 0
            for a in itertools.product(*(range(loops[j][2]) for j in above)):
                held, seen = {}, set()
                for b in itertools.product(*(range(loops[j][2]) for j in turn)):
                    sent = {}
                    for f in itertools.product(*(range(loops[j][2]) for j in fan)):
                        at = [0] * len(loops)
                        for js, vs in ((above, a), (turn, b), (fan, f)):
                            for j, v in zip(js, vs):
                                at[j] = v
                        now = elements(t, below, at)
                        new = now if c == "unit" else now - held.get(f, frozenset())
                        held[f] = now
                        child += len(new)
                        sent.setdefault(tuple(v for j, v in zip(fan, f) if j in units), set()).update(new)
                    for group in sent.values():
                        parent += len(group)
                        again += len(group & seen)
                        seen |= group
            here = out.setdefault((p, role), [0, 0])
            if t.output:
                here[0] += again
                here[1] += parent
            else:
                here[0] += parent
            if c != "unit":
                there = out.setdefault((c, role), [0, 0])
                there[0 if t.output else 1] += child
                there[1] += again if t.output else 0
    return out


@pytest.mark.parametrize("seed", range(4))
def test_a_nest_moves_what_a_walk_of_its_elements_moves(seed):
    rng = random.Random(seed)
    for _ in range(60):
        window = rng.random() < 0.4
        names = ("E", "R", "C", "N") if window else ("M", "N", "K")
        dims, steps = dict.fromkeys(names, 1), []
        for i in range(rng.choice([2, 3])):
            loops, spread = [], []
            for d in rng.sample(names, len(names)):
                if (f := rng.choice([1, 1, 2, 3])) > 1 and dims[d] * f <= 6:
                    loops.append((d, f))
                    dims[d] *= f
            for axis in ("x", "y", "units"):
                d, f = rng.choice(names), rng.choice([1, 2, 3])
                if f > 1 and dims[d] * f <= 6:
                    spread.append((d, f, axis))
                    dims[d] *= f
            steps.append(N.Step(f"L{i}", tuple(loops), tuple(spread), None if i == 0 else tuple(r for r in "ABC" if rng.random() < 0.7)))
        text = {"A": rng.choice(["E + R, C", "2*E + R, C"]), "B": "R, C, N", "C": "E, N"} if window else {"A": "M, K", "B": "K, N", "C": "M, N"}
        problem = N.Problem(dims, {r: N.Tensor(r, N.index(t), 1.0, r == "C", 1.0) for r, t in text.items()})
        box = N.Machine({s.level: N.Level(s.level, 1e9, 1e9, 10 ** 6) for s in steps}, slots=10 ** 6)
        found = N.analyse(steps, problem, box)
        for (i, role), (read, write) in walk(steps, problem).items():
            got = found.traffic[f"L{i}"][role]
            assert (got.read_bytes, got.write_bytes) == pytest.approx((read, write)), (steps, role)


def test_uneven_tiles_are_counted_at_their_size():
    """100 rows of 1,000 products by tiles of 64: 16 folds of K, and the last holds 40."""
    m = N.Machine({"far": N.Level("far", 1e9, 1e9), "near": N.Level("near", 1e9, 1e9), "pe": N.Level("pe", 2, 1e9, 4096)}, slots=4096)
    nest = [{"level": "far", "for": [["N", "rest"], ["K", "rest"]]}, {"level": "near", "for": [["M", "rest"]], "keep": ["A", "C"], "spread": [["K", 64], ["N", 64]]}, {"level": "pe", "keep": ["B"]}]
    got = N.plan(nest, N.product(100, 300, 1000, sums=4), m, homes={"A": "near", "B": "far", "C": "near"})
    assert got.traffic["far"]["B"].read_bytes == pytest.approx(300 * 1000)
    assert got.traffic["near"]["A"].read_bytes == pytest.approx(100 * 1000 * math.ceil(300 / 64))
    assert got.traffic["near"]["C"].read_bytes == pytest.approx(100 * 300 * 4 * (math.ceil(1000 / 64) - 1))
    assert got.compute_cycles == 100 * 5 * 16
    assert got.utilization + sum(got.lost.values()) == pytest.approx(1)


@pytest.mark.parametrize("reuse", (1, 2, 4, 16))
@pytest.mark.parametrize("load", (0.25, 1, 2, 4))
def test_a_double_buffer_takes_the_time_of_its_events(reuse, load):
    """64 turns of 100 clocks; one in ``reuse`` needs a new tile, whose transfer may start when the tile before it is taken into use."""
    turns, work, transfer = 64, 100, load * 100 * reuse
    port, done = 0.0, []
    for i in range(turns):
        if i % reuse == 0:
            spare = (i // reuse - 1) * reuse - 1                 # the last turn that needed the buffer this tile goes into
            port = max(port, done[spare] if spare >= 0 else 0.0) + transfer
        done.append(max(port if i % reuse == 0 else 0.0, done[-1] if done else 0.0) + work)
    box = N.Machine({"far": N.Level("far", 1e12, 1.0), "near": N.Level("near", 1e12, 1e12)}, slots=1)
    zero = lambda name, text, **more: N.Tensor(name, N.index(text), 0.0, **more)
    problem = N.Problem({"N": turns // reuse, "M": reuse, "W": work}, {"A": zero("A", "W"), "B": N.Tensor("B", N.index("N"), float(transfer)), "C": zero("C", "N, M", output=True)})
    nest = [{"level": "far", "for": [["N", "rest"], ["M", "rest"]]}, {"level": "near", "for": [["W", "rest"]]}]
    assert N.plan(nest, problem, box, homes={"A": "near"}).cycles == pytest.approx(done[-1], rel=1e-6)


def test_a_port_that_finishes_its_bursts_is_slower_than_a_nest_says():
    """Known limit. Weights every 16 turns and inputs every turn share a port that serves them in order; the nest lets inputs pass."""
    turns, reuse, work, small = 64, 16, 100, 30
    errors = []
    for load in (0.5, 0.9, 1.0, 1.1, 2.0):
        big = (load * work - small) * reuse
        port, done = 0.0, []
        for i in range(turns):
            if i % reuse == 0:
                spare = (i // reuse - 1) * reuse - 1
                port = max(port, done[spare] if spare >= 0 else 0.0) + big
            port = max(port, done[i - 2] if i >= 2 else 0.0) + small
            done.append(max(port, done[-1] if done else 0.0) + work)
        box = N.Machine({"far": N.Level("far", 1e12, 1.0), "near": N.Level("near", 1e12, 1e12)}, slots=1)
        problem = N.Problem({"N": turns // reuse, "M": reuse, "W": work}, {"A": N.Tensor("A", N.index("N, M"), float(small)), "B": N.Tensor("B", N.index("N"), float(big)),
                                                                          "C": N.Tensor("C", N.index("W"), 0.0, True)})
        nest = [{"level": "far", "for": [["N", "rest"], ["M", "rest"]]}, {"level": "near", "for": [["W", "rest"]]}]
        errors.append(N.plan(nest, problem, box, homes={"C": "near"}).cycles / done[-1] - 1)
    assert min(errors) == pytest.approx(-0.28, abs=0.01) and max(errors) < 0


def test_the_network_is_the_published_model():
    """Luczynski et al., HPDC 2024: lemmas 4.1, 5.2 and 5.4 in words of four bytes."""
    p, words = 144, 10
    for reduce, expected in (("chain", words + 6 * (p - 1)), ("two_phase", max(2 * words, 2 * words - 2 * words / 12 + p) + 22 * 5)):
        net = N.Network("n", "line", {"x": p}, width=4, hop=1, ramp=2, add=1, reduce=reduce)
        busy, reach, _ = N._line(net, "C", 4 * words, {"x": p}, {"x": False}, True, 4 * words)
        assert busy + reach == pytest.approx(expected)
    busy, reach, hops = N._line(net, "A", 4 * words, {"x": p}, {"x": False}, False, 4 * words)
    assert (busy + reach, hops) == (words + p + 4, 4 * words * p)


# ---- a user's schedule is checked, not trusted ---------------------------------------

GOOD = [{"level": "far", "for": [["N", "rest"], ["K", "rest"]]}, {"level": "near", "for": [["M", "rest"]], "spread": [["K", 8, "y"], ["N", 8, "x"]], "via": "wires", "keep": ["A", "C"]}, {"level": "pe", "keep": ["B"]}]
BOX = N.Machine({"far": N.Level("far", 1e9, 64), "near": N.Level("near", 4096, 64), "pe": N.Level("pe", 2, 1e9, 64, keeps=("B",))},
                {"wires": N.Network("wires", "line", {"x": 8, "y": 8}, 8)}, slots=64)


@pytest.mark.parametrize("change, message", [
    ({0: {"for": [["N", "rest"], ["K", 2]]}}, r"loops over K cover 16 of 64"),
    ({0: {"for": [["N", "rest"], ["Q", 2]]}}, r"no dimension 'Q'"),
    ({0: {"for": [["N", "M + X"]]}}, r"names 'X'"),
    ({0: {"for": [["N", 0]]}}, r"positive whole number"),
    ({0: {"level": "attic"}}, r"no level 'attic'; the machine has far, near, pe"),
    ({1: {"via": "tubes"}}, r"no network 'tubes'"),
    ({1: {"spread": [["K", 16, "y"], ["N", 8, "x"]]}}, r"16 stops along 'y' of 'wires', which has 8"),
    ({1: {"spread": [["K", 8, "z"]]}}, r"has no axis 'z'"),
    ({1: {"keep": ["A", "Z"]}}, r"no tensor 'Z'"),
    ({1: {"keeps": ["A"]}}, r"unknown keeps"),
    ({1: {"overlap": "perhaps"}}, r"stream, tile or none"),
    ({0: {"for": [["K", "rest"], ["N", 1]]}, 1: {"for": [["N", "rest"], ["M", "rest"]]}}, r"'near' must hold 4,608 B a copy \(A 256 twice, for the next tile, C 4,096\) and has 4,096"),
    ({2: {"keep": ["B", "C"]}}, r"'pe' cannot hold C; it is built for B"),
])
def test_a_wrong_nest_says_what_is_wrong(change, message):
    nest = [{**entry, **change.get(i, {})} for i, entry in enumerate(GOOD)]
    with pytest.raises(N.NestError, match=message):
        N.plan(nest, N.product(32, 32, 64, sums=4), BOX)


def test_more_multipliers_than_the_unit_has():
    with pytest.raises(N.NestError, match="multiplies 64 pairs at once; the unit can take 32"):
        N.plan(GOOD, N.product(32, 32, 64), replace(BOX, slots=32))


def test_a_typo_in_an_operation_or_a_claim_that_does_not_hold():
    chip = M.dataflow(two_arrays(), "q_porj", WEIGHTS, unit="weights")
    with pytest.raises(ValueError, match="no operation takes the nest for 'q_porj'; did you mean q_proj"):
        export.capture(MODEL, chip, **SMALL)
    chip = M.dataflow(two_arrays(), "q_proj", WEIGHTS, unit="weights", carried=["A"])
    with pytest.raises(ValueError, match="A is said to be in place, but no earlier operation"):
        export.capture(MODEL, chip, **SMALL)


# ---- parts ---------------------------------------------------------------------------

def tiny(**more):
    return machine("tiny", node=7, clock_ghz=1.0, parts=[simd("core", 8, count=4), sram("near", "1MiB", bytes_per_clock=256, resident=["activation"], workspace="512KiB"),
                                                         dram("far", "8GiB", "100GB/s", pj_per_bit=4.0, source="test", through=["near"])], **more)


def test_a_part_put_back_leaves_the_machine_as_it_was():
    chip = tiny()
    assert resize(chip, "near", size="1MiB") == chip
    assert remove(add(chip, mesh("noc", 2, 2, bytes_per_clock=8, stop_mm=0.5)), "noc") == chip
    preset = M.hardware({"extends": "google_tpu_v5e"})
    assert resize(preset, "vmem", size=preset["memory"][0]["capacity"]) == preset


def test_twice_the_memory_from_the_pack():
    rows = [{r["part"]: r for r in parts_table(c)}["near"] for c in (tiny(), resize(tiny(), "near", size="2MiB"))]
    assert rows[1]["area_mm2"] / rows[0]["area_mm2"] == pytest.approx(2, rel=0.01)
    assert rows[1]["leakage_w"] / rows[0]["leakage_w"] == pytest.approx(2, rel=0.01)
    assert 1.0 < rows[1]["energy_pj"] / rows[0]["energy_pj"] < math.sqrt(2)         # the wires grow with the side, the macros do not


@pytest.mark.parametrize("make, message", [
    (lambda: resize(tiny(), "nera", size="2MiB"), "no part 'nera'; the machine has core, near, far"),
    (lambda: resize(tiny(), "near", sise="2MiB"), "which has size, count"),
    (lambda: resize(tiny(), "near", bytes_per_clock=1e6), "need 250000 macros at once"),
    (lambda: resize(tiny(), "machine", node=6), "not in the node table"),
    (lambda: tiny(area_mm2=0.1), "the parts take"),
    (lambda: add(tiny(), sram("near", "1MiB", bytes_per_clock=8)), "there already is a part 'near'"),
    (lambda: remove(two_arrays(), "sums"), "sums is still used by the nest"),
    (lambda: M.place(tiny(), "wieght", "near"), "no tensor class 'wieght'"),
    (lambda: M.bypass(two_arrays(), ".*proj.*", "buffer", "B"), "does not keep B|no nest"),
    (lambda: dram("x", "1GiB", "1GB/s", pj_per_bit=1.0, source=" "), "needs its source"),
])
def test_an_impossible_part_says_why(make, message):
    with pytest.raises(N.NestError, match=message):
        make()


# ---- in the engine -------------------------------------------------------------------

@pytest.mark.parametrize("name", FIVE)
def test_five_machines_run_and_their_books_balance(name):
    report, result = export.capture(MODEL, FIVE[name](), **SMALL)
    tables = export.rows(report, result)
    moved = {}
    for r in tables["traffic"]:
        moved[r["level"]] = moved.get(r["level"], 0.0) + r["read_bytes"] + r["write_bytes"]
    boundary = {b["name"]: b["bytes_per_step"] for b in report["boundaries"] if b["bytes_per_step"]}
    assert {k: moved[k] for k in boundary} == pytest.approx(boundary)
    assert all(r["share"] is None or r["share"] <= 1 + 1e-9 for r in tables["occupancy"])
    mine = [r for r in tables["mapping"] if r["chosen_by"] == "user"]
    assert len(mine) == len(tables["mapping"]) and all(0 < r["utilization"] <= 1 for r in mine)


def test_a_level_that_is_skipped_carries_nothing_of_the_tensor():
    before, after = (export.rows(*export.capture(MODEL, chip, **SMALL))["traffic"] for chip in (wide(), M.bypass(wide(), ".*", "buffer", "B")))
    through = lambda rows: sum(r["read_bytes"] + r["write_bytes"] for r in rows if r["level"] == "buffer" and r["class"] == "weight" and r["operation"].endswith("proj"))
    assert through(before) > 0 and through(after) == 0


def test_the_parts_of_a_split_product_add_up():
    found = compare(share(r".*proj", 0.75), MODEL, two_arrays(), **SMALL)
    before, after = (side.result["traffic_log"]["step"] for side in (found.before, found.after))
    assert sum(op.flops for op in after.ops) == pytest.approx(sum(op.flops for op in before.ops))
    writes = lambda step: sum(a.write_bytes for op in step.ops for a in op.accesses)
    reads = lambda step, cls: sum(a.read_bytes for op in step.ops for a in op.accesses if a.tensor.cls == cls)
    assert writes(after) == pytest.approx(writes(before))
    assert reads(after, "activation") == pytest.approx(reads(before, "activation"))
    assert reads(after, "weight") > reads(before, "weight")                         # each part reads the whole matrix


def test_the_engines_own_plan_reads_as_a_nest_and_moves_the_same_bytes():
    from vlsr import bundled
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import hardware_spec
    from vlsr.evaluate import evaluate
    from vlsr.ir import Workload
    from vlsr.mappers.base import is_available
    if not is_available("accelforge"):
        pytest.skip("AccelForge is not installed: the engine makes no tile plan")
    hw = hardware_spec(compile_chip(bundled.chip("nw45_vlsr_realistic")), MODEL, 16, 256)
    step = Workload("two products", "decode", 16, 1, 16, [P._product("up", 16, 2048, 1024, "int8"), P._product("down", 16, 1024, 3072, "int8")])
    run = lambda s: evaluate(hw, s, mapper="accelforge", exclude_terms=("thermal",)).to_dict()
    first = run(step)
    homes = {r["tensor"]: r["level"] for r in first["residency"]}
    mine = step
    for op, record in zip(step.ops, first["ops"]):
        mine = M.dataflow(mine, op.name, M.as_nest(record["tile_plans"][op.name], op, hw.unit("mxu"), homes))
    for a, b in zip(first["ops"], run(mine)["ops"]):
        assert b["bytes_by_level"]["hbm"] == pytest.approx(a["bytes_by_level"]["hbm"])
        assert sum(b["bytes_by_level"].values()) == pytest.approx(sum(a["bytes_by_level"].values()), rel=0.12)     # the engine reads each sum once more, before its first fold


# ---- against machines that exist -----------------------------------------------------

def test_tpu_v1_waits_for_its_weights_as_published():
    rows = {r["app"]: r for r in P.tpu_v1_table()}
    for key in ("active", "shift", "stall"):
        assert rows["MLP0"][key] == pytest.approx(rows["MLP0"][f"{key}_published"], abs=0.01)
    assert rows["CNN0"]["tops"] == pytest.approx(86.0, rel=0.05)


def test_eyeriss_by_its_own_mapping():
    for r in P.eyeriss_table():
        assert r["cells"] == r["cells_published"]
        assert r["dram_mb"] == pytest.approx(r["dram_mb_published"], rel=0.01)
        assert -0.13 < r["ms"] / r["ms_published"] - 1 < 0.02
        assert abs(r["buffer_mb"] / r["buffer_mb_published"] - 1) < (0.09 if r["layer"] != "CONV3" else 0.45)       # the paper's own two tables disagree there


def test_a_wafer_has_distances():
    errors = {how: [r["error"] for r in P.wafer_table() if r["reduce"] == how] for how in ("chain", "two_phase")}
    assert max(map(abs, errors["chain"])) < 0.08
    assert -0.25 < min(errors["two_phase"]) and max(errors["two_phase"]) < 0


def test_short_vectors_cost_what_a_nest_does_not_know():
    """WaferLLM's matrix-matrix product: what is left of a turn depends on the tile alone, whatever the matrix and the number of cores."""
    left = {(r["n"], r["side"]): r["left_a_turn"] for r in P.gemm_table()}
    assert left[2048, 180] == pytest.approx(left[4096, 360], rel=0.03) and left[2048, 180] == pytest.approx(left[8192, 720], rel=0.03)      # tiles of 12
    assert left[2048, 360] == pytest.approx(left[4096, 720], rel=0.03)                                                                          # tiles of 6


def test_folds_take_what_scale_sim_says():
    for r in P.scalesim_table():
        assert abs(float(r["worst"].rstrip("%"))) < 2.6, r


def test_our_arrays_as_in_rtl():
    errors = {(r["product"], r["shape"]): r["error"] for r in P.array_table()}
    assert all(abs(errors["dense", s]) < 0.03 for s in P.SHAPES)
    assert all(-0.09 < e < 0 for (p, _), e in errors.items() if p != "dense")       # refresh, which a nest does not have
    assert all(abs(r["error"]) < 0.08 for r in P.sums_table())


# ---- views ---------------------------------------------------------------------------

def test_no_tiling_beats_the_bound_and_a_good_one_comes_close():
    rows = product_curve(512, 512, 512, [2.0 ** e for e in range(4, 21)])
    traffic = [r["traffic_bytes"] for r in rows]
    assert all(r["bound_bytes"] <= r["traffic_bytes"] <= 2.5 * r["bound_bytes"] for r in rows)
    assert traffic == sorted(traffic, reverse=True) and traffic[-1] == 3 * 512 * 512


def test_the_working_set_is_an_lru_memory():
    """Against a memory that really keeps whole tensors and throws out the oldest."""
    from vlsr.ir import Access, Op, Tensor, Workload
    rng = random.Random(1)
    pool = [Tensor(f"t{i}", "weight" if i < 4 else "activation", float(rng.choice([1, 2, 3, 5])), "int8") for i in range(9)]
    ops, seen = [], set()
    for i in range(60):
        t = rng.choice(pool)
        first = t.cls == "activation" and t.name not in seen
        seen.add(t.name)
        ops.append(Op(f"o{i}", "vector", "decode", 1.0, "int8", (Access(t, **({"write_bytes": t.bytes} if first else {"read_bytes": t.bytes})),)))
    step = Workload("w", "decode", 1, 1, 1, ops)
    for size in (3.0, 5.0, 8.0, 12.0, 20.0, 40.0):
        inside, dirty, moved = [], set(), 0.0
        for i, op in enumerate(ops):
            t, write = op.accesses[0].tensor, op.accesses[0].write_bytes
            here = t in inside
            if here:
                inside.remove(t)
            if t.bytes > size:
                moved += t.bytes
                continue
            moved += 0.0 if here or write else t.bytes
            dirty |= {t} if write else set()
            inside.append(t)
            while sum(x.bytes for x in inside) > size:
                gone = inside.pop(0)
                if gone in dirty and any(o.accesses[0].tensor is gone and o.accesses[0].read_bytes for o in ops[i + 1:]):
                    moved += gone.bytes
                dirty.discard(gone)
        assert working_set(step, [size])[0]["traffic_bytes"] == pytest.approx(moved)
