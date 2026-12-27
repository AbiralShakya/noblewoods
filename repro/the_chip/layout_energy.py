"""D's energy against A's with what the laid-out slices measured in place of what the engine assumes (docs/results/the_chip.md). An estimate from layout: 8 of 64 columns, INT8, no glitches.

    R=physical/openroad/array_slice/results
    python repro/the_chip/layout_energy.py slices --A $R/a_wide30.json --D $R/d_flat8r30.json --narrow $R/a_stacked30.json      the slices' figures from their result files: writes slices.json and
                                                                                every table and sentence of the page that rests on them, in seconds. --narrow is A in its other shape
    OMP_NUM_THREADS=1 python repro/the_chip/layout_energy.py run [WORKERS]      the steps again -> layout_energy.json, under a minute on 12 cores; only after a change of the engine
    python repro/the_chip/layout_energy.py                                      the table

Four accounts of the same two chips, all at the same traffic (vlsr/same_traffic.py):
  while busy   the engine, plus D's extra clock energy while its arrays work
  always       the engine, plus the same at every clock of the period, waiting for the next batch included
  replaced     every INT8 product's own energy, its clock and its weight load taken out of the engine's answer and the slice's put in, on both chips. BF16 products stay the engine's.
               The engine's own glitches, the same on both chips, stay
  glitches     the same with all glitches of the slice's gates in place of the engine's 42% of a single cell's"""
import argparse
import copy
import json
import math
import multiprocessing
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import complete_chip as c  # noqa: E402

HELD = c.HERE / "layout_energy.json"
MEASURED = c.HERE / "slices.json"                                # what the slices of 8 columns take, and which runs say so
SLICES = 8 * 8                                                   # eight arrays of 64 columns


def slices():
    return json.loads(MEASURED.read_text())


def line(s, glitches=""):
    """(a, b): a multiply-add takes a + b / vectors pJ, through the two measured points. a is what each one costs, b what one tile costs and its vectors share."""
    full, few = s[f"mac_pj_16{glitches}"], s[f"mac_pj_2{glitches}"]
    b = (few - full) / (1 / 2 - 1 / 16)
    return full - b / 16, b


def engine_glitch_pj():
    from vlsr import array_corrections as ac
    return ac.SPICE_SHARE * (ac._blocks()["g32"]["pj_per_mac_with_glitches"] - ac._blocks()["g32"]["pj_per_mac"])


def one(job):
    name, cell, mapper = job
    from vlsr import roofline
    from vlsr.backends import openroad
    from vlsr.ideas.circuits import _without_ranges
    s, kib = c.chip(**c.CHIPS[name])
    s = copy.deepcopy(s)
    if mapper == "analytic":
        s["options"] = {"mapper": mapper}
    c.sized(kib)
    with tempfile.TemporaryDirectory() as folder, _without_ranges():
        path = Path(folder) / "chip.yaml"
        path.write_text(yaml.safe_dump(s))
        hw, result, _, _ = roofline._evaluate_one(str(c.ROOT / "data/models" / cell[0] / "config.json"), str(path), cell[1], cell[2], c.study.CONTEXT, None, None, None)
    r = result["report"]
    unit = next(u for u in hw.compute if u.name == "mxu")
    array_clock = hw.meta["compute_powered_idle_w"]["mxu"] / (unit.freq_ghz * 1e9)                        # joules a clock, all arrays
    out = {"step_s": r["step_time_s"], "energy_j": r["chip_energy_j"], "tokens": r["tokens_per_step"], "clock_ghz": unit.freq_ghz, "array_clock_pj": 1e12 * array_clock / unit.count,
           "engine_mac_pj": unit.energy_pj_per_mac["int8"] - engine_glitch_pj(), "engine_load_pj": unit.stationary_write_energy_pj["int8"],
           "idle_w": sum(v for k, v in r["energy_by_component"].items() if k == "static" or k.startswith("static:")) / r["step_time_s"],
           "busy_s": sum(o["terms_s"].get("compute:mxu", 0.0) for o in r["ops"]), "engine_int8_clock_pj": 64 * next(b for b in openroad.block_library()["blocks"] if b["format"] == "int8")["measured"]["real"]["idle_pj_per_cycle"], "engine_j": 0.0, "int8_macs": 0.0, "int8_tile_macs": 0.0, "expert_wait_clocks": 0.0}
    for o in r["ops"]:
        busy = o["terms_s"].get("compute:mxu", 0.0)
        if o["compute_fmt"] != "int8" or not o["mapper"] or not busy:
            continue
        macs, expert = o["flops"] / 2, ".experts." in o["name"]
        read = (o["bytes_by_link"].get("hbm_attachment") or {}).get("read_bytes", 0)
        vectors = max(1.0, macs / read) if expert and read else c.study.CONTEXT if cell[1] == "prefill" else cell[2]
        out["int8_macs"] += macs
        out["int8_tile_macs"] += macs / vectors
        out["engine_j"] += 1e-12 * macs * (out["engine_mac_pj"] + out["engine_load_pj"] / vectors) + array_clock * busy * unit.freq_ghz * 1e9
        if expert:                                       # clocks behind the bus. A dense tile's wait for its sums is in the measured figure
            out["expert_wait_clocks"] += max(0.0, o["time_s"] - busy) * unit.freq_ghz * 1e9
    return job, out


def run(workers):
    jobs = [(n, cell, m) for n in ("A", "D") for cell in c.CELLS for m in c.MAPPERS if not c.heavy((n, cell, m))]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        HELD.write_text(json.dumps({"label": "estimate from layout, on simulated steps", "points": {c.name_of(*j): r for j, r in pool.map(one, jobs)}}, indent=1) + "\n")
    verdicts()


def layout_j(r, s, glitches=""):
    """Joules of a step's INT8 products by the slice."""
    each, tile = line(s, glitches)
    return 1e-12 * (each * r["int8_macs"] + tile * r["int8_tile_macs"] + s["clock_pj"] * SLICES * r["expert_wait_clocks"])


ACCOUNTS = ("engine", "while busy", "always", "replaced", "glitches")


def added_j(a, d, now=None):
    """{account: joules added to a step of A and of D}"""
    s = now or slices()
    own = 1e-12 * engine_glitch_pj()
    watts = 1e-12 * (s["D"]["clock_pj"] - s["A"]["clock_pj"]) * SLICES * d["clock_ghz"] * 1e9
    return {"engine": (0.0, 0.0), "while busy": (0.0, watts * d["busy_s"]), "always": (0.0, watts * max(a["step_s"], d["step_s"])), "replaced": (layout_j(a, s["A"]) - a["engine_j"], layout_j(d, s["D"]) - d["engine_j"]),
            "glitches": tuple(layout_j(r, s[n], "_glitches") - r["engine_j"] - own * r["int8_macs"] for n, r in (("A", a), ("D", d)))}


def ratios(a, d, now=None):
    """{account: D over A at the same traffic}"""
    from vlsr.same_traffic import ratio
    return {k: ratio(a["energy_j"] + x, a["step_s"], a["idle_w"], d["energy_j"] + y, d["step_s"], d["idle_w"]) for k, (x, y) in added_j(a, d, now).items()}


def judged(cell, mapper, a, d):
    """{account: [D over A at the same traffic, scenarios that keep the order by the size of a side's own error]}. What an account adds goes on the arrays' own energy and clock."""
    from vlsr.compare import judge
    out = {}
    for account, added in added_j(a, d).items():
        sides = []
        for name, more in zip("AD", added):
            p = c.cached(name, cell, mapper)
            parts = [k for k in ("compute:mxu", "clock:mxu") if k in p["energy"]]
            by = 1 + more / sum(p["energy"][k][0] for k in parts)
            assert by > 0, (name, cell, mapper)
            sides.append({**p, "name": name, "energy_j": p["energy_j"] + more, "energy": {k: ((v[0] * by, *v[1:]) if k in parts else v) for k, v in p["energy"].items()}})
        j = judge(*sides)["energy_same_traffic"]
        out[account] = [j["b_over_a"], [r["share_of_draws"] for r in j["sizes"]]]
    return out


def verdicts():
    """Every cell judged again from the points priced on this computer (complete_chip.py run). Where there are none, what was stored for these slices."""
    held = json.loads(HELD.read_text())
    found, points = {}, held["points"]
    for cell in c.CELLS:
        for m in c.MAPPERS:
            a, d = points.get(c.name_of("A", cell, m)), points.get(c.name_of("D", cell, m))
            if a and d:
                if not c.cached("A", cell, m) or not c.cached("D", cell, m):
                    if held.get("judged_with") != slices():
                        raise SystemExit("New figures need the priced points: run complete_chip.py run first (about 15 minutes), then this again.")
                    return held["verdicts"]
                found["|".join(map(str, (*cell, m)))] = judged(cell, m, a, d)
    HELD.write_text(json.dumps({**held, "judged_with": slices(), "verdicts": found}, indent=1) + "\n")
    return found


def found(cell):
    held = json.loads(HELD.read_text())["verdicts"]
    return [held.get("|".join(map(str, (*cell, m)))) for m in c.MAPPERS]


def table():
    lines = ["| D over A, energy at the same traffic, AccelForge / analytic mapper | Engine | D's extra clock added, arrays at work | the same, at all times | **INT8 products as laid out, both chips**, no glitches | the same, all glitches |", "|---|---:|---:|---:|---:|---:|"]
    for cell in c.CELLS:
        lines.append(f"| {c.SHORT[cell[0]]}, {'prompt' if cell[1] == 'prefill' else f'{cell[2]} user' + 's' * (cell[2] > 1)} | "
                     + " | ".join(" / ".join(f"{v[k][0]:.3f}{c.mark(v[k])}" if v else "-" for v in found(cell)) for k in ACCOUNTS) + " |")
    return lines


def slice_table():
    """The slices' figures beside what the engine charges for the same: the INT8 mesh alone, no glitches, over the clocks in which the engine says the array works (a tile loads in 8 clocks on A, 4 on D)."""
    s, r = slices(), json.loads(HELD.read_text())["points"]
    p = {n: r[c.name_of(n, (c.QWEN4, "decode", 16), "analytic")] for n in "AD"}

    def engine(n, vectors):
        clocks = max(vectors, {"A": 8, "D": 4}[n])
        return p[n]["engine_mac_pj"] + p[n]["engine_load_pj"] / vectors + p[n]["engine_int8_clock_pj"] * clocks / (4096 * vectors)
    n = s["A_narrow"]
    lines = ["| 8 columns | A, narrow | **A** | **D** | What the engine charges A and D for the same |", "|---|---:|---:|---:|---|",
             f"| Clock alone, pJ a clock | {n['clock_pj']:.0f} | {s['A']['clock_pj']:.0f} | {s['D']['clock_pj']:.0f} | {p['A']['engine_int8_clock_pj'] / 8:.0f} for the INT8 mesh, **the same for both**; {p['A']['array_clock_pj'] / 8:,.0f} with the BF16 mesh beside it |"]
    for v in (16, 2):
        lines.append(f"| A multiply-add, {v} vectors a tile, pJ: no glitches, all | " + " | ".join(f"{x[f'mac_pj_{v}']:.2f}, {x[f'mac_pj_{v}_glitches']:.2f}" for x in (n, s["A"], s["D"])) + f" | {engine('A', v):.2f} and {engine('D', v):.2f}, no glitches |")
    lines.append("| Period at the slow library, ns | " + " | ".join(f"{x['slow_ns']:.2f}" for x in (n, s["A"], s["D"])) + " | 6.02, typical times 1.92 |")
    extra, cell = s["D"]["clock_pj"] - s["A"]["clock_pj"], (c.QWEN4, "decode", 16)
    ends = [ratios(r[c.name_of("A", cell, "accelforge")], r[c.name_of("D", cell, "accelforge")], {**s, "A": x})["replaced"] for x in (n, s["A"])]
    less = lambda k: 100 * (1 - s["A"][k] / n[k])
    return lines + ["", f"Source: {s['source']}", "", f"D's clock takes {extra:.0f} pJ a slice a clock more than A's, {1e-12 * extra * SLICES * p['D']['clock_ghz'] * 1e9:.2f} W on 64 slices, and the engine charges it to nobody. "
                    f"With 1 token a tile, outside what was measured, the straight line in 1/vectors gives {sum(line(s['A'])):.1f} pJ a multiply-add in A and {sum(line(s['D'])):.1f} in D.",
                    "", f"**What the shape alone changed:** A through the same flow in one stack of macros, 130 um narrower, takes more: the wide block saves {n['clock_pj'] - s['A']['clock_pj']:.0f} pJ a clock, {less('mac_pj_16'):.0f}% a multiply-add at 16 vectors and {less('mac_pj_2'):.0f}% at 2. "
                    f"Against the narrow A, D would be at {ends[0]:.3f} on the hybrid model at 16 users; against the wide one it is at {ends[1]:.3f} (AccelForge, no glitches). D was laid out wide only, so the wide A is the fair one."]


def answer():
    """The page's sentences that rest on the slices."""
    def of(cells, account):
        return [v[account] for cell in cells for v in found(cell) if v]

    def said(values):
        """'3 to 5% under', or both ends where they lie on two sides"""
        low, high = min(v[0] for v in values), max(v[0] for v in values)
        side = lambda x: f"{abs(100 * (x - 1)):.1f}% {'over' if x > 1 else 'under'}"
        if (low - 1) * (high - 1) > 0:
            near, far = sorted((low, high), key=lambda x: abs(x - 1))
            return f"{abs(100 * (near - 1)):.1f} to {side(far)}"
        return f"{side(low)} to {side(high)}"
    hybrid = [x for x in c.CELLS if x[0] == c.QWEN4 and x[1] == "decode"]
    at16 = [x for x in hybrid if x[2] == 16]
    shares = [math.floor(100 * v[1][0] + 1e-9) for k in ("replaced", "glitches") for v in of(hybrid, k) if v[1][0] is not None]
    turned = (of(at16, "engine")[0][0] - 1) * (of(at16, "replaced")[0][0] - 1) < 0
    return [f"Energy at the same traffic, hybrid model, D against A: the engine says {said(of(at16, 'engine'))} at 16 users. With the energies of the laid-out arrays in its place (estimate from layout) it is **{said(of(at16, 'replaced'))} at 16 users**, {said(of(at16, 'glitches'))} with every glitch counted, "
            f"and {said(of(hybrid, 'replaced'))} at 1, 16 and 64 users. {'The sign turns.' if turned else 'The sign stays.'} At most {max(shares)} of 100 scenarios keep that order even at x1.04 a side, so "
            f"{'neither chip is shown to take less' if max(shares) < 95 else 'it is kept at the smallest size'}.",
            "", f"The same without glitches for the rest: dense models at one user {said(of([x for x in c.CELLS if x[0] != c.QWEN4 and x[1:] == ('decode', 1)], 'replaced'))}; Muse Glimmer at 16 and 64 users "
            f"{said(of([x for x in c.CELLS if x[0] == c.MUSE and x[1] == 'decode' and x[2] > 1], 'replaced'))}; Qwen3-8B there {said(of([x for x in c.CELLS if x[0] == c.QWEN3 and x[1] == 'decode' and x[2] > 1], 'replaced'))}."]


def read(path):
    """A slice's figures out of its result file (physical/openroad/array_slice/collect.py)."""
    r = json.loads(Path(path).read_text())[0]
    e = r["energy"]["pj_a_multiply_add"]
    for corner in ("slow", "typical"):
        if r["drc_violations"] or r[corner]["hold_violations"]:
            print(f"{path}: not clean at {corner}")
    return {"file": str(Path(path).resolve().relative_to(c.ROOT)), "clock_pj": r["energy"]["idle_clock_pj_a_clock"], "slow_ns": r["slow"]["period_ns"],
            **{f"mac_pj_{v}{g}": e[k][w] for v, k in ((16, "full"), (2, "few")) for g, w in (("", "without_glitches"), ("_glitches", "with_glitches"))}}


def replace(a, d, narrow):
    new = {"label": "layout: 8-column INT8 slices, typical library, 25 C, routed gates simulated", "A": read(a), "D": read(d), "A_narrow": read(narrow)}
    names = {k: f"`{Path(new[k]['file']).name}`" for k in ("A", "D", "A_narrow")}
    new["source"] = f"{names['A']}, {names['D']} and, for the narrow A, {names['A_narrow']} in physical/openroad/array_slice/results."
    MEASURED.write_text(json.dumps(new, indent=1) + "\n")
    verdicts()
    import chip_tables
    chip_tables.write()
    print("\n".join([*slice_table(), "", *answer(), "", *table()]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="?", default="table", choices=("table", "run", "slices"))
    p.add_argument("workers", nargs="?", type=int, default=12)
    for n in ("A", "D", "narrow"):
        p.add_argument(f"--{n}", metavar="RESULT.json")
    o = p.parse_args()
    if o.what == "slices":
        if not (o.A and o.D and o.narrow):
            p.error("slices needs --A, --D and --narrow")
        replace(o.A, o.D, o.narrow)
    else:
        if o.what == "run":
            run(o.workers)
        print("\n".join(table()))
