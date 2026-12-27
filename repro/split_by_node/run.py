"""Does the split of a chip change at 7 nm and at 5 nm? (docs/results/split_by_node.md)

    python repro/split_by_node/run.py sweep     plain and rebalanced chips at 7 nm on dies of 201.6, 400 and 840 mm2; resumes; writes sweep.json
    python repro/split_by_node/run.py nodes     the same two chips at 45, 7 and 5 nm
    python repro/split_by_node/run.py tables    the page's tables from the stored results

A simulation by this repository's engine. No such chip exists. Two workers, each point kept as it ends (SPLIT_BY_NODE_CACHE, by default ~/.cache/vlsr/split_by_node).

The engine sizes the bus at the die's edge on the 45 nm outline (840 mm2) and shrinks the die afterwards (vlsr/fabric.py). ``on_die`` gives both the die asked for."""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import pickle
import re
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
MODELS = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B", "muse_glimmer_30b": "Muse Glimmer 30B"}
DIES = (201.64, 400.0, 840.0)
USERS, CONTEXT = 16, 4096
CACHE = Path(os.environ.get("SPLIT_BY_NODE_CACHE") or Path.home() / ".cache/vlsr/split_by_node")
STATE_OUT = [{"class": "recurrent_state", "level": "hbm"}, {"class": "kv_cache", "level": "hbm"}]
KINDS = {"plain": dict(ports=32, load=8, lanes=1), "rebalanced": dict(ports=64, load=16, lanes=2)}


def design(arrays=8, ports=32, load=8, lanes=1, node=7, bus_ratio=2, shared=16, local=0.25, state_out=False, stacks=2, regions=None, shared_ports=512):
    """A chip file. ``ports``: sum ports of 8 bytes for each array; ``lanes``: in 16 for each array; ``local``: MiB for each array; ``shared``: MiB."""
    s = yaml.safe_load((ROOT / f"examples/chips/nw{'45' if node == 45 else '7'}_vlsr_realistic.yaml").read_text())
    s["chip"] = "split_by_node"
    if node == 5:
        s["process"] = {"node": 5}
        s["clock"] = {"basis": "iso_45"}
        s["accuracy"] = {"use": "corrected", "node_chain": "from_7nm"}
    a = s["compute"]["arrays"]
    a["count"], a["weight_load"]["rows_per_cycle"] = arrays, load
    s["compute"]["vector"]["banks_per_array"] = int(lanes * arrays)     # an eighth of the published die's lanes for each step (repro/fixed_area/study.py)
    macros = int(local * 256)                                            # 4 KiB each, one 8-byte port each
    # The engine lets an array use the ports of one region only, so each array has a region of its own. With 8 regions for more arrays, several share one and starve.
    regions = regions or arrays
    s["overrides"] = {"hardware.tiers.local.size": f"{macros * 4 * arrays}KiB", "hardware.tiers.local.regions": regions,
                      "hardware.tiers.local.active_banks_per_region": min(ports, macros) * arrays // regions, "hardware.tiers.sram.regions": regions,
                      "hardware.tiers.sram.active_banks_per_region": max(1, shared_ports // regions),
                      "hardware.tiers.sram.size": f"{max(int(shared * 256) // regions, 1) * regions * 4}KiB"}
    s["floorplan"]["bus_clock_ratio"] = bus_ratio
    s["memory"]["hbm"]["stacks"] = stacks
    if state_out:
        s["memory"]["placement"] = STATE_OUT
    return s


@contextlib.contextmanager
def on_die(mm2, sides=1):
    """The bus and the outline both on a die of this size, its wires crossing ``sides`` sides of it. None: the engine's own."""
    from vlsr import fabric, fabric_routes
    from vlsr.node_scaling import active
    if mm2 is None:
        yield
        return
    route, outline = fabric_routes.controller_route, fabric._node_die_area

    def sized(name, area, *a, **k):
        if active() is None:
            return route(name, mm2, *a, **k)
        # The engine holds the wires to half of one die side at 7 nm's pitch of 0.32 um and to half of a plane at 45 nm's of 0.8. Both at 0.32 here: the edge then
        # always binds. Asked of an 840 mm2 die (twice that for two sides) whose pitch is wider by the ratio of the two sides, which gives the wires of the side of ``mm2``.
        held = fabric_routes.CROSS_SECTION_UM["asap7_m9"]
        fabric_routes.CROSS_SECTION_UM["asap7_m9"] = (held[0] * (840.0 * sides / mm2) ** 0.5 / sides,)
        try:
            return route(name, 840.0 * sides, *a, **{**k, "cross_section": "asap7_m9"})
        finally:
            fabric_routes.CROSS_SECTION_UM["asap7_m9"] = held

    def fixed(die, *a, **k):
        outline(die, *a, **k)
        die["area_mm2"] = mm2
    fabric_routes.controller_route, fabric._node_die_area = sized, fixed
    try:
        yield
    finally:
        fabric_routes.controller_route, fabric._node_die_area = route, outline


# ASAP5 against ASAP7: logic area as synthesized (synth.json, 0.36 to 0.38). Its synthesized delay is 0.43 to 0.46 with the wires inside the cells and none between them; 0.67 leaves room for those
# (an assumption, stated in the predictions). It also keeps a bus at twice the arrays' clock at 0.565 GHz, under the 0.637 at which the bus closes.
ASAP5_AREA, ASAP5_PERIOD = 0.366, 0.67


@contextlib.contextmanager
def asap5():
    """5 nm from the routed 7 nm blocks, with ASAP5's area and period in place of the node table's 1 / 1.84 and the 45 nm clock. SRAM keeps the table's 0.021 / 0.027."""
    from vlsr import node_scaling as ns
    inner = ns.chained

    def made(node):
        s, seven, k = inner(node), ns.anchored("asap7_signoff"), ASAP5_AREA
        return dataclasses.replace(s, factors={**s.factors, "logic_area": seven.factors["logic_area"] * k}, clock_basis="asap7_signoff",
                                   unit_factors={u: {**f, "logic_area": seven.unit_factors[u]["logic_area"] * k} for u, f in s.unit_factors.items()},
                                   period_ratio={b: r * ASAP5_PERIOD for b, r in seven.period_ratio.items()})
    ns.chained = made
    try:
        yield
    finally:
        ns.chained = inner


def terms(ops):
    """Milliseconds by what each operation waits for, and the step with one part free (repro/what_if)."""
    waits = {}
    for o in ops:
        k = ":".join(o["bound_by"].split(":")[:2])
        waits[k] = waits.get(k, 0.0) + 1e3 * o["time_s"]
    return waits


def point(job):
    """One step of one chip: {arrays..., die, model} -> speed, energy, area, clock, bus, waits."""
    knobs, die, model = job
    how = {k: knobs[k] for k in ("sides", "kit") if k in knobs}
    spec = design(**{k: v for k, v in knobs.items() if k not in how})
    if how.get("sides") == 2 and die == 840.0:
        how["planes"] = 2                                                # a new name: the first runs held these wires to one plane at 0.8 um
    if knobs.get("state_out") and model != "qwen4_35b_a3b":
        spec["memory"]["placement"] = STATE_OUT[1:]                      # the dense models have no recurrent state
    name = hashlib.sha256(json.dumps([spec, die, model, USERS, CONTEXT, 2] + ([how] if how else []), sort_keys=True).encode()).hexdigest()[:20]
    held = CACHE / f"{name}.pkl"
    if held.exists():
        return pickle.loads(held.read_bytes())
    from vlsr import compare, roofline, step_memo
    from vlsr.ideas.circuits import _without_ranges
    step_memo.clear()
    seen, inner = [], roofline._evaluate_one

    def watch(*a, **k):
        seen.append(inner(*a, **k))
        return seen[-1]
    row = {**knobs, "die": die, "model": model}
    with tempfile.TemporaryDirectory() as tmp, _without_ranges(), on_die(die, how.get("sides", 1)), (asap5() if how.get("kit") == "asap5" else contextlib.nullcontext()):
        path = Path(tmp) / "chip.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
        roofline._evaluate_one = watch
        try:
            out = compare.price((str(ROOT / "data/models" / model / "config.json"), str(path), "decode", USERS, CONTEXT))
        except ValueError as error:
            out = {"refused": str(error)[:500]}
        finally:
            roofline._evaluate_one = inner
    if "refused" in out:
        row["refused"] = out["refused"]
    else:
        rep = seen[-1][1]
        hw, ops = rep["hardware"], rep["report"]["ops"]
        hbm, d = hw["memory"]["hbm"], hw["dies"][0]
        by = {}
        for o in ops:
            k = re.sub(r"^L\d+\.", "", o["name"])
            r = by.setdefault(k, {"ms": 0.0, "terms_ms": {}})
            r["ms"] += 1e3 * o["time_s"]
            for t, v in o["terms_s"].items():
                r["terms_ms"][t] = r["terms_ms"].get(t, 0.0) + 1e3 * v
        row.update(tokens_per_s=USERS / out["step_s"], step_ms=1e3 * out["step_s"], mj_per_token=1e3 * out["energy_j"] / USERS, clock_ghz=hw["logic"]["matrix"]["clock_ghz"],
                   bus_bytes_per_s=hbm["controller_path_bytes_per_s"], hbm_bytes_per_s=hbm["dram_timing"]["effective_bytes_per_s"], outline_mm2=d["area_mm2"],
                   used_mm2=(d.get("placement_budget") or {}).get("die_used_mm2"), budget={k: v for k, v in (d.get("placement_budget") or {}).items() if isinstance(v, (int, float))},
                   sram_mm2={k: hw["memory"][k]["area_mm2"] for k in ("local", "sram")}, meshes_mm2={k: v["area_mm2"] for k, v in hw["logic"]["matrix"]["meshes"].items()},
                   lanes_mm2=hw["logic"]["vector"].get("installed_area_mm2"), waits_ms=terms(ops), by_name=by, mapper=rep["contraction_mapper"])
    CACHE.mkdir(parents=True, exist_ok=True)
    held.write_bytes(pickle.dumps(row))
    return row


def run(jobs, workers=2):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for f in as_completed([pool.submit(point, j) for j in jobs]):
            r = f.result()
            rows.append(r)
            print(short(r), flush=True)
    return rows


def short(r):
    head = f"{r['model'][:8]} {r['die']} A={r['arrays']} p={r.get('ports', 32)} r={r.get('load', 8)} l={r.get('lanes', 1)}" + "".join(f" {k}={r[k]}" for k in ("node", "bus_ratio", "state_out", "shared", "local", "stacks", "regions", "sides", "kit", "shared_ports") if k in r)
    if "refused" in r:
        return f"{head}: REFUSED {r['refused'][:200]}"
    w = sorted(r["waits_ms"].items(), key=lambda kv: -kv[1])[:4]
    return f"{head}: {r['tokens_per_s']:.1f} tok/s, {r['mj_per_token']:.0f} mJ, {r['used_mm2']:.0f} mm2, bus {r['bus_bytes_per_s'] / 1e12:.2f}; " + ", ".join(f"{k} {v:.1f}" for k, v in w)


# Arrays tried on each die: from the published 8 to what fits.
COUNTS = {201.64: {"plain": (8, 12, 16, 20, 24, 28), "rebalanced": (4, 8, 12, 16, 20, 23)}, 400.0: {"plain": (16, 24, 32, 40, 48, 56), "rebalanced": (8, 12, 16, 24, 32, 48)},
          840.0: {"plain": (16, 32, 48, 64, 96, 120), "rebalanced": (8, 16, 32, 48, 64, 96)}}


def sweep_jobs(models=MODELS, dies=DIES):
    return [(dict(arrays=a, **KINDS[k]), die, m) for m in models for die in dies for k in KINDS for a in COUNTS[die][k]]


def keep(rows, name):
    """Without the operations' own terms, which stay in the cache: they are most of a megabyte."""
    rows = [{k: v for k, v in r.items() if k not in ("by_name", "budget")} for r in rows]
    (HERE / name).write_text(json.dumps(sorted(rows, key=lambda r: json.dumps([r[k] for k in ("model", "die", "arrays")] + [str(sorted((k, str(v)) for k, v in r.items() if k in KNOBS))])), indent=0) + "\n")


def spend_jobs(best=None):
    """The best chips of the sweep, plain and rebalanced: a faster bus, a wider one, both, the rest of the die as SRAM, state and caches in HBM, and eight regions of SRAM."""
    best = best or best_of(json.loads((HERE / "sweep.json").read_text()))
    jobs = []
    for (m, die), (plain, split) in best.items():
        r = dict(arrays=split, **KINDS["rebalanced"])
        spare = max(int((die - next(x["used_mm2"] for x in json.loads((HERE / "sweep.json").read_text()) if (x["model"], x["die"], x["arrays"], x["ports"]) == (m, die, split, 64))) / 0.33), 0)
        jobs += [({**r, "bus_ratio": 3}, die, m), ({**r, "sides": 2}, die, m), ({**r, "sides": 2, "bus_ratio": 3}, die, m), ({**r, "state_out": True}, die, m),
                 (dict(arrays=plain, **KINDS["plain"], state_out=True), die, m), (dict(arrays=plain, **KINDS["plain"], regions=8), die, m), ({**r, "regions": 8}, die, m)]
        if spare > 32:
            jobs += [({**r, "shared": 16 + spare}, die, m), ({**r, "shared": 16 + spare, "shared_ports": 4096}, die, m)]
    return jobs


def node_jobs():
    """45 nm on its own 840 mm2 die, sums beside the arrays (2 MiB shared), and 5 nm with ASAP5's area on the smallest and the largest die."""
    jobs = []
    for m in MODELS:
        old = dict(node=45, shared=2, state_out=True)
        jobs += [(dict(arrays=a, **KINDS["plain"], **old), None, m) for a in (8, 9, 10)] + [(dict(arrays=8, ports=64, load=16, lanes=2.5, **old), None, m)]
        jobs += [(dict(arrays=a, **KINDS[k], node=5, kit="asap5"), die, m) for die in (201.64, 840.0) for k, counts in (("plain", (24, 32, 48, 64)), ("rebalanced", (12, 16, 24, 32, 48, 64))) for a in counts]
    return jobs


def wide_jobs():
    """Plain and rebalanced with the bus from two sides, each at its best count with one side and at the next larger one tried."""
    jobs = []
    for (m, die), counts in best_of(json.loads((HERE / "sweep.json").read_text())).items():
        for k, a in zip(("plain", "rebalanced"), counts):
            tried = COUNTS[die][k]
            jobs += [(dict(arrays=n, **KINDS[k], sides=2), die, m) for n in tried[tried.index(a):tried.index(a) + 2]]
    return jobs


def best_of(rows):
    """{(model, die): (arrays of the fastest plain chip, of the fastest rebalanced one)}"""
    out = {}
    for m in MODELS:
        for die in DIES:
            top = lambda p: max((r for r in rows if r["model"] == m and r["die"] == die and r["ports"] == p and "tokens_per_s" in r), key=lambda r: r["tokens_per_s"])["arrays"]
            out[(m, die)] = (top(32), top(64))
    return out


NAMES = {"compute:mxu": "loading and multiplying", "memory:local": "sums at the local SRAM", "memory:sram": "shared SRAM", "link:logic_controller_to_bank": "the bus", "memory:hbm": "HBM", "link:hbm_attachment": "HBM's wires",
         "compute:vpu": "vector lanes"}


def share(r):
    """What a step waits for, largest first: [(name, part of the step)]."""
    return [(NAMES.get(k, k), v / r["step_ms"]) for k, v in sorted(r["waits_ms"].items(), key=lambda kv: -kv[1])]


def now():
    """The chips priced again with the bus counted from the two stacks (repro/edge_wires/run.py nodes): 7 nm on all dies, 5 nm on the smallest. The 840 mm2 die there is 26.0 x 32.3 mm."""
    rows = [r for r in json.loads((ROOT / "repro/edge_wires/nodes.json").read_text()) if "tokens_per_s" in r]
    return [{**r, "node": r.get("node", 7), "die": min(DIES, key=lambda d: abs(d - r["die"]))} for r in rows]


def tables():
    """{name: Markdown} from the stored rows. What ``spend`` and ``wide`` add is over one whole side of wires, as first run; the rest is on the wires two stacks bring in."""
    get = lambda n: [r for r in json.loads((HERE / f"{n}.json").read_text()) if "tokens_per_s" in r]
    sweep, spend, nodes = get("sweep"), get("spend"), get("nodes")
    synth = {(r["library"], r["block"], r["asked"]): r for r in json.loads((HERE / "synth.json").read_text())}
    top = lambda rows: max(rows, key=lambda r: r["tokens_per_s"])
    said = lambda r: ", ".join(f"{n} {100 * p:.0f}%" for n, p in share(r)[:2])
    again = now()
    seven = [r for r in again if r["node"] == 7]
    out = {}
    t = ["| Model | Die, mm2 | Best plain: arrays, tokens/s, mm2 used | Best rebalanced | Ratio | The rebalanced one waits for |", "|---|---:|---:|---:|---:|---|"]
    for m in MODELS:
        for die in DIES:
            a, b = (top([r for r in seven if (r["model"], r["die"], r["ports"]) == (m, die, p)]) for p in (32, 64))
            t.append(f"| {MODELS[m]} | {die:.0f} | {a['arrays']}, {a['tokens_per_s']:.0f}, {a['used_mm2']:.0f} | {b['arrays']}, {b['tokens_per_s']:.0f}, {b['used_mm2']:.0f} | {b['tokens_per_s'] / a['tokens_per_s']:.2f} | {said(b)} |")
    out["best"] = t
    t = ["| First count tried at which the bus is the largest wait | " + " | ".join(f"{d:.0f} mm2" for d in DIES) + " |", "|---|" + "---:|" * len(DIES)]
    for m in MODELS:
        for p, n in ((32, "plain"), (64, "rebalanced")):
            row = []
            for die in DIES:
                over = [r["arrays"] for r in sorted(seven, key=lambda r: r["arrays"]) if (r["model"], r["die"], r["ports"]) == (m, die, p) and share(r)[0][0] == "the bus"]
                row.append(str(over[0]) if over else "never")
            t.append(f"| {MODELS[m]}, {n} | " + " | ".join(row) + " |")
    out["takeover"] = t
    like = lambda r, **k: all(r.get(q, d) == k.get(q, d) for q, d in (("bus_ratio", 2), ("sides", 1), ("state_out", False), ("regions", None), ("shared", 16), ("shared_ports", 512)))
    shows = (("Bus at 3 times the arrays' clock", dict(bus_ratio=3)), ("Bus from two sides", dict(sides=2)), ("Both", dict(sides=2, bus_ratio=3)), ("The rest of the die as SRAM, 512 ports", 512), ("The same, 4,096 ports", 4096), ("State and caches in HBM", dict(state_out=True)),
             ("Eight SRAM regions", dict(regions=8)))
    t = ["| Added to the best rebalanced chip | " + " | ".join(f"{MODELS[m].split(' ')[0]}, {die:.0f}" for m in MODELS for die in DIES) + " |", "|---|" + "---:|" * 9]
    for n, k in shows:
        row = []
        for m in MODELS:
            for die in DIES:
                b = top([r for r in sweep if (r["model"], r["die"], r["ports"]) == (m, die, 64)])
                r = [r for r in spend if (r["model"], r["die"], r["ports"]) == (m, die, 64) and (r.get("shared", 16) > 16 and r.get("shared_ports", 512) == k if isinstance(k, int) else like(r, **k))]
                row.append(f"{r[0]['tokens_per_s'] / b['tokens_per_s']:.2f}" + (f" ({r[0]['shared']} MiB)" if k == 512 else "") if r else "-")
        t.append(f"| {n} | " + " | ".join(row) + " |")
    out["spend"] = t
    t = ["| Model | Node, die mm2 | Best plain: arrays, tokens/s, mm2 used | Best rebalanced | Ratio | Plain waits for | Rebalanced waits for |", "|---|---|---:|---:|---:|---|---|"]
    for m in MODELS:
        for n, die, rows in ((45, "840", [r for r in nodes if r["node"] == 45]), (7, "202", [r for r in seven if r["die"] == DIES[0]]), (5, "202", [r for r in again if r["node"] == 5]),
                             (7, "840", [r for r in seven if r["die"] == 840.0]), (5, "840", [r for r in nodes if r["node"] == 5 and r["die"] == 840.0])):
            a, b = (top([r for r in rows if r["model"] == m and r["ports"] == p]) for p in (32, 64))
            t.append(f"| {MODELS[m]} | {n} nm, {die} | {a['arrays']}, {a['tokens_per_s']:.0f}, {a['used_mm2']:.0f} | {b['arrays']}, {b['tokens_per_s']:.0f}, {b['used_mm2']:.0f} | {b['tokens_per_s'] / a['tokens_per_s']:.2f} | {said(a)} | {said(b)} |")
    out["nodes"] = t
    t = ["| Rebalanced over plain | " + " | ".join(f"{d:.0f} mm2" for d in DIES) + " |", "|---|" + "---:|" * len(DIES)]
    for m in MODELS:
        for n, rows in (("one side of wires", sweep), ("two sides", get("wide"))):
            pair = [[top([r for r in rows if (r["model"], r["die"], r["ports"]) == (m, die, p)])["tokens_per_s"] for p in (32, 64)] for die in DIES]
            t.append(f"| {MODELS[m]}, {n} | " + " | ".join(f"{b / a:.2f} ({a:.0f}, {b:.0f})" for a, b in pair) + " |")
    out["wide"] = t
    four, S, W = " four", " four, simulated", " four, simulated, wires in cells"
    t = ["| Step, the same four cells unless said | INT8 area | BF16 area | INT8 delay | BF16 delay |", "|---|---:|---:|---:|---:|"]
    for n, a, b in (("45 to 7 nm, whole libraries", "asap7 library", "nangate45 library"), ("45 to 7 nm", "asap7" + four, "nangate45" + four), ("7 to 5 nm, no wires inside the cells", "asap5" + S, "asap7" + S),
                    ("7 to 5 nm, wires inside the cells estimated", "asap5" + W, "asap7" + W), ("*Check: ASAP7 as simulated over ASAP7 as published*", "asap7" + W, "asap7" + four)):
        t.append(f"| {n} | " + " | ".join(f"{synth[(a, c, 'fast')][k] / synth[(b, c, 'fast')][k]:.3f}" for k in ("area_um2", "delay_ps") for c in ("int8_mac", "bf16_mac")) + " |")
    out["synth"] = t
    return {k: "\n".join(v) for k, v in out.items()}


def fill_page(page=ROOT / "docs/results/split_by_node.md"):
    text = page.read_text()
    for k, v in tables().items():
        text = re.sub(rf"(<!-- table:{k} -->\n).*?(<!-- end -->)", lambda m: m[1] + "\n" + v + "\n\n" + m[2], text, flags=re.S)
    page.write_text(text)


KNOBS = ("arrays", "ports", "load", "lanes", "node", "bus_ratio", "shared", "local", "state_out", "stacks", "regions", "sides", "kit", "shared_ports")


if __name__ == "__main__":
    what = sys.argv[1] if sys.argv[1:] else "tables"
    if what == "sweep":
        keep(run(sweep_jobs()), "sweep.json")
    if what in ("sweep", "spend"):
        keep(run(spend_jobs()), "spend.json")
    if what in ("sweep", "wide"):
        keep(run(wide_jobs()), "wide.json")
    if what in ("sweep", "nodes"):
        keep(run(node_jobs()), "nodes.json")
    if what == "tables":
        fill_page()
        print("\n\n".join(f"{k}\n{v}" for k, v in tables().items()))
