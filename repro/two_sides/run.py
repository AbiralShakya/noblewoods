"""Chips priced with the bus wires and wire lengths that wires.py finds, and the checks beside them (docs/results/two_sides.md).

    python repro/two_sides/run.py price      about four minutes on two workers, resumes; writes rows.json
    python repro/two_sides/run.py checks     uneven halves, the time and energy of a wire, the power grid; writes checks.json
    python repro/two_sides/run.py tables     the page's tables from the stored rows

Speeds are simulations by this repository's engine. No chip exists. The engine's bus is replaced from outside; nothing under vlsr/ is changed."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import pickle
import hashlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault("FIXED_AREA_CACHE", str(Path.home() / ".cache/vlsr/two_sides_steps"))
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area"), str(HERE)]
warnings.simplefilter("ignore")
CACHE = Path.home() / ".cache/vlsr/two_sides"
MODELS = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B", "muse_glimmer_30b": "Muse Glimmer 30B"}
PINS = [{"class": "recurrent_state", "level": "hbm"}, {"class": "kv_cache", "level": "hbm"}]


def load(name, path):
    """A study's run.py under a name of its own: several have one."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def bus(count, layers, die=None):
    """The engine's bus with ``count`` wires, and at 7 nm the die at its own size."""
    from vlsr import fabric, fabric_routes as fr
    route, outline, held = fr.controller_route, fabric._node_die_area, fr.CROSS_SECTION_UM[layers]
    big = 840.0 * 6                                                      # large enough that only the count given here binds

    def sized(name, area, *a, **k):
        fr.CROSS_SECTION_UM[layers] = (big ** 0.5 * 500.0 / count,)
        try:
            return route(name, big, *a, **{**k, "cross_section": layers})
        finally:
            fr.CROSS_SECTION_UM[layers] = held

    def fixed(d, *a, **k):
        outline(d, *a, **k)
        d["area_mm2"] = die
    fr.controller_route = sized
    if die:
        fabric._node_die_area = fixed
    try:
        yield
    finally:
        fr.controller_route, fabric._node_die_area = route, outline


def chip(name, model):
    """(spec, node) of the chips asked about."""
    import study
    if name.startswith("7 nm"):
        seven = load("split_by_node_run", ROOT / "repro/split_by_node/run.py")
        return seven.design(arrays=int(name.split()[-1]), **seven.KINDS["rebalanced"]), 7
    of = {"plain": dict(arrays=11, local=2.75, shared=2, vector=8, ports=352, regions=11), "ports": dict(arrays=11, local=2.75, shared=2, vector=8, ports=704, regions=11),
          "split": dict(arrays=9, local=2.25, shared=2.25, vector=18, ports=576, load=16, regions=9)}[name]
    s = study.design(**of)
    s["memory"]["placement"] = PINS if model.startswith("qwen4") else PINS[1:]
    return s, 45


def point(job):
    name, die, model, count, length = job
    spec, node = chip(name, model)
    spec["floorplan"]["controller_length_mm"] = length
    key = hashlib.sha256(json.dumps([spec, die, model, count], sort_keys=True).encode()).hexdigest()[:20]
    held = CACHE / f"{key}.pkl"
    if held.exists():
        return pickle.loads(held.read_bytes())
    import tempfile
    import yaml
    from vlsr import compare, roofline, step_memo
    from vlsr.ideas.circuits import _without_ranges
    step_memo.clear()
    seen, inner = [], roofline._evaluate_one

    def watch(*a, **k):
        seen.append(inner(*a, **k))
        return seen[-1]
    with tempfile.TemporaryDirectory() as tmp, _without_ranges(), bus(count, "asap7_m9" if node == 7 else "m8_m10", die if node == 7 else None):
        at = Path(tmp) / "chip.yaml"
        at.write_text(yaml.safe_dump(spec, sort_keys=False))
        roofline._evaluate_one = watch
        try:
            out = compare.price((str(ROOT / "data/models" / model / "config.json"), str(at), "decode", 16, 4096))
        except ValueError as error:
            out = {"refused": str(error)[:300]}
        finally:
            roofline._evaluate_one = inner
    row = {"chip": name, "die": die, "model": model, "wires": count, "length_mm": length}
    if "refused" in out:
        return {**row, **out}
    hw, ops = seen[-1][1]["hardware"], seen[-1][1]["report"]["ops"]
    waits = {}
    for o in ops:
        k = ":".join(o["bound_by"].split(":")[:2])
        waits[k] = waits.get(k, 0.0) + 1e3 * o["time_s"]
    row.update(tokens_per_s=16 / out["step_s"], step_ms=1e3 * out["step_s"], mj_per_token=1e3 * out["energy_j"] / 16, waits_ms=waits, lanes=hw["controller_routes"]["logic"]["lane_count"],
               bus_tb_s=hw["memory"]["hbm"]["controller_path_bytes_per_s"] / 1e12)
    CACHE.mkdir(parents=True, exist_ok=True)
    held.write_bytes(pickle.dumps(row))
    return row


def jobs():
    w = json.loads((HERE / "wires.json").read_text())
    get = lambda n: (round(w[n]["wires"]), round(w[n]["mean_mm"], 1))
    out = []
    one, two, five = get("45 nm, 29.0 x 29.0, one side"), get("45 nm, 29.0 x 29.0, two sides"), get("45 nm, 29.0 x 29.0, two sides, metal 5")
    claimed = (2 * one[0], 7.25)
    for m in MODELS:
        for c in ("plain", "ports"):
            out += [(c, 840.0, m, *b) for b in (one, two, claimed)]
    out += [("split", 840.0, "qwen4_35b_a3b", *b) for b in (one, two, five, claimed, get("45 nm, 32.3 x 26.0, one side"))]
    for m, die, n in (("qwen4_35b_a3b", 202, 16), ("qwen3_8b", 202, 23), ("muse_glimmer_30b", 202, 23), ("qwen4_35b_a3b", 400, 24), ("qwen4_35b_a3b", 840, 32), ("qwen3_8b", 840, 64)):
        side = {202: 201.64, 400: 400.0, 840: 840.0}[die]
        out += [(f"7 nm {n}", side, m, round(side ** 0.5 * 1562.5), 7.25), (f"7 nm {n}", side, m, *get(f"7 nm, {die}, two sides"))]
        if die == 840:
            out += [(f"7 nm {n}", side, m, *get("7 nm, 840, one side"))]
    return out


def price():
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for f in as_completed([pool.submit(point, j) for j in jobs()]):
            r = f.result()
            rows.append(r)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "waits_ms"}, flush=True)
    rows.sort(key=lambda r: (r["chip"], r["die"], r["model"], r["wires"], r["length_mm"]))
    (HERE / "rows.json").write_text(json.dumps(rows, indent=0) + "\n")


def halves(users=16, steps=400, seed=1):
    """Each expert's weights in one stack: the fuller half over the mean half, averaged over layers and steps. Eight of 256 experts for each user in each layer, drawn without return."""
    import numpy as np
    rng = np.random.default_rng(seed)
    picks = json.loads((ROOT / "repro/expert_tokens/picks.json").read_text())["picks_by_layer_and_expert"]
    share = np.array([np.array(v, float) + 0.01 for v in picks.values()])
    out = {}
    for name, p in (("even use", np.ones_like(share)), ("measured use", share)):
        for how in ("placed at random", "placed by use"):
            worst, count = [], []
            for layer in p:
                q = np.log(layer / layer.sum())
                if how == "placed by use":                               # the busiest first, each to the half with less so far
                    at, load = np.zeros(256, int), [0.0, 0.0]
                    chance = 1 - (1 - np.minimum(8 * layer / layer.sum(), 1.0)) ** users
                    for e in np.argsort(-chance):
                        at[e] = int(load[1] < load[0])
                        load[at[e]] += chance[e]
                else:
                    at = rng.permutation(256) % 2
                draw = np.argpartition(-(q + rng.gumbel(size=(steps, users, 256))), 8, axis=-1)[..., :8]
                for s in range(steps):
                    seen = np.unique(draw[s])
                    right = at[seen].sum()
                    worst.append(2 * max(right, len(seen) - right) / len(seen)); count.append(len(seen))
            out[f"{name}, {how}"] = {"distinct": float(np.mean(count)), "fuller_over_mean": float(np.mean(worst))}
    return out


def circuits():
    """The reach of a wire in one clock of the bus, its registers, its energy; and what the power grid leaves."""
    w = json.loads((HERE / "wires.json").read_text())
    # 45 nm: size-6 repeaters on metal 8 every 2 mm, 7.25 mm at the slow corner with every other wire switching against it 1,178 ps, 282 ps of registers, skew and jitter (vlsr/bus_clock.py).
    # 7 nm: 14.49 mm of ASAP7's M9, 0.16 um wide, 48 repeaters, 2,950 ps slow, 98.7 of registers (docs/PROCESS_NODES.md's circuit port).
    kinds = {45: dict(ps_mm=1178 / 7.25, fixed=282.0, clock=6025.0 / 2, fj_mm=416.307 / 7.25, flop=7.2), 7: dict(ps_mm=2950 / 14.49, fixed=98.7, clock=5285.6 / 2, fj_mm=408 / 14.49, flop=1.42 * 2)}
    out = {}
    for n, r in w.items():
        k = kinds[45 if n.startswith("45") else 7]
        reach = (k["clock"] - k["fixed"]) / k["ps_mm"]
        out[n] = {"reach_mm": reach, "longest_mm": r["longest_mm"], "clocks": int(-(-r["longest_mm"] // reach)), "pj_bit": (k["fj_mm"] * r["mean_mm"] + k["flop"] * (1 + -(-r["mean_mm"] // reach))) / 1e3}
    return out


def power():
    """Fall of the supply, mV a net, between pads 150 um apart, if the bus has half of the top metals and supply and ground a quarter each. J L^2 R / 8 on a strip: an upper estimate for a grid."""
    return {"45 nm": {"w_mm2": 0.17, "mv": 0.17e6 / 1.1 * (150e-6) ** 2 * (0.03 / 0.25) / 8 * 1e3}, "7 nm": {"w_mm2": 0.35, "mv": 0.35e6 / 0.7 * (150e-6) ** 2 * (0.36 / 0.25) / 8 * 1e3}}


def checks():
    out = {"halves": halves(), "wire": circuits(), "power": power()}
    (HERE / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def tables():
    w = json.loads((HERE / "wires.json").read_text())
    rows = [r for r in json.loads((HERE / "rows.json").read_text()) if "tokens_per_s" in r]
    c = json.loads((HERE / "checks.json").read_text())
    out = {}
    t = ["| Node, die | Stacks | Bus wires | Over the engine's one side | Mean wire, mm | Middle cut full |", "|---|---|---:|---:|---:|---:|"]
    for n, r in w.items():
        node, die, how = n.split(", ", 2)
        t.append(f"| {node}, {die}{' mm2' if node == '7 nm' else ' mm'} | {how} | {r['wires']:,.0f} | {r['over_engine']:.2f} | {r['mean_mm']:.1f} | {100 * r['middle_share']:.0f}% |")
    out["wires"] = t
    find = lambda chip, m, die, n: next(r for r in rows if (r["chip"], r["model"], round(r["die"])) == (chip, m, die) and r["wires"] == n)
    n45 = lambda k: round(w["45 nm, 29.0 x 29.0, " + k]["wires"])
    one, two = n45("one side"), n45("two sides")
    t = ["| 45 nm, 840 mm2 | Model | One side | Two sides as found | Two sides as claimed | Found, claimed |", "|---|---|---:|---:|---:|---:|"]
    for chip, name in (("plain", "11 plain arrays"), ("ports", "The same, twice the ports"), ("split", "9 arrays, ports, 16 rows, twice the lanes")):
        for m in MODELS:
            if chip == "split" and not m.startswith("qwen4"):
                continue
            a, b, d = (find(chip, m, 840, n)["tokens_per_s"] for n in (one, two, 2 * one))
            t.append(f"| {name} | {MODELS[m]} | {a:.1f} | {b:.1f} | {d:.1f} | {b / a:.2f}, {d / a:.2f} |")
    out["speed45"] = t
    t = ["| 7 nm, die mm2 | Model, rebalanced arrays | The engine's one side | Two stacks on one side | On two sides | Over the engine's; over one real side |", "|---|---|---:|---:|---:|---:|"]
    for m, die, n in (("qwen4_35b_a3b", 202, 16), ("qwen3_8b", 202, 23), ("muse_glimmer_30b", 202, 23), ("qwen4_35b_a3b", 400, 24), ("qwen4_35b_a3b", 840, 32), ("qwen3_8b", 840, 64)):
        side = {202: 201.64, 400: 400.0, 840: 840.0}[die]
        e, b = find(f"7 nm {n}", m, die, round(side ** 0.5 * 1562.5))["tokens_per_s"], find(f"7 nm {n}", m, die, round(w[f"7 nm, {die}, two sides"]["wires"]))["tokens_per_s"]
        o = find(f"7 nm {n}", m, die, round(w["7 nm, 840, one side"]["wires"]))["tokens_per_s"] if die == 840 else None
        t.append(f"| {die} | {MODELS[m]}, {n} | {e:.0f} | {f'{o:.0f}' if o else 'do not fit'} | {b:.0f} | {b / e:.2f}; {f'{b / o:.2f}' if o else '-'} |")
    out["speed7"] = t
    t = ["| | Reach in one clock of the bus, mm | Longest wire, mm | Clocks | pJ a bit, mean wire |", "|---|---:|---:|---:|---:|"]
    for n in ("45 nm, 29.0 x 29.0, one side", "45 nm, 29.0 x 29.0, two sides", "45 nm, 29.0 x 29.0, two sides, each half its own stack", "7 nm, 202, two sides", "7 nm, 840, one side", "7 nm, 840, two sides"):
        r = c["wire"][n]
        t.append(f"| {n} | {r['reach_mm']:.1f} | {r['longest_mm']:.1f} | {r['clocks']} | {r['pj_bit']:.2f} |")
    out["wire"] = t
    return {k: "\n".join(v) for k, v in out.items()}


def page():
    import re
    at = ROOT / "docs/results/two_sides.md"
    text = at.read_text()
    for k, v in tables().items():
        text = re.sub(rf"(<!-- table:{k} -->\n).*?(<!-- end -->)", lambda m: m[1] + "\n" + v + "\n\n" + m[2], text, flags=re.S)
    at.write_text(text)
    print("\n\n".join(tables().values()))


if __name__ == "__main__":
    {"price": price, "checks": checks, "tables": page}[sys.argv[1]]()
