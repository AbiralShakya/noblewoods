"""Is design A really faster than design B? ``vlsr compare MODEL CHIP_A CHIP_B``.

Each boundary of the engine carries an error (``presets/accuracy/boundary_errors.yaml``: a factor, how it was found, its source).
Every operation of both designs is priced again many times, as the slowest of its boundaries with each boundary's time multiplied
by a random error. A boundary built the same way in both designs gets the same draw, so its error mostly cancels. One built
differently also gets a draw of its own. And each side gets one more error that never cancels, whatever the two share: without it only
10 of 35 published changes fell inside their 90% range (docs/results/comparison_error.md).

The answer is the fraction of these assumed scenarios that keep the order. It is not the chance that the design wins: the sizes of the errors are assumed.

    clear    at least 95 in 100 assumed scenarios keep the order
    likely   at least 80
    tied     fewer
    same     the engine gives both the same number: no verdict
    depends  the word changes with the size of the sides' own error

For machines people can buy that size was measured. For a chip of our own nothing was, so the answer is given at several sizes.
It tests the errors we know of. An operation the engine leaves out, or a schedule neither design would use, is not in it.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, is_dataclass
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml
from pathlib import Path

from vlsr._resources import resource_path

DRAWS, SEED, CLEAR, LIKELY = 4000, 20261222, 0.95, 0.80
SAME = 1e-9                                                     # a gap under this, in logs, is rounding: the engine gives both the same number
_ON_DIE, _LOGIC = ("wire_2d", "noc"), ("arrays", "vector", "sram")


@lru_cache(maxsize=1)
def errors() -> Dict[str, Any]:
    return yaml.safe_load((Path(__file__).parent / "presets/accuracy/boundary_errors.yaml").read_text())


def _row(table: str, kind: str, options: Mapping[str, str]) -> Dict[str, Any]:
    """The first error row of this kind whose accuracy options the chip states."""
    for row in errors()[table][kind]:
        if all(options.get(k) and v in ("any", options[k]) for k, v in (row.get("needs") or {}).items()):
            return row
    raise KeyError(f"{table}.{kind}: no row without 'needs'")


def _built(thing) -> str:
    """How a boundary is built: its numbers, without the words that say where they come from."""
    skip = ("source", "assumptions", "name", "note")
    if not is_dataclass(thing):
        return repr(thing)
    return repr([(f.name, getattr(thing, f.name)) for f in fields(thing)
                 if f.name not in skip and isinstance(getattr(thing, f.name), (int, float, str, bool, tuple, type(None)))
                 and "energy" not in f.name and "leakage" not in f.name])


def _kinds(hw) -> Dict[str, Tuple[str, str]]:
    """Term name -> (kind of boundary, how this chip builds it)."""
    out = {}
    for level in hw.memory:
        out[f"memory:{level.name}"] = ("sram" if level.location == "on_die" else "dram", _built(level))
    for name, link in (hw.links or {}).items():
        out[f"link:{name}"] = ("bus" if link.kind in _ON_DIE else "package", _built(link))
    for unit in hw.compute:
        kind = "arrays" if unit.kind in ("systolic", "tensor_core", "matrix") else "vector"
        out[f"compute:{unit.name}"] = out[f"logic_ingress:{unit.name}"] = (kind, _built(unit))
    out["interconnect"] = ("network", _built(hw.system.interconnect))
    out["vector_dependency"] = next((v for v in out.values() if v[0] == "vector"), ("vector", ""))
    return out


def _energy_kind(name: str, kinds: Mapping[str, Tuple[str, str]]) -> str:
    if name.startswith("memory_controller:"):
        return "controller"
    if name.startswith(("static", "clock", "grid_loss")):
        return "standby"
    return kinds.get(name, ("network", ""))[0]


def _energy_built(name: str, kinds: Mapping[str, Tuple[str, str]]) -> str:
    """How the parts behind an energy are built: the same text for two designs means the same parts, and then one unknown error, not two."""
    own = kinds.get(name) or kinds.get(name.replace("memory_controller:", "memory:")) or kinds.get(name.replace("clock:", "compute:")) or kinds.get(name.replace("static:", "", 1))
    return repr(own) if own else repr(sorted((k, v) for k, v in kinds.items()))         # leakage and the supply grid are the whole chip's


def price(job) -> Dict[str, Any]:
    """One design at one point: each operation's seconds by boundary, the step's joules by component, and how it is built."""
    from vlsr import roofline
    model, chip, phase, batch, context = job
    hw, result, name, _ = roofline._evaluate_one(model, chip, phase, batch, context, None, None, None)
    report, kinds = result["report"], _kinds(hw)
    columns = sorted({k for o in report["ops"] for k in o["terms_s"] if k in kinds})
    rows, late = np.zeros((len(report["ops"]), len(columns))), np.zeros(len(report["ops"]))
    for i, o in enumerate(report["ops"]):
        for k, v in o["terms_s"].items():
            if k in kinds:
                rows[i, columns.index(k)] = v
        late[i] = max(0.0, o["time_s"] - rows[i].max(initial=0.0))
    from vlsr import api
    spec, _ = api._read(chip)
    from vlsr import accuracy
    options = accuracy.check((spec or {}).get("accuracy"), accuracy.node_of(spec or {}))
    hbm = ((spec or {}).get("memory") or {}).get("hbm") if isinstance((spec or {}).get("memory"), Mapping) else None
    if isinstance(hbm, Mapping) and str(hbm.get("timing", "")).startswith("ramulator"):
        options["hbm_timing"] = hbm["timing"]
    tokens = float(report["tokens_per_step"])
    # Every layer repeats the same operations, so each distinct row is priced once.
    table, count = np.unique(np.column_stack([rows, late]).round(16), axis=0, return_counts=True)
    from vlsr.format_notes import said
    from vlsr.same_traffic import of_result
    return {"name": name, "chip": str(chip), "formats": said((result.get("workload") or {}).get("precision")), "batch": batch, "tokens": tokens, "step_s": float(report["step_time_s"]), "energy_j": float(report["chip_energy_j"]),
            "columns": columns, "table": table, "count": count, "kinds": {k: kinds[k] for k in columns}, "options": options, "own_logic": bool(hw.meta.get("fabric")),
            "energy": {k: (float(v), _energy_kind(k, kinds), _energy_built(k, kinds)) for k, v in report["energy_by_component"].items()},
            "idle_w": of_result(report)}


def side_sizes(own_logic: bool) -> List[float]:
    """The sizes of the error a chip gets of its own in a comparison: the measured one for a machine for sale, several for a chip of ours."""
    row = errors()["comparison"]
    # A machine for sale: the larger of the two, not both. Each measures what a ratio of two misses.
    return [r["factor"] for r in row["side_unbuilt"]] if own_logic else [max(row["side"][0]["factor"], _row("time", "machine", {})["factor"])]


def _sides(a, b) -> List[Dict[str, float]]:
    """The sizes at which the two sides' own errors are drawn: [{side, a, b}]. One size where both chips are for sale, several where one is ours."""
    one, two = side_sizes(a["own_logic"]), side_sizes(b["own_logic"])
    shown = max(one, two, key=len)
    return [{"side": s, "a": one[i % len(one)], "b": two[i % len(two)]} for i, s in enumerate(shown)]


def _identical(a, b) -> Tuple[bool, bool]:
    """(the step's time, its energy) are the same in both by construction: the same parts doing the same work. Nothing is left that could differ."""
    seconds = (a["columns"] == b["columns"] and a["kinds"] == b["kinds"] and a["options"] == b["options"] and a["own_logic"] == b["own_logic"] and a["tokens"] == b["tokens"]
               and a["step_s"] == b["step_s"] and np.array_equal(a["table"], b["table"]) and np.array_equal(a["count"], b["count"]))
    return seconds, seconds and a["energy_j"] == b["energy_j"] and a["energy"] == b["energy"]


def _draws(a, b, draws, seed, sides=(1.0, 1.0)):
    """Error factors for both designs: {design: (time matrix, energy factors, the side's own error on its seconds)}, the shared draw first and each design's own after.
    ``sides``: the size of each side's own error. It has a stream of its own, so the other errors are the same at every size."""
    rng, rng_side = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    normal: Dict[Any, np.ndarray] = {}

    def z(*key):
        if key not in normal:
            normal[key] = rng.normal(size=draws)
        return normal[key]
    never = rng_side.normal(size=(4, draws))                    # seconds of a and b, joules of a and b
    corner, out = _row("time", "logic_corner", {}), []
    names = sorted({*a["columns"], *b["columns"]})
    differs = {k: a["kinds"].get(k, (None, None))[1] != b["kinds"].get(k, (None, None))[1] for k in names}
    built = [{k: v[2] if len(v) > 2 else None for k, v in d["energy"].items()} for d in (a, b)]
    same_time, same_energy = _identical(a, b)
    for side, d in enumerate((a, b)):
        columns = []
        for k in d["columns"]:
            kind = d["kinds"][k][0]
            row = _row("time", kind, d["options"])
            log = z("time", kind) * math.log(row["factor"])
            if differs[k]:
                log = log + z("time", kind, side) * math.log(row["own"])
            if d["own_logic"] and kind in _LOGIC:
                log = log + z("corner") * math.log(corner["factor"])
            columns.append(np.exp(log))
        energy, own = {}, 0.0 if same_energy else never[2 + side] * math.log(sides[side])
        for k, (_, kind, *_rest) in d["energy"].items():
            row = _row("energy", kind, d["options"])
            log = z("energy", kind) * math.log(row["factor"])
            if built[0].get(k) != built[1].get(k):          # a part both designs share is wrong by the same factor in both
                log = log + z("energy", kind, side) * math.log(row["own"])
            energy[k] = np.exp(log + own)
        out.append((np.array(columns), energy, np.exp((0.0 if same_time else math.log(sides[side])) * never[side])))
    return out, [k for k in names if differs[k]]


def _seconds(d, time_errors):
    """Step seconds of every draw, before the side's own error."""
    rows, late, count = d["table"][:, :-1], d["table"][:, -1], d["count"]
    seconds = np.empty(time_errors.shape[1])
    for i in range(0, len(seconds), 200):
        part = time_errors[:, i:i + 200]
        seconds[i:i + 200] = count @ ((rows[:, :, None] * part[None]).max(axis=1) + late[:, None])
    return seconds * d["step_s"] / (count @ (rows.max(axis=1) + late))


def _joules(d, energy_errors, seconds):
    return sum(v * energy_errors[k] * (seconds / d["step_s"] if kind == "standby" else 1.0) for k, (v, kind, *_rest) in d["energy"].items())


def _again(d, time_errors, energy_errors, side):
    """Step seconds and joules of every draw."""
    seconds = _seconds(d, time_errors) * side
    return seconds, _joules(d, energy_errors, seconds)


def _verdict(share: float) -> str:
    return "clear" if share >= CLEAR else "likely" if share >= LIKELY else "tied"


def judge(a: Dict[str, Any], b: Dict[str, Any], draws: int = DRAWS, seed: int = SEED) -> Dict[str, Any]:
    """Two priced designs at one point -> which is ahead in speed and in energy, and in what fraction of the assumed scenarios, at each size of the sides' own error."""
    sizes, found = _sides(a, b), []
    # The same work at the same times: the chip that ends first waits, with its leakage and memory standby on (vlsr.same_traffic).
    waits = a.get("idle_w") is not None and b.get("idle_w") is not None
    plain = None
    for size in sizes:
        (first, second), differs = _draws(a, b, draws, seed, (size["a"], size["b"]))
        plain = plain or (_seconds(a, first[0]), _seconds(b, second[0]))
        sa, sb = plain[0] * first[2], plain[1] * second[2]
        ja, jb = _joules(a, first[1], sa), _joules(b, second[1], sb)
        logs = {"speed": np.log((b["tokens"] / sb) / (a["tokens"] / sa)), "energy": np.log((jb / b["tokens"]) / (ja / a["tokens"]))}
        if waits:
            def idle(d, errors):               # each part of the standing power with its own error, at the level of a chip that waits
                parts = {k: v for k, (v, *_rest) in d["energy"].items() if k == "static" or k.startswith("static:")}
                return sum(v * errors[1][k] for k, v in parts.items()) * (d["idle_w"] / sum(parts.values()) if sum(parts.values()) else 0.0)
            ka, kb = ja + idle(a, first) * (np.maximum(sa, sb) - sa), jb + idle(b, second) * (np.maximum(sa, sb) - sb)
            logs["energy_same_traffic"] = np.log((kb / b["tokens"]) / (ka / a["tokens"]))
        found.append(logs)
    bought = math.log(_row("time", "machine", {})["factor"])
    alone = {"a" if d is a else "b": math.exp(math.hypot(float(np.std(np.log(s))), 0.0 if d["own_logic"] else bought)) for d, s in ((a, plain[0]), (b, plain[1]))}
    numbers = {"speed": ("tokens_per_s", a["tokens"] / a["step_s"], b["tokens"] / b["step_s"]), "energy": ("j_per_token", a["energy_j"] / a["tokens"], b["energy_j"] / b["tokens"])}
    if waits:
        period = max(a["step_s"], b["step_s"])
        numbers["energy_same_traffic"] = ("j_per_token", (a["energy_j"] + a["idle_w"] * (period - a["step_s"])) / a["tokens"], (b["energy_j"] + b["idle_w"] * (period - b["step_s"])) / b["tokens"])
    out: Dict[str, Any] = {"batch": a["batch"], "a": a["name"], "b": b["name"], "built_differently": differs, "speed_known_to": alone}
    for key, (unit, nx, ny) in numbers.items():
        gap = math.log(ny / nx)
        same = abs(gap) < SAME
        rows = []
        for size, logs in zip(sizes, found):
            share = None if same else float(np.mean(np.sign(logs[key]) == np.sign(gap)))
            low, high = np.quantile(logs[key], (0.05, 0.95))
            rows.append({"side": size["side"], "share_of_draws": share, "verdict": "same" if same else _verdict(share), "b_over_a_90": [math.exp(low), math.exp(high)],
                         "needs_gap": math.expm1(1.645 * float(np.std(logs[key])))})
        words = {r["verdict"] for r in rows}
        out[key] = {f"a_{unit}": nx, f"b_{unit}": ny, "b_over_a": ny / nx, "better": None if same else out["b"] if (gap > 0) == (key == "speed") else out["a"],
                    "verdict": words.pop() if len(words) == 1 else "depends", "sizes": rows}
    out["errors"] = [{"boundary": k, "kind": d["kinds"][k][0], "design": d["name"], "differs": k in differs, "share_of_step": float(d["count"] @ np.where(
        d["table"][:, :-1].argmax(axis=1) == i, d["table"][:, i], 0.0) / d["step_s"]), **{x: _row("time", d["kinds"][k][0], d["options"])[x] for x in ("factor", "own", "kind", "source") if x != "kind"},
        "found": _row("time", d["kinds"][k][0], d["options"])["kind"]} for d in (a, b) for i, k in enumerate(d["columns"])]
    return out


def compare(model: str, chip_a, chip_b, *, batches: Sequence[int] = (1,), context: int = 4096, phase: str = "decode", jobs: int = 2,
            draws: int = DRAWS) -> Dict[str, Any]:
    points = [(model, c, phase, n, context) for n in batches for c in (chip_a, chip_b)]
    if jobs > 1 and len(points) > 1:
        with ProcessPoolExecutor(min(jobs, len(points))) as pool:
            priced = list(pool.map(price, points))
    else:
        priced = [price(p) for p in points]
    rows = [judge(a, b, draws) for a, b in zip(priced[::2], priced[1::2])]
    return {"model": str(model), "phase": phase, "context": context, "draws": draws, "points": rows, "formats": [p["formats"] for p in priced[:2]],
            "rule": {"clear": CLEAR, "likely": LIKELY}, "corner": _row("time", "logic_corner", {}), "machine": _row("time", "machine", {}), "side": errors()["comparison"],
            "own_logic": [p["own_logic"] for p in priced[:2]]}


def format_report(rep: Mapping[str, Any]) -> str:
    lines: List[str] = []
    first = rep["points"][0]
    lines.append(f"B = {first['b']} against A = {first['a']}: {rep['phase']}, context {rep['context']}. {rep['draws']:,} assumed scenarios, drawn from the errors below.")
    if rep.get("formats"):
        lines.append(f"Formats: A {rep['formats'][0]}; B {rep['formats'][1]}.")
    sizes = [r["side"] for r in first["speed"]["sizes"]]
    lines.append(f"Of 100 scenarios, how many keep the order, with an error of each side's own of {', '.join(f'x{s:.2f}' for s in sizes)}:")
    lines.append(f"{'batch':>5} {'':7}{'A':>10} {'B':>10} {'B / A':>7}  {'ahead':>5}" + "".join(f"{'x' + format(s, '.2f'):>13}" for s in sizes))
    for p in rep["points"]:
        for key, unit, scale, said in (("speed", "tokens_per_s", 1.0, "tok/s"), ("energy", "j_per_token", 1e3, "mJ/tok"), ("energy_same_traffic", "j_per_token", 1e3, "  same")):
            if key not in p:
                continue
            x = p[key]
            words = "   exactly the same number: no verdict" if x["verdict"] == "same" else "".join(f"{math.floor(100 * r['share_of_draws'] + 1e-9):6} {r['verdict']:6}" for r in x["sizes"])
            lines.append(f"{p['batch'] if key == 'speed' else '':>5} {said:7}{x[f'a_{unit}'] * scale:10.1f} {x[f'b_{unit}'] * scale:10.1f} {x['b_over_a']:7.3f}  "
                         f"{'-' if x['better'] is None else 'B' if (x['b_over_a'] > 1) == (key == 'speed') else 'A':>5}{words}")
            if key == "speed" and x["verdict"] != "same":
                lines.append(f"{'':47}" + "".join(f"{'>' + format(100 * r['needs_gap'], '.0f') + '%':>6}{'':7}" for r in x["sizes"]) + "the gap 95 of 100 need")
    if "energy_same_traffic" in first:
        lines.append("mJ/tok: a chip that is never idle. same: both get the same work at the same times, and the faster one waits with its leakage and memory standby on.")
    lines.append("These are fractions of assumed scenarios, not the chance that a chip wins. Clear: 95 of 100 or more keep the order; likely: 80; tied: fewer.")
    if any(rep["own_logic"]):
        lines.append("No chip of ours has been measured, so nothing says which size is right. A verdict that changes with the size rests on that choice.")
    alone = max(max(p["speed_known_to"].values()) for p in rep["points"])
    lines.append(f"One design's own speed is known to within x{alone:.2f} (one standard error, assumed).")
    lines.append("")
    lines.append(f"{'boundary':34}{'limits A':>9}{'limits B':>9}{'error':>7}{'own':>6}  found by   source")
    last = rep["points"][-1]["errors"]
    side = {(e["boundary"], e["design"]): e for e in last}
    seen = []
    for e in last:
        if e["boundary"] in seen or e["boundary"].startswith("logic_ingress"):
            continue
        seen.append(e["boundary"])
        a, b = side.get((e["boundary"], first["a"])), side.get((e["boundary"], first["b"]))
        if first["a"] == first["b"]:
            a, b = ([x for x in last if x["boundary"] == e["boundary"]] * 2)[:2]
        share = lambda x: f"{100 * x['share_of_step']:8.0f}%" if x else f"{'-':>9}"
        worst = max((x for x in (a, b) if x), key=lambda x: x["factor"])
        lines.append(f"{e['boundary']:34}{share(a)}{share(b)}{'x' + format(worst['factor'], '.2f'):>7}{('x' + format(worst['own'], '.2f')) if e['differs'] else 'same':>6}  {worst['found']:9}  {worst['source']}")
    if any(rep["own_logic"]):
        c = rep["corner"]
        lines.append(f"{'one corner for arrays, lanes, SRAM':34}{'':18}{'x' + format(c['factor'], '.2f'):>7}{'same':>6}  {c['kind']:9}  {c['source']}")
    for r in rep["side"]["side"] * (not all(rep["own_logic"])) + rep["side"]["side_unbuilt"] * any(rep["own_logic"]):
        lines.append(f"{'each side, never cancels':34}{'':18}{'':>7}{'x' + format(r['factor'], '.2f'):>6}  {r['kind']:9}  {r['source']}")
    lines.append(f"Shares are at batch {rep['points'][-1]['batch']}. Edit vlsr/presets/accuracy/boundary_errors.yaml to use your own errors.")
    return "\n".join(lines)
