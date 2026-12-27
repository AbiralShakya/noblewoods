"""``vlsr circuit``: what a circuit of yours does to a whole step of a model, and the most any circuit in its place could do.

    vlsr circuit                                       the blocks you can replace, with our own numbers, and what the best imaginable circuit in each would bring
    vlsr circuit sram --energy x0.5                    half the energy of our SRAM
    vlsr circuit mac:bf16 --energy 7.1 --period 2.6 --error 15% --source "my SPICE, run 12"

A value is a factor (``x0.5``), a change (``-30%``) or a number in the block's own unit. What is not given stays ours. ``answer`` and ``ceilings`` are the same in Python."""
from __future__ import annotations

import json
import sys
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from vlsr.circuit_parts import BLOCKS, PartError

CHIP, MODEL = "nw45_vlsr_realistic", "qwen3_8b"
STEPS = (("Generating text, 16 users", dict(phase="decode", batch=16, context=4096)), ("Forward pass", dict(phase="train_fwd", batch=1, context=4096)),
         ("Backward pass", dict(phase="train_bwd", batch=1, context=4096)))
SHORT = {"decode": "generating", "train_fwd": "forward", "train_bwd": "backward"}
# option: (quantities of a cell or macro, quantities of a wire or interface, unit)
OPTIONS = {"energy": (("energy_pj",), ("fixed_pj", "toggle_pj", "coupling_pj"), "pJ"), "write_energy": (("write_pj",), (), "pJ"), "idle_energy": (("idle_pj",), (), "pJ a clock"),
           "period": (("period_ns",), (), "ns, typical"), "leakage": (("leakage_w",), ("leakage_w",), "W"), "area": (("area_um2",), ("area_um2",), "um2")}
LINKS = ("bus", "hbm_phy", "bond")
FREE = 1e-6
MODELLED = ("Everything is modelled, and this chip has not been built. Our BF16 cell is within 14% of four published chips in energy, and 6 to 7 times above two at 65 nm. It is probably 18% low, because SPICE keeps more of its glitches than we charge; "
            "our INT8 cell takes 1.2 to 2.1 times what two NVIDIA chips spend, so its savings are upper limits.")


def value(text: str) -> Tuple[str, float]:
    """``x0.5`` and ``-30%`` are factors, ``7.1`` is a number: ("factor" or "number", value)."""
    word = str(text).strip().lower().replace("×", "x")
    if m := re.fullmatch(r"x\s*([0-9.]+(?:e[+-]?\d+)?)", word):
        kind, number = "factor", float(m[1])
    elif m := re.fullmatch(r"([+-]\s*[0-9.]+)\s*%", word):
        kind, number = "factor", 1 + float(m[1].replace(" ", "")) / 100
    else:
        try:
            kind, number = "number", float(word)
        except ValueError:
            raise PartError(f"{text!r}: give a factor (x0.5), a change (-30%) or a number") from None
    if not math.isfinite(number) or number < 0:
        raise PartError(f"{text!r}: must not be negative")
    return kind, max(number, FREE) if kind == "factor" else number


def part(own: Any, block: str, given: Mapping[str, str], *, name: str = "your circuit", source: str = "as you stated it", error: float = 0.0):
    """Our block with the values of ``given`` (option: text) in place of ours."""
    new, changed = {}, []
    for option, text in given.items():
        kind, number = value(text)
        cells, links, _ = OPTIONS[option]
        if block == "sram" and option == "energy" and kind == "factor" and "write_energy" not in given:
            cells = (*cells, "write_pj")                       # "half the energy" of a memory is half to read and half to write
        names = [q for q in (links if block in LINKS else cells) if own.values.get(q) is not None]
        if not names:
            raise PartError(f"{block} has no {option.replace('_', ' ')}; it takes {', '.join(sorted(o for o, (c, l, _) in OPTIONS.items() if any(q in own.values for q in (l if block in LINKS else c))))}")
        if kind == "number" and len(names) > 1:
            raise PartError(f"{block}: its energy has several parts ({', '.join(names)}); give a factor, such as x0.5")
        for q in names:
            old = own[q]
            if kind == "factor":
                new[q] = {k: v * number for k, v in old.items()} if isinstance(old, Mapping) else old * number
            else:
                new[q] = {"typical": number} if q == "period_ns" else number
            changed.append(q)
    if not new:
        raise PartError(f"{block}: say what is different, such as --energy x0.5")
    return own.but(name, source=source, error={q: error for q in changed} if error else {}, **new)


def _steps(names: Optional[Sequence[Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    """The named steps, all three, or points of your own as (title, {phase, batch, context})."""
    if names and not isinstance(names[0], str):
        return [(str(title), dict(point)) for title, point in names]
    return [(title, point) for title, point in STEPS if not names or SHORT[point["phase"]] in names]


def _limits(spec, have, block):
    """[(what, chip)] of a block that costs nothing and takes no time. Both at once: a step that ends sooner also stands by for less, so either alone is not the limit."""
    from vlsr.ideas.circuits import _bus_as_it_is, compiled, swap
    if block == "bus":
        return [("limit", swap(spec, "bus", _bus_as_it_is(have["bus"], compiled(spec), 0.0)))]
    own = have[block]
    least = {q: FREE for q in ("energy_pj", "write_pj", "idle_pj", "leakage_w", "fixed_pj", "toggle_pj", "coupling_pj", "period_ns") if own.values.get(q) is not None}
    return [("limit", swap(spec, block, own.scaled(f"{block} that costs nothing and takes no time", source="a limit, not a circuit", **least)))]


def put(spec, have, block, given, make=None, **about):
    """(the chip with our block, our blocks, yours, the chip with yours). ``make``: builds yours from ours, in place of ``given``."""
    from vlsr.ideas.circuits import _bus_as_it_is, compiled, swap
    if block == "bus":              # with the rate and pitch it runs at
        have = {**have, "bus": _bus_as_it_is(have["bus"], compiled(spec))}
    # Ours goes in the same way as yours. Stating a block as a part moves a step's energy by 0.03% for the bus, 0.007% for the HBM interface and nothing for the others; both sides carry it.
    spec = swap(spec, block, have[block])
    mine = make(have[block]) if make else part(have[block], block, given, **about)
    return spec, have, mine, swap(spec, block, mine)


def _planner() -> Optional[str]:
    """What a missing AccelForge changes, or None."""
    from vlsr.design import missing_mapper_note
    return missing_mapper_note() or None


def _told(done: int, all: int) -> None:
    """How far it is, for somebody at a terminal."""
    if sys.stderr.isatty():
        print(f"\r  {done} of {all} steps simulated" if done < all else "\r" + " " * 40 + "\r", end="", file=sys.stderr, flush=True)


def _ratio(new, old, key):
    return None if not (new and old) else new[key] / old[key]


def ceilings(chip: Any = CHIP, model: str = MODEL, steps: Optional[Sequence[str]] = None, workers: Optional[int] = 6) -> Dict[str, Any]:
    """Our blocks as they are, and for each step what no circuit in that place can beat."""
    from vlsr.ideas.circuits import _resolved, _spec, clock, installed, runs
    model_path, where = _resolved(model, chip)
    spec, have = _spec(where), installed(where)
    jobs, keys = [], []
    for title, point in _steps(steps):
        jobs.append((model_path, spec, None, point)); keys.append((title, None, "before"))
        for block in have:
            for what, edited in _limits(spec, have, block):
                jobs.append((model_path, edited, None, point)); keys.append((title, block, what))
    seen = dict(zip(keys, runs(jobs, workers, _told)))
    rows = []
    for block, own in have.items():
        row = {"block": block, "is": BLOCKS[block][0], "values": dict(own.values), "steps": {}}
        for title, _ in _steps(steps):
            base, (best, why) = seen[title, None, "before"][0], seen[title, block, "limit"]
            row["steps"][title] = {"energy": _ratio(best, base, "j_per_token"), "speed": _ratio(best, base, "tokens_per_s") if "period_ns" in own.values else None, "refused": why}
        rows.append(row)
    return {"chip": chip if isinstance(chip, str) else str(spec.get("name", "your chip")) if isinstance(spec.get("name", "your chip"), str) else "your chip", "model": str(model), "clock": str(clock(spec)), "blocks": rows, "note": MODELLED, "warning": _planner()}


def answer(block: str, given: Mapping[str, str], *, chip: Any = CHIP, model: str = MODEL, steps: Optional[Sequence[str]] = None, name: str = "your circuit", source: str = "as you stated it",
           error: float = 0.0, workers: Optional[int] = 6, make: Any = None, ends: Sequence[Any] = (), fit: Any = None) -> Dict[str, Any]:
    """The step with your circuit over the step without it, the block's limits, and where the clock comes from. ``make`` and ``ends``: functions from our block to yours, and to the least
    and the most it may be, for a circuit that was measured (vlsr/rtl_part.py). ``fit``: what else changes in the chip to make room for yours, from a chip file to a chip file."""
    from vlsr.ideas.circuits import _resolved, _spec, clock, installed, runs, swap
    if block not in BLOCKS:
        raise PartError(f"unknown block {block!r}; one of {', '.join(BLOCKS)}")
    model_path, where = _resolved(model, chip)
    spec, have = _spec(where), installed(where)
    if block not in have:
        raise PartError(f"{chip} has no {block}; it has {', '.join(have)}")
    plain = spec
    spec, have, mine, edited = put(spec, have, block, given, make, name=name, source=source, error=error)
    ends = [(sign, swap(spec, block, end(have[block]))) for sign, end in zip((-1, 1), ends)] if ends else [(sign, swap(spec, block, mine.scaled(f"{name}, all of it {sign * error:+.0%}", source="its own error", **{q: max(1 + sign * error, FREE) for q in mine.error}))) for sign in (-1, 1)] if error else []
    if fit:
        edited, ends = fit(edited), [(sign, fit(c)) for sign, c in ends]
    jobs, keys = [], []
    for title, point in _steps(steps):
        for what, c in [("before", spec), ("after", edited), *_limits(plain, have, block), *ends]:
            jobs.append((model_path, c, None, point)); keys.append((title, what))
    seen = dict(zip(keys, runs(jobs, workers, _told)))
    rows = []
    for title, _ in _steps(steps):
        (base, why), (after, refused) = seen[title, "before"], seen[title, "after"]
        if base is None:
            raise PartError(f"{title}: {why}")
        at = [_ratio(seen[title, s][0], base, "j_per_token") for s, _ in ends]
        rows.append({"step": title, "refused": refused, "speed": _ratio(after, base, "tokens_per_s"), "energy": _ratio(after, base, "j_per_token"), "energy_same_traffic": _same(base, after),
                     "energy_range": sorted(x for x in at if x is not None) or None, "least_energy": _ratio(seen[title, "limit"][0], base, "j_per_token"),
                     "most_speed": _ratio(seen[title, "limit"][0], base, "tokens_per_s") if "period_ns" in have[block].values else None,
                     "before": {k: base[k] for k in ("tokens_per_s", "j_per_token")}, "after": after and {k: after[k] for k in ("tokens_per_s", "j_per_token")}})
    old, new = clock(spec), clock(edited)
    return {"block": block, "is": BLOCKS[block][0], "name": name, "source": source, "chip": chip if isinstance(chip, str) else str(spec.get("name", "your chip")) if isinstance(spec.get("name", "your chip"), str) else "your chip", "model": str(model),
            "ours": {q: have[block][q] for q in mine.error or [q for q in mine.values if mine.values[q] != have[block].values.get(q)]},
            "yours": {q: mine[q] for q in mine.values if mine.values[q] != have[block].values.get(q)}, "steps": rows, "error": error,
            "clock_before": {"ns": old.period_ns, "set_by": old.set_by}, "clock_after": {"ns": new.period_ns, "set_by": new.set_by}, "note": MODELLED, "warning": _planner()}


def _same(base, after) -> Optional[float]:
    from vlsr.same_traffic import ratio
    return after and ratio(base["step_energy_j"], base["step_time_s"], base.get("idle_w"), after["step_energy_j"], after["step_time_s"], after.get("idle_w"))


def _pc(ratio: Optional[float]) -> str:
    if ratio is None:
        return "-"
    change = 100 * (ratio - 1)
    return "0" if abs(change) < 0.005 else f"{change:+.2f}%" if abs(change) < 1 else f"{change:+.1f}%"


def _x(ratio: Optional[float]) -> str:
    return "-" if ratio is None else "same" if abs(ratio - 1) < 5e-4 else f"x {ratio:.3f}"


def _plain(v: Any) -> str:
    if isinstance(v, Mapping):
        return ", ".join(f"{k} {_plain(x)}" for k, x in list(v.items())[:3]) + (", ..." if len(v) > 3 else "")
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def text(found: Mapping[str, Any]) -> str:
    head = f"{found['name']} in place of our {found['block']}, on {found['chip']} running {found['model']}"
    lines = [head, f"  {found['block']}: {found['is']}"]
    lines += [f"  {q}: ours {_plain(found['ours'].get(q))}, yours {_plain(v)}" for q, v in found["yours"].items()]
    lines += ["", f"  {'':28s}{'speed':>9s}{'energy':>10s}{'same traffic':>14s}   {'the most this block could do':s}"]
    for r in found["steps"]:
        if r["refused"]:
            lines.append(f"  {r['step']:28s}refused: {r['refused']}")
            continue
        most = f"energy {_pc(r['least_energy'])}" + ("" if r["most_speed"] is None else f", speed {_x(r['most_speed'])}")
        how = found.get("range_is") or f"yours, at +-{found['error']:.0%}"
        reach = "" if not r["energy_range"] else f"   ({how}: {_pc(r['energy_range'][0])} to {_pc(r['energy_range'][-1])})"
        lines.append(f"  {r['step']:28s}{_x(r['speed']):>9s}{_pc(r['energy']):>10s}{_pc(r.get('energy_same_traffic')):>14s}   {most}{reach}")
    ran = [r for r in found["steps"] if not r["refused"] and r["before"].get("tokens_per_s") and (r["after"] or {}).get("tokens_per_s")]
    if ran:
        lines += ["", f"  {'':28s}{'tokens/s, ours':>16s}{'yours':>9s}{'mJ a token, ours':>19s}{'yours':>9s}"]
        lines += [f"  {r['step']:28s}{r['before']['tokens_per_s']:>16,.1f}{r['after']['tokens_per_s']:>9,.1f}{1e3 * r['before']['j_per_token']:>19,.1f}{1e3 * r['after']['j_per_token']:>9,.1f}" for r in ran]
    a, b = found["clock_before"], found["clock_after"]
    if any(r["speed"] and abs(r["speed"] - 1) > 5e-4 for r in found["steps"]):
        lines += ["", f"  Energy: a token of a chip that is never idle. Same traffic: both chips get the same work at the same times, and the faster one waits with its leakage and memory standby on."]
    lines += ["", f"  The clock is {a['ns']:.3f} ns, set by {a['set_by']}" + ("." if abs(a["ns"] / b["ns"] - 1) < 1e-6 else f". With yours it is {b['ns']:.3f} ns, set by {b['set_by']}."), "  " + found["note"], *(["  " + found["warning"]] if found.get("warning") else [])]
    return "\n".join(lines)


def ceilings_text(found: Mapping[str, Any]) -> str:
    titles = list(found["blocks"][0]["steps"])
    lines = [f"The blocks of {found['chip']}, running {found['model']}: the most a circuit in each place could do: one that costs nothing and takes no time", "",
             f"  {'':10s}" + "".join(f"{t:>30s}" for t in titles), f"  {'block':10s}" + f"{'energy':>18s}{'speed':>12s}" * len(titles)]
    order = sorted(found["blocks"], key=lambda r: min(s["energy"] or 1 for s in r["steps"].values()))
    for r in order:
        lines.append(f"  {r['block']:10s}" + "".join(f"{_pc(s['energy']):>18s}{_x(s['speed']):>12s}" for s in r["steps"].values()))
    lines += ["", "  Yours cannot do better than its row. Put one in:  vlsr circuit " + order[0]["block"] + " --energy x0.7", f"  Clock: {found['clock']}", "  " + found["note"], *(["  " + found["warning"]] if found.get("warning") else []), ""]
    for r in found["blocks"]:
        lines.append(f"  {r['block']}: {r['is']}")
        lines.append("    " + "; ".join(f"{q} {_plain(v)}" for q, v in r["values"].items()))
    return "\n".join(lines)


def save(found: Mapping[str, Any], folder: Any) -> Path:
    """``answer.json``, ``answer.csv`` and ``answer.txt`` in a folder of your own."""
    import csv
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "answer.json").write_text(json.dumps(found, indent=1) + "\n")
    (folder / "answer.txt").write_text(text(found) + "\n")
    with open(folder / "answer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "speed_ratio", "energy_ratio", "energy_ratio_at_the_limit", "speed_ratio_at_the_limit", "tokens_per_s_before", "tokens_per_s_after", "j_per_token_before", "j_per_token_after"])
        for r in found["steps"]:
            after = r["after"] or {}
            w.writerow([r["step"], r["speed"], r["energy"], r["least_energy"], r["most_speed"], r["before"]["tokens_per_s"], after.get("tokens_per_s"), r["before"]["j_per_token"], after.get("j_per_token")])
    return folder
