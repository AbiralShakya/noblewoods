"""Somebody's own characterized numbers in a study, in place of the engine's: ``study.replace("sram", {...})``.

    mine = {"name": "two-port macro", "capacity": "4KiB", "ports": 2, "area_mm2": 0.06, "read_pj": 9.0, "write_pj": 10.0, "access_ns": 1.2, "leakage_w": 1e-4,
            "source": "layout of March, run 12", "kind": "layout"}

Every quantity of a component is asked for by name; none is filled in. What a component does not decide (the wires from the macros to the arrays, say) stays ours, and
each such number stands in ``rows`` beside theirs with the word ``ours``. The engine then prices the same machine with those rows, and nothing else is changed.
"""
from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Tuple

from vlsr import knobs

KINDS = ("measured", "layout", "vendor", "simulation", "estimate")
# quantity: (unit, what it is, least and most that anyone has built, in the unit of the check: per bit for area, energy and leakage). A number outside is taken for another unit.
SRAM = {
    "capacity": ("bytes", "one macro", None),
    "ports": ("accesses a clock", "reads or writes one macro takes in a clock", (1, 16)),
    "area_mm2": ("mm2", "one macro, its ring and pins included", (1e-9, 1e-4)),
    "read_pj": ("pJ", "one read of a word", (1e-5, 10)),
    "write_pj": ("pJ", "one write of a word", (1e-5, 10)),
    "access_ns": ("ns", "from the clock edge to data", (0.01, 1000)),
    "leakage_w": ("W", "one macro", (1e-14, 1e-5)),
}
ARRAY = {"rows": ("rows", "inputs"), "columns": ("columns", "INT8 outputs"), "load_rows": ("rows a clock", "weights loaded"), "area_mm2": ("mm2", "one array with what feeds it"), "leakage_w": ("W", "one array")}
# One copy of a circuit of our designs, as vlsr/circuit_parts.py takes it. ``at`` says which.
CELL = {"period_ns": ("ns", "its shortest clock at the typical corner"), "energy_pj": ("pJ", "one use"), "idle_pj": ("pJ a clock", "with nothing to do, its clock on"), "leakage_w": ("W", "one copy"), "area_um2": ("um2", "one copy, placed"),
        "node": ("nm", "the process these numbers are from"), "library": ("", "the cell library or transistors")}
LINK = {"fixed_pj": ("pJ a bit", "every bit"), "toggle_pj": ("pJ", "a transition"), "coupling_pj": ("pJ", "the part of a transition that goes to the neighbours"), "activity": ("transitions a bit", "the two were measured at"),
        "gbps_slow": ("Gb/s a lane", "at the slow corner"), "leakage_w": ("W", "one lane"), "area_um2": ("um2", "one lane"), "latency_ns": ("ns", "end to end"), "node": ("nm", "the process"), "library": ("", "the transistors")}
CELLS, LINKS = {"mac:int8": "an INT8 multiply-add", "mac:bf16": "a BF16 multiply-add", "lane": "a vector lane"}, {"bus": "a lane of the bus across the die", "hbm_phy": "a lane of the HBM interface"}
MEMORY = {"capacity": ("bytes", "all of it"), "bytes_per_s": ("bytes a second", "at the pins, all devices"), "read_pj_bit": ("pJ a bit", "device, pins and controller"), "write_pj_bit": ("pJ a bit", "the same"), "latency_ns": ("ns", "to the first byte"),
          "standby_w": ("W", "with nothing to do, refresh included"), "streaming": ("share of the pins", "long reads, refresh taken off"), "random": ("share of the pins", "scattered reads"), "granule": ("bytes", "one access")}
KERNEL = {"operation": ("", "a name in run().operations"), "ms": ("ms", "all of them in one step")}
CURVE = {"clock_ghz": ("GHz", "a point"), "energy": ("times the nominal", "energy of a use there"), "leakage": ("times the nominal", "leakage there")}
COMPONENTS = {"array": ARRAY, "cell": CELL, "link": LINK, "memory": MEMORY, "kernel time": KERNEL, "power curve": CURVE, "sram": {k: v[:2] for k, v in SRAM.items()}, "mapper": {"": ("", "analytic or accelforge")}}
OPTIONAL = {"word_bits": 64, "cycle_ns": None, "corner": "typical"}
PLACES = {"local_sram": "local", "shared_sram": "sram"}


class PartError(ValueError):
    pass


def make(component: str, mine: Any, chip: Any, at: Optional[str] = None) -> Tuple[Any, Dict[str, Any]]:
    """(the chip file, the part as a study keeps it)."""
    if component == "mapper":
        if mine not in ("analytic", "accelforge"):
            raise PartError(f"mapper: {mine!r} is not one of analytic, accelforge")
        if not (knobs.is_design(chip) or "tables" in chip):
            raise PartError("mapper: this chip is published, and its mapper is chosen with its preset")
        chip = copy.deepcopy(chip)
        chip.setdefault("options", {})["mapper"] = mine
        return chip, {"component": "mapper", "name": mine, "rows": [{"input": "mapper", "value": mine, "source": "VLSR" if mine == "analytic" else "AccelForge", "rests_on": "chosen"}]}
    if component == "array":
        if not knobs.is_design(chip):
            raise PartError("array: a machine of tables has its own table of arrays: change it there")
        return copy.deepcopy(chip), _arrays(mine)
    if component in ("cell", "link"):
        return _circuit(component, mine, chip, at)
    if component == "memory":
        return _memory(mine, chip)
    if component == "kernel time":
        row = _asked("kernel time", mine, KERNEL)
        return copy.deepcopy(chip), {"component": f"kernel time: {row['operation']}", "kernel": row["operation"], "ms": row["ms"], "name": row["name"], "source": row["source"], "kind": row["kind"], "rows": [
            {"input": f"time of {row['operation']}", "value": row["ms"], "unit": "ms a step", "source": row["source"], "rests_on": row["kind"]},
            {"input": f"energy of {row['operation']}", "value": "its work as ours, and standing power for the new time", "source": "ours", "rests_on": "estimate"}]}
    if component == "power curve":
        return _curve(mine, chip)
    if component != "sram":
        raise PartError(f"replace({component!r}): this version takes {', '.join(COMPONENTS)}")
    if not knobs.is_design(chip):
        raise PartError("sram: this chip is published, and how its SRAM is built is not. Start from one of our designs, such as nw45_vlsr_realistic")
    at = at or "local_sram"
    if at not in PLACES:
        raise PartError(f"sram: at={at!r} is not one of {', '.join(PLACES)}")
    part = _sram(mine)
    part.update(component=at, level=PLACES[at])
    if part["capacity"] > (size := knobs.find(f"{at}.size").get(chip)) or size % part["capacity"]:
        raise PartError(f"sram: {knobs.size_text(size)} of {at} is not a whole number of macros of {knobs.size_text(part['capacity'])}; change {at}.size")
    part["rows"] = [{"input": f"{at}.{k}", "value": part[k], "unit": SRAM[k][0], "source": part["source"], "rests_on": part["kind"]} for k in SRAM] + [
        {"input": f"{at}.{k}", "value": part[k], "unit": u, "source": why if k in part["assumed"] else part["source"], "rests_on": "assumed, not stated" if k in part["assumed"] else part["kind"]}
        for k, u, why in (("word_bits", "bits an access", "64 bits, as our own macros have"), ("cycle_ns", "ns", "one access at a time: the access time"), ("corner", "", "a typical number, which this chip's corner makes longer"))] + [
        {"input": f"{at}.wires", "value": "pJ a bit and ns, by the area of a region", "source": "ours: repeated wires of the 45 nm pack, over the area of these macros", "rests_on": "estimate"},
        {"input": f"{at}.macros a clock", "value": knobs.find(f"{at}.ports").get(chip), "source": f"ours: as many macros work in a clock as before ({at}.ports), each with all its ports", "rests_on": "chosen"}]
    return copy.deepcopy(chip), part


def _asked(component: str, mine: Any, asked: Mapping[str, Tuple[str, str]], zero: Tuple[str, ...] = (), optional: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """The table with every number of ``asked`` in it, or a refusal that names what is missing, unknown or no number."""
    from vlsr import knobs as table
    if not isinstance(mine, Mapping):
        raise PartError(f"{component}: give a table with {', '.join((*asked, 'name', 'source', 'kind'))}")
    if missing := [k for k in (*asked, "name", "source", "kind") if mine.get(k) in (None, "")]:
        raise PartError(f"{component}: not stated: " + "; ".join(f"{k} ({', '.join(x for x in asked[k][::-1] if x)})" if k in asked else k for k in missing) + ". Nothing is filled in for you")
    if unknown := sorted(set(mine) - {*asked, *optional, "name", "source", "kind"}):
        raise PartError(f"{component}: {', '.join(unknown)}: not asked for; it takes {', '.join((*asked, *optional))}")
    if mine["kind"] not in KINDS:
        raise PartError(f"{component}: kind {mine['kind']!r} is not one of {', '.join(KINDS)}")
    out = dict(mine)
    for k, (unit, _) in asked.items():
        if not unit:
            continue
        if unit in ("bytes", "bytes a second") and isinstance(out[k], str):
            from vlsr.spec import parse_bandwidth
            try:
                out[k] = table.parse_size(out[k], f"{component}: {k}") if unit == "bytes" else float(parse_bandwidth(out[k]))
            except ValueError as error:
                raise PartError(f"{component}: {k}: no unit this reads: {error}") from None
        if isinstance(out[k], bool) or not isinstance(out[k], (int, float)) or not math.isfinite(out[k]) or out[k] < 0 or (out[k] == 0 and k not in zero):
            raise PartError(f"{component}: {k}: expected a number of {unit}{'' if k in zero else ' above 0'}, got {out[k]!r}")
    return out


def _told(where: str, row: Mapping[str, Any], asked: Mapping[str, Tuple[str, str]]) -> List[Dict[str, Any]]:
    return [{"input": f"{where}.{k}", "value": row[k], "unit": unit, "source": row["source"], "rests_on": row["kind"]} for k, (unit, _) in asked.items()]


def _circuit(component: str, mine: Any, chip: Any, at: Optional[str]) -> Tuple[Any, Dict[str, Any]]:
    """Into the chip file's own ``circuits:`` section: the clock, the die and the leakage are then compiled again from it (docs/CIRCUIT.md)."""
    from vlsr.circuit_parts import PartError as Wrong
    from vlsr.circuit_parts import check
    places, asked = (CELLS, CELL) if component == "cell" else (LINKS, LINK)
    if not knobs.is_design(chip):
        raise PartError(f"{component}: the circuits of this machine are not known one by one. Change its tables, or start from one of our designs")
    if at not in places:
        raise PartError(f"{component}: say which with at=: " + ", ".join(f"{k} ({v})" for k, v in places.items()))
    row = _asked(component, mine, asked, zero=("leakage_w", "idle_pj", "coupling_pj"), optional=("period_slow_ns", "registers", "gbps_typical", "bits_a_clock", "pitch_um", "length_mm", "repeated"))
    held = {"name": row["name"], "source": row["source"], "node": row["node"], "library": row["library"]}
    if component == "cell":
        held.update({k: row[k] for k in ("energy_pj", "idle_pj", "leakage_w", "area_um2")}, period_ns={"typical": row["period_ns"], **({"slow": row["period_slow_ns"]} if row.get("period_slow_ns") else {})}, **({"registers": row["registers"]} if "registers" in row else {}))
    else:
        held.update({k: row[k] for k in ("fixed_pj", "toggle_pj", "coupling_pj", "activity", "leakage_w", "area_um2", "latency_ns")}, gbps={"slow": row["gbps_slow"], **({"typical": row["gbps_typical"]} if row.get("gbps_typical") else {})},
                    **{k: row[k] for k in ("bits_a_clock", "pitch_um", "length_mm", "repeated") if k in row})
    chip = copy.deepcopy(chip)
    section = chip.setdefault("circuits", {})
    section["parts"] = {**(section.get("parts") or {}), at: held}
    try:
        check(section)
    except Wrong as error:
        raise PartError(str(error)) from None
    ours = {"input": f"{at}: how many, and what lies around them", "value": "as in the chip file", "source": "ours", "rests_on": "chosen"}
    return chip, {"component": at, "name": row["name"], "rows": [*_told(at, row, asked), ours]}


def _memory(mine: Any, chip: Any) -> Tuple[Any, Dict[str, Any]]:
    """Another memory outside the die."""
    row = _asked("memory", mine, MEMORY, zero=("standby_w",))
    for k in ("streaming", "random"):
        if row[k] > 1:
            raise PartError(f"memory: {k}: {row[k]:g} is more than all of the pins; give a share, 0.85 and not 85")
    if isinstance(chip, Mapping) and "tables" in chip:
        chip = copy.deepcopy(chip)
        chip["tables"]["memory"] = row
        return chip, {"component": "memory", "name": row["name"], "rows": []}                      # a machine of tables lists its own rows
    if not knobs.is_design(chip):
        raise PartError("memory: this chip is published with its memory. Start from one of our designs, or from tables of your own (vlsr/study_machine.py)")
    ours = [{"input": "bus from the memory's controllers to the SRAM", "value": "as in the chip file", "source": "ours", "rests_on": "estimate"},
            {"input": "area of the memory's controllers", "value": "as in the chip file, for HBM", "source": "ours", "rests_on": "layout"}]
    return copy.deepcopy(chip), {"component": "memory", "outside": True, **row, "rows": [*_told("memory", row, MEMORY), *ours]}


def _curve(mine: Any, chip: Any) -> Tuple[Any, Dict[str, Any]]:
    """Points of clock and energy of a machine of tables. The knob ``clock`` then moves along it."""
    if not (isinstance(chip, Mapping) and "tables" in chip):
        raise PartError("power curve: our own designs have one supply, and their clock follows from their circuits: replace a cell. A machine of your own tables takes a curve")
    if not isinstance(mine, Mapping) or not mine.get("points") or any(not mine.get(k) for k in ("name", "source", "kind")):
        raise PartError("power curve: give name, source, kind and points: [{" + ", ".join(CURVE) + "}]")
    points = [_asked("power curve", {**p, **{k: mine[k] for k in ("name", "source", "kind")}}, CURVE) for p in mine["points"]]
    points = sorted(({k: p[k] for k in CURVE} for p in points), key=lambda p: p["clock_ghz"])
    chip = copy.deepcopy(chip)
    clock = chip["tables"]["die"]["clock_ghz"]
    if len(points) < 2 or not points[0]["clock_ghz"] <= clock <= points[-1]["clock_ghz"] or not any(abs(p["clock_ghz"] - clock) < 1e-9 and p["energy"] == p["leakage"] == 1 for p in points):
        raise PartError(f"power curve: at least two points, one of them the tables' own clock, {clock:g} GHz, with energy 1 and leakage 1")
    chip["tables"]["curve"] = {"nominal_ghz": clock, "points": points, **{k: mine[k] for k in ("name", "source", "kind")}}
    return chip, {"component": "power curve", "name": mine["name"], "rows": [{"input": f"power curve at {p['clock_ghz']:g} GHz", "value": f"energy {p['energy']:g}, leakage {p['leakage']:g}", "unit": "times the tables'", "source": mine["source"], "rests_on": mine["kind"]} for p in points]}


def on_curve(curve: Mapping[str, Any], clock: float) -> Tuple[float, float]:
    """(energy, leakage) at a clock, by straight lines between the points."""
    points = curve["points"]
    if not points[0]["clock_ghz"] - 1e-9 <= clock <= points[-1]["clock_ghz"] + 1e-9:
        raise ValueError(f"clock: {clock:g} GHz is outside the power curve, {points[0]['clock_ghz']:g} to {points[-1]['clock_ghz']:g}")
    a, b = next(((a, b) for a, b in zip(points, points[1:]) if a["clock_ghz"] <= clock <= b["clock_ghz"]), (points[-1], points[-1]))
    share = (clock - a["clock_ghz"]) / (b["clock_ghz"] - a["clock_ghz"]) if b is not a else 0.0
    return tuple(a[k] + share * (b[k] - a[k]) for k in ("energy", "leakage"))


def _arrays(mine: Any) -> Dict[str, Any]:
    """Whole arrays as somebody built them, one row a shape."""
    if not isinstance(mine, Mapping):
        raise PartError("array: give name, source, kind and shapes: [{" + ", ".join(ARRAY) + "}]")
    if missing := [k for k in ("name", "source", "kind", "shapes") if not mine.get(k)]:
        raise PartError(f"array: not stated: {', '.join(missing)}")
    if mine["kind"] not in KINDS:
        raise PartError(f"array: kind {mine['kind']!r} is not one of {', '.join(KINDS)}")
    for i, row in enumerate(mine["shapes"]):
        if missing := [k for k in ARRAY if row.get(k) is None]:
            raise PartError(f"array: shape {i + 1}: not stated: {'; '.join(f'{k} ({ARRAY[k][1]}, {ARRAY[k][0]})' for k in missing)}. Nothing is filled in for you")
        for k in ARRAY:
            if isinstance(row[k], bool) or not isinstance(row[k], (int, float)) or not math.isfinite(row[k]) or row[k] <= 0:
                raise PartError(f"array: shape {i + 1}: {k}: expected a number above 0, got {row[k]!r}")
        if not 1e-5 <= row["area_mm2"] / (row["rows"] * row["columns"]) <= 1:
            raise PartError(f"array: {row['rows']}x{row['columns']}: {row['area_mm2']:g} mm2 is {row['area_mm2'] / (row['rows'] * row['columns']):.2g} a multiplier; is it in another unit?")
    rows = [{"input": f"array {r['rows']}x{r['columns']}, {r['load_rows']} rows a clock: {k}", "value": r[k], "unit": ARRAY[k][0], "source": mine["source"], "rests_on": mine["kind"]} for r in mine["shapes"] for k in ("area_mm2", "leakage_w")]
    ours = {"input": "array: clock, energy of a multiply-add, of a clock and of a weight", "value": "as in the chip file", "source": "ours: routed Gemmini cells (vlsr/logic.py)", "rests_on": "layout"}
    return {"component": "array", **{k: copy.deepcopy(mine[k]) for k in ("name", "source", "kind", "shapes")}, "rows": [*rows, ours]}


def _sram(mine: Any) -> Dict[str, Any]:
    if not isinstance(mine, Mapping):
        raise PartError("sram: give a table with " + ", ".join((*SRAM, "name", "source", "kind")))
    missing = [k for k in (*SRAM, "name", "source", "kind") if mine.get(k) in (None, "")]
    if missing:
        raise PartError("sram: not stated: " + "; ".join(f"{k} ({SRAM[k][1]}, {SRAM[k][0]})" if k in SRAM else k for k in missing) + ". Nothing is filled in for you")
    if unknown := sorted(set(mine) - {*SRAM, *OPTIONAL, "name", "source", "kind"}):
        raise PartError(f"sram: {', '.join(unknown)}: not a quantity of a macro here; it has {', '.join((*SRAM, *OPTIONAL))}")
    if mine["kind"] not in KINDS:
        raise PartError(f"sram: kind {mine['kind']!r} is not one of {', '.join(KINDS)}")
    out = {**OPTIONAL, **mine, "assumed": sorted(k for k in OPTIONAL if k not in mine)}
    try:
        out["capacity"] = knobs.parse_size(out["capacity"], "sram: capacity")
    except knobs.KnobError as error:
        raise PartError(str(error)) from None
    if out["cycle_ns"] is None:
        out["cycle_ns"] = out["access_ns"]
    for k in (*SRAM, "word_bits", "cycle_ns"):
        v = out[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise PartError(f"sram: {k}: expected a number above 0, got {v!r}")
    if any(int(out[k]) != out[k] for k in ("capacity", "ports", "word_bits")):
        raise PartError("sram: capacity, ports and word_bits are whole numbers")
    if out["corner"] not in ("typical", "slow"):
        raise PartError("sram: corner: typical or slow")
    for k, (unit, _, limits) in SRAM.items():
        each = {"area_mm2": out["capacity"] * 8, "leakage_w": out["capacity"] * 8, "read_pj": out["word_bits"], "write_pj": out["word_bits"]}.get(k, 1)
        if limits and not limits[0] <= out[k] / each <= limits[1]:
            raise PartError(f"sram: {k}: {out[k]:g} {unit}" + (f" is {out[k] / each:.2g} {unit} a bit" if each != 1 else "") + f", outside {limits[0]:g} to {limits[1]:g}; is it in another unit?")
    return out


def _fitted(part: Mapping[str, Any], level: Mapping[str, Any]) -> Dict[str, Any]:
    """The whole SRAM built of these macros. ``level``: its capacity, area, bytes a clock and regions as the engine compiled it."""
    from vlsr.presets import tile_derivations as td
    macros, regions = level["capacity"] / part["capacity"], level["regions"]
    area, own = macros * part["area_mm2"], td.sram(False, capacity_bytes=int(level["capacity"]), port_bits_per_cycle=64 * regions, distribution_regions=regions)["fields"]["area_mm2"]
    tree = td.sram(True, capacity_bytes=int(level["capacity"]), port_bits_per_cycle=64 * regions, distribution_regions=regions, macro_area_scale=area / own)["htree"]
    return {"macros": macros, "area_mm2": area, "wire_pj": tree["distribution_pj_per_bit"], "wire_ns": tree["distribution_latency_ns"]}


RATES = ("bandwidth_bytes_per_s", "read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s")


def install(hw: Any, parts: Mapping[str, Any], chip: Any = None) -> Any:
    """The compiled machine with these parts' rows, and with what a study keeps beside its chip file."""
    beside = (chip.get(knobs.BESIDE) or {}) if isinstance(chip, Mapping) else {}
    faster = {"hbm_attachment": beside.get("hbm_bandwidth", 1), "logic_controller_to_bank": beside.get("bus_bandwidth", 1)}
    if set(faster.values()) != {1}:
        links = {n: replace(x, lanes=max(1, round(x.lanes * faster[n]))) if n in faster and x.lanes else x for n, x in hw.links.items()}
        hw = replace(hw, links=links, memory=type(hw.memory)(replace(m, **{f: getattr(m, f) * faster["hbm_attachment"] for f in RATES if getattr(m, f)}) if m.name == "hbm" else m for m in hw.memory))
    if outside := next((p for p in parts.values() if p.get("outside")), None):
        # Energies and rates up to the controller are the user's: the interface and its controllers' energy go, the bus across the die stays.
        links = {n: x for n, x in hw.links.items() if n != "hbm_attachment"}
        hw = replace(hw, links=links, memory=type(hw.memory)(replace(
            m, capacity_bytes=outside["capacity"], bandwidth_bytes_per_s=outside["bytes_per_s"], read_ceiling_bytes_per_s=None, write_ceiling_bytes_per_s=None, shared_ceiling_bytes_per_s=None, energy_pj_per_bit=outside["read_pj_bit"],
            write_energy_pj_per_bit=outside["write_pj_bit"], latency_ns=outside["latency_ns"], write_latency_ns=outside["latency_ns"], leakage_w=outside["standby_w"], stream_efficiency=outside["streaming"], random_access_efficiency=outside["random"],
            access_granularity_bytes=outside["granule"], dram_timing=None, dram_energy_timing=None, activation_energy_pj_per_page=None, activation_page_bytes=None, controller_pipeline=None, initial_row_state=None, channel_interleave_bytes=None,
            link=tuple(n for n in (m.link if isinstance(m.link, tuple) else (m.link,)) if n != "hbm_attachment"), request_path=(), technology="dram", io_included=True, area_mm2=None, source=f"{outside['name']}: {outside['source']} ({outside['kind']})", assumptions={})
            if m.name == "hbm" else m for m in hw.memory))
    for part in parts.values():
        if "level" not in part:
            continue
        unit = next(u for u in hw.compute if u.kind == "systolic")
        rows = []
        for m in hw.memory:
            if m.name != part["level"]:
                rows.append(m)
                continue
            clock = unit.freq_ghz
            built = _fitted(part, {"capacity": m.capacity_bytes, "regions": m.addressable_regions or 1})
            working = min(built["macros"], m.bandwidth_bytes_per_s / (clock * 1e9) / 8)          # as many macros a clock as of ours, which have one port of 8 bytes
            rate = working * part["ports"] * part["word_bits"] / 8 * clock * 1e9 / _clocks(part["cycle_ns"] * _corner(part), clock)
            read, write = part["read_pj"] / part["word_bits"] + built["wire_pj"], part["write_pj"] / part["word_bits"] + built["wire_pj"]
            rows.append(replace(m, bandwidth_bytes_per_s=rate, shared_ceiling_bytes_per_s=rate if m.shared_ceiling_bytes_per_s else None, energy_pj_per_bit=read, write_energy_pj_per_bit=write,
                                latency_ns=part["access_ns"] + built["wire_ns"], area_mm2=built["area_mm2"], leakage_w=built["macros"] * part["leakage_w"], source=f"{part['name']}: {part['source']} ({part['kind']})", assumptions={}))
        hw = replace(hw, memory=type(hw.memory)(rows))
    return hw


def _corner(part: Mapping[str, Any]) -> float:
    from vlsr.accuracy import choice
    from vlsr.array_corrections import CORNER
    return 1.0 if part["corner"] == "slow" else CORNER.get(choice("corner"), 1.0)


def _clocks(ns: float, ghz: float) -> int:
    return max(1, math.ceil(ns * ghz - 1e-9))


@contextmanager
def compiled_with(chip: Any, parts: Mapping[str, Any]):
    """While the chip compiles: areas and leakage of somebody's arrays and macros, and what a study keeps beside the chip file. So the engine's own check of the die sees them."""
    from vlsr import array_corrections, fabric, logic
    from vlsr.chipspec import runner
    array = next((p for p in parts.values() if p["component"] == "array"), None)
    macros = {p["level"]: p for p in parts.values() if "level" in p}
    buffer = ((chip.get(knobs.BESIDE) or {}) if isinstance(chip, Mapping) else {}).get("buffer_kib")
    scope, tier, requests = runner._design_scope, fabric._sram, array_corrections.REQUESTS

    def sram(given, *a, **k):
        m, *rest = tier(given, *a, **k)
        if part := macros.get(given["name"]):
            m["area_mm2"] = fabric._sram_bytes(given, a[0]) / part["capacity"] * part["area_mm2"]
        return (m, *rest)

    @contextmanager
    def scoped(edits):
        with scope(edits):
            inner = logic.logic_profile

            def profile(*a, **k):
                p = inner(*a, **k)
                m, held = p["compute"][0], array_corrections.stream_buffer(int(edits.get("hbm_stacks", 4)))
                own = _shape(array, m["shape"][0], m["systolic_columns_by_format"]["int8"], m["weight_load_rows_per_cycle"])
                add = m["count"] * own["area_mm2"] + held["area_mm2"] - m["area_mm2"]
                m["area_mm2"] += add
                p["logic_area_estimate_mm2"] += add
                m["leakage_w"] = m["count"] * own["leakage_w"] + held["leakage_w"]
                return p
            logic.logic_profile = profile if array else inner
            try:
                yield
            finally:
                logic.logic_profile = inner
    runner._design_scope, fabric._sram = scoped, sram
    if buffer:
        array_corrections.REQUESTS = buffer // 4                 # 512 KiB are two stacks of 32 channels, 128 requests of 32 bytes each, twice (vlsr/array_corrections.py)
    try:
        yield
    finally:
        runner._design_scope, fabric._sram, array_corrections.REQUESTS = scope, tier, requests


def _shape(part: Mapping[str, Any], rows: int, columns: int, load: int) -> Mapping[str, Any]:
    found = next((r for r in part["shapes"] if (r["rows"], r["columns"], r["load_rows"]) == (rows, columns, load)), None)
    if found is None:
        raise ValueError(f"array: {part['name']} has no numbers for {rows} rows, {columns} columns, {load} rows loaded a clock; it has " + "; ".join(f"{r['rows']}x{r['columns']}, {r['load_rows']}" for r in part["shapes"]))
    return found


def extra_clocks(parts: Mapping[str, Any], chip: Any, ghz: float, corner: Optional[str]) -> int:
    """Clocks a partial sum comes back later than from our own macro, whose access fits in one."""
    from vlsr.array_corrections import CORNER
    more = ((chip.get(knobs.BESIDE) or {}) if isinstance(chip, Mapping) else {}).get("sram_clocks", 0)
    part = next((p for p in parts.values() if p.get("level") == "local"), None)
    return more + (_clocks(part["access_ns"] * (1.0 if part["corner"] == "slow" else CORNER.get(corner, 1.0)), ghz) - 1 if part else 0)


@contextmanager
def longer_wait(parts: Mapping[str, Any], machines: List[Any], chip: Any = None):
    """A partial sum can be read back only when it is out of the array and written: each clock an access takes beyond the first is one more to wait (vlsr/mappers/sum_readback.py)."""
    from vlsr.accuracy import choice
    from vlsr.mappers import sum_readback
    inner = sum_readback.delay

    def delay(rows, fmt):
        return inner(rows, fmt) + extra_clocks(parts, chip, next(u for u in machines[-1].compute if u.kind == "systolic").freq_ghz, choice("corner"))
    sum_readback.delay = delay
    try:
        yield
    finally:
        sum_readback.delay = inner
