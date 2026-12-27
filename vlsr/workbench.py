"""The workbench: one design, every knob of the stack, and what a change does at every level, by the spreadsheet's estimate at once and by the engine after it.

A state names a chip file and what is changed in it (docs: UI_AND_MCP.md):

    {"chip": "nw45_vlsr_realistic", "model": "qwen4_35b_a3b", "users": 16, "context": 4096, "phase": "decode", "chips": 64, "split": "ep", "set": {"local.ports": 512}}

``chip_file(state)`` is the chip file with the changes, the one the command line takes. ``run`` is the engine as ``vlsr run --exact``, ``vlsr follow`` and ``vlsr rack`` use it (vlsr/follow.py),
in a process of its own; nothing is priced here a second way. ``KNOBS`` holds only what is wired: a knob that changes no number is not in it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
import threading
from concurrent.futures import Future
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from vlsr._resources import resource_path

PHASES = {"decode": "generating", "prefill": "prompt", "forward": "forward", "backward": "backward", "training": "training"}
ENGINE_PHASE = {"decode": "decode", "prefill": "prefill", "forward": "train_fwd", "backward": "train_bwd", "training": "train"}
SPLITS = {"tp": "every matrix cut over the chips", "dp": "a copy of the model on each chip", "pp": "layers spread over the chips", "ep": "experts spread over the chips"}
DEFAULT = {"chip": "nw45_vlsr_realistic", "model": "qwen4_35b_a3b", "users": 16, "context": 4096, "phase": "decode", "chips": 64, "split": "ep", "set": {}}
LEVELS = (("circuit", "Circuit"), ("array", "Array"), ("lanes_memory", "Lanes and memory"), ("model", "Model"), ("work", "Work"), ("scale", "Scale"))
MACRO_KIB, PORT_BYTES = 4, 8                  # an SRAM macro, and one access of it


class Refused(ValueError):
    """A state that cannot be run. ``fix``: [{label, set}], each one checked."""

    def __init__(self, reason: str, fix: Sequence[Mapping[str, Any]] = ()):
        super().__init__(reason)
        self.reason, self.fix = reason, [dict(f) for f in fix]


# ---------------------------------------------------------------- the knobs

def _knob(id, level, name, unit, kind, help, path, choices=None, low=None, high=None, step=None):
    out = dict(id=id, level=level, name=name, unit=unit, kind=kind, help=help, path=path)
    if id.endswith(".idle"):
        out["estimate"] = False                 # the spreadsheet has no clock that runs without work: only the engine's number moves
    out.update({k: v for k, v in (("choices", choices), ("min", low), ("max", high), ("step", step)) if v is not None})
    return out


_CIRCUITS = (("mac_int8", "mac:int8", "INT8 multiply-add"), ("mac_bf16", "mac:bf16", "BF16 multiply-add"), ("lane", "lane", "Vector lane"), ("sram", "sram", "SRAM bit"), ("bus", "bus", "Bus lane across the die"))
_FACTORS = {"energy": ("energy", "Energy of one use, times ours. 0.7 is 30% less."), "period": ("shortest clock", "Shortest clock it works at, times ours. The slowest block sets the clock of the whole chip."),
            "area": ("area", "Silicon it takes, times ours.")}
_FACTORS.update({"idle": ("clock energy without work", "Energy of its clock in a clock when it does nothing, times ours."), "leakage": ("leakage", "Power it draws while it stands still, times ours.")})
_OPTION = {"idle": "idle_energy"}
_HAS = {"mac:int8": ("energy", "period", "area", "idle", "leakage"), "mac:bf16": ("energy", "period", "area", "idle", "leakage"), "lane": ("energy", "period", "area"), "sram": ("energy", "area"), "bus": ("energy",)}
KNOBS: List[Dict[str, Any]] = [
    *(_knob(f"{key}.{what}", "circuit", f"{name}, {_FACTORS[what][0]}", "times ours", "factor", _FACTORS[what][1], f"circuits.parts.{block}", low=0.05, high=10.0, step=0.05)
      for key, block, name in _CIRCUITS for what in _HAS[block]),
    *(_knob(f"{key}.registers", "circuit", f"{name}, registers inside", "registers", "number", "Clocks a sum takes through the cell. More of them allow a shorter clock and fill the array later.", f"circuits.parts.{block}.registers", low=0, high=9, step=1)
      for key, block, name in _CIRCUITS[:2]),
    _knob("array.count", "array", "Arrays", "arrays", "number", "Matrix arrays on the die. They share the ports of the local SRAM and the bus.", "compute.arrays.count", low=1, high=32, step=1),
    _knob("array.rows", "array", "Rows of an array", "rows", "choice", "Inputs one array takes at once. More rows, fewer tiles, and longer to load each.", "compute.arrays.shape", [16, 32, 64, 128]),
    _knob("array.columns", "array", "Columns of an array", "INT8 columns", "choice", "Outputs one array makes at once, half as many in BF16. Each needs its sum read and written.", "compute.arrays.shape", [16, 32, 64, 128]),
    _knob("array.load_rows", "array", "Weight rows loaded a clock", "rows", "choice", "How fast the next tile's weights go in. It limits tiles that few tokens pass, as experts have.", "compute.arrays.weight_load.rows_per_cycle", [1, 2, 4, 8, 16, 32]),
    _knob("array.sums", "array", "Separate sums a block", "sums", "choice", "Sums kept apart so that one is not needed before it is back from SRAM.", "compute.arrays.sums_per_block", [1, 2, 4, 8, "best"]),
    _knob("local.ports", "lanes_memory", "Sum ports", "accesses of 8 bytes a clock", "number", "Partial sums the SRAM at the arrays reads or writes in a clock, over all arrays.", "overrides.hardware.tiers.local.active_banks_per_region", low=32, high=2048, step=32),
    _knob("local.size", "lanes_memory", "SRAM at the arrays", "MiB", "choice", "Holds the partial sums and the keys in use. Every 4 KiB of it has one port.", "overrides.hardware.tiers.local.size", [0.5, 1, 2, 4, 8]),
    _knob("shared.size", "lanes_memory", "Shared SRAM", "MiB", "choice", "Holds what passes from one operation to the next. What does not fit goes to HBM.", "overrides.hardware.tiers.sram.size", [1, 2, 4, 8, 16, 32]),
    _knob("lanes.banks", "lanes_memory", "Vector banks an array", "banks of 128 lanes", "number", "Lanes for norms, softmax, recurrent state and casts.", "compute.vector.banks_per_array", low=1, high=48, step=1),
    _knob("hbm.stacks", "lanes_memory", "HBM4 stacks", "stacks", "number", "Memory beside the die: 48 GiB and 2 TB/s each.", "memory.hbm.stacks", low=1, high=4, step=1),
    _knob("bus.clock", "lanes_memory", "Bus clock over the array clock", "times", "choice", "Clock of the wires from the HBM controllers to the arrays.", "floorplan.bus_clock_ratio", [1, 2, 3]),
    _knob("hbm.buffer", "lanes_memory", "Buffer for HBM's refresh", "KiB", "choice", "Keeps the arrays fed while HBM refreshes.", "accuracy.hbm_refresh_gap", [256, 512]),
]
# A gain somebody assumes: vlsr follow attention --faster 20%. It is no change of the chip, so the chip file does not have it.
GAINS = {"attention": "attention", "recurrence": "recurrent state", "feed-forward": "feed-forward layers", "experts": "experts", "norms and sums": "norms and sums", "embedding": "output head and sampling"}
KNOBS += [_knob(f"faster.{part.replace(' ', '_')}", "model", f"Assume {name} so many times as fast", "times", "gain", "What such a gain would be worth. It says nothing of how to get it.", f"vlsr follow {part!r} --faster", low=1, high=1000, step=0.05)
          for part, name in GAINS.items()]
KNOBS += [_knob("faster.network", "scale", "Assume the network so many times as fast", "times", "gain", "What a faster network would be worth on many chips. One chip does not notice.", "vlsr follow network --faster", low=1, high=1000, step=0.05)]
BY_ID = {k["id"]: k for k in KNOBS}
_SPLIT = ("array.count", "array.rows", "array.columns", "local.ports", "local.size", "shared.size")


def _mib(text: Any, otherwise: float) -> float:
    from vlsr.spec import parse_bytes
    return parse_bytes(text) / 2 ** 20 if text is not None else otherwise


def values(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Every knob's value in a chip file."""
    a, o, acc = spec["compute"]["arrays"], spec.get("overrides") or {}, spec.get("accuracy")
    shape = a.get("shape") if isinstance(a.get("shape"), (list, tuple)) else (64, 64)
    regions = o.get("hardware.tiers.local.regions", 8)
    gap = acc.get("hbm_refresh_gap") if isinstance(acc, Mapping) else None
    return {**{k["id"]: 1.0 for k in KNOBS if k["kind"] in ("factor", "gain")}, "mac_int8.registers": 0, "mac_bf16.registers": 2,
            "array.count": a["count"], "array.rows": shape[0], "array.columns": shape[1], "array.load_rows": a["weight_load"]["rows_per_cycle"], "array.sums": a.get("sums_per_block", 1),
            "local.ports": regions * o.get("hardware.tiers.local.active_banks_per_region", 32), "local.size": _mib(o.get("hardware.tiers.local.size"), 2), "shared.size": _mib(o.get("hardware.tiers.sram.size"), 16),
            "lanes.banks": spec["compute"]["vector"]["banks_per_array"], "hbm.stacks": spec["memory"]["hbm"]["stacks"], "bus.clock": (spec.get("floorplan") or {}).get("bus_clock_ratio", 1),
            "hbm.buffer": 512 if gap == "counted_512k" else 256}


def _checked(id: str, value: Any) -> Any:
    knob = BY_ID.get(id)
    if knob is None:
        raise Refused(f"{id}: there is no knob of that name")
    if knob["kind"] == "choice":
        found = next((c for c in knob["choices"] if c == value or str(c) == str(value)), None)
        if found is None:
            raise Refused(f"{knob['name']}: {value!r} is not one of {', '.join(map(str, knob['choices']))}", [{"label": f"{knob['name']} {c}", "set": {id: c}} for c in _near(knob["choices"], value)])
        return found
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise Refused(f"{knob['name']}: {value!r} is not a number", [{"label": f"{knob['name']} as it was", "set": {id: None}}]) from None
    if isinstance(value, bool) or not math.isfinite(number) or not knob["min"] <= number <= knob["max"]:
        to = knob["min"] if not math.isfinite(number) or number < knob["min"] else knob["max"]
        raise Refused(f"{knob['name']}: {value} is outside {knob['min']} to {knob['max']} {knob['unit']}", [{"label": f"{knob['name']} {to:g}", "set": {id: to}}])
    if knob["kind"] == "number":
        if number % knob["step"]:
            to = max(knob["min"], round(number / knob["step"]) * knob["step"])
            raise Refused(f"{knob['name']}: {value} is not a multiple of {knob['step']}", [{"label": f"{knob['name']} {to:g}", "set": {id: to}}])
        return int(number)
    return number


def _near(choices, value):
    try:
        return sorted((c for c in choices if not isinstance(c, str)), key=lambda c: abs(c - float(value)))[:1]
    except (TypeError, ValueError):
        return choices[:1]


# ---------------------------------------------------------------- the state and its chip file

def names() -> List[str]:
    """Chip files the workbench opens: our listed designs."""
    from vlsr.ui_engine import CHIP_SPECS
    return [c["spec"] for c in CHIP_SPECS if "replaced_by" not in c]


@lru_cache(maxsize=32)
def _file(name: str) -> str:
    return resource_path("examples", "chips", f"{name}.yaml").read_text(encoding="utf-8")


def base_file(chip: str) -> Dict[str, Any]:
    import yaml
    chip = str(chip).removeprefix("chip:")
    if chip not in names():
        raise Refused(f"{chip}: the workbench has no chip file of that name; it has {', '.join(names())}", [{"label": DEFAULT["chip"], "chip": DEFAULT["chip"], "set": {}}])
    spec = yaml.safe_load(_file(chip))
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    return spec


def read(state: Mapping[str, Any]) -> Dict[str, Any]:
    """The state with its defaults, every name and number checked. An unknown one is refused by its name."""
    if unknown := sorted(set(state) - {"chip", "base", "model", "format", "users", "context", "phase", "chips", "split", "set", "compare", "viewer", "split_note"}):
        raise Refused(f"{unknown[0]}: not a part of a design's state")
    s = {**DEFAULT, **{k: v for k, v in state.items() if v is not None}}
    s["chip"] = str(s["chip"]).removeprefix("chip:")
    base_file(s["chip"])
    s["model"] = _model(str(s["model"]))
    if not state.get("split") or s["split"] == "ep" and not _routed(s["model"]):
        s["split"], s["split_note"] = own_split(s["model"]), "This model has no experts to deal out, so every matrix is cut instead" if state.get("split") else None
    if s.get("base"):
        s["base"] = str(s["base"]).removeprefix("chip:")
        base_file(s["base"])
    if s.get("compare"):
        if not isinstance(s["compare"], Mapping):
            raise Refused("compare: expected a design's state")
        s["compare"] = {k: v for k, v in read({k: v for k, v in s["compare"].items() if k in ("chip", "set", "format")}).items() if k in ("chip", "set", "format")}
    if s["phase"] not in PHASES:
        raise Refused(f"{s['phase']}: the step is one of {', '.join(PHASES)}", [{"label": "decode", "phase": "decode", "set": {}}])
    if s["split"] not in SPLITS:
        raise Refused(f"{s['split']}: a model is split by one of {', '.join(SPLITS)}", [{"label": "tp", "split": "tp", "set": {}}])
    for key, most in (("users", 256), ("context", 131072), ("chips", 4096)):
        if isinstance(s[key], bool) or not isinstance(s[key], (int, float)) or s[key] != int(s[key]) or not 1 <= s[key] <= most:
            raise Refused(f"{key}: {s[key]!r} is not a whole number from 1 to {most}", [{"label": f"{key} {DEFAULT[key]}", key: DEFAULT[key], "set": {}}])
        s[key] = int(s[key])
    if not isinstance(s["set"], Mapping):
        raise Refused("set: expected knobs and their values")
    s["set"] = {k: _checked(k, v) for k, v in s["set"].items() if v is not None}
    if s.get("format"):
        s["format"] = _format(s["format"])
    return s


def _imported(name: str):
    """The folder of a model imported from Hugging Face, found without the network, or None."""
    from vlsr.model_import import cached_directory, hub_reference
    try:
        ref = hub_reference(name)
        return cached_directory(ref) if ref else None
    except ValueError:
        return None


def _model(name: str) -> str:
    """A bundled model's name, or the path of a config.json: one given as a path, or as its text, which is kept under its content."""
    from pathlib import Path
    from tempfile import gettempdir

    from vlsr.ui_engine import MODELS
    if name in {m["id"] for m in MODELS}:
        return name
    if _imported(name) is not None:              # org/repo@commit, read from Hugging Face before
        return name
    other = [{"label": DEFAULT["model"], "model": DEFAULT["model"], "set": {}}]
    if name.lstrip().startswith("{"):
        try:
            config = json.loads(name)
        except ValueError as error:
            raise Refused(f"The model's config.json is not JSON: {error}", other) from None
        text = json.dumps(config, sort_keys=True, indent=1)
        path = Path(gettempdir()) / "vlsr-workbench" / hashlib.sha256(text.encode()).hexdigest()[:16] / "config.json"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    else:
        path = Path(name).expanduser()
        path = path / "config.json" if path.is_dir() else path
        if path.suffix != ".json" or not path.is_file():
            from vlsr.model_import import hub_reference
            raise Refused(f"{name[:120]}: not read from Hugging Face yet. Import it first, in the model menu of the comparison or by its link in the bar at the top" if hub_reference(name) else
                          f"{name[:120]}: not a bundled model, and no config.json is there", other)
    try:
        from workloads.hf import load_config
        load_config(str(path))
    except Exception as error:
        raise Refused(f"This config.json cannot be read as a model: {str(error)[:300]}", other) from None
    return str(path.resolve())


# What the chip files state, and what vlsr.number_formats prices in its place.
OWN_FORMAT = {"weights": "int8", "activations": "int8", "cache": "bf16", "products": "int8"}


IN_THE_FILE = ("bf16", "int8")                # formats the chip file states by itself; the others need the cells and casts of vlsr.number_formats
_ROLE = {"weights": "weights", "activations": "activations", "cache": "kv_cache", "products": "compute"}


def _format(format: Mapping[str, Any]) -> Optional[Dict[str, str]]:
    """The formats, or None for the chip file's own."""
    if not isinstance(format, Mapping) or (unknown := sorted(set(format) - set(OWN_FORMAT))):
        raise Refused(f"format.{unknown[0] if isinstance(format, Mapping) else format}: a format is given for {', '.join(OWN_FORMAT)}")
    full = {**OWN_FORMAT, **{k: str(v).lower() for k, v in format.items() if v}}
    if full == OWN_FORMAT:
        return None
    try:
        _formats(full)
    except ValueError as error:
        raise Refused(f"{', '.join(f'{k} {v}' for k, v in full.items())}: {error}", [{"label": "INT8 weights, activations and products", "format": dict(OWN_FORMAT), "set": {}}]) from None
    return full


def _beside(format: Optional[Mapping[str, str]]) -> Optional[Dict[str, str]]:
    """The part of a format that the chip file cannot state."""
    return dict(format) if format and any(v not in IN_THE_FILE for v in format.values()) else None


def _formats(f: Mapping[str, str]):
    from vlsr.ir import FORMAT_BITS
    from vlsr.number_formats import BLOCK, Formats
    for role, name in f.items():
        if name not in FORMAT_BITS and name not in BLOCK:
            raise ValueError(f"{name} is not a format the engine has a width for ({role})")
    return Formats(weights=None if f["weights"] == "int8" else f["weights"], activations=None if f["activations"] == "int8" else f["activations"], kv_cache=None if f["cache"] == "bf16" else f["cache"],
                   compute=None if f["products"] == "int8" else f["products"])


def chip_file(state: Mapping[str, Any]) -> Dict[str, Any]:
    """The chip file of a checked state: the base file, and only what is changed."""
    spec, changes = base_file(state["chip"]), dict(state["set"])
    old = values(spec)
    changes = {k: v for k, v in changes.items() if v != old[k] and BY_ID[k]["kind"] != "gain"}
    a = spec["compute"]["arrays"]
    now = {**old, **changes}
    if set(changes) & set(_SPLIT):
        _divide(spec, now, changes)
    for id, path in (("array.load_rows", ("weight_load", "rows_per_cycle")), ("array.sums", ("sums_per_block",))):
        if id in changes:
            (a[path[0]] if len(path) == 2 else a)[path[-1]] = changes[id]
    if now["array.load_rows"] > now["array.rows"]:
        raise Refused(f"An array of {now['array.rows']} rows cannot load {now['array.load_rows']} rows a clock", [{"label": f"Load {now['array.rows']} rows a clock", "set": {"array.load_rows": min(32, now["array.rows"])}}])
    if "lanes.banks" in changes:
        spec["compute"]["vector"]["banks_per_array"] = changes["lanes.banks"]
    if "hbm.stacks" in changes:
        spec["memory"]["hbm"]["stacks"] = changes["hbm.stacks"]
    if "bus.clock" in changes:
        spec.setdefault("floorplan", {})["bus_clock_ratio"] = changes["bus.clock"]
    if "hbm.buffer" in changes:
        own = spec.get("accuracy")
        spec["accuracy"] = {**(own if isinstance(own, Mapping) else {"use": own or "corrected"}), "hbm_refresh_gap": "counted_512k" if changes["hbm.buffer"] == 512 else "counted"}
    if state.get("format") and not _beside(state["format"]):
        stated = {f"workload.precision.{_ROLE[k]}": v for k, v in state["format"].items() if v != OWN_FORMAT[k]}
        spec["overrides"] = {**(spec.get("overrides") or {}), **stated}
        changes["format"] = state["format"]
    if changes:
        spec["chip"] = "yours"
    return _circuits(spec, {k: v for k, v in changes.items() if k != "format" and BY_ID[k]["level"] == "circuit"})


def _divide(spec, now, changes) -> None:
    """Arrays and SRAM: an array reaches the ports of one region, so there is one region an array up to 8 (vlsr/array_design.py)."""
    a, o = spec["compute"]["arrays"], dict(spec.get("overrides") or {})
    a["count"] = now["array.count"]
    if "array.rows" in changes or "array.columns" in changes:
        a["shape"] = [now["array.rows"], now["array.columns"]]
    macros = int(round(now["local.size"] * 1024 / MACRO_KIB))
    regions = o.get("hardware.tiers.local.regions", 8) if "array.count" not in changes else min(8, now["array.count"])
    if now["local.ports"] > macros:
        need = next((c for c in BY_ID["local.size"]["choices"] if c * 1024 / MACRO_KIB >= now["local.ports"]), None)
        raise Refused(f"{now['local.ports']} sum ports need {now['local.ports']} macros of {MACRO_KIB} KiB with one port each, and {now['local.size']:g} MiB has {macros}",
                      [*([{"label": f"{need:g} MiB at the arrays", "set": {"local.size": need}}] if need else []), {"label": f"{macros} ports", "set": {"local.ports": macros}}])
    if now["local.ports"] < regions:
        raise Refused(f"{now['local.ports']} sum ports are fewer than the {regions} parts of the SRAM", [{"label": "256 ports", "set": {"local.ports": 256}}])
    macros = macros // regions * regions
    if regions != 8 or now["local.ports"] != 256 or "hardware.tiers.local.regions" in o:
        o["hardware.tiers.local.regions"], o["hardware.tiers.local.active_banks_per_region"] = regions, min(now["local.ports"] // regions, macros // regions)
    if macros != 512 or "hardware.tiers.local.size" in o:
        o["hardware.tiers.local.size"] = f"{macros * MACRO_KIB}KiB"
    if regions != 8:
        o["hardware.tiers.sram.regions"], o["hardware.tiers.sram.active_banks_per_region"] = regions, 512 // regions
    if now["shared.size"] != 16 or 4096 % regions or "hardware.tiers.sram.size" in o:
        o["hardware.tiers.sram.size"] = f"{int(now['shared.size'] * 256) // regions * regions * MACRO_KIB}KiB"
    if o:
        spec["overrides"] = o


def _circuits(spec: Dict[str, Any], changes: Mapping[str, float]) -> Dict[str, Any]:
    """The chip with circuits in it that are so many times ours: ``vlsr follow mac:bf16 --energy x0.7``."""
    if not changes:
        return spec
    from vlsr import circuit_answer
    from vlsr.ideas.circuits import swap
    have = _installed(spec)
    blocks = {key: block for key, block, _ in _CIRCUITS}
    given: Dict[str, Dict[str, str]] = {}
    for id, times in changes.items():
        key, what = id.split(".")
        given.setdefault(blocks[key], {})[_OPTION.get(what, what)] = times if what == "registers" else f"x{times:.17g}"
    for block, options in given.items():
        if block == "bus":
            from vlsr.ideas.circuits import _bus_as_it_is, compiled
            have = {**have, "bus": _bus_as_it_is(have["bus"], compiled(spec))}
        deep, own, about = options.pop("registers", None), have[block], dict(name="yours", source="assumed in the workbench")
        mine = circuit_answer.part(own, block, options, **about) if options else own.but("yours", source=about["source"], registers=deep)
        spec = swap(spec, block, mine if deep is None or not options else mine.but("yours", source=about["source"], registers=deep))
    return spec


_parts: Dict[str, Any] = {}


def _installed(spec: Mapping[str, Any]):
    """The blocks a chip has, kept by the fields they depend on: the cells by the array and its loader, the SRAM by its size and cut."""
    from vlsr.ideas.circuits import installed
    a, o = spec["compute"]["arrays"], spec.get("overrides") or {}
    key = json.dumps([*(spec.get(k) for k in ("base", "process", "clock", "accuracy", "floorplan", "circuits")), a.get("shape"), a.get("weight_load"), a.get("accumulator"),
                      o.get("hardware.tiers.local.size"), o.get("hardware.tiers.local.regions")], sort_keys=True)
    if key not in _parts:
        if len(_parts) > 200:
            _parts.clear()
        _parts[key] = installed(spec)
    return _parts[key]


# ---------------------------------------------------------------- one step, by the engine

def model_file(name: str) -> str:
    from pathlib import Path

    from vlsr.ui_engine import MODELS, repo_root
    listed = next((m["path"] for m in MODELS if m["id"] == name), None)
    path = Path(repo_root() / listed) if listed else _imported(name) or Path(name)
    return str(path / "config.json" if path.is_dir() else path)


def before(state: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(the state, the chip file) that a design is compared with, at the design's own piece of work: a design as it was kept, another chip, or the chip file it started from."""
    kept = state.get("compare")
    of = {**state, "compare": None, "base": None, "set": {}, "format": None, **(kept or {"chip": state.get("base") or state["chip"]})}
    return of, _made(of)


def request(state: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """What the engine needs to know, and nothing else: two states with the same request share one run."""
    return {"spec": {**spec, "chip": "yours"}, "model": state["model"], "phase": state["phase"], "batch": state["users"], "context": state["context"], "format": _beside(state.get("format"))}


def simulate(q: Mapping[str, Any]) -> Dict[str, Any]:
    """One step on one chip by ``vlsr.follow``, with what the table needs beside it. Runs in a process of its own: an evaluation swaps functions of the engine while it runs."""
    import contextlib

    from vlsr import follow, roofline
    from vlsr.stack.point import _geometry, _operations
    seen, inner = [], roofline._evaluate_one

    def watch(*a, **k):
        out = inner(*a, **k)
        seen.append(out[1])
        return out
    roofline._evaluate_one = watch
    scope: Any = contextlib.nullcontext()
    if q.get("format"):
        from vlsr import number_formats
        scope = number_formats.scope(_formats(q["format"]))
    try:
        with scope:
            found = follow._simulate(model_file(q["model"]), q["spec"], ENGINE_PHASE[q["phase"]], q["batch"], q["context"])
    finally:
        roofline._evaluate_one = inner
    ops, geometry = _operations(seen[-1])["by_name"], _geometry(seen[-1], {})
    return {"one": found["one"], "idle_w": found["idle_w"], "ops": [{k: o[k] for k in ("name", "count", "time_s", "energy_j", "bound_by", "terms_s")} for o in ops],
            "note": _short_of_memory(found["one"].get("memory")), "die": _drawn(geometry), "clock": _clock(q["spec"])}


def _short_of_memory(memory: Optional[Mapping[str, Any]]) -> Optional[str]:
    """``vlsr follow`` prices a training pass whether or not it fits; this says when it does not."""
    if not memory:
        return None
    needs = sum(memory["resident_bytes"].values()) + memory.get("reserved_bytes", 0)
    return None if needs <= memory["capacity_bytes"] else f"This pass needs {needs / 1e9:.0f} GB and the chip's HBM holds {memory['capacity_bytes'] / 1e9:.0f}. The times are as if it fitted"


def _drawn(g: Mapping[str, Any]) -> Dict[str, Any]:
    d = next(d for d in g["dies"] if d.get("role") in (None, "logic"))
    parts = [("Matrix arrays", g["mxu_mm2"]), ("Vector lanes", g["vpu_mm2"]), ("SRAM", d["sram_mm2"]), ("HBM controllers", d["controller_mm2"])]
    used = d["used_mm2"]
    rest = used - sum(v or 0 for _, v in parts) if used else 0
    return {"used_mm2": used, "of_mm2": d["area_mm2"], "parts": [{"name": n, "mm2": v} for n, v in (*parts, ("Bus, buffers and the rest", rest)) if v and v > 0.05]}


# ---------------------------------------------------------------- the table

# What each kind of operation is, in the order a layer has them. The first pattern that matches.
KINDS = (("experts", "Experts", r"^experts\.(gate_up|down)"), ("attention", "Attention", r"^attention|indexer_scores|^(qk|pv)$|^attn_softmax|^softmax"), ("recurrent", "Recurrent state", r"^state_fused|conv(1d|#d)|^ssm|mamba|kv_mem"),
         ("streams", "Residual streams", r"_hc\.(mix_down|mix_up|inject_w)"), ("dense", "Dense products", r"proj|lm_head|mlp\.|router|shared|down|gate_up"), ("rest", "Norms, sums and sampling", r""))
LIMITS = {"memory:local": "sum ports", "memory:sram": "shared SRAM", "compute:mxu": "arrays, passing tokens or loading", "compute:vpu": "vector lanes", "link:logic_controller_to_bank": "bus across the die", "memory:hbm": "HBM",
          "link:hbm_attachment": "wires to HBM", "logic_ingress:mxu": "array inputs", "logic_ingress:vpu": "lane inputs", "hbm_refresh": "HBM refresh", "memory_completion": "last bytes from memory",
          "tokens": "tokens through the array", "loader": "weight loader", "sum_ports": "sum ports", "bus": "bus across the die", "hbm": "HBM", "shared_sram": "shared SRAM", "wait": "sums not back yet",
          "lanes": "vector lanes"}


# What each limit is, in a line, for somebody who meets its name.
LIMIT_SAYS = {"sum ports": "Partial sums the SRAM at the arrays can read or write in a clock. Every column of an array needs its sum for every token.", "weight loader": "Rows of new weights an array takes in a clock.",
              "tokens through the array": "The array itself: one token enters a clock.", "bus across the die": "Wires that bring weights from the HBM controllers to the arrays.", "vector lanes": "Units that work element by element: norms, softmax, recurrent state.",
              "shared SRAM": "Memory on the die that every array and lane reaches.", "HBM": "Memory beside the die, where the weights are.", "sums not back yet": "A partial sum is needed again before it has been written.",
              "arrays, passing tokens or loading": "The arrays themselves.", "network": "Links between chips.", "the chips": "Each chip's own part of the step.", "BF16 multiply-add": "The slowest block, which sets the clock of the whole chip.",
              "HBM refresh": "HBM stops every 3.9 us to refresh its cells.", "array inputs": "Ports by which values enter the arrays.", "lane inputs": "Ports by which values enter the lanes."}


def limit_name(key: Optional[str]) -> Optional[str]:
    if not key:
        return None
    return LIMITS.get(key) or LIMITS.get(":".join(key.split(":")[:2])) or key.replace("_", " ").replace(":", " ")


def _kind(name: str) -> str:
    return next(id for id, _, pattern in KINDS if re.search(pattern, name))


def _merged(terms: Mapping[str, float]) -> Dict[str, float]:
    """Seconds by the name of the limit: two terms with one name are one limit, and the longer counts."""
    out: Dict[str, float] = {}
    for key, s in terms.items():
        if key != "memory_completion" and s:
            name = limit_name(key)
            out[name] = max(out.get(name, 0.0), s)
    return out


def _top(by: Mapping[str, float]) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    order = sorted(by.items(), key=lambda kv: -kv[1])
    if not order:
        return None, None, None
    second = order[1] if len(order) > 1 and order[1][1] > 0 else None
    return order[0][0], second[0] if second else None, order[0][1] / second[1] if second else None


def _waits(ops) -> Dict[str, float]:
    """Seconds of a step by what each operation waits for."""
    by: Dict[str, float] = {}
    for o in ops:
        name = limit_name(o["bound_by"])
        by[name] = by.get(name, 0.0) + o["time_s"]
    return by


def _without(ops, limit: str) -> float:
    """Seconds of a step in which one limit takes no time: every operation falls back to its next one."""
    out = 0.0
    for o in ops:
        terms = _merged(o["terms_s"])
        most = max(terms.values(), default=0.0)
        left = max((s for n, s in terms.items() if n != limit), default=0.0)
        out += o["time_s"] - (most - left if limit in terms and most > left else 0.0)
    return out


def most_worth(ops) -> Tuple[Optional[str], Optional[float]]:
    """The limit that is worth most to take away, and how many times as fast the step then is. It need not be the one waited for longest: behind that one the next may be close."""
    whole, names = sum(o["time_s"] for o in ops), {n for o in ops for n in _merged(o["terms_s"])}
    found = {n: whole / _without(ops, n) for n in names}
    best = max(found, key=found.get) if found else None
    return best, found.get(best)


def tile(spec: Mapping[str, Any], tokens: float, bus_bytes: Optional[float] = None) -> Dict[str, float]:
    """Clocks one array needs for a tile of weights that ``tokens`` pass: to pass them, to load its weights, to read and write a 4-byte sum for each column and token, and its share of the bus that
    brings the weights (``bus_bytes``: what the bus carries of them in a clock of the arrays, for the whole die). The terms of vlsr/estimate.py for one tile."""
    v, stated = values(spec), spec.get("overrides") or {}
    form = {role: stated.get(f"workload.precision.{role}", "int8") for role in ("weights", "compute")}
    columns = v["array.columns"] // (2 if form["compute"] == "bf16" else 1)                       # the BF16 mesh has half as many
    out = {"tokens": tokens, "loader": v["array.rows"] / v["array.load_rows"], "sum_ports": 8 * tokens * columns * v["array.count"] / (v["local.ports"] * PORT_BYTES)}
    if bus_bytes:
        out["bus"] = v["array.rows"] * columns * {"int8": 1, "bf16": 2}[form["weights"]] * v["array.count"] / bus_bytes
    return out


def _row(id, level, name, unit, better, before, after, kind, page, limits=(None, None, None, None), **more):
    if before is None or after is None or not before or not after:
        return None
    ratio = after / before if better == "higher" else before / after
    a, b, runner, distance = limits
    return {"id": id, "level": level, "name": name, "unit": unit, "better": better, "before": before, "after": after, "ratio": ratio, "limit_before": a, "limit_after": b, "runner_up": runner,
            "runner_up_ratio": distance, "kind": kind, "page": page, **more}


def _limits(a: Mapping[str, float], b: Mapping[str, float]):
    first, (second, runner, distance) = _top(a)[0], _top(b)
    return first, second, runner, distance


def _part(name: str) -> str:
    """The part of ``vlsr follow`` an operation belongs to. The estimate prices attention's two products apart, under names the engine does not have."""
    from vlsr.follow import part_of
    return "attention" if re.fullmatch(r"(attn_)?(qk|pv|softmax)", name) else part_of(name)


def gained(state: Mapping[str, Any], found: Mapping[str, Any]) -> Dict[str, Any]:
    """The step with the assumed gains in it, as ``vlsr.follow`` puts them: the same work in less time, so standing power is saved and nothing else."""
    out = {**found, "one": dict(found["one"]), "ops": [dict(o) for o in found["ops"]]}
    for part in GAINS:
        times = state["set"].get(f"faster.{part.replace(' ', '_')}", 1)
        mine = [o for o in out["ops"] if _part(o["name"]) == part]
        if times == 1 or not mine:
            continue
        one, busy, whole = out["one"], sum(o["time_s"] for o in mine), sum(o["time_s"] for o in out["ops"])
        saved = min(busy, one["step_s"] * busy / whole) * (1 - 1 / times)
        one["step_s"] -= saved
        if one.get("energy_j_per_step") is not None and one.get("static_w"):
            one["energy_j_per_step"] -= one["static_w"] * saved
        for o in mine:
            o["time_s"] /= times
            o["terms_s"] = {k: v / times for k, v in o["terms_s"].items()}
    return out


def table(state: Mapping[str, Any], before: Mapping[str, Any], after: Mapping[str, Any], base: Mapping[str, Any], spec: Mapping[str, Any], kind: str, from_: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The rows from the circuit to the rack, of a design and its baseline. ``before`` and ``after``: answers of ``simulate`` or of ``estimated``; ``base`` and ``spec``: their chip files."""
    from vlsr import follow
    from_ = from_ or {"set": {}}
    before, after = gained(from_, before), gained(state, after)
    rows = []
    pa, pb = (dict(map(tuple, x["clock"]["periods_ns"])) for x in (before, after))
    block = {"mac:int8": "INT8 multiply-add", "mac:bf16": "BF16 multiply-add", "lane": "vector lane", "bus": "bus across the die", "sram": "SRAM"}
    say = lambda p: {block.get(k, k): v for k, v in p.items()}
    rows.append(_row("circuit.clock", "circuit", "Clock of the chip", "ns", "lower", max(pa.values()), max(pb.values()), "estimate", "clock", _limits(say(pa), say(pb))))
    if state["phase"] in ("decode", "prefill"):
        many = state["users"] * (1 if state["phase"] == "decode" else state["context"])
        for id, name, of in (("dense", "Array tile, dense product", many), ("expert", "Array tile, one expert", _expert_tokens(state["model"], many))):
            if of:
                a, b = tile(base, of, before.get("bus_bytes")), tile(spec, of, after.get("bus_bytes"))
                named = [{limit_name(k): v for k, v in t.items()} for t in (a, b)]
                rows.append(_row(f"tile.{id}", "array", name, "clocks", "lower", max(a.values()), max(b.values()), "estimate", "array", _limits(*named), terms=b, terms_before=a, tokens=of))
    for id, name, _ in KINDS:
        a, b = ([o for o in x["ops"] if _kind(o["name"]) == id] for x in (before, after))
        if a and b:
            rows.append(_row(f"layer.{id}", "model", name, "ms", "lower", 1e3 * sum(o["time_s"] for o in a), 1e3 * sum(o["time_s"] for o in b), kind, "token", _limits(_waits(a), _waits(b))))
    one, two = before["one"], after["one"]
    waits, tokens = _limits(_waits(before["ops"]), _waits(after["ops"])), one["tokens_per_step"]
    rows.append(_row(f"step.{state['phase']}", "chip", STEPS[state["phase"]], "ms", "lower", 1e3 * one["step_s"], 1e3 * two["step_s"], kind, "token", waits))
    rows.append(_row("chip.tokens_per_s", "chip", "Speed of one chip", "tokens/s", "higher", tokens / one["step_s"], tokens / two["step_s"], kind, "token", waits))
    if one.get("energy_j_per_step") and two.get("energy_j_per_step"):
        rows.append(_row("chip.mj_busy", "chip", "Energy of a token, never idle", "mJ", "lower", 1e3 * one["energy_j_per_step"] / tokens, 1e3 * two["energy_j_per_step"] / tokens, kind, "account"))
        if before.get("idle_w") is not None and after.get("idle_w") is not None:
            period = max(one["step_s"], two["step_s"])
            rows.append(_row("chip.mj_same_traffic", "chip", "Energy of a token, same traffic on both", "mJ", "lower",
                             *(1e3 * (x["one"]["energy_j_per_step"] + x["idle_w"] * (period - x["one"]["step_s"])) / tokens for x in (before, after)), kind, "account"))
        rows.append(_row("chip.watts", "chip", "Power, never idle", "W", "lower", one["energy_j_per_step"] / one["step_s"], two["energy_j_per_step"] / two["step_s"], kind, "heat"))
    rows.append(_row("chip.mm2", "chip", "Silicon used", "mm2", "lower", before["die"]["used_mm2"], after["die"]["used_mm2"], "estimate", "die"))
    counts, skipped = sorted({8, 64, *([state["chips"]] if state["chips"] > 1 else [])}), []
    racks = [follow._rows(model_file(state["model"]), file, x, counts, [state["split"]], "nvl72", who["set"].get("faster.network", 1.0)) for x, file, who in ((before, base, from_), (after, spec, state))]
    for n in counts:
        a, b = (r[state["split"], n] for r in racks)
        if "skipped" in a or "skipped" in b:
            skipped.append({"chips": n, "why": a.get("skipped") or b.get("skipped")})
            continue
        parts = [{"the chips": r["compute_s"], "network": r["comm_s"], "stages that wait": r["bubble_s"]} for r in (a, b)]
        rows.append(_row(f"scale.{n}", "scale", f"{n} chips, {SPLITS[state['split']]}", "ms a step", "lower", 1e3 * a["step_s"], 1e3 * b["step_s"], "estimate", "parallel", _limits(*parts),
                         network_before=a["comm_s"] / a["step_s"], network_after=b["comm_s"] / b["step_s"], tokens_per_s_before=a["tokens_per_s"], tokens_per_s_after=b["tokens_per_s"]))
    rows = [r for r in rows if r]
    path = _path(rows, state["phase"])
    limit, gain = most_worth(after["ops"])
    return {"ok": True, "kind": kind, "note": after.get("note"), "die": after["die"], "die_before": before["die"], "rows": rows, "skipped": skipped, "split": state["split"], "split_note": state.get("split_note"),
            "next": {"limit": limit, "ratio": gain},
            "lost": (lost := [{"from": a["id"], "to": b["id"], "ratio": b["ratio"] / a["ratio"], "from_ratio": a["ratio"], "to_ratio": b["ratio"]} for a, b in zip(path, path[1:])]),
            "most_lost": min(lost, key=lambda x: x["ratio"], default=None), "cli": command(state)}


def _path(rows: Sequence[Mapping[str, Any]], phase: str) -> List[Mapping[str, Any]]:
    """The levels a gain passes on its way up: the tile that gained most, the kind of layer that gained most, the step, 8 and 64 chips. Empty where nothing was gained: a change for the worse has no gain to lose."""
    by = {r["id"]: r for r in rows}
    most = lambda level: max((r for i, r in by.items() if i.startswith(level) and r["ratio"] > 1.0005), key=lambda r: r["ratio"], default=None)
    step = by[f"step.{phase}"]
    if step["ratio"] <= 1.0005 and not (most("tile.") or most("layer.")):
        return []
    if step["ratio"] < 0.9995:
        return []
    return [r for r in (most("tile."), most("layer."), step, by.get("scale.8"), by.get("scale.64")) if r]


STEPS = {"decode": "One new token for each user", "prefill": "Reading the prompts", "forward": "Forward pass", "backward": "Backward pass", "training": "Training step: forward, backward, optimizer"}


@lru_cache(maxsize=64)
def _routed(model: str) -> Optional[Tuple[int, int]]:
    """(experts a token uses, experts) of a model that has them."""
    from pathlib import Path
    c = json.loads(Path(model_file(model)).read_text())
    c = {**c, **(c.get("text_config") or {})}
    used, all = c.get("num_experts_per_tok"), c.get("num_experts") or c.get("n_routed_experts") or c.get("num_local_experts")
    return (int(used), int(all)) if used and all else None


def own_split(model: str) -> str:
    """How a model is split where nobody chose: experts dealt out where it has them, else every matrix cut."""
    return "ep" if _routed(model) else "tp"


def _expert_tokens(model: str, many: int) -> Optional[float]:
    """Tokens that pass one expert that is used at all: ``many`` tokens, each with its experts, over the experts at least one of them chose, were the choice even."""
    if not (routed := _routed(model)):
        return None
    used, all = routed
    return many * used / (all * -math.expm1(many * math.log1p(-used / all))) if used < all else float(many)


def command(state: Mapping[str, Any]) -> str:
    """The commands that give the same numbers. chip.yaml is what GET /api/workbench/chipfile returns."""
    chip = "chip.yaml" if state["set"] or state.get("format") else state["chip"]
    if _beside(state.get("format")):
        return f"python -m vlsr.workbench '{json.dumps({k: state[k] for k in ('chip', 'model', 'users', 'context', 'phase', 'format', 'set')})}'"
    gains = {k: v for k, v in state["set"].items() if BY_ID[k]["kind"] == "gain" and v != 1}
    chip = "chip.yaml" if set(state["set"]) - set(gains) or state.get("format") else state["chip"]
    if len(gains) == 1:
        (id, times), = gains.items()
        part = next((p for p in GAINS if f"faster.{p.replace(' ', '_')}" == id), "network")
        return (f"vlsr follow '{part}' --faster {times:g}x --model {state['model']} --chip {chip} --phase {PHASES[state['phase']]} --batch {state['users']} --context {state['context']} --chips 8,64 --split {state['split']}")
    if state["phase"] == "decode":
        one = f"vlsr run {state['model']} {chip} --batch {state['users']} --context {state['context']} --exact"
    else:
        one = f"vlsr roofline {state['model']} {chip} --phase {ENGINE_PHASE[state['phase']]} --batch {state['users']} --context {state['context']}"
    return one


# ---------------------------------------------------------------- the estimate

_periods: Dict[str, Any] = {}


def _clock(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The blocks that must work in one clock, kept by the fields of the chip file they depend on: compiling them again takes seconds."""
    from vlsr.ideas.circuits import clock
    key = json.dumps([spec.get(k) for k in ("process", "clock", "accuracy", "circuits", "floorplan", "base")], sort_keys=True)
    if key not in _periods:
        found = clock(spec)
        if len(_periods) > 400:
            _periods.clear()
        _periods[key] = {"corner": found.corner, "periods_ns": [list(p) for p in found.periods_ns]}
    return _periods[key]


PARTS = {"arrays": "Matrix arrays", "vector_lanes": "Vector lanes", "local_sram": "SRAM at the arrays", "shared_sram": "Shared SRAM", "sram": "SRAM", "hbm_controllers": "HBM controllers", "other_logic": "Bus and the rest",
         "arrays_and_lanes": "Arrays and lanes", "phy_landing": "HBM landing"}


def _die(found: Mapping[str, Any]) -> Dict[str, Any]:
    return {"used_mm2": found["used_mm2"], "of_mm2": found["of_mm2"], "parts": [{"name": PARTS.get(k, k), "mm2": v} for k, v in found["parts"].items()]}


def _silicon(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """The die of a chip file by the engine's own area rules. ``vlsr.estimate.DieTooSmall`` where it does not fit."""
    from vlsr import estimate
    return _die(estimate._hardware(dict(spec))["die"])


def estimated(q: Mapping[str, Any]) -> Dict[str, Any]:
    """The answer of ``simulate`` by the spreadsheet, vlsr/estimate.py: one slowest term an operation, no search, no overlap."""
    from vlsr import estimate
    if q.get("format"):
        raise estimate.UnreadKnob("format", "the estimate has no cells of this number format; run the engine")
    if q["phase"] == "training":
        raise estimate.UnreadKnob("phase", "the estimate has a forward and a backward pass, and no optimizer; run the engine")
    e = estimate.estimate(q["spec"], model_file(q["model"]), ENGINE_PHASE[q["phase"]], q["batch"], q["context"])
    if e["memory"]["weights_and_state_gb"] > 1.5 * e["memory"]["has_gb"]:           # a little over: the engine decides, which may keep lookup tables in host memory
        raise ValueError(f"The model needs {e['memory']['weights_and_state_gb']:.0f} GB and the chip's HBM holds {e['memory']['has_gb']:.0f}")
    note = None if e["memory"]["fits"] else f"By the estimate's count the model needs {e['memory']['weights_and_state_gb']:.0f} GB and the chip's HBM holds {e['memory']['has_gb']:.0f}. The times are as if it fitted; the engine decides"
    return {"note": note, "bus_bytes": estimate._hardware(dict(q["spec"]))["cells"]["bus"], "die": _die(e["die"]), "clock": _clock(q["spec"]), "one": {"chip": "yours", "feasible": True, "infeasible": None, "phase": ENGINE_PHASE[q["phase"]], "step_s": e["step_s"], "tokens_per_step": e["tokens"],
                                                                     "energy_j_per_step": e["energy_j"], "static_w": e["standing_w"], "power_w": e["energy_j"] / e["step_s"], "activation_format": "int8",
                                                                     "training": None, "memory": None},
            "idle_w": e["standing_w"], "ops": [{"name": o["name"], "count": o["count"], "time_s": o["time_s"], "energy_j": o["energy_j"], "bound_by": o["limit"], "terms_s": o["terms"]} for o in e["ops"]]}


# ---------------------------------------------------------------- refusals

def _needs(error: BaseException) -> Optional[Tuple[float, float]]:
    from vlsr.estimate import DieTooSmall, _too_small
    if not isinstance(error, DieTooSmall):
        error = _too_small(error)
    return (error.used_mm2, error.of_mm2) if isinstance(error, DieTooSmall) else None


def _fits(state: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The die of a state, or None where it does not fit or cannot be built."""
    try:
        s = read({k: v for k, v in state.items()})
        return _silicon(request(s, chip_file(s))["spec"])
    except ValueError:
        return None


# What can be given up for area, and by how much, smallest first.
_LESS = ("shared.size", "local.size", "hbm.buffer", "lanes.banks", "array.count", "array.load_rows")


def explained(state: Mapping[str, Any], error: BaseException) -> Refused:
    """The engine's refusal of a design in words, with changes that were tried and fit."""
    if isinstance(error, Refused):
        return error
    needs, text, fix = _needs(error), re.sub(r"\s+", " ", str(error)).strip(), []
    if needs is None:
        return _too_much(state, text)
    now = {**values(base_file(state["chip"])), **state["set"]}
    for id in _LESS:
        for to in _smaller(id, now[id]):
            if die := _fits({**state, "set": {**state["set"], id: to}}):
                fix.append({"label": f"{BY_ID[id]['name']} {to:g} in place of {now[id]:g}: {die['used_mm2']:.0f} mm2", "set": {id: to}})
                break
        if len(fix) == 3:
            break
    return Refused(f"This design needs {needs[0]:.0f} mm2 and the die has {needs[1]:.0f}", [*fix, *_undone(state)])


def _undone(state: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Each change taken back alone, where that is enough; else all of them."""
    back = [{"label": f"{BY_ID[k]['name']} as it was", "set": {k: None}} for k in reversed(list(state["set"])) if _fits({**state, "set": {i: v for i, v in state["set"].items() if i != k}})]
    return back or ([{"label": "Every knob as it was", "set": dict.fromkeys(state["set"])}] if state["set"] else [])


def _too_much(state: Mapping[str, Any], text: str) -> Refused:
    """A model that does not fit in HBM, and what does: each was looked up in the estimate's list of tensors."""
    from vlsr import estimate
    if not re.search(r"fits in no\s+memory level|does not fit|HBM holds|each chip needs|capacity", text, re.I):
        if (most := re.search(r"supports (\d+)", text)) and int(most[1]) < state["context"]:
            return Refused(f"This model takes at most {int(most[1]):,} tokens of context, not {state['context']:,}", [{"label": f"{int(most[1]):,} tokens", "context": int(most[1]), "set": {}}])
        return Refused(text[:600], _undone(state))
    what = "user" if state["phase"] in ("decode", "prefill") else "sequence"
    fix, stacks = [], {**values(base_file(state["chip"])), **state["set"]}["hbm.stacks"]
    tries = [*({"label": f"{n} HBM4 stacks", "set": {"hbm.stacks": n}} for n in range(stacks + 1, 5)), *({"label": f"{n} {what}{'s' * (n > 1)}", "users": n, "set": {}} for n in (64, 16, 4, 1) if n < state["users"]),
             *({"label": f"{n:,} tokens of context", "context": n, "set": {}} for n in (16384, 4096, 1024) if n < state["context"]), *([{"label": "A smaller model: Qwen3-8B", "model": "qwen3_8b", "set": {}}] if state["model"] != "qwen3_8b" else [])]
    for t in tries:
        tried = {**state, **{k: v for k, v in t.items() if k not in ("label", "set")}, "set": {**state["set"], **t["set"]}}
        try:
            s = read(tried)
            q = request(s, chip_file(s))
            if estimate.estimate(q["spec"], model_file(q["model"]), ENGINE_PHASE[q["phase"]] if q["phase"] != "training" else "train_bwd", q["batch"], q["context"])["memory"]["fits"]:
                fix.append(t)
        except (ValueError, KeyError):
            continue
        if len(fix) == 3:
            break
    return Refused(text[:600], fix or _undone(state))


def _made(state: Mapping[str, Any]) -> Dict[str, Any]:
    """The chip file; a circuit is read off a compiled chip, so one that does not fit is refused here already."""
    try:
        return chip_file(state)
    except Refused:
        raise
    except ValueError as error:
        raise explained(state, error) from error


def _smaller(id: str, value: Any) -> List[Any]:
    k = BY_ID[id]
    if k["kind"] == "choice":
        return sorted((c for c in k["choices"] if not isinstance(c, str) and c < value), reverse=True)
    return [v for v in range(int(value) - k["step"], k["min"] - 1, -k["step"])]


# ---------------------------------------------------------------- both sides, and what else the pages ask

def estimate(state: Mapping[str, Any]) -> Dict[str, Any]:
    """The table by the spreadsheet, or why this design cannot be. Runs in a process of its own: compiling a chip swaps functions of the engine."""
    from vlsr.estimate import UnreadKnob
    try:
        s = read(state)
        (of, base), spec = before(s), _made(s)
        try:
            a, b = estimated(request(of, base)), estimated(request(s, spec))
        except UnreadKnob as error:                       # not a design that cannot be: one the spreadsheet has no column for
            return {"ok": False, "reason": str(error), "fix": [], "engine_can": True}
        except (ValueError, KeyError) as error:
            raise explained(s, error) from error
        return table(s, a, b, base, spec, "estimate", of)
    except Refused as why:
        return {"ok": False, "reason": why.reason, "fix": _that_work(state, why.fix)}


def named(q: Mapping[str, Any], found: Mapping[str, Any]) -> Dict[str, Any]:
    """The engine's answer with the matrix arrays' own time under the term of the tile that sets it: passing tokens, loading weights, or waiting for a sum. The engine says which operations wait
    for the arrays; which of the array's three clocks is longest follows from the tile, and the estimate has every tile."""
    from vlsr import estimate
    try:
        found = {**found, "bus_bytes": estimate._hardware(dict(q["spec"]))["cells"]["bus"]}
    except ValueError:
        pass                                                  # a chip the estimate cannot read: the tile is shown without its bus
    if q["phase"] == "training":
        return dict(found)
    try:
        tiles = {_plain(o["name"]): o["tile"] for o in estimate.estimate(q["spec"], model_file(q["model"]), ENGINE_PHASE[q["phase"]], q["batch"], q["context"])["ops"] if o["tile"]}
    except (ValueError, KeyError):
        return dict(found)
    ops = []
    for o in found["ops"]:
        t = tiles.get(_plain(o["name"]))
        if t is None and o["name"].startswith("attention"):
            t = tiles.get("qk")
        if t and "compute:mxu" in o["terms_s"]:
            term = max(("tokens", t["M"]), ("loader", t["loader"]), ("wait", t["wait"]), key=lambda kv: kv[1])[0]
            o = {**o, "terms_s": {term if k == "compute:mxu" else k: v for k, v in o["terms_s"].items()}, "bound_by": term if o["bound_by"].startswith("compute:mxu") else o["bound_by"]}
        ops.append(o)
    return {**found, "ops": ops}


def _plain(name: str) -> str:
    """One name for an operation on both sides: the engine prices some neighbours as one kernel."""
    return re.sub(r"\.(gemm_epilogue|square_sum|bf16_product_[#\d]+|norm)$", "", re.sub(r"\d+", "#", name))


def _that_work(state: Mapping[str, Any], fixes: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The offered changes that make a design the die has room for, each tried; one that needs room as well is offered with less shared SRAM."""
    out = []
    for f in fixes:
        for also in ({}, {"shared.size": 8}, {"shared.size": 4}):
            if set(also) & set(f.get("set") or {}):
                continue
            tried = {**state, **{k: v for k, v in f.items() if k not in ("label", "set")}, "set": {**(state.get("set") or {}), **also, **(f.get("set") or {})}}
            tried["set"] = {k: v for k, v in tried["set"].items() if v is not None}
            if _fits(tried):
                out.append({**f, "set": {**(f.get("set") or {}), **also}, "label": f["label"] + (f" and {also['shared.size']} MiB of shared SRAM" if also else "")})
                break
    return out


def _step_up(k: Mapping[str, Any], value: Any) -> Optional[Any]:
    """One sensible step of a knob: a circuit 30% better, the next choice, twice the number."""
    if k["kind"] == "factor":
        return 0.7
    if k["kind"] == "choice":
        numbers = [c for c in k["choices"] if not isinstance(c, str)]
        return next((c for c in numbers if not isinstance(value, str) and c > value), None)
    return min(k["max"], value * 2 if value >= 4 else value + k["step"]) if value < k["max"] else None


def order(state: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every knob moved one step from this design, and how much faster and leaner the step gets by the estimate. A step that does not fit the die says so."""
    from vlsr import estimate
    s = read(state)

    def cost(of):
        q = request(of, chip_file(of))
        e = estimate.estimate(q["spec"], model_file(q["model"]), ENGINE_PHASE[q["phase"]], q["batch"], q["context"])
        return e["step_s"], e["energy_j"]
    if s["phase"] == "training" or _beside(s.get("format")):
        raise Refused("The order of the knobs comes from the estimate, which has no optimizer step and no number format but INT8 and BF16")
    here, now, out = cost(s), {**values(base_file(s["chip"])), **s["set"]}, []
    for k in KNOBS:
        if k["kind"] == "gain" or k["id"].endswith(".registers"):         # assumed, or worth nothing by itself
            continue
        to = _step_up(k, now[k["id"]])
        if to is None:
            continue
        try:
            there = cost({**s, "set": {**s["set"], k["id"]: to}})
            out.append({"knob": k["id"], "to": to, "ratio": here[0] / there[0], "energy_ratio": here[1] / there[1]})
        except (ValueError, KeyError) as error:
            out.append({"knob": k["id"], "to": to, "ratio": None, "why": explained_short(error)})
    return sorted(out, key=lambda r: (-abs(math.log(r["ratio"])), -abs(math.log(r["energy_ratio"]))) if r["ratio"] else (1.0, 0.0))


def explained_short(error: BaseException) -> str:
    needs = _needs(error)
    return f"needs {needs[0]:.0f} mm2 of {needs[1]:.0f}" if needs else re.sub(r"\s+", " ", str(error))[:160]


def knobs(chip: str = DEFAULT["chip"], model: str = DEFAULT["model"]) -> Dict[str, Any]:
    from vlsr.ui_engine import CHIP_SPECS, MODELS
    from vlsr import estimate
    model = _model(model)
    have = values(base_file(chip))
    share: Dict[str, float] = {}
    for o in estimate.estimate(base_file(DEFAULT["chip"]), model_file(model), "decode", 1, 64)["ops"]:
        share[_part(o["name"])] = share.get(_part(o["name"]), 0.0) + o["time_s"]
    parts = {p for p, t in share.items() if t > 0.002 * sum(share.values())}
    shown = [k for k in KNOBS if not k["id"].startswith("faster.") or k["id"] == "faster.network" or k["path"].split("'")[1] in parts]         # a part this model does not have is no knob
    formats = [{"id": f, "name": n} for f, n in (("int8", "INT8"), ("bf16", "BF16"), ("int4", "INT4"), ("nvfp4", "NVFP4"), ("mxfp4", "MXFP4"), ("mxfp8", "MXFP8"), ("fp8_e4m3", "FP8"))]
    of_state = {
        "model": [dict(id=f"format.{r}", name=n, unit="format", kind="choice", choices=[f["id"] for f in formats if r in ("weights", "activations", "products") or f["id"] in ("bf16", "int8")], value=OWN_FORMAT[r], help=h,
                       path=f"overrides.workload.precision.{_ROLE[r]}", state=f"format.{r}")
                  for r, n, h in (("weights", "Weights are stored in", "Bits a weight takes in HBM and on the bus. BF16 and INT8 have an estimate; the others the engine alone."), ("activations", "Values between operations", "Bits of what passes from one operation to the next."),
                                  ("cache", "Keys and values", "Bits of the cache that attention reads."), ("products", "Products are made in", "The cells that multiply. BF16 has half as many as INT8."))],
        "work": [dict(id="users", name="Users at once", unit="sequences", kind="number", min=1, max=256, step=1, value=DEFAULT["users"], help="Tokens that share one load of the weights.", path="--batch", state="users"),
                 dict(id="context", name="Tokens of context", unit="tokens", kind="number", min=64, max=131072, step=64, value=DEFAULT["context"], help="How far attention looks back.", path="--context", state="context"),
                 dict(id="phase", name="Step", unit="", kind="choice", choices=list(PHASES), value=DEFAULT["phase"], help="What the chip does: a new token for each user, reading prompts, or a part of training.", path="--phase", state="phase")],
        "scale": [dict(id="chips", name="Chips", unit="chips", kind="number", min=1, max=4096, step=1, value=DEFAULT["chips"], help="Chips that share the model, besides the 8 and 64 always shown.", path="vlsr rack --gpus", state="chips"),
                  dict(id="split", name="How the model is split", unit="", kind="choice", choices=list(SPLITS), value=own_split(model), help="What each chip holds: a part of every matrix, a copy, some layers, or some experts.", path="vlsr rack --strategy", state="split")]}
    return {"can": ["compare", "order", "stack", "chipfile", "format", "config", "faster", "verilog"], "formats": formats, "levels": [{"id": id, "name": name, "knobs": [*of_state.get(id, []), *({**{k: v for k, v in knob.items() if k != "level"}, "value": have[knob["id"]], **({"kind": "factor", "assumed": True} if knob["kind"] == "gain" else {})} for knob in shown if knob["level"] == id)]} for id, name in LEVELS],
            "chips": [{"id": c["spec"], "name": c["name"], "facts": c.get("facts"), "proposal": c.get("proposal")} for c in CHIP_SPECS if c["spec"] in names()],
            "models": [{"id": m["id"], "name": m["name"]} for m in MODELS], "phases": [{"id": k, "name": v} for k, v in STEPS.items()], "splits": [{"id": k, "name": v} for k, v in SPLITS.items()], "default": DEFAULT}


# ---------------------------------------------------------------- the whole stack for one chip and one model

_ORDERS: Dict[str, List[Dict[str, Any]]] = {}


def kept_order(state: Mapping[str, Any]) -> List[Dict[str, Any]]:
    key = json.dumps(state, sort_keys=True, default=str)
    if key not in _ORDERS:
        if len(_ORDERS) > 60:
            _ORDERS.clear()
        _ORDERS[key] = order(state)
    return _ORDERS[key]


def _n(name, value, unit, kind):
    return {"name": name, "value": value, "unit": unit, "kind": kind}


def _g(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def stack(state: Mapping[str, Any], found: Optional[Mapping[str, Any]] = None, passes: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The Overview: every level of one design at one piece of work, in physical order. ``found``: an answer of ``simulate`` for the engine's numbers; without it the estimate's. ``passes``: the same for the other
    kinds of step, {phase: answer}, as far as they are there. Every row says which of the two it is."""
    from vlsr.estimate import UnreadKnob
    try:
        s = read(state)
        spec = _made(s)
        try:
            kind, here = ("simulation", found) if found else ("estimate", estimated(request(s, spec)))
        except UnreadKnob as error:
            return {"ok": False, "reason": str(error), "fix": [], "engine_can": True}
        except (ValueError, KeyError) as error:
            raise explained(s, error) from error
    except Refused as why:
        return {"ok": False, "reason": why.reason, "fix": why.fix}
    told = table(s, here, here, spec, spec, kind, s)
    here = gained(s, here)
    rows, v, by = [], values(spec), {r["id"]: r for r in told["rows"]}
    parts, period = _installed(spec), by["circuit.clock"]["after"]

    def add(level, name, what, numbers, time_ms, limit, equation, page, **more):
        said = {n["kind"] for n in numbers if n["value"] is not None and n["kind"] != "design"}
        rows.append({"kind": next((k for k in ("simulation", "estimate", "layout") if k in said), None), "level": level, "name": name, "what": what, "numbers": [n for n in numbers if n["value"] is not None], "time_ms": time_ms, "limit": limit, "limit_says": LIMIT_SAYS.get(limit), "equation": equation, "page": page, **more})
    slow = dict(map(tuple, here["clock"]["periods_ns"]))
    for block, name, what in (("mac:int8", "INT8 multiply-add", "One cell of an array: multiplies a weight by a value and adds it to the sum that passes."), ("mac:bf16", "BF16 multiply-add", "The same in floating point, for attention.")):
        p = parts.get(block)
        if p:
            add("circuit", name, what, [_n("energy", p["energy_pj"], "pJ", "layout"), _n("area", p["area_um2"], "um2", "layout"), _n("shortest clock, slow corner", slow.get(block), "ns", "estimate")], (slow.get(block) or 0) * 1e-6 or None, None,
                f"slow corner: {_g(slow[block])} ns" if block in slow else None, "mac")
    bus = parts.get("bus")
    if bus:
        add("circuit", "Wire across the die", "Brings weights from the HBM controllers to the arrays.", [_n("length", (spec.get("floorplan") or {}).get("controller_length_mm"), "mm", "estimate"), _n("clock", slow.get("bus"), "ns", "estimate")],
            (slow.get("bus") or 0) * 1e-6 or None, None, None, "wire")
    sram = parts.get("sram")
    if sram and not isinstance(sram["energy_pj"], Mapping):
        add("circuit", "SRAM", "Holds sums beside the arrays, 4 KiB to a macro with one port.", [_n("energy to read a bit", sram["energy_pj"], "pJ", "estimate"), _n("at the arrays", v["local.size"], "MiB", "design"), _n("shared", v["shared.size"], "MiB", "design")], None, None, None, "mem")
    c = by["circuit.clock"]
    add("circuit", "Clock", "The slowest block sets it for the whole chip.", [_n("period", period, "ns", "estimate"), _n("rate", 1e3 / period, "MHz", "estimate")], period * 1e-6, c["limit_after"], "max(" + ", ".join(f"{k} {_g(x)}" for k, x in slow.items()) + f") = {_g(period)} ns", "clock")
    for id, what in (("tile.dense", "One array multiplies a block of weights by every token."), ("tile.expert", "The same for an expert, which few tokens pass, so loading its weights takes longest.")):
        if r := by.get(id):
            t, m = r["terms"], r["tokens"]
            bus = f", bus {_g(v['array.rows'] * v['array.columns'])} B of weights / {_g(here['bus_bytes'] / v['array.count'])} B = {_g(t['bus'])}" if "bus" in t and not s.get("format") else f", bus {_g(t['bus'])}" if "bus" in t else ""
            add("array", r["name"], what, [_n("clocks", r["after"], "clocks", "estimate"), _n("time", r["after"] * period, "ns", "estimate"), _n("tokens through it", m, "tokens", "estimate")], r["after"] * period * 1e-6, r["limit_after"],
                f"max(tokens {_g(t['tokens'])}, load {v['array.rows']} / {v['array.load_rows']} = {_g(t['loader'])}, sums 8 x {_g(m)} x {v['array.columns']} / {_g(v['local.ports'] * PORT_BYTES / v['array.count'])} B = {_g(t['sum_ports'])}{bus}) = {_g(r['after'])} clocks" if not s.get("format") else
                "max(" + ", ".join(f"{limit_name(k)} {_g(x)}" for k, x in t.items()) + f") = {_g(r['after'])} clocks", "array")
    d = told["die"]
    add("die", "Die", "What the silicon is spent on.", [*(_n(p["name"], p["mm2"], "mm2", "estimate") for p in d["parts"]), _n("used", d["used_mm2"], "mm2", "estimate"), _n("die", d["of_mm2"], "mm2", "design")], None, None,
        " + ".join(f"{p['name']} {_g(p['mm2'])}" for p in d["parts"]) + f" = {_g(d['used_mm2'])} of {_g(d['of_mm2'])} mm2", "die")
    whole = sum(o["time_s"] for o in here["ops"])
    layers = [r for r in told["rows"] if r["id"].startswith("layer.")]
    worst = max(layers, key=lambda r: r["after"])
    for r in layers:
        waits = _waits([o for o in here["ops"] if _kind(o["name"]) == r["id"][6:]])
        add("model", r["name"], KIND_SAYS[r["id"][6:]], [_n("time", r["after"], "ms", kind), _n("share of the step", 100 * r["after"] / (1e3 * whole), "%", kind)], r["after"], r["limit_after"],
            " + ".join(f"{k} {_g(1e3 * x)}" for k, x in sorted(waits.items(), key=lambda kv: -kv[1])[:4]) + f" = {_g(r['after'])} ms, by what each operation waits for", "token", limits_token=r is worst)
    for phase in OTHERS:
        users = _users(s, phase)
        name = f"{STEPS[phase]}, {users} {'user' if users == 1 else 'users'}" if phase == "decode" else f"{STEPS[phase]}, {users} x {s['context']:,} tokens"
        if phase == s["phase"]:
            r = by[f"step.{phase}"]
            add("step", name, "The operations one after another.", [_n("time", r["after"], "ms", kind), _n("speed", by["chip.tokens_per_s"]["after"], "tokens/s", kind), _n("energy of a token", (by.get("chip.mj_busy") or {}).get("after"), "mJ", kind)], r["after"],
                r["limit_after"], " + ".join(f"{x['name']} {_g(x['after'])}" for x in layers) + f" = {_g(1e3 * whole)} ms", "token", chosen=True)
            continue
        e = (passes or {}).get(phase)
        by_engine = bool(e and e.get("ok", True) and "one" in e)
        try:
            if e and not by_engine:
                raise ValueError(str(e.get("reason")))
            e = gained(s, named(request({**s, "phase": phase, "users": users}, spec), e) if by_engine else estimated(request({**s, "phase": phase, "users": users}, spec)))
        except (ValueError, KeyError) as error:
            add("step", name, "The operations one after another.", [], None, None, None, "token", refused=str(error)[:200])
            continue
        n, t, how = e["one"]["tokens_per_step"], e["one"]["step_s"], "simulation" if by_engine else "estimate"
        joules = e["one"].get("energy_j_per_step")
        add("step", name, "The operations one after another.", [_n("time", 1e3 * t, "ms", how), _n("speed", n / t, "tokens/s", how), _n("energy of a token", 1e3 * joules / n if joules else None, "mJ", how)], 1e3 * t,
            _top(_waits(e["ops"]))[0], None, "token", note=e.get("note"))
    for r in told["rows"]:
        if r["level"] == "scale":
            add("scale", r["name"], "Chips side by side. What crosses the network is added to each step.", [_n("time", r["after"], "ms", "estimate"), _n("network", 100 * r["network_after"], "%", "estimate"), _n("speed", r["tokens_per_s_after"], "tokens/s", "estimate")], r["after"], r["limit_after"],
                f"{_g(r['after'] * (1 - r['network_after']))} ms on the chips + {_g(r['after'] * r['network_after'])} ms on the network", "parallel")
    for x in told["skipped"]:
        add("scale", f"{x['chips']} chips, {SPLITS[s['split']]}", "Chips side by side.", [], None, None, None, "parallel", refused=str(x["why"])[:200])
    return {"ok": True, "kind": kind, "rows": rows, "note": here.get("note"), "split_note": s.get("split_note"), "sentence": _sentence(here["ops"], worst), "helps": helps(s) if json.dumps(s, sort_keys=True, default=str) in _ORDERS else None, "cli": command(s)}


OTHERS = ("decode", "prefill", "forward", "backward")


def _users(state: Mapping[str, Any], phase: str) -> int:
    """Generating at the design's own number of users; a prompt and a training pass one sequence at a time, unless that is the step in question."""
    return state["users"] if phase in ("decode", state["phase"]) else 1


KIND_SAYS = {"experts": "The weights of the experts that this step's tokens chose, read from HBM each time.", "attention": "Keys and values of the tokens before, against the new ones.", "recurrent": "A state for each layer, updated with every token.",
             "streams": "Mixes the parallel residual streams before and after each layer.", "dense": "Weights that every token passes: projections, router, output head.", "rest": "Element by element, on the vector lanes."}


def _sentence(ops, worst: Mapping[str, Any]) -> str:
    """Where the time goes, all of it from one set of operations. No gain is promised: a planner that has more of one thing plans again, so what a wait is worth is known when it is run."""
    whole, waits = sum(o["time_s"] for o in ops), sorted(_waits(ops).items(), key=lambda kv: -kv[1])
    share = lambda t: f"{100 * t / whole:.0f}%"
    the = lambda name: name if name.startswith(("HBM", "tokens", "sums", "last")) else f"the {name}"
    also = f" and for {the(waits[1][0])} in {share(waits[1][1])}" if len(waits) > 1 and waits[1][1] > 0.05 * whole else ""
    return f"{worst['name']} take {share(worst['after'] / 1e3)} of the step. The step waits for {the(waits[0][0])} in {share(waits[0][1])} of its time{also}."


def best_step(state: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The knob that helps most when moved one step, chosen by the estimate. Circuits are left out: a better one has to be made first."""
    s = read(state)
    return next(({"knob": o["knob"], "to": o["to"]} for o in kept_order(s) if o["ratio"] and o["ratio"] > 1.005 and BY_ID[o["knob"]]["kind"] != "factor"), None)


def helps(state: Mapping[str, Any], times: Optional[float] = None) -> Optional[str]:
    """That step in words. ``times``: what the engine makes of it; the estimate only chose it, and its own number is not said beside the engine's."""
    s, best = read(state), best_step(state)
    if not best:
        return None
    k, now = BY_ID[best["knob"]], {**values(base_file(s["chip"])), **s["set"]}[best["knob"]]
    name = k["name"] if k["name"].startswith("HBM") else k["name"][0].lower() + k["name"][1:]
    said = f"Of one step up in each setting that fits the die, {name} from {now:g} to {best['to']:g} helps most"
    return f"{said}: {times:.2f} times as fast." if times else f"{said}."


# ---------------------------------------------------------------- the server's side

def warm() -> None:
    """The slow work of a first estimate, done before somebody asks."""
    from vlsr import estimate as sheet
    stack({})
    sheet.warm(model_file(DEFAULT["model"]))


class Bench:
    """The estimate in one process that stays warm, and the engine's runs in processes of their own (vlsr.stack.Runner): a newer request of the same viewer stops the older one.
    A baseline is run once, whoever asks, and is never stopped."""

    def __init__(self, runner):
        self.runner, self.lock, self.shared, self._pools = runner, threading.Lock(), {}, {}

    def pool(self, name: str = "estimate"):
        """``estimate`` answers what somebody waits for; ``order``, which takes a second or two, stays out of its way."""
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with self.lock:
            if name not in self._pools or getattr(self._pools[name], "_broken", False):
                self._pools[name] = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
            return self._pools[name]

    def warm(self) -> None:
        self.pool().submit(warm)
        self.pool("order").submit(helps, {})

    def stop(self) -> None:
        for pool in self._pools.values():
            for p in list((getattr(pool, "_processes", None) or {}).values()):
                p.kill()
            pool.shutdown(wait=False, cancel_futures=True)

    def ask(self, what, *args) -> Any:
        return self.pool().submit(what, *args).result()

    def ordered(self, state: Mapping[str, Any]) -> Dict[str, Any]:
        return self.pool("order").submit(ordered, dict(state)).result()

    def _once(self, q: Dict[str, Any]) -> Dict[str, Any]:
        key = hashlib.sha256(json.dumps(q, sort_keys=True).encode()).hexdigest()
        with self.lock:
            mine = key not in self.shared
            waiting = self.shared.setdefault(key, Future())
        if mine:
            try:
                waiting.set_result(self.runner.run(q, f"workbench-base:{key}", "vlsr.workbench"))
            except BaseException as error:
                waiting.set_exception(error)
            finally:
                with self.lock:
                    if len(self.shared) > 40 or waiting.exception() or not waiting.result().get("ok"):
                        self.shared.pop(key, None)
        return waiting.result()

    def run(self, state: Mapping[str, Any], viewer: str) -> Dict[str, Any]:
        """The table by the engine."""
        from concurrent.futures import ThreadPoolExecutor
        try:
            s, (of, base), spec, refused = self.ask(prepared, dict(state))
            if refused:
                return {"ok": False, "reason": refused[0], "fix": refused[1]}
            first, second = request(of, base), request(s, spec)
            if first == second:
                a = b = self._once(first)
            else:
                with ThreadPoolExecutor(2) as pool:
                    yours, before = pool.submit(self.runner.run, second, f"workbench:{viewer}", "vlsr.workbench"), pool.submit(self._once, first)
                    b = yours.result()
                    if b.get("superseded"):
                        return b
                    a = before.result()
            for found in (a, b):
                if not found.get("ok"):
                    why = self.ask(explained_as, s, str(found.get("reason") or "the engine gave no reason"))
                    return {"ok": False, "reason": why[0], "fix": why[1]}
            a, b = self.ask(named, first, a), self.ask(named, second, b)
            return table(s, a, b, base, spec, "simulation", of)
        except Refused as why:
            return {"ok": False, "reason": why.reason, "fix": why.fix}


    def whole(self, state: Mapping[str, Any], viewer: str) -> Dict[str, Any]:
        """The Overview's rows by the engine."""
        s, _, spec, refused = self.ask(prepared, dict(state))
        if refused:
            return {"ok": False, "reason": refused[0], "fix": refused[1]}
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:
            better = pool.submit(self._best, s)               # the engine's number for the step that the estimate chose
            found = self._once(request(s, spec))
            if not found.get("ok"):
                why = self.ask(explained_as, s, str(found.get("reason") or "the engine gave no reason"))
                return {"ok": False, "reason": why[0], "fix": why[1]}
            out = self.ask(stack, s, self.ask(named, request(s, spec), found))
            after = better.result()
        if out["ok"] and after:
            out["helps"] = self.pool("order").submit(helps, s, found["one"]["step_s"] / after["one"]["step_s"]).result()
        return out

    def passes(self, state: Mapping[str, Any], viewer: str) -> Dict[str, Any]:
        """The Overview's rows with every kind of step by the engine: the ones beside the chosen one take a minute or two."""
        from concurrent.futures import ThreadPoolExecutor
        first = self.whole(state, viewer)
        if not first["ok"]:
            return first
        s, _, spec, _ = self.ask(prepared, dict(state))
        rest = [p for p in OTHERS if p != s["phase"]]
        with ThreadPoolExecutor(2) as pool:
            found = dict(zip(rest, pool.map(lambda p: self._once(request({**s, "phase": p, "users": _users(s, p)}, spec)), rest)))
        out = self.ask(stack, s, self.ask(named, request(s, spec), self._once(request(s, spec))), found)
        return {**out, "helps": first.get("helps")}

    def _best(self, s: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            best = self.pool("order").submit(best_step, s).result()
            if not best:
                return None
            t, _, spec, refused = self.ask(prepared, {k: v for k, v in {**s, "set": {**s["set"], best["knob"]: best["to"]}}.items() if k != "split_note"})
            found = None if refused else self._once(request(t, spec))
            return found if found and found.get("ok") else None
        except ValueError:                                    # no order for this step or format
            return None


def prepared(state: Mapping[str, Any]):
    """(the checked state, the baseline's chip file, the design's, or why not). In the estimate's process, since circuits are read off a compiled chip."""
    from vlsr.estimate import UnreadKnob
    try:
        s = read(state)
        (of, base), spec = before(s), _made(s)
        try:
            _silicon(request(s, spec)["spec"])
        except UnreadKnob:
            pass                                              # the engine says whether it fits
        except ValueError as error:
            raise explained(s, error) from error
        return s, (of, base), spec, None
    except Refused as why:
        return None, (None, None), None, (why.reason, _that_work(state, why.fix))


def explained_as(state: Mapping[str, Any], reason: str) -> Tuple[str, List[Dict[str, Any]]]:
    why = explained(state, ValueError(reason))
    return why.reason, why.fix


def ordered(state: Mapping[str, Any]) -> Dict[str, Any]:
    try:
        return {"ok": True, "kind": "estimate", "order": kept_order(read(state)), "helps": helps(state)}
    except Refused as why:
        return {"ok": False, "reason": why.reason, "fix": why.fix}


def file_text(state: Mapping[str, Any]) -> Tuple[Optional[str], Optional[Tuple[str, List[Dict[str, Any]]]]]:
    import yaml
    s, _, spec, refused = prepared(state)
    if refused:
        return None, refused
    changed = ", ".join(f"{k} {v}" for k, v in s["set"].items()) or "nothing"
    return f"# {s['chip']} with {changed} changed, from the workbench. {command(s)}\n{yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)}", None


class Layouts:
    """Your Verilog in our cell, laid out and measured by ``vlsr circuit --rtl`` (vlsr/rtl_part.py): minutes, so one at a time and by a job's name."""

    def __init__(self, ask=lambda what, *args: what(*args)):
        """``ask``: runs a function where chips are compiled, one at a time (``Bench.ask``)."""
        self.ask, self.jobs, self.lock, self.turn = ask, {}, threading.Lock(), threading.Lock()

    def start(self, asked: Mapping[str, Any]) -> Dict[str, Any]:
        from vlsr import rtl_part
        block = str(asked.get("block") or "mac:int8")
        if block not in ("mac:int8", "mac:bf16"):
            return {"ok": False, "reason": f"{block}: Verilog is measured here for mac:int8 and mac:bf16. For a lane: vlsr circuit lane --rtl FILE", "fix": []}
        files = asked.get("files")
        if not isinstance(files, Mapping) or not files or not all(isinstance(v, str) and re.fullmatch(r"[\w.-]+\.s?vh?", str(k)) for k, v in files.items()):
            return {"ok": False, "reason": "files: expected {name: text} of .v or .sv files", "fix": []}
        if need := rtl_part.missing():
            return {"ok": False, "reason": f"Laying out Verilog needs {need}", "fix": [], "contract": rtl_part.CONTRACT[block]}
        key = hashlib.sha256(json.dumps([block, *(asked.get(k) for k in ("files", "top", "ports", "tie", "param"))], sort_keys=True).encode()).hexdigest()[:16]
        with self.lock:
            job = self.jobs.get(key)
            if job is None or (job["done"] and not job["ok"]):
                job = self.jobs[key] = {"ok": True, "job": key, "done": False, "lines": []}
                threading.Thread(target=self._work, args=(job, block, dict(asked)), daemon=True).start()
        return dict(job)

    def _work(self, job, block, asked) -> None:
        import tempfile
        from pathlib import Path

        from vlsr import rtl_part
        try:
            with self.turn, tempfile.TemporaryDirectory(prefix="vlsr-verilog-") as tmp:
                paths = []
                for name, text in asked["files"].items():
                    paths.append(Path(tmp) / name)
                    paths[-1].write_text(text)
                seen = rtl_part.measure(block, paths, asked.get("top"), ports=asked.get("ports"), tie=asked.get("tie"), param=asked.get("param"), say=lambda line: job["lines"].append(line.strip()))
            job.update(measured=seen, **self.ask(as_knobs, block, seen, str(asked.get("chip") or DEFAULT["chip"])))
        except Exception as error:
            job.update(ok=False, reason=re.sub(r"\s+", " ", str(error))[:1500], fix=[])
        job["done"] = True

    def look(self, key: str) -> Dict[str, Any]:
        return dict(self.jobs.get(key) or {"ok": False, "done": True, "reason": f"{key}: no such layout; the server may have been started again", "fix": []})


def as_knobs(block: str, seen: Mapping[str, Any], chip: str) -> Dict[str, Any]:
    """A measured cell as the knobs of the circuit it replaces: the ratios that ``vlsr circuit --rtl`` puts into the chip."""
    from vlsr import accuracy, rtl_part
    from vlsr.array_corrections import SPICE_SHARE
    spec = base_file(chip)
    own, key = _installed(spec)[block], block.replace(":", "_")
    share = {"spice": SPICE_SHARE, "counted": 1.0}.get(accuracy.check(spec.get("accuracy")).get("array_glitches"), 0.0)
    new = rtl_part.carried(block, own, seen, share, rtl_part._charged(block, seen, share))
    first = lambda v: next(iter(v.values())) if isinstance(v, Mapping) else v
    return {"set": {**{f"{key}.{knob}": first(new[q]) / first(own[q]) for knob, q in (("energy", "energy_pj"), ("period", "period_ns"), ("area", "area_um2"), ("idle", "idle_pj"), ("leakage", "leakage_w"))},
                    f"{key}.registers": new["registers"]}, "kind": "layout"}


def install(app, *, hosted: bool = False) -> Bench:
    import asyncio

    from fastapi import Body, HTTPException
    from fastapi.responses import JSONResponse, PlainTextResponse
    from vlsr.stack import finite
    bench = app.state.workbench = Bench(app.state.stack_runner)

    def here():
        if hosted:
            raise HTTPException(403, "The workbench runs the engine on designs you make, so it works only on your own machine.")

    def state_of(body: Mapping[str, Any]) -> Dict[str, Any]:
        found = body.get("state", {k: v for k, v in body.items() if k not in ("viewer", "by")})
        if not isinstance(found, Mapping):
            raise HTTPException(422, "state: expected a design's state")
        return dict(found)

    async def said(what, *args):
        return JSONResponse(finite(await asyncio.to_thread(what, *args)))

    @app.get("/api/workbench/knobs")
    async def _knobs(chip: str = DEFAULT["chip"], model: str = DEFAULT["model"]):
        try:
            from vlsr.model_import import imported_models
            found = await asyncio.to_thread(bench.ask, knobs, chip, model)
            return {**found, "models": [*found["models"], *({"id": m["id"], "name": m["name"], "imported": True} for m in imported_models())]}
        except Refused as why:
            raise HTTPException(422, why.reason) from None

    @app.post("/api/workbench/estimate")
    async def _estimate(body: Dict[str, Any] = Body(...)):
        here()
        return await said(bench.ask, estimate, state_of(body))

    @app.post("/api/workbench/run")
    async def _run(body: Dict[str, Any] = Body(...)):
        here()
        return await said(bench.run, state_of(body), str(body.get("viewer") or "one")[:60])

    @app.post("/api/workbench/order")
    async def _order(body: Dict[str, Any] = Body(...)):
        here()
        return await said(bench.ordered, state_of(body))

    @app.post("/api/workbench/stack")
    async def _stack(body: Dict[str, Any] = Body(...)):
        """``by``: estimate (default), at once; run, the chosen step by the engine; passes, the other kinds of step by the engine too."""
        here()
        if body.get("by") == "passes":
            return await said(bench.passes, state_of(body), str(body.get("viewer") or "one")[:60])
        if body.get("by") == "run":
            return await said(bench.whole, state_of(body), str(body.get("viewer") or "one")[:60])
        return await said(bench.ask, stack, state_of(body))

    layouts = Layouts(bench.ask)

    @app.post("/api/workbench/verilog")
    async def _verilog(body: Dict[str, Any] = Body(...)):
        here()
        return await said(layouts.start, body)

    @app.get("/api/workbench/verilog")
    async def _verilog_job(job: str):
        here()
        return await said(layouts.look, job)

    @app.get("/api/workbench/chipfile")
    async def _chipfile(state: str = "{}"):
        here()
        try:
            asked = json.loads(state)
        except ValueError:
            raise HTTPException(422, "state: not JSON") from None
        text, refused = await asyncio.to_thread(bench.ask, file_text, asked if isinstance(asked, dict) else {})
        if refused:
            return JSONResponse({"ok": False, "reason": refused[0], "fix": refused[1]}, 422)
        return PlainTextResponse(text, media_type="text/yaml", headers={"Content-Disposition": "attachment; filename=chip.yaml"})
    return bench


def main() -> int:
    """A request on standard input, its answer on standard output, as the other pages of the app run the engine; with a state as argument, that design."""
    from vlsr.stack import finite
    try:
        if len(sys.argv) > 1:
            state = read(json.loads(sys.argv[1]))
            out = {"ok": True, **simulate(request(state, chip_file(state)))}
        else:
            out = {"ok": True, **simulate(json.loads(sys.stdin.read()))}
    except Exception as error:
        out = {"ok": False, "reason": re.sub(r"\s+", " ", str(error)).strip()[:1500] or type(error).__name__}
    print(json.dumps(finite(out), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
