"""Everything of a study that can be changed by name: one table, used by ``vlsr.study`` and by the app.

    from vlsr.knobs import KNOBS, find, values
    find("local_sram.ports")                    # Knob: name in words, level, unit, path in the chip file or the model's config, help, range
    values(chip_file, model_config)             # {id: what this chip and this model have}

A knob reads and writes the file the engine reads and nothing else: no speed, no energy, no rate of its own. Only knobs the engine answers to are here.
Chip knobs edit a chip file of our own designs (``base: design:...``). A published chip has numbers and not parts, so it has none of them.
"""
from __future__ import annotations

import copy
import difflib
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

LEVELS = ("circuit", "array", "lanes_memory", "model", "work", "scale")
MACRO_BYTES = 4096                              # one 4 KiB macro with one 8-byte port: all SRAM of our designs is built of it
MIB = 1 << 20
LANES_A_BANK = 128                              # vector lanes of the die for each step of compute.vector.banks_per_array


class KnobError(ValueError):
    """A name or a value that is not in the table. ``near``: names that are."""

    def __init__(self, message: str, near: Sequence[str] = ()):
        super().__init__(message)
        self.near = list(near)


@dataclass(frozen=True)
class Knob:
    id: str
    name: str
    level: str
    unit: str
    where: str                                  # chip | model | work | scale: which argument of change() takes it
    path: str
    help: str
    get: Callable[[Mapping[str, Any]], Any]
    put: Optional[Callable[[Dict[str, Any], Any], None]] = None
    low: Optional[float] = None
    high: Optional[float] = None
    step: Optional[float] = 1
    choices: Optional[Tuple[Any, ...]] = None
    size: bool = False                          # bytes: takes "2MiB" too

    @property
    def kind(self) -> str:
        return "choice" if self.choices else "number"

    def check(self, value: Any) -> Any:
        """The value in the knob's own unit, or a refusal that names it."""
        if self.choices:
            if value not in self.choices:
                raise KnobError(f"{self.id}: {value!r} is not one of {', '.join(map(str, self.choices))}")
            return value
        if self.size:
            value = parse_size(value, self.id)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise KnobError(f"{self.id}: expected a number of {self.unit}, got {value!r}")
        if (self.low is not None and value < self.low) or (self.high is not None and value > self.high):
            raise KnobError(f"{self.id}: {self.show(value)} is outside {self.show(self.low)} to {self.show(self.high)}")
        if self.step and abs(value / self.step - round(value / self.step)) > 1e-9:
            raise KnobError(f"{self.id}: {self.show(value)} is not a whole number of {self.show(self.step)}")
        return int(value) if float(value).is_integer() else value

    def show(self, value: Any) -> str:
        if value is None:
            return "any"
        return size_text(value) if self.size else f"{value:,} {self.unit}".strip() if isinstance(value, (int, float)) else str(value)


def parse_size(value: Any, what: str) -> Any:
    if not isinstance(value, str):
        return value
    from vlsr.spec import parse_bytes
    try:
        return int(parse_bytes(value))
    except ValueError:
        raise KnobError(f"{what}: {value!r} has no unit of capacity this reads; write it as 512KiB, 2MiB or 1GiB") from None


def size_text(value: float) -> str:
    for unit, one in (("GiB", 1 << 30), ("MiB", MIB), ("KiB", 1024)):
        if value >= one:
            return f"{value / one:.6g}{unit}"
    return f"{value:g}B"


# ---- the chip file ------------------------------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _base_hardware(base: str) -> Dict[str, Any]:
    from vlsr.chipspec import _base_path
    from vlsr.spec import load_yaml
    return load_yaml(_base_path({"base": base}))["hardware"]


def is_design(chip: Any) -> bool:
    return isinstance(chip, Mapping) and str(chip.get("base", "")).startswith("design:")


def _at(d: Mapping[str, Any], path: str, default: Any = None) -> Any:
    for key in path.split("."):
        if not isinstance(d, Mapping) or key not in d:
            return default
        d = d[key]
    return default if d in (None, "derived") else d


def _set(d: Dict[str, Any], path: str, value: Any) -> None:
    *heads, last = path.split(".")
    for key in heads:
        if not isinstance(d.get(key), dict):
            d[key] = {}
        d = d[key]
    d[last] = value


def _tier(chip: Mapping[str, Any], tier: str, field: str) -> Any:
    held = (chip.get("overrides") or {}).get(f"hardware.tiers.{tier}.{field}")
    return held if held is not None else next(t for t in _base_hardware(chip["base"])["tiers"] if t["name"] == tier)[field]


def _tier_put(chip: Dict[str, Any], tier: str, field: str, value: Any) -> None:
    chip["overrides"] = {**(chip.get("overrides") or {}), f"hardware.tiers.{tier}.{field}": value}


def _bytes(tier: str) -> Callable:
    return lambda c: int(parse_size(_tier(c, tier, "size"), tier))


def _ports(tier: str) -> Callable:
    return lambda c: _tier(c, tier, "regions") * _tier(c, tier, "active_banks_per_region")


def _arrays(c) -> int:
    return _at(c, "compute.arrays.count") or _base_hardware(c["base"])["logic"]["array_count"]


BESIDE = "beside"                               # what a study changes and no chip file has a field for (vlsr/study_parts.py puts it into the compiled chip)


def _beside(name: str, default: Any) -> Dict[str, Callable]:
    return {"get": lambda c: (c.get(BESIDE) or {}).get(name, default), "put": lambda c, v: c.__setitem__(BESIDE, {k: x for k, x in {**(c.get(BESIDE) or {}), name: v}.items() if (k, x) != (name, default)})}


# Our own circuits, so many times ours: the blocks of vlsr/circuit_parts.py under the names the workbench has for them.
CIRCUITS = {"mac_int8": ("mac:int8", "INT8 multiply-add"), "mac_bf16": ("mac:bf16", "BF16 multiply-add"), "lane": ("lane", "vector lane"), "sram": ("sram", "SRAM bit"), "bus": ("bus", "bus lane across the die")}
FACTORS = {"energy": ("energy", "Energy of one use. 0.7 is 30% less."), "period": ("shortest clock", "The slowest block sets the clock of the whole chip."), "area": ("area", "Silicon it takes.")}


def _factor(key: str, what: str) -> Dict[str, Callable]:
    name = f"{key}.{what}"

    def put(c, value):
        held = {k: v for k, v in {**((c.get(BESIDE) or {}).get("circuits") or {}), name: value}.items() if v != 1}
        c[BESIDE] = {**{k: v for k, v in (c.get(BESIDE) or {}).items() if k != "circuits"}, **({"circuits": held} if held else {})}
    return {"get": lambda c: ((c.get(BESIDE) or {}).get("circuits") or {}).get(name, 1), "put": put}


@lru_cache(maxsize=512)
def _with_circuits(chip: str) -> str:
    """The chip file, as JSON, with the circuits that are so many times ours in it."""
    from vlsr import circuit_answer
    from vlsr.ideas.circuits import _bus_as_it_is, compiled, installed, swap
    held = json.loads(chip)
    factors = held.pop(BESIDE)["circuits"]
    have, given = installed(held), {}
    for name, times in factors.items():
        key, what = name.split(".")
        given.setdefault(CIRCUITS[key][0], {})[what] = f"x{times:.6g}"
    bus = _bus_as_it_is(have["bus"], compiled(held)) if "bus" in given else None
    for block, options in given.items():
        held = swap(held, block, circuit_answer.part(bus if block == "bus" else have[block], block, options, name="so many times ours", source="assumed in this study"))
    return json.dumps(held)


def plain(chip: Mapping[str, Any]) -> Dict[str, Any]:
    """The chip file the engine reads: without what is kept beside it, and with the circuits that are so many times ours written into it."""
    held = {k: v for k, v in chip.items() if k != BESIDE}
    factors = (chip.get(BESIDE) or {}).get("circuits")
    return json.loads(_with_circuits(json.dumps({**held, BESIDE: {"circuits": factors}}, sort_keys=True)) if factors else json.dumps(held))


def _accuracy(c) -> Dict[str, Any]:
    own = c.get("accuracy")
    return dict(own) if isinstance(own, Mapping) else {"use": own} if own else {}


def _buffer(c) -> int:
    held = (c.get(BESIDE) or {}).get("buffer_kib")
    return held or (512 if _accuracy(c).get("hbm_refresh_gap") == "counted_512k" else 256)


def _buffer_put(c, value) -> None:
    c["accuracy"] = {**_accuracy(c), "hbm_refresh_gap": "counted" if value == 256 else "counted_512k"}
    _beside("buffer_kib", None)["put"](c, value if value > 512 else None)


def _feeding_put(c, value) -> None:
    c["accuracy"] = {**{k: v for k, v in _accuracy(c).items() if k != "array_feeding"}, **({"array_feeding": value} if value != "left out" else {})}


PLACES = {"planner": None, "HBM": "hbm", "shared SRAM": "sram"}


def _lives(kind: str) -> Dict[str, Callable]:
    """Where tensors of one class live, as a rule of ``memory.placement``. ``planner``: the engine's own order, caches and state before buffers."""
    def rules(c):
        return list(((c.get("memory") or {}).get("placement")) or [])

    def get(c):
        level = next((r["level"] for r in rules(c) if r.get("class") == kind and set(r) == {"class", "level"}), None)
        return next((name for name, held in PLACES.items() if held == level), "planner")

    def put(c, value):
        left = [r for r in rules(c) if r.get("class") != kind] + ([{"class": kind, "level": PLACES[value]}] if PLACES[value] else [])
        c["memory"] = {**{k: v for k, v in (c.get("memory") or {}).items() if k != "placement"}, **({"placement": left} if left else {})}
    return {"get": get, "put": put}


def _want(name: str) -> Callable:
    """SRAM and arrays decide the regions together, so they are written once all are known: ``settle``."""
    def put(chip, value):
        chip.setdefault("_wanted", {})[name] = value
    return put


def settle(chip: Dict[str, Any]) -> Dict[str, Any]:
    """Write the arrays, and how the SRAM is cut into regions for them. An array reaches the ports of one region of the local SRAM, so there is one region an array (vlsr/array_design.py)."""
    wanted = chip.pop("_wanted", None)
    if not wanted:
        return chip
    was = {"arrays": _arrays(chip), "ports": _ports("local")(chip), "local": _bytes("local")(chip), "shared_ports": _ports("sram")(chip), "shared": _bytes("sram")(chip)}
    now = {**was, **wanted}
    arrays, old = now["arrays"], _tier(chip, "local", "regions")
    if "ports_each" in wanted:                                  # an array's own ports, and at least the macros that have them
        now["ports"] = wanted["ports_each"] * arrays
        now["local"] = max(now["local"], now["ports"] * MACRO_BYTES)
    if arrays != was["arrays"]:
        _set(chip, "compute.arrays.count", arrays)
    regions = arrays if arrays != was["arrays"] else old
    macros = {"local": now["local"] // MACRO_BYTES, "sram": now["shared"] // MACRO_BYTES}
    if now["ports"] > macros["local"]:
        raise KnobError(f"local_sram.ports: {now['ports']} ports need {now['ports']} macros of 4 KiB with one port each, and {size_text(now['local'])} of local SRAM has {macros['local']}; "
                        f"give local_sram.size {size_text(now['ports'] * MACRO_BYTES)} or more, or a macro with more ports")
    if macros["sram"] < regions:
        raise KnobError(f"shared_sram.size: {size_text(now['shared'])} is less than one macro for each of {regions} regions")
    for tier, ports in (("local", now["ports"]), ("sram", now["shared_ports"])):
        each = macros[tier] // regions
        if each * regions * MACRO_BYTES != _bytes(tier)(chip):
            _tier_put(chip, tier, "size", f"{each * regions * 4}KiB")
        active = min(max(1, ports // regions), each)
        if regions != _tier(chip, tier, "regions") or active != _tier(chip, tier, "active_banks_per_region"):
            _tier_put(chip, tier, "regions", regions)
            _tier_put(chip, tier, "active_banks_per_region", active)
    return chip


def _shape(i: int) -> Callable:
    return lambda c: (_at(c, "compute.arrays.shape") or [64, 64])[i]


def _shape_put(i: int) -> Callable:
    def put(c, value):
        shape = list(_at(c, "compute.arrays.shape") or [64, 64])
        shape[i] = value
        _set(c, "compute.arrays.shape", shape)
    return put


def _plain(path: str, default: Any = None) -> Dict[str, Callable]:
    return {"get": lambda c: _at(c, path, default), "put": lambda c, v: _set(c, path, v)}


def _format(role: str) -> Dict[str, Callable]:
    path = f"workload.precision.{role}"

    def get(c):
        from vlsr.chipspec import _base_path
        from vlsr.spec import load_yaml
        return (c.get("overrides") or {}).get(path) or load_yaml(_base_path(c))["workload"]["precision"][role]

    def put(c, value):
        c["overrides"] = {**(c.get("overrides") or {}), path: value}
    return {"get": get, "put": put}


# ---- the model's config -------------------------------------------------------------------------------------------------------------------------------------

def _text(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return config["text_config"] if isinstance(config.get("text_config"), Mapping) else config


def _field(*names: str) -> Dict[str, Callable]:
    """One number the config states under one of these names."""
    def get(config):
        return next((_text(config)[n] for n in names if isinstance(_text(config).get(n), (int, float))), None)

    def put(config, value):
        name = next((n for n in names if n in _text(config)), None)
        _text(config)[name] = value
    return {"get": get, "put": put}


def _layer_types(config) -> Optional[List[str]]:
    t = _text(config)
    if isinstance(t.get("layer_types"), list):
        return list(t["layer_types"])
    every, n = t.get("full_attention_interval"), t.get("num_hidden_layers")
    return ["linear_attention" if (i + 1) % every else "full_attention" for i in range(n)] if every and n else None


def _recurrent(config) -> Optional[int]:
    kinds = _layer_types(config)
    return kinds.count("linear_attention") if kinds and "linear_num_value_heads" in _text(config) else None


def _recurrent_put(config, value) -> None:
    """``value`` of the layers are recurrent and the rest attention, spread evenly, attention last in each group as in the checkpoint."""
    n = _text(config)["num_hidden_layers"]
    _text(config)["layer_types"] = _spread(n, n - value)


def _spread(n: int, attention: int) -> List[str]:
    return ["full_attention" if (i + 1) * attention // n > i * attention // n else "linear_attention" for i in range(n)]


def _layers_put(config, value) -> None:
    t, kinds = _text(config), _layer_types(config)
    was = t["num_hidden_layers"]
    t["num_hidden_layers"] = value
    if kinds and set(kinds) <= {"full_attention", "linear_attention"}:
        t["layer_types"] = _spread(value, round(value * kinds.count("full_attention") / was))
    elif isinstance(t.get("layer_types"), list):
        t["layer_types"] = [t["layer_types"][i % was] for i in range(value)]


def _state(config) -> Optional[int]:
    t = _text(config)
    return t.get("linear_value_head_dim") if t.get("linear_value_head_dim") == t.get("linear_key_head_dim") else None


def _state_put(config, value) -> None:
    _text(config)["linear_key_head_dim"] = _text(config)["linear_value_head_dim"] = value


def _heads_put(config, value) -> None:
    t = _text(config)
    t["linear_num_key_heads"] = max(1, t["linear_num_key_heads"] * value // t["linear_num_value_heads"])
    t["linear_num_value_heads"] = value


# ---- the table ----------------------------------------------------------------------------------------------------------------------------------------------

_FORMATS = ("int8", "bf16")
_BPA = "compute.vector.banks_per_array"
_HAS = {"mac_int8": ("energy", "period", "area"), "mac_bf16": ("energy", "period", "area"), "lane": ("energy", "period", "area"), "sram": ("energy", "area"), "bus": ("energy",)}
KNOBS: Tuple[Knob, ...] = (
    *(Knob(f"{key}.{what}", f"{CIRCUITS[key][1]}, {FACTORS[what][0]}", "circuit", "times ours", "chip", f"circuits.parts.{CIRCUITS[key][0]}", FACTORS[what][1], low=0.01, high=10, step=None, **_factor(key, what)) for key, has in _HAS.items() for what in has),
    Knob("arrays", "matrix arrays", "array", "arrays", "chip", "compute.arrays.count", "How many arrays the die holds. Each gets a region of the SRAM of its own.", _arrays, _want("arrays"), 1, 64),
    Knob("array.rows", "rows of an array", "array", "rows", "chip", "compute.arrays.shape[0]", "Inputs summed down a column. Taller arrays read and write each partial sum less often, and wait longer for it.", _shape(0), _shape_put(0),
         choices=(16, 32, 64, 128, 256)),
    Knob("array.columns", "columns of an array (INT8)", "array", "columns", "chip", "compute.arrays.shape[1]", "Outputs worked on at once. BF16 has half as many.", _shape(1), _shape_put(1), choices=(16, 32, 64, 128, 256)),
    Knob("array.load_rows", "rows of weights loaded a clock", "array", "rows a clock", "chip", "compute.arrays.weight_load.rows_per_cycle", "How fast an array gets new weights: what an expert with few tokens waits for.",
         choices=(1, 2, 4, 8, 16, 32), **_plain("compute.arrays.weight_load.rows_per_cycle", 1)),
    Knob("array.sums", "separate sums for a block", "array", "sums", "chip", "compute.arrays.sums_per_block", "A sum can be read back only once it is written. More sums take turns; best keeps as many as pay.",
         choices=("best", 1, 2, 3, 4, 5, 6, 7, 8), **_plain("compute.arrays.sums_per_block", 1)),
    Knob("local_sram.ports", "ports of the local SRAM", "lanes_memory", "accesses of 8 bytes a clock", "chip", "overrides: hardware.tiers.local.active_banks_per_region",
         "How many of the 4 KiB macros beside the arrays are read or written in a clock. They hold the partial sums.", _ports("local"), _want("ports"), 1, 8192),
    Knob("array.ports", "sum ports of each array", "array", "accesses of 8 bytes a clock", "chip", "overrides: hardware.tiers.local.active_banks_per_region",
         "local_sram.ports, for one array. The local SRAM grows with it where it has too few macros. As many as INT8 columns read and write every sum in every clock.", lambda c: _ports("local")(c) // _arrays(c), _want("ports_each"), 1, 1024),
    Knob("array.feeding", "skew registers of the arrays", "array", "", "chip", "accuracy.array_feeding", "Registers that hold back each row and column at the array's edge: area, leakage and clock energy.", lambda c: _accuracy(c).get("array_feeding", "left out"), _feeding_put,
         choices=("left out", "laid_out")),
    Knob("hbm.buffer", "buffer that covers HBM's refresh", "lanes_memory", "KiB", "chip", "accuracy.hbm_refresh_gap", "Weights that keep the arrays going while HBM refreshes. In flip-flops.", _buffer, _buffer_put, choices=(256, 512, 768, 1024)),
    Knob("local_sram.size", "local SRAM", "lanes_memory", "bytes", "chip", "overrides: hardware.tiers.local.size", "The memory beside the arrays: partial sums, scores, tiles.", _bytes("local"), _want("local"), 256 * 1024, 64 * MIB, MACRO_BYTES, size=True),
    Knob("shared_sram.size", "shared SRAM", "lanes_memory", "bytes", "chip", "overrides: hardware.tiers.sram.size", "The memory every array and lane reaches: activations, caches and state that fit.", _bytes("sram"), _want("shared"), 256 * 1024, 256 * MIB, MACRO_BYTES, size=True),
    Knob("shared_sram.ports", "ports of the shared SRAM", "lanes_memory", "accesses of 8 bytes a clock", "chip", "overrides: hardware.tiers.sram.active_banks_per_region", "How many of its macros are read or written in a clock.", _ports("sram"), _want("shared_ports"), 1, 16384),
    Knob("lanes", "vector lanes", "lanes_memory", "lanes", "chip", _BPA, "Lanes for norms, softmax and the recurrent state's update.", lambda c: LANES_A_BANK * _at(c, _BPA, 1), lambda c, v: _set(c, _BPA, v // LANES_A_BANK),
         LANES_A_BANK, 128 * LANES_A_BANK, LANES_A_BANK),
    Knob("plan.epilogue", "a product and the activation function after it", "array", "", "chip", "choices.epilogue",
         "fused: one kernel, as the published numbers have it. faster: priced fused and apart, each pair kept in its faster form; a run takes up to three times as long.", choices=("fused", "faster"), **_plain("choices.epilogue", "fused")),
    Knob("hbm.stacks", "HBM stacks", "lanes_memory", "stacks", "chip", "memory.hbm.stacks", "Each brings 2.05 TB/s at 8 Gb/s a pin, its capacity and its standby power.", low=1, high=8, **_plain("memory.hbm.stacks", 4)),
    Knob("hbm.dice", "DRAM dice in a stack", "lanes_memory", "dice", "chip", "memory.hbm.stack_dice", "Capacity at the same bandwidth.", choices=(4, 8, 12, 16), **_plain("memory.hbm.stack_dice", 12)),
    Knob("clock", "clock of arrays, lanes and SRAM", "circuit", "GHz", "chip", "the die table (a machine of your own tables)", "Moves along the power curve given with replace('power curve', ...). In our designs the clock follows from the circuits.", lambda c: None, None, 0.01, 10, None),
    Knob("memory.bandwidth", "bandwidth of the memory outside the die", "lanes_memory", "bytes a second", "chip", "the memory table (a machine of your own tables)", "At the pins.", lambda c: None, None, 1e8, 1e14, None),
    Knob("bus.clocks", "bus transfers in a clock of the arrays", "lanes_memory", "transfers", "chip", "floorplan.bus_clock_ratio", "The wires from the HBM controllers to the SRAM. All weights cross them.", choices=(1, 2, 3), **_plain("floorplan.bus_clock_ratio", 1)),
    Knob("hbm.bandwidth", "bandwidth of the HBM", "lanes_memory", "times ours", "chip", "beside the chip file", "So many times the devices and lanes, at the same energy a bit; the lanes leak, and the die does not grow. The bus across the die stays, and binds our chips first.", step=None, low=0.05, high=1e4,
         **_beside("hbm_bandwidth", 1)),
    Knob("bus.bandwidth", "bandwidth of the bus across the die", "lanes_memory", "times ours", "chip", "beside the chip file", "So many times the lanes from the HBM controllers to the SRAM, at the same energy a bit; they leak, and the die does not grow.", step=None, low=0.05, high=1e4, **_beside("bus_bandwidth", 1)),
    Knob("local_sram.clocks", "clocks more for an access to the local SRAM", "lanes_memory", "clocks", "chip", "beside the chip file", "Each partial sum comes back so many clocks later. The ports stay.", low=0, high=64, **_beside("sram_clocks", 0)),
    Knob("state.in", "where the recurrent state lives", "lanes_memory", "", "chip", "memory.placement", "The planner fills the shared SRAM with it before buffers and partial sums get their room.", choices=tuple(PLACES), **_lives("recurrent_state")),
    Knob("cache.in", "where keys and values live", "lanes_memory", "", "chip", "memory.placement", "The same for attention's cache.", choices=tuple(PLACES), **_lives("kv_cache")),
    Knob("format.weights", "number format of the weights", "array", "", "chip", "overrides: workload.precision.weights", "Bytes of a weight.", choices=_FORMATS, **_format("weights")),
    Knob("format.activations", "number format of the activations", "array", "", "chip", "overrides: workload.precision.activations", "Bytes of an activation.", choices=_FORMATS, **_format("activations")),
    Knob("format.cache", "number format of the key and value cache", "array", "", "chip", "overrides: workload.precision.kv_cache", "Bytes of a key or value.", choices=_FORMATS, **_format("kv_cache")),
    Knob("format.products", "number format of the products", "array", "", "chip", "overrides: workload.precision.compute", "Which mesh multiplies. BF16 has half the columns.", choices=_FORMATS, **_format("compute")),
    Knob("recurrent.state", "recurrent state, a side", "model", "values", "model", "linear_key_head_dim, linear_value_head_dim", "Each head keeps a square of this side in FP32. The heads stay, so projections widen with it.", _state, _state_put, 16, 1024, 16),
    Knob("recurrent.heads", "heads of the recurrent state", "model", "heads", "model", "linear_num_value_heads, linear_num_key_heads", "Squares of state a layer. Key heads follow in the checkpoint's ratio.", _field("linear_num_value_heads")["get"], _heads_put, 1, 256),
    Knob("layers", "layers", "model", "layers", "model", "num_hidden_layers", "All kinds together, in the checkpoint's mix.", _field("num_hidden_layers")["get"], _layers_put, 1, 256),
    Knob("layers.recurrent", "recurrent layers", "model", "layers", "model", "layer_types", "The rest are attention layers. The number of layers stays.", _recurrent, _recurrent_put, 0, 256),
    Knob("experts.active", "experts a token uses", "model", "experts", "model", "num_experts_per_tok", "Work of a token at the same number of weights.", low=1, high=64, **_field("num_experts_per_tok")),
    Knob("experts", "experts", "model", "experts", "model", "num_experts, n_routed_experts", "Weights at the same work of a token.", low=1, high=4096, **_field("num_experts", "n_routed_experts", "num_local_experts")),
    Knob("attention.kv_heads", "key and value heads", "model", "heads", "model", "num_key_value_heads", "Size of the cache of attention.", low=1, high=256, **_field("num_key_value_heads")),
    Knob("mlp.width", "width of the dense feed-forward layer", "model", "values", "model", "intermediate_size", "Inner width of a dense MLP.", low=64, high=262144, step=64, **_field("intermediate_size")),
    Knob("users", "users at once", "work", "users", "work", "users", "Sequences served together: the batch of a step.", lambda w: w["users"], None, 1, 4096),
    Knob("context", "tokens of context", "work", "tokens", "work", "context", "Tokens each user has in the caches, or in the prompt.", lambda w: w["context"], None, 1, 1 << 20),
    Knob("chips", "chips", "scale", "chips", "scale", "chips", "How many chips share the model.", lambda s: s["chips"], None, 1, 576),
    Knob("split", "how the chips share the model", "scale", "", "scale", "split", "tp: every tensor cut; ep: experts dealt out; pp: layers in stages; dp: copies.", lambda s: s["split"], None, choices=("best", "tp", "ep", "pp", "dp")),
    Knob("network", "the network between the chips", "scale", "", "scale", "network",
         "nvl72: NVLink 5, 72 chips; dgx_h100_nvswitch: NVLink 4, the board an H100 is sold on; nv4_a100: at most four chips.", lambda s: s["network"], None, choices=("nvl72", "dgx_h100_nvswitch", "nv4_a100")),
)
_BY_ID = {k.id: k for k in KNOBS}


def find(name: str, where: Optional[str] = None) -> Knob:
    knob = _BY_ID.get(name)
    if knob is not None and where in (None, knob.where):
        return knob
    if knob is not None:
        raise KnobError(f"{name} belongs to {knob.where}, not to {where}: change({knob.where}={{{name!r}: ...}})" if knob.where != "work" else f"{name} belongs to the work: change({name}=...)", [name])
    known = [k.id for k in KNOBS if where in (None, k.where)]
    flat = re.sub(r"[^a-z]", "", str(name).lower())
    near = difflib.get_close_matches(str(name), known, 3, 0.5) or [k for k in known if flat and flat in re.sub(r"[^a-z]", "", k + _BY_ID[k].name)][:3]
    raise KnobError(f"no knob {name!r}" + (f"; near it: {', '.join(near)}" if near else "") + f". {where or 'All'} has: {', '.join(known)}", near)


def value(knob: Knob, chip: Any, model: Optional[Mapping[str, Any]]) -> Any:
    """What this chip or this model has. None where it has no such thing."""
    from vlsr import study_machine
    if knob.where == "chip" and study_machine.is_tables(chip):
        table, name = study_machine.KNOBS.get(knob.id, (None, None))
        return chip["tables"][table][name] if table else None
    if knob.id in ("memory.bandwidth", "clock"):
        return None
    if knob.where == "chip":
        return knob.get(chip) if is_design(chip) else None
    return knob.get(model) if knob.where == "model" and model is not None else None


def values(chip: Any, model: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    found = {k.id: value(k, chip, model) for k in KNOBS if k.where in ("chip", "model")}
    return {k: v for k, v in found.items() if v is not None}


def edit(what: str, held: Mapping[str, Any], changes: Mapping[str, Any]) -> Dict[str, Any]:
    """A copy of the chip file (``what="chip"``) or of the config (``"model"``) with the knobs of ``changes`` set."""
    out = copy.deepcopy(dict(held))
    from vlsr import study_machine
    if what == "chip" and study_machine.is_tables(out):
        for name, new in changes.items():
            knob = find(name, what)
            if value(knob, held, held) is None:
                raise KnobError(f"{name}: a machine of tables has {', '.join(study_machine.KNOBS)}")
            table, name = study_machine.KNOBS[knob.id]
            out["tables"][table][name] = new if knob.id == "lanes" and isinstance(new, int) and new > 0 else knob.check(new)
        return out
    if what == "chip" and changes and not is_design(out):
        raise KnobError("this chip is published: its parts are not, so none of them can be changed by name. Start from one of our designs, such as nw45_vlsr_realistic, or bring a machine of your own (docs/YOUR_MACHINE.md)")
    for name, new in changes.items():
        knob = find(name, what)
        if value(knob, held, held) is None:
            raise KnobError(f"{name}: this {what} has no {knob.name}. It has: {', '.join(k.id for k in KNOBS if k.where == what and value(k, held, held) is not None)}")
        new = knob.check(new)
        if name == "layers.recurrent" and new > (most := _text(out)["num_hidden_layers"]):
            raise KnobError(f"layers.recurrent: {new} of {most} layers")
        knob.put(out, new)
    if not out.get(BESIDE, True):
        del out[BESIDE]
    return settle(out) if what == "chip" else out
