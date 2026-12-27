"""One-page chip spec (YAML) compiled onto VLSR' full hardware description.

A chip spec names a *base* (a technology-backed design of ours, or a published preset) and states what differs
from it in a few readable sections:

    chip: my_chip                          # name
    base: design:interposer_25d            # or preset:nvidia_a100_sxm4_80gb, or file:<path to a preset YAML>
    process: {node: nangate45}             # nangate45 / 45, or 7, 5, 3: predictive scaling (vlsr.node_scaling)
    die: {clock_ghz: derived, area_mm2: derived}
    compute:
      arrays: {count: 8, shape: derived, format: derived, weight_load: {rows_per_cycle: 16, mode: broadcast},
               fold: pipelined, accumulator: hand}
      vector: {lanes: 128}
      special_units: {pipelined_divider: {count: 64}, port_converters: {count: 128}, exp_unit: measured}
    memory: {sram: derived, hbm: {generation: hbm4, stacks: 2}}
    floorplan: {controller_length_mm: 7.25}          # optional
    package: {kind: interposer_25d, dies: 1, die_to_die: none, technology: derived}  # technology: a key of
                                                      # data/packaging/technologies.json (vlsr.package_technology)
    system: {chips: 1}
    choices: {weight_prefetch: auto}                  # auto | on | off (circuit/option choices)
    thermal: {mode: fixed, junction_c: 25}            # design bases: solved (HotSpot, default) | fixed (isothermal)
    overrides: {"memory.hbm.stream_efficiency": 0.84} # your own numbers, by path into the base (checked to exist)

Every field is either applied or refused with a ChipSpecError naming the field, why, and what is supported. Nothing
is silently ignored. ``compile_chip(spec)`` returns a :class:`CompiledChip` whose ``evaluate(model, batch, context)``
runs the full simulator at one point.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from vlsr._resources import resource_path
from vlsr.accuracy import alone

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parent
SCHEMA_VERSION = 1
TOP_KEYS = ("chip", "base", "process", "clock", "die", "compute", "memory", "floorplan", "package", "system",
            "choices", "thermal", "power", "overrides", "options", "notes", "schema", "blocks", "accuracy", "circuits")
DERIVED = (None, "derived")
BASE_KINDS = "design:<packaging example>, preset:<name>, file:<preset YAML>"
THERMAL_MODES = ("solved", "fixed")     # thermal.mode: the HotSpot coupled solve, or every die at junction_c
MAX_COUNT = 10**9                # numerical: a count above this is a typo, and overflows areas and powers
NODE_NM = (45, 7, 5, 3)          # process.node values a design base accepts (45 = the characterized library)


class ChipSpecError(ValueError):
    """A chip-spec field that is malformed or not supported for its base."""


def _err(path: str, why: str, supported: Optional[str] = None):
    msg = f"chip spec: {path}: {why}"
    if supported:
        msg += f" (supported: {supported})"
    raise ChipSpecError(msg)


def _keys(d: Any, path: str, allowed) -> dict:
    if d is None:
        return {}
    if not isinstance(d, Mapping):
        _err(path, f"expected a mapping, got {type(d).__name__}")
    extra = sorted(set(d) - set(allowed), key=str)
    if extra:
        import difflib
        near = difflib.get_close_matches(str(extra[0]), [str(a) for a in allowed], n=1)
        why = "unknown or unsupported field" + (f"; did you mean {near[0]!r}?" if near else "")
        _err(f"{path}.{extra[0]}" if path else str(extra[0]), why, ", ".join(sorted(map(str, allowed))))
    return dict(d)


def _hbm_device(hbm: Mapping[str, Any], tier: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """memory.hbm.pin_rate_gbps, stack_dice and die_gibit: another HBM4 stack on the same package."""
    stated = {k: hbm[k] for k in ("pin_rate_gbps", "stack_dice", "die_gibit") if hbm.get(k) not in DERIVED}
    if not stated:
        return {}
    rates = (tier or {}).get("rates") or {}
    if not str((tier or {}).get("technology", "")).startswith("hbm4") or "lane_rate_gbps" not in rates or not tier.get("stack_dice"):
        _err(f"memory.hbm.{next(iter(stated))}", "only a base whose HBM4 tier states its rates and stack_dice takes another stack")
    rate = stated.get("pin_rate_gbps")
    if rate is not None and (type(rate) not in (int, float) or not 4 <= rate <= 16):
        _err("memory.hbm.pin_rate_gbps", f"{rate!r}", "4 to 16 Gb/s (JESD270-4 starts at 8)")
    for key, allowed in (("stack_dice", (4, 8, 12, 16)), ("die_gibit", (24, 32))):
        if key in stated and (type(stated[key]) is not int or stated[key] not in allowed):
            _err(f"memory.hbm.{key}", f"{stated[key]!r}", ", ".join(map(str, allowed)))
    return {"hbm_device": stated}


def _whole(value: Any, path: str, what: str = "a positive whole number", minimum: int = 1) -> int:
    """A whole number of at least ``minimum``: an int, an integral float (8.0) or its decimal text ("8"). A fraction
    is refused rather than truncated, and so is a boolean."""
    n = None
    if isinstance(value, str) and re.fullmatch(r"\s*[+-]?[0-9]{1,18}\s*", value):
        n = int(value)
    elif type(value) is int:
        n = value
    elif type(value) is float and value.is_integer():      # is_integer is False for nan and inf
        n = int(value)
    if n is None or n < minimum or n > MAX_COUNT:
        _err(path, f"give {what}, got {_shown(value)}")
    return n


def _real(value: Any, path: str, what: str, *, above: float = 0.0, most: float = math.inf) -> float:
    """A finite number in (above, most]: an int, a float or its decimal text. Booleans, nan and inf are refused."""
    x = math.nan
    if not isinstance(value, bool) and isinstance(value, (int, float, str)):
        try:
            x = float(value)
        except (ValueError, OverflowError):
            pass
    if not (math.isfinite(x) and above < x <= most):
        _err(path, f"give {what}, got {_shown(value)}")
    return x


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _check_finite(value: Any, path: str):
    """No nan or inf anywhere in an override: every number that enters the hardware must be finite."""
    if isinstance(value, float) and not math.isfinite(value):
        _err(path, f"numbers must be finite, got {value}")
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_finite(v, f"{path}[{i}]")


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML that refuses a repeated key: plain YAML keeps the last one and silently drops the first."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge" or not isinstance(key_node, yaml.ScalarNode):
                continue
            if key_node.value in seen:
                raise yaml.constructor.ConstructorError(None, None, f"key {key_node.value!r} is given twice",
                                                        key_node.start_mark)
            seen.add(key_node.value)
        return super().construct_mapping(node, deep=deep)


def _read_yaml(path: Path) -> Any:
    from vlsr.safe_yaml import load

    try:
        return load(path.read_text(encoding="utf-8"), _UniqueKeyLoader)
    except (OSError, UnicodeDecodeError) as e:
        raise ChipSpecError(f"chip spec: cannot read {path}: {e}") from None
    except (yaml.YAMLError, ValueError, RecursionError) as e:
        raise ChipSpecError(f"chip spec: {path} is not valid YAML: {' '.join(str(e).split())}") from None


def load_spec(path_or_dict) -> dict:
    if isinstance(path_or_dict, Mapping):
        spec = dict(path_or_dict)
        src = spec.pop("_source", None)       # a spec loaded from a file keeps its folder for relative file: bases
    else:
        if not isinstance(path_or_dict, (str, Path)):
            raise ChipSpecError(f"chip spec: give a mapping or a YAML file path, got {type(path_or_dict).__name__}")
        src = Path(path_or_dict).expanduser()
        if not src.exists():
            catalog = resource_path("examples", "chips")
            names = sorted(p.stem for p in catalog.glob("*.yaml"))
            import difflib
            near = difflib.get_close_matches(src.stem, names, n=1)
            raise ChipSpecError(f"chip spec: file not found: {src}"
                                + (f"; did you mean {catalog / (near[0] + '.yaml')}?" if near else "")
                                + f" The catalog is examples/chips/README.md ({len(names)} specs in {catalog}).")
        spec = _read_yaml(src) or {}
        if not isinstance(spec, Mapping):
            raise ChipSpecError(f"chip spec: {src}: expected a mapping of chip-spec fields, got {type(spec).__name__}")
    spec = _keys(spec, "", TOP_KEYS)
    if "chip" not in spec or "base" not in spec:
        _err("chip/base", "a chip spec needs a name (chip:) and a base (base:)")
    # The name is a file and folder name (results/<chip>_<model>), so it may not climb out of the results folder.
    name = spec["chip"]
    if isinstance(name, bool) or not isinstance(name, (str, int, float)) or not str(name).strip() \
            or str(name).strip() in (".", "..") or len(str(name)) > 120 \
            or any(c in "/\\" or not c.isprintable() for c in str(name)):
        _err("chip", f"give a printable name of at most 120 characters without / or \\, got {_shown(name)}")
    if not isinstance(name, str):
        spec["chip"] = str(name)
    if not isinstance(spec["base"], str):
        _err("base", f"expected text, got {_shown(spec['base'])}", BASE_KINDS)
    if type(spec.get("schema", SCHEMA_VERSION)) is not int or spec.get("schema", SCHEMA_VERSION) != SCHEMA_VERSION:
        _err("schema", f"{_shown(spec['schema'])} is not a schema version this release reads", str(SCHEMA_VERSION))
    spec["_source"] = str(src) if src else None
    if spec.get("blocks") is not None:
        # Block cards (vlsr.chipspec.cards): files are read in now, so the spec hash covers their numbers.
        from vlsr.chipspec.cards import CardError, load_card
        if not isinstance(spec["blocks"], list):
            _err("blocks", "a list of block cards (inline mappings or YAML file paths)")
        try:
            spec["blocks"] = [{k: v for k, v in load_card(c, Path(src).parent if src else None).items() if k != "_file"}
                              for c in spec["blocks"]]
        except CardError as e:
            _err("blocks", str(e))
    return spec


def spec_hash(spec: Mapping[str, Any]) -> str:
    """Stable hash of everything that changes the simulated hardware (the base file's bytes included). The release number
    is not part of it: anchors carry their own format version (firstanswer.anchor_key)."""
    s = {k: v for k, v in spec.items() if k not in ("_source", "notes")}
    # The contraction mapper is not hardware: anchors carry it in their own key (firstanswer.anchor_key).
    if isinstance(s.get("options"), Mapping) and "mapper" in s["options"]:
        s["options"] = {k: v for k, v in s["options"].items() if k != "mapper"}
        if not s["options"]:
            s.pop("options")
    base = _base_path(spec)
    blob = json.dumps(s, sort_keys=True, default=str) + (base.read_text() if base and base.exists() else "")
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _base_path(spec) -> Optional[Path]:
    kind, _, name = str(spec["base"]).partition(":")
    if kind == "design":
        return resource_path("examples", "design", "packaging", f"{name}.yaml")
    if kind == "preset":
        for p in (PKG / "presets/hw" / f"{name}.yaml", PKG / "presets/hw/real" / f"{name}.yaml",
                  HERE / "bases" / f"{name}.yaml"):
            if p.exists():
                return p
        return PKG / "presets/hw/real" / f"{name}.yaml"
    if kind == "file":
        p = Path(name).expanduser()
        if not p.is_absolute() and spec.get("_source"):
            p = Path(spec["_source"]).parent / p
        return p
    _err("base", f"unknown base kind {kind!r}", BASE_KINDS)


def _set_path(d: dict, path: str, value, where: str):
    """Set a dotted path; list items are addressed by their 'name'. The path must already exist."""
    if not isinstance(path, str) or not path:
        _err(where, f"override paths are dotted names into the base, got {_shown(path)}")
    _check_finite(value, f"{where}.{path}")
    parts = path.split(".")
    cur = d
    for i, p in enumerate(parts):
        last = i == len(parts) - 1
        if isinstance(cur, list):
            hit = [x for x in cur if isinstance(x, dict) and x.get("name") == p]
            if not hit:
                _err(f"{where}.{path}", f"no item named {p!r} here",
                     ", ".join(str(x.get("name")) for x in cur if isinstance(x, dict)))
            if last:
                _err(f"{where}.{path}", "cannot replace a whole list item; set one of its fields")
            cur = hit[0]
            continue
        if not isinstance(cur, dict) or p not in cur:
            have = ", ".join(sorted(map(str, cur))) if isinstance(cur, dict) else type(cur).__name__
            _err(f"{where}.{path}", f"{p!r} does not exist in the base description", have)
        if last:
            # A section replaced by a value of another shape is refused here, by name, not deep in the evaluator.
            for shape, words in ((Mapping, "a mapping"), (list, "a list")):
                if isinstance(cur[p], shape) and not isinstance(value, shape):
                    _err(f"{where}.{path}", f"the base has {words} here, got {_shown(value)}; override one of its fields")
            cur[p] = value
        else:
            cur = cur[p]


@dataclass
class CompiledChip:
    spec: dict
    kind: str                      # "design" or "preset"
    base_path: Path
    hardware: dict                 # design: the design mapping's mutations are applied per point; preset: the dict
    design_edits: dict = field(default_factory=dict)
    summary: List[str] = field(default_factory=list)
    exclude_terms: tuple = ()      # options.exclude_terms: cost terms this chip's runs leave out (e.g. graph-mode launch)

    @property
    def mapper(self) -> str:
        """The contraction mapper this chip's runs use: options.mapper, else the default (the pinned AccelForge; a
        missing AccelForge falls back to the analytic mapper, vlsr.design.default_contraction_mapper)."""
        stated = (self.spec.get("options") or {}).get("mapper")
        if stated is not None:
            return stated
        from vlsr.design import default_contraction_mapper
        return default_contraction_mapper()

    @property
    def lowering(self) -> dict:
        """The effective lowering choices of this chip's runs (vlsr.engine_behaviour): the spec's choices over
        the engine defaults."""
        from vlsr.engine_behaviour import effective_choices
        return effective_choices({k: self.design_edits.get(k) for k in ("fp32_matmul_lowering", "gdn_qk_l2norm")})

    @property
    def name(self) -> str:
        return self.spec["chip"]

    @property
    def hash(self) -> str:
        return spec_hash(self.spec)

    def evaluate(self, model: str, batch: int, context: int, phase: str = "decode", keep_ops: bool = False,
                 exclude_terms=(), keep_result: bool = False) -> dict:
        """One full-simulator point. ``exclude_terms`` adds run-time exclusions (``("thermal",)`` = isothermal) to the
        spec's own ``options.exclude_terms``."""
        from vlsr.chipspec import runner
        return runner.evaluate(self, model, batch, context, phase, keep_ops=keep_ops, exclude_terms=exclude_terms,
                               keep_result=keep_result)


# ---------------------------------------------------------------- compilers

@alone
def compile_chip(path_or_spec) -> CompiledChip:
    spec = load_spec(path_or_spec)
    kind = str(spec["base"]).partition(":")[0]
    base = _base_path(spec)
    try:
        found = base is not None and base.is_file()
    except (OSError, ValueError):          # a name too long for the file system, or holding a null byte
        found = False
    if not found:
        near = _base_names(kind)
        _err("base", f"base file not found: {_shown(str(base))}", ", ".join(near) if near else None)
    chip = _compile_design(spec, base) if kind == "design" else _compile_preset(spec, base)
    chip.exclude_terms = _run_options(spec)
    return chip


def _base_names(kind: str) -> List[str]:
    folders = {"design": [resource_path("examples", "design", "packaging")],
               "preset": [PKG / "presets/hw", PKG / "presets/hw/real", HERE / "bases"]}.get(kind, [])
    return sorted(f"{kind}:{p.stem}" for folder in folders for p in folder.glob("*.yaml"))


def _run_options(spec) -> tuple:
    """``options: {exclude_terms: [...]}``: evaluator cost terms left out of every run of this chip (the evaluator's
    own options.exclude_terms, checked against its list)."""
    from vlsr.evaluate import EXCLUDABLE_TERMS
    opts = _keys(spec.get("options"), "options", ("exclude_terms", "mapper"))
    if opts.get("mapper") not in (None, "accelforge", "analytic"):
        _err("options.mapper", f"{opts['mapper']!r} is not a contraction mapper", "accelforge (default), analytic")
    terms = [] if opts.get("exclude_terms") is None else opts["exclude_terms"]
    if not isinstance(terms, (list, tuple)):
        _err("options.exclude_terms", "give a list of cost terms", ", ".join(EXCLUDABLE_TERMS))
    for t in terms:
        if t not in EXCLUDABLE_TERMS:
            _err("options.exclude_terms", f"{t!r} is not an excludable term", ", ".join(EXCLUDABLE_TERMS))
    return tuple(dict.fromkeys(terms))


DESIGN_COMPUTE = {"arrays": ("count", "shape", "format", "weight_load", "fold", "accumulator"),
                  "vector": ("lanes", "dividers", "banks_per_array"),
                  "special_units": ("pipelined_divider", "port_converters", "exp_unit", "sfu")}
# Removed units: named in the error a spec that still asks for one gets.
REMOVED_SPECIAL_UNITS = {
    "gdn_engine": "the memory-side gated-delta-rule engine was removed: VLSR models only general accelerator "
                  "hardware, and the Gated DeltaNet state update runs on the vector units; delete this key",
}


def _compile_design(spec, base: Path) -> CompiledChip:
    from vlsr.spec import load_yaml
    base_doc = load_yaml(base)
    hw = base_doc["hardware"]
    edits: Dict[str, Any] = {"package_kind": base.stem}
    notes = [f"base design {base.stem} ({base})"]
    proc = _keys(spec.get("process"), "process", ("node",))
    if isinstance(proc.get("node"), str) and (m := re.fullmatch(r"\s*([0-9]{1,3})\s*(nm)?\s*", proc["node"])):
        proc["node"] = int(m[1])           # "7nm", "7 nm" and "7" name the same node as 7
    if isinstance(proc.get("node"), bool) or proc.get("node") not in (None, "derived", "nangate45", "freepdk45", *NODE_NM):
        _err("process.node", f"{_shown(proc['node'])} is not available for design bases; the design library is NanGate45 / "
             "FreePDK45, scaled predictively to 7, 5 or 3 nm by vlsr.node_scaling", "nangate45, 45, 7, 5, 3")
    if proc.get("node") in NODE_NM and proc["node"] != 45:
        edits["node_nm"] = int(proc["node"])
        notes.append(f"process: {proc['node']} nm, PREDICTIVE scaling of the 45 nm blocks (vlsr.node_scaling)"
                     + ("; anchored on our routed ASAP7 blocks and the ASAP7 circuit port where characterized"
                        if proc["node"] == 7 else ""))
    clk = _keys(spec.get("clock"), "clock", ("basis",))
    if clk.get("basis") not in (None, "iso_45", "asap7_signoff", "asap5_estimate"):
        _err("clock.basis", f"{clk['basis']!r}", "iso_45, asap7_signoff, asap5_estimate")
    if clk.get("basis") == "asap5_estimate":
        from vlsr.accuracy import check
        if edits.get("node_nm") != 5 or check(spec.get("accuracy"), 5).get("node_chain") != "asap5":
            _err("clock.basis", "asap5_estimate needs process.node 5 and accuracy.node_chain: asap5", "iso_45")
        edits["clock_basis"] = "asap5_estimate"
        notes.append("clock: 0.67 of the ASAP7 sign-off periods, AN ASSUMPTION (vlsr.node_scaling.asap5), one shared clock set by the slowest block")
    if clk.get("basis") == "asap7_signoff":
        if edits.get("node_nm") != 7:
            _err("clock.basis", "asap7_signoff needs process.node 7 (the only node with routed sign-off)", "iso_45")
        edits["clock_basis"] = "asap7_signoff"
        notes.append("clock: ASAP7 sign-off periods (meshes and FPnew lane), one shared clock set by the slowest block")
    die = _keys(spec.get("die"), "die", ("area_mm2", "clock_ghz"))
    for k, v in die.items():
        if v not in DERIVED:
            _err(f"die.{k}", "derived from the process and floorplan for design bases (the clock is set by the routed "
                 "critical path); write 'derived'")
    comp = _keys(spec.get("compute"), "compute", DESIGN_COMPUTE)
    from vlsr import array_design                        # opt-in: shape, dataflow, weight_load.buffer / shift_chain
    installed = comp.get("arrays")
    if isinstance(installed, dict) and "in_use" in installed:       # opt-in: vlsr/chipspec/arrays_in_use.py
        installed = dict(installed)
        in_use = installed.pop("in_use")
        if in_use not in (None, "all", "best"):
            _err("compute.arrays.in_use", f"{in_use!r}", "all (default), best")
        if in_use == "best":
            edits["arrays_in_use"] = in_use
    if isinstance(installed, dict) and "sums_per_block" in installed:       # opt-in: vlsr/mappers/sum_readback.py
        installed = dict(installed)
        separate = installed.pop("sums_per_block")
        if separate != "best" and (type(separate) is not int or not 1 <= separate <= 8):
            _err("compute.arrays.sums_per_block", f"{separate!r}", "1 (default) to 8, or best")
        if separate != 1:
            edits["sums_per_block"] = separate
    if isinstance(installed, dict) and "sums_in" in installed:              # vlsr/mappers/sum_home.py
        from vlsr.mappers import sum_home
        installed = dict(installed)
        edits["sums_in"] = vars(sum_home.parse(installed.pop("sums_in"), _err)).copy()
    arr, opted = array_design.parse(installed, _err)
    if opted:
        edits["array_design"] = opted
    arr = _keys(arr, "compute.arrays", DESIGN_COMPUTE["arrays"])
    if arr.get("count") not in DERIVED:
        edits["array_count"] = _whole(arr["count"], "compute.arrays.count", "a positive whole number of arrays")
    for k in ("shape", "format"):
        if arr.get(k) not in DERIVED:
            _err(f"compute.arrays.{k}", "fixed by the routed array macro of this base; write 'derived'")
    wl = arr.get("weight_load")
    if wl not in DERIVED:
        wl = _keys(wl, "compute.arrays.weight_load", ("rows_per_cycle", "mode"))
        if wl.get("mode", "broadcast") != "broadcast":
            _err("compute.arrays.weight_load.mode", "only the measured broadcast write path exists", "broadcast")
        n = _whole(wl.get("rows_per_cycle", 16), "compute.arrays.weight_load.rows_per_cycle", "a whole number of rows")
        hand = json.loads((HERE / "data/ch4_hand_022.json").read_text())
        if str(n) not in hand["broadcast"]["area_mm2_per_array"]:
            _err("compute.arrays.weight_load.rows_per_cycle", f"{n} has no measured broadcast circuit",
                 ", ".join(sorted(hand["broadcast"]["area_mm2_per_array"], key=int)))
        edits["weight_load_rows"] = n
    if arr.get("fold") not in DERIVED:
        if arr["fold"] != "pipelined":
            _err("compute.arrays.fold", f"{arr['fold']!r} unsupported", "pipelined, derived")
        edits["fold_pipelined"] = True
    if arr.get("accumulator") not in DERIVED:
        if arr["accumulator"] != "hand":
            _err("compute.arrays.accumulator", f"{arr['accumulator']!r} unsupported", "hand, derived")
        edits["accumulator_hand"] = True
    vec = _keys(comp.get("vector"), "compute.vector", DESIGN_COMPUTE["vector"])
    if vec.get("lanes") not in DERIVED:
        lanes = _whole(vec["lanes"], "compute.vector.lanes", "a positive multiple of 128 lanes (whole FPnew banks)")
        if lanes % 128:
            _err("compute.vector.lanes", "must be a multiple of 128 (whole FPnew banks)")
        edits["vector_multiple"] = lanes // 128
    if vec.get("dividers") not in DERIVED:
        _err("compute.vector.dividers", "set by the FPnew bank (one iterative divide/sqrt unit per two lanes); add "
             "pipelined dividers under special_units instead")
    if vec.get("banks_per_array") not in DERIVED:
        n = vec["banks_per_array"]
        if type(n) is not int or not 1 <= n <= MAX_COUNT:
            _err("compute.vector.banks_per_array", "a positive whole number of vector banks per array "
                 "(the logic generator's vector_banks_per_array: each copy adds the array's whole vector bank, "
                 "its lanes, dividers, area and leakage)")
        edits["vector_banks_per_array"] = n
    for key, why in REMOVED_SPECIAL_UNITS.items():
        if isinstance(comp.get("special_units"), Mapping) and key in comp["special_units"]:
            _err(f"compute.special_units.{key}", why, ", ".join(DESIGN_COMPUTE["special_units"]))
    su = _keys(comp.get("special_units"), "compute.special_units", DESIGN_COMPUTE["special_units"])
    circ = json.loads((HERE / "data/circuits.json").read_text())
    vc = {}
    for key in ("pipelined_divider", "port_converters"):
        if su.get(key) not in (None, False):          # false, like leaving it out, installs none
            path = f"compute.special_units.{key}"
            c = _keys(su[key], path, ("count",))
            vc[key] = dict(circ[key], count=_whole(c.get("count"), f"{path}.count",
                                                   f"a positive whole number of units (omit {key} for none)"))
    if vc:
        edits["vector_circuits"] = vc
    if su.get("exp_unit") not in (None, False):
        if su["exp_unit"] != "measured":
            _err("compute.special_units.exp_unit", "only the measured exp unit exists", "measured")
        edits["exp_unit"] = True
    if su.get("sfu") not in (None, False):
        if su["sfu"] != "measured":
            _err("compute.special_units.sfu", "only the measured special-function unit exists (fp32 reciprocal and "
                 "reciprocal square root, one per FPnew bank: vlsr/chipspec/data/sfu.json)", "measured")
        edits["sfu"] = True
    mem = _keys(spec.get("memory"), "memory", ("sram", "hbm", "placement", "placement_order"))
    if mem.get("sram") not in DERIVED:
        _err("memory.sram", "the SRAM tiers are set by the base design; change them with overrides: "
             "'hardware.tiers.local.size' etc.")
    if mem.get("placement") not in (None, []):
        rules = mem["placement"]
        if not isinstance(rules, list) or any(not isinstance(r, Mapping) or set(r) != {"class", "level"}
                                              for r in rules):
            _err("memory.placement", "a list of {class: <tensor class>, level: <tier name>} rules "
                 "(the design's placement: section)")
        edits["placement"] = [dict(r) for r in rules]
    if mem.get("placement_order") is not None:          # opt-in: vlsr/working_room.py
        from vlsr.working_room import ORDERS
        if mem["placement_order"] not in ORDERS:
            _err("memory.placement_order", f"{mem['placement_order']!r}", "state_first (default), faster")
        if mem["placement_order"] != ORDERS[0]:
            edits["placement_order"] = mem["placement_order"]
    hbm = _keys(mem.get("hbm"), "memory.hbm", ("generation", "stacks", "bank_mapping", "wide_io", "column_spacing",
                                               "controller_slice", "timing", "pin_rate_gbps", "stack_dice", "die_gibit"))
    tier = next((t for t in hw["tiers"] if t["name"] == "hbm"), None)
    if hbm:
        if tier is None:
            _err("memory.hbm", "the base design has no HBM tier")
        gen = hbm.get("generation")
        if gen not in DERIVED and (not gen or not isinstance(gen, str)):
            _err("memory.hbm.generation", f"expected a generation name, got {_shown(gen)}", str(tier.get("technology")))
        if gen not in DERIVED and not str(tier.get("technology", "")).startswith(str(gen)):
            _err("memory.hbm.generation", f"the base's HBM is {tier.get('technology')!r}; another generation needs "
                 "its own characterized tier", str(tier.get("technology")))
        if hbm.get("stacks") not in DERIVED:
            edits["hbm_stacks"] = _whole(hbm["stacks"], "memory.hbm.stacks", "a positive whole number of stacks")
        for key in ("bank_mapping", "wide_io"):
            # Stacked-DRAM knobs of the HBM tier (vlsr.stacked_delivery, vlsr.wide_io); the fabric
            # compiler checks them against the packaging design's attachment.
            if hbm.get(key) is not None:
                edits[f"hbm_{key}"] = copy.deepcopy(hbm[key])
        from vlsr.hbm_knobs import COLUMN_SPACING, CONTROLLER_SLICES
        for key, allowed, default in (("column_spacing", COLUMN_SPACING, "design_budget"),
                                      ("controller_slice", CONTROLLER_SLICES, "litedram_1x")):
            v = hbm.get(key)
            if v in DERIVED or v == default:
                continue
            if v not in allowed:
                _err(f"memory.hbm.{key}", f"{v!r}", ", ".join(allowed))
            edits[f"hbm_{key}"] = v
    edits.update(_hbm_device(hbm, tier))
    if hbm.get("timing") not in (None, "derived", "closed_form"):         # opt-in: HBM4 service from stored Ramulator runs
        from vlsr.accuracy import OPTIONS
        if hbm["timing"] not in OPTIONS["hbm_timing"][0]:
            _err("memory.hbm.timing", f"{hbm['timing']!r}", "closed_form, " + ", ".join(OPTIONS["hbm_timing"][0]))
        edits["accuracy"] = {"hbm_timing": hbm["timing"]}
    fp = _keys(spec.get("floorplan"), "floorplan", ("controller_length_mm", "bus_clock_ratio", "outline_mm"))
    if fp.get("bus_clock_ratio") not in DERIVED and fp["bus_clock_ratio"] != 1:
        from vlsr.bus_clock import ROWS
        if type(fp["bus_clock_ratio"]) not in (int, float) or fp["bus_clock_ratio"] not in ROWS:
            _err("floorplan.bus_clock_ratio", f"{fp['bus_clock_ratio']!r} is not characterized", ", ".join(map(str, ROWS)))
        edits["bus_clock_ratio"] = int(fp["bus_clock_ratio"])
    if fp.get("outline_mm") not in DERIVED:
        from vlsr.bus_edge import checked_outline
        try:
            edits["outline_mm"] = list(checked_outline(fp["outline_mm"], "floorplan.outline_mm"))
        except ValueError as error:
            raise ChipSpecError(str(error)) from error
    if fp.get("controller_length_mm") not in DERIVED:
        edits["controller_length_mm"] = _real(fp["controller_length_mm"], "floorplan.controller_length_mm",
                                              "a positive length in mm")
    pkg = _keys(spec.get("package"), "package", ("kind", "dies", "die_to_die", "technology"))
    if pkg.get("technology") not in DERIVED:
        from vlsr import package_technology
        if pkg["technology"] not in package_technology.keys():
            _err("package.technology", f"no package technology {pkg['technology']!r}",
                 ", ".join(package_technology.keys()))
        edits["package_technology"] = pkg["technology"]
    if pkg.get("kind") not in DERIVED and pkg["kind"] != base.stem:
        kinds = sorted(p.stem for p in base.parent.glob("*.yaml"))
        if pkg["kind"] not in kinds:
            _err("package.kind", f"no packaging design {_shown(pkg['kind'])}", ", ".join(kinds))
        edits["package_kind"] = pkg["kind"]
    if pkg.get("dies") not in (None, "derived", 1):
        _err("package.dies", "multi-die packages are compiled from their packaging design (package.kind)")
    if pkg.get("die_to_die") not in (None, "derived", "none"):
        _err("package.die_to_die", "set by the packaging design (package.kind)")
    sysd = _keys(spec.get("system"), "system", ("chips", "scale_up"))
    if sysd.get("chips") not in (None, "derived", 1) or sysd.get("scale_up") not in (None, "derived", "none"):
        _err("system", "chip specs v1 compile single-chip systems; use `vlsr design` with a system: section for "
             "multi-chip runs")
    ch = _keys(spec.get("choices"), "choices", ("weight_prefetch", "sampling", "fp32_matmul_lowering", "gdn_qk_l2norm",
                                                "attention_folds", "score_buffers", "recurrent_replay_window", "recurrent_replay_products", "epilogue"))
    products = ch.get("recurrent_replay_products")
    if products not in (None, "vector", "matrix"):
        _err("choices.recurrent_replay_products", f"{products!r}", "vector (default), matrix")
    if ch.get("recurrent_replay_window") is not None:       # opt-in: ReplaySSM decode (docs/OPEN_MIXERS.md); the products' place matters only with it
        edits["recurrent_replay_window"] = _whole(ch["recurrent_replay_window"], "choices.recurrent_replay_window", "a whole number of steps, at least 1")
        edits["recurrent_replay_products"] = products or "vector"
    if ch.get("epilogue") is not None:              # opt-in: vlsr/epilogue.py
        from vlsr.epilogue import CHOICES
        if ch["epilogue"] not in CHOICES:
            _err("choices.epilogue", f"{ch['epilogue']!r}", "fused (default), faster")
        if ch["epilogue"] != CHOICES[0]:
            edits["epilogue"] = ch["epilogue"]
    if ch.get("attention_folds") is not None:       # opt-in: vlsr/mappers/online_stripes.py
        if ch["attention_folds"] not in ("single_stripe", "overlapped"):
            _err("choices.attention_folds", f"{ch['attention_folds']!r}", "single_stripe (default), overlapped")
        edits["attention_folds"] = ch["attention_folds"]
    if ch.get("score_buffers") is not None:         # opt-in: vlsr/mappers/score_buffers.py
        if ch["score_buffers"] not in ("separate", "in_place"):
            _err("choices.score_buffers", f"{ch['score_buffers']!r}", "separate (default), in_place")
        edits["score_buffers"] = ch["score_buffers"]
    if ch.get("gdn_qk_l2norm") not in (None, "in_kernel", "separate_pass"):
        _err("choices.gdn_qk_l2norm", f"{ch['gdn_qk_l2norm']!r}",
             "in_kernel (default), separate_pass (reproduces runs before Dec 20 2026)")
    if ch.get("gdn_qk_l2norm") == "separate_pass":
        edits["gdn_qk_l2norm"] = "separate_pass"
    if ch.get("fp32_matmul_lowering") not in (None, "dtype", "legacy_resplit"):
        _err("choices.fp32_matmul_lowering", f"{ch['fp32_matmul_lowering']!r}",
             "dtype (default), legacy_resplit (reproduces runs before Dec 20 2026)")
    if ch.get("fp32_matmul_lowering") == "legacy_resplit":
        edits["fp32_matmul_lowering"] = "legacy_resplit"
    if ch.get("sampling") not in (None, "greedy", "streaming", "gumbel_max"):
        _err("choices.sampling", f"{ch['sampling']!r}", "greedy, streaming, gumbel_max")
    if ch.get("sampling"):
        edits["sampling"] = ch["sampling"]
    pf = ch.get("weight_prefetch", "off")
    if pf not in ("auto", "on", "off"):
        _err("choices.weight_prefetch", f"{pf!r}", "auto, on, off")
    edits["weight_prefetch"] = pf in ("auto", "on")
    pw = _keys(spec.get("power"), "power", ("clock_gating", "power_gating", "dvfs", "dram_states"))
    # YAML reads a bare `off` as false: take it as the word the field means.
    pw = {k: ("off" if v is False else v) for k, v in pw.items()}
    if pw.get("dram_states") not in (None, "off", "hbm2_sim", "hbm3_tutorial", "ddr5_datasheet"):
        _err("power.dram_states", f"{pw['dram_states']!r} (no public HBM3/4 power-down or self-refresh current: "
             "each choice is a labelled estimate, data/power_modes.json)", "off, hbm2_sim, hbm3_tutorial, ddr5_datasheet")
    if pw.get("clock_gating") not in (None, "off", "arrays", "arrays+vector", "vector"):
        _err("power.clock_gating", f"{pw['clock_gating']!r}", "off, arrays, vector, arrays+vector")
    if pw.get("power_gating") not in (None, "off", "race_to_idle"):
        _err("power.power_gating", f"{pw['power_gating']!r}", "off, race_to_idle")
    if pw.get("dvfs") not in (None, "off", "array_kernels"):
        _err("power.dvfs", f"{pw['dvfs']!r}", "off, array_kernels")
    if pw.get("power_gating") == "race_to_idle" and pw.get("dvfs") == "array_kernels":
        _err("power.dvfs", "the engine's array power modes are one or the other per run", "off")
    gated = pw.get("power_gating") == "race_to_idle" or pw.get("dvfs") == "array_kernels"
    if gated and pw.get("clock_gating") == "off":
        what = "power.power_gating: race_to_idle" if pw.get("power_gating") == "race_to_idle" else "power.dvfs: array_kernels"
        _err("power.clock_gating", f"'off' contradicts {what}: power gating and DVFS of the arrays sit on top of their "
             "clock gating. Set power.clock_gating: arrays (or arrays+vector), or leave it out and it comes with them",
             "arrays, arrays+vector")
    if gated and "arrays" not in str(pw.get("clock_gating")):
        # power gating and DVFS of the arrays sit on top of their clock gating: it comes with them
        pw = {**pw, "clock_gating": "arrays+vector" if pw.get("clock_gating") == "vector" else "arrays"}
    if pw:
        edits["power"] = {k: v for k, v in pw.items() if v not in (None, "off")}
    th = _keys(spec.get("thermal"), "thermal", ("mode", "junction_c"))
    mode = th.get("mode", "solved")
    if mode not in THERMAL_MODES:
        _err("thermal.mode", f"{mode!r}", "solved (the HotSpot coupled solve), fixed (every die at junction_c)")
    if mode == "fixed":
        tj = th.get("junction_c")
        if type(tj) not in (int, float):
            _err("thermal.junction_c", "fixed mode needs a junction temperature in C")
        edits["fixed_junction_c"] = _real(tj, "thermal.junction_c", "a finite temperature in C above absolute zero",
                                          above=-273.15)
    elif "junction_c" in th:
        _err("thermal.junction_c", "only fixed mode takes a junction temperature")
    if spec.get("accuracy"):                         # opt-in corrections: vlsr/accuracy.py
        from vlsr.accuracy import check, node_of
        try:
            edits["accuracy"] = {**edits.get("accuracy", {}), **check(spec["accuracy"], node_of(spec))}
        except ValueError as e:
            raise ChipSpecError(f"chip spec: {e}") from e
    if spec.get("circuits") is not None:             # somebody's circuits in place of the base's: vlsr/circuit_parts.py
        edits["circuits"] = _circuits(spec["circuits"])
    over = _overrides(spec)
    probe = copy.deepcopy(base_doc)
    for path, v in over.items():
        _set_path(probe, path, v, "overrides")      # checked now, applied per point
    edits["overrides"] = over
    if spec.get("blocks"):
        from vlsr.chipspec.cards import CardError, design_assertions
        try:
            edits["asserted"] = design_assertions(spec["blocks"])
        except CardError as e:
            _err("blocks", str(e))
        notes.append(f"{len(spec['blocks'])} block card(s): {len(edits['asserted'])} user-supplied numbers, asserted")
    notes.append("edits: " + json.dumps({k: v for k, v in edits.items() if k != "vector_circuits"}, default=str))
    return CompiledChip(spec, "design", base, hw, edits, notes)


def _circuits(section) -> Dict[str, Any]:
    from vlsr.circuit_parts import PartError, check
    try:
        return check(section)
    except PartError as e:
        raise ChipSpecError(f"chip spec: {e}") from e


def _overrides(spec) -> Dict[str, Any]:
    over = spec.get("overrides")
    return _keys(over, "overrides", list(over) if isinstance(over, Mapping) else ())


def _compile_preset(spec, base: Path) -> CompiledChip:
    from vlsr.spec import load_yaml
    if set(spec.get("accuracy") or {}) - {"hbm_data"}:
        _err("accuracy", "these corrections apply to chips built from a design base, not to a measured preset (which takes hbm_data alone)")
    d = load_yaml(base)
    if "extends" in d:
        # A system file that extends a preset (e.g. examples/systems/*_vllm_graph.yaml): resolve it the way the
        # evaluator does, so every field of the merged description is addressable by the knobs and overrides.
        from vlsr.design import _hardware
        d = _hardware(str(base.resolve()), base.resolve().parent)
    notes = [f"base preset {d.get('name')} ({base})"]
    proc = _keys(spec.get("process"), "process", ("node",))
    if proc.get("node") not in DERIVED:
        _err("process.node", "a published part's process is fixed by its preset; write 'derived'")
    if _keys(spec.get("clock"), "clock", ("basis",)).get("basis") not in (None, "iso_45"):
        _err("clock.basis", "a published part's clock is its own", "iso_45")
    die = _keys(spec.get("die"), "die", ("area_mm2", "clock_ghz"))
    if die.get("area_mm2") not in DERIVED:
        _err("die.area_mm2", "area does not enter a preset's timing; write 'derived'")
    if die.get("clock_ghz") not in DERIVED:
        f = _real(die["clock_ghz"], "die.clock_ghz", "a positive clock in GHz")
        for u in d["compute"]:
            u["freq_ghz"] = f
        notes.append(f"all compute units at {f} GHz")
    comp = _keys(spec.get("compute"), "compute", ("arrays", "vector", "special_units"))
    arr = _keys(comp.get("arrays"), "compute.arrays", ("count", "shape", "format"))
    if arr.get("count") not in DERIVED:
        n = _whole(arr["count"], "compute.arrays.count", "a positive whole number of SMs / cores")
        for u in d["compute"]:
            u["count"] = n
        notes.append(f"{n} SMs / cores per unit")
    for k in ("shape", "format"):
        if arr.get(k) not in DERIVED:
            _err(f"compute.arrays.{k}", "fixed by the preset's tensor unit; override a field with overrides: "
                 "'compute.<unit>.shape'")
    for k in ("vector", "special_units"):
        if comp.get(k) not in (None, {}):
            _err(f"compute.{k}", "not a knob of a GPU-class preset; use overrides on the preset's units")
    mem = _keys(spec.get("memory"), "memory", ("sram", "hbm"))
    if mem.get("sram") not in DERIVED:
        _err("memory.sram", "use overrides: 'memory.<level>.capacity'")
    hbm = _keys(mem.get("hbm"), "memory.hbm", ("generation", "stacks", "bandwidth", "capacity", "stream_efficiency"))
    lvl = next((m for m in d["memory"] if m["name"] in ("hbm", "hbm3", "hbm3e")), None)
    for k, field_ in (("bandwidth", "bandwidth"), ("capacity", "capacity"), ("stream_efficiency", "stream_efficiency")):
        if hbm.get(k) not in DERIVED:
            if lvl is None:
                _err(f"memory.hbm.{k}", "the base has no HBM level")
            from vlsr.spec import parse_bandwidth, parse_bytes
            if k == "stream_efficiency":
                lvl[field_] = _real(hbm[k], "memory.hbm.stream_efficiency",
                                    "a fraction of the peak bandwidth above 0 and at most 1", most=1.0)
                continue
            try:
                amount = (parse_bandwidth if k == "bandwidth" else parse_bytes)(hbm[k])
            except ValueError as e:
                _err(f"memory.hbm.{k}", str(e))
            if not (math.isfinite(amount) and amount > 0):
                _err(f"memory.hbm.{k}", f"must be positive and finite, got {_shown(hbm[k])}")
            lvl[field_] = hbm[k]
            if k == "bandwidth" and "shared_ceiling_bytes_per_s" in lvl:
                lvl["shared_ceiling_bytes_per_s"] = amount
    for k in ("generation", "stacks"):
        if hbm.get(k) not in DERIVED:
            _err(f"memory.hbm.{k}", "a preset's HBM is set by bandwidth and capacity; write those instead")
    if spec.get("floorplan") not in (None, {}):
        _err("floorplan", "presets carry no floorplan")
    if spec.get("thermal") not in (None, {}):
        _err("thermal", "a preset's thermal model is its own; thermal modes apply to design bases")
    pkg = _keys(spec.get("package"), "package", ("kind", "dies", "die_to_die", "technology"))
    if any(v not in DERIVED for v in pkg.values()):
        _err("package", "fixed by the preset; write 'derived' (package.technology needs a packaging design base, "
             "whose attachments carry it)")
    sysd = _keys(spec.get("system"), "system", ("chips", "scale_up"))
    if sysd.get("chips") not in (None, "derived", 1) or sysd.get("scale_up") not in (None, "derived", "none"):
        _err("system", "chip specs v1 compile single-chip runs; the preset's system: section is kept for collectives")
    ch = _keys(spec.get("choices"), "choices", ())
    if spec.get("accuracy"):
        from vlsr import accuracy, dram_published_energy
        try:
            notes += [dram_published_energy.on_a_published_chip(d, asked) for asked in accuracy.check(spec["accuracy"]).values()]
        except ValueError as e:
            raise ChipSpecError(f"chip spec: {e}") from e
    over = _overrides(spec)
    for path, v in over.items():
        _set_path(d, path, v, "overrides")
    if over:
        notes.append(f"{len(over)} override(s): " + ", ".join(over))
    if spec.get("circuits") is not None:
        from vlsr.circuit_parts import PartError, on_a_published_chip
        try:
            notes += on_a_published_chip(d, _circuits(spec["circuits"]))
        except PartError as e:
            raise ChipSpecError(f"chip spec: {e}") from e
    if spec.get("blocks"):
        from vlsr.chipspec.cards import CardError, apply_to_preset
        try:
            notes += apply_to_preset(d, spec["blocks"])
        except CardError as e:
            _err("blocks", str(e))
    return CompiledChip(spec, "preset", base, d, {}, notes)
