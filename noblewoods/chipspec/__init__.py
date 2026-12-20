"""One-page chip spec (YAML) compiled onto Noble Woods' full hardware description.

A chip spec names a *base* (a technology-backed design of ours, or a published preset) and states what differs
from it in a few readable sections:

    chip: my_chip                          # name
    base: design:interposer_25d            # or preset:nvidia_a100_sxm4_80gb, or file:<path to a preset YAML>
    process: {node: nangate45}             # checked against the base; not a free knob
    die: {clock_ghz: derived, area_mm2: derived}
    compute:
      arrays: {count: 8, shape: derived, format: derived, weight_load: {rows_per_cycle: 16, mode: broadcast},
               fold: pipelined, accumulator: hand}
      vector: {lanes: 128}
      special_units: {pipelined_divider: {count: 64}, port_converters: {count: 128}, exp_unit: measured}
    memory: {sram: derived, hbm: {generation: hbm4, stacks: 2}}
    floorplan: {controller_length_mm: 7.25}          # optional
    package: {kind: interposer_25d, dies: 1, die_to_die: none}
    system: {chips: 1}
    choices: {weight_prefetch: auto}                  # auto | on | off (circuit/option choices)
    overrides: {"memory.hbm.stream_efficiency": 0.84} # your own numbers, by path into the base (checked to exist)

Every field is either applied or refused with a ChipSpecError naming the field, why, and what is supported. Nothing
is silently ignored. ``compile_chip(spec)`` returns a :class:`CompiledChip` whose ``evaluate(model, batch, context)``
runs the full simulator at one point.
"""
from __future__ import annotations

import copy
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parent
SCHEMA_VERSION = 1
TOP_KEYS = ("chip", "base", "process", "die", "compute", "memory", "floorplan", "package", "system", "choices",
            "overrides", "notes", "schema")
DERIVED = (None, "derived")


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
    extra = sorted(set(d) - set(allowed))
    if extra:
        _err(f"{path}.{extra[0]}" if path else extra[0], "unknown or unsupported field", ", ".join(sorted(allowed)))
    return dict(d)


def load_spec(path_or_dict) -> dict:
    if isinstance(path_or_dict, Mapping):
        spec = dict(path_or_dict)
        src = None
    else:
        src = Path(path_or_dict).expanduser()
        if not src.exists():
            raise ChipSpecError(f"chip spec: file not found: {src}")
        spec = yaml.safe_load(src.read_text()) or {}
    spec = _keys(spec, "", TOP_KEYS)
    if "chip" not in spec or "base" not in spec:
        _err("chip/base", "a chip spec needs a name (chip:) and a base (base:)")
    spec["_source"] = str(src) if src else None
    return spec


def spec_hash(spec: Mapping[str, Any]) -> str:
    """Stable hash of everything that changes the simulated hardware (the base file's bytes included)."""
    s = {k: v for k, v in spec.items() if k not in ("_source", "notes")}
    base = _base_path(spec)
    blob = json.dumps(s, sort_keys=True, default=str) + (base.read_text() if base and base.exists() else "")
    import noblewoods
    blob += getattr(noblewoods, "__version__", "")
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _base_path(spec) -> Optional[Path]:
    kind, _, name = str(spec["base"]).partition(":")
    if kind == "design":
        return REPO / "examples/design/packaging" / f"{name}.yaml"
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
    _err("base", f"unknown base kind {kind!r}", "design:<packaging example>, preset:<name>, file:<preset YAML>")


def _set_path(d: dict, path: str, value, where: str):
    """Set a dotted path; list items are addressed by their 'name'. The path must already exist."""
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

    @property
    def name(self) -> str:
        return self.spec["chip"]

    @property
    def hash(self) -> str:
        return spec_hash(self.spec)

    def evaluate(self, model: str, batch: int, context: int, phase: str = "decode", keep_ops: bool = False) -> dict:
        from noblewoods.chipspec import runner
        return runner.evaluate(self, model, batch, context, phase, keep_ops=keep_ops)


# ---------------------------------------------------------------- compilers

def compile_chip(path_or_spec) -> CompiledChip:
    spec = load_spec(path_or_spec)
    kind = str(spec["base"]).partition(":")[0]
    base = _base_path(spec)
    if base is None or not base.exists():
        _err("base", f"base file not found: {base}")
    if kind == "design":
        return _compile_design(spec, base)
    return _compile_preset(spec, base)


DESIGN_COMPUTE = {"arrays": ("count", "shape", "format", "weight_load", "fold", "accumulator"),
                  "vector": ("lanes", "dividers"),
                  "special_units": ("pipelined_divider", "port_converters", "exp_unit")}


def _compile_design(spec, base: Path) -> CompiledChip:
    from noblewoods.spec import load_yaml
    base_doc = load_yaml(base)
    hw = base_doc["hardware"]
    edits: Dict[str, Any] = {"package_kind": base.stem}
    notes = [f"base design {base.stem} ({base})"]
    proc = _keys(spec.get("process"), "process", ("node",))
    if proc.get("node") not in (None, "derived", "nangate45", "freepdk45"):
        _err("process.node", f"{proc['node']!r} is not available for design bases; the design library is NanGate45 / "
             "FreePDK45 (a process change is a characterization run, not a spec edit)", "nangate45")
    die = _keys(spec.get("die"), "die", ("area_mm2", "clock_ghz"))
    for k, v in die.items():
        if v not in DERIVED:
            _err(f"die.{k}", "derived from the process and floorplan for design bases (the clock is set by the routed "
                 "critical path); write 'derived'")
    comp = _keys(spec.get("compute"), "compute", DESIGN_COMPUTE)
    arr = _keys(comp.get("arrays"), "compute.arrays", DESIGN_COMPUTE["arrays"])
    if arr.get("count") not in DERIVED:
        n = int(arr["count"])
        if n < 1:
            _err("compute.arrays.count", "must be >= 1")
        edits["array_count"] = n
    for k in ("shape", "format"):
        if arr.get(k) not in DERIVED:
            _err(f"compute.arrays.{k}", "fixed by the routed array macro of this base; write 'derived'")
    wl = arr.get("weight_load")
    if wl not in DERIVED:
        wl = _keys(wl, "compute.arrays.weight_load", ("rows_per_cycle", "mode"))
        if wl.get("mode", "broadcast") != "broadcast":
            _err("compute.arrays.weight_load.mode", "only the measured broadcast write path exists", "broadcast")
        n = int(wl.get("rows_per_cycle", 16))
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
        lanes = int(vec["lanes"])
        if lanes % 128:
            _err("compute.vector.lanes", "must be a multiple of 128 (whole FPnew banks)")
        edits["vector_multiple"] = lanes // 128
    if vec.get("dividers") not in DERIVED:
        _err("compute.vector.dividers", "set by the FPnew bank (one iterative divider per two lanes); add pipelined "
             "dividers under special_units instead")
    if "gdn_engine" in (comp.get("special_units") or {}):
        _err("compute.special_units.gdn_engine", "the memory-side gated-delta-rule engine was removed: Noble Woods "
             "models only general accelerator hardware, and the Gated DeltaNet state update runs on the vector units; "
             "delete this key", ", ".join(DESIGN_COMPUTE["special_units"]))
    su = _keys(comp.get("special_units"), "compute.special_units", DESIGN_COMPUTE["special_units"])
    circ = json.loads((HERE / "data/circuits.json").read_text())
    vc = {}
    for key, name in (("pipelined_divider", "pipelined_divider"), ("port_converters", "port_converters")):
        if su.get(key):
            c = _keys(su[key], f"compute.special_units.{key}", ("count",))
            vc[name] = dict(circ[name], count=int(c["count"]))
    if vc:
        edits["vector_circuits"] = vc
    if su.get("exp_unit") not in (None, False):
        if su["exp_unit"] != "measured":
            _err("compute.special_units.exp_unit", "only the measured exp unit exists", "measured")
        edits["exp_unit"] = True
    mem = _keys(spec.get("memory"), "memory", ("sram", "hbm"))
    if mem.get("sram") not in DERIVED:
        _err("memory.sram", "the SRAM tiers are set by the base design; change them with overrides: "
             "'hardware.tiers.local.size' etc.")
    hbm = _keys(mem.get("hbm"), "memory.hbm", ("generation", "stacks"))
    tier = next((t for t in hw["tiers"] if t["name"] == "hbm"), None)
    if hbm:
        if tier is None:
            _err("memory.hbm", "the base design has no HBM tier")
        gen = hbm.get("generation")
        if gen not in DERIVED and not str(tier.get("technology", "")).startswith(str(gen)):
            _err("memory.hbm.generation", f"the base's HBM is {tier.get('technology')!r}; another generation needs "
                 "its own characterized tier", str(tier.get("technology")))
        if hbm.get("stacks") not in DERIVED:
            edits["hbm_stacks"] = int(hbm["stacks"])
    fp = _keys(spec.get("floorplan"), "floorplan", ("controller_length_mm",))
    if fp.get("controller_length_mm") not in DERIVED:
        edits["controller_length_mm"] = float(fp["controller_length_mm"])
    pkg = _keys(spec.get("package"), "package", ("kind", "dies", "die_to_die"))
    if pkg.get("kind") not in DERIVED and pkg["kind"] != base.stem:
        alt = base.parent / f"{pkg['kind']}.yaml"
        if not alt.exists():
            _err("package.kind", f"no packaging design {pkg['kind']!r}",
                 ", ".join(sorted(p.stem for p in base.parent.glob("*.yaml"))))
        edits["package_kind"] = pkg["kind"]
    if pkg.get("dies") not in (None, "derived", 1):
        _err("package.dies", "multi-die packages are compiled from their packaging design (package.kind)")
    if pkg.get("die_to_die") not in (None, "derived", "none"):
        _err("package.die_to_die", "set by the packaging design (package.kind)")
    sysd = _keys(spec.get("system"), "system", ("chips", "scale_up"))
    if sysd.get("chips") not in (None, "derived", 1) or sysd.get("scale_up") not in (None, "derived", "none"):
        _err("system", "chip specs v1 compile single-chip systems; use `noblewoods design` with a system: section for "
             "multi-chip runs")
    ch = _keys(spec.get("choices"), "choices", ("weight_prefetch",))
    pf = ch.get("weight_prefetch", "off")
    if pf not in ("auto", "on", "off"):
        _err("choices.weight_prefetch", f"{pf!r}", "auto, on, off")
    edits["weight_prefetch"] = pf in ("auto", "on")
    over = _keys(spec.get("overrides"), "overrides", list((spec.get("overrides") or {}).keys()))
    probe = copy.deepcopy(base_doc)
    for path, v in over.items():
        _set_path(probe, path, v, "overrides")      # checked now, applied per point
    edits["overrides"] = over
    notes.append("edits: " + json.dumps({k: v for k, v in edits.items() if k != "vector_circuits"}, default=str))
    return CompiledChip(spec, "design", base, hw, edits, notes)


def _compile_preset(spec, base: Path) -> CompiledChip:
    from noblewoods.spec import load_yaml
    d = load_yaml(base)
    notes = [f"base preset {d.get('name')} ({base})"]
    proc = _keys(spec.get("process"), "process", ("node",))
    if proc.get("node") not in DERIVED:
        _err("process.node", "a published part's process is fixed by its preset; write 'derived'")
    die = _keys(spec.get("die"), "die", ("area_mm2", "clock_ghz"))
    if die.get("area_mm2") not in DERIVED:
        _err("die.area_mm2", "area does not enter a preset's timing; write 'derived'")
    if die.get("clock_ghz") not in DERIVED:
        f = float(die["clock_ghz"])
        for u in d["compute"]:
            u["freq_ghz"] = f
        notes.append(f"all compute units at {f} GHz")
    comp = _keys(spec.get("compute"), "compute", ("arrays", "vector", "special_units"))
    arr = _keys(comp.get("arrays"), "compute.arrays", ("count", "shape", "format"))
    if arr.get("count") not in DERIVED:
        n = int(arr["count"])
        for u in d["compute"]:
            u["count"] = n
        notes.append(f"{n} SMs / cores per unit")
    for k in ("shape", "format"):
        if arr.get(k) not in DERIVED:
            _err(f"compute.arrays.{k}", "fixed by the preset's tensor unit; override a field with overrides: "
                 "'compute.<unit>.shape'")
    for k in ("vector", "special_units"):
        if comp.get(k):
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
            lvl[field_] = hbm[k]
            if k == "bandwidth" and "shared_ceiling_bytes_per_s" in lvl:
                from noblewoods.spec import parse_bandwidth
                lvl["shared_ceiling_bytes_per_s"] = parse_bandwidth(hbm[k])
    for k in ("generation", "stacks"):
        if hbm.get(k) not in DERIVED:
            _err(f"memory.hbm.{k}", "a preset's HBM is set by bandwidth and capacity; write those instead")
    if spec.get("floorplan"):
        _err("floorplan", "presets carry no floorplan")
    pkg = _keys(spec.get("package"), "package", ("kind", "dies", "die_to_die"))
    if any(v not in DERIVED for v in pkg.values()):
        _err("package", "fixed by the preset; write 'derived'")
    sysd = _keys(spec.get("system"), "system", ("chips", "scale_up"))
    if sysd.get("chips") not in (None, "derived", 1) or sysd.get("scale_up") not in (None, "derived", "none"):
        _err("system", "chip specs v1 compile single-chip runs; the preset's system: section is kept for collectives")
    ch = _keys(spec.get("choices"), "choices", ())
    over = _keys(spec.get("overrides"), "overrides", list((spec.get("overrides") or {}).keys()))
    for path, v in over.items():
        _set_path(d, path, v, "overrides")
    if over:
        notes.append(f"{len(over)} override(s): " + ", ".join(over))
    return CompiledChip(spec, "preset", base, d, {}, notes)
