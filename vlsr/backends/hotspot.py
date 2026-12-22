"""HotSpot 7.0 thermal backend: steady-state temperatures of 2D, 2.5D and 3D stacks.

VLSR describes a package as a ``Stack``: an ordered list of layers from the
package substrate (layer 0, farthest from the heat sink) to the layer that touches
the heat spreader (normally TIM1), each with a thickness, a default material, and
rectangular regions of other materials and/or dissipated power. HotSpot then adds
its spreader (lid) and heat sink below the convection resistance to ambient.

This module

* builds a ``Stack`` from a YAML/JSON description (``stack_from_dict``) with
  ``layer`` entries and ``tier`` entries (one or more dies side by side, expanded
  into BEOL / device / bulk sub-layers in the die's facing direction, with fill
  material around the dies),
* writes HotSpot's input files (.flp per layer, .lcf, .config, .ptrace),
* runs the pinned, patched HotSpot binary,
* parses the grid steady-state file into per-layer max / mean / hotspot location
  and per-region max / mean, and
* finds the largest scale of the caller's power map that keeps every junction
  layer at or below a temperature limit (``max_power_scale``).

Model constraints:

* No material, package or cooling number has a default here. Every value comes
  from the stack description (each material carries a ``source``), or is derived
  visibly (``derive:`` blocks, recorded in the result).
* No fallbacks. A missing binary, a failed run, an unmapped power entry or a
  power block with no region raises.
* Every result carries ``source``: tool, version, commit, patches, binary hash,
  exact input-file hashes, the command line, platform and date.

HotSpot conventions relied on (verified in validation/thermal/):

* The model is linear (no temperature-dependent conductivity, leakage loop off),
  so temperatures superpose: T = T_amb + sum_b P_b * dT_b.
* With ``-detailed_3D on`` grid nodes of layers 1..n sit at layer mid-planes and
  layer 0's node at its far face; upstream HotSpot counts the heat sink and
  convection resistance 1.5 times in that mode. ``patches/0001`` fixes it; the 1D
  hand check in validation/thermal/check_1d.py shows exact agreement after it.
* Volumetric heat capacity does not enter steady state. Materials may omit it;
  the generator then writes a placeholder (1.0 J/m^3K) that only a transient run
  would see. Transient solves require sourced heat capacity throughout.
"""

from __future__ import annotations

from collections import OrderedDict
import atexit
from functools import lru_cache
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import re
import os
import platform
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from functools import reduce
from itertools import chain
from operator import add
from pathlib import Path
from threading import Lock
from time import monotonic

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from vlsr._resources import resource_path

BACKEND_NAME = "hotspot"
ENV_BINARY = "VLSR_HOTSPOT"
# Optional directory of solved grids, shared between processes. Entries are keyed by the
# binary hash, the command line and every input file, and are re-validated when read.
ENV_CACHE_DIR = "VLSR_HOTSPOT_CACHE"
ENV_JOBS = "VLSR_HOTSPOT_JOBS"
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREFIX = _REPO_ROOT / "third_party" / "hotspot" / "install"

# Unit conversions only.
_UM = 1e-6
_MM = 1e-3
_ZERO_C_K = 273.15
# Written as volumetric heat capacity when a material gives none: steady state does
# not use capacitance.
_VHC_PLACEHOLDER = 1.0
# Geometry comparisons: HotSpot floorplans are written with 9 significant digits in metres.
_GEOM_TOL_M = 1e-9
# HotSpot's package periphery model divides by (spreader side - die side) and by
# (sink side - spreader side); equal sides give zero resistances and a singular matrix
# (HotSpot does not check its solve). Numerical guard: require at least 1 um margins
# (validation/thermal/check_1d.py runs at 1 and 2 um and matches hand calculation).
_PACKAGE_MIN_MARGIN_M = 1e-6
# Steady state with non-negative power: no cell can be below ambient (maximum
# principle); allow HotSpot's 0.01 K print.
_PRINT_K = 0.01


class HotSpotNotInstalled(RuntimeError):
    pass


class HotSpotRunError(RuntimeError):
    pass

class HotSpotBudgetError(HotSpotRunError):
    """Solver resource budget expired before a result was available."""


class HotSpotHostTimeout(TimeoutError):
    """The host stopped a HotSpot process: its hang guard expired or the host killed it.

    The guard is far above the projected cost of the solve, so it only stops a stalled
    process. Either event depends on the host, so it yields no thermal result and no verdict:
    it is not a HotSpotRunError, and the command reports it as an error.
    """



class StackError(ValueError):
    pass


_MAX_SUBLAYERS = 1000       # numerical: a 775 um wafer in sub-micron slices
_MAX_NAME = 120             # numerical: a layer name plus its suffix has to fit in a file name


def _exportable(name: str) -> bool:
    """Whether HotSpot reads the name back as one word: its files separate fields by whitespace and skip # lines."""
    return bool(name) and name.isprintable() and not any(ch.isspace() for ch in name) and not name.startswith("#")


# ======================================================================================
# Stack description
# ======================================================================================

@dataclass(frozen=True)
class Material:
    name: str
    k_w_per_mk: float
    vhc_j_per_m3k: Optional[float] = None    # steady state does not use it
    source: str = ""
    derived_from: Optional[Dict[str, Any]] = None
    # Fields NOT covered by ``source``, each with its justification (same rule as spec.py records).
    assumptions: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Region:
    """Rectangle inside one layer. ``material`` None = the layer's material.
    ``power`` names the power key it carries (a compute unit, memory level, link...);
    a key spread over several regions is split in proportion to region volume
    (uniform volumetric power density) unless ``power_fraction`` is given."""
    name: str
    x_m: float
    y_m: float
    w_m: float
    h_m: float
    material: Optional[str] = None
    power: Optional[Union[str, Tuple[str, ...]]] = None    # one key, or several sharing the region
    power_fraction: Optional[float] = None
    die: str = ""                            # physical owner, independent of the power key

    @property
    def area_m2(self) -> float:
        return self.w_m * self.h_m

    @property
    def keys(self) -> Tuple[str, ...]:
        """Power keys dissipated in this region (each spread over all regions that list it)."""
        if not self.power:
            return ()
        return (self.power,) if isinstance(self.power, str) else tuple(self.power)

    def contains(self, x: float, y: float) -> bool:
        return self.x_m <= x < self.x_m + self.w_m and self.y_m <= y < self.y_m + self.h_m


@dataclass(frozen=True)
class Layer:
    name: str
    thickness_m: float
    material: str
    regions: Tuple[Region, ...] = ()
    dissipates: bool = False                 # HotSpot "power dissipation" flag
    junction: bool = False                   # checked against the temperature limit
    group: str = ""                          # die / tier this layer belongs to (reporting)


@dataclass(frozen=True)
class Cooling:
    """HotSpot's package: square spreader (lid) and square heat sink base, then a
    lumped convection resistance from the sink to ambient (``r_convec``), which
    HotSpot divides over the sink area. Everything is a required input."""
    name: str
    spreader_side_m: float
    spreader_thickness_m: float
    spreader_material: str
    sink_side_m: float
    sink_thickness_m: float
    sink_material: str
    r_convec_k_per_w: float
    ambient_c: float
    source: str = ""
    assumptions: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Stack:
    name: str
    width_m: float
    height_m: float
    layers: Tuple[Layer, ...]                # [0] = farthest from the heat sink
    cooling: Cooling
    materials: Dict[str, Material]
    grid_rows: int
    grid_cols: int
    # Power keys that are dissipated outside this stack (e.g. off-package DRAM);
    # they are accepted in a power map and reported, never placed on the die.
    off_stack_power: Tuple[str, ...] = ()
    # Power keys dissipated where other keys are: {alias: {target key: fraction}} (fractions
    # sum to 1), e.g. a link's transceivers in the logic die: {"sram_bus": {"logic": 1.0}}.
    power_aliases: Dict[str, Dict[str, float]] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    # Every value not covered by a record's ``source``: {"<record>.<field>": justification}.
    # Collected from materials, cooling, layers and tiers; reported with every result.
    assumptions: Dict[str, str] = field(default_factory=dict)
    sources: Dict[str, str] = field(default_factory=dict)      # {"<record>": source}

    # ------------------------------------------------------------------ queries
    def layer_index(self, name: str) -> int:
        for i, l in enumerate(self.layers):
            if l.name == name:
                return i
        raise KeyError(f"stack {self.name!r} has no layer {name!r}")

    def power_keys(self) -> List[str]:
        keys: List[str] = []
        for l in self.layers:
            for r in l.regions:
                for k in r.keys:
                    if k not in keys:
                        keys.append(k)
        return keys

    def junction_layers(self) -> List[str]:
        return [l.name for l in self.layers if l.junction]

    # --------------------------------------------------------------- validation
    def validate(self) -> "Stack":
        errs: List[str] = []
        if not (0 < self.width_m < math.inf and 0 < self.height_m < math.inf):
            errs.append("footprint width/height must be > 0")
        if not str(self.name).isprintable():
            errs.append("the stack name must be printable text on one line")
        # A layer's name is part of its .flp file name and of its fill blocks' names.
        errs += [f"layer name {l.name!r} must be nonempty, without whitespace, '/' or '\\'" for l in self.layers
                 if not _exportable(l.name) or "/" in l.name or "\\" in l.name or len(l.name) > _MAX_NAME]
        if self.grid_rows <= 0 or self.grid_cols <= 0:
            errs.append("grid rows/cols must be > 0")
        if not self.layers:
            errs.append("no layers")
        names = [l.name for l in self.layers]
        if len(set(names)) != len(names):
            errs.append(f"duplicate layer names {names}")
        c = self.cooling
        for mat in (c.spreader_material, c.sink_material):
            if mat not in self.materials:
                errs.append(f"cooling {c.name}: unknown material {mat!r}")
        for v, what in ((c.spreader_side_m, "spreader side"), (c.spreader_thickness_m, "spreader thickness"),
                        (c.sink_side_m, "sink side"), (c.sink_thickness_m, "sink thickness"),
                        (c.r_convec_k_per_w, "r_convec")):
            if not 0 < v < math.inf:
                errs.append(f"cooling {c.name}: {what} must be > 0")
        if not -_ZERO_C_K < c.ambient_c < math.inf:
            errs.append(f"cooling {c.name}: ambient_c must be finite and above absolute zero")
        if c.spreader_side_m < max(self.width_m, self.height_m) + _PACKAGE_MIN_MARGIN_M:
            errs.append(f"cooling {c.name}: spreader side {c.spreader_side_m} m must exceed the stack footprint's "
                        f"larger side {max(self.width_m, self.height_m)} m by >= 1 um (HotSpot's periphery model)")
        if c.sink_side_m < c.spreader_side_m + _PACKAGE_MIN_MARGIN_M:
            errs.append(f"cooling {c.name}: sink side must exceed the spreader side by >= 1 um")
        for m in self.materials.values():
            if not 0 < m.k_w_per_mk < math.inf:
                errs.append(f"material {m.name}: k must be > 0")
            if m.vhc_j_per_m3k is not None and not 0 < m.vhc_j_per_m3k < math.inf:
                errs.append(f"material {m.name}: vhc_j_per_m3k must be > 0")
            if not m.source and not m.derived_from and "k_w_per_mk" not in m.assumptions:
                errs.append(f"material {m.name}: k_w_per_mk has neither a source nor a listed assumption")
        for key, why in self.assumptions.items():
            bad = justification_problem(why)
            if bad:
                errs.append(f"assumption {key}: {bad}")
        for l in self.layers:
            seen: Dict[str, str] = {}
            for r in l.regions:
                if not _exportable(r.name):
                    errs.append(f"layer {l.name}: region name {r.name!r} must be non-empty without whitespace, and "
                                "not start with '#' (HotSpot would skip it as a comment)")
                low = r.name.lower()
                if low in seen:
                    errs.append(f"layer {l.name}: regions {seen[low]!r} and {r.name!r} collide (HotSpot matches "
                                f"block names ignoring case)")
                seen[low] = r.name
        rnames: Dict[str, str] = {}
        for l in self.layers:
            if not 0 < l.thickness_m < math.inf:
                errs.append(f"layer {l.name}: thickness must be > 0")
            if l.material not in self.materials:
                errs.append(f"layer {l.name}: unknown material {l.material!r}")
            if l.junction and not l.dissipates:
                errs.append(f"layer {l.name}: a junction layer must dissipate power")
            for r in l.regions:
                key = f"{l.name}/{r.name}"
                if r.name in rnames and rnames[r.name] == l.name:
                    errs.append(f"layer {l.name}: duplicate region {r.name!r}")
                rnames[r.name] = l.name
                if r.material is not None and r.material not in self.materials:
                    errs.append(f"region {key}: unknown material {r.material!r}")
                if not all(math.isfinite(v) for v in (r.x_m, r.y_m, r.w_m, r.h_m)) or r.w_m <= 0 or r.h_m <= 0:
                    errs.append(f"region {key}: width/height must be > 0")
                if (r.x_m < -_GEOM_TOL_M or r.y_m < -_GEOM_TOL_M or
                        r.x_m + r.w_m > self.width_m + _GEOM_TOL_M or r.y_m + r.h_m > self.height_m + _GEOM_TOL_M):
                    errs.append(f"region {key}: outside the {self.width_m}x{self.height_m} m footprint")
                if r.keys and not l.dissipates:
                    errs.append(f"region {key}: carries power {r.keys!r} but layer does not dissipate")
            for a_i, a in enumerate(l.regions):
                for b in l.regions[a_i + 1:]:
                    if _overlap(a, b) > _GEOM_TOL_M ** 2:
                        errs.append(f"layer {l.name}: regions {a.name!r} and {b.name!r} overlap")
        for key, parts in self._power_parts_raw().items():
            fr = [p[2] for p in parts]
            if any(f is not None for f in fr):
                if any(f is None for f in fr):
                    errs.append(f"power {key!r}: give power_fraction on all of its regions or none")
                elif abs(sum(fr) - 1.0) > 1e-9:
                    errs.append(f"power {key!r}: power_fraction sums to {sum(fr)}, not 1")
        overlap = set(self.off_stack_power) & set(self.power_keys())
        if overlap:
            errs.append(f"power keys {sorted(overlap)} are both placed on the stack and declared off-stack")
        for alias, targets in self.power_aliases.items():
            if alias in self.power_keys() or alias in self.off_stack_power:
                errs.append(f"power alias {alias!r} is also a power key or off-stack key")
            bad = [t for t in targets if t not in self.power_keys()]
            if bad:
                errs.append(f"power alias {alias!r}: targets {bad} are not power keys of the stack")
            if not math.isclose(sum(targets.values()), 1.0, rel_tol=0.0, abs_tol=1e-9) or any(
                    v < 0 for v in targets.values()):
                errs.append(f"power alias {alias!r}: fractions must be >= 0 and sum to 1")
        if errs:
            raise StackError(f"stack {self.name!r} is invalid: " + "; ".join(errs))
        return self

    def _power_parts_raw(self) -> Dict[str, List[Tuple[int, Region, Optional[float]]]]:
        out: Dict[str, List[Tuple[int, Region, Optional[float]]]] = {}
        for i, l in enumerate(self.layers):
            for r in l.regions:
                for k in r.keys:
                    out.setdefault(k, []).append((i, r, r.power_fraction))
        return out

    def power_split(self) -> Dict[str, List[Tuple[int, str, float]]]:
        """power key -> [(layer index, region name, fraction)], fractions sum to 1."""
        out: Dict[str, List[Tuple[int, str, float]]] = {}
        for key, parts in self._power_parts_raw().items():
            if parts[0][2] is not None:
                out[key] = [(i, r.name, float(f)) for i, r, f in parts]
            else:
                vols = [r.area_m2 * self.layers[i].thickness_m for i, r, _ in parts]
                tot = sum(vols)
                out[key] = [(i, r.name, v / tot) for (i, r, _), v in zip(parts, vols)]
        return out


_VAGUE = ("typical", "tbd", "from literature", "to be determined")


def justification_problem(text: str) -> Optional[str]:
    """None if ``text`` reads as a real justification, else what is wrong with it.
    Vague words ("typical", "assumed", "TBD",
    "from literature") are not justifications; say why the value is used and how
    it will be replaced."""
    t = (text or "").strip().lower()
    if len(t) < 25:
        return f"justification {text!r} is too short to say why and how it will be replaced"
    if t in ("assumed", "assumption") or any(v in t for v in _VAGUE):
        return f"justification {text!r} uses a vague word ({', '.join(_VAGUE)})"
    return None


def _overlap(a: Region, b: Region) -> float:
    dx = min(a.x_m + a.w_m, b.x_m + b.w_m) - max(a.x_m, b.x_m)
    dy = min(a.y_m + a.h_m, b.y_m + b.h_m) - max(a.y_m, b.y_m)
    return dx * dy if dx > 0 and dy > 0 else 0.0


# ======================================================================================
# Building a Stack from a description (YAML / JSON / dict)
# ======================================================================================

def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise StackError(f"{where}: expected a mapping, got {type(value).__name__}")
    return value


def _rows(value: Any, where: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise StackError(f"{where}: expected a list, got {type(value).__name__}")
    return value


def _finite(value: Any, where: str) -> float:
    try:
        v = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        v = math.nan
    if not math.isfinite(v):
        raise StackError(f"{where}: give a finite number")
    return v


def _number(d: Mapping[str, Any], key: str, where: str) -> float:
    return _finite(_req(d, key, where), f"{where}.{key}")


def _integer(d: Mapping[str, Any], key: str, where: str) -> int:
    v = _number(d, key, where)
    if v != int(v):
        raise StackError(f"{where}.{key}: give a whole number")
    return int(v)


def _positive_number(d: Mapping[str, Any], key: str, where: str) -> float:
    v = _number(d, key, where)
    if v <= 0:
        raise StackError(f"{where}.{key}: must be > 0")
    return v


def _req(d: Mapping[str, Any], key: str, where: str) -> Any:
    _mapping(d, where)
    if key not in d or d[key] is None:
        raise StackError(f"{where}: required field {key!r} is missing (no defaults)")
    return d[key]


def _check_keys(d: Mapping[str, Any], allowed: Iterable[str], where: str) -> None:
    unknown = set(_mapping(d, where)) - set(allowed)
    if unknown:
        raise StackError(f"{where}: unknown fields {sorted(unknown, key=str)} (allowed: {sorted(allowed)})")


def materials_from_dict(d: Mapping[str, Any]) -> Dict[str, Material]:
    """``name: {k_w_per_mk, vhc_j_per_m3k?, source}`` or ``name: {derive: {...}}``.

    derive kinds (all visible arithmetic, recorded in ``derived_from``):
      * ``bond_layer``: Cu pads of diameter d on a square pitch p in a dielectric;
        vertical k = f k_pad + (1 - f) k_dielectric with f = pi d^2 / (4 p^2)
        (parallel columns).
      * ``series``: layers stacked in the heat-flow direction, k = sum t / sum(t / k).
      * ``parallel``: area fractions side by side, k = sum f k (fractions sum to 1).
      * ``area_resistance``: a layer of stated thickness t with a measured or
        datasheet area-specific resistance R'' (K mm^2/W), k = t / R''.
    """
    out: Dict[str, Material] = {}
    pending = dict(_mapping(d, "materials"))
    # resolve plain materials first, then derived ones (which may use plain or derived)
    for _ in range(len(pending) + 1):
        progressed = False
        for name, m in list(pending.items()):
            where = f"material {name}"
            if "derive" not in _mapping(m, where):
                _check_keys(m, ("k_w_per_mk", "vhc_j_per_m3k", "source", "assumptions"), where)
                assum = dict(_mapping(m.get("assumptions") or {}, where + ".assumptions"))
                _check_keys(assum, ("k_w_per_mk", "vhc_j_per_m3k"), where + ".assumptions")
                if not m.get("source") and "k_w_per_mk" not in assum:
                    raise StackError(f"{where}: needs a source, or k_w_per_mk listed under assumptions")
                out[name] = Material(name=name, k_w_per_mk=_positive_number(m, "k_w_per_mk", where),
                                     vhc_j_per_m3k=(None if m.get("vhc_j_per_m3k") is None
                                                    else _positive_number(m, "vhc_j_per_m3k", where)),
                                     source=str(m.get("source") or ""), assumptions=assum)
                del pending[name]
                progressed = True
                continue
            _check_keys(m, ("derive", "source", "assumptions"), where)
            deps = _derive_deps(m["derive"], where)
            if all(dep in out for dep in deps):
                out[name] = dataclasses.replace(
                    _derive_material(name, m["derive"], out, where, m.get("source", "")),
                    assumptions=dict(_mapping(m.get("assumptions") or {}, where + ".assumptions")))
                del pending[name]
                progressed = True
        if not pending:
            break
        if not progressed:
            raise StackError(f"materials {sorted(pending)}: unresolved derive dependencies")
    return out


def _derive_deps(spec: Mapping[str, Any], where: str) -> List[str]:
    kind = _req(spec, "kind", where)
    if kind == "bond_layer":
        return [str(_req(spec, "pad_material", where)), str(_req(spec, "dielectric", where))]
    if kind == "series":
        return [str(_req(p, "material", where)) for p in _rows(_req(spec, "layers", where), where + ".layers")]
    if kind == "parallel":
        return [str(_req(p, "material", where)) for p in _rows(_req(spec, "parts", where), where + ".parts")]
    if kind == "area_resistance":
        return []
    raise StackError(f"{where}: unknown derive kind {kind!r}")


def _derive_material(name: str, spec: Mapping[str, Any], mats: Mapping[str, Material], where: str,
                     note: str) -> Material:
    kind = spec["kind"]
    if kind == "bond_layer":
        _check_keys(spec, ("kind", "pitch_um", "pad_diameter_um", "pad_material", "dielectric", "source"), where)
        p = _number(spec, "pitch_um", where)
        dia = _number(spec, "pad_diameter_um", where)
        if not (0 < dia <= p):
            raise StackError(f"{where}: need 0 < pad_diameter_um <= pitch_um")
        f = math.pi * dia * dia / (4.0 * p * p)
        pad, die = mats[spec["pad_material"]], mats[spec["dielectric"]]
        k = f * pad.k_w_per_mk + (1.0 - f) * die.k_w_per_mk
        vhc = (f * pad.vhc_j_per_m3k + (1.0 - f) * die.vhc_j_per_m3k
               if pad.vhc_j_per_m3k is not None and die.vhc_j_per_m3k is not None else None)
        info = {"kind": kind, "pitch_um": p, "pad_diameter_um": dia, "pad_fraction": f,
                "pad_material": pad.name, "dielectric": die.name,
                "formula": "k = f*k_pad + (1-f)*k_dielectric, f = pi*d^2/(4*p^2)",
                "geometry_source": str(_req(spec, "source", where))}
    elif kind == "series":
        _check_keys(spec, ("kind", "layers", "source"), where)
        ts, rs, cs = 0.0, 0.0, 0.0
        have_c = True
        parts = []
        if not spec["layers"]:
            raise StackError(f"{where}: series needs at least one layer")
        for part in spec["layers"]:
            _check_keys(part, ("material", "thickness_um", "count"), where)
            m = mats[part["material"]]
            t = _positive_number(part, "thickness_um", where) * _UM * _positive_number(part, "count", where)
            ts += t
            rs += t / m.k_w_per_mk
            if m.vhc_j_per_m3k is None:
                have_c = False
            else:
                cs += t * m.vhc_j_per_m3k
            parts.append({"material": m.name, "thickness_um": part["thickness_um"], "count": part["count"]})
        k = ts / rs
        vhc = cs / ts if have_c else None
        info = {"kind": kind, "layers": parts, "total_thickness_um": ts / _UM,
                "formula": "k = sum(t) / sum(t/k)", "geometry_source": str(_req(spec, "source", where))}
    elif kind == "parallel":
        _check_keys(spec, ("kind", "parts", "source"), where)
        fr = [_number(p, "fraction", where) for p in spec["parts"]]
        if min(fr, default=0.0) < 0 or abs(sum(fr) - 1.0) > 1e-9:
            raise StackError(f"{where}: parallel fractions sum to {sum(fr)}")
        ms = [mats[p["material"]] for p in spec["parts"]]
        k = sum(f * m.k_w_per_mk for f, m in zip(fr, ms))
        vhc = (sum(f * m.vhc_j_per_m3k for f, m in zip(fr, ms))
               if all(m.vhc_j_per_m3k is not None for m in ms) else None)
        info = {"kind": kind, "parts": [{"material": m.name, "fraction": f} for f, m in zip(fr, ms)],
                "formula": "k = sum(f*k)", "geometry_source": str(_req(spec, "source", where))}
    elif kind == "area_resistance":
        _check_keys(spec, ("kind", "thickness_um", "r_area_k_mm2_per_w", "vhc_j_per_m3k", "source"), where)
        t = _positive_number(spec, "thickness_um", where) * _UM
        r = _positive_number(spec, "r_area_k_mm2_per_w", where) * _MM * _MM
        k = t / r
        vhc = None if spec.get("vhc_j_per_m3k") is None else _positive_number(spec, "vhc_j_per_m3k", where)
        info = {"kind": kind, "thickness_um": t / _UM, "r_area_k_mm2_per_w": r / (_MM * _MM),
                "formula": "k = t / R_area", "geometry_source": str(_req(spec, "source", where))}
    else:  # pragma: no cover - _derive_deps already rejected it
        raise StackError(f"{where}: unknown derive kind {kind!r}")
    info["k_w_per_mk"] = k
    return Material(name=name, k_w_per_mk=k, vhc_j_per_m3k=vhc, source=note or f"derived ({kind})",
                    derived_from=info)


def _power_field(v: Any) -> Optional[Union[str, Tuple[str, ...]]]:
    """YAML ``power:`` is a key or a list of keys."""
    if v is None or isinstance(v, str):
        return v
    return tuple(str(k) for k in _rows(v, "power"))


def _share(d: Mapping[str, Any], where: str) -> Optional[float]:
    if d.get("power_fraction") is None:
        return None
    v = _number(d, "power_fraction", where)
    if v < 0:
        raise StackError(f"{where}.power_fraction: must be >= 0")
    return v


def _rect_mm(v: Sequence[float], where: str) -> Tuple[float, float, float, float]:
    if len(_rows(v, f"{where}.rect_mm")) != 4:
        raise StackError(f"{where}: rect_mm must be [x, y, w, h]")
    return tuple(_finite(a, f"{where}.rect_mm") * _MM for a in v)  # type: ignore[return-value]


def _cooling_from_dict(d: Mapping[str, Any]) -> Cooling:
    where = "cooling"
    _check_keys(d, ("name", "spreader", "sink", "r_convec_k_per_w", "ambient_c", "source", "assumptions"), where)
    sp, sk = _req(d, "spreader", where), _req(d, "sink", where)
    for part, nm in ((sp, "spreader"), (sk, "sink")):
        _check_keys(part, ("side_mm", "thickness_mm", "material"), f"{where}.{nm}")
    return Cooling(
        name=str(_req(d, "name", where)),
        spreader_side_m=_number(sp, "side_mm", where) * _MM,
        spreader_thickness_m=_number(sp, "thickness_mm", where) * _MM,
        spreader_material=str(_req(sp, "material", where)),
        sink_side_m=_number(sk, "side_mm", where) * _MM,
        sink_thickness_m=_number(sk, "thickness_mm", where) * _MM,
        sink_material=str(_req(sk, "material", where)),
        r_convec_k_per_w=_number(d, "r_convec_k_per_w", where),
        ambient_c=_number(d, "ambient_c", where),
        source=str(_req(d, "source", where)),
        assumptions=dict(_mapping(d.get("assumptions") or {}, where + ".assumptions")),
    )


_TIER_KEYS = ("name", "face", "height_um", "beol_um", "device_um", "bulk_sublayers", "fill", "dies", "junction",
              "source", "assumptions")
_DIE_KEYS = ("name", "rect_mm", "materials", "blocks", "bulk_power", "device_power")


def _expand_tier(t: Mapping[str, Any]) -> List[Layer]:
    """A tier = dies side by side sharing sub-layer boundaries.

    face: ``down`` (device side toward the package substrate: BEOL, device, bulk
    from far to near the sink) or ``up`` (device side toward the heat sink: bulk,
    device, BEOL). Bulk is split into ``bulk_sublayers`` equal layers (a numerical
    discretization choice for lateral spreading; see the grid/sub-layer study).
    Area of a sub-layer not covered by a die is ``fill`` material.
    """
    where = f"tier {t.get('name', '?')}"
    _check_keys(t, _TIER_KEYS, where)
    name = str(_req(t, "name", where))
    face = _req(t, "face", where)
    if face not in ("down", "up"):
        raise StackError(f"{where}: face must be 'down' or 'up'")
    height = _number(t, "height_um", where) * _UM
    t_beol = _number(t, "beol_um", where) * _UM
    t_dev = _number(t, "device_um", where) * _UM
    nb = _integer(t, "bulk_sublayers", where)
    if nb < 1:
        raise StackError(f"{where}: bulk_sublayers must be >= 1")
    if nb > _MAX_SUBLAYERS:
        raise StackError(f"{where}: bulk_sublayers must be at most {_MAX_SUBLAYERS}")
    t_bulk = height - t_beol - t_dev
    if t_bulk <= 0:
        raise StackError(f"{where}: height_um must exceed beol_um + device_um")
    fill = str(_req(t, "fill", where))
    junction = bool(t.get("junction", True))
    dies = _rows(_req(t, "dies", where), f"{where}.dies")

    def die_regions(part: str, layer_name: str) -> List[Region]:
        regs: List[Region] = []
        for dd in dies:
            dwhere = f"{where} die {_mapping(dd, where + '.dies').get('name', '?')}"
            _check_keys(dd, _DIE_KEYS, dwhere)
            dname = str(_req(dd, "name", dwhere))
            x, y, w, h = _rect_mm(_req(dd, "rect_mm", dwhere), dwhere)
            mats = _req(dd, "materials", dwhere)
            _check_keys(mats, ("beol", "device", "bulk"), dwhere + ".materials")
            mat = str(_req(mats, part, dwhere + ".materials"))
            if part == "device":
                blocks = _rows(dd.get("blocks") or [], f"{dwhere}.blocks")
                covered: List[Region] = []
                for b in blocks:
                    bwhere = f"{dwhere} block {_mapping(b, dwhere + '.blocks').get('name', '?')}"
                    _check_keys(b, ("name", "rect_mm", "power", "power_fraction"), bwhere)
                    bx, by, bw, bh = _rect_mm(_req(b, "rect_mm", bwhere), bwhere)
                    if (bx < x - _GEOM_TOL_M or by < y - _GEOM_TOL_M or bx + bw > x + w + _GEOM_TOL_M
                            or by + bh > y + h + _GEOM_TOL_M):
                        raise StackError(f"{bwhere}: block lies outside its die")
                    covered.append(Region(name=str(_req(b, "name", bwhere)), x_m=bx, y_m=by, w_m=bw, h_m=bh,
                                          material=mat, power=_power_field(b.get("power")),
                                          power_fraction=_share(b, bwhere), die=dname))
                regs.extend(covered)
                # idle silicon of the die (or the whole die carrying device_power)
                rest = _complement((x, y, w, h), covered)
                dev_pow = _power_field(dd.get("device_power"))
                for k, (rx, ry, rw, rh) in enumerate(rest):
                    regs.append(Region(name=f"{dname}_dev{k}" if covered else f"{dname}_dev",
                                       x_m=rx, y_m=ry, w_m=rw, h_m=rh, material=mat, power=dev_pow, die=dname))
            else:
                pw = _power_field(dd.get("bulk_power")) if part == "bulk" else None
                regs.append(Region(name=f"{dname}_{layer_name.rsplit('_', 1)[-1]}", x_m=x, y_m=y, w_m=w, h_m=h,
                                   material=mat, power=pw, die=dname))
        return regs

    beol = ("beol", t_beol)
    dev = ("device", t_dev)
    bulks = [("bulk", t_bulk / nb) for _ in range(nb)]
    order = [beol, dev] + bulks if face == "down" else bulks + [dev, beol]
    layers: List[Layer] = []
    bulk_i = 0
    for part, thick in order:
        if part == "bulk":
            lname = f"{name}_bulk{bulk_i}"
            bulk_i += 1
        else:
            lname = f"{name}_{part}"
        regs = die_regions(part, lname)
        dissip = part == "device" or (part == "bulk" and any(r.keys for r in regs))
        layers.append(Layer(name=lname, thickness_m=thick, material=fill, regions=tuple(regs),
                            dissipates=dissip, junction=(part == "device" and junction), group=name))
    return layers


def _complement(outer: Tuple[float, float, float, float], inner: Sequence[Region]) -> List[Tuple[float, float, float, float]]:
    """Rectangles covering ``outer`` minus the ``inner`` regions (which lie inside it)."""
    x0, y0, w, h = outer
    xs = sorted({x0, x0 + w, *[r.x_m for r in inner], *[r.x_m + r.w_m for r in inner]})
    ys = sorted({y0, y0 + h, *[r.y_m for r in inner], *[r.y_m + r.h_m for r in inner]})
    xs = [v for v in xs if x0 - _GEOM_TOL_M <= v <= x0 + w + _GEOM_TOL_M]
    ys = [v for v in ys if y0 - _GEOM_TOL_M <= v <= y0 + h + _GEOM_TOL_M]
    out: List[Tuple[float, float, float, float]] = []
    for j in range(len(ys) - 1):
        run_start = None
        for i in range(len(xs) - 1):
            cx, cy = 0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])
            free = (xs[i + 1] - xs[i] > _GEOM_TOL_M and ys[j + 1] - ys[j] > _GEOM_TOL_M
                    and not any(r.contains(cx, cy) for r in inner))
            if free and run_start is None:
                run_start = i
            if (not free or i == len(xs) - 2) and run_start is not None:
                end = i + 1 if free else i
                out.append((xs[run_start], ys[j], xs[end] - xs[run_start], ys[j + 1] - ys[j]))
                run_start = None
    return out


def stack_from_dict(d: Mapping[str, Any]) -> Stack:
    """Build and validate a Stack from a description (see physical/hotspot/stacks/*.yaml)."""
    where = f"stack {_mapping(d, 'stack').get('name', '?')}"
    _check_keys(d, ("name", "footprint_mm", "grid", "materials", "cooling", "stack", "off_stack_power",
                    "power_aliases", "meta", "source", "assumptions"), where)
    footprint = _rows(_req(d, "footprint_mm", where), f"{where}.footprint_mm")
    if len(footprint) != 2:
        raise StackError(f"{where}: footprint_mm must be [width, height]")
    w_mm, h_mm = (_finite(v, f"{where}.footprint_mm") for v in footprint)
    grid = _req(d, "grid", where)
    _check_keys(grid, ("rows", "cols"), where + ".grid")
    for axis in ("rows", "cols"):
        n = _req(grid, axis, where + ".grid")
        if type(n) is not int or n <= 0:
            raise StackError(f"{where}.grid.{axis}: give a positive integer")
    mats = materials_from_dict(_req(d, "materials", where))
    sources: Dict[str, str] = {}
    assumptions: Dict[str, str] = {}

    def collect(record: str, rd: Mapping[str, Any], numeric: Sequence[str]) -> None:
        """record's source covers its numeric fields except those in its assumptions."""
        assum = dict(_mapping(rd.get("assumptions") or {}, f"{record}.assumptions"))
        unknown = set(assum) - set(numeric)
        if unknown:
            raise StackError(f"{record}: assumptions name unknown fields {sorted(unknown, key=str)} (numeric: {list(numeric)})")
        if rd.get("source"):
            sources[record] = str(rd["source"])
        else:
            missing = [f for f in numeric if f not in assum and rd.get(f) is not None]
            if missing:
                raise StackError(f"{record}: no source, and {missing} are not listed under assumptions")
        for f, why in assum.items():
            assumptions[f"{record}.{f}"] = str(why)

    collect("stack", d, ("footprint_mm", "grid", "power_aliases"))
    for mname, m in mats.items():
        if m.source:
            sources[f"material:{mname}"] = m.source
        for f, why in m.assumptions.items():
            assumptions[f"material:{mname}.{f}"] = why
    layers: List[Layer] = []
    for entry in _rows(_req(d, "stack", where), f"{where}.stack"):
        if set(_mapping(entry, f"{where}.stack")) == {"layer"}:
            ld = entry["layer"]
            lwhere = f"layer {_mapping(ld, 'layer').get('name', '?')}"
            _check_keys(ld, ("name", "thickness_um", "material", "regions", "dissipates", "junction", "group",
                             "source", "assumptions"), lwhere)
            collect(f"layer:{ld.get('name')}", ld, ("thickness_um", "regions"))
            regs = []
            for r in _rows(ld.get("regions") or [], f"{lwhere}.regions"):
                _check_keys(r, ("name", "rect_mm", "material", "power", "power_fraction", "die"), lwhere)
                x, y, w, h = _rect_mm(_req(r, "rect_mm", lwhere), lwhere)
                regs.append(Region(name=str(_req(r, "name", lwhere)), x_m=x, y_m=y, w_m=w, h_m=h,
                                   material=None if r.get("material") is None else str(r["material"]), power=_power_field(r.get("power")),
                                   power_fraction=_share(r, lwhere), die=str(r.get("die", ""))))
            layers.append(Layer(name=str(_req(ld, "name", lwhere)),
                                thickness_m=_number(ld, "thickness_um", lwhere) * _UM,
                                material=str(_req(ld, "material", lwhere)), regions=tuple(regs),
                                dissipates=bool(ld.get("dissipates", any(r.keys for r in regs))),
                                junction=bool(ld.get("junction", False)), group=str(ld.get("group", ""))))
        elif set(entry) == {"tier"}:
            td = entry["tier"]
            collect(f"tier:{_mapping(td, 'tier').get('name')}", td, ("height_um", "beol_um", "device_um", "bulk_sublayers", "dies"))
            layers.extend(_expand_tier(td))
        else:
            raise StackError(f"{where}: each stack entry is {{layer: ...}} or {{tier: ...}}, got {sorted(entry, key=str)}")
    meta = dict(_mapping(d.get("meta") or {}, f"{where}.meta"))
    for k, v in _mapping(meta.get("generator_assumptions") or {}, f"{where}.meta.generator_assumptions").items():   # stacks drawn by stack_from_hardware
        assumptions[f"generator.{k}"] = str(v["why"] if isinstance(v, Mapping) else v)
    cooling = _cooling_from_dict(_req(d, "cooling", where))
    sources[f"cooling:{cooling.name}"] = cooling.source
    for f, why in cooling.assumptions.items():
        assumptions[f"cooling:{cooling.name}.{f}"] = why
    return Stack(name=str(d["name"]), width_m=w_mm * _MM, height_m=h_mm * _MM,
                 layers=tuple(layers), cooling=cooling, materials=mats,
                 grid_rows=_integer(grid, "rows", where), grid_cols=_integer(grid, "cols", where),
                 off_stack_power=tuple(str(k) for k in _rows(d.get("off_stack_power") or (), f"{where}.off_stack_power")),
                 power_aliases={str(a): {str(t): _finite(f, f"{where}.power_aliases.{a}")
                                         for t, f in _mapping(tg, f"{where}.power_aliases.{a}").items()}
                                for a, tg in _mapping(d.get("power_aliases") or {}, f"{where}.power_aliases").items()},
                 meta=meta,
                 assumptions=assumptions, sources=sources).validate()


def load_stack_dict(path: Union[str, Path], overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Read a stack YAML/JSON and resolve its includes. ``materials:`` may be
    ``{include: <file>, <extra materials>...}``; ``cooling:`` may be a file path or
    ``{include: <file>, select: <name>}`` (paths relative to the stack file).
    ``overrides`` replaces top-level keys before includes are resolved."""
    path = Path(path)
    d = _load_doc(path)
    if overrides:
        d = {**d, **overrides}
    for key in ("materials", "cooling"):
        if isinstance(d.get(key), str):
            d[key] = _load_doc((path.parent / d[key]).resolve())
        elif isinstance(d.get(key), dict) and "include" in d[key]:
            inc = d[key]
            base = _load_doc((path.parent / inc["include"]).resolve())
            if key == "cooling":
                if "select" not in inc:
                    raise StackError(f"{path}: cooling include needs 'select: <cooler name>'")
                d[key] = base[inc["select"]]
            else:
                d[key] = {**base, **{k: v for k, v in inc.items() if k != "include"}}
    if "cooling" not in d:
        raise StackError(f"{path}: no cooling given (pass overrides={{'cooling': ...}})")
    d["meta"] = {**(d.get("meta") or {}), "description_file": str(path)}
    return d


def load_stack(path: Union[str, Path], overrides: Optional[Mapping[str, Any]] = None) -> Stack:
    """Load and validate a stack description (see load_stack_dict for includes)."""
    return stack_from_dict(load_stack_dict(path, overrides))


def with_cooler(name: str, library: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Override that selects cooler ``name`` from a cooling library
    (default physical/hotspot/cooling.yaml in this repository)."""
    lib = Path(library) if library else resource_path("physical", "hotspot", "cooling.yaml")
    coolers = _load_doc(lib)
    if name not in coolers:
        raise StackError(f"no cooler {name!r} in {lib}; have {sorted(coolers)}")
    return {"cooling": coolers[name]}


def _load_doc(path: Path) -> Dict[str, Any]:
    text = path.read_text()
    if path.suffix == ".json":
        return json.loads(text)
    import yaml  # pyyaml

    return yaml.safe_load(text)


# ======================================================================================
# HotSpot input files
# ======================================================================================

def _fmt(v: float) -> str:
    return f"{v:.9g}"


def _layer_blocks(stack: Stack, li: int) -> List[Tuple[str, float, float, float, float, str]]:
    """(name, x, y, w, h, material) covering the whole footprint for layer li."""
    return _footprint_blocks(stack.width_m, stack.height_m, stack.layers[li])


def _footprint_blocks(width, height, l):
    blocks = [(r.name, r.x_m, r.y_m, r.w_m, r.h_m, r.material or l.material) for r in l.regions]
    rest = _complement((0.0, 0.0, width, height), l.regions)
    for k, (x, y, w, h) in enumerate(rest):
        blocks.append((f"{l.name}_fill{k}", x, y, w, h, l.material))
    lows = [b[0].lower() for b in blocks]
    if len(set(lows)) != len(lows):
        dup = sorted({n for n in lows if lows.count(n) > 1})
        raise StackError(f"layer {l.name}: block names {dup} collide with generated fill names (HotSpot matches "
                         f"names ignoring case)")
    return blocks


def _require_keys(stack: Stack, *maps: Optional[Mapping[str, float]]) -> None:
    """Every power key of the stack must be given (0 W explicitly): no silent zeros."""
    given = set().union(*[set(m) for m in maps if m])
    missing = [k for k in stack.power_keys() if k not in given]
    if missing:
        raise StackError(f"power map gives no value for stack power keys {missing}; pass 0.0 explicitly")


def resolve_power(stack: Stack, power_by_key: Mapping[str, float], *,
                  require_all: bool = True) -> Tuple[Dict[str, float], Dict[str, float]]:
    """(power on the stack by power key, power declared off-stack). Aliases are folded into
    their targets. Raises on a key that is neither placed, aliased nor off-stack, on
    negative or non-finite power, and (``require_all``) on a stack key with no value."""
    if require_all:
        _require_keys(stack, power_by_key)
    keys = set(stack.power_keys())
    on: Dict[str, float] = {}
    off: Dict[str, float] = {}
    unknown = []
    for k, v in power_by_key.items():
        v = float(v)
        if not (v >= 0) or math.isinf(v):
            raise StackError(f"power {k!r} = {v!r}: must be finite and >= 0")
        if k in keys:
            on[k] = on.get(k, 0.0) + v
        elif k in stack.power_aliases:
            for t, f in stack.power_aliases[k].items():
                on[t] = on.get(t, 0.0) + v * f
        elif k in stack.off_stack_power:
            off[k] = off.get(k, 0.0) + v
        else:
            unknown.append(k)
    if unknown:
        raise StackError(f"power keys {sorted(unknown)} have no region in stack {stack.name!r} and are not "
                         f"aliased or declared off_stack_power (refusing to drop or relocate power)")
    return on, off


def _render_geometry(stack: Stack):
    """The power-independent HotSpot inputs of a validated stack, its power split and its dissipating blocks."""
    stack.validate()
    split = stack.power_split()

    files: Dict[str, str] = {}
    lcf = ["# Generated by vlsr.backends.hotspot for stack " + stack.name,
           "# layer 0 = farthest from the heat sink; the last layer touches the spreader",
           "# <layer no> <lateral Y/N> <power Y/N> <VHC J/(m^3K)> <resistivity mK/W> <thickness m> <floorplan>"]
    names_row: List[str] = []
    dissipating: List[Tuple[int, str]] = []
    for li, l in enumerate(stack.layers):
        mat = stack.materials[l.material]
        flp = [f"# layer {li} {l.name} ({l.thickness_m / _UM:.6g} um, default {l.material})",
               "# <name> <width m> <height m> <left-x m> <bottom-y m> <VHC J/(m^3K)> <resistivity mK/W>"]
        for name, x, y, w, h, mname in _layer_blocks(stack, li):
            m = stack.materials[mname]
            vhc = m.vhc_j_per_m3k if m.vhc_j_per_m3k is not None else _VHC_PLACEHOLDER
            flp.append("\t".join([name, _fmt(w), _fmt(h), _fmt(x), _fmt(y), _fmt(vhc), _fmt(1.0 / m.k_w_per_mk)]))
            if l.dissipates:
                names_row.append(name)
                dissipating.append((li, name))
        fname = f"layer{li:02d}_{l.name}.flp"
        files[fname] = "\n".join(flp) + "\n"
        vhc = mat.vhc_j_per_m3k if mat.vhc_j_per_m3k is not None else _VHC_PLACEHOLDER
        lcf += ["", f"# {l.name}", str(li), "Y", "Y" if l.dissipates else "N", _fmt(vhc),
                _fmt(1.0 / mat.k_w_per_mk), _fmt(l.thickness_m), fname]
    files["stack.lcf"] = "\n".join(lcf) + "\n"
    c = stack.cooling
    sp, sk = stack.materials[c.spreader_material], stack.materials[c.sink_material]

    def vhc_of(m: Material) -> float:
        return m.vhc_j_per_m3k if m.vhc_j_per_m3k is not None else _VHC_PLACEHOLDER

    cfg = [
        f"# Generated by vlsr.backends.hotspot for stack {stack.name}; cooling {c.name}",
        f"-s_spreader {_fmt(c.spreader_side_m)}", f"-t_spreader {_fmt(c.spreader_thickness_m)}",
        f"-k_spreader {_fmt(sp.k_w_per_mk)}", f"-p_spreader {_fmt(vhc_of(sp))}",
        f"-s_sink {_fmt(c.sink_side_m)}", f"-t_sink {_fmt(c.sink_thickness_m)}",
        f"-k_sink {_fmt(sk.k_w_per_mk)}", f"-p_sink {_fmt(vhc_of(sk))}",
        f"-r_convec {_fmt(c.r_convec_k_per_w)}",
        f"-ambient {_fmt(c.ambient_c + _ZERO_C_K)}",
        f"-init_temp {_fmt(c.ambient_c + _ZERO_C_K)}",
        "-model_type grid",
        f"-grid_rows {stack.grid_rows}", f"-grid_cols {stack.grid_cols}",
        "-grid_map_mode avg",
        "-model_secondary 0",
        "-leakage_used 0",
        "-package_model_used 0",
        "-dtm_used 0",
    ]
    files["stack.config"] = "\n".join(cfg) + "\n"
    return files, split, tuple(dissipating), "\t".join(names_row)


# Rendered geometry by stack content. The key is the complete field repr of the frozen stack, so an equal
# stack reuses its inputs and any change to a layer, region, material or cooling value renders anew.
_geometry_cache: OrderedDict = OrderedDict()
_GEOMETRY_CACHE_ENTRIES = 64
_geometry_lock = Lock()


def _stack_geometry(stack: Stack):
    key = hashlib.sha256(repr(stack).encode()).hexdigest()
    with _geometry_lock:
        row = _geometry_cache.get(key)
        if row is not None:
            _geometry_cache.move_to_end(key)
            return row
    row = _render_geometry(stack)
    with _geometry_lock:
        _geometry_cache[key] = row
        while len(_geometry_cache) > _GEOMETRY_CACHE_ENTRIES:
            _geometry_cache.popitem(last=False)
    return row


def render_inputs(stack: Stack, power_by_key: Mapping[str, float]) -> Dict[str, str]:
    """HotSpot input files as {file name: text}. Raises on unknown/unmapped power."""
    geometry, split, dissipating, names = _stack_geometry(stack)
    power_by_key, _off = resolve_power(stack, power_by_key)
    region_power: Dict[Tuple[int, str], float] = {}
    for key, parts in split.items():
        p = float(power_by_key.get(key, 0.0))
        for li, rname, frac in parts:
            region_power[(li, rname)] = region_power.get((li, rname), 0.0) + p * frac
    if not dissipating:
        raise StackError(f"stack {stack.name!r} has no power-dissipating layer")
    files = dict(geometry)
    files["power.ptrace"] = names + "\n" + "\t".join(_fmt(region_power.get(block, 0.0)) for block in dissipating) + "\n"
    return files


# ======================================================================================
# Running HotSpot
# ======================================================================================

# Fields every supported install manifest records (third_party/hotspot/install.sh writes them).
MANIFEST_FIELDS = ("tool", "version", "tag", "commit", "make_flags", "packages", "patches",
                   "binaries.hotspot.sha256", "binaries.hotspot.patched")
_INSTALL_HINT = ("Reinstall the pinned build with third_party/hotspot/install.sh [PREFIX] and set "
                 f"${ENV_BINARY} to PREFIX/bin/hotspot")
_STEADY_PATCH = "0004-reuse-steady-factorization.patch"
_STEADY_PATCH_SHA256 = "683e2dd94b1e4dee346dccdca176951d4762c01da378aed55181d93d08251cc9"
# Three patches were reworded in their comments only. Builds made from the earlier text compile the same code and stay
# supported: {earlier sha256: current sha256}.
_REWORDED_PATCHES = {
    "efce3d321e7da58a85d1b717bcffe46a9700e7d1215024c65c529312b69ce986":
        "639c67c01cce4069f6fb6e5e5ebad87eec897e7bc9dd4759edf1aeb8abba2520",
    "b5f25cac84e74fe7b519919a45f98c36fcb8e813b3b9102687301a26aaff7f21":
        "29ec091c4cd71d1864e49d8cc8086148dc55133ddfae98361339a333460c53d3",
    "3d6344cc94b734e6897de5b48cc9d7f8cb99e5531a8b60d1adf9738d298591bb":
        "683e2dd94b1e4dee346dccdca176951d4762c01da378aed55181d93d08251cc9",
}


def _missing_manifest_fields(manifest: Any) -> List[str]:
    missing = []
    for name in MANIFEST_FIELDS:
        node = manifest
        for part in name.split("."):
            if not isinstance(node, dict) or part not in node:
                missing.append(name)
                break
            node = node[part]
    return missing


def find_binary() -> Tuple[Path, Dict[str, Any]]:
    """The pinned HotSpot binary and its install manifest. Raises if absent or stale."""
    env = os.environ.get(ENV_BINARY)
    local = DEFAULT_PREFIX / "bin" / "hotspot"
    exe = Path(env) if env else (local if local.is_file() else Path(shutil.which("hotspot") or local))
    if not exe.is_file():
        raise HotSpotNotInstalled(
            f"HotSpot binary not found at {exe} (set ${ENV_BINARY})")
    exe = exe.resolve()
    manifest_path = exe.parent.parent / "hotspot.json"
    patches = {
        "0001-detailed3d-package-vertical-links.patch": "639c67c01cce4069f6fb6e5e5ebad87eec897e7bc9dd4759edf1aeb8abba2520",
        "0002-superlu-symmetric-ordering.patch": "29ec091c4cd71d1864e49d8cc8086148dc55133ddfae98361339a333460c53d3",
    }
    transient_patches = {**patches,
                         "0003-reuse-transient-factorization.patch":
                             "0963285e655d16df2b3cd870a6cd8f83f54418817a19b9061d077bd285f8752d"}
    steady_patches = {**transient_patches, _STEADY_PATCH: _STEADY_PATCH_SHA256}
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as err:
        raise HotSpotNotInstalled(f"HotSpot install manifest {manifest_path} is missing or not JSON ({err}). "
                                  f"{_INSTALL_HINT}.") from err
    missing = _missing_manifest_fields(manifest)
    if missing:
        raise HotSpotNotInstalled(
            f"HotSpot install manifest {manifest_path} lacks required field{'s' if len(missing) > 1 else ''} "
            f"{', '.join(missing)}, so the build cannot be identified. {_INSTALL_HINT}.")
    try:
        entry = manifest["binaries"]["hotspot"]
        supplied_patches = manifest["patches"]
        installed_patches = {p["name"]: _REWORDED_PATCHES.get(p["sha256"], p["sha256"]) for p in supplied_patches}
        digest = _sha256_file(exe)
        if (manifest["tool"] != "HotSpot" or manifest["version"] != "7.0"
                or manifest["tag"] != "v7.0"
                or manifest["commit"] != "9f92256f7a45db6057c809e94fcd224ddad9157a"
                or manifest["make_flags"] != "SUPERLU=1"
                or not isinstance(manifest["packages"], dict)
                or len(supplied_patches) != len(installed_patches)
                or installed_patches not in (patches, transient_patches, steady_patches)
                or entry["patched"] is not True or entry["sha256"] != digest
                or not os.access(exe, os.X_OK)):
            raise ValueError("binary, release, patches or SuperLU mode differs from the supported build")
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise HotSpotNotInstalled(f"HotSpot install manifest {manifest_path}: {err}. {_INSTALL_HINT}.") from err
    return exe, dict(manifest, binary_sha256=digest)


def available() -> bool:
    try:
        find_binary()
        return True
    except HotSpotNotInstalled:
        return False


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()   # hashlib.file_digest needs Python 3.11


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _has_steady_factorization(manifest):
    return any(patch["name"] == _STEADY_PATCH for patch in manifest.get("patches", ()))


# One subprocess is bounded independently of the caller's package search. The bound grows with the
# mesh as the LU fill of a nested-dissection-like ordering of a 3-D grid, n**(4/3), from a measured
# solve, times one SuperLU array expansion step (EXPAND 1.5 in its memory manager). A mesh that still
# exhausts it is reported as an unqualified budget result.
_SOLVER_ADDRESS_SPACE_BYTES = 4 << 30
_SOLVER_MEASURED_CELLS = 241_664  # 64x64 generated fabric_hbm package, 57 layers plus spreader and sink.
_SOLVER_MEASURED_BYTES = 3_646_820 << 10  # Peak resident memory of that HotSpot 7.0 solve.
_SOLVER_FILL_EXPONENT = 4 / 3
# Projected solver seconds. The same 64x64 solve took 133 s of wall time, and the 32x32 mesh of
# that package (60,416 cells) a median 4.5 s over 96 solves on idle 8-core cluster nodes. Time is
# projected along the power law through both anchors. A projection, not a measurement of the current
# run, so every host and load charges a mesh the same seconds.
_SOLVER_MEASURED_SECONDS = 133
_SOLVER_COARSE_CELLS = 60_416  # 32x32 generated fabric_hbm package, 57 layers plus spreader and sink.
_SOLVER_COARSE_SECONDS = 4.5
_SOLVER_TIME_EXPONENT = (math.log(_SOLVER_MEASURED_SECONDS / _SOLVER_COARSE_SECONDS)
                         / math.log(_SOLVER_MEASURED_CELLS / _SOLVER_COARSE_CELLS))
# A process stopped only when it runs this many times its projected seconds, and never sooner
# than the floor; the floor exceeds the largest projected solve the cell cap admits.
_HANG_GUARD_FACTOR = 20
_HANG_GUARD_FLOOR_S = 3600
_RESPONSE_BUDGET_S = 180  # Projected solver seconds for the per-key runs of one archived response.
_SUPERLU_EXPAND = 1.5
_OUT_OF_MEMORY = "Can't expand MemType"
_SOLVER_OUTPUT_BYTES = 64 << 20
_GRID_CACHE_BYTES = 32 << 20
_grid_cache: OrderedDict[str, str] = OrderedDict()
_grid_cache_size = int()
_grid_cache_lock = Lock()
_EXEC_WITH_LIMITS = """
import os
import resource
import sys

address_space, file_size = map(int, sys.argv[1:3])
def cap(kind, budget):
    _, hard = resource.getrlimit(kind)
    allowed = budget if hard == resource.RLIM_INFINITY else min(hard, budget)
    resource.setrlimit(kind, (allowed, allowed))

try:
    cap(resource.RLIMIT_AS, address_space)
except (ValueError, OSError):
    pass  # macOS cannot lower RLIMIT_AS (local run only)
cap(resource.RLIMIT_FSIZE, file_size)
os.execv(sys.argv[3], sys.argv[3:])
"""


def run_hotspot(files: Mapping[str, str], workdir: Optional[Union[str, Path]] = None,
                timeout_s: Optional[float] = None, *, transient=False, parse_grid=None,
                _reusable_steady=False) -> Tuple[Any, Dict[str, Any]]:
    """Return a grid and provenance. Only callers supplying a validating parser use the cache."""
    exe, manifest = find_binary()
    if workdir is not None:
        Path(workdir).mkdir(parents=True, exist_ok=True)
    # detailed_3D and use_microchannels are read from the command line only (hotspot.c)
    args = ["-c", "stack.config", "-p", "power.ptrace", "-grid_layer_file", "stack.lcf",
            "-model_type", "grid", "-detailed_3D", "on", "-use_microchannels", "0",
            "-steady_file", "out.steady", "-grid_steady_file", "out.grid.steady"]
    if transient:
        args.extend(["-o", "out.transient", "-grid_transient_file", "out.grid.transient"])
    input_hashes = {name: _sha256_text(source) for name, source in sorted(files.items())}
    reusable = _reusable_steady and not transient and _has_steady_factorization(manifest)
    env = dict(os.environ) if reusable else None
    libraries = _steady_libraries(exe, env) if reusable else None
    identity = [manifest["binary_sha256"], args, input_hashes]
    if reusable:
        if libraries is None:
            grid_text = _run_grid(exe, args, files, workdir, timeout_s, env=env)
            return _grid_result(grid_text if parse_grid is None else parse_grid(grid_text),
                                manifest, args, input_hashes)
        numerical_env = {k: v for k, v in env.items()
                         if k.startswith(("LD_", "GLIBC_", "MKL_", "OPENBLAS_", "GOTO_", "OMP_", "BLIS_",
                                          "HOTSPOT_", "LC_")) or k == "LANG"}
        identity.extend((libraries, numerical_env))
    key = _sha256_text(json.dumps(identity, sort_keys=reusable))
    grid_text = None
    if parse_grid is not None:
        with _grid_cache_lock:
            grid_text = _grid_cache.get(key)
            if grid_text is not None:
                _grid_cache.move_to_end(key)
    disk = Path(os.environ[ENV_CACHE_DIR]) / key[:2] / f"{key}.grid" \
        if parse_grid is not None and (timeout_s is None or timeout_s > 0) and os.environ.get(ENV_CACHE_DIR) else None
    cache_miss = grid_text is None
    grid = None
    if cache_miss and disk is not None and disk.is_file():
        try:
            grid_text = disk.read_text()
            grid = parse_grid(grid_text)
        except (OSError, HotSpotRunError):
            grid_text = grid = None
    stored = grid_text is not None
    if grid_text is None:
        if reusable:
            grid_text = _run_reusable_steady(exe, manifest["binary_sha256"], libraries, env,
                                             args, files, workdir, timeout_s)
        else:
            grid_text = _run_grid(exe, args, files, workdir, timeout_s)
    if parse_grid is None:
        grid = grid_text
    elif grid is None:
        grid = parse_grid(grid_text)
    if parse_grid is not None and cache_miss:
        _remember_grid(key, grid_text)
        if disk is not None and not stored:
            _store_grid(disk, grid_text)
    return _grid_result(grid, manifest, args, input_hashes)


def _grid_result(grid, manifest, args, input_hashes):
    return grid, {
        "tool": "HotSpot",
        "version": manifest.get("version"),
        "commit": manifest.get("commit"),
        "patches": manifest.get("patches"),
        "binary_sha256": manifest["binary_sha256"],
        "make_flags": manifest.get("make_flags"),
        "packages": manifest.get("packages"),
        "command": " ".join(["hotspot", *args]),
        "inputs_sha256": input_hashes,
        "platform": platform.platform(),
        "date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def _remember_grid(key: str, grid_text: str) -> None:
    global _grid_cache_size
    # Count both key and value storage, including the overhead of short grids.
    size = sys.getsizeof(key) + sys.getsizeof(grid_text)
    if size > _GRID_CACHE_BYTES:
        return
    with _grid_cache_lock:
        if key in _grid_cache:
            return
        while _grid_cache_size + size > _GRID_CACHE_BYTES:
            discarded_key, discarded_grid = _grid_cache.popitem(last=False)
            _grid_cache_size -= sys.getsizeof(discarded_key) + sys.getsizeof(discarded_grid)
        _grid_cache[key] = grid_text
        _grid_cache_size += size


def _mesh_cells(files: Mapping[str, str]) -> int:
    """Solver cells of a rendered stack: lateral grid times the layers plus spreader and sink."""
    grid = dict(re.findall(r"^\s*-(grid_rows|grid_cols)\s+(\d+)\s*$", files.get("stack.config", ""), re.MULTILINE))
    if len(grid) != 2:
        return 0  # Inputs without a lateral grid get the floor of the address-space bound.
    layers = sum(name.endswith(".flp") for name in files)
    return int(grid["grid_rows"]) * int(grid["grid_cols"]) * (layers + 2)


def projected_solve_seconds(cells: int, steps: int = 1) -> float:
    """Deterministic projected cost of one HotSpot run of ``steps`` power maps on ``cells`` cells."""
    return steps * _SOLVER_MEASURED_SECONDS * (cells / _SOLVER_MEASURED_CELLS) ** _SOLVER_TIME_EXPONENT


def hang_guard_seconds(cells: int, steps: int = 1) -> float:
    return max(_HANG_GUARD_FLOOR_S, _HANG_GUARD_FACTOR * projected_solve_seconds(cells, steps))


class SolverBudget:
    """Deterministic HotSpot work budget in projected solver seconds.

    Every requested solve is charged ``projected_solve_seconds`` of its mesh before it runs,
    including solves a cache answers, and never the elapsed wall time. The same input on the
    same code therefore exhausts the budget at the same solve on any host and at any load.
    A child budget is also charged to its parent.
    """

    def __init__(self, seconds: float, parent: Optional["SolverBudget"] = None):
        self.seconds = float(seconds)
        self.parent = parent
        self.charged_s = 0.0
        self.solves = 0

    @property
    def remaining_s(self) -> float:
        own = self.seconds - self.charged_s
        return own if self.parent is None else min(own, self.parent.remaining_s)

    @property
    def exhausted(self) -> bool:
        return self.remaining_s <= 0

    def child(self, seconds: float) -> "SolverBudget":
        return SolverBudget(seconds, parent=self)

    def charge(self, cells: int, steps: int = 1, what: str = "HotSpot") -> float:
        cost = projected_solve_seconds(cells, steps)
        remaining = self.remaining_s
        if cost > remaining:
            raise HotSpotBudgetError(
                f"{what}: qualification budget exhausted: the next {cells:,}-cell solve"
                + (f" of {steps} steps" if steps != 1 else "")
                + f" is projected at {cost:.3g} s and {max(0.0, remaining):.3g} s of projected solver time remain")
        budget = self
        while budget is not None:
            budget.charged_s += cost
            budget.solves += 1
            budget = budget.parent
        return cost


def _solver_address_space(cells: int) -> int:
    fill = (cells / _SOLVER_MEASURED_CELLS) ** _SOLVER_FILL_EXPONENT
    return max(_SOLVER_ADDRESS_SPACE_BYTES, math.ceil(_SUPERLU_EXPAND * _SOLVER_MEASURED_BYTES * fill))


def _store_grid(path: Path, grid_text: str) -> None:
    """Write atomically; a cache that cannot be written is skipped."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
            f.write(grid_text)
        os.replace(f.name, path)
    except OSError:
        pass


def _run_grid(exe, args, files, workdir, timeout_s=None, *, env=None):
    """Run one solve. ``timeout_s`` defaults to the host hang guard of the mesh and trace."""
    cells = _mesh_cells(files)
    address_space = _solver_address_space(cells)
    if timeout_s is None:
        steps = max(1, len(files.get("power.ptrace", "").splitlines()) - 1) if "-grid_transient_file" in args else 1
        timeout_s = hang_guard_seconds(cells, steps)
    with tempfile.TemporaryDirectory(prefix="nw_hotspot_", dir=workdir) as tmp:
        wd = Path(tmp)
        for name, text in files.items():
            (wd / name).write_text(text)
        try:
            launcher = [sys.executable, "-c", _EXEC_WITH_LIMITS, str(address_space),
                        str(_SOLVER_OUTPUT_BYTES), str(exe), *args]
            proc = subprocess.run(launcher, cwd=wd, capture_output=True, text=True, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired as err:
            raise HotSpotHostTimeout(f"HotSpot was stopped by the host hang guard after {timeout_s:g} seconds "
                                     f"on a {cells:,}-cell mesh; no thermal result or verdict is reported") from err
        except OSError as err:
            raise HotSpotRunError(f"could not execute the HotSpot binary: {err}") from err
        grid_path = wd / ("out.grid.transient" if "-grid_transient_file" in args else "out.grid.steady")
        if proc.returncode != 0 or not grid_path.is_file():
            _raise_grid_failure(proc.returncode, (proc.stderr.strip() or proc.stdout.strip())[-2000:],
                                cells, address_space)
        return grid_path.read_text()


def _raise_grid_failure(returncode, details, cells, address_space):
    if returncode == -signal.SIGKILL and _OUT_OF_MEMORY not in details:
        # A host limit or operator can kill the child independently of its address-space limit.
        raise HotSpotHostTimeout(
            f"HotSpot was killed by the host (signal {signal.SIGKILL}) on a {cells:,}-cell mesh, "
            f"for example by a node memory limit; no thermal result or verdict is reported")
    if _OUT_OF_MEMORY in details or returncode < 0:
        raise HotSpotBudgetError(
            f"HotSpot: the {cells:,}-cell mesh needs more than its {address_space:,}-byte "
            f"solver address space (exit {returncode}: {details or 'no output'}); "
            "the design is unqualified at this mesh")
    raise HotSpotRunError(f"HotSpot failed (exit {returncode}): {details or 'no fresh temperature grid produced'}")


def _steady_libraries(exe, env):
    """Resolve the shared objects selected by the installer platform's loader."""
    if not sys.platform.startswith("linux"):
        return None
    # The loader trace is used only with the ordinary library selection controls.
    if any(key.startswith("LD_") and key not in {"LD_LIBRARY_PATH", "LD_PRELOAD", "LD_BIND_NOW"}
           for key in env):
        return None
    # Every solve runs in its own directory. Relative search paths would resolve
    # differently when queried here, so use the normal one-shot solve for them.
    search = env.get("LD_LIBRARY_PATH")
    if search is not None and any(not os.path.isabs(p) for p in re.split(r"[:;]", search)):
        return None
    if any("/" in p and not os.path.isabs(p) for p in re.split(r"[ :]", env.get("LD_PRELOAD", ""))):
        return None
    try:
        loader = subprocess.run([str(exe)], env={**env, "LD_TRACE_LOADED_OBJECTS": "1"},
                                check=True, capture_output=True, text=True, timeout=5)
        if loader.stderr or "not found" in loader.stdout:
            return None
        paths = re.findall(r"(?:=> |^\s*)(/[^\n]+?)\s+\(0x[0-9a-f]+\)$", loader.stdout, re.MULTILINE)
        if not paths:
            return None
        stats = [os.stat(path) for path in paths]
        return tuple((path, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                     for path, s in zip(paths, stats))
    except (OSError, subprocess.SubprocessError):
        return None


class _SteadySession:
    """One fixed native model, with the same process limits as a one-shot solve."""

    def __init__(self, key, exe, args, files, workdir, env):
        self.key = key
        self.cells = _mesh_cells(files)
        self.address_space = _solver_address_space(self.cells)
        self.path = Path(tempfile.mkdtemp(prefix="nw_hotspot_", dir=workdir))
        self.proc = self.log = self.reply = None
        try:
            for name, text in files.items():
                if name != "power.ptrace":
                    (self.path / name).write_text(text)
            self.log = (self.path / "solver.log").open("w+b", buffering=0)
            read_fd, write_fd = os.pipe()
            self.reply = os.fdopen(read_fd, "rb", buffering=0)
            try:
                launcher = [sys.executable, "-c", _EXEC_WITH_LIMITS, str(self.address_space),
                            str(_SOLVER_OUTPUT_BYTES), str(exe), *args, "-steady_session_fd", str(write_fd)]
                self.proc = subprocess.Popen(launcher, cwd=self.path, env=env, stdin=subprocess.PIPE,
                                             stdout=self.log, stderr=self.log, pass_fds=(write_fd,), bufsize=0)
            finally:
                os.close(write_fd)
        except BaseException:
            self.close()
            raise

    def close(self, *, inherited=False):
        if self.proc is not None:
            self.proc.stdin.close()
            if not inherited:
                self.proc.kill()
                self.proc.wait()
        if self.reply is not None:
            self.reply.close()
        if self.log is not None:
            self.log.close()
        if not inherited:
            try:
                shutil.rmtree(self.path)
            except FileNotFoundError:
                pass

    def solve(self, trace, timeout_s):
        if timeout_s is None:
            timeout_s = hang_guard_seconds(self.cells)
        deadline = monotonic() + timeout_s
        output = self.path / "out.grid.steady"
        output.unlink(missing_ok=True)
        self.log.seek(0)
        self.log.truncate()
        (self.path / "power.ptrace").write_text(trace)
        try:
            try:
                self.proc.stdin.write(b"S")
            except BrokenPipeError:
                pass  # Read the child exit and diagnostic below.
            with selectors.DefaultSelector() as ready:
                ready.register(self.reply, selectors.EVENT_READ)
                if not ready.select(max(0, deadline - monotonic())):
                    raise subprocess.TimeoutExpired(self.proc.args, timeout_s)
                ack = self.reply.read(1)
            if ack == b"S" and output.is_file():
                return output.read_text()
            code = self.proc.wait(timeout=max(0, deadline - monotonic())) if not ack else 0
        except subprocess.TimeoutExpired as err:
            raise HotSpotHostTimeout(f"HotSpot was stopped by the host hang guard after {timeout_s:g} seconds "
                                     f"on a {self.cells:,}-cell mesh; no thermal result or verdict is reported") from err
        self.log.seek(max(0, os.fstat(self.log.fileno()).st_size - 2000))
        _raise_grid_failure(code, self.log.read().decode(errors="replace").strip(), self.cells, self.address_space)


_steady_sessions = []
_steady_session_lock = Lock()


def _close_steady_session(*, inherited=False):
    while _steady_sessions:
        _steady_sessions.pop().close(inherited=inherited)


def _after_steady_fork():
    try:
        _close_steady_session(inherited=True)
    finally:
        _steady_session_lock.release()


atexit.register(_close_steady_session)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_steady_session_lock.acquire, after_in_parent=_steady_session_lock.release,
                        after_in_child=_after_steady_fork)


def _run_reusable_steady(exe, binary_digest, libraries, env, args, files, workdir, timeout_s):
    # Overlapping independent solves keep their existing concurrency.
    if not _steady_session_lock.acquire(blocking=False):
        return _run_grid(exe, args, files, workdir, timeout_s, env=env)
    try:
        location = Path(workdir).resolve() if workdir is not None else None
        trace = files["power.ptrace"]
        fixed_inputs = tuple((name, source) for name, source in sorted(files.items())
                             if name != "power.ptrace")
        key = (exe, binary_digest, libraries, tuple(args), location, env, fixed_inputs, trace.partition("\n")[0])
        for index, session in enumerate(_steady_sessions):
            if session.key == key:
                _steady_sessions.pop(index)
                if session.proc.poll() is None:
                    _steady_sessions.append(session)
                    return session.solve(trace, timeout_s)
                session.close()
                break

        # Keep two alternating decks only while their combined process limits fit
        # two baseline solver allowances. Large meshes still use a single session.
        address_space = _solver_address_space(_mesh_cells(files))
        while _steady_sessions and (
            len(_steady_sessions) >= 2
            or address_space + sum(session.address_space for session in _steady_sessions)
            > 2 * _SOLVER_ADDRESS_SPACE_BYTES
        ):
            _steady_sessions.pop(0).close()
        session = _SteadySession(key, exe, args, files, workdir, env)
        _steady_sessions.append(session)
        return session.solve(trace, timeout_s)
    except BaseException:
        _close_steady_session()
        raise
    finally:
        _steady_session_lock.release()


def _check_field(stack: Stack, temps: List[List[List[float]]]) -> List[List[List[float]]]:
    """Every parsed temperature must be finite and >= ambient (power is never negative);
    HotSpot does not check its own solve, so a singular package gives garbage silently."""
    amb = stack.cooling.ambient_c + _ZERO_C_K
    np = _np()
    values = np.asarray(temps, dtype=float)
    if np.isfinite(values).all() and not (values < amb - _PRINT_K).any():
        return temps
    # Name the first failing cell.
    for li, layer in enumerate(temps):
        for row in layer:
            for t in row:
                if not math.isfinite(t) or t < amb - _PRINT_K:
                    raise HotSpotRunError(f"HotSpot returned {t} K in layer {li} of stack {stack.name!r} "
                                          f"(ambient {amb} K): the solve failed")
    return temps


def parse_grid_steady(text: str, n_layers: int, rows: int, cols: int) -> List[List[List[float]]]:
    """HotSpot ``-grid_steady_file`` text -> temps[layer][row][col] in kelvin.
    Row 0 is the top edge of the footprint (y = height)."""
    parsed = _parse_well_formed_grid(text, n_layers, rows, cols)
    return parsed if parsed is not None else _parse_grid_lines(text, n_layers, rows, cols)


@lru_cache(maxsize=16)
def _cell_prefixes(cells: int) -> Tuple[str, ...]:
    return tuple(f"{index}\t" for index in range(cells))


def _parse_well_formed_grid(text, n_layers, rows, cols):
    """Parse native tab-separated output. Other layouts use the diagnostic line parser."""
    cells = rows * cols
    sections = text.split("Layer ")
    if len(sections) != n_layers + 1 or sections[0] or cells <= 0:
        return None
    out = []
    for li, section in enumerate(sections[1:]):
        header, _, body = section.partition("\n")
        if header != f"{li}:" or (li + 1 < n_layers and not section.endswith("\n")):
            return None
        body = body.rstrip("\n")
        tokens = body.split()
        if len(tokens) != 2 * cells:
            return None
        values = tokens[1::2]
        # Reconstruct the whole block to verify every index, delimiter and row boundary.
        if "\n".join(map(str.__add__, _cell_prefixes(cells), values)) != body:
            return None
        try:
            vals = list(map(float, values))
        except ValueError:
            return None
        out.append([vals[r * cols:(r + 1) * cols] for r in range(rows)])
    return out


def _parse_grid_lines(text: str, n_layers: int, rows: int, cols: int) -> List[List[List[float]]]:
    layers: List[List[float]] = []
    cur: Optional[List[float]] = None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("Layer"):
            if s != f"Layer {len(layers)}:":
                raise HotSpotRunError(f"grid steady file: expected layer {len(layers)}, found {s!r}")
            cur = []
            layers.append(cur)
            continue
        if cur is None:
            raise HotSpotRunError("grid steady file: data before the first 'Layer' header")
        parts = s.split()
        if len(parts) != 2 or parts[0] != str(len(cur)):
            raise HotSpotRunError(f"grid steady layer {len(layers) - 1}: expected cell {len(cur)}, found {s!r}")
        try:
            cur.append(float(parts[1]))
        except ValueError as err:
            raise HotSpotRunError(f"grid steady layer {len(layers) - 1}: invalid temperature at cell {len(cur)}") from err
    if len(layers) != n_layers:
        raise HotSpotRunError(f"grid steady file has {len(layers)} layers, expected {n_layers}")
    out = []
    for li, vals in enumerate(layers):
        if len(vals) != rows * cols:
            raise HotSpotRunError(f"grid steady layer {li}: {len(vals)} cells, expected {rows * cols}")
        out.append([vals[r * cols:(r + 1) * cols] for r in range(rows)])
    return out


def _steady_grid(stack, files, workdir, timeout_s=None, *, reusable=True):
    def parse(text):
        return _check_field(stack, parse_grid_steady(text, len(stack.layers) + 2, stack.grid_rows, stack.grid_cols))

    return run_hotspot(files, workdir, timeout_s, parse_grid=parse, _reusable_steady=reusable)


# ======================================================================================
# Public API
# ======================================================================================

def steady_state(stack: Stack, power_by_block: Mapping[str, float], *, workdir: Optional[Union[str, Path]] = None,
                 keep_inputs: bool = False, keep_grid: bool = False,
                 timeout_s: Optional[float] = None, render=None,
                 _self_contained_render=False) -> Dict[str, Any]:
    """HotSpot steady state for ``power_by_block`` (W per power key of the stack).

    Returns dict with
      tmax_c_by_layer, tmean_c_by_layer   {layer name: degC} for every stack layer
      hotspot_by_layer                     {layer name: {"x_mm", "y_mm", "t_c"}} (hottest cell centre)
      tmax_c_by_region, tmean_c_by_region  {"layer/region": degC} (cells whose centre lies in the region)
      tmax_c_by_group                      {group: degC} max over the group's layers
      tj_max_c                             max over junction layers (None if the stack marks none)
      tmax_c_spreader, tmax_c_sink
      power_w                              placed on the stack / declared off-stack, by key
      source                               provenance (backend, tool, commit, patches, inputs, command...)
    """
    files = (render or render_inputs)(stack, power_by_block)
    temps, prov = _steady_grid(stack, files, workdir, timeout_s,
                              reusable=_self_contained_render or render is None or render is render_inputs)
    return _steady_result(stack, power_by_block, temps, prov, files, keep_inputs, keep_grid)


def fixed_state(stack: Stack, power_by_block: Mapping[str, float], junction_c: float) -> Dict[str, Any]:
    """The steady-state record with every cell of every layer (spreader and sink included) at ``junction_c``.

    No conduction solve runs and HotSpot is not called: this is the fixed-temperature (isothermal) mode,
    ``thermal.fixed_junction_c``, in which leakage, SRAM and logic energy and DRAM refresh are priced at one
    stated junction temperature. The power map is still resolved and recorded, so the energy ledger is unchanged."""
    kelvin = float(junction_c) + _ZERO_C_K
    temps = [[[kelvin] * stack.grid_cols for _ in range(stack.grid_rows)] for _ in range(len(stack.layers) + 2)]
    prov = {"tool": "none (fixed junction temperature)",
            "method": f"every cell held at {float(junction_c):g} C; no conduction solve (thermal.fixed_junction_c)"}
    res = _steady_result(stack, power_by_block, temps, prov, None, False, True)
    # The Kelvin round trip leaves 24.999999999999977 C for 25 C, just below a leakage law's sampled domain:
    # report the stated temperature exactly.
    res["grid_c"] = [[[float(junction_c)] * stack.grid_cols for _ in range(stack.grid_rows)] for _ in temps]
    return res


def _steady_result(stack, power_by_block, temps, prov, files, keep_inputs, keep_grid):
    res = _summarize(stack, temps)
    on, off = resolve_power(stack, power_by_block)
    res["power_w"] = {"given": {k: float(v) for k, v in power_by_block.items()}, "on_stack": on, "off_stack": off,
                      "on_stack_total": sum(on.values()), "off_stack_total": sum(off.values())}
    res["source"] = {"backend": BACKEND_NAME, **prov, "stack": stack.name, "cooling": stack.cooling.name,
                     "grid": [stack.grid_rows, stack.grid_cols], "ambient_c": stack.cooling.ambient_c,
                     "stack_meta": stack.meta, "sources": stack.sources, "assumptions": stack.assumptions,
                     "derived_materials": {
                         m.name: m.derived_from for m in stack.materials.values() if m.derived_from}}
    if keep_inputs:
        res["inputs"] = files
    if keep_grid:
        res["grid_c"] = [[[t - _ZERO_C_K for t in row] for row in layer] for layer in temps]
    return res


class SuperposedSteady:
    """Steady states of one stack from exact HotSpot anchors plus unit-power fields.

    The grid steady state is a direct sparse solve with constant conductivities and a
    fixed convection resistance, so temperature is affine in the power of each key:
    T(P) = T(P_a) + sum_k (P_k - P_a,k) * dT/dP_k. A request that differs from a solved
    anchor in at most ``max_missing`` keys without a stored field is answered from the
    anchor and those fields; otherwise it is solved exactly and becomes an anchor. The
    allowance grows by one with every such exact solve, so a stack that is asked often
    ends with a field for every key (each field costs one solve, like an anchor) and
    answers any further power map without HotSpot.
    Each stored field is the exact solve at ``FIELD_PROBE_W`` on its key alone, so
    rounding of the printed grid (0.01 K) contributes at most 0.005 K plus
    0.005 K * |dP| / FIELD_PROBE_W per key (5e-6 K per W at the 1 kW probe).
    """
    FIELD_PROBE_W = 1000.0

    def __init__(self, stack: Stack, workdir=None, *, max_missing: int = 16, max_anchors: int = 4, deck_key=None):
        self.stack, self.workdir, self.deck_key = stack, workdir, deck_key
        self.max_missing, self.max_anchors = max_missing, max_anchors
        self.anchors: List[Tuple[Dict[str, float], Any, Dict[str, Any], Dict[str, str]]] = []
        self.fields: Dict[str, Any] = {}
        self.field_inputs: Dict[str, Dict[str, str]] = {}
        self.exact_solves = self.fallbacks = 0
        self._lock = Lock()

    def _exact(self, power, timeout_s):
        res = steady_state(self.stack, power, workdir=self.workdir, keep_inputs=True, keep_grid=True,
                           timeout_s=timeout_s)
        self.exact_solves += 1
        files = res.pop("inputs")
        return res, files, _np().asarray(res["grid_c"], dtype=float) + _ZERO_C_K

    def steady(self, power: Mapping[str, float], timeout_s: Optional[float] = None) -> Dict[str, Any]:
        np = _np()
        power = {k: float(v) for k, v in power.items()}
        with self._lock:
            anchors = list(self.anchors)
        best = None
        for anchor in anchors:
            if set(anchor[0]) != set(power):
                continue
            delta = {k: w - anchor[0][k] for k, w in power.items() if w != anchor[0][k]}
            missing = [k for k in delta if k not in self.fields]
            if best is None or len(missing) < len(best[2]):
                best = (anchor, delta, missing)
        allowed = min(max(self.max_missing, self.fallbacks), _MAX_FIELDS - len(self.fields))
        if best is None or len(best[2]) > allowed:
            res, files, temps = self._exact(power, timeout_s)
            with self._lock:
                self.fallbacks += best is not None
                self.anchors.append((power, temps, res["source"], files))
                del self.anchors[:-self.max_anchors]
            return res
        (base, temps, prov, files), delta, missing = best
        amb = self.stack.cooling.ambient_c + _ZERO_C_K
        def unit_field(key):
            # A unit field is the exact solve of one deck at the probe power on one key, so it is
            # shared between responses of the same deck. Which fields a response uses, and so its
            # answers, still depends only on that response's own requests.
            stored = _unit_fields.get((self.deck_key, key)) if self.deck_key is not None else None
            if stored is None:
                probe = {k: (self.FIELD_PROBE_W if k == key else 0.0) for k in power}
                _, field_files, field = self._exact(probe, timeout_s)
                stored = (((field - amb) / self.FIELD_PROBE_W).astype(np.float32),
                          {name: _sha256_text(text) for name, text in sorted(field_files.items())})
                if self.deck_key is not None:
                    _unit_fields.put((self.deck_key, key), stored)
            with self._lock:
                self.fields[key], self.field_inputs[key] = stored

        # A unit field changes only the power values within the same deck.
        # Submit those right-hand sides in order so they share the native
        # factors. Concurrent requests otherwise trigger one-shot factorizations.
        workers = min(len(missing), solver_workers())
        if workers > 1 and _has_steady_factorization(prov):
            exe, manifest = find_binary()
            if manifest["binary_sha256"] == prov["binary_sha256"] and _steady_libraries(exe, dict(os.environ)):
                workers = 1
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(unit_field, missing))
        else:
            for key in missing:
                unit_field(key)
        temps = temps.copy()
        for key, dw in delta.items():
            temps += dw * self.fields[key]
        res = _steady_result(self.stack, power, temps.tolist(), dict(prov), None, False, False)
        temps -= _ZERO_C_K
        res["grid_c"] = temps.tolist()
        res["source"]["method"] = "superposition on an exact HotSpot anchor"
        res["source"]["superposition"] = {
            "anchor_power_w": dict(base), "field_probe_w": self.FIELD_PROBE_W,
            "unit_power_inputs_sha256": {k: dict(self.field_inputs[k]) for k in sorted(delta)}}
        return res


_DEFAULT_JOBS = 4
_MAX_FIELDS = 256  # per stack; one float32 field holds every cell of every layer


class _FieldStore:
    """Least recently used unit fields by deck and power key, bounded in bytes."""

    def __init__(self, limit_bytes):
        self.limit, self.size, self.rows, self.lock = limit_bytes, 0, OrderedDict(), Lock()

    def get(self, key):
        with self.lock:
            row = self.rows.get(key)
            if row is not None:
                self.rows.move_to_end(key)
            return row

    def put(self, key, row):
        size = row[0].nbytes
        with self.lock:
            if key in self.rows or size > self.limit:
                return
            while self.size + size > self.limit:
                _, old = self.rows.popitem(last=False)
                self.size -= old[0].nbytes
            self.rows[key] = row
            self.size += size


_unit_fields = _FieldStore(512 * 1024 * 1024)


def superposed_steady(stack: Stack, power_by_block: Mapping[str, float], *, responses: Dict[str, SuperposedSteady],
                      workdir=None, timeout_s: Optional[float] = None) -> Dict[str, Any]:
    """``steady_state(..., keep_grid=True)`` answered from this stack's response in ``responses``.

    ``responses`` belongs to the caller's assessment (PackageThermal.assess owns one per call), never to
    the process, so which anchors and fields exist depends only on that assessment's own request
    sequence and its results (including ``source.superposition``) do not depend on earlier requests.
    """
    zero = {k: 0.0 for k in power_by_block}
    # Rendering zero watts hides which regions receive each power key.
    # Include placement and alias fractions so an identical floorplan can be remapped safely.
    key = _sha256_text(json.dumps([
        find_binary()[1]["binary_sha256"], render_inputs(stack, zero), stack.power_split(),
        stack.power_aliases, sorted(stack.off_stack_power), stack.cooling.ambient_c, SuperposedSteady.FIELD_PROBE_W,
    ], sort_keys=True))
    engine = responses.get(key)
    if engine is None:
        engine = responses[key] = SuperposedSteady(stack, workdir, deck_key=key)
    return engine.steady(power_by_block, timeout_s)


def solver_workers() -> int:
    """Concurrent HotSpot processes for independent solves ($VLSR_HOTSPOT_JOBS, else up to
    ``_DEFAULT_JOBS`` usable cores, so many evaluations side by side stay within memory)."""
    value = os.environ.get(ENV_JOBS)
    if value:
        try:
            return max(1, int(value))
        except ValueError:
            raise StackError(f"${ENV_JOBS}: expected a positive integer, got {value!r}") from None
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return min(_DEFAULT_JOBS, cores)


def _np():
    import numpy
    return numpy


def _cell_centres(stack: Stack) -> Tuple[List[float], List[float]]:
    cw = stack.width_m / stack.grid_cols
    ch = stack.height_m / stack.grid_rows
    xs = [(j + 0.5) * cw for j in range(stack.grid_cols)]
    ys = [stack.height_m - (i + 0.5) * ch for i in range(stack.grid_rows)]   # row 0 = top
    return xs, ys


def _summarize(stack: Stack, temps: List[List[List[float]]]) -> Dict[str, Any]:
    xs, ys = _cell_centres(stack)
    tmax: Dict[str, float] = {}
    tmean: Dict[str, float] = {}
    hot: Dict[str, Dict[str, float]] = {}
    rmax: Dict[str, float] = {}
    rmean: Dict[str, float] = {}
    gmax: Dict[str, float] = {}
    warnings: List[str] = []
    for li, l in enumerate(stack.layers):
        grid = temps[li]
        cells = list(chain.from_iterable(grid))
        # Keep the original row-major additions, including rounding after each addition.
        tot = reduce(add, cells, 0.0)
        peak = max(chain((-math.inf,), cells))
        row, col = divmod(cells.index(peak), stack.grid_cols) if peak > -math.inf else (0, 0)
        tmax[l.name] = round(peak - _ZERO_C_K, 4)
        tmean[l.name] = round(tot / (stack.grid_rows * stack.grid_cols) - _ZERO_C_K, 4)
        hot[l.name] = {"x_mm": xs[col] / _MM, "y_mm": ys[row] / _MM, "t_c": peak - _ZERO_C_K}
        if l.group:
            gmax[l.group] = max(gmax.get(l.group, -math.inf), tmax[l.name])
        for r in l.regions:
            vals = [grid[i][j] for i, y in enumerate(ys) if r.y_m <= y < r.y_m + r.h_m
                    for j, x in enumerate(xs) if r.x_m <= x < r.x_m + r.w_m]
            if vals:
                rmax[f"{l.name}/{r.name}"] = round(max(vals) - _ZERO_C_K, 4)
                rmean[f"{l.name}/{r.name}"] = round(sum(vals) / len(vals) - _ZERO_C_K, 4)
            else:   # region smaller than a grid cell: report the cell containing its centre
                warnings.append(f"region {l.name}/{r.name} is smaller than a grid cell: its temperature is the "
                                f"average of the cell containing its centre (refine the grid)")
                cx, cy = r.x_m + r.w_m / 2, r.y_m + r.h_m / 2
                j = min(int(cx / (stack.width_m / stack.grid_cols)), stack.grid_cols - 1)
                i = min(int((stack.height_m - cy) / (stack.height_m / stack.grid_rows)), stack.grid_rows - 1)
                rmax[f"{l.name}/{r.name}"] = rmean[f"{l.name}/{r.name}"] = grid[i][j] - _ZERO_C_K
    n = len(stack.layers)
    junction = [tmax[l.name] for l in stack.layers if l.junction]
    return {
        "tmax_c_by_layer": tmax,
        "tmean_c_by_layer": tmean,
        "hotspot_by_layer": hot,
        "tmax_c_by_region": rmax,
        "tmean_c_by_region": rmean,
        "tmax_c_by_group": gmax,
        "tj_max_c": max(junction) if junction else None,
        "tmax_c_spreader": round(max(max(r) for r in temps[n]) - _ZERO_C_K, 4),
        "tmax_c_sink": round(max(max(r) for r in temps[n + 1]) - _ZERO_C_K, 4),
        "ambient_c": stack.cooling.ambient_c,
        "warnings": warnings,
    }


LimitSpec = Union[float, Mapping[str, float]]


def _limit_masks(stack: Stack, tj_max_c: LimitSpec) -> List[Tuple[str, int, Optional[List[Tuple[int, int]]], float]]:
    """Temperature limits as (label, layer index, cells or None = whole layer, limit degC).

    ``tj_max_c`` is a float (every junction layer) or a mapping whose keys are any of:
    a tier/group name (its junction layers), a layer name, ``"layer/region"`` (that
    region's cells), or a power key (cells of the regions carrying it, in junction
    layers - e.g. ``{"logic": 105, "hbm_base": 95}`` for a 2.5D tier). Where limits
    overlap, all apply."""
    if isinstance(tj_max_c, (int, float)):
        out = [(l.name, i, None, float(tj_max_c)) for i, l in enumerate(stack.layers) if l.junction]
        if not out:
            raise StackError(f"stack {stack.name!r} marks no junction layer; pass limits by layer name")
        return out
    xs, ys = _cell_centres(stack)

    def cells_of(r: Region) -> List[Tuple[int, int]]:
        cells = [(i, j) for i, y in enumerate(ys) if r.y_m <= y < r.y_m + r.h_m
                 for j, x in enumerate(xs) if r.x_m <= x < r.x_m + r.w_m]
        if not cells:   # region smaller than a cell: the cell containing its centre (as _summarize)
            cx, cy = r.x_m + r.w_m / 2, r.y_m + r.h_m / 2
            j = min(int(cx / (stack.width_m / stack.grid_cols)), stack.grid_cols - 1)
            i = min(int((stack.height_m - cy) / (stack.height_m / stack.grid_rows)), stack.grid_rows - 1)
            cells = [(i, j)]
        return cells

    groups = {l.group for l in stack.layers if l.group}
    names = {l.name: i for i, l in enumerate(stack.layers)}
    keys = set(stack.power_keys())
    out: List[Tuple[str, int, Optional[List[Tuple[int, int]]], float]] = []
    for key, v in tj_max_c.items():
        if key == "*":
            continue
        lim = float(v)
        before = len(out)
        if key in groups:
            out += [(key, i, None, lim) for i, l in enumerate(stack.layers) if l.group == key and l.junction]
        elif key in names:
            out.append((key, names[key], None, lim))
        elif "/" in key and key.split("/", 1)[0] in names:
            lname, rname = key.split("/", 1)
            li = names[lname]
            reg = next((r for r in stack.layers[li].regions if r.name == rname), None)
            if reg is None:
                raise StackError(f"limit {key!r}: layer {lname!r} has no region {rname!r}")
            out.append((key, li, cells_of(reg), lim))
        elif key in keys:
            for i, l in enumerate(stack.layers):
                if l.junction:
                    cells = [c for r in l.regions if key in r.keys for c in cells_of(r)]
                    if cells:
                        out.append((key, i, cells, lim))
        else:
            raise StackError(f"limit key {key!r} is not a tier, layer, layer/region or power key of stack "
                             f"{stack.name!r}")
        if len(out) == before:
            raise StackError(f"limit key {key!r} selects no junction cells in stack {stack.name!r} (a tier with no "
                             f"junction layer, or a power key only in non-junction layers): name a layer instead")
    if "*" in tj_max_c:
        default = float(tj_max_c["*"])
        for i, layer in enumerate(stack.layers):
            if not layer.junction:
                continue
            covered = [cells for _, li, cells, _ in out if li == i]
            if any(cells is None for cells in covered):
                continue
            cells = {cell for mask in covered for cell in mask}
            remaining = [cell for cell in _mask_cells(stack, None) if cell not in cells]
            if remaining:
                out.append((layer.name, i, remaining, default))
    return out


def _mask_cells(stack: Stack, cells: Optional[List[Tuple[int, int]]]) -> Iterable[Tuple[int, int]]:
    if cells is not None:
        return cells
    return ((i, j) for i in range(stack.grid_rows) for j in range(stack.grid_cols))


def max_power_scale_report(stack: Stack, power_by_block: Mapping[str, float],
                           tj_max_c: Union[float, Mapping[str, float]], *,
                           fixed_power_by_block: Optional[Mapping[str, float]] = None,
                           tol_c: float = 0.01, workdir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Largest s with max_cell T(fixed + s * power) <= limit on every limited layer.

    HotSpot's steady state is linear in power (constant conductivities, leakage loop
    off), so T_cell(s) = T_amb + dT_fixed,cell + s * dT_scaled,cell exactly. Two runs
    give those fields; s is then found by bisection on the field (tolerance ``tol_c``
    in degC on the limiting cell), and a third run at s confirms it.
    """
    masks = _limit_masks(stack, tj_max_c)
    fixed = dict(fixed_power_by_block or {})
    _require_keys(stack, power_by_block, fixed)
    if not any(v > 0 for v in resolve_power(stack, power_by_block, require_all=False)[0].values()):
        raise StackError("power_by_block has no positive on-stack entry to scale")
    amb_k = stack.cooling.ambient_c + _ZERO_C_K

    def field(power: Mapping[str, float]) -> Tuple[List[List[List[float]]], Dict[str, Any]]:
        """Temperatures (K) for ``power``, computed at a probe total of PROBE_W and scaled back
        (linear model), so HotSpot's 0.01 K print does not limit the precision for small powers."""
        on, _off = resolve_power(stack, power, require_all=False)
        total = sum(on.values())
        g = PROBE_W / total
        full = {k: on.get(k, 0.0) * g for k in stack.power_keys()}
        files = render_inputs(stack, full)
        temps, prov = _steady_grid(stack, files, workdir)
        return [[[amb_k + (t - amb_k) / g for t in row] for row in layer] for layer in temps], prov

    scaled, prov = field(power_by_block)
    fixed_on = resolve_power(stack, fixed, require_all=False)[0] if fixed else {}
    if any(v > 0 for v in fixed_on.values()):
        fixed_t, _ = field(fixed_on)
    else:
        fixed_t = None       # no fixed power, or all of it off-stack: adds nothing
    def worst(s: float) -> Tuple[float, str]:
        """max over limits of (T - limit) at scale s, and the limit's label."""
        best = (-math.inf, "")
        for label, li, cells, limit_c in masks:
            lim = limit_c + _ZERO_C_K
            for i, j in _mask_cells(stack, cells):
                t = amb_k + (scaled[li][i][j] - amb_k) * s
                if fixed_t is not None:
                    t += fixed_t[li][i][j] - amb_k
                if t - lim > best[0]:
                    best = (t - lim, label)
        return best

    limits_c = {label: lim for label, _, _, lim in masks}
    m0, lab0 = worst(0.0)
    if m0 > 0:
        return {"scale": 0.0, "feasible_at_zero": False, "limiting": lab0,
                "limits_c": limits_c, "note": "fixed power alone exceeds the limit", "source": {
                    "backend": BACKEND_NAME, **prov}}
    hi = 1.0
    while worst(hi)[0] < 0:
        hi *= 2.0
        if hi > 1e12:
            raise HotSpotRunError("scaled power does not heat any limited layer")
    lo = 0.0
    # slope of the limiting cell is >= (min dT) so a temperature tolerance maps to a scale tolerance
    while True:
        mid = 0.5 * (lo + hi)
        if worst(mid)[0] <= 0:
            lo = mid
        else:
            hi = mid
        if worst(lo)[0] > -tol_c or (hi - lo) <= 1e-12 * hi:
            break
    s = lo
    check_power = {k: 0.0 for k in stack.power_keys()}
    for k, v in resolve_power(stack, power_by_block, require_all=False)[0].items():
        check_power[k] += v * s
    for k, v in fixed_on.items():
        check_power[k] += v
    check = steady_state(stack, check_power, workdir=workdir, keep_grid=True)
    margins: Dict[str, float] = {}
    for label, li, cells, limit_c in masks:
        tmax = max(check["grid_c"][li][i][j] for i, j in _mask_cells(stack, cells))
        margins[label] = min(margins.get(label, math.inf), limit_c - tmax)
    limiting = min(margins, key=margins.get)
    # HotSpot writes temperatures with 0.01 K resolution: allow that rounding.
    if margins[limiting] < -(tol_c + 0.01):
        raise HotSpotRunError(f"confirmation run at s={s:.6g} exceeds the limit {limiting!r} by "
                              f"{-margins[limiting]:.3f} C (model not linear?)")
    check.pop("grid_c")
    return {"scale": s, "limiting": limiting, "limits_c": limits_c, "margin_c": margins,
            "tmax_c_by_layer_at_scale": check["tmax_c_by_layer"], "tol_c": tol_c, "warnings": check["warnings"],
            "method": "linear superposition of HotSpot runs + bisection, confirmed by a run at the scale",
            "source": check["source"]}


def max_power_scale(stack: Stack, power_by_block: Mapping[str, float],
                    tj_max_c: Union[float, Mapping[str, float]], **kw: Any) -> float:
    """Scale of ``power_by_block`` at which the hottest limited layer reaches its limit
    (> 1 means headroom; the evaluator clips to 1 when throttling)."""
    return float(max_power_scale_report(stack, power_by_block, tj_max_c, **kw)["scale"])


# ======================================================================================
# Stacks drawn from a HardwareSpec
# ======================================================================================

# Every geometric value the spec does not state, with the reason it is used, lives in
# physical/hotspot/generator.yaml (sourced, or a declared assumption). Pass
# ``assume={key: value}`` to stack_from_hardware to change one; the generated stack then
# records "caller override" for it. The values match physical/hotspot/make_tiles.py, which drew
# the hand-written tile stacks (tests check the two agree).
GENERATOR_FILE = resource_path("physical", "hotspot", "generator.yaml")
_GEN_CACHE: Dict[str, Tuple[Any, str]] = {}


def generator_assumptions() -> Dict[str, Tuple[Any, str]]:
    """{key: (value, justification or source)} from physical/hotspot/generator.yaml."""
    if not _GEN_CACHE:
        for k, rec in _load_doc(GENERATOR_FILE).items():
            why = rec.get("why") or (rec.get("assumptions") or {}).get("value") or rec.get("source")
            if not why:
                raise StackError(f"{GENERATOR_FILE}: {k} has neither a source nor an assumption")
            v = rec["value"]
            _GEN_CACHE[k] = (tuple(v) if isinstance(v, list) else v, str(why))
    return _GEN_CACHE


class _GenTable(Mapping):
    """Read-only view of generator_assumptions() (loaded on first use)."""

    def __getitem__(self, k: str) -> Tuple[Any, str]:
        return generator_assumptions()[k]

    def __iter__(self):
        return iter(generator_assumptions())

    def __len__(self) -> int:
        return len(generator_assumptions())


GEN_ASSUMPTIONS: Mapping[str, Tuple[Any, str]] = _GenTable()


def _gen_value(key: str, assume: Mapping[str, Any]) -> Any:
    return assume[key] if key in assume else GEN_ASSUMPTIONS[key][0]


def materials_library(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """The sourced materials library (physical/hotspot/materials.yaml) as a dict."""
    return _load_doc(Path(path) if path else resource_path("physical", "hotspot", "materials.yaml"))


def _area(x: Any) -> float:
    v = getattr(x, "area_mm2", None)
    return float(v) if v else 0.0


def stack_dict_from_hardware(hw: Any, cooler: Union[str, Mapping[str, Any]], *,
                             assume: Optional[Mapping[str, Any]] = None, order: Optional[Sequence[str]] = None,
                             materials: Union[str, Mapping[str, Any]] = "inline") -> Dict[str, Any]:
    """A stack description (stack_from_dict / YAML) drawn from a HardwareSpec.

    From the spec: compute units' and memory levels' ``area_mm2``, levels' ``location``
    (``on_die`` blocks on the compute die, ``stacked_3d`` dies in the compute die's stack,
    ``package_25d`` dies beside it on an interposer, ``off_package`` off the stack) and
    ``technology`` (SRAM / DRAM / HBM), and ``package.kind`` / ``package.area_mm2`` (the
    compute die). Everything else is GEN_ASSUMPTIONS, recorded in the stack's
    ``assumptions``. Power keys are the spec's unit and level names, so the evaluator's
    power by unit / level maps 1:1 (links still need a placement rule).
    """
    assume = dict(assume or {})
    unknown = set(assume) - set(GEN_ASSUMPTIONS)
    if unknown:
        raise StackError(f"assume: unknown keys {sorted(unknown)} (have {sorted(GEN_ASSUMPTIONS)})")
    pkg = hw.package
    kind = pkg.kind
    if kind not in ("2d", "2.5d", "3d"):
        raise StackError(f"{hw.name}: package.kind {kind!r} does not say how the dies are stacked")
    die_area = float(pkg.area_mm2 or 0.0)
    if die_area <= 0:
        raise StackError(f"{hw.name}: package.area_mm2 (the compute die) is required")
    levels = list(hw.memory)
    stacked = [m for m in levels if m.location == "stacked_3d"]
    side25 = [m for m in levels if m.location == "package_25d"]
    if stacked and kind != "3d":
        raise StackError(f"{hw.name}: stacked_3d levels {[m.name for m in stacked]} need package.kind 3d")
    if kind == "2.5d" and not side25:
        raise StackError(f"{hw.name}: package.kind 2.5d but no package_25d level to place beside the compute die")
    used: Dict[str, str] = {}

    def val(key: str) -> Any:
        used[key] = (f"caller override (stack_from_hardware assume={{{key!r}: {assume[key]!r}}}) of the generator's "
                     f"default {GEN_ASSUMPTIONS[key][0]!r}, whose basis is: {GEN_ASSUMPTIONS[key][1]}"
                     if key in assume else GEN_ASSUMPTIONS[key][1])
        return _gen_value(key, assume)

    t_top, t_tsv, t_beol, t_dev = val("top_die_um"), val("tsv_die_um"), val("beol_um"), val("device_um")
    nb = int(val("bulk_sublayers"))
    is_sram = lambda m: (getattr(m, "technology", None) or "").lower() == "sram"
    is_hbm = lambda m: (getattr(m, "technology", None) or "").lower().startswith("hbm")

    # ---- compute die floorplan (mm, origin at the die's lower-left corner) ----
    val("layout")
    blocks = [(u.name, _area(u), "unit") for u in hw.compute if _area(u) > 0]
    blocks += [(m.name, _area(m), "level") for m in levels if m.location == "on_die" and _area(m) > 0]
    no_area = [u.name for u in hw.compute if _area(u) <= 0]
    no_area += [m.name for m in levels if m.location == "on_die" and _area(m) <= 0]
    area_tol = (_GEOM_TOL_M / _MM) ** 2          # mm^2: the floorplans' own resolution
    block_sum = sum(a for _, a, _ in blocks)
    if block_sum - die_area > area_tol:
        raise StackError(f"{hw.name}: on-die areas sum to {block_sum} mm2, more than package.area_mm2 {die_area}")
    fabric = getattr(hw, "meta", {}).get("fabric", {})
    logic_die = next((die["name"] for die in fabric.get("dies", ()) if die["role"] == "logic"), None)
    outline = (fabric.get("floorplan") or {}).get("dies", {}).get(logic_die)
    if outline is not None:
        w_die, h_die = outline["width_mm"], outline["height_mm"]
        used["layout"] = "On-die block strips have the declared compute outline's height."
    elif logic_die is not None:
        w_die = h_die = math.sqrt(die_area)
        used["layout"] = "On-die block strips have the derived square compute outline's height."
    else:
        h_die = math.sqrt(blocks[0][1]) if blocks else math.sqrt(die_area)
        w_die = die_area / h_die
    device_blocks: List[Tuple[str, Tuple[float, float, float, float], Tuple[str, ...]]] = []
    x = 0.0
    for name, a, _ in blocks:
        device_blocks.append((name, (x, 0.0, a / h_die, h_die), (name,)))
        x += a / h_die
    rest = die_area - block_sum
    if no_area:
        val("no_area_units")
        if rest > area_tol:
            device_blocks.append(("compute_rest", (x, 0.0, rest / h_die, h_die), tuple(no_area)))
        else:
            units = {u.name for u in hw.compute}
            hosts = [i for i, (n, _, _) in enumerate(device_blocks) if n in units] or list(range(len(device_blocks)))
            if not hosts:
                raise StackError(f"{hw.name}: units {no_area} have no area and no block to share")
            for i in hosts:
                n, r, ks = device_blocks[i]
                device_blocks[i] = (n, r, ks + tuple(no_area))
    elif rest > area_tol:
        device_blocks.append(("compute_rest", (x, 0.0, rest / h_die, h_die), ()))

    # ---- 3D column: dies from substrate to sink ----
    def die_rect_in(area: float) -> Tuple[float, float, float, float]:
        if area <= 0:
            val("stacked_die_without_area")
            return (0.0, 0.0, w_die, h_die)
        if area - die_area > area_tol:
            raise StackError(f"stacked die of {area} mm2 is larger than the compute die {die_area} mm2")
        s = math.sqrt(area)
        if s - min(w_die, h_die) > _GEOM_TOL_M / _MM:   # keep it on the footprint: same aspect as the compute die
            return (0.0, (h_die - area / w_die) / 2, w_die, area / w_die)
        return ((w_die - s) / 2, (h_die - s) / 2, s, s)

    names3 = ["__compute__"] + [m.name for m in stacked]
    if order is not None:
        used["order_3d"] = f"caller order {list(order)}"
        seq = [("__compute__" if n == "compute" else n) for n in order]
        if sorted(seq) != sorted(names3):
            raise StackError(f"order {list(order)} must list 'compute' and every stacked_3d level {names3[1:]}")
    elif stacked:
        val("order_3d")
        seq = [m.name for m in stacked if not is_sram(m)] + ["__compute__"] + [m.name for m in stacked if is_sram(m)]
    else:
        seq = ["__compute__"]
    # A stacked level with MemoryLevel.tiers = n is n identical dies of area_mm2 / n, adjacent in
    # the order; its power key is drawn on every tier, so the stack splits the level's power over
    # them by region volume: 1/n each (uniform placement serves 1/n of the bytes from each tier, and
    # the tiers leak alike).
    tier_of: Dict[str, Tuple[str, int, int]] = {}
    dies_seq: List[str] = []
    for n in seq:
        m = next((mm for mm in stacked if mm.name == n), None)
        k_tiers = int(getattr(m, "tiers", None) or 1) if m is not None else 1
        for k in range(k_tiers):
            d = n if k_tiers == 1 else f"{n}_t{k}"
            tier_of[d] = (n, k, k_tiers)
            dies_seq.append(d)
    seq = dies_seq
    tiered = {lvl: t for lvl, _, t in tier_of.values() if t > 1}
    if len(seq) > 1:
        val("faces")
        val("bond_um")
        val("fill_3d")

    # A column is a list of segments (bottom to top): (thickness_um, part, die, regions, fill),
    # regions = [(name, rect_mm relative to the column origin, material, keys)].
    Seg = Tuple[float, str, str, List[Tuple[str, Tuple[float, float, float, float], str, Tuple[str, ...]]],
                Optional[str]]

    def die_segments(die: str, height: float, face: str, rect, mats: Mapping[str, str],
                     device_regions, bulk_keys: Tuple[str, ...] = ()) -> List[Seg]:
        t_bulk = height - t_beol - t_dev
        if t_bulk <= 0:
            raise StackError(f"die {die}: height {height} um is not above BEOL + device ({t_beol + t_dev} um)")
        beol = (t_beol, "beol", die, [(f"{die}_beol", rect, mats["beol"], ())], None)
        dev = (t_dev, "device", die, device_regions, None)
        bulks = [(t_bulk / nb, "bulk", die, [(f"{die}_bulk", rect, mats["bulk"], bulk_keys)], None)
                 for _ in range(nb)]
        return [beol, dev] + bulks if face == "down" else bulks + [dev, beol]

    si = {"beol": "beol", "device": "silicon", "bulk": "silicon"}
    compute_label = hw.compute[0].name if len(hw.compute) == 1 else "compute"
    network = hw.meta.get("package_network", hw.meta.get("fabric", {}))
    hosts = {row["host"] for row in network.get("network_levels", {}).values()}
    logic_host = next(iter(hosts)) if len(hosts) == 1 else None
    logic_regions = [(name, r, "silicon", ks) for name, r, ks in device_blocks]
    col_compute: List[Seg] = []
    for i, n in enumerate(seq):
        top = i == len(seq) - 1
        face = "up" if (i == 0 and len(seq) > 1) else "down"
        height = t_top if top else t_tsv
        if n == "__compute__":
            rect = (0.0, 0.0, w_die, h_die)
            segs = die_segments(f"{compute_label}_die", height, face, rect, si, logic_regions)
        else:
            lvl, _k, k_tiers = tier_of[n]
            m = next(mm for mm in stacked if mm.name == lvl)
            rect = die_rect_in(_area(m) / k_tiers)
            segs = die_segments(f"{n}_die", height, face, rect, si, [(n, rect, "silicon", (lvl,))])
            segs = [(t, p, d, regs, _gen_value("fill_3d", assume)) for t, p, d, regs, _ in segs]
        if i > 0:
            col_compute.append((t_bond_val(val), "bond", "bond", [("bond", (0.0, 0.0, w_die, h_die), "hybrid_bond", ())],
                                None))
        col_compute += segs

    # ---- 2.5D dies beside the compute column ----
    cols: List[Tuple[str, Tuple[float, float], List[Seg]]] = [(compute_label, (w_die, h_die), col_compute)]
    for m in side25:
        if is_hbm(m):
            ow, oh = val("hbm_outline_mm")
            if _area(m) > 0:
                ow = oh = math.sqrt(_area(m))
                used.pop("hbm_outline_mm", None)
            height = val("hbm_height_um")
            mat = val("hbm_material")
            val("hbm_power")
            rect = (0.0, 0.0, ow, oh)
            segs = die_segments(f"{m.name}_die", height, "down", rect, {"beol": "beol", "device": "silicon",
                                                                      "bulk": mat},
                                [(m.name, rect, "silicon", (m.name,))], bulk_keys=(m.name,))
        else:
            if _area(m) <= 0:
                raise StackError(f"{hw.name}: package_25d level {m.name} needs area_mm2 for its die")
            s = math.sqrt(_area(m))
            rect = (0.0, 0.0, s, s)
            ow, oh = s, s
            segs = die_segments(f"{m.name}_die", t_top, "down", rect, si, [(m.name, rect, "silicon", (m.name,))])
        cols.append((m.name, (ow, oh), segs))

    # ---- flat top: every column as tall as the tallest ----
    heights = [sum(sg[0] for sg in segs) for _, _, segs in cols]
    h_max = max(heights)
    for ci, (name, (cw, ch), segs) in enumerate(cols):
        dh = h_max - heights[ci]
        if dh > _GEOM_TOL_M / _UM:
            val("flat_top")
            segs.append((dh, "spacer", name, [(f"{name}_spacer", (0.0, 0.0, cw, ch), "silicon", ())], None))

    # ---- x-y placement: compute column, then 2.5D dies in a row, vertically centred ----
    gap = val("gap_mm") if len(cols) > 1 else 0.0
    H = max(ch for _, (cw, ch), _ in cols)
    origins = []
    x = 0.0
    for name, (cw, ch), _ in cols:
        origins.append((x, (H - ch) / 2))
        x += cw + gap
    W = x - gap
    if len(cols) > 1:
        val("fill_25d")
        val("interposer_um")
        val("ubump_um")

    # ---- z slabs ----
    bounds = sorted({round(z, 9) for _, _, segs in cols for z in _cumsum([sg[0] for sg in segs])})
    layers: List[Dict[str, Any]] = []
    if len(cols) > 1:
        layers.append({"layer": {"name": "interposer", "thickness_um": _gen_value("interposer_um", assume),
                                 "material": "silicon", "assumptions": {"thickness_um": used["interposer_um"]}}})
        layers.append({"layer": {"name": "ubump", "thickness_um": _gen_value("ubump_um", assume),
                                 "material": "underfill", "assumptions": {"thickness_um": used["ubump_um"]}}})
    names_seen: Dict[str, int] = {}
    z0 = 0.0
    for z1 in bounds[1:] if bounds and bounds[0] == 0.0 else bounds:
        regions = []
        parts = []
        junction = False
        for (cname, (cw, ch), segs), (ox, oy) in zip(cols, origins):
            seg = _segment_at(segs, (z0 + z1) / 2)
            t, part, die, regs, fill = seg
            parts.append((die, part))
            covered = []
            for rname, (rx, ry, rw, rh), mat, ks in regs:
                rr = Region(name=rname, x_m=(ox + rx) * _MM, y_m=(oy + ry) * _MM, w_m=rw * _MM, h_m=rh * _MM)
                covered.append(rr)
                reg = {"name": rname, "rect_mm": _rect6(ox + rx, oy + ry, rw, rh),
                       "material": mat}
                if ks:
                    reg["power"] = list(ks) if len(ks) > 1 else ks[0]
                    if logic_host and regs is logic_regions:
                        reg["die"] = logic_host
                regions.append(reg)
                if part == "device" and ks:
                    junction = True
            if fill is not None:
                for k, (fx, fy, fw, fh) in enumerate(_complement((ox * _MM, oy * _MM, cw * _MM, ch * _MM), covered)):
                    regions.append({"name": f"{die}_ring{k}", "rect_mm": _rect6(fx / _MM, fy / _MM, fw / _MM, fh / _MM),
                                    "material": fill})
        die0, part0 = parts[0]
        base = f"{die0}_{part0}"
        seen_n = names_seen.get(base, 0)
        names_seen[base] = seen_n + 1
        lname = f"{base}{seen_n}" if seen_n else base
        default = _gen_value("fill_25d", assume) if len(cols) > 1 else "silicon"
        entry = {"name": lname, "thickness_um": round(z1 - z0, 6), "material": default, "regions": regions,
                 "dissipates": any("power" in r for r in regions), "junction": junction,
                 "source": "drawn by stack_from_hardware: thicknesses from the assumptions listed for this stack",
                 "group": die0}
        layers.append({"layer": entry})
        z0 = z1
    layers.append({"layer": {"name": "tim1", "thickness_um": val("tim_um"), "material": val("tim"),
                             "source": GEN_ASSUMPTIONS["tim_um"][1]}})

    grid_rule = val("grid")
    if isinstance(grid_rule, str):
        rows, cols_n = _grid_for(W, H, int(_load_doc(GENERATOR_FILE)["grid"]["short_side_cells"]))
    else:
        rows, cols_n = tuple(grid_rule)
    lib = materials_library() if materials == "inline" else (materials if isinstance(materials, Mapping)
                                                             else {"include": materials})
    cooling = with_cooler(cooler)["cooling"] if isinstance(cooler, str) else dict(cooler)
    spec_src = (f"drawn by vlsr.backends.hotspot.stack_from_hardware from HardwareSpec {hw.name!r}: "
                f"package.kind {kind}, package.area_mm2 {die_area} (compute die "
                f"{round(w_die, 6)} x {round(h_die, 6)} mm); on-die blocks "
                f"{[(n, a) for n, a, _ in blocks]} mm2 (area_mm2); stacked_3d dies "
                f"{[(m.name, _area(m) or None) for m in stacked]}"
                + "".join(f"; {lvl} in {t} tiers of {_area(next(mm for mm in stacked if mm.name == lvl)) / t:.6g} mm2 "
                          f"each, its power split over them by region volume, 1/{t} each (uniform placement: each "
                          f"tier serves 1/{t} of the bytes; leakage alike)" for lvl, t in tiered.items())
                + "; package_25d dies "
                f"{[(m.name, _area(m) or None) for m in side25]}; off_package "
                f"{[m.name for m in levels if m.location == 'off_package']}")
    return {
        "name": f"{hw.name}_stack",
        "footprint_mm": [round(W, 6), round(H, 6)],
        "grid": {"rows": int(rows), "cols": int(cols_n)},
        "source": spec_src,
        "assumptions": {"grid": used["grid"]},
        "materials": lib,
        "cooling": cooling,
        "stack": layers,
        "off_stack_power": [m.name for m in levels if m.location == "off_package"],
        "meta": {"generated_from": hw.name, "generator": "stack_from_hardware",
                 "generator_assumptions": {k: {"value": _gen_value(k, assume), "why": v} for k, v in used.items()},
                 "power_keys": [k for k in _ordered_keys(layers)], "die_order_bottom_to_top": seq},
    }


def _rect6(x: float, y: float, w: float, h: float) -> List[float]:
    """[x, y, w, h] in mm rounded at the edges (6 decimals, the stack files' resolution), so regions
    that meet share one rounded edge instead of overlapping by a rounding step."""
    x0, y0, x1, y1 = round(x, 6), round(y, 6), round(x + w, 6), round(y + h, 6)
    return [x0, y0, round(x1 - x0, 6), round(y1 - y0, 6)]


def t_bond_val(val: Any) -> float:
    return float(val("bond_um"))


def _cumsum(ts: Sequence[float]) -> List[float]:
    out, z = [0.0], 0.0
    for t in ts:
        z += t
        out.append(z)
    return out


def _segment_at(segs: Sequence[Any], z: float) -> Any:
    lo = 0.0
    for sg in segs:
        if lo <= z < lo + sg[0]:
            return sg
        lo += sg[0]
    raise StackError(f"no segment at height {z} um")


def _grid_for(w: float, h: float, short: int) -> Tuple[int, int]:
    """``short`` cells on the short side, short x 2^round(log2(aspect)) on the long side."""
    ratio = max(w, h) / min(w, h)
    long = short * 2 ** int(round(math.log2(ratio)))
    return (short, long) if w >= h else (long, short)


def _ordered_keys(layers: Sequence[Mapping[str, Any]]) -> List[str]:
    keys: List[str] = []
    for e in layers:
        for r in e["layer"].get("regions") or []:
            p = r.get("power")
            for k in ([p] if isinstance(p, str) else (p or [])):
                if k not in keys:
                    keys.append(k)
    return keys


def stack_from_hardware(hw: Any, cooler: Union[str, Mapping[str, Any]], *,
                        assume: Optional[Mapping[str, Any]] = None, order: Optional[Sequence[str]] = None) -> Stack:
    """Stack drawn from a HardwareSpec (see stack_dict_from_hardware) with ``cooler`` (a name in
    physical/hotspot/cooling.yaml or a cooling dict)."""
    return stack_from_dict(stack_dict_from_hardware(hw, cooler, assume=assume, order=order))


# ======================================================================================
# Linear response: one HotSpot run per power key, then any power map without HotSpot
# ======================================================================================

# Probe power per key for LinearResponse. Numerical, not physical: HotSpot prints
# temperatures to 0.01 K, so the probe must raise the stack by far more than that;
# 1 kW raises these stacks by 10^2-10^3 K (resolution < 1e-4 of the rise), and the
# model is linear so the magnitude does not otherwise matter (tests check superposition).
PROBE_W = 1000.0


def response_digest(stack: Stack) -> str:
    """Key the exact basis inputs and the installed binary, including fractions in each probe."""
    _, manifest = find_binary()
    digest = hashlib.sha256(manifest["binary_sha256"].encode())
    keys = stack.power_keys()
    # The response stores fields by power key even when renamed keys render identical inputs.
    digest.update(json.dumps(keys).encode())
    for key in keys:
        power = {k: (PROBE_W if k == key else 0.0) for k in keys}
        for filename, source in sorted(render_inputs(stack, power).items()):
            digest.update(filename.encode())
            digest.update(_sha256_text(source).encode())
    return digest.hexdigest()


class LinearResponse:
    """Per-power-key temperature-rise fields of a stack (K per W, every grid cell of every
    layer). HotSpot's steady state is linear in power, so the temperature for any power
    map is T_amb + sum_k P_k * field_k exactly; this object answers ``steady`` and
    ``max_power_scale`` from the fields with no further HotSpot runs (use it inside sweeps).
    """

    def __init__(self, stack: Stack, workdir: Optional[Union[str, Path]] = None):
        self.stack = stack.validate()
        self.keys = stack.power_keys()
        self.fields: Dict[str, List[List[List[float]]]] = {}
        self.sources: Dict[str, Any] = {}
        n = len(stack.layers)
        budget = SolverBudget(_RESPONSE_BUDGET_S)
        cells = (n + 2) * stack.grid_rows * stack.grid_cols
        if cells * len(self.keys) > 1_000_000:
            raise HotSpotBudgetError("HotSpot archived fixture exceeds the response field size budget")
        for key in self.keys:
            power = {k: (PROBE_W if k == key else 0.0) for k in self.keys}
            files = render_inputs(stack, power)
            budget.charge(cells, what="HotSpot archived fixture response")
            temps, prov = _steady_grid(stack, files, workdir)
            amb = stack.cooling.ambient_c + _ZERO_C_K
            self.fields[key] = [[[(t - amb) / PROBE_W for t in row] for row in layer] for layer in temps]
            self.sources[key] = prov
        self.source = {"backend": BACKEND_NAME, "method": "linear superposition of per-key HotSpot runs",
                       "probe_w": PROBE_W, "runs": self.sources, "stack": stack.name, "cooling": stack.cooling.name,
                       "sources": stack.sources, "assumptions": stack.assumptions}

    def _check(self, power: Mapping[str, float], require_all: bool = True) -> Dict[str, float]:
        on, _off = resolve_power(self.stack, power, require_all=require_all)
        return on

    def grid_c(self, power: Mapping[str, float]) -> List[List[List[float]]]:
        p = self._check(power)
        amb = self.stack.cooling.ambient_c
        layers = len(self.stack.layers) + 2
        out = []
        for li in range(layers):
            out.append([[amb + sum(pw * self.fields[k][li][i][j] for k, pw in p.items())
                         for j in range(self.stack.grid_cols)] for i in range(self.stack.grid_rows)])
        return out

    def steady(self, power: Mapping[str, float]) -> Dict[str, Any]:
        """Same summary as steady_state(), from the fields."""
        grid = self.grid_c(power)
        temps_k = [[[t + _ZERO_C_K for t in row] for row in layer] for layer in grid]
        res = _summarize(self.stack, temps_k)
        res["source"] = self.source
        return res

    def max_power_scale(self, power: Mapping[str, float], tj_max_c: Union[float, Mapping[str, float]],
                        fixed_power: Optional[Mapping[str, float]] = None) -> float:
        """Largest s with T(fixed + s * power) <= limit on every limited layer (closed form
        on the superposed fields: min over cells of (limit - T_amb - fixed rise) / scaled rise)."""
        masks = _limit_masks(self.stack, tj_max_c)
        _require_keys(self.stack, power, fixed_power)
        p = self._check(power, require_all=False)
        f = self._check(fixed_power or {}, require_all=False)
        amb = self.stack.cooling.ambient_c
        if not any(p.values()) and not any(f.values()):
            return 0.0 if any(limit < amb for _, _, _, limit in masks) else math.inf
        best = math.inf
        for _label, li, cells, lim in masks:
            for i, j in _mask_cells(self.stack, cells):
                rise = sum(pw * self.fields[k][li][i][j] for k, pw in p.items())
                base = sum(pw * self.fields[k][li][i][j] for k, pw in f.items())
                room = lim - amb - base
                if room < 0:
                    return 0.0
                if rise > 0:
                    best = min(best, room / rise)
        if best is math.inf:
            raise StackError("the scaled power heats no limited layer")
        return best


# ======================================================================================
# Thermal slot for the evaluator: limit(hw, power_by_unit) -> allowed_power_scale
# ======================================================================================

def limit(hw: Any, power_by_unit: Mapping[str, float], *, stack: Optional[Stack] = None,
          tj_max_c: Optional[LimitSpec] = None) -> float:
    """Thermal-slot entry point: allowed power scale (> 1 = headroom; the evaluator clips).

    When package geometry is only partly specified,
    the stack, cooler and limit come from ``hw.meta["hotspot"]`` =
    ``{"stack": <stack YAML path>, "cooler": <name in physical/hotspot/cooling.yaml>,
    "tj_max_c": <float or {tier|layer|layer/region|power key: degC}>}`` or from the
    keyword arguments. Power keys must be power keys of the stack; memory levels the
    spec places ``off_package`` are added to the stack's off_stack_power (their power is
    reported, not placed on the die). Any other unknown key raises."""
    meta = (getattr(hw, "meta", None) or {}).get("hotspot", {})
    if stack is None:
        if "stack" not in meta:
            raise StackError("hotspot thermal backend needs a stack: pass stack= or set hw.meta['hotspot']"
                             "['stack'] to a stack YAML path")
        stack = load_stack(meta["stack"], with_cooler(meta["cooler"]) if meta.get("cooler") else None)
    lim = tj_max_c if tj_max_c is not None else meta.get("tj_max_c")
    if lim is None:
        raise StackError("hotspot thermal backend needs tj_max_c (no default junction limit)")
    off = [m.name for m in (getattr(hw, "memory", None) or [])
           if getattr(m, "location", None) == "off_package" and m.name in power_by_unit
           and m.name not in stack.power_keys() and m.name not in stack.off_stack_power
           and m.name not in stack.power_aliases]
    if off:
        stack = dataclasses.replace(stack, off_stack_power=tuple(stack.off_stack_power) + tuple(off))
    return max_power_scale(stack, power_by_unit, lim)


def data_provenance(argv: Sequence[str]) -> Dict[str, Any]:
    """Header for generated data files (data/hotspot/*.json): the vlsr commit and
    whether the tree was dirty, the command, date, platform, and HotSpot's install manifest."""
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True,
                                  timeout=10).stdout
        except subprocess.TimeoutExpired as err:  # host hang guard: a stalled git would publish no commit
            raise TimeoutError("git did not answer within the 10 s host hang guard; no table is written") from err
        except (OSError, subprocess.SubprocessError):
            return ""
    _, manifest = find_binary()
    return {
        "generated_by": "vlsr.backends.hotspot",
        "vlsr_commit": git("rev-parse", "HEAD").strip(),
        # porcelain lines are "XY <path>": the path starts at column 3 (do not strip the output first)
        "vlsr_dirty_files": [l[3:] for l in git("status", "--porcelain").splitlines() if len(l) > 3],
        "command": " ".join(argv),
        "date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "hotspot": {k: manifest.get(k) for k in ("tool", "version", "repo", "tag", "commit", "make_flags",
                                                  "patches", "packages", "compiler", "binary_sha256")},
    }


def describe_stack(stack: Stack) -> Dict[str, Any]:
    """Plain-dict view (for provenance files and docs)."""
    return {
        "name": stack.name,
        "footprint_mm": [stack.width_m / _MM, stack.height_m / _MM],
        "grid": [stack.grid_rows, stack.grid_cols],
        "layers": [{"index": i, "name": l.name, "thickness_um": l.thickness_m / _UM, "material": l.material,
                    "dissipates": l.dissipates, "junction": l.junction, "group": l.group,
                    "regions": [{"name": r.name, "rect_mm": [r.x_m / _MM, r.y_m / _MM, r.w_m / _MM, r.h_m / _MM],
                                 "material": r.material, "power": list(r.keys)} for r in l.regions]}
                   for i, l in enumerate(stack.layers)],
        "cooling": dataclasses.asdict(stack.cooling),
        "materials": {k: dataclasses.asdict(v) for k, v in stack.materials.items()},
        "off_stack_power": list(stack.off_stack_power),
        "power_aliases": stack.power_aliases,
        "meta": stack.meta,
    }
