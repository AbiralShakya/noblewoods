"""Pluggable cost backends for the evaluator, one small protocol per slot.

Mappers (:mod:`vlsr.mappers`) cost matrix work; these four slots cost everything else.
Each slot has a registry; the evaluator picks one backend per slot from (highest first)
``evaluate(..., backends={slot: name})`` / CLI ``--backend slot=name``, then
``hw.meta['backends'][slot]`` in the hardware YAML, then ``DEFAULTS[slot]``. Every backend
object carries ``name``, ``validation`` (``validated`` / ``calibrated`` /
``first-order-unvalidated``, see :mod:`vlsr.mappers.base`) and ``model`` (one line);
the Report labels every result with the backend that produced it.

Slots and protocols
-------------------
``collective``  ``collective_time(op, nccl_bytes, npus, interconnect[, system=, stack=]) -> s``
                ``nccl_bytes`` = ``Op.collective_bytes`` (the per-participant buffer in
                nccl-tests' convention); ``npus`` = group size; ``interconnect`` =
                ``spec.Interconnect`` with a named ``link`` folded in (its bandwidth, energy
                and latency fill what the interconnect does not state:
                ``evaluate.resolved_interconnect``); ``system`` = ``hw.system`` (chip count);
                ``stack`` = a measured collective stack name (software-stack profile).
                Optional ``wire_bytes(...)`` -> bytes x links crossed per chip, for energy
                (default: ``nccl_bytes``). Default ``alpha_beta``.
``vector``      ``vector_op_cost(op, unit, hw, home_levels) -> VectorCost`` for ops on a
                vector/scalar unit: compute time at the unit's nominal clock, compute
                energy, dominant element-op class, optional traffic (default: the declared
                traffic at home levels). Memory time and energy are priced by the evaluator.
                Default ``roofline``.
``memory``      ``access_efficiency(level, pattern, *, read_fraction=, row_bytes=) -> (bandwidth_fraction, pj_per_bit)``
                (read_fraction: reads / bytes of the level's streamed traffic in the kernel; row_bytes: a
                gather's row size; backends that price one fraction per pattern ignore them)
                for ``pattern`` in ``PATTERNS`` (``"stream"``, ``"random"``). Default
                ``fields``: the MemoryLevel's own ``random_access_efficiency`` and
                ``energy_pj_per_bit`` (a ``random`` pattern on a level that does not state
                its efficiency is an error).
``thermal``     ``limit(hw, power_by_unit) -> allowed power scale``: >= 1 means within the
                limit, ``math.inf`` that no limit binds. The evaluator's throttle finds the
                largest clock/bandwidth factor whose power passes. ``power_scope`` says what
                ``power_by_unit`` holds: ``"die"`` (default) = the power dissipated on the
                compute die per component (``"compute:<unit>"``, ``"memory:<level>"``,
                ``"link:<name>"``, ``"interconnect"``, ``"static:<unit|level|package>"``;
                off-die levels 0, off-stack links at ``link_die_fraction``); ``"stack"`` = the
                whole power per unit / level / link name (``"interconnect"``,
                ``"package_static"``), placed by the backend. Optional
                ``die_power_source(name)`` opts a stack backend into typed physical die
                keys in addition to strings. Other backends receive only string keys.
                Optional
                ``unchecked_reason(hw) -> None | str`` (why no check applies) and
                ``details(hw, power_by_unit) -> dict`` (reported at the final operating point).
                Chosen by ``thermal.model`` in the spec (after an explicit option):
                ``w_per_mm2`` (first-order rule: ``thermal.max_w_per_mm2`` over
                ``package.area_mm2``; the default when ``model`` is not stated) or ``hotspot``
                (HotSpot 7.0 junction temperatures of ``package.thermal_stack`` under
                ``package.cooler`` against ``thermal.tj_max_c``; needs the pinned HotSpot,
                ``third_party/hotspot/install.sh``).

Register with ``register_backend(slot, name, factory, available=None, hint=None)``;
``factory(**options)`` returns the backend. Optional backends are picked up from
``vlsr/backends/<name>.py`` (``astrasim``, ``llmcompass``, ``ramulator``, ``hotspot``)
when present.
"""

from __future__ import annotations

import importlib as _importlib
import warnings as _warnings
from dataclasses import dataclass, field
import os
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple

from vlsr.ir import Op
from vlsr.mappers.base import EvaluationError, LevelTraffic
from vlsr.spec import ComputeUnit, HardwareSpec, Interconnect, MemoryLevel

SLOTS = ("collective", "vector", "memory", "thermal")
DEFAULTS: Dict[str, str] = {"collective": "alpha_beta", "vector": "roofline", "memory": "fields",
                            "thermal": "w_per_mm2"}
PATTERNS = ("stream", "random")


@dataclass
class VectorCost:
    time_s: float                     # compute time on the unit at its nominal clock (memory time excluded)
    energy_j: float                   # compute energy of the element ops (memory/link energy excluded)
    bound: str = ""                   # dominant element-op class ("exp", "fma", ...)
    accesses: Optional[Dict[str, Dict[str, LevelTraffic]]] = None   # None = declared traffic at home levels
    notes: List[str] = field(default_factory=list)
    missing_energy: Tuple[str, ...] = ()


class CollectiveBackend(Protocol):
    name: str
    validation: str
    model: str

    def collective_time(self, op: Op, sent_bytes: float, npus: int, interconnect: Interconnect) -> float:
        ...


class VectorBackend(Protocol):
    name: str
    validation: str
    model: str

    def vector_op_cost(self, op: Op, unit: ComputeUnit, hw: HardwareSpec,
                       home_levels: Dict[str, MemoryLevel]) -> VectorCost:
        ...


class MemoryBackend(Protocol):
    name: str
    validation: str
    model: str

    def access_efficiency(self, level: MemoryLevel, pattern: str) -> Tuple[float, float]:
        ...


class ThermalBackend(Protocol):
    name: str
    validation: str
    model: str

    def limit(self, hw: HardwareSpec, power_by_unit: Mapping[str, float]) -> float:
        ...


@dataclass(frozen=True)
class DiePowerSource:
    """A physical die identifier independent of component names."""

    name: str


StackPower = Mapping[str | DiePowerSource, float]


class DieAwareThermalBackend(Protocol):
    """Stack backend that can receive power at physical dies as well as components."""

    power_scope: str

    def die_power_source(self, name: str) -> DiePowerSource:
        ...

    def limit(self, hw: HardwareSpec, power_by_unit: StackPower) -> float:
        ...

    def details(self, hw: HardwareSpec, power_by_unit: StackPower) -> Dict[str, Any]:
        ...


_REG: Dict[str, Dict[str, Callable[..., Any]]] = {s: {} for s in SLOTS}
_AVAIL: Dict[str, Dict[str, Callable[[], bool]]] = {s: {} for s in SLOTS}
_HINT: Dict[str, Dict[str, str]] = {s: {} for s in SLOTS}
_NATIVE_COLLECTIVES: Dict[str, Callable[..., Any]] = {}


def _check_slot(slot: str) -> None:
    if slot not in SLOTS:
        raise EvaluationError(f"unknown backend slot {slot!r}; slots: {SLOTS}")


def register_backend(slot: str, name: str, factory: Callable[..., Any],
                     available: Optional[Callable[[], bool]] = None, hint: Optional[str] = None) -> None:
    """``available()`` says whether the backend's tool is installed; ``hint`` is what to do when it is not."""
    _check_slot(slot)
    _REG[slot][name] = factory
    if available is None:
        _AVAIL[slot].pop(name, None)
    else:
        _AVAIL[slot][name] = available
    if hint is None:
        _HINT[slot].pop(name, None)
    else:
        _HINT[slot][name] = hint


def _register_native_collective(name: str, factory: Callable[..., Any]) -> None:
    """Record in-tree collective factories loaded during hardware compilation."""
    register_backend("collective", name, factory)
    _NATIVE_COLLECTIVES[name] = factory


def is_available(slot: str, name: str) -> bool:
    if name not in _REG.get(slot, {}):
        return False
    try:
        probe = _AVAIL[slot].get(name)
        if probe is None:
            return True
        if probe is not _NATIVE_AVAILABILITY[slot].get(name):
            from vlsr.memory_pricing import invoke_pricing_extension

            return bool(invoke_pricing_extension(probe))
        return bool(probe())
    except Exception:
        return False


def available_backends(slot: str) -> List[str]:
    _check_slot(slot)
    return sorted(n for n in _REG[slot] if is_available(slot, n))


def make_backend(slot: str, name: str, *, _require_tool: bool = True, **options: Any) -> Any:
    _check_slot(slot)
    if name not in _REG[slot]:
        raise EvaluationError(f"unknown {slot} backend {name!r}; registered: {sorted(_REG[slot])}")
    if _require_tool and not is_available(slot, name):
        hint = _HINT[slot].get(name)
        if slot == "thermal" and name == "hotspot":
            from vlsr.backends.hotspot import find_binary, HotSpotNotInstalled

            try:
                find_binary()
            except HotSpotNotInstalled as err:
                raise EvaluationError(f"thermal.model hotspot: {err} {hint}") from err
        raise EvaluationError(f"{slot} backend {name!r} is registered but its tool is not installed here"
                              + (f": {hint}" if hint else ""))
    factory = _REG[slot][name]
    native = _NATIVE_BACKENDS[slot].get(name)
    if slot == "collective":
        native = _NATIVE_COLLECTIVES.get(name, native)
    if factory is not native:
        from vlsr.memory_pricing import invoke_pricing_extension

        return invoke_pricing_extension(factory, **options)
    return factory(**options)


@dataclass
class Unavailable:
    """Stands in for a backend whose tool is missing, in a slot the caller excluded (never called)."""
    name: str
    slot: str
    validation: str = "not run"
    model: str = "not installed here; slot excluded by the caller"
    power_scope: str = "die"


# Thermal model for designs that state none: HotSpot, applied to every physical design that states no model.
# VLSR_DEFAULT_THERMAL_MODEL=none makes thermal analysis opt-in again (only thermal.model hotspot runs it).
_DEFAULT_THERMAL_SETTING = os.environ.get("VLSR_DEFAULT_THERMAL_MODEL") or "hotspot"
DEFAULT_THERMAL_MODEL: Optional[str] = None if _DEFAULT_THERMAL_SETTING == "none" else _DEFAULT_THERMAL_SETTING
# A design that states no thermal model and runs where HotSpot is not installed takes the power-density
# screen and publishes this status reason; a design that states thermal.model hotspot still requires it.
HOTSPOT_MISSING_REASON = "thermal unchecked: HotSpot not installed (run third_party/hotspot/install.sh)"
_HOTSPOT_PRESENT: Dict[Tuple[Any, ...], bool] = {}


def hotspot_installed() -> bool:
    """Whether the pinned HotSpot build is installed, probed once per $VLSR_HOTSPOT setting and probe."""
    module = sys.modules.get("vlsr.backends.hotspot")
    key = (os.environ.get("VLSR_HOTSPOT"), _AVAIL["thermal"].get("hotspot"),
           getattr(module, "available", None), getattr(module, "find_binary", None))
    if key not in _HOTSPOT_PRESENT:
        _HOTSPOT_PRESENT[key] = is_available("thermal", "hotspot")
    return _HOTSPOT_PRESENT[key]


def default_thermal_model() -> Optional[str]:
    """The thermal model of a design that states none: DEFAULT_THERMAL_MODEL, except that a HotSpot default
    without an installed HotSpot leaves the design on the power-density screen."""
    if DEFAULT_THERMAL_MODEL == "hotspot" and not hotspot_installed():
        return None
    return DEFAULT_THERMAL_MODEL


def hotspot_default_missing(hw: HardwareSpec) -> bool:
    """A physical design that states no thermal model, whose HotSpot default is not installed here."""
    return (hw.thermal.model is None and DEFAULT_THERMAL_MODEL == "hotspot" and physical_design(hw)
            and not fixture_thermal(hw) and not hotspot_installed())


def fixture_thermal(hw: HardwareSpec) -> bool:
    return bool(hw.package.thermal_stack or ("fabric" not in hw.meta
                and hw.meta.get("thermal_attribution", {}).get("power_keys")))


def physical_thermal(hw: HardwareSpec) -> bool:
    """Identify physical design declarations on the HotSpot thermal model, preserving reference-product
    backends. HotSpot is the default; with VLSR_DEFAULT_THERMAL_MODEL=none a design without
    thermal.model hotspot gets no temperature-adjusted static power and no joint thermal withholding."""
    return (hw.thermal.model or default_thermal_model()) == "hotspot" and physical_design(hw)


def declares_hotspot(hw: HardwareSpec) -> bool:
    """Whether HotSpot is the thermal model this design states or defaults to, installed here or not. A design that
    excludes its thermal solve is labeled from this, so the label does not depend on the machine."""
    return (hw.thermal.model or DEFAULT_THERMAL_MODEL) == "hotspot" and physical_design(hw)


def physical_design(hw: HardwareSpec) -> bool:
    """Identify physical design declarations whose placed heat HotSpot can qualify, whatever thermal model they select."""
    return "timing" not in hw.meta and not hw.meta.get("validation") and bool(hw.meta.get("fabric") or (
        hw.package.kind in ("2d", "2.5d", "3d") and hw.package.area_mm2
        and not (hw.capabilities.strict_rate_evidence or hw.meta.get("sources") or hw.meta.get("product")
                 or hw.meta.get("vendor")
                 or ("residency" in hw.meta and "thermal_attribution" in hw.meta))
    ))


def chosen_backend(hw: HardwareSpec, slot: str, chosen: Optional[Mapping[str, str]] = None) -> str:
    """The backend name for ``slot``: an explicit choice, then (thermal) ``hw.thermal.model``,
    then ``hw.meta['backends'][slot]``, then ``DEFAULTS[slot]``."""
    _check_slot(slot)
    if (slot == "thermal" and physical_thermal(hw)
            and not fixture_thermal(hw)):
        return "hotspot"
    from_spec = hw.thermal.model if slot == "thermal" else None
    return ((chosen or {}).get(slot) or from_spec or (hw.meta.get("backends") or {}).get(slot)
            or DEFAULTS[slot])


def resolve_backends(hw: HardwareSpec, chosen: Optional[Mapping[str, str]] = None,
                     options: Optional[Mapping[str, Mapping[str, Any]]] = None,
                     excluded: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """slot -> backend object, by option > (thermal) hw.thermal.model > hw.meta['backends'] > DEFAULTS.
    A backend whose tool is missing raises, unless its slot is in ``excluded`` (then an
    ``Unavailable`` placeholder is returned and must not be called)."""
    chosen = dict(chosen or {})
    for k in chosen:
        _check_slot(k)
    options = dict(options or {})
    out: Dict[str, Any] = {}
    for s in SLOTS:
        name = chosen_backend(hw, s, chosen)
        if s in excluded and name in _REG[s] and not is_available(s, name):
            out[s] = Unavailable(name=name, slot=s)
        else:
            # Fixed-junction (fast) mode builds the generated package model but never calls the HotSpot binary.
            fixed = s == "thermal" and name == "hotspot" and getattr(hw.thermal, "fixed_junction_c", None) is not None
            out[s] = make_backend(s, name, _require_tool=not fixed, **dict(options.get(s) or {}))
    return out


def describe(backend: Any) -> Dict[str, str]:
    from vlsr.mappers.base import UNVALIDATED

    return {"model": f"{getattr(backend, 'name', type(backend).__name__)}: {getattr(backend, 'model', '')}",
            "status": getattr(backend, "validation", UNVALIDATED)}


from vlsr.backends import builtin  # noqa: E402,F401  (registers the defaults)

for _opt in ("astrasim", "llmcompass", "hotspot"):
    try:
        _importlib.import_module(f"vlsr.backends.{_opt}")
    except ImportError as _e:
        if getattr(_e, "name", None) != f"vlsr.backends.{_opt}":
            _warnings.warn(f"vlsr.backends.{_opt} failed to import: {_e}", RuntimeWarning)

_NATIVE_BACKENDS = {slot: entries.copy() for slot, entries in _REG.items()}
_NATIVE_AVAILABILITY = {slot: entries.copy() for slot, entries in _AVAIL.items()}


def native_registrations():
    for slot in SLOTS:
        native = _NATIVE_BACKENDS[slot]
        if slot == "collective":
            native = {**native, **_NATIVE_COLLECTIVES}
        if len(native) != len(_REG[slot]) or len(_NATIVE_AVAILABILITY[slot]) != len(_AVAIL[slot]):
            return False
        if any(_REG[slot].get(name) is not factory for name, factory in native.items()):
            return False
        if any(_AVAIL[slot].get(name) is not probe for name, probe in _NATIVE_AVAILABILITY[slot].items()):
            return False
    return True


__all__ = ["SLOTS", "DEFAULTS", "PATTERNS", "VectorCost", "CollectiveBackend", "VectorBackend", "MemoryBackend",
           "ThermalBackend", "DieAwareThermalBackend", "DiePowerSource", "StackPower",
           "register_backend", "available_backends", "make_backend", "resolve_backends",
           "is_available", "describe"]
