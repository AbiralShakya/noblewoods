"""Pluggable cost backends for the evaluator, one small protocol per slot.

Mappers (:mod:`noblewoods.mappers`) cost matrix work; these four slots cost everything else.
Each slot has a registry; the evaluator picks one backend per slot from (highest first)
``evaluate(..., backends={slot: name})`` / CLI ``--backend slot=name``, then
``hw.meta['backends'][slot]`` in the hardware YAML, then ``DEFAULTS[slot]``. Every backend
object carries ``name``, ``validation`` (``validated`` / ``calibrated`` /
``first-order-unvalidated``, see :mod:`noblewoods.mappers.base`) and ``model`` (one line);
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
``noblewoods/backends/<name>.py`` (``astrasim``, ``llmcompass``, ``ramulator``, ``hotspot``)
when present.
"""

from __future__ import annotations

import importlib as _importlib
import warnings as _warnings
from dataclasses import dataclass, field
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple

from noblewoods.ir import Op
from noblewoods.mappers.base import EvaluationError, LevelTraffic
from noblewoods.spec import ComputeUnit, HardwareSpec, Interconnect, MemoryLevel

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


def is_available(slot: str, name: str) -> bool:
    if name not in _REG.get(slot, {}):
        return False
    try:
        return bool(_AVAIL[slot].get(name, lambda: True)())
    except Exception:
        return False


def available_backends(slot: str) -> List[str]:
    _check_slot(slot)
    return sorted(n for n in _REG[slot] if is_available(slot, n))


def make_backend(slot: str, name: str, **options: Any) -> Any:
    _check_slot(slot)
    if name not in _REG[slot]:
        raise EvaluationError(f"unknown {slot} backend {name!r}; registered: {sorted(_REG[slot])}")
    if not is_available(slot, name):
        hint = _HINT[slot].get(name)
        if slot == "thermal" and name == "hotspot":
            from noblewoods.backends.hotspot import find_binary, HotSpotNotInstalled

            try:
                find_binary()
            except HotSpotNotInstalled as err:
                raise EvaluationError(f"thermal.model hotspot: {err} {hint}") from err
        raise EvaluationError(f"{slot} backend {name!r} is registered but its tool is not installed here"
                              + (f": {hint}" if hint else ""))
    return _REG[slot][name](**options)


@dataclass
class Unavailable:
    """Stands in for a backend whose tool is missing, in a slot the caller excluded (never called)."""
    name: str
    slot: str
    validation: str = "not run"
    model: str = "not installed here; slot excluded by the caller"
    power_scope: str = "die"


# Thermal model for designs that state none. None keeps thermal analysis opt-in (thermal.model hotspot);
# NOBLEWOODS_DEFAULT_THERMAL_MODEL=hotspot applies HotSpot to every physical design that states no model.
DEFAULT_THERMAL_MODEL: Optional[str] = os.environ.get("NOBLEWOODS_DEFAULT_THERMAL_MODEL") or None


def fixture_thermal(hw: HardwareSpec) -> bool:
    return bool(hw.package.thermal_stack or ("fabric" not in hw.meta
                and hw.meta.get("thermal_attribution", {}).get("power_keys")))


def physical_thermal(hw: HardwareSpec) -> bool:
    """Identify physical design declarations that opted into the HotSpot thermal model, preserving
    reference-product backends. The thermal model is opt-in: without thermal.model hotspot a design
    gets no temperature-adjusted static power and no joint thermal withholding."""
    return (hw.thermal.model or DEFAULT_THERMAL_MODEL) == "hotspot" and physical_design(hw)


def physical_design(hw: HardwareSpec) -> bool:
    """Identify physical design declarations whose placed heat HotSpot can qualify, whatever thermal model they select."""
    return "timing" not in hw.meta and not hw.meta.get("validation") and bool(hw.meta.get("fabric") or (
        hw.package.kind in ("2d", "2.5d", "3d") and hw.package.area_mm2
        and not (hw.capabilities.strict_rate_evidence or hw.meta.get("sources") or hw.meta.get("product")
                 or ("residency" in hw.meta and "thermal_attribution" in hw.meta))
    ))


def chosen_backend(hw: HardwareSpec, slot: str, chosen: Optional[Mapping[str, str]] = None) -> str:
    """The backend name for ``slot``: an explicit choice, then (thermal) ``hw.thermal.model``,
    then ``hw.meta['backends'][slot]``, then ``DEFAULTS[slot]``."""
    _check_slot(slot)
    if (slot == "thermal" and (hw.thermal.model or DEFAULT_THERMAL_MODEL) == "hotspot" and physical_thermal(hw)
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
            out[s] = make_backend(s, name, **dict(options.get(s) or {}))
    return out


def describe(backend: Any) -> Dict[str, str]:
    from noblewoods.mappers.base import UNVALIDATED

    return {"model": f"{getattr(backend, 'name', type(backend).__name__)}: {getattr(backend, 'model', '')}",
            "status": getattr(backend, "validation", UNVALIDATED)}


from noblewoods.backends import builtin  # noqa: E402,F401  (registers the defaults)

for _opt in ("astrasim", "llmcompass", "hotspot"):
    try:
        _importlib.import_module(f"noblewoods.backends.{_opt}")
    except ImportError as _e:
        if getattr(_e, "name", None) != f"noblewoods.backends.{_opt}":
            _warnings.warn(f"noblewoods.backends.{_opt} failed to import: {_e}", RuntimeWarning)

__all__ = ["SLOTS", "DEFAULTS", "PATTERNS", "VectorCost", "CollectiveBackend", "VectorBackend", "MemoryBackend",
           "ThermalBackend", "DieAwareThermalBackend", "DiePowerSource", "StackPower",
           "register_backend", "available_backends", "make_backend", "resolve_backends",
           "is_available", "describe"]
