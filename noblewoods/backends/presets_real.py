"""Real-chip hardware presets (``noblewoods/presets/hw/real/*.yaml``): list, load with user
overrides, and report which inputs the vendor did not publish.

The presets follow docs/backends/PRESETS.md: every number is quoted from a primary source or
derived from quoted numbers; numbers that are not public are ``null`` (REQUIRED-UNKNOWN) or, where
the schema cannot hold ``null``, omitted and listed in ``meta.omitted``. This module never fills
them in. A user supplies them through ``overrides``, and every overridden field is recorded in
``hw.meta["overrides"]`` so results show which numbers did not come from the vendor.

    from noblewoods.backends import presets_real as pr
    pr.list_presets()                                    # ['amd_mi300x', 'google_tpu_v4', ...]
    pr.required_inputs("nvidia_a100_sxm4_80gb")          # ['memory.l2.energy_pj_per_bit', ...]
    hw = pr.load("nvidia_a100_sxm4_80gb",
                 overrides={"memory": {"hbm": {"energy_pj_per_bit": 3.9}}},
                 override_source="my measurement, 2026-12-08")
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

from noblewoods.spec import HardwareSpec, hardware_from_dict

PRESET_DIR = Path(__file__).resolve().parents[1] / "presets" / "hw" / "real"

_NAMED_LISTS = ("compute", "memory")


def list_presets() -> List[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.yaml"))


def path_of(name: str) -> Path:
    p = PRESET_DIR / f"{name}.yaml"
    if not p.exists():
        raise KeyError(f"no real-chip preset {name!r}; have {list_presets()}")
    return p


def raw(name: str) -> Dict[str, Any]:
    """The preset as a plain dict (before validation)."""
    from noblewoods.design import _read_mapping

    return _read_mapping(path_of(name), check_finite=False)


def _walk_nulls(node: Any, prefix: str, out: List[str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "meta":
                continue
            _walk_nulls(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            label = v.get("name", i) if isinstance(v, dict) else i
            _walk_nulls(v, f"{prefix}.{label}", out)
    elif node is None:
        out.append(prefix)


def required_inputs(name_or_raw) -> List[str]:
    """Fields the vendor does not publish: explicit nulls (dotted paths, list items by name)
    followed by the ``meta.omitted`` entries ("omitted: <what> (<why>)")."""
    d = raw(name_or_raw) if isinstance(name_or_raw, str) else name_or_raw
    out: List[str] = []
    _walk_nulls(d, "", out)
    for o in (d.get("meta") or {}).get("omitted") or []:
        out.append(f"omitted: {o.get('what')} ({o.get('why')})")
    return out


def _merge(base: Dict[str, Any], over: Dict[str, Any], path: str, changed: List[str],
           unpublished: Dict[str, Any]) -> None:
    for k, v in over.items():
        here = f"{path}.{k}" if path else k
        if not path and k not in {"compute", "memory", "name", "tech", "links", "package", "thermal",
                                  "system", "fusion", "meta"}:
            raise ValueError(f"hardware.{k}: unknown override field")
        if k in _NAMED_LISTS and not path:
            if not isinstance(v, dict):
                raise TypeError(f"override {here!r} must map {k} names to partial records")
            by_name = {r["name"]: r for r in base.get(k) or []}
            for rname, rover in v.items():
                if rname not in by_name:
                    raise KeyError(f"override {here}.{rname}: preset has no such {k} entry; "
                                   f"have {sorted(by_name)} (add new units/levels by copying the YAML)")
                _merge(by_name[rname], rover, f"{here}.{rname}", changed, unpublished)
        elif isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v, here, changed, unpublished)
        else:
            base[k] = copy.deepcopy(v)
            changed.append(here)
            # Explicit nulls retain the vendor disclosure.
            if v is not None:
                unpublished.pop(here, None)


def load(name: str, overrides: Optional[Dict[str, Any]] = None, override_source: str = "") -> HardwareSpec:
    """Load a preset, optionally overriding fields. Overrides are recorded in ``meta.overrides``
    with ``override_source`` (required when overriding, so results say where the value came from)."""
    d = raw(name)
    expected = (d.get("meta") or {}).get("expected_load_error")
    changed: List[str] = []
    if overrides:
        if not isinstance(override_source, str) or not override_source.strip():
            raise ValueError("override_source is required: say where the overriding values come from")
        _merge(d, overrides, "", changed, d.get("unpublished", {}))
        d.setdefault("meta", {})["overrides"] = {"fields": changed, "source": override_source}
    try:
        from noblewoods.hardware_provenance import preset_evidence

        hw = hardware_from_dict(d)
        hw.meta["preset_input_evidence"] = preset_evidence(d)
        return hw
    except Exception as e:
        if expected and not overrides:
            missing = "; ".join(f"{o.get('what')}: {o.get('why')}" for o in d["meta"].get("omitted") or [])
            raise ValueError(f"preset {name!r} cannot be loaded as published ({e}). Not public: {missing}") from e
        raise


def datasheet_peaks(name: str) -> List[Dict[str, Any]]:
    return list((raw(name).get("meta") or {}).get("datasheet_peaks") or [])


def sources(name: str) -> Dict[str, Dict[str, Any]]:
    return dict((raw(name).get("meta") or {}).get("sources") or {})
