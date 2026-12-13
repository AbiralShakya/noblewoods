"""Physical cost-range inputs and catalogue validation."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse


OPTION = "options.estimate_range"


@dataclass(frozen=True)
class Boundary:
    unit: str
    event: str
    target: frozenset[str]
    exclude: str


def _boundary(unit, event, *target, exclude="latency"):
    return Boundary(unit, event, frozenset(target), exclude)


BOUNDARIES = {
    "memory_port": _boundary("ns", "first_beat", "direction"),
    "device_first_beat": _boundary("ns", "first_beat", "direction"),
    "controller_scenarios": _boundary("scenario", "controller_service", exclude="hardware"),
    "controller_stage": _boundary("cycles", "controller_visit", "stage"),
    "crossing_phase": _boundary("cycles", "fifo_crossing"),
    "first_refresh": _boundary("refresh domains", "first_bank_access"),
    "first_row_conflict": _boundary("probability", "first_bank_access"),
    "memory_idle_read": _boundary("ns", "first_read"),
    "operation_issue": _boundary("cycles", "dependent_compute_kernel"),
    "memory_standby": _boundary("W", "occupied_step", exclude="static_power"),
    "link_delay": _boundary("ns", "first_beat", "direction"),
    "link_router": _boundary("cycles", "directed_hop", "direction"),
    "network_startup": _boundary("ns", "network_traversal"),
    "wafer_router": _boundary("cycles", "directed_hop"),
    "serving_completion": _boundary("ns", "message"),
    "serving_hold": _boundary("ns", "message"),
    "serving_event": _boundary("pJ", "message", exclude="energy"),
    "serving_standby": _boundary("W", "installed_endpoint", "endpoint", exclude="static_power"),
}


@dataclass(frozen=True)
class Term:
    id: str
    target: dict
    low: float
    high: float
    unit: str
    mode: str
    includes: str
    source: tuple
    scope: str = ""
    limits: str = ""
    rails: str = ""
    basis: str = "specified scenario"
    parameters: dict | None = None

    @property
    def boundary(self):
        return BOUNDARIES[self.target["kind"]]


def _fields(value, required, optional, field):
    if not isinstance(value, Mapping) or required - value.keys() or value.keys() - required - optional:
        raise ValueError(f"{field}: expected fields {', '.join(sorted(required))}; "
                         f"optional fields {', '.join(sorted(optional)) or 'none'}")


def _string(value, field):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n"):
        raise ValueError(f"{field}: give nonempty single-line text")


def _number(value, field):
    try:
        valid = type(value) in (int, float) and isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{field}: expected a finite nonnegative number")


def read_term(raw, field, *, scope="", limits=""):
    _fields(raw, {"id", "target", "low", "high", "unit", "source", "includes"},
            {"mode", "rails"}, field)
    target = raw["target"]
    kind = target.get("kind") if isinstance(target, Mapping) else None
    automatic = {"controller_scenarios", "crossing_phase", "first_refresh", "first_row_conflict",
                 "operation_issue"}
    selectable = BOUNDARIES.keys() - automatic
    if type(kind) is not str or kind not in selectable:
        raise ValueError(f"{field}.target.kind: expected one of {', '.join(BOUNDARIES)}")
    boundary = BOUNDARIES[kind]
    serving = kind.startswith("serving_")
    _fields(target, {"kind", "name"} | boundary.target, set() if serving else {"pool"}, f"{field}.target")
    for key, value in target.items():
        _string(value, f"{field}.target.{key}")
    if "direction" in target:
        directions = ("read", "write") if kind in {"memory_port", "device_first_beat"} else ("request", "read", "write")
        if target["direction"] not in directions:
            raise ValueError(f"{field}.target.direction: choose {' or '.join(directions)}")
    if "stage" in target and target["stage"] not in {"request", "response", "payload"}:
        raise ValueError(f"{field}.target.stage: choose request, response or payload")
    for key in ("id", "includes"):
        _string(raw[key], f"{field}.{key}")
    for key in ("low", "high"):
        _number(raw[key], f"{field}.{key}")
        if boundary.unit == "cycles" and raw[key] % 1:
            raise ValueError(f"{field}.{key}: pipeline stages require whole cycles")
    if raw["high"] < raw["low"]:
        raise ValueError(f"{field}.high: must be at least low")
    if raw["unit"] != boundary.unit:
        raise ValueError(f"{field}.unit: {kind} uses {boundary.unit}")
    mode = raw.get("mode", "replace" if kind == "memory_idle_read" else "supplement")
    if mode not in ("supplement", "replace"):
        raise ValueError(f"{field}.mode: choose supplement or replace")
    if mode == "replace" and kind not in {"memory_port", "memory_standby", "link_delay", "network_startup",
                                           "memory_idle_read"}:
        raise ValueError(f"{field}.mode: {kind} requires a disjoint supplement")
    if kind == "memory_idle_read" and mode != "replace":
        raise ValueError(f"{field}.mode: memory_idle_read is a quoted total, so use replace")
    rails = raw.get("rails", "")
    if boundary.unit in {"W", "pJ"}:
        _string(rails, f"{field}.rails")
    return Term(raw["id"], dict(target), raw["low"], raw["high"], raw["unit"], mode, raw["includes"],
                _sources(raw["source"], field), scope, limits, rails, basis="specified scenario")


def _sources(source, field):
    if not isinstance(source, list):
        source = [source]
    if not source:
        raise ValueError(f"{field}.source: give a source URL, section and classification")
    for index, ref in enumerate(source):
        path = f"{field}.source[{index}]"
        _fields(ref, {"url", "section", "classification"}, set(), path)
        if ref["classification"] not in ("standard", "derivation"):
            raise ValueError(f"{path}.classification: choose standard or derivation")
        for key, value in ref.items():
            _string(value, f"{path}.{key}")
        try:
            url = urlparse(ref["url"])
        except ValueError:
            raise ValueError(f"{path}.url: give a valid HTTP(S) source URL") from None
        if ref["classification"] == "derivation" and ref["url"] == "docs/backends/ESTIMATE_RANGES.md":
            continue
        if url.scheme not in {"https", "http"} or not url.netloc:
            raise ValueError(f"{path}.url: give an HTTP(S) source URL")
    return tuple(source)


def range_options(raw, root):
    if type(raw) is bool:
        return raw, ()
    _fields(raw, {"terms"}, {"defaults"}, OPTION)
    if type(raw.get("defaults", False)) is not bool:
        raise ValueError(f"{OPTION}.defaults: use true or false")
    terms = raw["terms"]
    if isinstance(terms, str):
        from noblewoods.design import _read_mapping

        try:
            record = _read_mapping(root / terms)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{OPTION}.terms: {exc}") from None
        _fields(record, {"terms"}, set(), f"{OPTION}.terms file")
        terms = record["terms"]
    if not isinstance(terms, list):
        raise ValueError(f"{OPTION}.terms: give a list of terms or a configuration-relative file")
    parsed = tuple(read_term(row, f"{OPTION}.terms[{index}]") for index, row in enumerate(terms))
    if len({term.id for term in parsed}) != len(parsed):
        raise ValueError(f"{OPTION}.terms: term IDs must be unique")
    return True, parsed


@lru_cache
def _cost_catalog():
    from noblewoods.design import _read_mapping

    data = _read_mapping(Path(__file__).parent / "presets" / "fabric" / "cost_ranges.yaml")
    _fields(data, {"automatic", "hbm3_matching", "lpddr5_matching"}, set(), "cost_ranges")
    return data


def validate_automatic_term(term):
    field = f"cost_ranges.automatic.{term.id}"
    row = _cost_catalog()["automatic"].get(term.id)
    _fields(row, {"kind", "event", "scope", "limits"}, set(), field)
    if row["kind"] != term.target["kind"] or row["event"] != term.boundary.event or term.unit != term.boundary.unit:
        raise ValueError(f"{field}: inconsistent kind, event or unit")
    for key in ("scope", "limits"):
        _string(row[key], f"{field}.{key}")
    for key in ("low", "high"):
        _number(getattr(term, key), f"{field}.{key}")
    if term.low > term.high:
        raise ValueError(f"{field}.high: must be at least low")
    _sources(list(term.source), field)
    return row["scope"], row["limits"]


def range_exclusion_names(raw, root):
    from noblewoods.evaluate import EXCLUDABLE_TERMS
    from noblewoods.range_defaults import DEFAULT_TERMS

    catalog_names = DEFAULT_TERMS
    names = {"latency", "energy", *catalog_names}
    if isinstance(raw, Mapping) and isinstance(raw.get("terms"), list):
        names.update(row["id"] for row in raw["terms"] if isinstance(row, Mapping)
                     and isinstance(row.get("id"), str))
    elif isinstance(raw, Mapping):
        _, terms = range_options(raw, root)
        names.update(term.id for term in terms)
    return names - set(EXCLUDABLE_TERMS), catalog_names if raw is not False else set()
