"""Normalize chip placement names at the hardware input boundary."""

import sys
from collections.abc import Mapping


SYSTEM_FIELDS = {"ranks_per_package": "chips_per_package", "links_per_rank": "links_per_chip"}


def rename_fields(record, path, **fields):
    if not isinstance(record, Mapping):
        return record
    for legacy, name in fields.items():
        if legacy not in record:
            continue
        if name in record:
            raise ValueError(f"{path}.{name}: specify only {name}; {legacy} is deprecated")
        print(f"Deprecation: {path}.{legacy}; use {path}.{name}.", file=sys.stderr)
        record = {name if key == legacy else key: value for key, value in record.items()}
    return record


def normalize_hardware(data):
    """Translate deprecated names in one declaration before merging or validation."""
    system = data.get("system")
    if isinstance(system, Mapping):
        normalized = rename_fields(system, "hardware.system", ranks_per_package="chips_per_package")
        for key in ("within", "between"):
            if key in system:
                normalized = {**normalized, key: rename_fields(system[key], f"hardware.system.{key}",
                                                         links_per_rank="links_per_chip")}
        levels = system.get("network_levels")
        if isinstance(levels, list):
            normalized = {**normalized, "network_levels": [
                rename_fields(row, f"hardware.system.network_levels[{index}]", links_per_rank="links_per_chip")
                for index, row in enumerate(levels)]}
        if normalized is not system:
            data = {**data, "system": normalized}
    plan = data.get("floorplan")
    if isinstance(plan, Mapping) and "package" in plan:
        package = rename_fields(plan["package"], "hardware.floorplan.package", ranks="chips")
        if package is not plan["package"]:
            data = {**data, "floorplan": {**plan, "package": package}}
    return data


def normalize_overrides(overrides):
    """Translate editable hardware paths, rejecting two edits of the same field."""
    fields = {}
    for path, value in overrides.items():
        parent, _, key = path.rpartition(".")
        name = SYSTEM_FIELDS.get(key) if parent == "system" or parent.startswith("system.") else None
        if parent == "floorplan.package" and key == "ranks":
            name = "chips"
        field = f"{parent}.{name}" if name else path
        if field in fields:
            raise ValueError(f"{field}: specify only one override")
        if name:
            print(f"Deprecation: {path}; use {field}.", file=sys.stderr)
        fields[field] = value
    return fields


_OUTPUT_ALIASES = {
    "ranks_per_package": "chips_per_package",
    "links_per_rank": "links_per_chip",
    "ports_per_rank": "ports_per_chip",
    "active_ranks_per_package": "active_chips_per_package",
    "active_package_ranks": "active_package_chips",
    "package_ranks": "package_chips",
    "representative_package_active_ranks": "representative_package_active_chips",
}


def design_json_aliases(value):
    """Add physical placement aliases to the public design JSON view."""
    if isinstance(value, (list, tuple)):
        return [design_json_aliases(item) for item in value]
    if not isinstance(value, dict):
        return value
    out = {key: design_json_aliases(item) for key, item in value.items()}
    for key, alias in _OUTPUT_ALIASES.items():
        if type(out.get(key)) is int:
            out.setdefault(alias, out[key])
    if {"network_ports_per_rank", "link_lanes", "compute_area_mm2"} <= out.keys():
        out.setdefault("network_ports_per_chip", out["network_ports_per_rank"])
    mapper = out.get("mapper_options")
    if isinstance(mapper, dict) and isinstance(mapper.get("constraints"), list):
        for rule in mapper["constraints"]:
            if isinstance(rule, dict) and type(rule.get("chip")) is int:
                rule.setdefault("rank", rule["chip"])
    package = out.get("package")
    if "track_reservations" in out and isinstance(package, dict) and "ranks" in package:
        package.setdefault("chips", package["ranks"])
    if "decision" in out and "rank" in out and "units" in out:
        out.setdefault("chip", out["rank"])
    if {"from_rank", "to_rank", "from_branches", "to_branches"} <= out.keys():
        out.setdefault("from_chip", out["from_rank"])
        out.setdefault("to_chip", out["to_rank"])
    if "network_levels" in out and isinstance(out["network_levels"], dict):
        for level in out["network_levels"].values():
            if isinstance(level, dict) and "ports" in level and "stripes" in level:
                level.setdefault("links_per_chip", level["ports"])
    return out
