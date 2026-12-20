"""Declarations for vendor quantities that are unavailable to the evaluator."""

from copy import deepcopy
from dataclasses import asdict, replace
from math import isclose
from pathlib import Path

import yaml

from noblewoods.dram_timing import controller_packet_only
from noblewoods.rate_schema import _fraction, _shape, citation, mapping, text


LABEL = "not published by the vendor"
STANDARD_GAP = "not specified by the standard"
STATIC_POWER = "package.static_power_w"
BOARD_LIMIT = "package.power_limit_w"
INSTALLED_COST = "package.installed_cost"
LINK_DIE_FRACTION = "meta.thermal_attribution.link_die_fraction"
INDEXED_FIELDS = {"access_granularity_bytes", "random_access_efficiency",
                  "indexed_read_issue_ns", "indexed_consumer_intake"}

_COMMERCIAL_PRESETS = {
    "nvidia_h100_sxm": "nvidia_h100_sxm.yaml",
    "aws_trainium2": "real/aws_trainium2.yaml",
    "google_tpu_v4": "real/google_tpu_v4.yaml",
    "google_tpu_v5p": "real/google_tpu_v5p.yaml",
    "google_tpu_v6e": "real/google_tpu_v6e.yaml",
}
_LINK_ATTRIBUTION_PRESETS = {
    "amd_mi300x", "intel_gaudi3", "nvidia_a100_sxm4_80gb", "nvidia_b200",
    "tenstorrent_blackhole_p150",
}
# Presets whose disclosures are checked against their installed memory route.
# MI300X discloses no route field, but its Infinity Cache controller disclosure
# is scoped to that tier's route.
_MEMORY_ROUTE_PRESETS = {
    "google_tpu_v5e": "google_tpu_v5e.yaml",
    **{name: f"real/{name}.yaml" for name in ("amd_mi300x", "tenstorrent_wormhole_n150")},
}
_MEMORY_ROUTE_FIELDS = {"data_path", "request_path", "staged_through"}
_LINK_TIMING_FIELDS = {"phy_endpoint", "phy_clock_handoff", "carrier_link_clock_handoff"}
_DRAM_TIMING_FIELDS = {"controller_physical_implementation", "device_array_timing"}


def _matches_product_identity(data, reference):
    for key in ("vendor", "chip"):
        expected = _lookup(reference, ("meta", key))
        if (not isinstance(expected, str) or not expected.strip() or
                _lookup(data, ("meta", key)) != expected):
            return False
    return True


def _check_memory_route_scope(data, path, row, authored, parts):
    preset = _MEMORY_ROUTE_PRESETS.get(data.get("name"))
    if preset is None:
        raise ValueError(f"unpublished.{path}: disclosure requires a known installed product")
    reference = yaml.safe_load((Path(__file__).parent / "presets" / "hw" / preset).read_text())
    keys = ("technology", "capacity", "bandwidth", "location", "link", "request_path", "staged_through")
    names = [path.split(".")[1]]
    if parts[0] == "staged_through":
        names.append(parts[1])
    if parts == ["controller_pipeline"]:
        keys += ("controller_pipeline",)
    if (row != reference.get("unpublished", {}).get(path) or
            not _matches_product_identity(data, reference)):
        raise ValueError(f"unpublished.{path}: disclosure does not match the installed product scope")
    for name in names:
        original = _named_record(reference["memory"], name)[1]
        record = authored if name == names[0] else _named_record(_sources(data, "memory"), name)[1]
        if (original is None or record is None or
                any(record.get(key) != original.get(key) for key in keys)):
            raise ValueError(f"unpublished.{path}: disclosure does not match the installed memory route")


def _check_installed_scope(data, path, row, authored):
    preset = _COMMERCIAL_PRESETS.get(data.get("name"))
    if preset is None:
        raise ValueError(f"unpublished.{path}: disclosure requires a known installed product")
    reference = yaml.safe_load((Path(__file__).parent / "presets" / "hw" / preset).read_text())
    record = _named_record(reference["memory"], path.split(".")[1])[1]
    installed_hbm = _lookup(reference, ("meta", "installed_hbm"))
    if (row != reference.get("unpublished", {}).get(path) or record is None or
            not _matches_product_identity(data, reference) or
            not installed_hbm or _lookup(data, ("meta", "installed_hbm")) != installed_hbm or
            any(authored.get(key) != record.get(key) for key in ("technology", "capacity", "bandwidth", "staged_through"))):
        raise ValueError(f"unpublished.{path}: disclosure does not match the installed product scope")


def covers_indexed_row(disclosure, row_bytes):
    declared = disclosure.get("row_bytes")
    return row_bytes in declared if isinstance(declared, (list, tuple)) else row_bytes == declared


def _link_scope_record(record):
    if not isinstance(record, dict):
        return record
    physical = {key: value for key, value in record.items() if key not in {"source", "assumptions", "evidence"}}
    evidence = {
        field: row
        for field, row in mapping(record.get("evidence", {}), "link evidence").items()
        if not (isinstance(row, dict) and row.get("kind") == "published" and set(row) <= {"kind", "source"})
    }
    if evidence:
        physical["evidence"] = evidence
    return physical


def _check_link_attribution_scope(data, row):
    name = data.get("name")
    if name not in _LINK_ATTRIBUTION_PRESETS:
        raise ValueError(f"unpublished.{LINK_DIE_FRACTION}: disclosure requires a known installed product")
    reference = yaml.safe_load((Path(__file__).parent / "presets" / "hw" / "real" / f"{name}.yaml").read_text())
    def link_scope(config):
        return (
            {key: _link_scope_record(record)
             for key, record in mapping(config.get("links", {}), "hardware.links").items()},
            _link_scope_record(_lookup(config, ("system", "interconnect"))),
        )
    if (row != reference["unpublished"][LINK_DIE_FRACTION]
            or not _matches_product_identity(data, reference)
            or link_scope(data) != link_scope(reference)):
        raise ValueError(f"unpublished.{LINK_DIE_FRACTION}: disclosure does not match the installed product scope")
    del reference["unpublished"][LINK_DIE_FRACTION]
    return reference


def check_compiled_link_scope(hw, reference, *, serving, pool):
    """Bind the declaration to the effective link model after assertions."""
    from noblewoods.spec import hardware_from_dict

    installed = hardware_from_dict(reference, serving=serving, pool=pool)

    def link_scope(model):
        interconnect = model.system.interconnect
        return (
            {name: _link_scope_record(asdict(link)) for name, link in model.links.items()},
            _link_scope_record(asdict(interconnect)) if interconnect is not None else None,
        )

    if link_scope(hw) != link_scope(installed):
        raise ValueError(f"unpublished.{LINK_DIE_FRACTION}: disclosure does not match the installed product scope")


# These fields have an existing evaluator representation for absent inputs.
# Required geometry, capacities and service rates cannot be inferred from a declaration.
_FIELDS = {
    "package": {"static_power_w", "power_limit_w", "area_mm2", "installed_cost"},
    "thermal": {"max_w_per_mm2", "tj_max_c"},
    "compute": {"leakage_w", "energy_pj_per_mac", "energy_pj_per_vector_op", "weight_load_pj_per_pe"},
    "memory": {"bandwidth_bytes_per_s", "energy_pj_per_bit", "leakage_w", "latency_ns", "write_latency_ns", "controller_pipeline",
               "staging_buffer_bytes", *INDEXED_FIELDS, *_MEMORY_ROUTE_FIELDS, *_DRAM_TIMING_FIELDS},
    "links": {"energy_pj_per_bit", "leakage_w_per_lane", "latency_ns", "write_latency_ns",
              "request_latency_ns", "activity", "read_host_share", *_LINK_TIMING_FIELDS},
    "system.interconnect": {"energy_pj_per_bit", "idle_w_per_port", "latency_us"},
    "meta.thermal_attribution": {"link_die_fraction"},
}
_MAPS = {"energy_pj_per_mac", "energy_pj_per_vector_op", "tj_max_c", "weight_load_pj_per_pe",
         "staging_buffer_bytes"}
_ZERO_DEFAULTS = {"area_mm2", "leakage_w"}
_NULL_CONSTRUCTOR_ARGS = {"memory", "links"}


def _named_record(records, name):
    if isinstance(records, dict):
        return name, records.get(name)
    if isinstance(records, (list, tuple)):
        for record in records:
            if isinstance(record, dict) and record.get("name") == name:
                return name, record
        if name.isascii() and name.isdecimal() and len(name) <= len(str(len(records))):
            index = int(name)
            if name == str(index) and index < len(records) and isinstance(records[index], dict):
                return records[index].get("name"), records[index]
    return name, None


def _lookup(node, parts):
    for part in parts:
        node = node.get(part) if isinstance(node, dict) else getattr(node, part, None)
    return node


def _unavailable_value(node, parts):
    if parts == ["data_path"]:
        return _lookup(node, ("link",)) or None
    if parts[0] == "staged_through":
        return None  # The evaluator checks the active stage's physical route.
    value = _lookup(node, parts)
    if parts == ["controller_pipeline"] and controller_packet_only(value):
        return None
    return value


def _sources(data, group):
    if data.get("format") != "noblewoods.fabric/1":
        return data.get(group)
    if group == "compute":
        return _lookup(data, ("logic", "compute"))
    if group == "memory":
        return data.get("tiers")
    return data.get(group)


def named_path(data, path):
    group, _, tail = path.partition(".")
    index, _, field = tail.partition(".")
    if group in {"compute", "memory"} and field and index.isascii() and index.isdecimal():
        name, record = _named_record(_sources(data, group), index)
        if name and record is not None:
            return f"{group}.{name}.{field}"
    return path


def _target(data, path):
    parts = path.split(".")
    group = parts.pop(0)
    if parts and f"{group}.{parts[0]}" in {"system.interconnect", "meta.thermal_attribution"}:
        group += "." + parts.pop(0)
    prefix = group
    sources = _sources(data, group)
    authored = _lookup(data, group.split("."))
    profile_index = False
    if group in {"compute", "memory", "links"} and parts:
        name, authored = _named_record(sources, parts.pop(0))
        fabric = data.get("format") == "noblewoods.fabric/1"
        profile_index = (fabric and group == "compute" and sources is None and _lookup(data, ("logic", "profile"))
                         and name and name.isascii() and name.isdecimal()
                         and (name == "0" or not name.startswith("0")))
        if not name or (authored is None and not (fabric and (not name.isdecimal() or profile_index))):
            raise ValueError(f"unpublished.{path}: unknown hardware record")
        prefix += "." + name
    if (group == "memory" and len(parts) == 3 and parts[0] == "staged_through" and parts[2] == "route"
            and parts[1] in (_lookup(authored, ("staged_through",)) or ())):
        return group, prefix, authored, parts, bool(profile_index)
    if (not parts or parts[0] not in _FIELDS.get(group, ()) or parts[0] == "staged_through" or
            len(parts) != (2 if parts[0] in _MAPS else 1) or any(not part.strip() for part in parts)):
        raise ValueError(f"unpublished.{path}: no supported hardware field at this path")
    return group, prefix, authored, parts, bool(profile_index)


def _compiled_record(hw, group, prefix):
    if group in {"compute", "memory"}:
        name = prefix.removeprefix(group + ".")
        return next((row for row in getattr(hw, group) if row.name == name), None)
    if group == "links":
        return hw.links.get(prefix.removeprefix("links."))
    if group == "meta.thermal_attribution":
        return hw.meta.get("thermal_attribution") or {}
    return _lookup(hw, group.split("."))


def prepare(data):
    """Validate declaration syntax and authored conflicts before compiling."""
    declarations = mapping(data["unpublished"], "unpublished")
    data = deepcopy({key: value for key, value in data.items() if key != "unpublished"})
    rows = {}
    link_reference = None
    for path, entry in declarations.items():
        label = f"unpublished.{path}"
        group, prefix, authored, parts, profile_index = _target(data, path)
        indexed = group == "memory" and (parts[0] in INDEXED_FIELDS or
                                         parts[0] == "controller_pipeline" and isinstance(entry, dict)
                                         and "row_bytes" in entry)
        keys = ("source", "scope", "row_bytes") if indexed else ("source", "scope")
        row = _shape(entry, label, keys)
        source = citation(row["source"], label + ".source")
        scope = text(row["scope"], label + ".scope")
        canonical = ".".join((prefix, *parts))
        details = {"classification": LABEL, "source": source, "scope": scope}
        if indexed:
            sizes = row["row_bytes"]
            entries = sizes if isinstance(sizes, list) else [sizes]
            if not entries or any(type(size) is not int or size <= 0 for size in entries):
                raise ValueError(f"{label}.row_bytes: expected positive integer row sizes")
            if len(set(entries)) != len(entries):
                raise ValueError(f"{label}.row_bytes: repeated row size")
            details["row_bytes"] = sizes
        if indexed or parts[0] == "staging_buffer_bytes":
            _check_installed_scope(data, canonical, row, authored)
        if group == "memory" and (parts[0] in _MEMORY_ROUTE_FIELDS or
                                  canonical == "memory.infinity_cache.controller_pipeline"):
            _check_memory_route_scope(data, canonical, row, authored, parts)
        if canonical == LINK_DIE_FRACTION:
            link_reference = _check_link_attribution_scope(data, row)
        if canonical in rows:
            raise ValueError(f"{label}: more than one declaration targets {canonical}")
        value = _unavailable_value(authored, parts)
        if data.get("format") == "noblewoods.fabric/1":
            if canonical == BOARD_LIMIT:
                value = data.get("power_limit_w")
            elif group == "memory" and value is None:
                value = _unavailable_value(_lookup(authored, ("rates",)), parts)
        if value is not None:
            if canonical != LINK_DIE_FRACTION:
                raise ValueError(f"{label}: conflicts with an authored value")
            _fraction(value, f"hardware.{canonical}")
        if ("format" not in data and group in _NULL_CONSTRUCTOR_ARGS and parts == ["energy_pj_per_bit"]
                and isinstance(authored, dict) and "derive" not in authored):
            authored.setdefault(parts[0], None)
        rows[canonical] = (group, prefix, parts, profile_index, details)
    compile_time = {path: {**details[4], "status": "unavailable"} for path, details in rows.items()
                    if details[2][0] in {"bandwidth_bytes_per_s", "staging_buffer_bytes"}}
    if compile_time:
        data["meta"] = {**data.get("meta", {}), "unpublished_inputs": compile_time}
    return data, rows, link_reference


def _validate_key(hw, path, field, key, record):
    if field in {"energy_pj_per_mac", "weight_load_pj_per_pe"}:
        keys = record.macs_per_s or record.macs_per_pe_per_cycle
    elif field == "energy_pj_per_vector_op":
        keys = record.vector_rates or record.vector_ops_per_s
    elif field == "staging_buffer_bytes":
        keys = record.staged_through or ()
    else:
        keys = {"*", "logic", *(tier.name for tier in hw.memory),
                *(die["name"] for die in hw.meta.get("fabric", {}).get("dies", ()) if "name" in die)}
    if key not in keys:
        raise ValueError(f"unpublished.{path}: unknown key {key!r} for {field}")


def estimated_dram_fields(hw, name):
    """Return the memory fields a labeled default array estimate filled."""
    for source in (hw.meta.get("rate_description", {}), hw.meta.get("fabric", {})):
        detail = (source.get("memory", {}).get(name) or {}).get("dram_energy") or {}
        if fields := detail.get("estimated_fields"):
            return fields
    return ()


def finish(hw, rows):
    """Reject derived conflicts and keep the active coverage separate from assertions."""
    assertions = {row["field"]: row for row in hw.meta.get("asserted_inputs", {}).values()}
    disclosed = {}
    for path, (group, prefix, parts, profile_index, row) in rows.items():
        if profile_index and _compiled_record(hw, group, prefix) is None:
            index = prefix.removeprefix("compute.")
            if index.isascii() and index.isdecimal() and len(index) <= len(str(len(hw.compute))):
                if int(index) < len(hw.compute):
                    prefix = f"compute.{hw.compute[int(index)].name}"
                    path = ".".join((prefix, *parts))
        if path in disclosed:
            raise ValueError(f"unpublished.{path}: more than one declaration targets {path}")
        record = _compiled_record(hw, group, prefix)
        if record is None:
            raise ValueError(f"unpublished.{path}: unknown compiled hardware record")
        if len(parts) == 2:
            _validate_key(hw, path, *parts, record)
        if group == "links" and parts == ["read_host_share"] and record.derived_from:
            # The evaluator computes the share from the link design when the slot is unset.
            raise ValueError(f"unpublished.{path}: conflicts with a derived read host share")
        if path == INSTALLED_COST:
            from noblewoods.design_cost import missing_cost_inputs

            if not missing_cost_inputs(hw):
                raise ValueError(f"unpublished.{path}: conflicts with a compiled value")
        actual = _unavailable_value(record, parts)
        override = assertions.get(path)
        field = parts[0]
        if group == "links" and field in _LINK_TIMING_FIELDS:
            charged = hw.meta.get("fabric", {}).get("link_circuits", {}).get(record.name, {}).get("timing_estimates", {})
            status = ("unavailable" if field in record.timing_unknown else
                      "estimated" if field in charged else "overridden")
            disclosed[path] = {**row, "status": status}
            continue
        if group == "memory" and field in _DRAM_TIMING_FIELDS:
            if field == "controller_physical_implementation":
                controller = record.controller_pipeline
                gap = not controller or controller_packet_only(controller)
                if not gap and controller.get("qualification") == "unresolved":
                    # Completion charges the routed controller stages; qualification stays disclosed.
                    disclosed[path] = {**row, "status": "estimated"}
                    continue
            else:
                timing = record.dram_timing
                gap = not timing or timing.get("device_array_timing_proxy")
                if not gap and field == "device_array_timing" and timing.get("device_array_timing_budget"):
                    # Completion charges the allocated array budgets; qualification stays disclosed.
                    disclosed[path] = {**row, "status": "estimated"}
                    continue
            disclosed[path] = {**row, "status": "unavailable" if gap else "overridden"}
            continue
        if group == "links" and field == "leakage_w_per_lane" and override is None:
            name = prefix.removeprefix("links.")
            reference = _lookup(hw.meta, ("fabric", "link_circuits", name, "single_lane_reference")) or {}
            complete = reference.get("complete_standby_estimate")
            if complete and actual == complete["value"]:
                disclosed[path] = {**row, "status": "overridden", "engineering_estimate": {
                    "value": complete["value"], "unit": "W/lane", "scope": complete["basis"],
                    "source": "Nangate45 typical Liberty and the lane cells of nw_link_lane_nangate45.v."}}
                continue
            standby = reference.get("standby_default")
            if standby and actual == standby["value"]:
                disclosed[path] = {**row, "status": "unavailable",
                                   "partial_default": {**standby, "unit": "W/lane"}}
                continue
        if group == "links" and override is None and actual is not None:
            # A sourced endpoint characterization on the link supplies the quantity, as it does for
            # the link timing stages above.
            circuits = _lookup(hw.meta, ("fabric", "link_circuits", prefix.removeprefix("links."))) or {}
            detail = circuits["ethernet"] if isinstance(circuits.get("ethernet"), dict) else circuits
            sourced = (detail.get("characterized_inputs") or {}).get(field)
            if sourced is not None and sourced.get("value") == actual:
                disclosed[path] = {**row, "status": "overridden"}
                continue
        if group == "memory" and override is None and actual is not None and field in estimated_dram_fields(
                hw, prefix.removeprefix("memory.")):
            # The vendor gap stays disclosed. The array estimate fills it under its own label.
            disclosed[path] = {**row, "status": "estimated",
                               "estimate": f"engineering estimate for memory.{prefix.removeprefix('memory.')}"}
            continue
        if path == LINK_DIE_FRACTION and (actual is not None or override is not None):
            disclosed[path] = {**row, "status": "overridden"}
            continue
        if override is not None and override.get("derived_value") is not None:
            actual = override["derived_value"]
        elif override is not None:
            actual = None
        if actual is not None and not (parts[0] in _ZERO_DEFAULTS and actual == 0):
            raise ValueError(f"unpublished.{path}: conflicts with a compiled value")
        disclosed[path] = {**row, "status": "overridden" if override is not None else "unavailable"}
    meta = hw.meta
    if any(row.get("row_bytes") for row in disclosed.values()):
        from noblewoods.mappers.base import installed_level_bandwidth, level_capacity

        hbm = next(tier for tier in hw.memory if tier.name == "hbm")
        geometry = meta["installed_hbm"]
        count = geometry["stack_count"]
        capacity = level_capacity(hw, hbm)
        if (physical := geometry.get("physical_capacity_bytes_per_stack")) and capacity > physical * count:
            raise ValueError("installed HBM capacity exceeds the sourced physical stack inventory")
        supply = installed_level_bandwidth(hw, hbm)
        connected = {}
        if hbm.link and (bits := geometry.get("dq_bits_per_stack")):
            from noblewoods.mappers.base import link_path

            # The DQ PHY is the first hop of the HBM data route.
            phy = hw.links[link_path(hbm)[0]]
            if phy.lanes != count * bits or phy.wires_per_bit != 1 or not phy.shared_directions:
                raise ValueError("installed HBM PHY does not match the sourced shared DQ inventory")
            phy_rate = phy.bandwidth_bytes_per_s
            if supply is None or not isclose(phy_rate, supply) or not isclose(phy_rate, hbm.shared_ceiling_bytes_per_s or 0):
                raise ValueError("connected HBM PHY and installed shared supply ceilings differ")
            connected = {"connected_phy_bytes_per_s": phy_rate}
        stack_rate = geometry.get("published_peak_bytes_per_s_per_stack")
        stack_supply = {}
        if stack_rate:
            total = stack_rate * count
            resolution = geometry["chip_rating_resolution_bytes_per_s"]
            if supply is None or abs(total - supply) > resolution / 2:
                raise ValueError("published per-stack HBM peak does not reconcile with the rounded chip rating")
            stack_supply = {"published_per_stack_rate_times_count_bytes_per_s": total,
                            "rated_chip_supply_bytes_per_s": supply}
        meta = {**meta, "installed_hbm": {
            **geometry,
            "mean_addressable_bytes_per_stack": capacity / count,
            "mean_rated_supply_bytes_per_s_per_stack": supply / count if supply is not None else None,
            **connected,
            **stack_supply,
        }}
    if not disclosed:
        return hw
    return replace(hw, meta={**meta, "unpublished_inputs": {**meta.get("unpublished_inputs", {}), **disclosed}})


def snapshot(data):
    """Separate the vendor disclosures of a compiled hardware snapshot (``HardwareSpec.to_dict``).

    Each row keeps its compiled shape. ``finish`` checks it again against the reloaded hardware
    and recomputes its status from the reloaded assertions.
    """
    compiled = mapping(data["meta"]["unpublished_inputs"], "hardware.meta.unpublished_inputs")
    rows = {}
    for path, entry in compiled.items():
        label = f"hardware.meta.unpublished_inputs.{path}"
        row = _shape(entry, label, ("classification", "source", "scope", "status"),
                     ("row_bytes", "partial_default", "engineering_estimate", "estimate"))
        if row["classification"] not in {LABEL, STANDARD_GAP}:
            raise ValueError(f"{label}.classification: expected {LABEL!r} or {STANDARD_GAP!r}")
        if row["status"] not in {"unavailable", "overridden", "estimated"}:
            raise ValueError(f"{label}.status: expected unavailable, estimated or overridden")
        details = {"classification": row["classification"], "source": text(row["source"], label + ".source"),
                   "scope": text(row["scope"], label + ".scope")}
        if "row_bytes" in row:
            details["row_bytes"] = row["row_bytes"]
        parts = path.split(".")
        group = parts.pop(0)
        if parts and f"{group}.{parts[0]}" in {"system.interconnect", "meta.thermal_attribution"}:
            group += "." + parts.pop(0)
        prefix = group
        if group in {"compute", "memory", "links"}:
            if len(parts) < 2:
                raise ValueError(f"{label}: no supported hardware field at this path")
            prefix += "." + parts.pop(0)
        if not parts:
            raise ValueError(f"{label}: no supported hardware field at this path")
        rows[path] = (group, prefix, parts, False, details)
    meta = {key: value for key, value in data["meta"].items() if key != "unpublished_inputs"}
    compile_time = {path: {**rows[path][4], "status": "unavailable"} for path, row in compiled.items()
                    if row["status"] == "unavailable" and rows[path][2][0] in {"bandwidth_bytes_per_s",
                                                                                "staging_buffer_bytes"}}
    if compile_time:
        meta["unpublished_inputs"] = compile_time
    return {**data, "meta": meta}, rows


def unavailable(hw):
    return {path for path, row in hw.meta.get("unpublished_inputs", {}).items() if row["status"] == "unavailable"}


def disclosure_lines(rows):
    for path, row in rows.items():
        yield f"{path} [{row['classification']}] {row['source']} | scope {row['scope']} | {row['status']}"
        if estimate := row.get("estimate"):
            yield f"{path} filled by {estimate}"
        if estimate := row.get("engineering_estimate"):
            yield (f"{path} engineering estimate {estimate['value']:.9g} {estimate['unit']} | "
                   f"{estimate['scope']} | {estimate['source']}")
        if partial := row.get("partial_default"):
            yield (f"{path} partial default {partial['value']:.9g} {partial['unit']} | "
                   f"{partial['scope']} | {partial['source']}")


def energy_line(row):
    value = row["chip_energy_j"]
    amount = "subtotal unavailable" if value is None else f"{value:.6g} J/rank per step"
    return f"Energy scope {row['scope']} | {amount}"


def energy_lines(row):
    yield energy_line(row)
    if missing := row.get("missing"):
        yield "Missing dynamic energy inputs: " + ", ".join(missing)
