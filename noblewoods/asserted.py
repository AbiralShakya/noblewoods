"""Resolve scoped assertions at the point a compiled quantity is produced."""

from copy import deepcopy
from dataclasses import asdict, replace
from math import isfinite
from numbers import Real
import re

from noblewoods.evaluate import NS, US
from noblewoods.rate_schema import (
    _ABSOLUTE_ZERO_C, _NONNEGATIVE_FIELDS, _POSITIVE_FIELDS, _field_types, _fraction, _number, _pipeline, _shape,
    _type_hint, mapping, normalized_fields, text, validate_link_energy,
)
from noblewoods.spec import ComputeUnit, FusionSpec, Interconnect, LinkModel, MemoryLevel, PackageSpec, SystemSpec, ThermalSpec


LABEL = "asserted (user)"
_ALIASES = {"capacity_bytes": "capacity", "bandwidth_bytes_per_s": "bandwidth",
            "link_bandwidth_bytes_per_s": "link_bandwidth"}
_UNITS = {"_ghz": "GHz", "_gbps": "Gb/s", "_ns": "ns", "_us": "us", "_mm2": "mm²",
          "_w": "W", "_w_per_port": "W", "_c": "°C", "_pj_per_bit": "pJ/bit", "_pj_per_mac": "pJ/MAC",
          "_pj_per_vector_op": "pJ/op", "_pj_per_flop": "pJ/FLOP"}
_TIME_UNITS = {"s": float(True), "us": US, "µs": US, "ns": NS}
_DISPATCH = "dispatch.host_submit_time"
_DISPATCH_TIMES = {
    _DISPATCH, "dispatch.host_descriptor_build_time", "dispatch.host_publication_time",
    "dispatch.host_prerecord_time", "dispatch.host_completion_visibility",
    "dispatch.doorbell_service", "dispatch.command_read_service", "dispatch.argument_read_service",
    "dispatch.completion_return_service", "dispatch.one_way_phy_latency", "dispatch.route_delay",
    "dispatch.schedule_load_time", "dispatch.sequencer.issue_latency", "dispatch.sequencer.initiation_interval",
}
_DISPATCH_FIELDS = _DISPATCH_TIMES | {"dispatch.sequencer.clock_ghz", "dispatch.sequencer.queue_entries"}
_COMPILED_TIMES = _DISPATCH_TIMES | {"handoff.visibility_s", "execution.dependent_issue_s"}
# A scoped number may use the numeric unit stated by the field or spell it out.
_NUMBER_WITH_UNIT = re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.+)$")
_GROUPS = {"package": PackageSpec, "thermal": ThermalSpec, "system": SystemSpec, "fusion": FusionSpec}


def resolve(entry, *, path, scope, derived, parse):
    """Return the effective quantity and its attribution for every consumer.

    Consumers supply the physical scope and the parser they use for derived
    quantities. An absent entry keeps the derivation and emits no assertion.
    """
    if entry is None:
        return derived, None
    field = f"asserted.{path}"
    row = _shape(entry, field, ("value", "source", "scope"))
    source = text(row["source"], field + ".source")
    declared_scope = text(row["scope"], field + ".scope")
    scopes = (scope,) if isinstance(scope, str) else scope
    if declared_scope not in (*scopes, "design"):
        raise ValueError(f"{field}.scope: choose one of {', '.join((*scopes, 'design'))}")
    value = parse(row["value"], field + ".value")
    result = {"classification": LABEL, "value": value, "source": source, "scope": declared_scope}
    if derived is not None:
        result["derived_value"] = derived
    return value, result


def declarations(value):
    rows = mapping(value, "asserted")
    for path, entry in rows.items():
        row = _shape(entry, f"asserted.{path}", ("value", "source", "scope"))
        text(row["source"], f"asserted.{path}.source")
        text(row["scope"], f"asserted.{path}.scope")
    return rows


def _records(data, *, only):
    for section, kind in (("compute", ComputeUnit), ("memory", MemoryLevel)):
        if section in only:
            for row in data.get(section, ()):
                if isinstance(row, dict) and isinstance(row.get("name"), str):
                    yield f"{section}.{row['name']}", row, kind
    if "links" in only:
        for name, row in (data.get("links") or {}).items():
            if isinstance(row, dict) and "derive" not in row:
                yield f"links.{name}", row, LinkModel
    if "network_endpoint" in only and isinstance(data.get("network_endpoint"), dict):
        from noblewoods.network_levels import Endpoint

        yield "network_endpoint", data["network_endpoint"], Endpoint
    for section, kind in _GROUPS.items():
        if section in only:
            row = data.setdefault(section, {})
            if isinstance(row, dict):
                yield section, row, kind
                if section == "system":
                    interconnect = row.setdefault("interconnect", {})
                    if isinstance(interconnect, dict):
                        yield "system.interconnect", interconnect, Interconnect


def _time(value, path, *, unit):
    if isinstance(value, str):
        match = _NUMBER_WITH_UNIT.fullmatch(value.strip())
        if match and match[2] in _TIME_UNITS:
            value = float(match[1]) * _TIME_UNITS[match[2]] / _TIME_UNITS[unit]
    _number(value, path)
    if value < 0:
        raise ValueError(f"{path}: expected a nonnegative time")
    return value


def _quantity(value, path, field, parts, hint, source):
    if not parts and field in ("controller_pipeline", "router_pipeline"):
        row = mapping(value, path)
        row.setdefault("source", source)
        _pipeline(row, path, router=field == "router_pipeline")
        return row
    if field.endswith(("_ns", "_us")):
        value = _time(value, path, unit=field.rsplit("_", 1)[1])
    if isinstance(value, str):
        if suffix := next((unit for name, unit in _UNITS.items() if field.endswith(name)), None):
            match = _NUMBER_WITH_UNIT.fullmatch(value.strip())
            if match and match[2] == suffix:
                value = float(match[1])
    if parts:
        if field == "dram_timing" and parts[0] == "timings_ns":
            value = _time(value, path, unit="ns")
            _number(value, path, positive=True)
        if field in {"vector_ops_per_s", "macs_per_s", "staging_buffer_bytes"}:
            nested = normalized_fields({field: {parts[-1]: value}}, path)[field]
            value = nested[parts[-1]]
        nested_count = field in {"controller_pipeline", "router_pipeline"} and parts[-1] in {
            "cycles", "request_cycles", "response_cycles", "request_bytes", "host_request_bytes", "column_burst_bytes",
            "receiving_cycles", "memory_side_links"}
        _number(value, path, integer=nested_count)
        if nested_count and value < 0:
            raise ValueError(f"{path}: expected a nonnegative whole count")
    else:
        try:
            value = normalized_fields({field: value}, path)[field]
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        _type_hint(value, hint, path)
    if isinstance(value, Real) and not isinstance(value, bool):
        _number(value, path, positive=field in _POSITIVE_FIELDS or field in {
            "freq_ghz", "count", "chips", "flops_per_s", "vector_rates", "macs_per_pe_per_cycle"})
        if ((field in _NONNEGATIVE_FIELDS or field.startswith("energy_") or field.endswith(("_us", "_ns", "_w", "_cycles")))
                and value < 0):
            raise ValueError(f"{path}: expected a nonnegative quantity")
        if field in {"die_temp_c", "static_power_ref_c", "ambient_c", "tj_max_c"} and value < _ABSOLUTE_ZERO_C:
            raise ValueError(f"{path}: temperature cannot be below absolute zero")
        if "efficiency" in field and not 0 < value <= 1:
            raise ValueError(f"{path}: expected a fraction in (0, 1]")
        if field in {"activity", "read_host_share", "static_on_die_fraction"} and not 0 <= value <= 1:
            raise ValueError(f"{path}: expected a fraction in [0, 1]")
    elif not (field in {"controller_pipeline", "router_pipeline"}):
        if not parts or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: give a numeric physical quantity")
    return value



def _budget_quantity(value, path, nominal, unit, bounds):
    def numeric(item, item_path, reference):
        integral = unit in {"count", "layers", "cycles", "CK", "sequences", "tokens"}
        if isinstance(item, str):
            match = _NUMBER_WITH_UNIT.fullmatch(item.strip())
            if match and match[2] == unit:
                item = float(match[1])
                if integral and item.is_integer():
                    item = int(item)
            elif unit in _TIME_UNITS:
                item = _time(item, item_path, unit=unit)
        _number(item, item_path, integer=integral, positive=reference > 0)
        lower, upper = bounds or (0, 1 if unit == "fraction" else float("inf"))
        if not lower <= item <= upper:
            raise ValueError(f"{item_path}: outside the physical range [{lower:g}, {upper:g}] {unit}")
        return item

    if isinstance(nominal, tuple):
        if not isinstance(value, (list, tuple)) or len(value) != len(nominal):
            raise ValueError(f"{path}: give {len(nominal)} values in {unit}")
        values = tuple(numeric(item, f"{path}[{index}]", reference)
                       for index, (item, reference) in enumerate(zip(value, nominal)))
        if tuple(sorted(values)) != values:
            raise ValueError(f"{path}: values must be ordered low to high")
        return values
    return numeric(value, path, nominal)


class Assertions:
    """Carry declarations and receipts through successive compilation boundaries."""

    def __init__(self, data, *, serving=False, pool=None):
        self.definition = data
        self.serving = serving
        self.pool = pool
        self.entries = declarations(data["asserted"])
        self.receipts = {}

    def overlay(self, data, *, only=None, only_fields=None, evidence=False):
        if only is None:
            only = {"compute", "memory", *_GROUPS}
        result = {key: deepcopy(value) if key in only else value for key, value in data.items()}
        records = dict((scope, (row, cls)) for scope, row, cls in _records(result, only=only))
        timing_edits = {}
        for path, entry in self.entries.items():
            if path in self.receipts:
                continue
            resolved_path = path
            if resolved_path.startswith("units."):
                resolved_path = "compute." + resolved_path.removeprefix("units.")
            if resolved_path.startswith(("compute.", "memory.")):
                from noblewoods.unpublished import named_path

                resolved_path = named_path(result, named_path(self.definition, resolved_path))
            scope = max((key for key in records if resolved_path.startswith(key + ".")), key=len, default="")
            if not scope:
                section, _, suffix = resolved_path.partition(".")
                named_scope = entry["scope"]
                if named_scope.startswith(section + ".") and named_scope in records:
                    scope = named_scope
                    resolved_path = f"{scope}.{suffix}"
                else:
                    continue
            row, cls = records[scope]
            field, *parts = resolved_path[len(scope) + 1:].split(".")
            if scope.startswith("compute.") and field == "clock_ghz":
                field = "freq_ghz"
            alias = _ALIASES.get(field)
            field = alias if alias in row else field
            canonical = next((key for key, value in _ALIASES.items() if value == field), field)
            hints = _field_types(cls)
            if canonical not in hints or (only_fields is not None and canonical not in only_fields):
                continue
            hint = hints[canonical]
            target = ".".join((scope, canonical, *parts))
            if any(entry["field"] == target for entry in self.receipts.values()):
                raise ValueError(f"asserted.{path}: more than one assertion targets {target}")
            parent = row
            for segment in (field, *parts[:-1]) if parts else ():
                parent = parent.get(segment, {}) if isinstance(parent, dict) else None
            key = parts[-1] if parts else field
            if not isinstance(parent, dict):
                continue
            if parts and key not in parent:
                allowed = {"vector_rates", "vector_ops_per_s", "macs_per_s",
                           "energy_pj_per_vector_op", "energy_pj_per_mac", "tj_max_c"}
                if field == "staging_buffer_bytes" and key in (row.get("staged_through") or ()):
                    allowed.add(field)
                if len(parts) != 1 or field not in allowed:
                    continue
            prior = parent.get(key) if parts else row.get(field)
            if field == "pipeline_fill_drain_cycles" and prior is None and len(row.get("shape", ())) == 2:
                prior = sum(row["shape"]) - len(row["shape"])
            if field == "pipeline_fill_drain_cycles" and len(row.get("shape", ())) != 2:
                raise ValueError(f"asserted.{path}: requires a declared two-dimensional array")
            if field in {"cta_issue_cycles", "cta_drain_cycles"} and not row.get("gemm_tiling"):
                raise ValueError(f"asserted.{path}: requires a declared CTA tiling model")
            scopes = [scope, scope.partition(".")[2]] if "." in scope else [scope]
            if scope.startswith("compute."):
                scopes.append(scope.replace("compute.", "units.", 1))
            if self.pool:
                scopes.extend((f"pools.{self.pool}", f"pools.{self.pool}.{scope}"))
            location = f"pools.{self.pool}.{path}" if self.pool else path
            value, receipt = resolve(entry, path=location, scope=tuple(scopes), derived=prior,
                                     parse=lambda value, label: _quantity(
                                         value, label, field, parts, hint, entry["source"]))
            if parts and len(parts) == 1 and field not in row:
                row[field] = parent
            if field == "dram_timing" and parts[:1] == ["timings_ns"]:
                _, changed = timing_edits.setdefault(scope, (dict(parent), {}))
                changed[key] = value
                row[field].setdefault("timings_ns_inputs", {})[key] = receipt["source"]
                if classifications := row[field].get("device_record", {}).get("field_classification"):
                    classifications[key] = receipt["source"]
            parent[key] = value
            if evidence and cls in {ComputeUnit, MemoryLevel}:
                row.setdefault("evidence", {})[".".join((field, *parts))] = {
                    "kind": "asserted", "reason": receipt["source"], "scope": receipt["scope"]}
            receipt["field"] = target
            self.receipts[path] = receipt
        if timing_edits:
            from noblewoods.dram_timing import apply_timing_dependencies

            for scope, (baseline, changed) in timing_edits.items():
                apply_timing_dependencies(records[scope][0]["dram_timing"], baseline, changed,
                                          f"asserted.{scope}.dram_timing.timings_ns")
        return result

    def resolve_default(self, key, nominal, unit, *, bounds=None, owner=None):
        """Resolve a scenario budget through the same typed assertion interface."""
        group = ".".join(key.split(".")[:2])
        scopes = [group]
        if self.pool:
            scopes.extend((f"pools.{self.pool}", f"pools.{self.pool}.{group}"))
        if owner:
            scopes.append(owner)
            if self.pool:
                scopes.append(f"pools.{self.pool}.{owner}")
            local_key = f"{owner}.{key.partition('.')[2]}"
        else:
            local_key = key
        selected = local_key if local_key in self.entries else key
        entry = self.entries.get(selected)
        if entry is None:
            return nominal, False
        if selected == key and owner and entry["scope"].startswith(owner.split(".", 1)[0] + "."):
            if entry["scope"] not in (*scopes, "design"):
                return nominal, False
        value, receipt = resolve(entry, path=selected, scope=tuple(scopes), derived=nominal,
                                 parse=lambda value, path: _budget_quantity(value, path, nominal, unit, bounds))
        receipt.update(field=selected, unit=unit)
        prior = self.receipts.setdefault(selected, receipt)
        if prior != receipt:
            raise ValueError(f"asserted.{selected}: inconsistent resolutions for the specified scope")
        return value, True

    def compiled_links(self, hw):
        """Resolve link coefficients that are available only after characterization."""
        rows = self.overlay({"links": {name: asdict(link) for name, link in hw.links.items()}},
                            only={"links"})["links"]
        circuits = hw.meta.get("fabric", {}).get("link_circuits", {})
        for path, receipt in self.receipts.items():
            section, _, field = receipt["field"].rpartition(".")
            if not section.startswith("links.") or field not in {"latency_ns", "request_latency_ns", "write_latency_ns"}:
                continue
            inputs = circuits.get(section.removeprefix("links."), {}).get("characterized_inputs", {})
            if {"endpoint_path_latency_ns", "clock_handoff_latency_ns"} & inputs.keys():
                raise ValueError(f"asserted.{path}: conflicts with endpoint_characterization for {section}; "
                                 "supply replacement timing at the endpoint reference planes")
        result = {}
        for name, link in hw.links.items():
            values = rows[name]
            if values != asdict(link):
                fixed, switching = link.fixed_pj_per_bit, link.switching_pj_per_toggle
                if fixed is not None and switching is not None and link.energy_pj_per_bit:
                    if (values["energy_pj_per_bit"] != link.energy_pj_per_bit
                            and (values["fixed_pj_per_bit"], values["switching_pj_per_toggle"]) == (fixed, switching)):
                        ratio = values["energy_pj_per_bit"] / link.energy_pj_per_bit
                        values.update(fixed_pj_per_bit=fixed * ratio, switching_pj_per_toggle=switching * ratio)
                validate_link_energy(values, f"asserted.links.{name}")
                link = LinkModel(**values)
            result[name] = link
        return replace(hw, links=result)

    def compiled_value(self, path, *, scope, field, parse, derived=None):
        """Resolve a quantity that is consumed while compiling a physical model."""
        scopes = (scope, f"pools.{self.pool}", f"pools.{self.pool}.{scope}") if self.pool else (scope,)
        location = f"pools.{self.pool}.{path}" if self.pool else path
        value, receipt = resolve(self.entries.get(path), path=location, scope=scopes, derived=derived, parse=parse)
        if receipt is not None:
            self.receipts[path] = {**receipt, "field": field}
        return value

    def finish(self, hw):
        from noblewoods.unpublished import LINK_DIE_FRACTION

        if LINK_DIE_FRACTION in self.entries:
            attribution = hw.meta.setdefault("thermal_attribution", {})
            attribution["link_die_fraction"] = self.compiled_value(
                LINK_DIE_FRACTION, scope="meta.thermal_attribution", field=LINK_DIE_FRACTION,
                parse=_fraction, derived=attribution.get("link_die_fraction"),
            )
        for path in self.entries.keys() & (_DISPATCH_FIELDS | _COMPILED_TIMES):
            derived = None
            if path == _DISPATCH:
                derived = max((unit.launch_overhead_us * US for unit in hw.compute
                               if unit.launch_overhead_us is not None), default=None)
            scope = ("design", f"pools.{self.pool}") if self.pool else "design"
            def parse(value, field):
                if path in _COMPILED_TIMES:
                    return _time(value, field, unit="s")
                if path.endswith(".clock_ghz"):
                    return _quantity(value, field, "freq_ghz", (), float, "")
                _number(value, field, positive=True, integer=True)
                return value

            value, receipt = resolve(self.entries[path], path=path, scope=scope, derived=derived, parse=parse)
            receipt["field"] = f"meta.{path}"
            node = hw.meta.setdefault(path.partition(".")[0], {})
            for component in path.split(".")[1:-1]:
                node = node.setdefault(component, {})
            node[path.rsplit(".", 1)[-1]] = value
            self.receipts[path] = receipt
        windows = hw.meta.get("fabric", {}).get("memory", {})
        for tier, topology in windows.items():
            if not (window := topology.get("read_window")):
                continue
            for label, key in (("slots", "minimum_outstanding_transactions"),
                               ("round_trip_s", "nominal_round_trip_s")):
                path = f"memory.{tier}.read_window.{label}"
                if path not in self.entries:
                    continue

                def parse_window(value, field):
                    if label == "round_trip_s":
                        value = _time(value, field, unit="s")
                    _number(value, field, positive=True, integer=label == "slots")
                    return value

                value, receipt = resolve(self.entries[path], path=path, scope=(tier, f"memory.{tier}"),
                                         derived=window[key], parse=parse_window)
                receipt["field"] = f"meta.fabric.memory.{tier}.read_window.{key}"
                hw.meta.setdefault("asserted_read_windows", {}).setdefault(tier, {})[label] = value
                self.receipts[path] = receipt
        if pending := set(self.entries) - self.receipts.keys():
            raise ValueError(f"asserted.{min(pending)}: no supported physical field at this path")
        if self.receipts:
            hw.meta["asserted_inputs"] = self.receipts
            hw.meta["asserted_definition"] = self.definition
            hw.meta["asserted_context"] = {"serving": self.serving, "pool": self.pool}
        if hw.meta.get("asserted_read_windows"):
            from noblewoods.fabric import _provision_read_windows
            from noblewoods.range_credits import install_asserted_windows

            _provision_read_windows(hw, windows)
            hw = install_asserted_windows(hw)
        return hw


def pool_assertions(value, pools):
    """Route a serving declaration's pool-prefixed paths to the same resolver."""
    scoped = {}
    for path, entry in declarations(value).items():
        if path.startswith("links."):
            continue
        pool = max((name for name in pools if path.startswith(f"pools.{name}.")), key=len, default="")
        if not pool:
            raise ValueError(f"asserted.{path}: name the serving pool in the field path")
        field = path.removeprefix(f"pools.{pool}.")
        scoped.setdefault(pool, {})[field] = entry
    return scoped


def serving_link_declarations(value):
    return {path: entry for path, entry in declarations(value).items() if path.startswith("links.")}


def _serving_quantity(route, field, endpoint):
    if endpoint is not None:
        return getattr(route["endpoints"][endpoint], field)
    if field == "phy_latency_s":
        return max(0.0, route["latency_s"] - route["propagation_s"])
    return route.get(field, 0.0)


def _set_serving_quantity(route, field, endpoint, value):
    route = dict(route)
    if endpoint is not None:
        adapter = replace(route["endpoints"][endpoint], **{field: value})
        route["endpoints"] = {**route["endpoints"], endpoint: adapter}
    elif field == "propagation_s":
        route["latency_s"] = value + _serving_quantity(route, "phy_latency_s", None)
        route[field] = value
    elif field == "phy_latency_s":
        route["latency_s"] = route["propagation_s"] + value
    else:
        route[field] = value
    if field in {"endpoint_bytes_per_s", "bandwidth_bytes_per_s"}:
        intake = route.get("endpoint_bytes_per_s")
        route["effective_bandwidth_bytes_per_s"] = min(
            route["bandwidth_bytes_per_s"], intake if intake is not None else float("inf"),
            *(adapter.effective_bandwidth_bytes_per_s for adapter in route["endpoints"].values()))
    return route


def compile_serving_links(paths, asserted):
    """Resolve external links and their per-pool adapters at their compiled boundaries."""
    from noblewoods.link_characterization import validate_endpoint_latency

    for path, entry in serving_link_declarations(asserted).items():
        name = max((name for name in paths if path.startswith(f"links.{name}.")), key=len, default="")
        if not name:
            raise ValueError(f"asserted.{path}: name a compiled serving link")
        route = paths[name]
        field = path.removeprefix(f"links.{name}.")
        endpoint = None
        scopes = (name, f"links.{name}")
        if field.startswith("endpoints."):
            endpoint = max((pool for pool in route["endpoints"] if field.startswith(f"endpoints.{pool}.")),
                           key=len, default="")
            if not endpoint:
                raise ValueError(f"asserted.{path}: name a compiled endpoint")
            field = field.removeprefix(f"endpoints.{endpoint}.")
            scopes += (endpoint, f"pools.{endpoint}")
            allowed = {"latency_s", "idle_w", "bandwidth_bytes_per_s", "energy_pj_per_bit"}
        else:
            allowed = {"propagation_s", "phy_latency_s", "message_service_s", "completion_delay_s"}
            if route.get("ethernet"):
                allowed.update(("energy_pj_per_bit", "phy_idle_power_w", "endpoint_bytes_per_s"))
        if field not in allowed:
            raise ValueError(f"asserted.{path}: no supported physical field at this path")
        characterized = route.get("link_circuits", {}).get("characterized_inputs", {})
        quantity = "leakage_w_per_lane" if field == "phy_idle_power_w" else field
        fixed_stages = {"actual_endpoint_latency_ns", "client_dma_latency_ns", "client_tail_latency_ns"}
        overlaps = (quantity in characterized or (field == "phy_latency_s" and fixed_stages & characterized.keys())
                    or (field == "completion_delay_s" and "client_tail_latency_ns" in characterized))
        if endpoint is None and overlaps:
            raise ValueError(f"asserted.{path}: conflicts with endpoint_characterization")
        derived = _serving_quantity(route, field, endpoint)

        def parse(value, label):
            if not field.endswith("_s") or field.endswith("_per_s"):
                return _quantity(value, label, field, (), float, entry["source"])
            value = _time(value, label, unit="s")
            if field == "propagation_s":
                from noblewoods.dispatch import _LIGHT_MM_PER_NS

                minimum = route["length_mm"] / _LIGHT_MM_PER_NS * NS
                if value < minimum:
                    raise ValueError(f"{label}: route flight time cannot be below {minimum:g} s")
            elif field == "phy_latency_s" and endpoint is None and route.get("ethernet"):
                validate_endpoint_latency(value / NS, route["link_circuits"], label)
            return value

        value, receipt = resolve(entry, path=path, scope=scopes, derived=derived, parse=parse)
        updated = _set_serving_quantity(route, field, endpoint, value)
        if endpoint is None and route.get("ethernet"):
            stage = {"endpoint_bytes_per_s": "on_die_intake_bytes_per_s",
                     "phy_idle_power_w": "leakage_w_per_lane", "phy_latency_s": "actual_endpoint_latency_ns",
                     "energy_pj_per_bit": "energy_pj_per_bit"}.get(field)
            if stage and "link_circuits" in updated:
                resolved = {stage}
                if field == "endpoint_bytes_per_s" and "client_dma_latency_ns" in characterized:
                    resolved.add("mac_client_dma_and_intake")
                circuits = updated["link_circuits"]
                key, recorded = (stage, value / NS) if field == "phy_latency_s" else (field, value)
                updated["link_circuits"] = {
                    **circuits,
                    "unresolved_reasons": {key: reason for key, reason in circuits.get("unresolved_reasons", {}).items()
                                           if key not in resolved},
                    **({"timing_estimates": {key: row for key, row in circuits["timing_estimates"].items()
                                             if key not in resolved}} if "timing_estimates" in circuits else {}),
                    "characterized_inputs": {**characterized, key: {
                        "value": recorded, "source": receipt["source"], "scope": receipt["scope"],
                    }},
                }
                updated["timing_unknown"] = tuple(key for key in updated["timing_unknown"] if key not in resolved)
        if (field == "phy_latency_s" and endpoint is None and not route.get("ethernet")
                and updated.get("link_circuits", {}).get("timing_estimates")):
            # The asserted PHY latency replaces every modeled stage, estimated ones included.
            circuits = updated["link_circuits"]
            updated["link_circuits"] = {**{key: row for key, row in circuits.items() if key != "timing_estimates"},
                                        "superseded_estimates": {key: {**row, "superseded_by": path}
                                                                 for key, row in circuits["timing_estimates"].items()}}
        updated["asserted"] = {**route.get("asserted", {}), path: {**receipt, "field": field, "endpoint": endpoint}}
        paths[name] = updated
    return paths


def serving_sensitivities(plan, result):
    """Compare each asserted serving coefficient with its derivation on the fixed graph."""
    from noblewoods.estimate_range import _metrics, _simulation
    from noblewoods.fixed_plan import ReplayUnavailable

    base = _metrics(result, _simulation(result))
    paths = plan.decisions.get("serving routes", ((), {}))[1]
    receipts = {}
    for name, route in paths.items():
        for path, row in route.get("asserted", {}).items():
            item = {key: value for key, value in row.items() if key != "endpoint"}
            if "derived_value" not in row or any("derived_value" not in hop["asserted"][path]
                                                 for hop in route.get("chip_links", ())):
                item["reference_unavailable"] = "No sourced reference for this physical coefficient"
                receipts[path] = item
                continue
            alternate = _set_serving_quantity(route, row["field"], row["endpoint"], row["derived_value"])
            chips = [_set_serving_quantity(hop, row["field"], row["endpoint"],
                                           hop["asserted"][path]["derived_value"])
                     for hop in route.get("chip_links", ())]
            if chips:
                alternate["chip_links"] = chips
                item["derived_values_by_chip"] = [hop["asserted"][path]["derived_value"] for hop in chips]
            hardware = {}
            endpoint = row["endpoint"]
            if endpoint is not None and row["field"] == "idle_w":
                hw = plan.hardware[endpoint]
                if idle := hw.meta.get("serving_adapter_idle_w"):
                    adapter = alternate["endpoints"][endpoint]
                    watts = tuple(hop["endpoints"][endpoint].idle_w for hop in chips)
                    meta = {**hw.meta, "serving_adapter_idle_w": {**idle, adapter.name: max(watts, default=adapter.idle_w)}}
                    if watts:
                        meta["serving_adapter_idle_w_by_chip"] = {
                            **hw.meta["serving_adapter_idle_w_by_chip"], adapter.name: watts}
                    hardware[endpoint] = replace(hw, meta=meta)
            try:
                repriced = plan.replay(hardware=hardware, links={name: alternate}, view="fixed_clock", observations=[])
            except (ReplayUnavailable, ValueError) as exc:
                item["reference_unavailable"] = str(exc)
            else:
                reference = _metrics(repriced, _simulation(repriced))
                item["reference"] = reference
                item["effect_fraction"] = {key: value / reference[key] - 1 if value is not None and reference[key]
                                           else None for key, value in base.items()}
                item["fixed_plan_delta"] = {key: value - reference[key]
                                            if value is not None and reference[key] is not None else None
                                            for key, value in base.items()}
            receipts[path] = item
    return receipts


def update_compute_profile(assertions, profile):
    """Apply resolved unit values before the fabric sizes ports and places groups."""
    base = profile["compute"]
    units = assertions.overlay({"compute": base}, only={"compute"})["compute"]
    if units == base:
        return
    matrix = units[0]
    old_matrix = base[0]
    clock = old_matrix["freq_ghz"]
    clock_fields = {f"compute.{unit['name']}.freq_ghz" for unit in units}
    clock_assertions = [(key, row["value"]) for key, row in assertions.receipts.items()
                        if row["field"] in clock_fields]
    if clock_assertions:
        key, clock = clock_assertions[0]
        if clock > old_matrix["rate_ceiling_ghz"]:
            raise ValueError(f"asserted.{key}: shared compute clock exceeds the routed ceiling")
        for key, value in clock_assertions[1:]:
            if value != clock:
                raise ValueError(f"asserted.{key}: installed compute units must share the same clock")
        for unit in units:
            unit["freq_ghz"] = clock
        if geometry := profile.get("matrix"):
            geometry["clock_ghz"] = clock
            if clock < old_matrix["freq_ghz"]:
                geometry["clock_assertion"] = LABEL
        if routed_clock := profile.get("routed_compute_clock"):
            routed_clock["clock_ghz"] = clock
            if clock < old_matrix["freq_ghz"]:
                routed_clock["clock_assertion"] = LABEL
        if bank := profile.get("vector"):
            bank["clock_ghz"] = clock
            bank["matrix_peak_rate_fraction"] = clock / bank["matrix_clock_limit_ghz"]
            if clock < old_matrix["freq_ghz"]:
                bank["clock_binding"] = "asserted shared clock"
    ratio = matrix["count"] * matrix["freq_ghz"] / (old_matrix["count"] * old_matrix["freq_ghz"])
    port = matrix["operand_ingress_bytes_per_s"]
    old_port = old_matrix["operand_ingress_bytes_per_s"]
    if port == old_port:
        port *= ratio
        matrix["operand_ingress_bytes_per_s"] = port
    profile.update(compute=units, array_count=matrix["count"],
                   logic_area_estimate_mm2=sum(row["area_mm2"] for row in units))
    profile["peak_macs_per_s"] = {
        precision: rate * ratio for precision, rate in profile["peak_macs_per_s"].items()}
    profile["ingress"]["peak_bytes_per_s"] = {
        precision: rate * port / old_port for precision, rate in profile["ingress"]["peak_bytes_per_s"].items()}
    ingress = matrix.get("operand_ingress_bytes_per_s_by_format")
    if ingress and ingress == old_matrix.get("operand_ingress_bytes_per_s_by_format"):
        matrix["operand_ingress_bytes_per_s_by_format"] = {
            precision: rate * port / old_port for precision, rate in ingress.items()}
    if clock != old_matrix["freq_ghz"]:
        clock_ratio = clock / old_matrix["freq_ghz"]
        for section, field in (("ingress", "per_array_bytes_per_s"), ("vector", "operations_per_s_per_rank")):
            if section in profile:
                profile[section][field] = {name: rate * clock_ratio for name, rate in profile[section][field].items()}
    if "powered_idle_w" in profile:
        for before, after in zip(base, units, strict=True):
            name = before["name"]
            if name not in profile["powered_idle_w"]:
                continue
            if "clock_pj_per_cycle" in after:
                # A declared cycle cost replaces the routed inventory and has no measured split.
                profile["powered_idle_w"][name] = after["clock_pj_per_cycle"] * after["count"] * after["freq_ghz"] / 1000
                profile.get("powered_idle_internal_fraction", {}).pop(name, None)
            else:
                profile["powered_idle_w"][name] *= (
                    after["count"] * after["freq_ghz"] / (before["count"] * before["freq_ghz"]))


def shifted_hardware(hw, overrides):
    """Recompile shifted assertion values through the same resolver."""
    rows = hw.meta.get("asserted_inputs", {})
    by_field = {entry["field"]: path for path, entry in rows.items()}
    definition = deepcopy(hw.meta["asserted_definition"])
    remaining = {}
    for field, value in overrides.items():
        path = by_field.get(field, field)
        if path in rows:
            definition["asserted"][path]["value"] = value
        else:
            remaining[field] = value
    if remaining:
        from noblewoods.rate_evidence import _blocks, override_rate_hardware

        block_names = tuple(path + "." for path, _ in _blocks(definition))
        if not all(path.startswith(block_names) for path in remaining):
            return None
        definition = override_rate_hardware(definition, remaining)
    return _compile_reference(hw, definition)


def _compile_reference(hw, definition):
    from noblewoods.range_defaults import nominal_hardware
    from noblewoods.spec import hardware_from_dict

    reference = hardware_from_dict(definition, **hw.meta["asserted_context"])
    return nominal_hardware(reference) if hw.meta.get("nominal_operation_timing") else reference


def sensitivities(hw, workload, report, options, *, retained=None):
    """Replay the effect of assertions with the common evaluator."""
    from noblewoods.evaluate import evaluate, fixed_plan_signature, sensitivity

    rows = hw.meta.get("asserted_inputs", {})
    if not rows:
        return {}
    scalar = {entry["field"] for entry in rows.values()
              if isinstance(entry["value"], Real) and isfinite(entry["value"])}
    plan = None
    if retained is not None:
        plan = replace(retained, report=report, options=options)
    elif any("unit" in entry for entry in rows.values()):
        from noblewoods.fixed_plan import capture_plan

        _, plan = capture_plan(hw, workload, **options)
    changes = (sensitivity(hw, workload, params=sorted(scalar), fixed_plan=True, _retained_plan=plan, **options)
               if scalar else {})
    baseline = report.summary()
    effects = {}
    for path, entry in rows.items():
        result = {**entry, "sensitivity": changes.get(entry["field"], {})}
        definition = deepcopy(hw.meta["asserted_definition"])
        definition["asserted"].pop(path)
        try:
            natural = _compile_reference(hw, definition)
            reference_report = plan.replay(natural) if plan is not None else evaluate(natural, workload, **options)
            if fixed_plan_signature(reference_report) != fixed_plan_signature(report):
                raise ValueError("The derived point uses a different compiled plan.")
            reference = reference_report.summary()
        except ValueError as exc:
            result["reference_unavailable"] = str(exc)
        else:
            result["reference"] = {key: reference[key] for key in
                                   ("tokens_per_s", "tokens_per_j", "step_time_s", "power_w")}
            result["effect_fraction"] = {key: baseline[key] / value - 1 if baseline[key] is not None and value else None
                                         for key, value in result["reference"].items()}
        effects[path] = result
    return effects
