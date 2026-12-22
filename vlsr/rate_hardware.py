"""Load user-specified hardware rates into the common evaluator model."""

from dataclasses import replace
from math import isclose

from vlsr.default_assumptions import default_scope
from vlsr.dram_energy import close_dq_gap, dq_energy, install_array_energy
from vlsr.dram_timing import (configured_pseudochannels, controller_data_port_ns, controller_port_ns,
                                    derive_dram_timing, dram_bandwidth, is_dram_attachment, qualify_device_record)
from vlsr.evaluate import BITS_PER_BYTE, HZ_PER_GHZ
from vlsr.mappers.base import (EvaluationError, MATRIX_KINDS, installed_level_bandwidth,
                                    level_bandwidth, level_capacity, link_path)
from vlsr.rate_schema import (MEMORY_FIELDS, _RATE_UNITS, citation, normalized_fields,
                                    validate_link_energy, validate_rate_input)
from vlsr.routed_compute import bind_compute
from vlsr.spec import _hardware_from_rates


def _indexed_efficiency_scope(record):
    evidence = record.get("evidence", {}).get("random_access_efficiency", {})
    return {"random_access_efficiency_row_bytes": evidence["row_bytes"]} if "row_bytes" in evidence else {}


def _derive_memory(hw, level, record, product):
    path = f"hardware.memory.{level.name}"
    pins = {"data_io_bits", "device_io_bits", "lane_rate_gbps"}
    if not (pins | {"device_capacity", "dram_timing_overrides", "initial_row_state"}) & record.keys():
        return level
    for field in sorted(pins - record.keys()):
        raise ValueError(f"{path}.{field}: required for DRAM command timing")
    if level.scope != "per_chip":
        raise ValueError(f"{path}.scope: DRAM pin organization describes the entire chip")
    if any(record.get(key) is not None for key in ("stream_efficiency", "stream_efficiency_read",
                                                  "stream_efficiency_write", "random_access_efficiency")):
        raise ValueError(f"{path}.stream_efficiency: DRAM command timing already models loss from rated pin bandwidth")
    bits, device_bits, lane_rate = (record[key] for key in ("data_io_bits", "device_io_bits", "lane_rate_gbps"))
    if type(bits) is not int or bits < 1:
        raise ValueError(f"{path}.data_io_bits: expected a positive integer")
    if type(device_bits) is not int or device_bits < 1 or bits % device_bits:
        raise ValueError(f"{path}.device_io_bits: give a positive integer dividing data_io_bits")
    if type(lane_rate) not in (int, float) or not 0 < lane_rate < float("inf"):
        raise ValueError(f"{path}.lane_rate_gbps: expected a finite positive lane rate")
    rate = level_bandwidth(hw, level)
    if not isclose(rate, bits * lane_rate * HZ_PER_GHZ / BITS_PER_BYTE):
        raise ValueError(f"{path}.bandwidth: peak bandwidth disagrees with width and lane rate")
    instances = bits // device_bits
    usable = level_capacity(hw, level) / instances
    installed = record.get("device_capacity", usable)
    if installed < usable:
        raise ValueError(f"{path}.device_capacity: installed capacity cannot be less than usable capacity per device")
    geometry = record.get("dq_geometry")
    qualify_device_record(record.get("dram_timing_overrides"), f"{path}.dram_timing_overrides",
                          product.get("sources"), product.get("name"))
    try:
        with default_scope(f"memory.{level.name}"):
            timing = derive_dram_timing(
                level.technology, rate, instances=instances, io_bits=device_bits,
                instance_capacity_bytes=installed,
                active_io_bits=geometry["selected_bits"] if geometry else None,
                overrides=record.get("dram_timing_overrides"), override_path=f"{path}.dram_timing_overrides",
                product_identity=product,
            )
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{path}.dram_timing_overrides: {exc}") from exc
    if (wide := record.get("wide_io_standby")) is not None:
        # vlsr.wide_io lane_standby: standby of the declared interface plus a sourced per-DQ increment.
        timing["wide_io_standby"] = dict(wide)
    if geometry:
        org = timing["organization"]
        channel_bits = org["bits_per_pseudochannel"] * org["pseudochannels_per_channel"]
        alternatives = []
        for width in sorted(geometry["alternatives_bits"]):
            if width > bits or width % channel_bits or installed * instances * width / bits < level_capacity(hw, level):
                raise ValueError(f"{path}.dq_geometry: width {width} must hold usable capacity in whole active channels")
            alternatives.append({"active_dq_bits": width, "pseudochannels": width // org["bits_per_pseudochannel"],
                                 "lane_rate_gbps": rate * BITS_PER_BYTE / (width * HZ_PER_GHZ)})
        timing["dq_geometry"] = {"qualification": "unresolved", "basis": geometry["basis"],
                                 "selected_bits": geometry["selected_bits"], "alternatives": alternatives}
    return replace(level, dram_timing=timing)


_DYNAMIC_ENERGY = ("energy_pj_per_bit", "write_energy_pj_per_bit", "activation_energy_pj_per_page")
_ARRAY_IDLE_TIMING = ("array_refresh_energy", "array_standby", "partial_array_refresh", "published_refresh_source",
                      "estimated_array_standby_w_per_instance")
_TERM_QUANTITIES = {"dynamic": ("read_pj_per_dq_bit", "write_pj_per_dq_bit", "activation_precharge_pj_per_page"),
                    "idle": ("standby_w_per_instance", "refresh_w_per_instance")}
_TERM_GAPS = {"dynamic": ("read", "write", "act_pre"), "idle": ("refresh", "standby")}


def _keep_authored_terms(level, energy, detail, record, *, package_idle=False):
    """Let authored or asserted device energy replace the matching default terms, so each is counted once."""
    timing = level.dram_timing
    authored = {}
    if level.io_included or level.drives_link or any(record.get(key) is not None for key in _DYNAMIC_ENERGY):
        # An authored access price, or one that already includes the serial I/O, covers transfer and page work.
        for key in (*_DYNAMIC_ENERGY, "activation_page_bytes", "io_included"):
            energy.pop(key, None)
        timing.pop("array_energy_requires_act_pre", None)
        authored["dynamic"] = [key for key in _DYNAMIC_ENERGY if record.get(key) is not None] or ["io_included"]
    if package_idle or record.get("leakage_w") is not None:
        energy.pop("leakage_w", None)
        for key in _ARRAY_IDLE_TIMING:
            timing.pop(key, None)
        detail.update(refresh_commands={}, standby=None)
        authored["idle"] = ["package.static_power_w"] if package_idle else ["leakage_w"]
    path = f"memory.{level.name}.dram_circuit"
    for group, fields in authored.items():
        paths = [field if field.startswith("package.") else f"memory.{level.name}.{field}" for field in fields]
        authored[group] = paths
        label = "replaced by authored " + ", ".join(paths)
        for quantity in _TERM_QUANTITIES[group]:
            detail["quantities"][quantity] = {"status": "authored", "label": label, "value": None}
            detail[quantity] = None
        detail["missing"] = [entry for entry in detail["missing"]
                             if not any(entry == f"{path}.{suffix}" or entry.startswith(f"{path}.{suffix}.")
                                        for suffix in _TERM_GAPS[group])]
    if authored:
        detail["authored_terms"] = authored


def _estimated_fields(energy, detail):
    quantities = detail["quantities"]
    fields = {key for quantity, key in zip(_TERM_QUANTITIES["dynamic"], _DYNAMIC_ENERGY)
              if energy.get(key) is not None and quantities[quantity].get("basis") == "estimate"}
    if energy.get("leakage_w") is not None and any(
            quantities[quantity].get("basis") == "estimate" for quantity in _TERM_QUANTITIES["idle"]):
        fields.add("leakage_w")
    return sorted(fields)


def _install_rated_dram_energy(level, record, links, assertions, *, asserted_circuit=True, package_idle=False):
    """Price the command-addressed array from an asserted circuit or, by default, from labeled estimates."""
    path = f"memory.{level.name}.dram_circuit"
    timing = level.dram_timing
    if timing is None:
        raise ValueError(f"asserted.{path}: requires a command-addressed device with declared pin organization")
    if asserted_circuit and (level.io_included or level.drives_link or any(
            record.get(key) is not None for key in (*_DYNAMIC_ENERGY, "leakage_w"))):
        raise ValueError(f"asserted.{path}: choose either authored energy or dram_circuit")
    energy, detail = install_array_energy(level.technology, timing, core_parallelism=1,
                                          name=level.name, assertions=assertions)
    if not asserted_circuit:
        _keep_authored_terms(level, energy, detail, record, package_idle=package_idle)
        if estimated := _estimated_fields(energy, detail):
            detail["estimated_fields"] = estimated
    route = link_path(level)
    attachment = links.get(route[0]) if route and level.request_path and is_dram_attachment(level, 0) else None
    authored_dq = False
    asserted_dq = None
    if attachment is not None and attachment.energy_pj_per_bit is not None:
        field = f"links.{attachment.name}.energy_pj_per_bit"
        receipts = assertions.receipts.values() if assertions else ()
        asserted_dq = next((receipt for receipt in receipts if receipt["field"] == field), None)
        authored_dq = attachment.derived_from is None or asserted_dq is not None
    if model := detail.pop("dq_model"):
        if attachment is None:
            raise ValueError(f"asserted.{path}.dq: requires a declared device attachment")
        if authored_dq:
            raise ValueError(f"asserted.{path}.dq: the attachment already has authored energy")
        timing["dq_energy"] = detail["dq_energy"] = dq_energy(model, None, f"asserted.{path}")
    elif level.location == "on_die" or authored_dq or "dynamic" in detail.get("authored_terms", {}):
        close_dq_gap(detail, f"{path}.dq")
        if asserted_dq is not None and attachment.derived_from is not None:
            coefficient = attachment.energy_pj_per_bit
            timing["dq_attachment_pj_per_bit"] = detail["dq_attachment_pj_per_bit"] = coefficient
            detail["dq_attachment_source"] = asserted_dq["source"]
    else:
        timing["dq_energy_missing"] = f"{path}.dq"
    return replace(level, **energy), detail


def compile_rate_hardware(data, *, assertions=None):
    """Compile nominal rates and optional DRAM pin organization."""
    authored = assertions.overlay(data, evidence=True) if assertions else data
    data = validate_rate_input({key: value for key, value in authored.items() if key != "clock_domains"})
    memory = data["memory"]
    package = dict(data.get("package", {}))
    installed_cost = package.pop("installed_cost", None)
    raw = {**data, "package": package,
           "memory": [{"energy_pj_per_bit": None, **{k: v for k, v in record.items() if k not in MEMORY_FIELDS},
                       **_indexed_efficiency_scope(record)}
                      for record in memory],
           "links": {name: (record if "derive" in record else {"energy_pj_per_bit": None, **record})
                     for name, record in data["links"].items()}}
    try:
        hw = _hardware_from_rates(bind_compute(_strip_evidence(raw)), validate=False, assertions=assertions)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"hardware: {exc}") from exc
    units = {unit.name for unit in hw.compute}
    for unit in hw.compute:
        for other in unit.concurrent_with:
            if other not in units or other == unit.name:
                raise ValueError(f"hardware.compute.{unit.name}.concurrent_with: {other!r} must name another unit")
    from vlsr.fabric_path_timing import complete_declared_controller, controller_power

    matrix = next((unit for unit in hw.compute if unit.kind in MATRIX_KINDS), hw.compute[0])
    levels, controller_details, links, timed_routes = [], {}, dict(hw.links), []
    for level, record in zip(hw.memory, memory):
        level = _derive_memory(hw, level, record, data)
        if level.dram_timing and assertions:
            compiled = {"name": level.name, "dram_timing": level.dram_timing}
            resolved, = assertions.overlay({"memory": [compiled]}, only={"memory"})["memory"]
            level = replace(level, dram_timing=resolved["dram_timing"])
        route = link_path(level)
        attachment = None
        device_route = bool(level.dram_timing and level.controller_pipeline is None
                            and level.location != "on_die" and route and level.request_path)
        if device_route:
            name = route[0]
            if name not in links:
                raise ValueError(f"hardware.memory.{level.name}.link: unknown attachment {name!r}")
            link = hw.links[name]
            if geometry := level.dram_timing.get("dq_geometry"):
                link = replace(link, lanes=geometry["selected_bits"])
                # HBM3 bump timing requires the attachment's declared operating
                # rate to agree with the pin rate implied by the selected width.
                if level.technology != "hbm3":
                    link = replace(link, lane_rate_gbps=level.dram_timing["pin_rate_gbps"])
                links[name] = link
            if link.latency_ns is not None:
                attachment = {field: getattr(link, field) for field in (
                    "kind", "lane_rate_gbps", "wires_per_bit", "latency_ns", "timing_unknown",
                )}
                for field in ("request_latency_ns", "write_latency_ns"):
                    if (delay := getattr(link, field)) is not None:
                        attachment[field] = delay
        level, controller = complete_declared_controller(level, matrix.freq_ghz,
                                                         device_route=device_route, attachment=attachment)
        if attachment is not None and controller.get("memory_interface"):
            resolved = replace(link, **attachment)
            if name in links and links[name] not in (link, resolved):
                raise ValueError(f"hardware.links.{name}: incompatible phase timing on a shared device attachment")
            links[name] = resolved
            timed_routes.append(level.name)
            if controller["controller_pipeline"]["qualification"] == "conditional":
                controller["proxy_inputs"] = {"controller": {
                    "source": controller["controller_pipeline"]["source"],
                    "scope": "Conditional controller circuit and PHY phase model for the declared route.",
                }}
        if controller and assertions:
            compiled = {"name": level.name, "controller_pipeline": level.controller_pipeline}
            resolved, = assertions.overlay({"memory": [compiled]}, only={"memory"})["memory"]
            level = replace(level, controller_pipeline=resolved["controller_pipeline"])
            controller["controller_pipeline"] = level.controller_pipeline
        if estimate := controller.get("controller_characterization"):
            controller_power(hw, level, estimate, dram_bandwidth(level))
        if assertions and f"memory.{level.name}.dram_circuit" in assertions.entries:
            level, controller["dram_energy"] = _install_rated_dram_energy(level, record, links, assertions)
        elif level.dram_timing is not None:
            # Count the device array by default. Authored and asserted terms replace their default counterparts.
            level, controller["dram_energy"] = _install_rated_dram_energy(
                level, record, links, assertions, asserted_circuit=False,
                package_idle=hw.package.static_power_w is not None)
        if controller:
            controller_details[level.name] = controller
        levels.append(level)
    if any(level.technology in {"stacked_dram", "sedram"} for level in levels) and any(
            level.technology.startswith("hbm") for level in levels):
        raise ValueError("hardware.memory: provide an assembly model before combining HBM and separate stacked DRAM")
    for level in levels:
        if level.owner and level.owner in units and hw.unit(level.owner).direct_rate:
            raise ValueError(f"hardware.memory.{level.name}.owner: direct rates describe aggregate units; "
                             "give the aggregate memory as per_chip")
        if level.link and level.io_included != level.drives_link:
            raise ValueError(f"hardware.memory.{level.name}.drives_link: agree with io_included at the first "
                             "serial hop to define the read energy boundary")
        if level.dram_timing is None and level.stream_efficiency is None and level.stream_efficiency_read is None:
            raise ValueError(f"hardware.memory.{level.name}.stream_efficiency: state the streaming fraction "
                             "or supply the DRAM pin organization")
    hw = replace(hw, memory=levels, links=links).validate()
    hw = _close_serial_routes(hw)
    data_meta = hw.meta
    hw = replace(hw, meta={**data_meta, "rate_inputs": authored, "authored_rate_evidence": data,
                           "closed_serial_routes": True, "strict_rate_evidence": True})
    hw.meta["rate_description"] = _description(hw, data)
    for name, controller in controller_details.items():
        hw.meta["rate_description"]["memory"][name].update(controller)
    for name in timed_routes:
        _describe_memory_route(hw, name)
    for record in memory:
        if scenarios := record.get("controller_scenarios"):
            from vlsr.controller_range import install_scenarios, select_controller_scenario

            name = record["name"]
            estimate = controller_details.get(name, {}).get("controller_characterization")
            if name not in timed_routes or not estimate:
                raise ValueError(f"hardware.memory.{name}.controller_scenarios: requires a derived timed attachment")
            prefix = f"memory.{name}.controller_pipeline."
            asserted = {field.removeprefix(prefix): receipt for field, receipt in assertions.receipts.items()
                        if field.startswith(prefix)} if assertions else {}
            hw = install_scenarios(hw, name, scenarios, estimate["routed_min_period_ns"], asserted)
            hw = select_controller_scenario(hw, name, "fast")
    if installed_cost:
        hw.meta["installed_cost"] = installed_cost
    return hw


def _close_serial_routes(hw, *, allow_partial=False):
    from vlsr.unpublished import unavailable

    closed = {}
    disclosed = unavailable(hw)
    for level in hw.memory:
        path = f"hardware.memory.{level.name}"
        hops = link_path(level)
        if len(set(hops)) != len(hops):
            raise ValueError(f"{path}.link: a route cannot revisit a physical link")
        stages = level.staged_through or ()
        if len(set(stages)) != len(stages):
            raise ValueError(f"{path}.staged_through: a route cannot revisit a staging tier")
        for tier in reversed(stages):
            suffix = link_path(closed[tier])
            if not suffix or hops[-len(suffix):] == suffix:
                continue
            if set(hops).intersection(suffix) or not hops:
                raise ValueError(f"{path}.link: give the ordered route through {tier!r} "
                                 "or its separate upstream segment")
            hops += suffix
        cuts = [len(hops) - len(link_path(closed[tier])) for tier in stages]
        if cuts != sorted(cuts):
            raise ValueError(f"{path}.staged_through: list stages from backing memory toward compute")
        if hops != link_path(level):
            level = replace(level, link=hops)
        closed[level.name] = level
        # Bare presets can expose native topology before the vendor discloses
        # its fabric timing or the storage reserved behind that fabric.
        partial = allow_partial and level.request_path and any(
            hw.links[name].timing_unknown for name in hops)
        for tier in stages:
            reservation = f"memory.{level.name}.staging_buffer_bytes.{tier}"
            if tier not in level.staging_buffer_bytes and reservation not in disclosed and not partial:
                raise ValueError(f"hardware.memory.{level.name}.staging_buffer_bytes.{tier}: reserve storage "
                                 "for this staging hop")
        for name in hops:
            link = hw.links[name]
            if not link.bandwidth_bytes_per_s > 0 and not (partial and link.timing_unknown):
                raise ValueError(f"hardware.links.{name}.lane_rate_gbps: a serial memory hop needs a finite "
                                 "payload rate from lanes, lane_rate_gbps and wires_per_bit")
    return replace(hw, memory=list(closed.values()))


def _strip_evidence(value):
    if isinstance(value, list):
        return [_strip_evidence(item) for item in value]
    if isinstance(value, dict):
        return {key: _strip_evidence(item) for key, item in value.items() if key != "evidence"}
    return value


def hardware_description(hw):
    description = hw.meta.get("fabric") or hw.meta.get("rate_description") or {"name": hw.name}
    network = hw.meta.get("package_network")
    return {**description, **network} if network else description


def _describe_memory_route(hw, name):
    level = next(level for level in hw.memory if level.name == name)
    memory = hw.meta["rate_description"]["memory"]
    routes = memory[name]
    payload = link_path(level)
    routes["timed_route"] = {
        "request": list(level.request_path),
        "data": list(payload),
        "links": {hop: {field: getattr(hw.links[hop], field) for field in (
            "bandwidth_bytes_per_s", "latency_ns", "request_latency_ns", "write_latency_ns")}
                  for hop in payload},
    }
    bandwidth = routes["bandwidth"]
    bandwidth["attachment_bytes_per_s"] = hw.links[payload[0]].bandwidth_bytes_per_s
    bandwidth["serial_link_ceiling_bytes_per_s"] = min(hw.links[hop].bandwidth_bytes_per_s for hop in payload)
    bandwidth.pop("controller_path_bytes_per_s", None)
    org = level.dram_timing["organization"]
    interval = controller_data_port_ns(level)
    rate_scale = configured_pseudochannels(level.dram_timing) * org["burst_bytes"] * HZ_PER_GHZ
    bandwidth["controller_service_ceiling_bytes_per_s"] = rate_scale / interval if interval else None
    if (credit := controller_port_ns(level)) > interval:
        bandwidth["controller_read_service_ceiling_bytes_per_s"] = rate_scale / credit
    else:
        bandwidth.pop("controller_read_service_ceiling_bytes_per_s", None)
    for port in hw.memory:
        if port.latency_ns is not None or port.write_latency_ns is not None:
            memory[port.name]["port_timing"] = {
                "read_ns": port.latency_ns, "write_ns": port.write_latency_ns,
                "access_granularity_bytes": port.access_granularity_bytes,
            }


def _without_evidence(record):
    return {key: value for key, value in record.items() if key != "evidence"} if isinstance(record, dict) else record


def compile_bare_hardware(data, *, assertions=None):
    """Compile compatible bare records with the same coverage contract as explicit rates."""
    from vlsr.rate_evidence import _blocks

    from vlsr.chip_names import normalize_hardware
    from vlsr.spec import check_sections

    check_sections(data)
    if (data.get("meta") or {}).get("fabric"):
        return _hardware_from_rates(data, assertions=assertions)
    data = normalize_hardware(data)
    for name, link in (data.get("links") or {}).items():
        if isinstance(link, dict) and "derive" not in link:
            validate_link_energy(link, f"hardware.links.{name}")
    raw = {**data, "meta": {**data.get("meta", {}), "rate_inputs": data}}
    for section in ("compute", "memory"):
        if not isinstance(data.get(section, []), list):
            raise ValueError(f"hardware.{section}: expected a list of named records")
        rows = []
        for path, row in _blocks({section: data.get(section, [])}):
            direct = {key: value for key, value in row.items() if key in _RATE_UNITS}
            fields = {**row, **normalized_fields(direct, f"hardware.{path}")}
            if isinstance(fields.get("source"), dict):
                fields["source"] = citation(fields["source"], f"hardware.{path}.source")
            if section == "memory":
                fields.update(_indexed_efficiency_scope(row))
            rows.append({key: value for key, value in fields.items() if key not in {"assertion", "evidence"}})
        raw[section] = rows
    # Field evidence stays in rate_inputs for provenance; the compiled records carry values only.
    links = raw.get("links")
    if isinstance(links, dict):
        raw["links"] = {name: _without_evidence(link) for name, link in links.items()}
    for section in ("package", "thermal", "fusion", "system"):
        if isinstance(raw.get(section), dict):
            raw[section] = _without_evidence(raw[section])
    if isinstance(raw.get("system"), dict) and isinstance(raw["system"].get("interconnect"), dict):
        raw["system"] = {**raw["system"], "interconnect": _without_evidence(raw["system"]["interconnect"])}
    hw = _hardware_from_rates(bind_compute(raw), assertions=assertions)
    # Explicit serial duplex declarations or a staged route with serial links on both sides
    # supply the directional contract. Compact per-tier bypass presets need no closure.
    by_name = {level.name: level for level in hw.memory}
    links = data.get("links") or {}
    if any("shared_directions" in links[name] for level in hw.memory for name in link_path(level)) or any(
            level.link and any(by_name[tier].link for tier in level.staged_through or ()) for level in hw.memory):
        hw = _close_serial_routes(hw, allow_partial=True)
        hw.meta["closed_serial_routes"] = True
    memory = [{"attachment": level.location, **row} for level, row in zip(hw.memory, data.get("memory", ()))]
    hw.meta["rate_description"] = _description(hw, {**data, "memory": memory, "limitations": [
        "Service and energy cover the rates and quantities stated in the hardware specification."]})
    return hw


def _description(hw, data):
    topology = {}
    matrix = [unit for unit in hw.compute if unit.kind in MATRIX_KINDS]
    intake = matrix[0].operand_ingress_bytes_per_s if len(matrix) == 1 else None
    allowed = hw.meta.get("residency", {}).get("allowed_classes", {})
    for level, record in zip(hw.memory, data.get("memory", ())):
        scope_error = None
        try:
            rate, capacity = installed_level_bandwidth(hw, level), level_capacity(hw, level)
        except EvaluationError as exc:
            # A per-instance declaration can be loaded before the aggregate scope is supplied.
            rate = capacity = None
            scope_error = str(exc)
        dram = dram_bandwidth(level, include_record_provenance=False) if level.dram_timing else None
        weight = level.name not in allowed or "weight" in allowed[level.name]
        path = {key: record[key] for key in MEMORY_FIELDS | {"initial_row_state"} if key in record}
        if timing := path.get("dram_timing_overrides"):
            resolved = {key: value for key, value in timing.items() if key != "device_record"}
            if resolved:
                path["dram_timing_overrides"] = resolved
            else:
                del path["dram_timing_overrides"]
        rates = [hw.links[name].bandwidth_bytes_per_s for name in link_path(level)]
        serial_ceiling = min(rates) if rates and all(rate > 0 for rate in rates) else None
        direction = level.stream_efficiency_read, level.stream_efficiency_write
        stream = dram["effective_bytes_per_s"] if dram else (
            rate * level.stream_efficiency if rate is not None and level.stream_efficiency is not None else None)
        row = {
            **path, "technology": level.technology, "source": level.source, "capacity_bytes": capacity,
            "bandwidth": {
                "device_peak_bytes_per_s": rate, "device_stream_bytes_per_s": stream,
                "attachment_bytes_per_s": rate if dram else None,
                "controller_path_bytes_per_s": serial_ceiling,
                "stream_read_bytes_per_s": rate * direction[0] if rate is not None and direction[0] is not None else None,
                "stream_write_bytes_per_s": rate * direction[1] if rate is not None and direction[1] is not None else None,
                "weight_port_bytes_per_s": intake if weight else None, "effective_weight_bytes_per_s": None,
                "binding": scope_error or ("end-to-end limit unknown" if weight else "tier does not hold weights"),
            },
        }
        port_ceilings = {field: getattr(level, f"{field}_ceiling_bytes_per_s") for field in ("read", "write", "shared")}
        row["port_ceilings_bytes_per_s"] = {
            direction: ceiling * rate / level.bandwidth_bytes_per_s
            for direction, ceiling in port_ceilings.items() if rate is not None and ceiling is not None}
        if dram and "data_io_bits" in record:
            row.update(instances=record["data_io_bits"] // record["device_io_bits"], dram_timing=dram,
                       phy={"lanes": record["data_io_bits"], "lane_rate_gbps": record["lane_rate_gbps"],
                            "scope": "device interface"})
            if geometry := level.dram_timing.get("dq_geometry"):
                row["dq_geometry"] = geometry
                row["phy"].update(lanes=geometry["selected_bits"], lane_rate_gbps=level.dram_timing["pin_rate_gbps"],
                                  scope="selected conditional interface geometry")
        if rate is not None and record.get("path_complete") and weight and intake and not level.staged_through:
            device_read = stream if stream is not None else row["bandwidth"]["stream_read_bytes_per_s"]
            ceilings = {"device stream": device_read, "weight register intake": intake}
            if serial_ceiling is not None:
                ceilings["serial link"] = serial_ceiling
            for key in ("read_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s"):
                ceiling = getattr(level, key)
                if ceiling is not None:
                    ceilings[key] = ceiling * rate / level.bandwidth_bytes_per_s
            if device_read is not None:
                binding = min(ceilings, key=ceilings.get)
                row["bandwidth"].update(binding=binding, effective_weight_bytes_per_s=ceilings[binding])
        topology[level.name] = row
    group = hw.meta.get("chips_per_package")
    return {"memory": topology, "logic": {"node": hw.tech}, "ranks": hw.system.chips,
            "packages": hw.system.chips // group if group else hw.system.chips,
            "sources": data.get("sources", {}), "limitations": data["limitations"], "board_power_rating_w": hw.package.board_power_rating_w,
            **({"board_power_rating_basis": "published rated envelope default",
                "board_power_rating_source": hw.package.assumptions.get("board_power_rating_w") or hw.package.source}
               if hw.package.board_power_rating_w is not None else {})}
