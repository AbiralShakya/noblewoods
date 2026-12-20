"""Memory hierarchy table per configuration, generated from the evaluator's resolved hardware.

One table per configuration (per pool for a serving graph). Each row is a storage tier the
evaluator charges, nearest to the compute first, plus the stationary operand registers of a
characterized systolic array. Nothing in a row is typed here: every number is read from the
resolved ``HardwareSpec`` or priced by the evaluator's own functions on a probe access.

* Capacity, installed bandwidth, device latency, area and leakage are the resolved tier fields.
  Their provenance (published, characterized, derived or asserted, with the source text) is
  ``hardware_provenance.evidence_for``, the record ``noblewoods design --inspect`` prints.
* Effective bandwidth is a long unloaded stream of ``probe_bytes`` (reads, then writes) priced
  by ``mappers.base.transfer_times`` with staging added by ``evaluate.with_staging``: the
  same service the evaluator charges, including timed DRAM service (``dram_timing``), the
  controller burst port, every link on the path, clock-domain handoffs and placed floorplan
  wires. The binding resource is the slowest of them.
* Energy per bit is the same probe priced at the evaluator's copy boundary
  (``serving_transport.copy_energy_parts``: device access ``evaluate._level_access_energy_pj``,
  controller ``dram_timing.controller_energy_pj``, request packets and path links
  ``evaluate._link_access_energy_pj`` at each link's characterized activity), plus clock
  handoffs and placed wires, divided by the payload bits. Staging tiers' charges are included
  and labelled. A cache tier is priced on its hit path; misses go to its next tier.
* Load-to-use latency is the first beat of one access granule at the compute endpoint from
  ``memory_completion.memory_paths`` and ``path_timing`` (unloaded, initial row state as
  declared), with the stage trace and any stage the path still lacks.
* Stationary registers come from the systolic unit's characterized fields:
  ``mappers.base.weight_load_writes`` and ``stationary_write_energy_pj`` for a tile write,
  ``weight_load_rows_per_cycle`` for the load rate. Register reads are inside the routed
  ``energy_pj_per_mac``, so no separate read energy is listed.

With ``occupancy=True`` the configuration is also evaluated and each tier shows the bytes the
residency plan placed there (``evaluate`` residency, ``kv_extent`` page splits when the
placement declares ``kv_pages``) and the staging and scratch it reserved.

``python -m noblewoods.derivations.memory_table CONFIG ...`` prints the tables and writes JSON;
``--references`` covers every catalog system and rate preset, ``--examples`` every example
design. ``noblewoods design CONFIG --memory-table`` prints the same table for one design.
"""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_right
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from noblewoods._resources import resource_path

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = resource_path("data", "derivations", "memory_tables.json")
MARKDOWN_PATH = REPO / "docs" / "derivations" / "memory_tables.md"
_TEXT_FIELDS = ("source", "reason", "basis", "scope")
PROBE_BYTES = 16 * 2 ** 20
_BITS = 8.0
_SMALLEST_ACCESS = 1.0  # bytes; a tier with no stated granule rounds it up itself
CLASSES = ("registers", "scratchpad", "SRAM banks", "L2 / staging SRAM", "cache", "bonded SRAM",
           "stacked DRAM", "HBM", "in-package DRAM", "board DRAM")

MODULES = {
    "fields": "noblewoods/hardware_provenance.py (evidence_for)",
    "openram": "noblewoods/backends/openram.py with data/openram/freepdk45.json "
               "(macro tables from noblewoods/derivations/sram_openram.py)",
    "cache": "noblewoods/cache_tier.py (characterize: data, tag and LRU macros)",
    "cache_traffic": "noblewoods/cache_traffic.py (lookup_pj per line visit)",
    "dram_timing": "noblewoods/dram_timing.py (timed command service, controller burst port)",
    "memory_interface": "noblewoods/memory_interface.py (DFI phase timing)",
    "transfer": "noblewoods/mappers/base.py (transfer_times), noblewoods/evaluate.py (with_staging)",
    "energy": "noblewoods/serving_transport.py (copy_energy_parts), noblewoods/evaluate.py "
              "(_level_access_energy_pj, _link_access_energy_pj, read_host_share)",
    "controller": "noblewoods/dram_timing.py (controller_energy_pj)",
    "clock": "noblewoods/clock_domains.py (handoffs, charges)",
    "placed": "noblewoods/floorplan_traffic.py (placed_link_service)",
    "completion": "noblewoods/memory_completion.py (memory_paths, path_timing)",
    "registers": "noblewoods/mappers/base.py (weight_load_writes), noblewoods/logic.py "
                 "(stationary_write_energy_pj from the routed PE characterization)",
    "residency": "noblewoods/evaluate.py (plan_residency, residency_by_level)",
    "kv_extent": "noblewoods/kv_extent.py (split_kv page extents per tier)",
    "pool_residency": "noblewoods/pool_residency.py (plan_pool_residence, shared stage homes)",
    "stream_efficiency": "the tier's stream_efficiency field (no timed DRAM model)",
}


# ------------------------------------------------------------------------------------------
# Configuration loading
# ------------------------------------------------------------------------------------------

def _design_hardware(config):
    """Resolved hardware of a design, or of every pool of a serving graph, by label."""
    from noblewoods.design import _hardware_config, _load_design_hardware, _read_design

    if isinstance(config, str) and not Path(config).exists():
        if (REPO / config).is_file():
            config = str(REPO / config)
        elif not Path(config).suffix:
            config = {"hardware": config}
    data, root = _read_design(config)
    if "pools" in data:
        from noblewoods.serving import _parse_pools

        pools = _parse_pools(data["pools"], root, assertions=data.get("asserted", {}))
        return data, {name: pool.hardware for name, pool in pools.items()}
    return data, {None: _load_design_hardware(_hardware_config(data, root))}


def config_tables(config, *, label: Optional[str] = None, probe_bytes: float = PROBE_BYTES,
                  occupancy: bool = False) -> List[Dict[str, Any]]:
    """One memory table per configuration (per pool for a serving graph)."""
    data, hardware = _design_hardware(config)
    base = label or (str(config) if not isinstance(config, Mapping) else data.get("name", "configuration"))
    tables = []
    for pool, hw in hardware.items():
        name = base if pool is None else f"{base} [pool {pool}]"
        tables.append(hardware_table(hw, label=name, probe_bytes=probe_bytes))
    if occupancy:
        _attach_occupancy(config, data, tables, list(hardware))
    return tables


# ------------------------------------------------------------------------------------------
# One table
# ------------------------------------------------------------------------------------------

def hardware_table(hw, *, label: Optional[str] = None, probe_bytes: float = PROBE_BYTES) -> Dict[str, Any]:
    from noblewoods.hardware_provenance import evidence_for
    from noblewoods.rate_hardware import hardware_description

    description = hardware_description(hw)
    evidence = evidence_for(hw)["fields"]
    dies = {die["name"]: die for die in description.get("dies", ()) or ()}
    rows = [row for unit in hw.compute for row in _register_rows(hw, unit, dies)]
    for index, level in enumerate(hw.memory):
        tier = (description.get("memory") or {}).get(level.name, {})
        rows.append(_tier_row(hw, level, index, tier, dies, evidence, probe_bytes))
    present = {row["class"] for row in rows}
    return {
        "configuration": label or hw.name,
        "hardware": hw.name,
        "chips": hw.system.chips,
        "scope": "per rank (one installed compute die and the memory it owns) unless a row states otherwise",
        "dies": [{key: die.get(key) for key in ("name", "role", "node", "area_mm2", "count")}
                 for die in dies.values()],
        "probe": {"stream_bytes": probe_bytes, "pattern": "one unloaded streamed tensor per direction",
                  "latency_bytes": "one access granule of the tier",
                  "link_activity": "each link's characterized activity"},
        "tiers": rows,
        "absent_classes": [name for name in CLASSES if name not in present],
    }


def _is_sram(level):
    return (level.technology or "").lower().startswith("sram")


def _tier_class(hw, level, index):
    """Structural class: declared technology, location, staging and held operands; never the tier name."""
    tech = (level.technology or "").lower()
    staged_by = [other.name for other in hw.memory if level.name in (other.staged_through or ())]
    if level.kind == "cache":
        return "cache"
    if tech.startswith("sram"):
        if level.location == "stacked_3d":
            return "bonded SRAM"
        if index == 0 and "psum" in level.holds and len(hw.memory) > 1:
            return "registers"
        first = next((item.name for position, item in enumerate(hw.memory) if _is_sram(item)
                      and item.location == "on_die" and item.kind != "cache"
                      and not (position == 0 and "psum" in item.holds and len(hw.memory) > 1)), None)
        if level.name == first:
            return "scratchpad"
        if staged_by:
            return "L2 / staging SRAM"
        return "SRAM banks"
    if tech.startswith("hbm"):
        return "HBM"
    return {"stacked_3d": "stacked DRAM", "package_25d": "in-package DRAM",
            "off_package": "board DRAM"}.get(level.location, "DRAM")


def _placement(level, tier, dies, cls):
    from noblewoods.fabric import catalog

    host = tier.get("host")
    attachment = tier.get("attachment")
    medium = catalog()["attachments"].get(attachment, {}) if isinstance(attachment, str) else {}
    instances = tier.get("instances")
    if level is None:
        cells = host
    elif (level.technology or "").lower().startswith("sram"):
        cells = host or "compute die"
    else:
        count = f"{instances} x " if instances else ""
        cells = f"{count}{tier.get('technology') or level.technology or 'memory'} device"
    return {
        "cells_on": cells,
        "host_die": host,
        "host_role": (dies.get(host) or {}).get("role"),
        "location": None if level is None else level.location,
        "attachment": attachment,
        "attachment_kind": medium.get("kind"),
        "instances": instances,
    }


def _probe_traffic(direction, size):
    from noblewoods.mappers.base import LevelTraffic

    return LevelTraffic(read_bytes=size) if direction == "read" else LevelTraffic(write_bytes=size)


def _scheduled_stream(service):
    from noblewoods.clock_domains import COMPONENT_PREFIX, READ_CREDIT_PREFIX

    serial_prefixes = (COMPONENT_PREFIX, READ_CREDIT_PREFIX)
    busy = {key: seconds for key, seconds in service.items() if seconds and seconds > 0}
    parallel = max((seconds for key, seconds in busy.items() if not key.startswith(serial_prefixes)), default=0.0)
    serialized = {key: seconds for key, seconds in busy.items() if key.startswith(serial_prefixes)}
    return parallel, serialized


def _lane_arrivals(arrivals, stages):
    """Serve the ready words in each lane group and carry arrivals to the next FIFO."""
    transactions = len(arrivals)
    occupied_end = arrivals[-1]
    for lanes, words, interval in stages:
        issued = -interval
        sent = 0
        output = []
        while sent < words:
            needed = ((sent + 1) * transactions + words - 1) // words
            issued = max(issued + interval, arrivals[needed - 1])
            ready = bisect_right(arrivals, issued, lo=needed)
            sent = min(sent + lanes, ready * words // transactions)
            finished = sent * transactions // words
            output.extend([issued] * (finished - len(output)))
        arrivals = output
        occupied_end = max(occupied_end, issued + interval)
    return arrivals, occupied_end


def _read_delivery_span(transactions, spacing, descriptors, downstream, *, slots=0, round_trip=0.0):
    """Advance responses through the controller and through the downstream stages."""
    arrivals, _ = _lane_arrivals([0.0] * transactions, descriptors)
    origin = arrivals[0]
    credit_returns = [0.0] * slots
    responses = [0.0]
    for index in range(1, transactions):
        response = max(responses[-1] + spacing, arrivals[index] - origin)
        if slots:
            slot = index % slots
            if index >= slots:
                response = max(response, credit_returns[slot] + round_trip)
            credit_returns[slot] = response
        responses.append(response)
    _, occupied_end = _lane_arrivals(responses, downstream)
    return responses[-1], occupied_end


def _return_service(path, release, bridges, fifos):
    fifo_stages = {}
    for anchor, leg in fifos:
        bridge = bridges[leg.pair]
        fifo_stages.setdefault(anchor, []).append((bridge.lane_count(leg.reverse), leg.words, bridge.seconds()))
    stages = []
    for stage in path.stages[release:]:
        stages.extend(fifo_stages.pop(stage.resource, ()))
        if stage.stream_s > 0:
            transactions = path.read_credits.transactions
            stages.append((1, transactions, stage.stream_s / transactions))
    for remaining in fifo_stages.values():
        stages.extend(remaining)
    return stages


def _price_read_credit_wait(hw, access, backend, service, resource_service, posted_descriptors, return_fifos):
    from noblewoods.clock_domains import READ_CREDIT_PREFIX
    from noblewoods.memory_completion import memory_paths, path_timing

    paths = [path for path in memory_paths(hw, access, backend, initial_state=False)
             if path.read_credits is not None and path.credit_cut is not None]
    parallel, _ = _scheduled_stream(service)
    limited_paths = {}
    for path in paths:
        credit = path.read_credits
        if credit.transactions <= 1:
            continue
        _, release = path.credit_cut
        controller = replace(path, stages=path.stages[:release], read_credits=None)
        first, available = path_timing(controller)[:2]
        intervals = credit.transactions - 1
        spacing = (available - first) / intervals
        descriptors = posted_descriptors.get(path.tier, ())
        if len(descriptors) > 1:
            arrivals, _ = _lane_arrivals([0.0] * credit.transactions, descriptors)
            resource = f"posted descriptor path:{path.tier}"
            resource_service[resource] = max(resource_service.get(resource, 0.0), arrivals[-1] - arrivals[0])
        downstream = _return_service(path, release, hw.meta.get("_clock_bridges", {}), return_fifos.get(path.tier, ()))
        unbounded, available_delivery = _read_delivery_span(
            credit.transactions, spacing, descriptors, downstream)
        if available_delivery > parallel:
            resource = f"read delivery path:{path.tier}"
            service[resource] = max(service.get(resource, 0.0), available_delivery)
            resource_service[resource] = max(resource_service.get(resource, 0.0), available_delivery)
        if credit.transactions <= credit.slots:
            continue
        round_trip = path_timing(credit.single_read)[1]
        if credit.slots * spacing >= round_trip:
            continue
        limited, limited_delivery = _read_delivery_span(
            credit.transactions, spacing, descriptors, downstream, slots=credit.slots, round_trip=round_trip)
        # The carrier window includes complete service at every downstream
        # stage, even when the stage after the bottleneck has a shorter slot.
        if limited > unbounded or limited_delivery > available_delivery:
            resource = f"{READ_CREDIT_PREFIX}{path.tier}"
            resource_service[resource] = max(resource_service.get(resource, 0.0), limited)
            limited_paths[resource] = max(limited_paths.get(resource, 0.0), limited_delivery)
    if limited_paths:
        resource = max(limited_paths, key=limited_paths.get)
        parallel, _ = _scheduled_stream(service)
        service[resource] = max(0.0, limited_paths[resource] - parallel)


def _priced(hw, level, direction, size):
    """Charged service seconds and labelled energy (pJ) of one unloaded stream."""
    from noblewoods.backends.builtin import Fields
    from noblewoods.clock_domains import _consumer_results, _transport_endpoint, charges, handoffs, memory_handoff_service
    from noblewoods.evaluate import with_staging
    from noblewoods.mappers.base import transfer_times
    from noblewoods.serving_transport import copy_energy_parts

    backend = Fields()
    access = with_staging(hw, {level.name: {"probe": _probe_traffic(direction, size)}})
    service = transfer_times(hw, access, 1.0, backend)
    parts, missing, error = [], set(), None
    try:
        for name, per in access.items():
            tier = next(item for item in hw.memory if item.name == name)
            staged = name != level.name
            for component, resource, pj in copy_energy_parts(hw, tier, list(per.values()), backend, missing):
                # A zero part stays listed only if an engineering estimate prices it (see _label_estimates).
                parts.append({"component": component if not staged else f"staging {component}",
                              "resource": resource, "pj": pj})
    except (ValueError, KeyError) as exc:
        parts, error = [], str(exc)
    flows = []
    return_fifos = {}
    work = handoffs(hw, access, flows=flows, return_fifos=return_fifos)
    crossings = charges(hw, work)
    for component, (_, joules) in crossings.items():
        if joules:
            parts.append({"component": "clock handoff", "resource": component, "pj": joules * 1e12})
    if hw.meta.get("floorplan_branches"):
        from noblewoods.floorplan_traffic import placed_link_service

        times, energies = placed_link_service(hw, access, (), energy_activity=lambda _, __, activity: activity)
        service.update({f"link:{name}": seconds for name, seconds in times.items()})
        parts += [{"component": "placed wire", "resource": name, "pj": joules * 1e12}
                  for name, joules in energies.items() if joules]
    resource_service = service.copy()
    posted_descriptors = {}
    memory_handoff_service(hw, access, work, flows, crossings, service, resource_service=resource_service,
                           posted_descriptors=posted_descriptors)
    if direction == "read" and hw.meta.get("range_read_credits"):
        _price_read_credit_wait(hw, access, backend, service, resource_service, posted_descriptors, return_fifos)
    if direction == "write":
        endpoint = f"compute:{level.owner}" if level.owner else _transport_endpoint(hw)
        if endpoint and (rate := _consumer_results(hw, endpoint)[0]):
            resource = f"{endpoint} result egress"
            resource_service[resource] = service[resource] = size / rate
    return service, resource_service, parts, sorted(missing), error


def _binding(level, service_rates):
    """Name the slowest resource. Resources at the same rate are all reported: the tier's own array
    first, then payload links and staging tiers, then links that carry only commands."""
    from noblewoods.mappers.base import link_path

    if not service_rates:
        return None, []
    slowest = min(service_rates.values())
    tied = [key for key, rate in service_rates.items() if math.isclose(rate, slowest, rel_tol=1e-12)]
    commands = set(level.request_path or ()) - set(link_path(level))

    def rank(key):
        kind, _, name = key.partition(":")
        if key == f"memory:{level.name}":
            return 0, key
        return (2 if kind == "link" and name in commands else 1), key

    first, *others = sorted(tied, key=rank)
    return first, others


def _binding_label(band):
    binding = band.get("binding")
    if binding and band.get("tied_with"):
        return f"{binding} (tied with {', '.join(band['tied_with'])})"
    return binding


def _stream(hw, level, direction, size, dies, tier):
    try:
        service, resource_service, parts, missing, energy_error = _priced(hw, level, direction, size)
    except (ValueError, KeyError, TypeError, ArithmeticError) as error:
        return {"error": str(error)}, {"error": str(error)}
    parallel, serialized = _scheduled_stream(service)
    seconds = parallel + sum(serialized.values())
    rate = size / seconds if seconds else None
    service_rates = {key: size / seconds for key, seconds in sorted(resource_service.items()) if seconds > 0}
    binding, tied = _binding(level, service_rates)
    bits = size * _BITS
    host = tier.get("host")
    components = []
    for part in parts:
        where = None
        if part["component"].endswith("memory"):
            where = "memory cells"
        elif part["component"].endswith("controller"):
            where = host
        components.append({**{key: part[key] for key in ("component", "resource")},
                           "pj_per_bit": None if part["pj"] is None else part["pj"] / bits,
                           **({"dissipated_on": where} if where else {})})
    total = None if any(item["pj_per_bit"] is None for item in components) else math.fsum(
        item["pj_per_bit"] for item in components)
    from noblewoods.dram_timing import request_packet_gaps

    # Request hops are timed only with a stated request packet, and a hop without a stated
    # rate adds no service time it should.
    gaps = sorted({*request_packet_gaps(level, direction == "read", direction == "write", hw.links),
                   *unrated_route_links(hw, level, direction)})
    bandwidth = {"bytes_per_s": rate, "binding": binding, **({"tied_with": tied} if tied else {}),
                 "service_bytes_per_s": service_rates,
                 "parallel_service_seconds": parallel, "serialized_service_seconds": serialized,
                 **({"missing": gaps} if gaps else {})}
    energy = {"pj_per_bit": total, "components": components, **({"missing": missing} if missing else {})}
    if energy_error:
        energy = {"pj_per_bit": None, "components": [], "error": energy_error}
    elif all(item["pj_per_bit"] == 0 for item in components):
        energy["pj_per_bit"] = None
    return bandwidth, energy


def unrated_route_links(hw, level, direction):
    """Missing rate fields of the payload hops, and on reads the request hops, that state no rate."""
    from noblewoods.mappers.base import link_path

    names = (*link_path(level), *((level.request_path or ()) if direction == "read" else ()))
    return [f"links.{name}.bandwidth" for name in dict.fromkeys(names)
            if name not in hw.meta.get("floorplan_branches", {}) and name in hw.links
            and hw.links[name].bandwidth_bytes_per_s <= 0]


def _granule(level):
    from noblewoods.dram_timing import controller_burst_bytes

    return float(level.access_granularity_bytes or controller_burst_bytes(level) or _SMALLEST_ACCESS)


def _first_beat(hw, level, direction):
    from noblewoods.backends.builtin import Fields
    from noblewoods.evaluate import with_staging
    from noblewoods.memory_completion import memory_paths, path_timing

    size = _granule(level)
    try:
        access = with_staging(hw, {level.name: {"probe": _probe_traffic(direction, size)}})
        paths = [path for path in memory_paths(hw, access, Fields()) if path.tier == level.name]
    except (ValueError, KeyError, TypeError, ArithmeticError) as error:
        return {"error": str(error)}
    if not paths:
        return {"error": "no completion path"}
    if level.latency_ns is None and not level.dram_timing:
        return {"bytes": size, "first_beat_ns": None, "last_beat_ns": None,
                "note": f"memory.{level.name}.latency_ns is not stated; the path has only its beat service"}
    path = paths[0]
    first, last, _, trace = path_timing(path, details=True)
    return {"bytes": size, "first_beat_ns": first * 1e9, "last_beat_ns": last * 1e9,
            "stages": [{"component": row["component"], "first_beat_ns": row["first_beat_s"] * 1e9}
                       for row in trace],
            **({"missing": sorted(path.missing)} if path.missing else {})}


def _provenance(evidence, level):
    prefix = f"memory.{level.name}."
    out = {}
    for path, entry in sorted(evidence.items()):
        if not path.startswith(prefix):
            continue
        out[path[len(prefix):]] = {key: item for key, item in entry.items() if key != "value" and item not in (None, "")}
    return out


def _derivation(level, cls):
    tech = (level.technology or "").lower()
    capacity = ["fields"]
    energy = ["energy"]
    latency = ["completion"]
    bandwidth = ["transfer"]
    if "openram backend" in level.source:
        capacity.append("openram")
        energy.append("openram")
    if level.kind == "cache":
        capacity.append("cache")
        energy += ["cache", "cache_traffic"]
        latency.append("cache")
    if level.dram_timing:
        bandwidth.append("dram_timing")
    if level.controller_pipeline:
        energy.append("controller")
        latency.append("memory_interface")
    if not tech.startswith("sram") and not level.dram_timing:
        bandwidth.append("stream_efficiency")
    return {"capacity": capacity, "bandwidth": bandwidth, "energy": energy, "latency": latency}


ESTIMATE_MARK = "\u2020"


def _estimate_inputs(component, resource, tier, direction):
    """Preset input fields that price one energy component.

    Clock-handoff and placed-wire energies come from the repository's circuit
    and wire references, not from preset inputs, so they have none."""
    if component == "memory":
        return (f"memory.{resource}.energy_pj_per_bit",
                *((f"memory.{resource}.write_energy_pj_per_bit",) if direction == "write" else ()))
    if component == "link":
        return (f"links.{resource}.energy_pj_per_bit",)
    if component == "request":
        # The request energy is the link coefficient times the stated packet size.
        # A staging request belongs to a staging tier the row does not name.
        return (f"links.{resource}.energy_pj_per_bit", *(
            f"memory.{tier}.controller_pipeline.{field}"
            for field in ("request_bytes", "host_request_bytes", "column_burst_bytes") if tier))
    if component == "controller":
        return tuple(f"memory.{resource}.controller_pipeline.{field}"
                     for field in ("activity_pj_per_burst", "standby_w"))
    return ()


def _label_estimates(row, evidence):
    """Mark energy components priced by an engineering-estimate memory, link, request or controller input.

    A component an estimate prices at zero stays listed and marks the energy: the zero is an
    estimate, not a stated value. Other zero components are dropped."""
    from noblewoods.rate_evidence import is_estimate

    for direction in ("read", "write"):
        energy = row["energy"][direction]
        if "components" not in energy:
            continue
        for item in energy["components"]:
            component = item["component"].removeprefix("staging ")
            tier = None if component != item["component"] else row["tier"]
            if any(is_estimate(evidence.get(field))
                   for field in _estimate_inputs(component, item["resource"], tier, direction)):
                item["evidence"] = "engineering estimate"
                energy["estimated"] = True
        energy["components"] = [item for item in energy["components"]
                                if item["pj_per_bit"] != 0 or item.get("evidence")]


def _rate_cell(band):
    """A stream rate, marked when an input of its route is not stated."""
    return _rate(band.get("bytes_per_s")) + ("\u2021" if band.get("missing") else "")


def _energy_cell(energy):
    value = energy.get("pj_per_bit")
    return _num(value) + (ESTIMATE_MARK if value is not None and energy.get("estimated") else "")


def _tier_row(hw, level, index, tier, dies, evidence, probe_bytes):
    from noblewoods.mappers.base import level_bandwidth, level_capacity

    from noblewoods.unpublished import unavailable

    cls = _tier_class(hw, level, index)
    capacity = level_capacity(hw, level)
    bandwidth_path = f"memory.{level.name}.bandwidth_bytes_per_s"
    installed = None if bandwidth_path in unavailable(hw) else level_bandwidth(hw, level)
    size = float(min(probe_bytes, max(_granule(level), capacity or probe_bytes)))
    read_bw, read_energy = _stream(hw, level, "read", size, dies, tier)
    write_bw, write_energy = _stream(hw, level, "write", size, dies, tier)
    timing = tier.get("dram_timing") or {}
    if timing.get("binding") and isinstance(read_bw, dict) and "error" not in read_bw:
        read_bw["device_binding"] = timing["binding"]
        read_bw["device_rated_fraction"] = timing.get("fraction_of_rated")
    row = {
        "tier": level.name,
        "class": cls,
        "kind": level.kind,
        "technology": tier.get("technology") or level.technology,
        "placement": _placement(level, tier, dies, cls),
        "scope": level.scope,
        "capacity_bytes": capacity,
        **({"per_instance": {"capacity_bytes": level.capacity_bytes,
                             "bandwidth_bytes_per_s": level.bandwidth_bytes_per_s}}
           if level.scope != "per_chip" else {}),
        "bandwidth": {"installed_bytes_per_s": installed,
                      **({"unpublished": bandwidth_path} if installed is None and bandwidth_path in unavailable(hw)
                         else {}),
                      "read": read_bw, "write": write_bw, "probe_bytes": size},
        "energy": {"device_read_pj_per_bit": level.energy_pj_per_bit,
                   "device_write_pj_per_bit": (level.write_energy_pj_per_bit
                                               if level.write_energy_pj_per_bit is not None
                                               else level.energy_pj_per_bit),
                   "io_included": level.io_included,
                   "read": read_energy, "write": write_energy},
        "latency": {"device_read_ns": level.latency_ns, "device_write_ns": level.write_latency_ns,
                    "read": _first_beat(hw, level, "read"), "write": _first_beat(hw, level, "write")},
        "area_mm2": level.area_mm2,
        "leakage_w": level.leakage_w,
        "staged_through": list(level.staged_through or ()),
        **({"staging_directions": {stage: list(directions) for stage, directions in level.staging_directions.items()}}
           if level.staging_directions else {}),
        **({"staging_access": level.staging_access} if level.staging_access != "fill_and_read" else {}),
        "links": list(_links(level)),
        "provenance": _provenance(evidence, level),
        "derivation": _derivation(level, cls),
    }
    _label_estimates(row, evidence)
    if level.kind == "cache" and level.cache_array:
        geometry = level.cache_array["geometry"]
        line_bits = geometry["line_bytes"] * _BITS
        lookup = level.cache_array["lookup_pj"] / line_bits
        for direction in ("read", "write"):
            energy = row["energy"][direction]
            if energy.get("pj_per_bit") is not None:
                energy["components"].append({"component": "tag lookup", "resource": level.name,
                                             "pj_per_bit": lookup, "basis": "one lookup per line visit (hit)"})
                energy["pj_per_bit"] += lookup
        row["cache"] = {"line_bytes": geometry["line_bytes"], "ways": geometry["ways"],
                        "next_tier": geometry["next_tier"], "basis": "hit path; misses are charged at next_tier"}
    return row


def _links(level):
    link = level.link
    if link is None:
        return ()
    return (link,) if isinstance(link, str) else tuple(link)


def _register_rows(hw, unit, dies):
    from noblewoods.ir import FORMAT_BITS
    from noblewoods.mappers.base import weight_load_writes

    if unit.kind != "systolic" or unit.dataflow not in ("weight_stationary", "input_stationary"):
        return []
    energies = unit.stationary_write_energy_pj or unit.weight_load_pj_per_pe
    if not energies or len(unit.shape or ()) < 2 or not unit.freq_ghz:
        return []
    rows, cols = int(unit.shape[0]), int(unit.shape[1])
    writes, mode = weight_load_writes(unit)
    writes_per_value = writes // (rows * cols)
    load_cycles = math.ceil(rows / (unit.weight_load_rows_per_cycle or 1))
    logic = [name for name, die in dies.items() if die.get("role") == "logic"]
    host = logic[0] if len(logic) == 1 else (next(iter(dies)) if len(dies) == 1 else None)
    out = []
    for fmt, pj in sorted(energies.items()):
        if fmt not in FORMAT_BITS:
            # No workload format stages this datapath (e.g. TF32), so it has no register traffic.
            continue
        lanes = rows * cols * unit.macs_per_pe_per_cycle.get(fmt, 1.0)
        bits = FORMAT_BITS[fmt]
        tile_bytes = lanes * bits / _BITS
        write_rate = unit.count * tile_bytes * unit.freq_ghz * 1e9 / load_cycles
        field = "stationary_write_energy_pj" if unit.stationary_write_energy_pj else "weight_load_pj_per_pe"
        out.append({
            "tier": f"{unit.name} stationary registers ({fmt})",
            "class": "registers",
            "kind": "register",
            "technology": "flip-flop",
            "placement": {"cells_on": host or "compute die", "host_die": host, "location": "on_die",
                          "attachment": "inside the processing elements", "instances": unit.count},
            "scope": "per rank",
            "capacity_bytes": unit.count * tile_bytes,
            "bandwidth": {"installed_bytes_per_s": write_rate,
                          "write": {"bytes_per_s": write_rate, "binding": f"compute.{unit.name}.weight_load_rows_per_cycle"},
                          "read": {"bytes_per_s": None, "binding": "read by the MAC every cycle"}},
            "energy": {"device_write_pj_per_bit": pj * writes_per_value / bits,
                       "write": {"pj_per_bit": pj * writes_per_value / bits,
                                 "components": [{"component": f"register write ({mode})",
                                                 "resource": unit.name,
                                                 "pj_per_bit": pj * writes_per_value / bits}]},
                       "read": {"pj_per_bit": None,
                                "note": f"inside compute.{unit.name}.energy_pj_per_mac.{fmt} (routed PE)"}},
            "latency": {"tile_load_ns": load_cycles / unit.freq_ghz,
                        "read": {"note": "operand register feeds the MAC in the same cycle"}},
            "provenance": {
                "capacity": {"kind": "derived", "inputs": [f"compute.{unit.name}.{item}" for item in (
                    "count", "shape", f"macs_per_pe_per_cycle.{fmt}")]},
                "write_energy": {"kind": "characterized", "field": f"compute.{unit.name}.{field}.{fmt}",
                                 "source": unit.assumptions.get(field, unit.source)},
                "write_rate": {"kind": "derived", "inputs": [f"compute.{unit.name}.{item}" for item in (
                    "count", "shape", "weight_load_rows_per_cycle", "freq_ghz")],
                    **({"reason": unit.assumptions["weight_load_rows_per_cycle"]}
                       if "weight_load_rows_per_cycle" in unit.assumptions else {})},
            },
            "derivation": {"capacity": ["registers"], "energy": ["registers"],
                           "bandwidth": ["registers"], "latency": ["registers"]},
        })
    return out


# ------------------------------------------------------------------------------------------
# Occupancy from an evaluation
# ------------------------------------------------------------------------------------------

def _attach_occupancy(config, data, tables, pools):
    from noblewoods.design import evaluate_config

    result = evaluate_config(config)
    if result.get("kind") == "serving_graph":
        for table in tables:
            table["occupancy"] = {"status": "not reported",
                                  "reason": "serving graphs place stage homes with pool_residency; "
                                            "use the serving result's per-pool records",
                                  "derivation": ["pool_residency"]}
        return
    results = result["results"]
    placement = data.get("placement") or {}
    derivation = ["residency"] + (["kv_extent"] if "kv_pages" in placement else [])
    resident = results.get("residency_by_level", {})
    reserved = results.get("reservations_by_level", {})
    for table in tables:
        table["occupancy"] = {"phase": results.get("phase"), "batch": results.get("batch"),
                              "seq_len": results.get("seq_len"), "derivation": derivation}
        for row in table["tiers"]:
            if row["tier"] in resident:
                row["occupancy"] = {"resident_bytes": resident[row["tier"]],
                                    **reserved.get(row["tier"], {})}


# ------------------------------------------------------------------------------------------
# Console
# ------------------------------------------------------------------------------------------

def _bytes(value):
    if value is None:
        return "-"
    for unit, scale in (("PiB", 2 ** 50), ("TiB", 2 ** 40), ("GiB", 2 ** 30), ("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if value >= scale:
            return f"{value / scale:.4g} {unit}"
    return f"{value:.4g} B"


def _rate(value):
    return "-" if value is None else f"{value / 1e9:.5g}"


def _num(value, digits=4):
    return "-" if value is None else f"{value:.{digits}g}"


def _short(text, width=150):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 3] + "..."


def format_table(table: Mapping[str, Any]) -> List[str]:
    """Console lines for one table; every number is read from the JSON record."""
    scope = table["scope"].replace("per rank", "per chip")
    lines = [f"Memory hierarchy  {table['configuration']}  (hardware {table['hardware']}, "
             f"{table['chips']} chip(s); {scope})"]
    header = (f"  {'Tier':<32} {'Class':<18} {'Capacity':>11} {'Inst GB/s':>10} {'Read GB/s':>10} "
              f"{'Write GB/s':>10} {'Rd pJ/b':>8} {'Wr pJ/b':>8} {'Dev ns':>7} {'Use ns':>7}  Cells on")
    lines.append(header)
    for row in table["tiers"]:
        band, energy, latency = row["bandwidth"], row["energy"], row["latency"]
        read = latency.get("read", {})
        use = read.get("first_beat_ns")
        mark = "*" if read.get("missing") else ""
        cells = row["placement"]
        where = cells.get("cells_on") or "-"
        if cells.get("attachment") and row["class"] != "registers":
            where += f" via {cells['attachment']}"
        lines.append(
            f"  {row['tier']:<32} {row['class']:<18} {_bytes(row['capacity_bytes']):>11} "
            f"{_rate(band.get('installed_bytes_per_s')):>10} {_rate_cell(band['read']):>10} "
            f"{_rate_cell(band['write']):>10} {_energy_cell(energy['read']):>8} "
            f"{_energy_cell(energy['write']):>8} {_num(latency.get('device_read_ns')):>7} "
            f"{(_num(use) + mark):>7}  {where}")
    lines.append("  Read/Write GB/s: unloaded stream rate at the binding resource. pJ/b: device + controller + "
                 "request + path links (+ staging, handoffs, placed wires) per payload bit. Use ns: first beat of "
                 "one granule at compute (* = path lacks a stage). \u2020 = a memory, link, request or controller "
                 "input is an engineering estimate, including one estimated at zero (handoff and placed-wire "
                 "energies come from circuit references). "
                 "\u2021 = the rate's route lacks a stated input (rate lacks ...), so it is an upper bound.")
    for row in table["tiers"]:
        lines.append(f"  {row['tier']}")
        for direction in ("read", "write"):
            band = row["bandwidth"][direction]
            energy = row["energy"][direction]
            if "error" in band:
                lines.append(f"    {direction}: unavailable ({band['error']})")
                continue
            parts = ", ".join(f"{item['component']} {item['resource']} {_num(item['pj_per_bit'])}"
                              f"{' [engineering estimate]' if item.get('evidence') else ''}"
                              for item in energy.get("components", ()))
            binding = _binding_label(band)
            text = f"    {direction}: binding {binding}" if binding else f"    {direction}:"
            if band.get("device_binding"):
                text += f" ({band['device_binding']}, {_num(band['device_rated_fraction'])} of rated)"
            if parts:
                text += f"; pJ/bit {parts}"
            elif energy.get("note"):
                text += f"; {energy['note']}"
            if energy.get("missing"):
                text += f"; missing {', '.join(energy['missing'])}"
            if band.get("missing"):
                text += f"; rate lacks {', '.join(band['missing'])}"
            lines.append(text)
        read = row["latency"].get("read", {})
        if read.get("missing"):
            lines.append(f"    load-to-use path lacks: {', '.join(read['missing'])}")
        if "tile_load_ns" in row["latency"]:
            lines.append(f"    tile load {_num(row['latency']['tile_load_ns'])} ns")
        if "occupancy" in row:
            occupied = row["occupancy"]
            lines.append(f"    resident {_bytes(occupied['resident_bytes'])}, staging "
                         f"{_bytes(occupied.get('staging_bytes'))}, scratch {_bytes(occupied.get('scratch_bytes'))}")
        provenance = row["provenance"]
        for field in ("capacity_bytes", "bandwidth_bytes_per_s", "energy_pj_per_bit", "latency_ns",
                      "capacity", "write_energy", "write_rate"):
            entry = provenance.get(field)
            if not entry:
                continue
            basis = entry.get("source") or entry.get("reason") or entry.get("basis") or entry.get("scope") or ""
            inputs = entry.get("inputs")
            detail = _short(basis) + (f" | inputs {', '.join(inputs)}" if inputs else "")
            lines.append(f"    {field} [{entry['kind']}] {detail}".rstrip())
        derivation = row["derivation"]
        keys = dict.fromkeys(item for group in derivation.values() for item in group)
        lines.append(f"    derived by: {'; '.join(MODULES[key] for key in keys)}")
    if table.get("absent_classes"):
        lines.append(f"  Not in this configuration: {', '.join(table['absent_classes'])}")
    if table.get("occupancy"):
        occupancy = table["occupancy"]
        if occupancy.get("status"):
            lines.append(f"  Occupancy {occupancy['status']}: {occupancy['reason']}")
        else:
            lines.append(f"  Occupancy from {occupancy['phase']} batch {occupancy['batch']} context "
                         f"{occupancy['seq_len']}: {'; '.join(MODULES[key] for key in occupancy['derivation'])}")
    return lines


def format_markdown(tables: Iterable[Mapping[str, Any]]) -> str:
    out = ["# Memory hierarchy per configuration", "",
           "Generated by `python -m noblewoods.derivations.memory_table` from the evaluator's resolved hardware. "
           "Each tier's provenance and derivation modules are in `data/derivations/memory_tables.json`. "
           "Bandwidth is the unloaded stream rate at the binding resource; energy per payload bit includes the "
           "device, controller, request packets and path links at their characterized activity; load-to-use is "
           "the first beat of one access granule at the compute endpoint (* marks a path that lacks a stage; "
           "\u2020 marks an energy with an engineering-estimate memory, link, request or controller input, including "
           "one estimated at zero; clock-handoff "
           "and placed-wire energies come from the repository's circuit references and carry no such mark). "
           "\u2021 marks a read or write rate whose route lacks a stated input, listed under the rate's `missing` "
           "in the JSON; the rate is then an upper bound. "
           "The method is in [docs/backends/MEMORY_TABLES.md](../backends/MEMORY_TABLES.md).", ""]
    for table in tables:
        out += [f"## {table['configuration']}", "",
                f"Hardware `{table['hardware']}`, {table['chips']} chip(s), {table['scope']}.", "",
                "| Tier | Class | Cells on | Capacity | Installed GB/s | Read GB/s | Write GB/s | Read binding | "
                "Read pJ/bit | Write pJ/bit | Device ns | Load-to-use ns |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
        for row in table["tiers"]:
            band, energy, latency = row["bandwidth"], row["energy"], row["latency"]
            read = latency.get("read", {})
            cells = row["placement"]
            where = cells.get("cells_on") or "-"
            if cells.get("attachment") and row["class"] != "registers":
                where += f" via {cells['attachment']}"
            out.append(
                f"| {row['tier']} | {row['class']} | {where} | {_bytes(row['capacity_bytes'])} | "
                f"{_rate(band.get('installed_bytes_per_s'))} | {_rate_cell(band['read'])} | "
                f"{_rate_cell(band['write'])} | {_binding_label(band['read']) or '-'} | "
                f"{_energy_cell(energy['read'])} | "
                f"{_energy_cell(energy['write'])} | {_num(latency.get('device_read_ns'))} | "
                f"{_num(read.get('first_beat_ns'))}{'*' if read.get('missing') else ''} |")
        out += [f"- {line}" for line in findings(table)]
        if table.get("absent_classes"):
            out += [f"- Not in this configuration: {', '.join(table['absent_classes'])}."]
        out.append("")
    return "\n".join(out)


def findings(table: Mapping[str, Any], *, below: float = 0.5) -> List[str]:
    """Plain statements computed from one table: where delivered rate falls short of the installed rate."""
    lines = []
    for row in table["tiers"]:
        installed = row["bandwidth"].get("installed_bytes_per_s")
        read = row["bandwidth"].get("read", {})
        rate, binding = read.get("bytes_per_s"), _binding_label(read)
        if installed and rate and rate < below * installed:
            device = f" (device: {read['device_binding']})" if read.get("device_binding") else ""
            lines.append(f"{row['tier']}: an unloaded read stream reaches {rate / installed:.1%} of the installed "
                         f"{installed / 1e9:.5g} GB/s; {binding} binds{device}.")
    return lines


# ------------------------------------------------------------------------------------------
# Reference runs
# ------------------------------------------------------------------------------------------

def reference_configs() -> List[str]:
    from noblewoods.design import _rate_paths, system_paths

    return [*system_paths(), *_rate_paths()]


def example_configs() -> List[str]:
    root = REPO / "examples" / "design"
    return [str(path.relative_to(REPO)) for path in sorted(root.glob("*.yaml"))
            if not path.name.startswith("_")]


def _jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def shared_sources(tables):
    """Replace repeated provenance text with keys into one ``sources`` table."""
    texts = {}

    def key(text):
        return texts.setdefault(text, f"S{len(texts) + 1}")

    out = []
    for table in tables:
        rows = []
        for row in table["tiers"]:
            provenance = {field: {name: ({"ref": key(value)} if name in _TEXT_FIELDS and isinstance(value, str)
                                         else value) for name, value in entry.items()}
                          for field, entry in row["provenance"].items()}
            rows.append({**row, "provenance": provenance})
        out.append({**table, "tiers": rows})
    return out, {ref: text for text, ref in texts.items()}


def generate(configs: Iterable[str], *, occupancy=False, probe_bytes=PROBE_BYTES):
    tables, failures = [], {}
    for config in configs:
        try:
            tables += config_tables(config, label=config, probe_bytes=probe_bytes, occupancy=occupancy)
        except (ValueError, KeyError, TypeError, OSError) as error:
            failures[config] = f"{type(error).__name__}: {error}"
    tables, sources = shared_sources(_jsonable(tables))
    return {"tables": tables, "sources": sources, "failures": failures, "modules": MODULES,
            "command": "python -m noblewoods.derivations.memory_table --write"}


def _with_sources(result):
    sources = result["sources"]
    restored = []
    for table in result["tables"]:
        rows = [{**row, "provenance": {field: {name: sources[value["ref"]] if isinstance(value, dict) and "ref" in value
                                               else value for name, value in entry.items()}
                                       for field, entry in row["provenance"].items()}} for row in table["tiers"]]
        restored.append({**table, "tiers": rows})
    return restored


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m noblewoods.derivations.memory_table", description=__doc__.split("\n")[0])
    parser.add_argument("configs", nargs="*", help="design YAML paths or catalog system names")
    parser.add_argument("--references", action="store_true", help="every catalog system and rate preset")
    parser.add_argument("--examples", action="store_true", help="every example design")
    parser.add_argument("--occupancy", action="store_true", help="also evaluate and show resident bytes per tier")
    parser.add_argument("--probe-bytes", type=float, default=PROBE_BYTES)
    parser.add_argument("--json-out", help="write the tables as JSON")
    parser.add_argument("--markdown-out", help="write the tables as Markdown")
    parser.add_argument("--quiet", action="store_true", help="skip the console tables")
    parser.add_argument("--write", action="store_true",
                        help="regenerate the committed reference tables (all references and examples) "
                             "into data/derivations/memory_tables.json and docs/derivations/memory_tables.md")
    args = parser.parse_args(argv)
    configs = list(args.configs)
    if args.write:
        args.references = args.examples = args.quiet = True
        args.json_out, args.markdown_out = args.json_out or str(JSON_PATH), args.markdown_out or str(MARKDOWN_PATH)
    if args.references:
        configs += reference_configs()
    if args.examples:
        configs += example_configs()
    if not configs:
        parser.error("give a configuration, --references or --examples")
    result = generate(configs, occupancy=args.occupancy, probe_bytes=args.probe_bytes)
    if not args.quiet:
        for table in _with_sources(result):
            print("\n".join(format_table(table)))
            print()
    for config, error in result["failures"].items():
        print(f"{config}: not tabulated ({error})")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=None, sort_keys=True, separators=(",", ":")) + "\n",
                                       encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(format_markdown(result["tables"]), encoding="utf-8")
    return 0 if not result["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
