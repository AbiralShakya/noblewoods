"""Slot attribution for placed bank buses."""

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from math import ceil, isclose

from noblewoods.dram_timing import (
    addressed_extents, addressed_units, column_host_request_bytes, configured_pseudochannels, controller_burst_bytes,
    host_request_links, interleaved_access, interleaved_group, logical_access_bytes, request_transfer_links,
    untimed_request_bytes,
)
from noblewoods.mappers.base import EvaluationError, link_path
from noblewoods.marginal_trace import tracing
from noblewoods.spec import LinkModel

_NS = 1e-9
_BYTE_REL_TOL = 1e-9
_SOURCE_PAYLOAD_CACHE_SIZE = 4096


@lru_cache
def _branch_model(name, kind, count, rate, wires, delay, clock, activity, fixed, switching, energy, unknown):
    return LinkModel(name=name, kind=kind, lanes=count, lane_rate_gbps=rate, wires_per_bit=wires,
                     latency_ns=delay, transfer_clock_ghz=clock, shared_directions=True,
                     activity=activity, fixed_pj_per_bit=fixed, switching_pj_per_toggle=switching,
                     energy_pj_per_bit=energy, timing_unknown=unknown)


def bank_specific(hw):
    plan = hw.meta.get("fabric", {}).get("floorplan")
    if not plan:
        return False
    return plan["bank_specific_completion"]


def physical_link(hw, name, slot):
    if slot is None:
        return hw.links[name]
    rows = hw.meta.get("floorplan_branches", {}).get(name)
    if rows is None:
        return hw.links[name]
    row = bank_branch(rows, slot)
    model = row.get("link_model")
    if model is None:
        return None
    return _branch_model(name, model["kind"], model["lanes"], model["lane_rate_gbps"], model["wires_per_bit"],
                         model["latency_ns"], hw.links[name].transfer_clock_ghz, model["activity"],
                         model.get("fixed_pj_per_bit"), model.get("switching_pj_per_toggle"), model["energy_pj_per_bit"],
                         tuple(model.get("timing_unknown", ())))


def bank_branch(rows, slot):
    # A carrier-side source trunk is common to every consuming bank. A carrier
    # SRAM region serves all banks assigned to that region through the same gap.
    return rows[slot % len(rows)]


@lru_cache(maxsize=_SOURCE_PAYLOAD_CACHE_SIZE)
def _group_payload(read, write, gathers, stripe, channels, start, stop):
    return sum(interleaved_group(read, write, gathers, stripe, channels, start, stop))


@lru_cache(maxsize=_SOURCE_PAYLOAD_CACHE_SIZE)
def _group_commands(read, write, gathers, stripe, channels, start, stop, burst):
    # Each aligned column burst needs one host command. Each independent
    # gather row rounds its own tail, while preserving the channel rotor.
    padded = []
    for row, size in gathers:
        complete, tail = divmod(size, row)
        aligned_row = ceil(row / burst)
        padded.append((aligned_row, complete * aligned_row + ceil(tail / burst)))
    return _group_payload(ceil(read / burst), ceil(write / burst), tuple(padded),
                          stripe / burst, channels, start, stop)


def source_volumes(level, traffic, direction, rows):
    """Useful directional bytes on active channel groups for one bank's causal path."""
    record = level.dram_timing
    channels = configured_pseudochannels(record)
    stripe = level.channel_interleave_bytes
    totals = defaultdict(float)
    for access in traffic:
        if getattr(access, "dram_extents", ()):
            extents = addressed_extents(access)
            for source in rows:
                start, stop = source["pseudochannel_slots"]
                totals[start, stop] += sum(part.read_bytes if direction == "read" else part.write_bytes
                                           for part in extents if start <= part.pc < stop)
            continue
        if direction == "read":
            read, gathers = interleaved_access(level, access)
            write = 0.0
        else:
            read, gathers, write = 0.0, (), access.write_bytes
        for source in rows:
            start, stop = source["pseudochannel_slots"]
            lines = tuple((span, reads if direction == "read" else 0, writes if direction == "write" else 0)
                          for span, reads, writes in access.independent_lines)
            totals[start, stop] += _payload_with_lines(read, write, gathers, lines, stripe, channels, start, stop)
    return totals


@dataclass(frozen=True)
class Payload:
    read_bytes: float = field(default_factory=float)
    write_bytes: float = field(default_factory=float)
    command_bytes: float = field(default_factory=float)
    gathers: tuple = ()
    command_flit_bytes: float = field(default_factory=float)
    carries_payload: bool = True
    dram_extents: tuple = ()
    independent_lines: tuple = ()
    staged: bool = False


def _split_lines(read, write, lines):
    return (max(0, read - sum(span * count for span, count, _ in lines)),
            max(0, write - sum(span * count for span, _, count in lines)))


def _payload_with_lines(read, write, gathers, lines, stripe, channels, start, stop, burst=None):
    read, write = _split_lines(read, write, lines)
    volume = _group_payload if burst is None else _group_commands
    geometry = (stripe, channels, start, stop) if burst is None else (stripe, channels, start, stop, burst)
    return (volume(read, write, gathers, *geometry)
            + sum((reads + writes) * volume(span, 0, (), *geometry) for span, reads, writes in lines))


def _payload(level, link, read_bytes, write_bytes, *, sram_gap, gathers=(), carries_payload=True,
             independent_lines=(), dram_extents=(), staged=False):
    command = flit = 0.0
    burst = controller_burst_bytes(level)
    request_visits = request_transfer_links(level).count(link)
    if not burst:
        visits = int(link == sram_gap) if staged else request_visits
        if visits:
            command = visits * untimed_request_bytes(level, read_bytes, independent_lines, write_bytes)
        if not staged and (host_visits := host_request_links(level).count(link)):
            command += host_visits * column_host_request_bytes(level, read_bytes, independent_lines)
    elif level.dram_timing and request_visits:
        flit = request_visits * (level.controller_pipeline or {}).get("request_bytes", float())
        if flit:
            channels = configured_pseudochannels(level.dram_timing)
            read = max(0.0, read_bytes - sum(size for _, size in gathers))
            if dram_extents:
                command = flit * _addressed_bursts(dram_extents, 0, channels, level.access_granularity_bytes)
            else:
                command = flit * _payload_with_lines(read, write_bytes, gathers, independent_lines,
                                                     level.channel_interleave_bytes, channels, 0, channels,
                                                     level.dram_timing["organization"]["burst_bytes"] if independent_lines
                                                     else level.access_granularity_bytes)
    elif burst and request_visits:
        command = request_visits * (ceil(read_bytes / burst) + ceil(write_bytes / burst)) * (
            level.controller_pipeline.get("request_bytes", float()))
    return Payload(read_bytes, write_bytes, command, gathers, flit, carries_payload,
                   independent_lines=independent_lines, dram_extents=dram_extents, staged=staged)


def _addressed_bursts(extents, start, stop, burst):
    return sum(addressed_units(part.start, part.read_bytes, burst) + addressed_units(part.start, part.write_bytes, burst)
               for part in extents if start <= part.pc < stop)


def _source_bytes(traffic, stripe, channels, start, stop, burst):
    """Partition useful bytes and command flits over one timed source's channels."""
    if traffic.dram_extents:
        size = (sum(part.bytes for part in traffic.dram_extents if start <= part.pc < stop)
                if traffic.carries_payload else 0.0)
        commands = traffic.command_flit_bytes * _addressed_bursts(traffic.dram_extents, start, stop, burst)
    else:
        read = max(0.0, traffic.read_bytes - sum(size for _, size in traffic.gathers))
        args = (read, traffic.write_bytes, traffic.gathers, traffic.independent_lines, stripe, channels, start, stop)
        size = _payload_with_lines(*args) if traffic.carries_payload else 0.0
        commands = traffic.command_flit_bytes * _payload_with_lines(*args, burst) if traffic.command_flit_bytes else 0.0
    return size, commands


_cached_source_bytes = lru_cache(maxsize=_SOURCE_PAYLOAD_CACHE_SIZE)(_source_bytes)


def link_bytes(hw, access):
    branches = hw.meta["floorplan_branches"]
    payloads = {}
    for level in hw.memory:
        if level.name not in access:
            continue
        data = link_path(level)
        paths = tuple(link for link in dict.fromkeys((*data, *(level.request_path or ()))) if link in branches)
        if not paths:
            continue
        if framed := [link for link in paths if hw.links[link].packet_header_bytes]:
            raise EvaluationError(f"hardware.links.{framed[0]}: placed branch service does not frame packets; "
                                  "a placed branch carries unframed words")
        gap = hw.meta["fabric"]["memory"][level.name].get("sram_gap")
        for tensor, traffic in access[level.name].items():
            useful = logical_access_bytes(level, traffic)
            if useful.bytes:
                extents = (addressed_extents(traffic)
                           if getattr(traffic, "dram_extents", ()) else ())
                for link in paths:
                    gathers = interleaved_access(level, traffic)[1] if level.dram_timing else ()
                    payloads.setdefault(link, {})[level.name, tensor] = _payload(
                        level, link, useful.read_bytes, useful.write_bytes, sram_gap=gap, gathers=gathers,
                        carries_payload=link in data, independent_lines=traffic.independent_lines,
                        dram_extents=extents, staged=traffic.staged)
    return payloads


def wave_runs(runs, slots):
    """Yield a wave's slot demands and its multiplicity without expanding long homogeneous runs."""
    lead = []
    for demand, repetitions in runs:
        if lead:
            consumed = min(slots - len(lead), repetitions)
            lead.extend([demand] * consumed)
            repetitions -= consumed
            if len(lead) == slots:
                yield lead, 1
                lead = []
        full, tail = divmod(repetitions, slots)
        if full:
            yield [demand] * slots, full
        if tail:
            lead = [demand] * tail
    if lead:
        yield lead, 1


def panel_payloads(hw, phases):
    return tuple(tuple((link_bytes(hw, access), repeats) for access, repeats in phase) for phase in phases)


def _port_time(row, size, latency):
    rate = row.get("bandwidth_bytes_per_s")
    return size / rate + (row["latency_ns"] * _NS if latency else 0.0) if rate and size else 0.0


def _coupling_change(name, tensor, source, energy_miller):
    """Weight each plane's coupling by the payload stripe it carries."""
    change = 0.0
    for plane in source.get("planes", (source,)):
        model = plane["link_model"]
        coupling = model.get("coupling_pj_per_toggle")
        if coupling is None or model.get("miller") is None:
            continue
        factor = energy_miller(name, tensor, model)
        if factor is not None:
            share = plane["bandwidth_bytes_per_s"] / source["bandwidth_bytes_per_s"]
            change += share * (factor - model["miller"]) * coupling
    return change


def placed_link_service(hw, access, phases, *, latency=False, energy_activity=None, energy_miller=None, wave_floor=None,
                        energy_by_endpoint=None, aggregate_tiers=(), array_slot=None, serialization=None):
    """Reconcile mapped branch traffic and balanced traffic without a panel assignment.

    A mapped wave ends at the last participating branch. Runs and phases issue in
    mapper order; even mixed full waves preserve unequal byte counts in each slot.
    Rank-level traffic is striped evenly across all installed slots. Optional
    serialization records port and supply service before propagation.
    """
    branches = hw.meta.get("floorplan_branches")
    if not branches:
        return {}, {}
    actual = link_bytes(hw, access)
    reads = defaultdict(lambda: defaultdict(float))
    writes = defaultdict(lambda: defaultdict(float))
    mapped_lines = defaultdict(lambda: defaultdict(float))
    levels = {level.name: level for level in hw.memory}
    energy = defaultdict(float)
    seconds = defaultdict(float)
    traced = tracing()
    timed_source_bytes = _source_bytes if traced else _cached_source_bytes
    # Each payload is a frozen record, and the same records are charged on every
    # branch row and wave. Within this call a record and its channel range give one
    # partition. Each entry holds its record, so an identity key is never reused.
    partitions = {}
    timed_geometry = {}

    def partition(tier, traffic, start, stop):
        geometry = timed_geometry.get(tier)
        if geometry is None:
            level = levels[tier]
            record = level.dram_timing
            geometry = timed_geometry[tier] = (level.channel_interleave_bytes, configured_pseudochannels(record),
                                               record["organization"]["burst_bytes"], level.access_granularity_bytes)
        stripe, channels, line_burst, granule = geometry
        burst = line_burst if traffic.independent_lines and not traffic.dram_extents else granule
        # Addressed extents may contain long traces. Keep them out of
        # the bounded cache used by repeated, unaddressed panels.
        compute = _source_bytes if traffic.dram_extents else timed_source_bytes
        if traced:
            return compute(traffic, stripe, channels, start, stop, burst)
        key = (id(traffic), tier, start, stop)
        known = partitions.get(key)
        if known is not None and known[0] is traffic:
            return known[1]
        value = compute(traffic, stripe, channels, start, stop, burst)
        partitions[key] = (traffic, value)
        return value

    def charge(name, row, payloads, count, fraction, flight, source_service, occupied=None):
        elapsed = 0.0
        timed_row = "sources" in row
        for source in row.get("sources", (row,)):
            model = source.get("link_model")
            volumes, payload_sizes = [], []
            for payload in payloads:
                for (tier, tensor), traffic in payload.items():
                    level = levels[tier]
                    if timed_row and level.dram_timing:
                        start, stop = source["pseudochannel_slots"]
                        size, commands = partition(tier, traffic, start, stop)
                    else:
                        # An untimed device exposes balanced interface supply but no address-to-channel map.
                        share = source["source_share"] if "sources" in row else 1.0
                        size = share * (traffic.read_bytes + traffic.write_bytes) if traffic.carries_payload else 0.0
                        commands = share * traffic.command_bytes
                    if not (size or commands):
                        continue
                    payload_sizes.append(size * fraction)
                    volumes.append((size + commands) * fraction)
                    if energy_activity and model:
                        alpha = energy_activity(name, tensor, model["activity"])
                        per_bit = model["energy_pj_per_bit"]
                        if model.get("fixed_pj_per_bit") is not None:
                            switching = model["switching_pj_per_toggle"]
                            if energy_miller:
                                switching += _coupling_change(name, tensor, source, energy_miller)
                            per_bit = model["fixed_pj_per_bit"] + alpha * switching
                        joules = count * fraction * 8 * (size * per_bit + commands * model["energy_pj_per_bit"]) * 1e-12
                        energy[name] += joules
                        if energy_by_endpoint is not None and {"host", "from", "to"} <= source.keys():
                            for endpoint in (source["from"], source["to"]):
                                energy_by_endpoint[name, source["host"], endpoint] += joules / 2
            size = sum(volumes)
            port_service = _port_time(source, size, False)
            elapsed = max(elapsed, port_service + (source["latency_ns"] * _NS
                                                   if flight and port_service else 0.0))
            if occupied is not None:
                occupied.append(port_service)
            if "source_supply_bytes_per_s" in source:
                source_service[source["from"]] += sum(payload_sizes) / source["source_supply_bytes_per_s"]
        return elapsed

    def intake(rows):
        return rows[0]["family"] == "controller" and rows[0].get("bank_slot") is not None

    logic = hw.meta["fabric"]["logic"]
    slots = logic["array_count"]
    bank_rate = max(logic["ingress"]["peak_bytes_per_s"].values()) / slots
    # A command rounded per panel can exceed a command rounded over the
    # combined tensor. Track mapped useful bytes and commands independently.
    for phase in phases:
        if not phase:
            continue
        for wave, count in wave_runs(phase, slots if array_slot is None else 1):
            completion = 0.0
            intake_seconds = defaultdict(float)
            for name, rows in branches.items():
                payloads = defaultdict(list)
                source_service = defaultdict(float)
                link_intake = 0.0
                for slot, demand in enumerate(wave, array_slot or 0):
                    values = {key: traffic for key, traffic in demand.get(name, {}).items()
                              if key[0] not in aggregate_tiers and key in actual.get(name, {})}
                    for key, traffic in values.items():
                        reads[name][key] += traffic.read_bytes * count
                        writes[name][key] += traffic.write_bytes * count
                        for span, line_reads, _ in traffic.independent_lines:
                            mapped_lines[name][key, span] += line_reads * count
                    if intake(rows):
                        seconds_per_bank = sum(t.read_bytes + t.write_bytes for t in values.values()
                                               if t.carries_payload) / bank_rate
                        link_intake = max(link_intake, seconds_per_bank)
                        intake_seconds[slot] += seconds_per_bank
                    payloads[slot % len(rows)].append(values)
                occupied = [] if serialization is not None else None
                busy = max((charge(name, rows[index], values, count, 1.0, latency, source_service, occupied)
                            for index, values in payloads.items()), default=float())
                intake_service = max(link_intake, max(source_service.values(), default=float()))
                busy = max(busy, intake_service)
                if occupied is not None:
                    serialization[name] = serialization.get(name, 0.0) + max(intake_service, *occupied, 0.0) * count
                if busy:
                    seconds[name] += busy * count
                    completion = max(completion, busy)
            if wave_floor is not None:
                wave_floor.append(max(completion, max(intake_seconds.values(), default=float())) * count)
    for name, values in actual.items():
        rows = branches[name]
        residual = {}
        for key, demand in values.items():
            used_read, used_write = reads[name][key], writes[name][key]
            for used, total in ((used_read, demand.read_bytes), (used_write, demand.write_bytes)):
                if used > total and not isclose(used, total, rel_tol=_BYTE_REL_TOL):
                    raise EvaluationError(f"{name}: panel traffic for {key} exceeds the realized transfer ledger")
            read = max(0.0, demand.read_bytes - used_read)
            write = max(0.0, demand.write_bytes - used_write)
            if read or write:
                tier, _ = key
                gap = hw.meta["fabric"]["memory"][tier].get("sram_gap")
                # A residual is an address-striped access in its own right.
                # Retain gather extents for a wholly unmapped tensor.
                gathers = demand.gathers if not used_read else ()
                if demand.dram_extents and (used_read or used_write):
                    raise EvaluationError(f"{name}: addressed traffic needs offsets in the mapped panel path")
                level = levels[tier]
                lines = demand.independent_lines
                if not controller_burst_bytes(level) and used_read and lines:
                    counts = defaultdict(float)
                    for span, line_reads, _ in lines:
                        counts[span] += line_reads
                    lines = tuple((span, max(0, line_reads - mapped_lines[name][key, span]), 0)
                                  for span, line_reads in counts.items())
                residual[key] = _payload(level, name, read, write, sram_gap=gap, gathers=gathers,
                                         carries_payload=demand.carries_payload, dram_extents=demand.dram_extents,
                                         independent_lines=lines, staged=demand.staged)
        seconds.setdefault(name, 0.0)
        if residual:
            source_service = defaultdict(float)
            busy = max(charge(name, row, [residual], 1, 1 / len(rows), False, source_service) for row in rows)
            bank_service = (sum(value.read_bytes + value.write_bytes for value in residual.values()
                                if value.carries_payload and not value.dram_extents) /
                            (bank_rate * slots) if intake(rows) else 0.0)
            service = max(busy, bank_service, max(source_service.values(), default=float()))
            seconds[name] += service
            if serialization is not None:
                serialization[name] = serialization.get(name, 0.0) + service
    return dict(seconds), dict(energy)
