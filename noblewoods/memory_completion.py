"""First and last beat constraints for physical memory paths.

Path events constrain completion alongside the existing occupied-resource times.
A path never replaces mixed-direction port service or a mapper's tile schedule.
Each stream drains at the rate the bandwidth model charges for that traffic,
including access efficiency and timed DRAM service, so a stated access latency
precedes a derated stream rather than overlapping it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from math import ceil, fsum, ulp

from noblewoods.clock_domains import COMPONENT_PREFIX, clock_side
from noblewoods.dram_timing import (
    controller_burst_bytes, controller_issue_ns, controller_port_ns, directional_stripes, is_dram_attachment,
    memory_access_directions,
)
from noblewoods.memory_interface import device_edge_ns, next_write_slot
from noblewoods.marginal_cache import active_cache, numeric, traffic_key, varies
from noblewoods.marginal_trace import accurate_total, ceil_beat, continuous_gt, labelled, maximum, minimum, tracing
from noblewoods.mappers.base import (
    EvaluationError, LevelTraffic, level_bandwidth, link_path, serial_sector_bytes, staged_sector_bytes, stages_tensor,
    transfer_times,
)
from noblewoods.range_credits import CreditPath, credit_completion, read_credits, unsupported_mixed_credits
from noblewoods.range_refresh import RefreshEntry, refresh_horizons, refresh_period
from noblewoods.spec import HardwareSpec

_NS = 1e-9
_NOMINAL_CLOCK = 1.0


@dataclass(frozen=True)
class BeatStage:
    name: str
    delay_s: float
    beat_s: float
    stream_s: float
    clock_domain: str = "fixed"
    before_payload: bool = False
    command_can_precede_payload: bool = False
    # The charged transfer resource whose data this stage moves ("memory:<tier>", "link:<name>").
    resource: str = ""
    # Part of delay_s that the charged service already prices, such as a timed
    # DRAM row activation before the first column command.
    service_overlap_s: float = float()
    edge_period_s: float = float()
    write_latency_s: float | None = None
    range_cost: str | None = None
    refresh: RefreshEntry | None = None
    pseudochannels: int = int()
    range_priced_s: float | None = None
    in_idle_slice: bool = True
    receiving_clock: tuple[str, float] | None = None
    request_controller_clock: tuple[str, float] | None = None
    native_stream_s: float | None = None
    nominal_service_s: float = float()
    entry_row_miss: float | None = None
    row_conflict_probability: float | None = None
    initial_bank_wait: bool = False
    nominal_clock_ghz: float | None = None
    basis: str | None = None
    posted_service_s: float = float()


@dataclass(frozen=True)
class MemoryPath:
    tier: str
    direction: str
    stages: tuple[BeatStage, ...]
    missing: frozenset[str]
    command: tuple[BeatStage, ...] = ()
    # The tier's derated service for all of its home traffic in both directions,
    # at the nominal clock of ``service_domain``.
    service_s: float = float()
    service_domain: str = "fixed"
    read_credits: CreditPath | None = None
    credit_cut: tuple[int, int] | None = None
    initial_bank: bool = False
    wire_bytes: float = float()
    write_slot_s: float = float()
    device_command_phase: str | None = None


def _write_slot_ns(controller):
    return controller["write_slot_cycles"] / controller["clock_ghz"] if "write_slot_cycles" in controller else float()


def _controller(hw, level, direction, missing):
    controller = level.controller_pipeline
    if controller is None:
        missing.add(f"memory.{level.name}.controller_pipeline")
        return ()
    if controller.get("qualification") == "unresolved":
        missing.add(f"memory.{level.name}.controller_physical_implementation")
    if "phase_command_ns" in controller:
        missing.add(f"memory.{level.name}.phy_endpoint_and_device_route")
    clock = controller["clock_ghz"]
    domain = clock_side(hw, f"controller:{level.name}", controller.get("clock_domain", "memory"))
    crossing = controller.get("clock_crossing")
    stages = []
    phase = {"request": "phase_command_ns", "response": "phase_return_ns", "payload": "phase_write_ns"}[direction]
    phase_ns = controller.get(phase, float())
    if direction == "response" and phase in controller:
        stages.append(BeatStage(f"{level.name} PHY read capture", 0.0, 0.0, 0.0, domain,
                                edge_period_s=_NS / clock))
    if direction == "response":
        stages.append(BeatStage(f"{level.name} controller response", controller["response_cycles"] * _NS / clock,
                                0.0, 0.0, domain, nominal_clock_ghz=clock))
    if crossing:
        towards_device = direction != "response"
        receiver = clock if towards_device else crossing["host_clock_ghz"]
        stages.append(BeatStage(f"{level.name} {direction} clock crossing",
                                crossing["receiving_cycles"] * _NS / receiver, 0.0, 0.0,
                                domain if towards_device else "logic", before_payload=direction == "request",
                                in_idle_slice=False, receiving_clock=(level.name, receiver), nominal_clock_ghz=receiver))
        if cost := hw.meta.get("range_memory_delays", {}).get(("crossing_phase", level.name, None)):
            term, cycles, _ = cost
            stages.append(BeatStage(f"{level.name} {direction} FIFO phase", cycles * _NS / receiver,
                                    0.0, 0.0, domain if towards_device else "logic",
                                    before_payload=direction == "request", range_cost=term, in_idle_slice=False))
    if direction == "request":
        stages.append(BeatStage(f"{level.name} controller request", controller["request_cycles"] * _NS / clock,
                                0.0, 0.0, domain, before_payload=True,
                                request_controller_clock=(level.name, clock), nominal_clock_ghz=clock,
                                edge_period_s=_NS / clock if "phase_return_ns" in controller else float()))
        if phase_ns:
            stages.append(BeatStage(f"{level.name} PHY command framing", phase_ns * _NS,
                                    0.0, 0.0, domain, before_payload=True))
    elif direction == "payload" and phase_ns:
        stages.append(BeatStage(f"{level.name} PHY write launch", phase_ns * _NS, 0.0, 0.0, domain))
    if cost := hw.meta.get("range_memory_delays", {}).get(("controller_stage", level.name, direction)):
        term, cycles, _ = cost
        stages.append(BeatStage(f"{level.name} {direction} additional controller service", cycles * _NS / clock,
                                0.0, 0.0, domain, before_payload=direction == "request", range_cost=term))
    return tuple(stages)


def _parallel_route(hw, name, slot, beat, volume, label, before_payload, source_payload, missing, *,
                    balanced_sources=False):
    from noblewoods.floorplan_traffic import bank_branch

    rows = hw.meta.get("floorplan_branches", {}).get(name)
    if not rows or (slot is not None and "sources" not in bank_branch(rows, slot)):
        return None
    branches = rows if slot is None else (bank_branch(rows, slot),)
    active = []
    clock = hw.links[name].transfer_clock_ghz
    for branch in branches:
        for source in branch.get("sources", (branch,)):
            if source_payload is not None and "pseudochannel_slots" in source:
                useful = source_payload.get(tuple(source["pseudochannel_slots"]), 0.0)
            elif balanced_sources and "sources" in branch:
                useful = volume * source["source_share"]
            else:
                useful = volume
            if not useful:
                continue
            missing.update(f"links.{name}.{stage}" for stage in source.get("link_model", {}).get("timing_unknown", ()))
            useful = volume if label == "request" else useful / len(branches)
            delay = source["latency_ns"] * _NS
            rate = source.get("bandwidth_bytes_per_s")
            first = min(beat, useful) / rate if rate else 0.0
            if clock and first:
                period = _NS / clock
                cycles = first / period
                first = max(first, ceil(cycles - ulp(cycles)) * period - delay)
            active.append((delay, first, useful / rate if rate else 0.0))
    if not any(delay or first for delay, first, _ in active):
        return ()
    delay = max(row[0] for row in active)
    first = max(d + b for d, b, _ in active) - delay
    stream = max(d + s for d, _, s in active) - delay
    return (BeatStage(f"{label} {name}", delay, 0.0, 0.0, before_payload=before_payload),
            BeatStage(f"{label} {name} data", 0.0, first, stream, clock_side(hw, f"link:{name}", "memory"),
                      before_payload=before_payload,
                      resource=f"link:{name}"))


def _route(hw, names, *, beat, payload, label, missing, before_payload=False, shared_dq=None, bank_slot=None,
           omit_placed_branches=False, source_payload=None, balanced_sources=False):
    from noblewoods.floorplan_traffic import bank_specific, physical_link

    out = []
    costs = hw.meta.get("range_memory_delays", {})
    for name, volume in zip(names, payload):
        if omit_placed_branches and name in hw.meta.get("floorplan_branches", {}):
            continue
        stages = None
        if source_payload is not None or balanced_sources or (bank_slot is None and bank_specific(hw)):
            stages = _parallel_route(hw, name, bank_slot, beat, volume, label, before_payload, source_payload, missing,
                                     balanced_sources=balanced_sources)
        if stages is not None:
            out.extend(stages)
            link = hw.links[name]
        else:
            if bank_slot is None:
                link = hw.links[name]
            else:
                link = physical_link(hw, name, bank_slot)
                if link is None:
                    continue
            missing.update(f"links.{name}.{stage}" for stage in link.timing_unknown)
            directional = {"request": link.request_latency_ns, "write": link.write_latency_ns}
            delay_ns = directional.get(label)
            if delay_ns is None:
                delay_ns = link.latency_ns
            if delay_ns is None:
                missing.add(f"links.{name}.latency_ns")
            rate = link.bandwidth_bytes_per_s
            if rate is None or rate <= 0:
                missing.add(f"links.{name}.bandwidth")
            # Propagation and endpoint latency are fixed by the characterized route.
            if link.router_pipeline:
                clock = link.router_pipeline["clock_ghz"]
                cycles = link.router_pipeline["cycles"]
                out.append(BeatStage(f"{label} {name} router", cycles * _NS / clock, 0.0, 0.0,
                                     clock_side(hw, f"router:{name}", "memory"), before_payload=before_payload))
            if delay_ns is not None:
                out.append(BeatStage(f"{label} {name}", delay_ns * _NS, 0.0, 0.0,
                                     before_payload=before_payload))
            if rate and rate > 0 and volume and name != shared_dq:
                first_beat = min(beat, volume) / rate
                if link.transfer_clock_ghz and first_beat:
                    period = _NS / link.transfer_clock_ghz
                    cycles = first_beat * link.transfer_stripes / period
                    # Traversal can be inside the launch-to-capture period. Only
                    # the first addressed word uses a single stripe.
                    clocked = ceil_beat(cycles) * period
                    first_beat = maximum(first_beat, clocked - (delay_ns or 0.0) * _NS)
                out.append(BeatStage(f"{label} {name} data", 0.0, first_beat,
                                     volume / rate, clock_side(hw, f"link:{name}", "memory"),
                                     before_payload=before_payload, resource=f"link:{name}"))
        direction = "read" if label == "return" else label
        if cost := costs.get(("link_router", name, direction)):
            term, cycles, _ = cost
            clock = link.router_pipeline["clock_ghz"]
            out.append(BeatStage(f"{label} {name} additional router service", cycles * _NS / clock, 0.0, 0.0,
                                 clock_side(hw, f"router:{name}", "memory"), before_payload=before_payload, range_cost=term))
        if cost := costs.get(("link_delay", name, direction)):
            term, ns, _ = cost
            out.append(BeatStage(f"{label} {name} additional completion", ns * _NS, 0.0, 0.0,
                                 before_payload=before_payload, range_cost=term))
    return out


def _port_cost(hw, level, direction, device):
    kind = "device_first_beat" if level.dram_timing else "memory_port"
    cost = hw.meta.get("range_memory_delays", {}).get((kind, level.name, direction))
    if not cost:
        return ()
    term, ns, replacing = cost
    old = (level.latency_ns if direction == "read" else level.write_latency_ns) or 0.0
    if replacing:
        # The source's first-beat value includes the first data beat.
        ns = max(0.0, ns - (device.delay_s + device.beat_s) / _NS + old)
    domain = "logic" if level.scope == "per_unit" else "memory"
    return (BeatStage(f"{level.name} {direction} additional port completion", ns * _NS, 0.0, 0.0,
                      domain, range_cost=term),)


def _device(level, hw, direction, volume, beat, missing, *, attachment=None, traffic=()):
    name = f"memory.{level.name}"
    domain = clock_side(hw, f"memory:{level.name}", "logic" if level.scope == "per_unit" else "memory")
    record = level.dram_timing
    if record:
        if record.get("device_array_timing_proxy") or record.get("device_array_timing_budget"):
            missing.add(f"{name}.device_array_timing")
        organization, times = record["organization"], record["timings_ns"]
        read = direction == "read"
        row_state = level.initial_row_state
        if row_state is None:
            missing.add(f"{name}.initial_row_state")
        pipe = level.controller_pipeline or {}
        phase_clock = record["clock_ns"] if "phase_return_ns" in pipe else float()
        slot_ns = _write_slot_ns(pipe) if pipe.get("column_issue_cycles") else phase_clock

        def row_interval(field):
            delay = times[field]
            return device_edge_ns(delay, slot_ns) if slot_ns else delay

        command_ns = times["tCL" if read else "tCWL"]
        if phase_clock:
            command_ns = device_edge_ns(command_ns, phase_clock)
        column_latency_ns = command_ns
        if row_state in ("precharged", "conflict"):
            command_ns += pipe.get("activate_framing_ns", float()) + row_interval("tRCD_read" if read else "tRCD_write")
        provenance = record.get("timings_ns_inputs", {})
        command_fields = ["tCL" if read else "tCWL"]
        if row_state in ("precharged", "conflict"):
            command_fields.append("tRCD_read" if read else "tRCD_write")
        if row_state == "conflict":
            command_ns += row_interval("tRP")
            command_fields.append("tRP")
        declared = [f"{field}={times[field]:g} ns (user-supplied override)"
                    for field in command_fields if field in provenance]
        basis = "; ".join(declared) if declared else record.get("source")
        # A command's first burst occupies one pseudochannel; the whole stream
        # can use all installed pseudochannels. Mixed bank/turnaround occupancy
        # is retained separately by the evaluator's normal transfer stage.
        burst = organization["burst_bytes"]
        bus = organization["bits_per_pseudochannel"] * record["pin_rate_gbps"] / 8
        clock_ns = max(times["tCCD_S" if read else "tCCD_write_S"], controller_issue_ns(level),
                       controller_port_ns(level, read_fraction=float(read)))
        delay = command_ns * _NS
        first = burst * _NS / bus
        spacing = max(first, clock_ns * _NS)
        waves, channels = directional_stripes(level, traffic, direction)
        train = labelled(first + (waves - 1) * spacing, f"dq:{level.name}")
        if attachment:
            attachment_rate = hw.links[attachment].bandwidth_bytes_per_s
            if attachment_rate:
                # The same bursts use the device and the package route.
                # Retain which service sets their shared completion bound.
                first = maximum(first, burst / attachment_rate)
                train = maximum(train, labelled(volume / attachment_rate, f"link:{attachment}"))
        # The charged service is a steady cadence. Where bank row cycling or
        # activation spacing sets it, every row in the stream is opened inside
        # that cadence and departed data never waits for bank release: the
        # last data follows the last row's activation and column latency, one
        # interval of the cadence before it ends. A delay that omits the
        # activation (an open or unstated row) still owes it for that last row.
        interval, activations, entry_miss = _row_interval_ns(level, traffic, direction, times)
        if interval and row_state not in ("precharged", "conflict") and activations > 1:
            interval -= times["tRCD_read" if read else "tRCD_write"]
        overlap = interval * _NS
        return BeatStage(f"{level.name} {direction} data", delay, first, train, domain,
                         command_can_precede_payload=not read, resource=f"memory:{level.name}",
                         service_overlap_s=overlap, native_stream_s=train, pseudochannels=channels,
                         entry_row_miss=entry_miss, basis=basis,
                         nominal_clock_ghz=1 / record["clock_ns"],
                         write_latency_s=None if read else column_latency_ns * _NS)
    if (level.controller_pipeline or {}).get("controller_burst_bytes"):
        missing.add(f"{name}.device_array_timing")
    delay = level.latency_ns if direction == "read" else level.write_latency_ns
    if delay is None:
        missing.add(f"{name}.{'latency_ns' if direction == 'read' else 'write_latency_ns'}")
    rate = level_bandwidth(hw, level)
    first = min(beat, volume) / rate
    return BeatStage(f"{level.name} {direction} data", max(0, (delay or 0.0) * _NS - first),
                     first, volume / rate, domain, resource=f"memory:{level.name}")


def _row_interval_ns(level, traffic, direction, times):
    """The row-command interval that paces this direction's timed service, when one does,
    and the number of row activations the direction's traffic needs."""
    from noblewoods.dram_timing import access_groups, group_bandwidth

    interval = activations = first_misses = bursts = float()
    chosen = _direction_traffic(dict(enumerate(traffic)), direction).values()
    burst = level.dram_timing["organization"]["burst_bytes"]
    for pattern, reads, writes, row, allocations, _, copies in access_groups(level, list(chosen)):
        estimate = group_bandwidth(level, pattern, row, allocations, read_fraction=reads / (reads + writes))
        commands = copies * ceil((reads + writes) / burst)
        if pattern == "addressed":
            commands = (estimate["wire_read_bytes"] + estimate["wire_write_bytes"]) / burst
            activations += estimate["addressed_activations"]
        else:
            activations += commands * (1 - estimate["ns_per_burst"]["row_hit_fraction"])
        bursts += commands
        first_misses += commands * (1 - level.dram_timing["random_row_hit_fraction"] if pattern == "random" else 1)
        paced = estimate["loss_ns_per_burst"]
        if "bank row cycle" in paced or "addressed bank row cycle" in paced:
            interval = max(interval, times["tRC"])
        elif "activation spacing" in paced:
            per_burst = estimate["ns_per_burst"]
            interval = max(interval, per_burst["activation spacing"] / (1 - per_burst["row_hit_fraction"]))
    return interval, activations, first_misses / bursts if bursts else 1.0


def _direction_traffic(tensors, direction):
    """One direction of each traffic record, keeping its access pattern."""
    if direction == "read":
        return {name: replace(tr, write_bytes=float(),
                              dram_extents=tuple(part._replace(write_bytes=float()) for part in tr.dram_extents if part.read_bytes),
                              independent_lines=tuple(
            (size, reads, float()) for size, reads, _ in tr.independent_lines if reads
        )) for name, tr in tensors.items() if tr.read_bytes > 0}
    return {name: replace(tr, read_bytes=float(), gather_reads=(),
                          dram_extents=tuple(part._replace(read_bytes=float()) for part in tr.dram_extents if part.write_bytes),
                          independent_lines=tuple(
        (size, float(), writes) for size, _, writes in tr.independent_lines if writes
    )) for name, tr in tensors.items() if tr.write_bytes > 0}


def _charged_service(hw, name, tensors, memory_backend, missing):
    """Seconds the bandwidth model charges at the nominal clock for this traffic, per resource."""
    if not tensors:
        return {}
    try:
        return transfer_times(hw, {name: tensors}, 1.0, memory_backend)
    except EvaluationError as exc:
        missing.add(f"memory.{name}.charged_service ({exc})")
        return {}


def _bank_start(hw, level, core):
    """Resolve the representative initial bank once per causal tier visit."""
    costs = hw.meta.get("range_memory_delays", {})
    refresh = costs.get(("first_refresh", level.name, None))
    conflict = costs.get(("first_row_conflict", level.name, None))
    horizon = refresh_horizons.get().get(level.name)
    nominal = hw.meta.get("nominal_operation_timing")
    standard = None
    if nominal:
        from noblewoods.range_defaults import bank_probability, standard_dram

        standard = standard_dram(level)
        if (standard and standard[1] is not None and level.initial_row_state == "precharged" and level.name not in hw.meta.get(
                "declared_initial_rows", ()) and conflict is None
                and "tRP" not in level.dram_timing.get("timings_ns_inputs", {})):
            conflict = None, bank_probability(level), False
        if refresh is None and standard:
            refresh = None, int(True), False
    stages = []
    conflicting = conflict and conflict[1] == 1
    # The declared addressed bank is already open. Any sustained refresh
    # usage belongs to the service rate, independently of this first access.
    open_bank = level.initial_row_state in ("hit", "conflict")
    if refresh and core.pseudochannels and horizon and not open_bank:
        term, domains, _ = refresh
        interval, duration = refresh_period(level.dram_timing)
        touched = min(core.pseudochannels, int(domains))
        if touched:
            entry = RefreshEntry(touched, interval * _NS, duration * _NS, *horizon)
            stages.append(BeatStage(f"{level.name} expected entry refresh wait", 0.0, 0.0, 0.0,
                                    before_payload=True, range_cost=term, in_idle_slice=False,
                                    refresh=entry, pseudochannels=touched, initial_bank_wait=True))
    if conflict:
        term, probability, _ = conflict
        if conflicting and nominal and refresh and horizon:
            # For undeclared residency, the upper case conflicts only in
            # the portion of phases where this target bank is available.
            # Its remaining phases follow the precharged refresh branch.
            interval, duration = refresh_period(level.dram_timing)
            probability *= 1 - duration / interval
        elif not conflicting and core.entry_row_miss is not None:
            probability *= core.entry_row_miss
        precharge = standard[1] if standard else level.dram_timing["timings_ns"]["tRP"]
        delay = probability * precharge * _NS
        stages.append(BeatStage(f"{level.name} initial row precharge", delay, 0.0, 0.0, core.clock_domain,
                                before_payload=True, range_cost=term, in_idle_slice=False,
                                row_conflict_probability=probability, initial_bank_wait=True))
    return tuple(stages)


def charge_paths(paths, charged):
    """Raise each path's data streams and tier service to separately charged service seconds."""
    return tuple(replace(path, stages=_drain_at_charged_rate(path.stages, charged),
                         service_s=max(path.service_s, charged.get(f"memory:{path.tier}", float())))
                 for path in paths)


def _drain_at_charged_rate(stages, service):
    """Never stream a stage's data faster than its charged resource serves it."""
    out = []
    for stage in stages:
        charged = service.get(stage.resource, float())
        floor = charged - stage.service_overlap_s - stage.posted_service_s
        if stage.native_stream_s is not None and charged:
            stage = replace(stage, stream_s=maximum(floor, stage.stream_s),
                            nominal_service_s=max(charged, stage.nominal_service_s))
        elif (stage.resource.startswith("memory:") or not stage.name.startswith("request ")) and continuous_gt(floor, stage.stream_s):
            stage = replace(stage, stream_s=floor)
        out.append(stage)
    return tuple(out)


def memory_paths(hw: HardwareSpec, access, memory_backend=None, *, initial_state=True, bank_slot=None,
                 omit_placed_branches=False, probe_channel=None) -> tuple[MemoryPath, ...]:
    """Compose path constraints using realized residency, traffic and staging.

    Every data stage drains at the rate the bandwidth model charges for the
    same traffic (``transfer_times`` with ``memory_backend``): access
    efficiency, per-direction stream efficiency and timed DRAM service.
    """
    cache = active_cache()
    if (cache is None or not cache.supports_memory(memory_backend) or hw.meta.get("floorplan_branches")
            or bank_slot is not None or omit_placed_branches or probe_channel is not None):
        return _range_memory_paths(hw, access, memory_backend, initial_state, bank_slot,
                                   omit_placed_branches, probe_channel)
    levels = {level.name: level for level in hw.memory}
    paths = []
    for name, tensors in access.items():
        if not tensors:
            continue
        # Staging only tests whether an active copy corresponds to a home
        # tensor. Retain this relationship without using tensor names as keys.
        stages = {
            stage: per_t for stage, per_t in access.items() if stage in (levels[name].staged_through or ())
        }
        active_stages = tuple(stage for stage, per_t in stages.items() if any(
            tr.staged and tr.bytes and any(home in tensors and not tensors[home].staged and tensors[home].bytes
                                         for home in (key, key.removesuffix(f"@{name}")))
            for key, tr in per_t.items()))
        hardware, varying = cache.memory(hw, name, paths=True)
        key = ("paths", initial_state, hardware, traffic_key(tensors.values()), active_stages)
        selected = cache.get(key, lambda: _memory_paths(hw, {name: tensors}, memory_backend, initial_state,
                                                      None, False, None, staging_access=stages),
                             varying=varying)
        for path in selected:
            cache.path_variation[cache.identity(path)] = varying
        paths.extend(selected)
    return tuple(paths)


def _range_memory_paths(hw, access, memory_backend, initial_state, bank_slot, omit_placed_branches, probe_channel):
    from noblewoods.fixed_plan import fixed_memory_replay

    cache = fixed_memory_replay()
    if cache is None or getattr(memory_backend, "name", None) != "fields":
        return _memory_paths(hw, access, memory_backend, initial_state, bank_slot,
                             omit_placed_branches, probe_channel)
    use, changes, scenario_paths = cache
    # The names and iteration order are part of the realized placement.
    staged = any(level.staged_through for level in hw.memory)
    geometry = tuple((tier, tuple((name if staged else None, traffic.read_bytes, traffic.write_bytes,
                                  traffic.random, traffic.staged, traffic.row_bytes, traffic.gather_reads)
                                 for name, traffic in items.items())) for tier, items in access.items())
    key = initial_state, bank_slot, omit_placed_branches, probe_channel, geometry
    if key in scenario_paths:
        return scenario_paths[key]
    paths = use.plan.memory_paths.get(key)
    if paths is None:
        paths = _memory_paths(hw, access, memory_backend, initial_state, bank_slot,
                              omit_placed_branches, probe_channel)
        if not use.replaying:
            use.plan.memory_paths[key] = paths
    elif changes:
        paths = tuple(_retime_path(hw, path, changes) for path in paths)
    scenario_paths[key] = paths
    return paths


def _retime_path(hw, path, changes, *, entry_only=False):
    level = next(m for m in hw.memory if m.name == path.tier)
    retime = {} if entry_only else changes
    command = _retime_stages((stage for stage in path.command if not stage.initial_bank_wait), retime)
    stages = []
    cuts = {}
    for index, stage in enumerate(path.stages):
        if path.credit_cut and index in path.credit_cut:
            cuts[index] = len(stages)
        if stage.initial_bank_wait:
            continue
        if path.initial_bank and stage.resource == f"memory:{path.tier}" and stage.native_stream_s is not None:
            bank_start = _bank_start(hw, level, stage)
            if path.direction == "write":
                command += bank_start
            else:
                stages.extend(bank_start)
        stages.extend(_retime_stages((stage,), retime))
    cuts[len(path.stages)] = len(stages)
    credit = read_credits(hw, path.tier, path.wire_bytes) if path.direction == "read" else None
    return replace(path, stages=tuple(stages), command=command, read_credits=credit,
                   credit_cut=tuple(cuts[index] for index in path.credit_cut) if path.credit_cut else None)


def _retime_stages(stages, changes):
    retimed = []
    for stage in stages:
        retimed.append(stage)
        if stage.receiving_clock:
            tier, receiver = stage.receiving_clock
            if cost := changes.get(("crossing_phase", tier, None)):
                term, cycles, _ = cost
                label = stage.name.removesuffix("clock crossing") + "FIFO phase"
                retimed.append(BeatStage(label, cycles * _NS / receiver, 0.0, 0.0,
                                         stage.clock_domain, before_payload=stage.before_payload,
                                         range_cost=term, in_idle_slice=False))
        if stage.request_controller_clock:
            tier, clock = stage.request_controller_clock
            if cost := changes.get(("controller_stage", tier, "request")):
                term, cycles, _ = cost
                retimed.append(BeatStage(f"{tier} request additional controller service", cycles * _NS / clock,
                                         0.0, 0.0, stage.clock_domain, before_payload=True, range_cost=term))
    return tuple(retimed)


def _memory_paths(hw, access, memory_backend, initial_state, bank_slot, omit_placed_branches, probe_channel,
                  staging_access=None):
    if staging_access is None:
        staging_access = access
    from noblewoods.floorplan_traffic import bank_specific

    paths = []
    route_for_slot = partial(_route, hw, bank_slot=bank_slot, omit_placed_branches=omit_placed_branches)
    levels = {level.name: level for level in hw.memory}
    for name, tensors in access.items():
        home = {tensor: tr for tensor, tr in tensors.items() if tr.bytes > 0 and not tr.staged}
        traffic = list(home.values())
        if not traffic:
            continue
        level = levels[name]
        data_links = link_path(level)
        remote = bool(data_links or level.location != "on_die")
        amounts = memory_access_directions(level, traffic)
        tier_missing = set()
        tier_service = _charged_service(hw, name, home, memory_backend, tier_missing).get(f"memory:{name}", 0.0)
        for direction in ("read", "write"):
            key = direction + "_bytes"
            useful = sum(getattr(value, key) for value, _ in amounts)
            wire = sum(getattr(value, key) for _, value in amounts)
            if not useful:
                continue
            route = route_for_slot
            if level.dram_timing:
                from noblewoods.floorplan_traffic import bank_branch, source_volumes

                branches = hw.meta.get("floorplan_branches", {})
                sources = next((branch["sources"] for link in data_links if link in branches
                                if "sources" in (branch := bank_branch(branches[link], bank_slot or 0))), None)
                if sources:
                    if probe_channel is None:
                        volumes_by_source = source_volumes(level, traffic, direction, sources)
                    else:
                        # A read-window probe addresses one whole burst at the
                        # start of this pseudochannel's stripe.
                        volumes_by_source = {tuple(row["pseudochannel_slots"]): useful for row in sources
                                             if row["pseudochannel_slots"][0] <= probe_channel <
                                             row["pseudochannel_slots"][1]}
                    route = partial(route_for_slot, source_payload=volumes_by_source)
            elif hw.meta.get("fabric", {}).get("memory", {}).get(name, {}).get("controller_device"):
                # Bandwidth study profiles install channels without an address
                # mapping. Match the placed service model's balanced stripes.
                route = partial(route_for_slot, balanced_sources=True)
            missing = set(tier_missing)
            charged = _charged_service(hw, name, _direction_traffic(home, direction), memory_backend, missing)
            if bank_slot is not None or omit_placed_branches or bank_specific(hw):
                for branch in hw.meta.get("floorplan_branches", ()):
                    # Placed stages drain through the active physical branches.
                    # The aggregate balanced rate cannot bound a sparse stream.
                    charged.pop(f"link:{branch}", None)
            beat = level.access_granularity_bytes
            if beat is None:
                missing.add(f"memory.{name}.access_granularity_bytes")
                # With no geometry, the known fixed path still provides a bound.
                beat = 0.0
            stage_plans = []
            for stage_name in level.staged_through or ():
                if not any(stages_tensor(key, tr, tensor, name)
                           for key, tr in staging_access.get(stage_name, {}).items()
                           for tensor in (tr.staging_source[0] if tr.staging_source else
                                          key.removesuffix(f"@{name}"),) if tensor in home):
                    continue
                stage = levels[stage_name]
                closed_route = hw.capabilities.directional_serial_links
                gap = hw.meta.get("fabric", {}).get("memory", {}).get(stage_name, {}).get("sram_gap")
                if (not closed_route and ((link_path(stage) and link_path(stage) != (gap,))
                                          or stage.location != "on_die")) or stage.dram_timing:
                    # A second standalone path to compute does not describe
                    # the handoff from the source tier to a remote buffer.
                    missing.add(f"memory.{name}.staged_through.{stage_name}.route")
                    continue
                size = stage.access_granularity_bytes
                if size is None:
                    missing.add(f"memory.{stage_name}.access_granularity_bytes")
                    size = beat
                sector = sum(getattr(staged_sector_bytes(hw, level, stage, value), key) for value, _ in amounts)
                devices = {visit: _device(stage, hw, visit, sector, size, missing) for visit in ("write", "read")}
                visits = {visit: _drain_at_charged_rate(
                    (devices[visit], *_port_cost(hw, stage, visit, devices[visit])),
                    _charged_service(hw, stage_name, _direction_traffic(
                        {"staged": LevelTraffic(read_bytes=sector, write_bytes=sector, staged=True)}, visit),
                        memory_backend, missing)) for visit in ("write", "read")}
                write, read = visits["write"], visits["read"]
                if stage.controller_pipeline:
                    write = (*_controller(hw, stage, "payload", missing), *write)
                    read = (*_controller(hw, stage, "request", missing), *read, *_controller(hw, stage, "response", missing))
                if gap:
                    request = (stage.controller_pipeline or {}).get("request_bytes", size)
                    command = route((gap,), beat=request, payload=(request,), label="request",
                                     missing=missing, before_payload=True)
                    inbound = route((gap,), beat=size, payload=(sector,), label="write",
                                     missing=missing)
                    outbound = route((gap,), beat=size, payload=(sector,), label="return",
                                      missing=missing)
                    write = (*inbound, *write)
                    read = (*command, *read, *outbound)
                cut = len(data_links) - len(link_path(stage)) if closed_route else len(data_links)
                stage_plans.append((cut, (*write, *read)))
            if remote and not data_links:
                missing.add(f"memory.{name}.data_path")
            shared_dq = next((link for i, link in enumerate(data_links) if is_dram_attachment(level, i)), None)
            core = _device(level, hw, direction, wire, beat, missing, attachment=shared_dq, traffic=traffic)
            idle = hw.meta.get("range_memory_delays", {}).get(("memory_idle_read", name, None)) if direction == "read" else None
            # A mixed read/write service has one representative first bank.
            # The write direction gets a start only if no reads precede it.
            first_direction = direction == "read" or not any(value.read_bytes for value, _ in amounts)
            bank_start = _bank_start(hw, level, core) if initial_state and first_direction else ()
            volumes = tuple(wire if is_dram_attachment(level, i) else
                            sum(getattr(serial_sector_bytes(hw, level, link, value), key) for value, _ in amounts)
                            for i, link in enumerate(data_links))
            controller = level.controller_pipeline or {}
            memory_side = controller.get("memory_side_links", len(data_links))
            stages = []
            command = []
            issue = release = None
            posted = {}
            # Each staging array intervenes at the start of its compute-facing
            # suffix. The upstream and downstream links each carry one payload.
            def data_route(start, stop, *, include_stop):
                indices = range(start, stop) if direction == "read" else reversed(range(stop, start))
                cursor = start
                for index in indices:
                    if cursor != memory_side or include_stop:
                        for cut, visits in (stage_plans if direction == "read" else reversed(stage_plans)):
                            if cut == cursor:
                                yield from visits
                    yield from route((data_links[index],), beat=beat, payload=(volumes[index],),
                                      label="return" if direction == "read" else "write",
                                      missing=missing, shared_dq=shared_dq)
                    cursor += 1 if direction == "read" else -1
                if include_stop and cursor == stop:
                    for cut, visits in (stage_plans if direction == "read" else reversed(stage_plans)):
                        if cut == stop:
                            yield from visits
            if (direction == "read" or controller_burst_bytes(level)) and (remote or level.controller_pipeline is not None):
                if level.request_path is None:
                    missing.add(f"memory.{name}.request_path")
                requests = level.request_path or ()
                gap = hw.meta.get("fabric", {}).get("memory", {}).get(name, {}).get("sram_gap")
                request_bytes = controller.get("request_bytes", beat if gap else 0)
                if requests and not request_bytes:
                    missing.add(f"memory.{name}.controller_pipeline.request_bytes")
                host_side = len(requests) - controller.get("memory_side_links", len(requests))
                command.extend(route(requests[:host_side], beat=request_bytes, payload=(request_bytes,) * host_side,
                                      label="request", missing=missing, before_payload=True, shared_dq=shared_dq))
                posted = {stage.resource: stage.beat_s for stage in command if stage.resource.startswith("link:")
                          and hw.links[stage.resource.removeprefix("link:")].shared_directions}
                if level.controller_pipeline is not None and level.request_path is not None:
                    issue = len(command)
                command.extend(_controller(hw, level, "request", missing))
                command.extend(route(requests[host_side:], beat=request_bytes,
                                      payload=(request_bytes,) * (len(requests) - host_side),
                                      label="request", missing=missing, before_payload=True, shared_dq=shared_dq))
            if direction == "read":
                stages.extend(command)
                command.clear()
                stages.extend((*bank_start, core, *_port_cost(hw, level, direction, core)))
                stages.extend(data_route(0, memory_side, include_stop=False))
                if remote or level.controller_pipeline is not None:
                    stages.extend(_controller(hw, level, "response", missing))
                if idle and issue is not None:
                    stages.extend(_idle_endpoint(idle, stages[issue:]))
                if issue is not None:
                    release = len(stages)
                stages.extend(data_route(memory_side, len(data_links), include_stop=True))
            else:
                stages.extend(data_route(len(data_links), memory_side, include_stop=True))
                if level.controller_pipeline:
                    stages.extend(_controller(hw, level, "payload", missing))
                stages.extend(data_route(memory_side, 0, include_stop=False))
                command.extend(bank_start)
                stages.extend((core, *_port_cost(hw, level, direction, core)))
            stages = [replace(stage, posted_service_s=posted[stage.resource])
                      if not stage.before_payload and stage.resource in posted else stage for stage in stages]
            stages = _drain_at_charged_rate(stages, charged)
            paths.append(MemoryPath(name, direction, stages, frozenset(missing), tuple(command),
                                    service_s=tier_service, service_domain=core.clock_domain,
                                    read_credits=read_credits(hw, name, wire) if direction == "read" else None,
                                    credit_cut=(issue, release) if release is not None else None,
                                    initial_bank=bool(level.dram_timing and initial_state and first_direction),
                                    wire_bytes=wire, device_command_phase=controller.get("device_command_phase"),
                                    write_slot_s=_write_slot_ns(controller) * _NS if direction == "write" else float()))
    return tuple(paths)


def _idle_endpoint(cost, stages):
    term, ns, _ = cost
    # The benchmark starts at the memory IP, with a precharged bank. Host
    # delivery, FIFO phase and alternative initial bank state stay outside it.
    priced = fsum(stage.delay_s + stage.beat_s for stage in stages if stage.in_idle_slice)
    residual = max(0.0, ns * _NS - priced)
    return (BeatStage("Closed-page endpoint remainder", residual, 0.0, 0.0, "memory",
                      range_cost=term, range_priced_s=priced),)


def path_timing(path: MemoryPath, *, logic=_NOMINAL_CLOCK, memory=_NOMINAL_CLOCK, release_s=float(), details=False,
                stream_scale=None):
    """Return first and last beats, and the tail after a late payload release.

    ``stream_scale`` multiplies the stream of stages on the named charged
    resources, as a software stack's bandwidth fraction does for its homes.
    """
    return _walk(path, logic, memory, release_s, details, stream_scale)[:4]


def path_tail(path: MemoryPath, *, logic=_NOMINAL_CLOCK, memory=_NOMINAL_CLOCK):
    """Price serialization after release without advancing unused beat timestamps."""
    def tail():
        clocks = {"fixed": _NOMINAL_CLOCK, "logic": logic, "memory": memory}
        parts = []
        for stage in path.stages:
            if stage.before_payload:
                continue
            clock = clocks[stage.clock_domain]
            resource = stage.resource or stage.name
            beat = labelled(stage.beat_s / clock, resource)
            parts.append(beat if stage.command_can_precede_payload else labelled(stage.delay_s / clock, resource) + beat)
        return accurate_total(parts)

    cache = active_cache()
    if cache is None:
        return tail()
    key = ("path tail", cache.identity(path), numeric(logic), numeric(memory))
    varying = cache.path_variation.get(id(path), True) or varies(logic, memory)
    return cache.get(key, tail, varying=varying)


def _walk(path, logic, memory, release_s, details, stream_scale, costs_only=False):
    cache = active_cache()
    if cache is not None and not details:
        key = ("path events", cache.identity(path), numeric(logic), numeric(memory), numeric(release_s),
               tuple((stream_scale or {}).items()))
        varying = cache.path_variation.get(id(path), True) or varies(logic, memory, release_s)
        return cache.get(key, lambda: _walk_path(path, logic, memory, release_s, False, stream_scale, costs_only), varying=varying)
    return _walk_path(path, logic, memory, release_s, details, stream_scale, costs_only)


def _walk_path(path, logic, memory, release_s, details, stream_scale, costs_only=False):
    """Path events, plus when the tier itself can first move data for this path."""
    clocks = {"fixed": _NOMINAL_CLOCK, "logic": logic, "memory": memory}
    scale = stream_scale or {}
    service_start = None
    first = last = release_s
    tail_delays = []
    trace = []
    command_ready = 0.0
    posted_until = {}
    command_refresh = float()
    available_credit = float()
    memory_resource = f"memory:{path.tier}"
    refresh_entry = refresh_trace = None
    tier_duration = float()
    for stage in path.command:
        local_delay = stage.delay_s / clocks[stage.clock_domain]
        refresh = None
        if stage.refresh:
            tier_duration = path.service_s / clocks[path.service_domain] * scale.get(memory_resource, _NOMINAL_CLOCK)
            refresh_entry = stage.refresh
            refresh = refresh_entry.timing(tier_duration)
            command_refresh, available_credit, _ = refresh
            local_delay += command_refresh
            command_ready += local_delay
        else:
            command_ready += (stage.delay_s + stage.beat_s) / clocks[stage.clock_domain]
        if stage.edge_period_s:
            period = stage.edge_period_s / clocks[stage.clock_domain]
            command_ready = ceil_beat(command_ready / period) * period
        if stage.before_payload and stage.resource.startswith("link:"):
            posted_until[stage.resource] = command_ready
        if details and (not costs_only or stage.range_cost):
            trace.append({"component": stage.name, "first_beat_s": command_ready, "last_beat_s": command_ready,
                          "branch": "write command eligibility", "clock_domain": stage.clock_domain,
                          **_stage_provenance(stage, clocks[stage.clock_domain]),
                          "beat_service_s": stage.beat_s / clocks[stage.clock_domain],
                          **_range_trace(stage, local_delay, clocks[stage.clock_domain], refresh)})
            if stage.refresh:
                refresh_trace = trace[-1]
    credit = None
    release_index = path.credit_cut[1] if path.credit_cut else len(path.stages)

    def release_credit():
        if not details and path.read_credits.transactions <= path.read_credits.slots:
            return last, None
        return credit_completion(path.read_credits, first, last, logic, memory, stream_scale, _walk)

    for index, stage in enumerate(path.stages):
        if path.read_credits and index == release_index:
            last, credit = release_credit()
        clock = clocks[stage.clock_domain]
        delay, beat, stream = (labelled(getattr(stage, part) / clock, stage.resource or stage.name)
                               for part in ("delay_s", "beat_s", "stream_s"))
        refresh = None
        if stage.refresh:
            tier_duration = path.service_s / clocks[path.service_domain] * scale.get(memory_resource, _NOMINAL_CLOCK)
            refresh_entry = stage.refresh
            refresh = refresh_entry.timing(tier_duration)
            delay, available_credit, _ = refresh
        if stage.posted_service_s and stage.resource in posted_until:
            first = maximum(first, posted_until[stage.resource])
            last = maximum(last, first)
        stream_factor = scale.get(stage.resource)
        if stream_factor is not None:
            stream *= stream_factor
        refresh_credit = available_credit if stage.resource == memory_resource else float()
        if stage.command_can_precede_payload:
            slot = command_ready + delay
            if command_refresh:
                exposed_wait = max(first, slot) - max(first, slot - command_refresh)
                refresh_credit = min(refresh_credit, exposed_wait)
                if refresh_trace is not None:
                    refresh_trace.update(already_priced_s=refresh_credit, local_added_s=exposed_wait - refresh_credit)
            if path.write_slot_s:
                period = path.write_slot_s / clocks[path.service_domain]
                if tracing():
                    late = (first - slot) / period
                    first = slot + ceil_beat(late) * period if continuous_gt(late, 0) else slot
                else:
                    first = next_write_slot(slot, first, period)
            else:
                first = maximum(first, slot)
            if details and path.command:
                latency = stage.write_latency_s / clock if stage.write_latency_s is not None else delay
                issued = first - latency
                name = ("approximate WR eligibility" if path.device_command_phase == "unresolved" else "WR at device CA")
                trace.append({"component": f"{path.tier} {name}", "first_beat_s": issued,
                              "last_beat_s": issued, "branch": "write command"})

            delay = 0.0
        if refresh_credit:
            stream_factor = _NOMINAL_CLOCK if stream_factor is None else stream_factor
            direction_duration = stage.nominal_service_s * stream_factor / clock
            direction_credit = refresh_credit
            if direction_duration < tier_duration:
                direction_credit = min(refresh_credit, refresh_entry.service_credit(direction_duration))
            if refresh_trace is not None:
                refresh_trace["directional_credit_s"] = direction_credit
            service = direction_duration - stage.service_overlap_s * stream_factor / clock - direction_credit
            stream = max(stage.native_stream_s * stream_factor / clock, service)
        if service_start is None and stage.resource == memory_resource:
            service_start = first + delay - stage.service_overlap_s / clock
            if refresh_credit:
                service_start -= refresh_credit
        # Occupied-resource intervals can include work after this data
        # leaves. Only data-producing work advances downstream events.
        finish = delay + stream
        advance = delay + beat
        last = maximum(last + advance, first + finish)
        first += advance
        if stage.edge_period_s:
            period = stage.edge_period_s / clock
            prior = first
            first = ceil_beat(first / period) * period
            last = maximum(first, ceil_beat(last / period) * period)
            advance += first - prior
        if not stage.before_payload:
            tail_delays.append(beat if stage.command_can_precede_payload else advance)
        if details and (not costs_only or stage.range_cost):
            trace.append({"component": stage.name, "first_beat_s": first, "last_beat_s": last,
                          "clock_domain": stage.clock_domain, "beat_service_s": beat,
                          **_stage_provenance(stage, clock),
                          **({"branch": "write data"} if path.command else {}),
                          **_range_trace(stage, delay, clock, refresh)})
            if stage.refresh:
                refresh_trace = trace[-1]
    if path.read_credits and release_index == len(path.stages):
        last, credit = release_credit()
    return first, last, accurate_total(tail_delays), trace, service_start, credit


def _stage_provenance(stage, clock):
    return {**({"clock_ghz": stage.nominal_clock_ghz * clock} if stage.nominal_clock_ghz is not None else {}),
            **({"basis": stage.basis} if stage.basis else {})}


def _range_trace(stage, delay, clock, refresh=None):
    if not stage.range_cost and not stage.initial_bank_wait:
        return {}
    record = {"local_added_s": delay}
    if stage.range_cost:
        record["range_cost"] = stage.range_cost
    elif stage.initial_bank_wait:
        record["basis"] = "nominal entry state"
    if stage.range_priced_s is not None:
        record["already_priced_s"] = stage.range_priced_s / clock
    if stage.row_conflict_probability is not None:
        record["expected_events"] = stage.row_conflict_probability
    if refresh:
        _, credit, probability = refresh
        record.update(local_added_s=max(0.0, delay - credit), gross_entry_wait_s=delay, already_priced_s=credit,
                      expected_events=probability, touched_pseudochannels=stage.pseudochannels,
                      expected_busy_budget_s=stage.refresh.busy_budget(probability))
    return record


def completion(paths: tuple[MemoryPath, ...], *, logic=_NOMINAL_CLOCK, memory=_NOMINAL_CLOCK, compute_s=float(),
               materialized=False, serial=False, entry_tiers=None, details=False, stream_scale=None, costs_only=False):
    """Max-plus propagation of first-beat readiness and last-beat completion.

    A tier serves all of its home traffic, in both directions, no sooner than
    its charged service after the earliest moment any of its paths can move
    data there. That keeps the causal bound at or above the charged rate bound
    and keeps a stated access latency in front of a derated stream.
    """
    events = []
    read_first, read_last = [], []
    write_tail, write_last = [], []
    result = 0.0
    clocks = {"fixed": _NOMINAL_CLOCK, "logic": logic, "memory": memory}
    scale = stream_scale or {}
    tier_start, tier_service = {}, {}
    write_tiers = {path.tier for path in paths if path.direction == "write"}
    for path in paths:
        first, last, tail, trace, start, credit = _walk(path, logic, memory, float(), details, stream_scale, costs_only)
        if credit and credit["binding"] and path.tier in write_tiers and not (materialized and serial):
            unsupported_mixed_credits(path.tier, credit)
        result = maximum(result, last)
        if start is not None:
            tier_start[path.tier] = minimum(tier_start.get(path.tier, start), start)
            tier_service[path.tier] = path.service_s / clocks[path.service_domain]
            if f"memory:{path.tier}" in scale:
                tier_service[path.tier] *= scale[f"memory:{path.tier}"]
        if path.direction == "read":
            if entry_tiers is None or path.tier in entry_tiers:
                read_first.append(first)
                read_last.append(last)
        else:
            write_tail.append(tail)
            write_last.append(last)
        if details:
            events.append({"tier": path.tier, "direction": path.direction,
                           "status": "incomplete" if path.missing else "complete",
                           "origin": "input request" if path.direction == "read" else "output available",
                           "first_beat_service_s": fsum(row.get("beat_service_s", float()) for row in trace),
                           "first_beat_s": first,
                           **({"tail_after_release_s": tail} if path.direction == "write" else {}),
                           "last_beat_s": last, "stages": trace,
                           "unknown_stages": dict.fromkeys(sorted(path.missing)),
                           **({"device_command_phase": path.device_command_phase} if path.device_command_phase else {}),
                           **({"read_credits": credit} if credit is not None else {})})
    for tier, start in tier_start.items():
        result = maximum(result, start + tier_service[tier])
    if details:
        for event in events:
            if event["tier"] in tier_start:
                event["tier_service_complete_not_before_s"] = tier_start[event["tier"]] + tier_service[event["tier"]]
    if materialized:
        if serial:
            # Explicit non-overlap serves the home streams in sequence,
            # reads before compute and writes after it.
            result = maximum(result, accurate_total(read_last) + compute_s + accurate_total(write_last))
        else:
            # Each required operand contributes its first beat. The final
            # result must drain on at least the fastest output path.
            produced = maximum(maximum(read_last, default=float()), maximum(read_first, default=float()) + compute_s)
            result = maximum(result, produced + minimum(write_tail, default=float()))
    elif entry_tiers:
        # For a fused body, only operands of the first logical member have
        # a known dependency at entry. Do not infer the final write release.
        result = maximum(result, maximum(read_first, default=float()) + compute_s)
    return result, events


def endpoint_completion(paths, resource_s, *, enabled):
    """Use the same completion bound at already materialized serving endpoints."""
    bridge_s = sum(value for name, value in resource_s.items() if name.startswith(COMPONENT_PREFIX))
    base = max((value for name, value in resource_s.items() if not name.startswith(COMPONENT_PREFIX)), default=float())
    causal, events = completion(tuple(paths), details=True) if enabled else (0.0, [])
    missing = sorted({key for path in paths for key in path.missing})
    seconds = max(base, causal) + bridge_s
    return seconds, {"status": ("incomplete" if missing else "complete") if enabled else "disabled",
                     "missing": missing, "paths": events, "added_kernel_s": seconds - base,
                     **({"clock_handoff_s": bridge_s} if bridge_s else {})}


def completion_summary(entries):
    records = [entry for entry in entries if entry is not None]
    if not records:
        return None
    missing = sorted({field for entry in records for field in entry["missing"]})
    status = "disabled" if all(entry["status"] == "disabled" for entry in records) else (
        "incomplete" if missing else "complete")
    result = {"status": status, "missing": missing,
              "added_kernel_s": fsum(entry["added_kernel_s"] for entry in records)}
    if any("clock_handoff_s" in entry for entry in records):
        result["clock_handoff_s"] = fsum(entry["clock_handoff_s"] for entry in records if "clock_handoff_s" in entry)
    for key in ("mapped_boundary_kernels", "analytical_query_tile_kernels"):
        if any(key in entry for entry in records):
            result[key] = sum(entry.get(key, 0) for entry in records)
    return result
