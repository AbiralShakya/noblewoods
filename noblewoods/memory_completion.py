"""First and last beat constraints for physical memory paths.

Path events constrain completion alongside the existing occupied-resource times.
A path never replaces mixed-direction port service or a mapper's tile schedule.
Each stream drains at the rate the bandwidth model charges for that traffic,
including access efficiency and timed DRAM service, so a stated access latency
precedes a derated stream rather than overlapping it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, fsum, ulp

from noblewoods.dram_timing import busiest_direction_bursts, is_dram_attachment, memory_access_directions
from noblewoods.mappers.base import EvaluationError, LevelTraffic, level_bandwidth, link_path, transfer_times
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


def _controller(level, direction, missing):
    controller = level.controller_pipeline
    if controller is None:
        missing.add(f"memory.{level.name}.controller_pipeline")
        return ()
    clock = controller["clock_ghz"]
    domain = controller.get("clock_domain", "memory")
    crossing = controller.get("clock_crossing")
    stages = []
    if direction == "response":
        stages.append(BeatStage(f"{level.name} controller response", controller["response_cycles"] * _NS / clock,
                                0.0, 0.0, domain))
    if crossing:
        towards_device = direction != "response"
        receiver = clock if towards_device else crossing["host_clock_ghz"]
        stages.append(BeatStage(f"{level.name} {direction} clock crossing",
                                crossing["receiving_cycles"] * _NS / receiver, 0.0, 0.0,
                                domain if towards_device else "logic", before_payload=direction == "request"))
    if direction == "request":
        stages.append(BeatStage(f"{level.name} controller request", controller["request_cycles"] * _NS / clock,
                                0.0, 0.0, domain, before_payload=True))
    return tuple(stages)


def _route(hw, names, *, beat, payload, label, missing, before_payload=False, shared_dq=None):
    out = []
    for name, volume in zip(names, payload):
        link = hw.links[name]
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
                                 "memory", before_payload=before_payload))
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
                clocked = ceil(cycles - ulp(cycles)) * period
                first_beat = max(first_beat, clocked - (delay_ns or 0.0) * _NS)
            out.append(BeatStage(f"{label} {name} data", 0.0, first_beat,
                                 volume / rate, "memory", before_payload=before_payload, resource=f"link:{name}"))
    return out


def _device(level, hw, direction, volume, beat, missing, *, attachment_rate=None, traffic=()):
    name = f"memory.{level.name}"
    domain = "logic" if level.scope == "per_unit" else "memory"
    record = level.dram_timing
    if record:
        if record.get("device_array_timing_proxy"):
            missing.add(f"{name}.device_array_timing")
        organization, times = record["organization"], record["timings_ns"]
        read = direction == "read"
        row_state = level.initial_row_state
        if row_state is None:
            missing.add(f"{name}.initial_row_state")
        command_ns = times["tCL" if read else "tCWL"]
        if row_state in ("precharged", "conflict"):
            command_ns += times["tRCD_read" if read else "tRCD_write"]
        if row_state == "conflict":
            command_ns += times["tRP"]
        # A command's first burst occupies one pseudochannel; the whole stream
        # can use all installed pseudochannels. Mixed bank/turnaround occupancy
        # is retained separately by the evaluator's normal transfer stage.
        burst = organization["burst_bytes"]
        bus = organization["bits_per_pseudochannel"] * record["pin_rate_gbps"] / 8
        clock_ns = times["tCCD_S" if read else "tCCD_write_S"]
        delay = command_ns * _NS
        first = burst * _NS / bus
        spacing = max(first, clock_ns * _NS)
        waves = busiest_direction_bursts(level, traffic, direction)
        train = first + (waves - 1) * spacing
        if attachment_rate:
            # The package routing carries the very same bursts. Its rate
            # can constrain the train but cannot serialize that burst twice.
            first = max(first, burst / attachment_rate)
            train = max(train, volume / attachment_rate)
        # The charged service is a steady cadence. Where bank row cycling or
        # activation spacing sets it, every row in the stream is opened inside
        # that cadence and departed data never waits for bank release: the
        # last data follows the last row's activation and column latency, one
        # interval of the cadence before it ends. A delay that omits the
        # activation (an open or unstated row) still owes it for that last row.
        interval, activations = _row_interval_ns(level, traffic, direction, times)
        if interval and row_state not in ("precharged", "conflict") and activations > 1:
            interval -= times["tRCD_read" if read else "tRCD_write"]
        overlap = interval * _NS
        return BeatStage(f"{level.name} {direction} data", delay, first, train, domain,
                         command_can_precede_payload=not read, resource=f"memory:{level.name}",
                         service_overlap_s=overlap)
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
    from noblewoods.dram_timing import access_groups, dram_bandwidth

    interval = activations = float()
    chosen = _direction_traffic(dict(enumerate(traffic)), direction).values()
    burst = level.dram_timing["organization"]["burst_bytes"]
    for pattern, reads, writes, row, allocations, _ in access_groups(level, list(chosen)):
        estimate = dram_bandwidth(level, pattern, row_bytes=row,
                                  stream_allocations=allocations if pattern == "stream" else None,
                                  random_allocations=allocations if pattern == "random" else None)
        activations += ceil((reads + writes) / burst) * (1 - estimate["ns_per_burst"]["row_hit_fraction"])
        paced = estimate["loss_ns_per_burst"]
        if "bank row cycle" in paced:
            interval = max(interval, times["tRC"])
        elif "activation spacing" in paced:
            per_burst = estimate["ns_per_burst"]
            interval = max(interval, per_burst["activation spacing"] / (1 - per_burst["row_hit_fraction"]))
    return interval, activations


def _direction_traffic(tensors, direction):
    """One direction of each traffic record, keeping its access pattern."""
    if direction == "read":
        return {name: replace(tr, write_bytes=float()) for name, tr in tensors.items() if tr.read_bytes > 0}
    return {name: replace(tr, read_bytes=float(), gather_reads=()) for name, tr in tensors.items() if tr.write_bytes > 0}


def _charged_service(hw, name, tensors, memory_backend, missing):
    """Seconds the bandwidth model charges at the nominal clock for this traffic, per resource."""
    if not tensors:
        return {}
    try:
        return transfer_times(hw, {name: tensors}, 1.0, memory_backend)
    except EvaluationError as exc:
        missing.add(f"memory.{name}.charged_service ({exc})")
        return {}


def charge_paths(paths, charged):
    """Raise each path's data streams and tier service to separately charged service seconds."""
    return tuple(replace(path, stages=_drain_at_charged_rate(path.stages, charged),
                         service_s=max(path.service_s, charged.get(f"memory:{path.tier}", float())))
                 for path in paths)


def _drain_at_charged_rate(stages, service):
    """Never stream a stage's data faster than its charged resource serves it."""
    out = []
    for stage in stages:
        floor = service.get(stage.resource, float()) - stage.service_overlap_s
        carries_data = stage.resource.startswith("memory:") or not stage.name.startswith("request ")
        if carries_data and floor > stage.stream_s:
            stage = replace(stage, stream_s=floor)
        out.append(stage)
    return tuple(out)


def memory_paths(hw: HardwareSpec, access, memory_backend=None) -> tuple[MemoryPath, ...]:
    """Compose path constraints using realized residency, traffic and staging.

    Every data stage drains at the rate the bandwidth model charges for the
    same traffic (``transfer_times`` with ``memory_backend``): access
    efficiency, per-direction stream efficiency and timed DRAM service.
    """
    paths = []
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
            missing = set(tier_missing)
            charged = _charged_service(hw, name, _direction_traffic(home, direction), memory_backend, missing)
            beat = level.access_granularity_bytes
            if beat is None:
                missing.add(f"memory.{name}.access_granularity_bytes")
                # With no geometry, the known fixed path still provides a bound.
                beat = 0.0
            stage_plans = []
            for stage_name in level.staged_through or ():
                if stage_name not in access or not any(
                        tr.staged and tr.bytes and (key in home or key.removesuffix(f"@{name}") in home)
                        for key, tr in access[stage_name].items()):
                    continue
                stage = levels[stage_name]
                if link_path(stage) or stage.location != "on_die" or stage.dram_timing:
                    # A second standalone path to compute does not describe
                    # the handoff from the source tier to a remote buffer.
                    missing.add(f"memory.{name}.staged_through.{stage_name}.route")
                    continue
                size = stage.access_granularity_bytes
                if size is None:
                    missing.add(f"memory.{stage_name}.access_granularity_bytes")
                    size = beat
                visits = {visit: _drain_at_charged_rate(
                    (_device(stage, hw, visit, useful, size, missing),),
                    _charged_service(hw, stage_name, _direction_traffic(
                        {"staged": LevelTraffic(read_bytes=useful, write_bytes=useful, staged=True)}, visit),
                        memory_backend, missing)) for visit in ("write", "read")}
                write, read = visits["write"], visits["read"]
                if stage.controller_pipeline:
                    write = (*_controller(stage, "payload", missing), *write)
                    read = (*_controller(stage, "request", missing), *read, *_controller(stage, "response", missing))
                stage_plans.append((write, read))
            if remote and not data_links:
                missing.add(f"memory.{name}.data_path")
            shared_dq = next((link for i, link in enumerate(data_links) if is_dram_attachment(level, i)), None)
            attachment_rate = hw.links[shared_dq].bandwidth_bytes_per_s if shared_dq else None
            core = _device(level, hw, direction, wire, beat, missing, attachment_rate=attachment_rate, traffic=traffic)
            volumes = tuple(wire if is_dram_attachment(level, i) else useful for i, _ in enumerate(data_links))
            controller = level.controller_pipeline or {}
            memory_side = controller.get("memory_side_links", len(data_links))
            stages = []
            command = []
            if direction == "write":
                stages.extend(hop for pair in reversed(stage_plans) for visit in pair for hop in visit)
            if (direction == "read" or level.dram_timing) and (remote or level.controller_pipeline is not None):
                if level.request_path is None:
                    missing.add(f"memory.{name}.request_path")
                requests = level.request_path or ()
                request_bytes = controller.get("request_bytes", int())
                if requests and not request_bytes:
                    missing.add(f"memory.{name}.controller_pipeline.request_bytes")
                host_side = len(requests) - controller.get("memory_side_links", len(requests))
                command.extend(_route(hw, requests[:host_side], beat=request_bytes, payload=(request_bytes,) * host_side,
                                      label="request", missing=missing, before_payload=True, shared_dq=shared_dq))
                command.extend(_controller(level, "request", missing))
                command.extend(_route(hw, requests[host_side:], beat=request_bytes,
                                      payload=(request_bytes,) * (len(requests) - host_side),
                                      label="request", missing=missing, before_payload=True, shared_dq=shared_dq))
            if direction == "read":
                stages.extend(command)
                command.clear()
                stages.append(core)
                stages.extend(_route(hw, data_links[:memory_side], beat=beat, payload=volumes[:memory_side],
                                     label="return", missing=missing, shared_dq=shared_dq))
                if remote or level.controller_pipeline is not None:
                    stages.extend(_controller(level, "response", missing))
                stages.extend(_route(hw, data_links[memory_side:], beat=beat, payload=volumes[memory_side:],
                                     label="return", missing=missing,
                                     shared_dq=shared_dq))
                stages.extend(hop for pair in stage_plans for visit in pair for hop in visit)
            else:
                stages.extend(_route(hw, reversed(data_links[memory_side:]), beat=beat,
                                     payload=reversed(volumes[memory_side:]), label="write", missing=missing,
                                     shared_dq=shared_dq))
                if level.controller_pipeline:
                    stages.extend(_controller(level, "payload", missing))
                stages.extend(_route(hw, reversed(data_links[:memory_side]), beat=beat, payload=reversed(volumes[:memory_side]),
                                     label="write", missing=missing, shared_dq=shared_dq))
                stages.append(core)
            stages = _drain_at_charged_rate(stages, charged)
            paths.append(MemoryPath(name, direction, stages, frozenset(missing), tuple(command),
                                    service_s=tier_service, service_domain=core.clock_domain))
    return tuple(paths)


def path_timing(path: MemoryPath, *, logic=_NOMINAL_CLOCK, memory=_NOMINAL_CLOCK, release_s=float(), details=False,
                stream_scale=None):
    """Return first and last beats, and the tail after a late payload release.

    ``stream_scale`` multiplies the stream of stages on the named charged
    resources, as a software stack's bandwidth fraction does for its homes.
    """
    return _walk(path, logic, memory, release_s, details, stream_scale)[:4]


def _walk(path, logic, memory, release_s, details, stream_scale):
    """Path events, plus when the tier itself can first move data for this path."""
    clocks = {"fixed": _NOMINAL_CLOCK, "logic": logic, "memory": memory}
    scale = stream_scale or {}
    service_start = None
    first = last = release_s
    tail_delays = []
    trace = []
    command_ready = 0.0
    for stage in path.command:
        command_ready += (stage.delay_s + stage.beat_s) / clocks[stage.clock_domain]
        if details:
            trace.append({"component": stage.name, "first_beat_s": command_ready, "last_beat_s": command_ready,
                          "branch": "write command"})
    for stage in path.stages:
        clock = clocks[stage.clock_domain]
        delay, beat, stream = (getattr(stage, part) / clock for part in ("delay_s", "beat_s", "stream_s"))
        if stage.resource in scale:
            stream *= scale[stage.resource]
        if stage.command_can_precede_payload:
            first = max(first, command_ready + delay)
            delay = 0.0
        if service_start is None and stage.resource == f"memory:{path.tier}":
            service_start = first + delay - stage.service_overlap_s / clock
        # Occupied-resource intervals can include work after this data
        # leaves. Only data-producing work advances downstream events.
        finish = delay + stream
        advance = delay + beat
        last = max(last + advance, first + finish)
        first += advance
        if not stage.before_payload:
            tail_delays.append(beat if stage.command_can_precede_payload else advance)
        if details:
            trace.append({"component": stage.name, "first_beat_s": first, "last_beat_s": last,
                          **({"branch": "write data"} if path.command else {})})
    return first, last, fsum(tail_delays), trace, service_start


def completion(paths: tuple[MemoryPath, ...], *, logic=_NOMINAL_CLOCK, memory=_NOMINAL_CLOCK, compute_s=float(),
               materialized=False, serial=False, entry_tiers=None, details=False, stream_scale=None):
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
    for path in paths:
        first, last, tail, trace, start = _walk(path, logic, memory, float(), details, stream_scale)
        result = max(result, last)
        if start is not None:
            tier_start[path.tier] = min(tier_start.get(path.tier, start), start)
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
                           "first_beat_s": first,
                           "last_beat_s": last, "stages": trace,
                           "unknown_stages": dict.fromkeys(sorted(path.missing))})
    for tier, start in tier_start.items():
        result = max(result, start + tier_service[tier])
    if details:
        for event in events:
            if event["tier"] in tier_start:
                event["tier_service_complete_not_before_s"] = tier_start[event["tier"]] + tier_service[event["tier"]]
    if materialized:
        if serial:
            # Explicit non-overlap serves the home streams in sequence,
            # reads before compute and writes after it.
            result = max(result, fsum(read_last) + compute_s + fsum(write_last))
        else:
            # Each required operand contributes its first beat. The final
            # result must drain on at least the fastest output path.
            produced = max(max(read_last, default=float()), max(read_first, default=float()) + compute_s)
            result = max(result, produced + min(write_tail, default=float()))
    elif entry_tiers:
        # For a fused body, only operands of the first logical member have
        # a known dependency at entry. Do not infer the final write release.
        result = max(result, max(read_first, default=float()) + compute_s)
    return result, events


def endpoint_completion(paths, resource_s, *, enabled):
    """Use the same completion bound at already materialized serving endpoints."""
    base = max(resource_s.values(), default=float())
    causal, events = completion(tuple(paths), details=True) if enabled else (0.0, [])
    missing = sorted({key for path in paths for key in path.missing})
    seconds = max(base, causal)
    return seconds, {"status": ("incomplete" if missing else "complete") if enabled else "disabled",
                     "missing": missing, "paths": events, "added_kernel_s": seconds - base}


def completion_summary(entries):
    records = [entry for entry in entries if entry is not None]
    if not records:
        return None
    missing = sorted({field for entry in records for field in entry["missing"]})
    status = "disabled" if all(entry["status"] == "disabled" for entry in records) else (
        "incomplete" if missing else "complete")
    result = {"status": status, "missing": missing,
              "added_kernel_s": fsum(entry["added_kernel_s"] for entry in records)}
    if any("mapped_boundary_kernels" in entry for entry in records):
        result["mapped_boundary_kernels"] = sum(entry["mapped_boundary_kernels"] for entry in records
                                                if "mapped_boundary_kernels" in entry)
    return result
