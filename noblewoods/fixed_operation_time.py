"""Physical event attribution at the solved operating point."""

from collections import Counter, defaultdict
from math import fsum, isfinite


_LABELS = {
    "memory_first_access": "Memory first access",
    "pipeline_fill_drain": "Pipeline fill/drain",
    "kernel_handoff": "Kernel-boundary hand-off",
    "launch_dispatch": "Launch/dispatch",
}


def with_entry_refresh(hw, kernels, unpriced_span, fixed_plan):
    """Allocate periodic refresh across the causal visits of the retained call."""
    from noblewoods.memory_completion import _retime_path
    from noblewoods.range_defaults import standard_dram
    from noblewoods.range_refresh import refresh_horizons
    from noblewoods.range_step_effect import _memory_kernel

    tiers = {level.name for level in hw.memory if standard_dram(level)}
    visits = Counter(path.tier for kernel in kernels
                     for phase in kernel.ordered_memory or (kernel,)
                     for path in phase.memory_paths if path.initial_bank and path.tier in tiers)
    if not visits:
        return kernels
    horizons = {tier: (unpriced_span / n, n) for tier, n in visits.items()}
    if fixed_plan is not None:
        if fixed_plan.replaying:
            horizons = fixed_plan.plan.nominal_refresh_horizons or horizons
        else:
            fixed_plan.plan.nominal_refresh_horizons = horizons
    token = refresh_horizons.set(horizons)
    try:
        changes = hw.meta.get("range_memory_delays", {})
        cached = {}

        def entry_refresh(path):
            if not path.initial_bank or path.tier not in visits:
                return path
            key = id(path)
            if key not in cached:
                cached[key] = _retime_path(hw, path, changes, entry_only=True)
            return cached[key]

        return [_memory_kernel(kernel, entry_refresh, native_paths=False) for kernel in kernels]
    finally:
        refresh_horizons.reset(token)


def _term(rows, missing, unit, scope, *, disabled=False, exposed=None):
    rows = list(rows)
    missing = sorted(set(missing))
    status = ("disabled" if disabled else "incomplete" if missing else
              "priced proxy" if any(row.get("basis") == "priced proxy" for row in rows) else
              "conservative bound" if any(row.get("bounded_event_count") for row in rows) else
              "charged" if rows else "inapplicable")
    return {"status": status, "event_unit": unit, "event_count": fsum(row["event_count"] for row in rows),
            "local_s": fsum(row["local_s"] for row in rows) if rows else None,
            "overlapping_service_s": None, "exposed_s": exposed,
            "scope": scope, "events": rows, "missing": missing}


def _memory_rows(events, multiplier=None):
    multiplier = int(True) if multiplier is None else multiplier
    rows = {}
    for event in events:
        clock = tuple(sorted({(stage["clock_domain"], stage["clock_ghz"]) for stage in event["stages"]
                              if stage.get("clock_ghz") is not None}))
        key = event["tier"], event["direction"], clock
        row = rows.setdefault(key, {"tier": key[0], "direction": key[1], "clocks_ghz": [{"domain": domain, "frequency": ghz} for domain, ghz in clock],
                                   "event_count": int(), "local_s": float(), "first_beat_service_s": float()})
        row["event_count"] += multiplier
        row["local_s"] += multiplier * event["first_beat_s"]
        row["first_beat_service_s"] += multiplier * event.get("first_beat_service_s", float())
        if event.get("device_proxy"):
            row["basis"] = "priced proxy"
    return list(rows.values())


def tensor_edges(wl, kernels):
    """Last materialized producer by tensor, separate from scheduling-only dependencies."""
    producers = {}
    edges = []
    for index, kernel in enumerate(kernels):
        grouped = defaultdict(set)
        for slot in kernel.ops:
            op = wl.ops[slot]
            for access in op.accesses:
                name = access.tensor.name
                if access.read_bytes and name in producers and producers[name] != index:
                    grouped[producers[name]].add(name)
            for access in op.accesses:
                if access.write_bytes:
                    producers[access.tensor.name] = index
        edges.append({producer: tuple(sorted(names)) for producer, names in grouped.items()})
    return edges


def visibility_model(value, hw=None):
    nominal = _visibility_model(value)
    receipt = hw.meta.get("asserted_inputs", {}).get("handoff.visibility_s") if hw is not None else None
    if receipt is None:
        return nominal
    clock = nominal[1] if nominal else None
    receipt = {**receipt, **({"derived_value": nominal[0]} if nominal else {})}
    return receipt["value"], clock, receipt


def _visibility_model(value):
    if value is None:
        return None
    from noblewoods.dispatch import _GHZ, _number, _record, _scaled, _source

    path = "options.handoff"
    row = _record(value, path, ("cycles", "clock_ghz", "source"))
    cycles = _number(row, "cycles", path, integer=True, zero=True)
    clock = _scaled(row, "clock_ghz", path, _GHZ, reciprocal=True)
    delay = cycles / clock
    if not isfinite(delay):
        raise ValueError(f"{path}.cycles: duration at the declared clock must be finite")
    return delay, row["clock_ghz"], _source(row, path)


def hardware_terms(hw, kernels, report, rate_at, clock, enabled, edges, visibility, visibility_delta):
    memory = []
    missing_memory = set()
    fill = {}
    missing_fill = set()
    handoff = {}
    path_by_direction = [
        {(path["tier"], path["direction"]): path
         for path in (op.memory_completion or {}).get("paths", ()) if "dependency_phase" not in path}
        for op in report.ops
    ]

    def isolated_path(index, tensor, direction):
        attr = f"{direction}_bytes"
        for tier, traffic in kernels[index].access.items():
            active = [name for name, amounts in traffic.items() if getattr(amounts, attr)]
            if active == [tensor] and (path := path_by_direction[index].get((tier, direction))):
                return path
        return None

    def release_bound(producer, index, tensor, copies):
        # The schedule starts a consumer only after every write path of its
        # producer has landed, so the latest release instant is producer
        # completion. Each tier path then adds its own unloaded tail and
        # first beat, which do not depend on which tensor shares the path.
        written = [path_by_direction[producer].get((tier, "write"))
                   for tier, traffic in kernels[producer].access.items()
                   if tensor in traffic and traffic[tensor].write_bytes]
        read = [path_by_direction[index].get((tier, "read")) for tier in copies]
        if not written or not all(written) or not all(read):
            return None
        return (max(path["tail_after_release_s"] for path in written)
                + max(path["first_beat_s"] for path in read))
    unresolved_edges = 0
    for index, (kernel, op) in enumerate(zip(kernels, report.ops, strict=True)):
        if not op.time_s:
            continue
        detail = op.memory_completion or {}
        memory.extend(detail.get("paths", ()))
        missing_memory.update(detail.get("missing", ()))
        factor = rate_at(index, clock)
        for unit_name, cycles, event_count, basis in kernel.pipeline_edges:
            ghz = hw.unit(unit_name).freq_ghz * factor
            key = unit_name, ghz, basis
            row = fill.setdefault(key, {"unit": unit_name, "clock_ghz": ghz, "direction": "array input to output",
                                       "cycles": float(), "event_count": float(), "local_s": float(), "basis": basis})
            row["cycles"] += cycles
            row["event_count"] += event_count
            row["local_s"] += cycles / (ghz * 1e9)
        missing_fill.update(kernel.pipeline_missing)
        for wave in detail.get("mapped_wave_boundaries", ()):
            for barrier in wave.get("post_array_barriers", ()):
                row = handoff.setdefault((), {"event_count": int(), "local_s": float(),
                                              "direction": "native materialized write to read"})
                row["local_s"] += max(0.0, barrier["write_to_vector_release_s"] - barrier["bank_vector_service_s"])
                row["event_count"] += 1
        for producer, tensors in edges[index].items():
            for name in tensors:
                # Aggregate timing may expose a tier's first beat even when
                # it cannot distinguish the release of the particular tensor.
                copies = sorted(tier for tier, traffic in kernel.access.items()
                                if name in traffic and traffic[name].read_bytes)
                if not copies:
                    continue
                row = handoff.setdefault(tuple(copies), {"direction": "producer write to consumer read",
                    "consumer_tiers": copies, "event_count": int(), "local_s": float(), "tensor_examples": []})
                row["event_count"] += 1
                written = isolated_path(producer, name, "write")
                read = isolated_path(index, name, "read")
                if written and read:
                    row["resolved_event_count"] = row.get("resolved_event_count", int()) + 1
                    row["local_s"] += written["tail_after_release_s"] + read["first_beat_s"]
                    row["basis"] = "shared with memory first access"
                elif (bound := release_bound(producer, index, name, copies)) is not None:
                    row["bounded_event_count"] = row.get("bounded_event_count", int()) + 1
                    row["local_s"] += bound
                    row["release_offset"] = ("producer completion, the latest release the schedule allows; "
                                             "shared tier paths keep their own tail and first beat")
                else:
                    unresolved_edges += 1
                if not row["tensor_examples"]:
                    row["tensor_examples"].append({"tensor": name, "producer": kernels[producer].name,
                                                   "consumer": kernel.name})
    memory_rows = _memory_rows(memory)
    read_s = fsum(row["first_beat_service_s"] for row in memory_rows)
    first = _term(memory_rows, missing_memory, "tier and direction visit",
                  "Local first-beat arrival from an unloaded request or payload release. The first burst shares port service.",
                  disabled=not enabled)
    first["overlapping_service_s"] = read_s if enabled and memory_rows else None
    pipe = _term(fill.values(), missing_fill, "scheduled fill/drain",
                 "Array-clock edge work embedded in realized fold or CTA waves. Local work can overlap stream service.")
    missing_hand = ["kernel_dependencies.tensor_release_offsets"] if unresolved_edges else []
    if handoff and visibility is None:
        missing_hand.append("options.handoff.cycles")
    if visibility is not None and enabled:
        delay, ghz, source = visibility
        edge_count = sum(len(row) for row in edges)
        if edge_count:
            handoff["signal"] = {"event_count": edge_count, "local_s": delay * edge_count,
                                 "clock_ghz": ghz, "source": source,
                                 "direction": "device-visible signal per producer/consumer edge"}
    hand = _term(handoff.values(), missing_hand,
                 "materialized tensor dependency",
                 "Producer write and consumer read remain in memory first access. A tensor that shares a tier path "
                 "is released at its producer's completion, the conservative bound the schedule charges. "
                 "Separate signal time requires a visibility boundary.",
                 disabled=not enabled, exposed=visibility_delta)
    if visibility is None and () not in handoff and not any(
            row.get("resolved_event_count") or row.get("bounded_event_count") for row in handoff.values()):
        hand["local_s"] = None
    return {"memory_first_access": first, "pipeline_fill_drain": pipe, "kernel_handoff": hand}


def _merge_term(key, weighted, transfers):
    selected = [(weight, row) for weight, row in weighted if weight and row]
    if not selected and not transfers:
        return _term((), (), "", "")
    if key == "launch_dispatch":
        rows = [row for _, row in selected]
        if not rows:
            return {"status": "inapplicable", "style": "none", "missing": []}
        styles = sorted({row["style"] for row in rows})
        result = {"style": ", ".join(styles), "status": "incomplete" if any(row["status"] == "incomplete" for row in rows)
                  else "disabled" if all(row["status"] == "disabled" for row in rows) else "charged",
                  "event_unit": "dispatch event", "call_models": [
                      {**row, "calls": weight} for weight, row in selected],
                  "missing": sorted({field for row in rows for field in row["missing"]})}
        scopes = list(dict.fromkeys(row["scope"] for row in rows if row.get("scope")))
        if scopes:
            result["scope"] = " ".join(scopes)
        for field in ("event_count", "chain_count", "exposed_s", "host_busy_s", "local_s", "call_exposed_s",
                      "controlled_elapsed_s", "service_interval_s"):
            values = [weight * row[field] for weight, row in selected if row.get(field) is not None]
            result[field] = fsum(values) if values else None
        for field in ("issue_interval_s", "first_ready_s"):
            result[field] = max((row[field] for row in rows if row.get(field) is not None), default=None)
        return result
    rows = [{**event, "event_count": event["event_count"] * weight, "local_s": event["local_s"] * weight,
             **{field: event[field] * weight for field in ("resolved_event_count", "bounded_event_count")
                if field in event}}
            for weight, term in selected for event in term["events"]] + transfers
    missing = [field for _, term in selected for field in term["missing"]]
    missing.extend(field for row in transfers for field in row.get("missing", ()))
    result = _term(rows, missing, selected[0][1]["event_unit"] if selected else "message",
                   selected[0][1]["scope"] if selected else "Materialized transport.",
                   disabled=bool(selected) and all(term["status"] == "disabled" for _, term in selected))
    if key == "kernel_handoff" and not transfers and not any(
            term["local_s"] is not None for _, term in selected):
        result["local_s"] = None
    exposed = [weight * term["exposed_s"] for weight, term in selected if term["exposed_s"] is not None]
    if exposed:
        result["exposed_s"] = fsum(exposed)
    overlap = [weight * term["overlapping_service_s"] for weight, term in selected
               if term["overlapping_service_s"] is not None]
    if overlap:
        result["overlapping_service_s"] = fsum(overlap)
    return result


def aggregate(calls, transfers=(), handoffs=()):
    calls = [(weight, terms) for weight, terms in calls if terms]
    if not calls:
        return None
    extra = defaultdict(list)
    for transfer in transfers:
        calls_per_request = transfer["calls_per_request"]
        if not calls_per_request:
            continue
        direction = f"{transfer['source_pool']} → {transfer['target_pool']}"
        hold = transfer["link_seconds_per_request"]
        completion = transfer["wire_completion_delay_s_per_request"]
        adapters = transfer["adapter_s_per_request"]
        extra["kernel_handoff"].append({"direction": direction, "link": transfer["link"],
            "event_count": calls_per_request * transfer["messages_per_call"], "local_s": hold + completion + adapters,
            "wire_hold_s": hold, "wire_completion_s": completion, "adapter_s": adapters,
            "missing": sorted(transfer["unknown_network_stages"])})
        for side, copies in transfer.get("endpoint_memory_events", {}).items():
            for copy in copies:
                for row in _memory_rows((path for path in copy.get("paths", ())), calls_per_request):
                    extra["memory_first_access"].append({**row, "endpoint": side, "missing": copy["missing"]})
    extra["kernel_handoff"].extend(handoffs)
    return {key: _merge_term(key, [(weight, terms[key]) for weight, terms in calls], extra[key]) for key in _LABELS}


def print_fixed_operation(terms, *, file=None):
    if not terms:
        return
    from noblewoods.range_output import _number

    for key, label in _LABELS.items():
        row = terms[key]
        fields = [row["status"]]
        if key == "launch_dispatch":
            fields.append(row["style"].replace("_", " "))
            for name, title, scale, unit in (("issue_interval_s", "issue interval", 1e9, " ns"),
                                            ("first_ready_s", "first ready", 1e9, " ns"),
                                            ("chain_count", "chains", None, ""),
                                            ("host_busy_s", "host busy", 1e6, " µs")):
                if row.get(name) is not None:
                    fields.append(f"{title} {_number(row[name], scale)}{unit}")
        if row.get("event_count") is not None:
            fields.append(f"{_number(row['event_count'])} {row.get('event_unit', 'events')}")
        if row.get("local_s") is not None:
            fields.append(f"local {_number(row['local_s'], 1e6)} µs")
        if row.get("overlapping_service_s") is not None:
            fields.append(f"shared first-beat service {_number(row['overlapping_service_s'], 1e6)} µs")
        if row.get("exposed_s") is not None:
            fields.append(f"exposed {_number(row['exposed_s'], 1e6)} µs")
        if row.get("interface"):
            interface = row["interface"]
            if interface.get("lanes"):
                fields.append(f"PCIe Gen{interface['generation']} ×{interface['lanes']}")
            else:
                fields.append(f"PCIe Gen{interface['generation']}")
            fields.append(interface["source"])
        if row.get("missing"):
            fields.append("unresolved " + ", ".join(row["missing"]))
        print(f"  {label:<24} " + " | ".join(fields), file=file)
        if key == "launch_dispatch" and row.get("scope"):
            print(f"    {row['scope']}", file=file)
        if key == "kernel_handoff":
            bounded = fsum(event.get("bounded_event_count", 0) for event in row.get("events", ()))
            if bounded:
                print(f"    Release offset | {_number(bounded)} tensor edges released at producer completion, "
                      "the latest the schedule allows", file=file)
            for event in row.get("events", ()):
                if "transport_s" in event:
                    parts = [event["direction"]]
                    if event["transport_s"] is not None:
                        parts.append(f"send and deposit {_number(event['transport_s'], 1e6)} µs")
                    if event.get("signal_s") is not None:
                        parts.append(f"{event['signal']} {_number(event['signal_s'], 1e9)} ns")
                    print("    " + " | ".join(parts), file=file)
        if key == "launch_dispatch" and row.get("call_exposed_s") is not None:
            print(f"    pipeline step with control {_number(row['controlled_elapsed_s'], 1e6)} µs", file=file)
        if key == "pipeline_fill_drain":
            for unit, basis in sorted({(event["unit"], event["basis"]) for event in row.get("events", ())}):
                print(f"    {unit} edge | {basis}", file=file)
        events = [row]
        while events:
            event = events.pop()
            if owner := event.get("consumer"):
                print(f"    Dispatch consumer {owner['stage']} | pool {owner['pool']}", file=file)
            events.extend(reversed(event.get("call_models", ())))
            sources = event.get("sources", {})
            if phy := sources.get("flit_operating_point"):
                if service := event.get("issue_service"):
                    binding = ", ".join(limit.replace("_", " ") for limit in service["binding_limits"])
                    print(f"    Dispatch issue {_number(event['issue_interval_s'], 1e9)} ns | binding {binding}",
                          file=file)
                    limits = ", ".join(f"{name.replace('_', ' ')} {_number(seconds, 1e9)} ns"
                                       for name, seconds in service["seconds_per_issue"].items())
                    print(f"    Issue service | {limits}", file=file)
                    if intake := service.get("wire_intake_bytes_per_s"):
                        print(f"    Wire intake {_number(intake['host_to_device'], 1e-9)} GB/s host to device, "
                              f"{_number(intake['device_to_host'], 1e-9)} GB/s device to host", file=file)
                        print(f"    {service['wire_intake_scope']}", file=file)
                sizes = phy["flit_bytes"]
                print(f"    PCIe Gen{sources['generation']} ×{sources['lanes']} | "
                      f"{phy['gt_per_s_per_lane']:g} GT/s/lane, {phy['gbaud_per_lane']:g} GBd/lane "
                      f"{phy['modulation']} FLIT | "
                      f"{phy['installed_bytes_per_s_per_direction'] / 1e9:g} GB/s installed, "
                      f"{phy['tlp_region_bytes_per_s_per_direction'] / 1e9:g} GB/s TLP region per direction | "
                      f"{phy['flit_serialization_s'] * 1e9:g} ns/FLIT", file=file)
                print(f"    FLIT regions | TLP {sizes['tlp']} B, DLP {sizes['dlp']} B, "
                      f"CRC {sizes['crc']} B, FEC {sizes['ecc']} B", file=file)
                print(f"    {phy['signaling_plane']} | {phy['tlp_capacity_scope']}", file=file)
                print(f"    {phy['service_scope']}", file=file)
                print(f"    Channel flight {_number(sources['propagation_s_per_direction'], 1e9)} ns per direction | "
                      f"Endpoint allowance {_number(sources['endpoint_s_per_direction'], 1e9)} ns per direction | "
                      f"{phy['actual_latency']}", file=file)
            for path, receipt in event.get("asserted", {}).items():
                delta = receipt.get("controlled_sensitivity", {}).get("controlled_elapsed_s")
                effect = f" | change to controlled step {_number(delta, 1e9)} ns" if delta is not None else ""
                print(f"    {path} {receipt['classification']} | {receipt['source']} | {receipt['scope']}{effect}",
                      file=file)
            if assumption := event.get("default_assumption"):
                print(f"    Default assumption  {assumption['field']} | {assumption['basis']}", file=file)
                for point in assumption["sensitivity"]:
                    factor = _number(point["cpu_time_multiplier"])
                    exposed = _number(point["exposed_s"], 1e9)
                    print(f"      CPU time ×{factor} | exposed {exposed} ns | hardware throughput change 0%", file=file)
