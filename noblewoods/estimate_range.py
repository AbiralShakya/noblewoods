"""Conditional cost scenarios on a captured design or serving graph."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import warnings

from noblewoods.fixed_plan import ReplayUnavailable, _capture_product
from noblewoods.mappers.base import CapacityError, EvaluationError, reservation_bytes
from noblewoods.range_inputs import range_options
from noblewoods.range_projection import reconciles, serving_projection, unavailable_projection
from noblewoods.thermal import sram_temperature_status
from noblewoods.range_resolve import perturb, resolve_terms


_METRICS = {
    "tokens_per_s": "tokens/s", "ttft_s": "s", "tpot_s": "s", "tokens_per_j": "tokens/J",
    "slo_tokens_per_s": "tokens/s", "elapsed_s": "s", "energy_j": "J",
    "simulated_slo_tokens_per_s": "tokens/s", "simulated_slo_tokens_per_j": "tokens/J",
}

_MISSING_MODELS = {
    "controller_arbitration": "Controller arbitration, queuing and retries need a demand and controller policy.",
    "collective_protocol": "Additional protocol and control barriers need a causal event model.",
    "hardware_barriers": "Hardware dependency visibility and barriers are not yet characterized.",
    "buffered_controller": "An alternative controller request pipeline is not yet characterized.",
    "buffered_router": "An alternative routed pipeline is not yet characterized.",
    "software_dispatch": "Kernel launch, eager execution and other software overhead belong to software-stack diagnostics.",
}

_REPLAY_ERRORS = (CapacityError, ReplayUnavailable, EvaluationError, ValueError, OverflowError)


def capture_estimate(call, data, root, detail, *, nominal=None, inputs=None, retain_links=False, retain_defaults=False):
    options = data.get("options", {})
    raw = options.get("estimate_range", True)
    enabled, supplied = range_options(raw, root)
    latency = options.get("include_latency", True)
    defaults = raw if isinstance(raw, bool) else raw.get("defaults", False)
    active, excluded = (), ()

    def retain(plan):
        nonlocal active, excluded
        active, excluded = resolve_terms(plan, supplied, latency, set(options.get("exclude_terms", ())),
                                         defaults=defaults)
        return retain_links or retain_defaults or any(entry.added(point) for entry in active for point in ("low", "high"))

    if enabled and isinstance(raw, dict) and isinstance(raw["terms"], str):
        # Keep a single validated interpretation of the external term file
        # through baseline and replay. The public options retain the file name.
        data = {**data, "options": {**options, "estimate_range": {**raw, "terms": [{"id": term.id} for term in supplied]}}}
    result, plan = _capture_product(call, data, root, detail, observe=True, retain_if=retain, inputs=inputs)
    plan.args = (data, root, False)
    mandatory = any(entry.term.target["kind"] == "controller_scenarios" for entry in active)
    return result, ((plan, active, excluded, latency) if enabled or mandatory or retain_links or retain_defaults else None)


def _plan_identity(observations):
    digest = sha256()
    # Residency, kernel members, and tile shapes are independent of replay clocks.
    for _, _, report, profile in observations:
        if profile is not None:
            continue
        identity = (profile, report.workload, report.chips,
                    [(row.tensor, row.level, row.charged_bytes, row.is_transient) for row in report.residency],
                    [(op.ops, op.units, op.bytes_by_level,
                      {name: (tile.tile, tile.grid, tile.operands, tile.reserved_bytes, tile.active_banks, tile.waves)
                       for name, tile in op.tile_plans.items()}) for op in report.ops])
        digest.update(json.dumps(identity, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def _metrics(result, simulation):
    raw = result["results"]
    latency = result.get("latency") or {}
    elapsed = raw.get("step_time_s", result.get("schedule", {}).get("expected_request_latency_s"))
    energy = raw.get("system_energy_j", result.get("constraints", {}).get(
        "energy_j_system", raw.get("energy_j_per_request")))
    if energy is None and raw.get("energy_by_component") is not None:
        energy = sum(raw["energy_by_component"].values()) * raw["chips"]
    feasible = raw["feasible"] is True
    metrics = {name: source.get(name) if feasible else None
               for source, names in ((raw, ("tokens_per_s", "tokens_per_j")),
                                     (latency, ("ttft_s", "tpot_s", "slo_tokens_per_s")))
               for name in names}
    if latency.get("slo") is None:
        metrics["slo_tokens_per_s"] = None
    metrics.update(elapsed_s=elapsed if feasible else None, energy_j=energy if feasible else None)
    if simulation is not None:
        evaluated = simulation["status"] == "evaluated"
        best = simulation.get("best")
        metrics.update(simulated_slo_tokens_per_s=best["slo_output_tokens_per_s"] if best else (
                           0.0 if evaluated else None),
                       simulated_slo_tokens_per_j=best["slo_output_tokens_per_j"] if best else (
                           0.0 if evaluated and any(trial["energy_j"] for trial in simulation["candidates"]) else None))
    return metrics


def _simulation(result):
    if "simulation_unavailable" in result:
        return {"status": "unavailable", "reason": result["simulation_unavailable"]}
    if "simulation" not in result:
        return None
    simulation = result["simulation"]
    if "unverified" in (simulation.get("feasibility_status"), simulation.get("precision_status")):
        if qualification := sram_temperature_status((simulation,)):
            return {"status": "unavailable", "reason": "A sampled profile has unqualified SRAM service.",
                    **qualification, **{key: simulation[key] for key in (
                        "feasibility_status", "infeasibility_reasons", "unverified_reasons", "precision_reasons")
                        if key in simulation}}
        reasons = (*simulation.get("infeasibility_reasons", ()), *simulation.get("unverified_reasons", ()),
                   *simulation.get("precision_reasons", ()))
        return {"status": "unavailable", "reason": " ".join(reasons)}
    return {"status": "evaluated", "best": simulation["best"], "profiled_shapes": simulation["profiled_shapes"],
            "candidates": simulation["candidates"],
            "energy_boundary": "Installed replicas and characterized endpoint standby over the measured wall time."}


def _clocks(observations):
    groups = {}
    for hw, _, report, profile in observations:
        key = (hw.name, tuple(report.effective_clock_ghz.items()), tuple(report.min_clock_ghz.items()),
               tuple(report.clock_limited_by), report.power_limit_w, report.feasible,
               tuple(report.infeasibility_reasons), profile is not None)
        if key not in groups:
            groups[key] = {"hardware": hw.name, "logic_ghz": report.effective_clock_ghz,
                           "minimum_logic_ghz": report.min_clock_ghz, "limited_by": report.clock_limited_by,
                           "power_limit_w_per_rank": report.power_limit_w, "feasible": report.feasible,
                           "reasons": report.infeasibility_reasons, "simulated_profile": profile is not None,
                           "evaluations": int()}
        groups[key]["evaluations"] += 1
    return list(groups.values())


def _windows(hw):
    ledger = hw.meta.get("range_read_windows")
    if ledger is not None:
        return ledger
    return {tier: {"controller_sram": row.get("buffer_tier"),
                   **({"controller_register_link": row["buffer_link"]} if "buffer_link" in row else {}), "controller_host": meta.get("host"),
                   "reservation_bytes": row["reserved_bytes"],
                   "requested_bytes": row["reserved_bytes"], "slots": row["minimum_outstanding_transactions"],
                   "transaction_bytes": row["transaction_bytes"], "baseline_bytes": row["reserved_bytes"],
                   "release": "read response"}
            for tier, meta in hw.meta.get("fabric", {}).get("memory", {}).items()
            if (row := meta.get("read_window"))}


def _reservations(hardware, observations):
    rows = []
    for pool, hw in hardware.items():
        memory = defaultdict(lambda: defaultdict(float))
        for fitted, _, report, _ in observations:
            if fitted is not hw:
                continue
            for level in report.levels:
                peers = (report.options.get("pool_reserved_bytes") or {}).get(level.name, int())
                row = memory[level.name]
                row["installed_bytes"] = next(t.capacity_bytes for t in hw.memory if t.name == level.name)
                window = hw.meta.get("residency", {}).get("controller_buffer_bytes", {}).get(level.name, int())
                buffer = next(tier for tier in hw.memory if tier.name == level.name)
                charged = reservation_bytes(hw, buffer, window)
                row["controller_window_charge_bytes"] = charged
                row["allocatable_bytes"] = level.capacity_bytes - charged
                for key, value in (("resident_bytes", level.used_bytes), ("staging_bytes", level.reserved_staging_bytes),
                                   ("scratch_bytes", level.reserved_scratch_bytes - charged), ("peer_bytes", peers),
                                   ("peak_allocated_bytes", level.used_bytes + level.reserved_staging_bytes
                                    + level.reserved_scratch_bytes + peers)):
                    row[key] = max(row[key], value)
        rows.append({"pool": pool, "tiers_per_rank": dict(memory), "controller_windows_per_rank": _windows(hw)})
    return rows


def _omissions(result, hardware, observations, entries, enabled):
    missing = {}
    if reason := result.get("thermal", {}).get("request_energy_unavailable_reason"):
        missing["request_energy"] = reason
    if any(report.options.get("include_latency") and any(op.units for op in report.ops)
           for _, _, report, _ in observations):
        missing["hardware_barriers"] = _MISSING_MODELS["hardware_barriers"]
    active_dram = [(level, report.options.get("include_latency"))
                   for hw, _, report, _ in observations for level in hw.memory
                   if level.dram_timing and any(row.name == level.name and row.bytes_moved for row in report.levels)]
    if active_dram:
        from noblewoods.range_defaults import standard_dram

        for level, active in active_dram:
            if active and "tRP" in level.dram_timing.get("timings_ns_inputs", {}):
                missing[f"memory.{level.name}.first_row_conflict"] = (
                    f"User-supplied tRP {level.dram_timing['timings_ns']['tRP']:g} ns has no standard range attribution.")
            if active:
                matched = standard_dram(level)
                if not matched:
                    missing[f"memory.{level.name}.refresh_alignment"] = "Matching standard refresh timings are not yet characterized."
                if not matched or matched[1] is None:
                    missing.setdefault(f"memory.{level.name}.first_row_conflict",
                                       "Matching standard precharge timings are not yet characterized.")
        missing["buffered_controller"] = _MISSING_MODELS["buffered_controller"]
        missing["controller_arbitration"] = _MISSING_MODELS["controller_arbitration"]
    if any(level.initial_row_state != "precharged" and enabled for level, enabled in active_dram):
        missing["row_state_refresh_alignment"] = "Entry refresh uses a declared precharged first bank."
    if any(hw.meta.get("fabric", {}).get("wafer_stitch") for hw in hardware.values()):
        missing["buffered_router"] = _MISSING_MODELS["buffered_router"]
    if any(op.collective_by_link for _, _, report, _ in observations for op in report.ops):
        missing["collective_protocol"] = _MISSING_MODELS["collective_protocol"]
    standby = {(entry.term.target["name"], entry.term.target["endpoint"]) for entry in entries
               if entry.term.target["kind"] == "serving_standby"}

    def reason(field):
        if field.endswith(".device_array_timing"):
            return "Device array timing is conditional on the compiled budget or lacks qualified timing evidence."
        if field.endswith(".phy_and_protocol_endpoint"):
            return "Endpoint PHY and protocol timing are uncharacterized."
        return "Unresolved causal stage or input."

    for exposed, _, report, _ in observations:
        scope = next((name for name, hw in hardware.items() if hw is exposed), None)
        prefix = f"pools.{scope}." if scope is not None else ""
        if report.memory_completion:
            missing.update({prefix + field: reason(field)
                            for field in report.memory_completion["missing"]})
        tiers = exposed.meta.get("fabric", {}).get("memory", {})
        for level in report.levels:
            if level.bytes_moved:
                missing.update({prefix + field: explanation for field, explanation in
                                tiers.get(level.name, {}).get("unresolved_reasons", {}).items()})
    for row in result.get("transfers", ()):
        if not row["calls_per_request"] or not row["messages_per_call"]:
            continue
        link = row["link"]
        for side, completions in row.get("endpoint_memory_events", {}).items():
            pool = row[f"{side}_pool"]
            if (link, pool) not in standby:
                missing[f"links.{link}.endpoints.{pool}.standby"] = "External endpoint standby is uncharacterized."
            prefix = f"pools.{pool}."
            endpoint = hardware.get(pool)
            dram_tiers = {level.name for level in endpoint.memory if level.dram_timing} if endpoint else set()
            for completion in completions:
                missing.update({prefix + field: reason(field) for field in completion["missing"]})
                if any(path["tier"] in dram_tiers for path in completion.get("paths", ())):
                    missing[prefix + "copy_refresh_alignment"] = "Copy starts have no captured per-tier refresh budget."
        for field in row["unknown_network_stages"]:
            missing.setdefault(field, reason(field))
    return missing


def _point(result, hardware, observations, identity, enabled, clears=(), entries=()):
    simulation = _simulation(result)
    metrics = _metrics(result, simulation)
    raw = result["results"]
    omissions = _omissions(result, hardware, observations, entries, enabled)
    for field in clears:
        omissions.pop(field, None)
    uncertain = raw["feasible"] is None or raw.get("precision_status") == "unverified"
    state = "infeasible" if raw["feasible"] is False else "incomplete" if uncertain or omissions or (
        simulation and simulation["status"] != "evaluated") else "complete"
    point = {"status": state, "feasible": raw["feasible"],
            **sram_temperature_status((raw,)),
            "infeasibility_reasons": result.get("constraints", raw).get("infeasibility_reasons", []),
            "metrics": metrics, "plan_id": identity, "operating_points": _clocks(observations),
            "reservations": _reservations(hardware, observations), "simulation": simulation,
            "omitted": omissions, "latency_enabled": enabled}
    if result.get("kind") == "serving_graph" and "schedule" in result:
        if result.get("thermal") and raw.get("unverified_reasons"):
            point["unverified_reasons"] = raw["unverified_reasons"]
        point["serving_throughput"] = {key: result["schedule"][key] for key in (
            "throughput_interval_s", "pool_seconds_per_request", "link_seconds_per_request")}
        point["serving_throughput"]["binding"] = result["binding"]
    return point


def _delta(base, scenario):
    return {key: scenario[key] - prior if scenario.get(key) is not None and prior is not None else None
            for key, prior in base.items()}


def _local_costs(result, observations):
    rows = defaultdict(lambda: {"event_count": int(), "local_added_s": float(), "local_added_j": float()})
    credit_paths = []
    routed = "mesh_dims" in result["results"].get("pipeline", {}) or "physical_paths" in result.get("schedule", {})
    for hw, calls, report, profile in observations:
        if profile is not None or not calls:
            continue
        active_seconds = (result["results"].get("step_time_s") or result.get("stages", [{}])[0].get("seconds_per_call")
                          if routed else report.step_time_s)
        for term, delta in hw.meta.get("range_memory_standby", {}).values():
            rows[term]["event_count"] += report.chips * calls
            rows[term]["local_added_j"] += active_seconds * report.chips * delta * calls
        for op in report.ops:
            if issue_s := op.terms_s.get("hardware_issue"):
                term, _ = hw.meta["range_operation_issue"]
                rows[term]["event_count"] += calls
                rows[term]["local_added_s"] += issue_s * calls
            for path in op.collective_by_link.values():
                term = path.get("range_cost")
                if term:
                    rows[term]["event_count"] += path["range_traversals"] * calls
                    rows[term]["local_added_s"] += path["range_local_s"] * calls
            for event in (op.memory_completion or {}).get("paths", ()):
                if credit := event.get("read_credits"):
                    credit_paths.append({"tier": event["tier"], **credit})
                for stage in event["stages"]:
                    if not (term := stage.get("range_cost")):
                        continue
                    row = rows[term]
                    row["event_count"] += calls
                    row["local_added_s"] += stage["local_added_s"] * calls
                    for key in ("already_priced_s", "directional_credit_s", "gross_entry_wait_s",
                                "expected_events", "expected_busy_budget_s"):
                        if key in stage:
                            row[key] = row.get(key, float()) + stage[key] * calls
                    if "touched_pseudochannels" in stage:
                        row["max_touched_pseudochannels"] = max(row.get("max_touched_pseudochannels", int()),
                                                                stage["touched_pseudochannels"])
    for transfer in result.get("transfers", ()):
        for term, record in transfer.get("range_costs", {}).items():
            for key in ("event_count", "local_added_s", "local_added_j"):
                rows[term][key] += record[key]
            if "already_priced_s" in record:
                rows[term]["already_priced_s"] = rows[term].get("already_priced_s", float()) + record["already_priced_s"]
            if "expected_events" in record:
                rows[term]["expected_events"] = rows[term].get("expected_events", float()) + record["expected_events"]
        for side in transfer.get("endpoint_memory_events", {}).values():
            for completion in side:
                for event in completion.get("paths", ()):
                    if credit := event.get("read_credits"):
                        credit_paths.append({"tier": event["tier"], **credit})
    for term, record in result.get("range_port_costs", {}).items():
        rows[term].update(record)
        simulated = result.get("simulation", {}).get("best")
        if simulated:
            rows[term]["simulated_endpoint_standby_j"] = record["installed_w"] * simulated["measurement_s"]
    return rows, credit_paths


def _projection_evaluation(number, kind, identity, observations, values):
    basis = [(hw.name, weight, report.effective_clock_ghz) for hw, weight, report, profile in observations
             if profile is None]
    return {"id": number, "kind": kind, "plan_id": identity,
            "physical_calls": len(basis),
            "call_basis_id": sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest(),
            "rank_pricing": "fresh" if kind == "fixed_plan_replay" else "captured",
            "priced_values": dict(values)}


def _resolved_fields(hardware):
    return [f"pools.{pool}.{field}" if pool is not None else field for pool, hw in hardware.items()
            for field in hw.meta.get("range_resolved_missing", ())]


def _replayed_projection(plan, entries, endpoint, point, captured_result, baseline, number, enabled):
    observations, evaluation = [], None
    captured = baseline["evaluation"]
    identity = captured["plan_id"]
    values = {name: value for name, value in point["values"].items() if value}
    try:
        hardware, links = perturb(plan, entries, endpoint) if values else ({}, {})
        with warnings.catch_warnings(record=True):
            priced = plan.replay(hardware=hardware, links=links, view="fixed_clock", observations=observations,
                                 reprice_unchanged=True)
        evaluation = _projection_evaluation(number, "fixed_plan_replay", identity, observations, values)
        if _plan_identity(observations) != identity:
            raise ReplayUnavailable("Independent replay changed the captured residency, kernels or tile geometry.")
        if evaluation["call_basis_id"] != captured["call_basis_id"]:
            raise ReplayUnavailable("Independent replay changed the captured physical call weights or operating clocks.")
        clears = _resolved_fields(hardware)
        replayed = _point(priced, {**plan.hardware, **hardware}, observations, identity, enabled, clears, entries)
        if replayed.get("sram_temperature_failures"):
            return unavailable_projection(replayed, evaluation)
        if (replayed["feasible"] is not point["feasible"]
                or (replayed["metrics"]["tokens_per_s"] is None) != (point["metrics"]["tokens_per_s"] is None)):
            raise ReplayUnavailable("Independent replay differs from the named arm's qualification state.")
        projection = serving_projection(priced, replayed, evaluation, captured_result=captured_result,
                                        resolved_fields=clears)
        if values or projection["status"] != "projected":
            return projection

        def physical_calls(rows):
            return [(hw.name, calls, report.effective_clock_ghz, report.step_time_s, report.energy_by_component)
                    for hw, calls, report, profile in rows
                    if profile is None]

        if (baseline["status"] != "projected"
                or projection["qualification_status"] != baseline["qualification_status"]
                or not reconciles(physical_calls(plan.observations), physical_calls(observations)) or
                not all(reconciles(baseline[field], projection[field]) for field in
                        ("basis", "token_kind", "tokens", "interval_s", "energy_j", "ledger", "metrics"))):
            raise ReplayUnavailable("Independent replay does not reconcile with the equivalent captured schedule.")
        evaluation["equivalent_to"] = "optimistic"
        return projection
    except _REPLAY_ERRORS as exc:
        return unavailable_projection(point, evaluation, str(exc))


def estimate_range(result, plan, active, excluded, enabled):
    identity = _plan_identity(plan.observations)
    optimistic = _point(result, plan.hardware, plan.observations, identity, enabled)
    scenarios, local, probes = {}, {}, {}
    serving = result.get("kind") == "serving_graph"
    evaluations = 0

    def replay(entries, point):
        nonlocal evaluations
        key = tuple((entry.term.id, entry.added(point)) for entry in entries if entry.added(point))
        if not key and not any(entry.term.target["kind"] == "serving_standby" for entry in entries):
            return optimistic, {}, []
        coverage = tuple(entry.term.id for entry in entries if entry.term.target["kind"] == "serving_standby")
        cache_key = key, coverage
        if cache_key in probes:
            return probes[cache_key]
        if not key:
            cleared = _point(result, plan.hardware, plan.observations, identity, enabled,
                             entries=entries)
            return cleared, {}, []
        evaluations += 1
        observations = []
        hardware, links = {}, {}
        try:
            hardware, links = perturb(plan, entries, point)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                priced = plan.replay(hardware=hardware, links=links, view="fixed_clock", observations=observations)
            if _plan_identity(observations) != identity:
                raise ReplayUnavailable("retimed call changed the captured residency, kernel membership or tile geometry")
            clears = _resolved_fields(hardware)
            scenario = _point(priced, {**plan.hardware, **hardware}, observations, identity, enabled, clears, entries)
            if caught:
                from noblewoods.design import _host_process_warning

                scenario["diagnostics"] = list(dict.fromkeys(str(item.message) for item in caught
                                                             if not _host_process_warning(item)))
            accounting, credits = ({}, []) if scenario.get("sram_temperature_failures") else _local_costs(
                priced, observations)
            from noblewoods.design import _check_finite_numbers

            _check_finite_numbers(scenario, "estimate_range")
            _check_finite_numbers(accounting, "estimate_range.terms")
            scenario["credit_events"] = credits
            if links and not scenario.get("sram_temperature_failures"):
                scenario["serving_wire"] = [{key: row[key] for key in (
                    "link", "source_pool", "target_pool", "overlap", "link_seconds_per_request", "wire_hold_s_per_request",
                    "wire_completion_delay_s_per_request") if key in row} for row in priced["transfers"]]
        except _REPLAY_ERRORS as exc:
            state = "infeasible" if isinstance(exc, CapacityError) else "unavailable"
            scenario = {"status": state, "feasible": False if state == "infeasible" else None,
                        "infeasibility_reasons": [str(exc)], "metrics": dict.fromkeys(_METRICS),
                        "plan_id": identity, "operating_points": _clocks(observations),
                        "reservations": _reservations({**plan.hardware, **hardware}, observations),
                        "omitted": optimistic["omitted"], "latency_enabled": enabled}
            accounting, credits = {}, []
        probes[cache_key] = scenario, accounting, credits
        return probes[cache_key]

    points = ("low", "high") if any(entry.added("low") != entry.added("high") for entry in active) else ("high",)
    for point in points:
        label = f"realistic_{point}" if len(points) > 1 else "realistic"
        scenario, _, _ = replay(active, point)
        scenarios[label] = {**scenario, "delta_from_optimistic": _delta(optimistic["metrics"], scenario["metrics"]),
                            "values": {entry.term.id: entry.added(point) for entry in active}}
    joint_replays = evaluations

    for entry in active:
        term = entry.term
        records = {}
        for label, point in zip(scenarios, points):
            _, joint_counts, _ = replay(active, point)
            count = joint_counts.get(term.id, {})
            added = entry.added(point)
            scope, _, _ = replay((entry,), point)
            default = int() if not added or scope["status"] == "complete" else None
            case_status = (scope["status"] if term.target["kind"] == "controller_scenarios" or count
                           or default is None else "inapplicable")
            if not count and not added:
                case_status = "already priced"
            resolved = added
            if term.target["kind"] == "memory_idle_read":
                count = count or {}
                visits = count.get("event_count")
                resolved = count["local_added_s"] * 1e9 / visits if visits else None
            records[label] = {"value": getattr(term, point), "added_value": resolved,
                              **({"added_value_scope": "Mean unpriced ns per active first read"}
                                 if term.target["kind"] == "memory_idle_read" else {}),
                              **(count or dict.fromkeys(("event_count", "local_added_s", "local_added_j"), default)),
                              "status": case_status,
                              "reasons": scope["infeasibility_reasons"],
                              "metric_limits": scope.get("metric_limits", {}),
                              "delta_from_optimistic": _delta(optimistic["metrics"], scope["metrics"])}
        local[term.id] = {**asdict(term), "event": term.boundary.event, "priced_value": entry.priced, "cases": records}

    controller_entries = tuple(entry for entry in active if entry.term.target["kind"] == "controller_scenarios")
    controller_range = {}
    if controller_entries:
        endpoints = {name: replay(controller_entries, point)[0]["metrics"]["elapsed_s"]
                     for name, point in (("fast", "low"), ("slow", "high"))}
        if all(value is not None for value in endpoints.values()):
            low, high = sorted(endpoints.values())
            controller_range = {"controller_elapsed_s": {"low": low, "high": high, "endpoints_s": endpoints,
                                "scope": "conditional controller scenarios"}}

    if serving:
        captured = _projection_evaluation(0, "captured_schedule", identity, plan.observations, ())
        baseline = serving_projection(result, optimistic, captured)
        optimistic["nominal_projection"] = baseline
        for number, (scenario, endpoint) in enumerate(zip(scenarios.values(), points), start=1):
            if scenario.get("sram_temperature_failures"):
                projection = unavailable_projection(scenario, None)
            elif scenario["status"] in {"infeasible", "unavailable"}:
                reason = next(iter(scenario["infeasibility_reasons"]), "Serving schedule qualification failed.")
                projection = unavailable_projection(scenario, None, reason)
            else:
                projection = _replayed_projection(plan, active, endpoint, scenario, result, baseline, number, enabled)
            scenario["nominal_projection"] = projection

    return {"optimistic": optimistic, **scenarios, **controller_range, "terms": local, "units": _METRICS,
            "excluded_terms": [{**asdict(entry.term), "disabled_by": entry.disabled_by} for entry in excluded], "replays": evaluations,
            "joint_replays": joint_replays,
            "energy_boundary": result.get("comparison_scope", {}).get("energy_boundary",
                "Analytical energy for active stage replicas and active transfer endpoints per request."),
            "denominator": result.get("comparison_scope", {}).get("denominator",
                f"{result['results'].get('token_kind', 'output')} tokens committed per serving request or round"),
            "local_scope": "First-beat charges count the causal visits represented in an evaluated rank call or expected serving request. "
                           "Collective startup counts the traversals in the backend's latency formula. "
                           "Wafer work counts directed hops. Isolated serving counts expected messages per request.",
            "software_scope": _MISSING_MODELS["software_dispatch"],
            "scope": "Conditional estimates for the captured work. Unresolved costs remain unspecified. "
                     "Individual end-to-end changes need not add to the joint change. "
                     "Replays use the optimistic operating clocks."}
