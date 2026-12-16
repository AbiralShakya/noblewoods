"""Serve a complete decode call on the declared physical pipeline route."""

from dataclasses import replace

from noblewoods.hardware_coverage import scale
from noblewoods.fixed_plan import product_call_weight
from noblewoods.routed_pipeline import evaluate_routed_pipeline
from noblewoods.serving_context import DecodeShape, rotary_residence_contexts, validate_context_sum
from noblewoods.thermal import sram_temperature_status


def _response(results):
    """A call's response completes before a host still submitting frees the route for the next call."""
    return results["pipeline"].get("completion_latency_s", results["step_time_s"])


def routed_serving(policy, stages, pools, _edges, _links, raw_schedule, options, detail,
                   output_lengths=(), decode_shape=None, *, residence=None, residence_scenarios=()):
    from noblewoods.serving import (_clock_profile, _finish, _merge_capacity, _prefill_fraction,
                                    _reserve_pool_capacity, _serving_defaults, _stage_options)

    stage, = stages.values()
    pool = pools[stage.pool]
    options = _stage_options(pool, options)
    demand = raw_schedule.get("requests", {})
    if not isinstance(demand, dict):
        raise ValueError("schedule.requests must be a mapping")
    if set(demand) - {"decode_tokens", "prefill_fraction", "context_policy", "validate_context_sum"}:
        raise ValueError("routed pipeline requests support decode_tokens, prefill_fraction, context_policy "
                         "and validate_context_sum")
    context = demand.get("context_policy", "final")
    if context not in ("final", "growing") or (context == "growing" and stage.scenario.phase != "decode"):
        raise ValueError("schedule.requests.context_policy must be final or growing on a decode route")
    validate_sum = validate_context_sum(demand, context)
    from noblewoods.design import _positive_integer

    count = _positive_integer(demand.get("decode_tokens", _serving_defaults()["decode_tokens"]),
                              "schedule.requests.decode_tokens")
    if stage.scenario.phase == "prefill" and "decode_tokens" in demand:
        raise ValueError("decode_tokens applies to a decode stage")
    uses = count
    fraction = _prefill_fraction(demand, stages)
    if stage.scenario.phase == "prefill":
        uses = fraction
    peak = decode_shape.peak if decode_shape else stage.scenario.seq_len + count - 1
    contextual = replace(stage.scenario, seq_len=peak)
    rules = [*stage.placement, *pool.placement]
    if context == "growing" and residence is None:
        residence = {}
        shape = decode_shape or DecodeShape(((stage.scenario.seq_len, count),))
        residence_scenarios = (*residence_scenarios, *(
            replace(stage.scenario, seq_len=length)
            for length in rotary_residence_contexts(shape, count, options, validate_sum) if length != peak
        ))
    peak_profiles = ()

    def capture(workloads, reports):
        nonlocal peak_profiles
        peak_profiles = workloads, reports

    with product_call_weight(uses, nested=True):
        report = evaluate_routed_pipeline(pool.hardware, stage.source, contextual, options,
                                          rules or None, detail=detail, pipeline=stage.layer_pipeline,
                                          profile_observer=capture, residence=residence,
                                          residence_scenarios=residence_scenarios)
    raw = report["results"]
    row = {"name": stage.name, "pool": stage.pool, "phase": stage.scenario.phase,
           "model": stage.source.ref, "partition": stage.partition,
           "seconds_per_call": raw["step_time_s"], "energy_j_per_call": raw["system_energy_j"],
           "calls_per_request": uses, "service_seconds_per_request": raw["step_time_s"] * uses,
           "energy_j_per_request": scale(raw["system_energy_j"], uses),
           "active_ranks": report["workload"]["active_ranks"],
           "installed_ranks_per_replica": pool.hardware.system.chips, "replicas": pool.replicas,
           "feasible": raw["feasible"], "constraints": report["constraints"],
           **sram_temperature_status((raw,)),
           "nominal_feasible": raw["feasible"] is True or raw.get("nominal_tokens_per_s") is not None,
           "fixed_operation_time": report.get("fixed_operation_time"),
           # The first output is visible at the first call's response. Successive calls, TPOT and
           # throughput keep the full service interval, which covers any host tail.
           "first_response_seconds": _response(raw),
           "response_tail_seconds": raw["step_time_s"] - _response(raw),
           **({"layer_pipeline": raw["pipeline"]} if "completion_status" in raw["pipeline"] else {}),
           "infeasibility_reasons": report["constraints"]["infeasibility_reasons"]}
    capacity = {}
    clocks = {}

    def record_clocks(length, reports):
        for index, report in enumerate(reports):
            if clock := _clock_profile(report, length):
                clocks[length, index] = {**clock, "pipeline_stage": index}

    def remember(assessment):
        _merge_capacity(capacity, {
            key: {"persistent_bytes": tier["used"], "workspace_bytes":
                  tier["reserved_staging"] + tier["reserved_scratch"], "capacity_bytes": tier["total"]}
            for key, tier in assessment["constraints"]["capacity_bytes"].items()
        })

    programs, reports = peak_profiles
    record_clocks(peak, reports)
    extra = {}
    if context != "growing":
        remember(report)
    if context == "growing":
        from noblewoods.serving_context import (context_transitions, decode_trajectory,
                                                physical_regime, redact_missing_energy)

        failures = list(row["infeasibility_reasons"])
        shape = decode_shape or DecodeShape(((stage.scenario.seq_len, count),))
        peak_regime = tuple(physical_regime(report) for report in reports)
        for profile in reports:
            _merge_capacity(capacity, _reserve_pool_capacity(pool, [(stage, profile)]))
        boundaries = [context_transitions(shape, count, program, rules, None)
                      for program in programs]
        transitions = set().union(*(boundary.live_steps for boundary in boundaries))
        rounded = set().union(*(boundary.rounded_steps for boundary in boundaries)) - transitions
        regimes = {}
        responses = {}

        missing_energy = False

        def measure(index):
            nonlocal missing_energy
            sample = raw
            length = shape.context(index)

            def observe(_, reports):
                regimes[index] = tuple(physical_regime(report) for report in reports)
                record_clocks(length, reports)
                for profile in reports:
                    _merge_capacity(capacity, _reserve_pool_capacity(pool, [(stage, profile)]))

            if length == peak:
                regimes[index] = peak_regime
            else:
                scenario = replace(stage.scenario, seq_len=length)
                other = evaluate_routed_pipeline(pool.hardware, stage.source, scenario, options,
                                                 rules or None, pipeline=stage.layer_pipeline,
                                                 profile_observer=observe, residence=residence)
                failures.extend(other["constraints"]["infeasibility_reasons"])
                sample = other["results"]
            row.update(sram_temperature_status((row, sample)))
            responses[index] = _response(sample)
            energy = sample["system_energy_j"]
            missing_energy |= energy is None
            return sample["step_time_s"], energy or float()

        trajectory = decode_trajectory(count, measure, transitions=transitions | rounded,
                                       regime=regimes.__getitem__, validate_sum=validate_sum)
        if missing_energy:
            redact_missing_energy(trajectory.evidence)
        if validate_sum:
            validation = trajectory.evidence["exact_sum_validation"]
            width = stage.scenario.batch
            validation["request" if width == 1 else "cohort"] = {
                "width": width, "energy_basis": "full request" if width == 1 else "full physical cohort",
                **{key: value for key, value in validation.items() if key not in ("segments", "profile_count")},
            }
        seconds, joules = trajectory.total()
        first_interval = trajectory.total(stop=1)[0]
        row.update(service_seconds_per_request=seconds, energy_j_per_request=None if missing_energy else joules,
                   first_decode_seconds=first_interval, first_response_seconds=responses[0],
                   response_tail_seconds=first_interval - responses[0],
                   feasible=False if failures else None if row.get("sram_temperature_failures") else raw["feasible"],
                   infeasibility_reasons=list(dict.fromkeys(failures)))
        extra = {"decode_trajectory": {"context_start": shape.context(0),
                                       "context_stop_inclusive": shape.context(count - 1),
                                       "peak_context": peak, **trajectory.evidence},
                 "tpot_by_output_length_s": {
                     n: trajectory.total(start=1, stop=n)[0] / (n - 1) if n > 1 else None
                     for n in sorted(set(output_lengths or (count,)))}}
    if clocks:
        row["clock_profiles"] = [clocks[key] for key in sorted(clocks)]
    assumptions = tuple(report["assumptions"])
    if residence is not None:
        assumptions += ("Each physical pipeline stage reserves its peak resident state on fixed ranks and tiers.",)
    return _finish(policy, [row], [], raw["tokens_per_step_system"] * uses, pools,
                     ({stage.name: report} if detail else {}), assumptions,
                     {"decode_tokens_per_sequence": count if stage.scenario.phase == "decode" else None,
                      "physical_paths": report["constraints"]["path_costs"],
                      "physical_paths_basis": "one routed call at the reported context",
                      "shared_pool_capacity": {stage.pool: capacity}, **extra})
