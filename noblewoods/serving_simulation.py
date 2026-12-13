"""Bridge serving graphs to request-level latency and SLO evaluation."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from functools import lru_cache

from noblewoods.fabric import _keys
from noblewoods.hardware_coverage import energy_value, nullable_sum, scale
from noblewoods.latency import (BatchingPolicy, Resource, ServingPlan, SLO,
                                Stage, StepTiming, TransferLeg, optimize_serving)
from noblewoods.serving_transport import copy_seconds, idle_board_watts, installed_idle_board_watts


_EXPERT_PROFILE_CACHE_LIMIT = 64


class UnverifiedProfile(ValueError):
    """An admitted request shape lacks verified expert service."""

    def __init__(self, shape, report):
        status = report.expert_status()
        self.status = {key: status[key] for key in ("feasibility_status", "precision_status")}
        for key in ("unverified_reasons", "precision_reasons"):
            self.status[key] = [f"{shape}: {reason}" for reason in status[key]]
        super().__init__(" ".join(self.status["unverified_reasons"] + self.status["precision_reasons"]))


def _padded_width(stage, width):
    """A routed call has equally sized token-owner slices, including inactive positions."""
    if stage.source.build.get("expert_routing") is None:
        return width
    parallel = stage.scenario.parallelism
    quantum = parallel.tp * parallel.microbatches
    # For decode there is one token per position. Prefill's token count
    # also depends on length, so validate its realized calls as built.
    return ((width + quantum - 1) // quantum * quantum) if stage.scenario.phase == "decode" else width


def request_profiles(stages, requests, simulation, chunk):
    """Request shapes and their largest admitted padded calls for each stage."""
    from noblewoods.design import _positive_integer

    if not isinstance(simulation, dict):
        raise ValueError("schedule.simulation must be a mapping")
    _keys(simulation, ["duration_s", "arrival_rates_rps"],
          ["warmup_s", "batching", "max_batch_size", "batch_wait_s", "seed", "arrival_process", "objective",
           "priority"])
    if chunk is not None:
        _positive_integer(chunk, "schedule.requests.prompt_chunk_tokens")
    if simulation.get("priority", "fifo") not in ("fifo", "decode_first", "prompt_first"):
        raise ValueError("schedule.simulation.priority must be fifo, decode_first or prompt_first")
    prompt_stages = [s for s in stages.values() if s.scenario.phase == "prefill"]
    decode_stages = [s for s in stages.values() if s.scenario.phase == "decode"]
    if len(decode_stages) != 1 or len(prompt_stages) > 1:
        raise ValueError("request simulation needs one decode stage and optionally one prefill stage")
    decode = decode_stages[0]
    max_batch = _positive_integer(simulation.get("max_batch_size", decode.scenario.batch),
                                  "schedule.simulation.max_batch_size")
    populations = {
        name: tuple(r for r in requests if stage.scenario.phase == "prefill" or not chunk or r.output_tokens > 1)
        for name, stage in stages.items()
    }
    shapes = {}
    for name, cases in populations.items():
        if not cases:
            continue
        stage = stages[name]
        if stage.partition or stage.scenario.parallelism.dp != 1:
            raise ValueError("request simulation uses full prefill/decode stages and one DP group per pool replica")
        if stage.source.is_fixed and (max_batch != 1 or stage.scenario.batch != 1 or any(
            r.prompt_tokens != stage.scenario.seq_len
            or (stage.scenario.phase == "decode" and r.output_tokens != 1)
            for r in cases
        )):
            raise ValueError(f"stage {stage.name} uses a fixed operation table. Set "
                             "schedule.simulation.max_batch_size to 1 and use its exact context and a "
                             "single decode output per request, or use a model configuration.")
        if _padded_width(stage, max_batch) != max_batch:
            raise ValueError(f"schedule.simulation.max_batch_size: stage {stage.name} needs a whole number "
                             "of routed token-owner slices")
        shapes[name] = (max_batch, max(
            r.prompt_tokens if stage.scenario.phase == "prefill" else r.prompt_tokens + r.output_tokens - 1
            for r in cases))
    return requests, shapes, max_batch


def _check_expert_residence(report, admitted, field, peak):
    """Reserve padded slots at their largest mapped extent, including queued live requests."""
    ranks = {row["ep_rank"]: row for row in report.expert_routing["ranks"]
             if row["ep_group"] == row["expert_tp_shard"] == 0}
    for lane, (current, largest) in enumerate(zip(report.expert_residency_by_lane, admitted, strict=True)):
        remaining = defaultdict(float)
        for record in largest.values():
            remaining[record.level] += record.charged_bytes
        for record in current:
            home = largest.get(record.tensor)
            if home is None:
                raise ValueError(f"{field}: {record.tensor} has no admitted residence on expert lane {lane}")
            if home.level != record.level or home.fmt != record.fmt:
                raise ValueError(f"{field}: live tensor {record.tensor} on expert lane {lane} needs "
                                 f"{home.level}/{home.fmt} and {record.level}/{record.fmt}; "
                                 "use one feasible home across the admitted profiles")
            if record.charged_bytes > home.charged_bytes:
                raise ValueError(f"{field}: live tensor {record.tensor} on expert lane {lane} needs "
                                 f"{record.charged_bytes:g} B beyond its admitted {home.charged_bytes:g} B")
            remaining[home.level] -= record.charged_bytes
        for tier, usage in ranks[lane]["capacity_by_tier"].items():
            required = usage["required_bytes"] + max(0.0, remaining[tier])
            if required > usage["capacity_bytes"]:
                raise ValueError(f"{field}: expert lane {lane} needs {required:g} B in {tier} for live slots "
                                 f"and call workspace, with {usage['capacity_bytes']:g} B installed")
            peak[tier] = max(required, peak.get(tier, 0.0))


def simulate_graph(stages, pools, transfers, links, options, profiles, simulation, slo, *,
                   chunk, analytical_policy):
    """Evaluate offered loads using the same model and placement as the isolated graph."""
    from noblewoods.design import _workload
    from noblewoods.fixed_plan import product_input, product_profile
    from noblewoods.serving import _kv_endpoint, _payload_kv, _stage_pool_options, _stage_score
    from noblewoods.serving import (_chunk_handoff_payload, _handoff_geometry, _kv_endpoint, _nonterminal_prompt, _payload_kv,
                                    _prompt_chunk, _shared_stage_plans, _stage_pool_options, _stage_score,
                                    _terminal_prompt)

    if not isinstance(slo, dict) or not {"ttft_s", "tpot_s"} <= slo.keys():
        raise ValueError("schedule.simulation needs both schedule.slo.ttft_s and schedule.slo.tpot_s")
    if len(transfers) > 1 or any(t["tensor"] != "kv_cache" for t in transfers):
        raise ValueError("request simulation supports one causal KV handoff")
    requests, shapes, max_batch = profiles
    stages = {name: stages[name] for name in shapes}
    decode = next((s for s in stages.values() if s.scenario.phase == "decode"), None)
    prompt = next((s for s in stages.values() if s.scenario.phase == "prefill"), None)
    batching = BatchingPolicy(simulation.get("batching", BatchingPolicy.mode))
    arrivals = simulation["arrival_rates_rps"]
    if not isinstance(arrivals, list) or not arrivals:
        raise ValueError("schedule.simulation.arrival_rates_rps must be a nonempty list")
    compile_resources, plan_stages, capacity, busiest = {}, {}, {}, {}
    expert_admission, expert_capacity, expert_idle = {}, {}, {}
    precision = set()
    has_experts = any(stage.source.build.get("expert_routing") is not None for stage in stages.values())

    profiled_shapes = set()

    def build_call(name, batch, length, prompt_call=None, *, geometry=False):
        stage = _handoff_geometry(stages[name]) if geometry else stages[name]
        if chunk and name == prompt.name:
            if prompt_call is None:
                return _terminal_prompt(stage, batch, length, chunk)
            prefix, width, terminal = prompt_call
            return _prompt_chunk(stage, batch=batch, prefix=prefix, width=width, last=terminal)
        return _workload(stage.source, replace(stage.scenario, batch=batch, seq_len=length))

    admitted = {name: build_call(name, width, peak) for name, (width, peak) in shapes.items()}
    variants = []
    if chunk and prompt is not None:
        width, peak = shapes[prompt.name]
        if peak > chunk:
            variants.append((prompt.name, _nonterminal_prompt(prompt, width, admitted[prompt.name], chunk)))
    pool_plans = _shared_stage_plans(stages, pools, admitted, options, independent_requests=False, include_single=True,
                                    variants=variants)

    @lru_cache(maxsize=_EXPERT_PROFILE_CACHE_LIMIT if has_experts else 8)
    def profile(name, batch, length, prompt_call=None):
        profiled_shapes.add((name, batch, length, prompt_call))
        stage = stages[name]
        residence = "shared-residency " if name in pool_plans else ""
        width, peak = shapes[name]
        workload = (admitted[name] if (batch, length) == (width, peak) and prompt_call is None else product_input(
            ("simulation workload", name, batch, length, prompt_call),
            lambda: build_call(name, batch, length, prompt_call),
            missing=f"stage {name}: uncaptured {residence}batch {batch}, context {length}"))
        pool = pools[stage.pool]
        policy = _stage_pool_options(pool_plans, stage, pool, workload, {**options, "provenance": False})
        with product_profile((name, batch, length, prompt_call)):
            report = _stage_score(stage, pool, workload, policy)
        if name in pool_plans:
            tiers = capacity.setdefault(stage.pool, {})
            for level in report.levels:
                peer = policy["_pool_reserved_bytes"][level.name]
                required = peer + level.used_bytes + level.reserved_scratch_bytes + level.reserved_staging_bytes
                tiers[level.name] = max(required, tiers.get(level.name, 0.0))
                if level.busiest_reticle_bytes is not None:
                    reticles = busiest.setdefault(stage.pool, {})
                    reticles[level.name] = max(level.busiest_reticle_bytes, reticles.get(level.name, 0.0))
        if report.feasible is False:
            raise ValueError(f"stage {name} at batch {batch}, context {length} is infeasible: "
                             + "; ".join(report.infeasibility_reasons))
        if report.expert_routing is not None:
            check = report.expert_routing["precision_status"]
            if report.feasible is None or check == "unverified":
                raise UnverifiedProfile(f"stage {name} at batch {batch}, context {length}", report)
            if report.expert_routing["step_dynamic_energy_upper_bound_j"] is None:
                missing = report.expert_routing["missing_evidence"]["energy"]
                reason = ", ".join(missing) or "device energy model"
                error = UnverifiedProfile(f"stage {name} at batch {batch}, context {length}", report)
                error.status["precision_status"] = "unverified"
                error.status["precision_reasons"].append(f"stages.{name}.workload energy unavailable: {reason}")
                raise error
            precision.add(check)
            if name in expert_admission:
                _check_expert_residence(report, expert_admission[name],
                                        f"schedule.simulation: stages.{name}.workload at batch {batch}, context {length}",
                                        expert_capacity[stage.pool])
        return workload, report

    for stage in stages.values():
        width, peak = shapes[stage.name]
        # A replica has at most the profiled batch's state slots, including queued requests.
        # Test the largest independently legal prompt and final context before admitting jobs.
        _, representative = profile(stage.name, width, peak)
        if representative.expert_routing is not None:
            admission = tuple({record.tensor: record for record in lane}
                              for lane in representative.expert_residency_by_lane)
            expert_admission[stage.name] = admission
            expert_capacity[stage.pool] = {}
            expert_idle[stage.pool] = idle_board_watts(representative)
            _check_expert_residence(representative, admission, f"schedule.simulation: stages.{stage.name}.workload",
                                    expert_capacity[stage.pool])
    admitted_pools = {stage.pool for stage in stages.values()}
    for name, pool in pools.items():
        ranks = pool.hardware.system.chips
        standby = 0.0
        if "serving_adapter_idle_w" not in pool.hardware.meta and "static_power" not in options["exclude_terms"]:
            standby = sum(path["endpoints"][name].idle_w for path in links.values() if name in path["endpoints"])
        idle = expert_idle[name] if name in expert_idle else installed_idle_board_watts(pool.hardware, options)
        compile_resources[f"pool:{name}"] = Resource(
            replicas=pool.replicas, max_batch_size=max_batch, batch_wait_s=simulation.get("batch_wait_s", float()),
            idle_watts_per_replica=scale(idle, ranks),
            max_resident_requests_per_replica=max_batch if name in admitted_pools else None,
            standby_watts_per_replica=standby * ranks)
    for name in links:
        compile_resources[f"link:{name}"] = Resource(max_batch_size=max_batch, replica_affinity=False)

    # Padding takes the maximum length of the batch positions, so it cannot
    # introduce a length outside this union. Any width through the admission
    # limit can be dispatched, including a short batch after a wait.
    for name in expert_admission:
        stage = stages[name]
        if stage.scenario.phase == "decode":
            calls = {(length, None) for request in requests for length in
                     range(request.prompt_tokens + bool(chunk), request.prompt_tokens + request.output_tokens)}
        elif chunk:
            calls = set()
            for request in requests:
                for prefix in range(0, request.prompt_tokens, chunk):
                    width = min(chunk, request.prompt_tokens - prefix)
                    end = prefix + width
                    calls.add((end, (prefix, width, end == request.prompt_tokens)))
        else:
            calls = {(request.prompt_tokens, None) for request in requests}
        for width in sorted({_padded_width(stage, n) for n in range(1, max_batch + 1)}):
            for length, call in sorted(calls):
                profile(name, width, length, call)

    def device_call(stage):
        @lru_cache(maxsize=2048)
        def priced(width, length, call):
            _, report = profile(stage.name, width, length, call)
            joint = report.expert_routing
            if joint is not None:
                seconds = max(report.step_time_s, joint["step_time_upper_bound_s"])
                idle = scale(idle_board_watts(report), pools[stage.pool].hardware.system.chips)
                return StepTiming(seconds, nullable_sum(joint["step_dynamic_energy_upper_bound_j"], scale(idle, seconds)))
            spare = pools[stage.pool].hardware.system.chips - report.chips
            spare_idle = scale(idle_board_watts(report), spare)
            return StepTiming(report.step_time_s, nullable_sum(energy_value(report), scale(spare_idle, report.step_time_s)))

        def prompt_key(request):
            return request.prompt_tokens, request.prompt_progress_tokens

        def timing(batch):
            if chunk and stage.name == prompt.name:
                prompt_tokens, prefix = prompt_key(batch[0])
                width = min(chunk, prompt_tokens - prefix)
                return priced(_padded_width(stage, len(batch)), prefix + width, (prefix, width, prefix + width == prompt_tokens))
            # The padded invocation keeps its physical width. Inactive rows
            # use the live shape for pricing, with dummy KV traffic and no
            # request residency or write to a finished request's cache.
            length = max((r.prompt_tokens if stage.scenario.phase == "prefill" else
                          r.prompt_tokens + r.generated_tokens) for r in batch if r.active)
            return priced(_padded_width(stage, len(batch)), length, None)
        return Stage(stage.name, f"pool:{stage.pool}", timing)

    token_step = (decode.name,) if decode else ()
    if decode:
        plan_stages[decode.name] = device_call(decode)
    first_token = token_step
    if prompt:
        plan_stages[prompt.name] = device_call(prompt)
        first_token = (prompt.name, *first_token)
    labels = dict(zip(stages, stages))
    handoff = None
    if transfers and decode:
        transfer = transfers[0]
        path = links[transfer["link"]]
        channel = f"link:{transfer['link']}"

        @lru_cache(maxsize=2048)
        def kv_bytes(lengths):
            if chunk:
                return _chunk_handoff_payload(prompt, decode, Counter(lengths), chunk)
            sizes = {}
            for length in lengths:
                source = build_call(prompt.name, 1, length, geometry=True)
                target = build_call(decode.name, 1, length, geometry=True)
                for tensor, size in _payload_kv(prompt, decode, source, target).items():
                    sizes[tensor] = sizes.get(tensor, float()) + size
            return sizes

        for length in {request.prompt_tokens for request in requests if not chunk or request.output_tokens > 1}:
            kv_bytes((length,))

        def payload(batch):
            active = tuple(r.prompt_tokens for r in batch if r.active)
            return kv_bytes(active)

        def endpoint_report(stage, batch):
            length = max(r.prompt_tokens for r in batch if r.active)
            if chunk and stage is decode and stage.name in expert_admission:
                length += 1
            return profile(stage.name, _padded_width(stage, len(batch)), length)[1]

        def check_power(stage, static, seconds, joules, leg, *, memory_copy=False, wire=None):
            power = pools[stage.pool].transport_power
            if power is not None:
                label = f"schedule.simulation pool {stage.pool}, {channel} {leg}"
                if reason := power.check(static, seconds, joules, label, memory_copy=memory_copy, wire=wire):
                    raise ValueError(reason)

        def pace(stage, report, seconds, peak_j, label):
            pool = pools[stage.pool]
            reserve = pool.transport_power.reserve_w if pool.transport_power else 0.0
            return copy_seconds(pool.hardware, report, seconds, peak_j, label, additional_idle_w=reserve)

        def memory_copy(stage, writes):
            def timing(batch):
                hw = pools[stage.pool].hardware
                report = endpoint_report(stage, batch)
                seconds, dynamic_j, rank_peak_j = _kv_endpoint(
                    hw, stage, report, payload(batch), writes=writes, include_rank_peak=True)
                static = idle_board_watts(report)
                peak_j = rank_peak_j if "serving_adapter_idle_w" in hw.meta else dynamic_j
                label = f"{stage.name} KV {'write' if writes else 'read'}"
                seconds = pace(stage, report, seconds, peak_j, label)
                check_power(stage, static, seconds, peak_j, "memory copy", memory_copy=True)
                return StepTiming(seconds, nullable_sum(dynamic_j, scale(static, hw.system.chips * seconds)))
            return timing

        from noblewoods.range_transport import message_leg

        wire_idle = sum(message_leg(path, 0, 0).endpoint_w.values())
        if wire_idle:
            compile_resources[channel] = replace(compile_resources[channel], idle_watts_per_replica=wire_idle)

        def wire(batch):
            size = sum(payload(batch).values())
            leg = message_leg(path, size, 1)
            seconds, dynamic_j = leg.hold_s, leg.dynamic_j
            held_idle_j = 0.0
            if holds:
                for stage in (prompt, decode):
                    static = idle_board_watts(endpoint_report(stage, batch))
                    check_power(stage, static, seconds, dynamic_j, "wire", wire=transfer["link"])
                    held_idle_j = nullable_sum(held_idle_j, scale(static, seconds * pools[stage.pool].hardware.system.chips))
            return StepTiming(seconds, nullable_sum(dynamic_j, held_idle_j, scale(wire_idle, seconds)),
                              completion_delay_s=leg.completion_s)

        source_resource = f"pool:{prompt.pool}"
        target_resource = f"pool:{decode.pool}"
        holds = () if transfer["overlap"] else (source_resource, target_resource)
        ordered = tuple(TransferLeg)
        read_name, send_name, wire_name, receive_name, write_name = ordered
        for leg in ordered:
            label = f"{channel}:{leg.value}"
            while label in stages:
                label += " (transfer)"
            labels[leg] = label

        def adapter_timing(stage):
            adapter = path["endpoints"][stage.pool]
            hw = pools[stage.pool].hardware

            def timing(batch):
                leg = adapter.cost(sum(payload(batch).values()), 1)
                report = endpoint_report(stage, batch)
                seconds = pace(stage, report, leg.seconds, leg.energy_j, f"{stage.name} KV adapter")
                static = idle_board_watts(report)
                check_power(stage, static, seconds, leg.energy_j, "adapter")
                return StepTiming(seconds, nullable_sum(leg.energy_j, scale(static, hw.system.chips * seconds)))
            return timing

        plan_stages[read_name] = Stage(read_name, source_resource, memory_copy(prompt, writes=False),
                                       reserve_resources=(target_resource,))
        plan_stages[wire_name] = Stage(wire_name, channel, wire, additional_resources=holds)
        if path["endpoints"][prompt.pool].lane_count:
            plan_stages[send_name] = Stage(send_name, source_resource, adapter_timing(prompt))
        if path["endpoints"][decode.pool].lane_count:
            plan_stages[receive_name] = Stage(receive_name, target_resource, adapter_timing(decode))
        plan_stages[write_name] = Stage(write_name, target_resource, memory_copy(decode, writes=True),
                                        release_resources=(source_resource,))
        first_token = (prompt.name, *(name for name in ordered if name in plan_stages), decode.name)
        handoff = {"link": channel, "source": source_resource, "destination": target_resource,
                   "wire_holds": holds, "destination_reserved_at": labels[read_name],
                   "source_released_at_completion_of": labels[write_name]}

    priority = simulation.get("priority", "decode_first" if chunk else "fifo")
    if priority == "prompt_first" and prompt is None:
        raise ValueError("schedule.simulation.priority prompt_first needs a prefill stage")
    favored = {"fifo": (), "decode_first": token_step, "prompt_first": (prompt.name,) if prompt else ()}
    plan = ServingPlan(compile_resources, plan_stages, first_token=first_token, token_step=token_step,
                       prompt_chunk_tokens=chunk, priority=favored[priority])
    target = SLO(slo["ttft_s"], slo["tpot_s"], **({"attainment": slo["attainment"]} if "attainment" in slo else {}))
    outcome = optimize_serving(
        plan, requests, batching, target, arrival_rates_rps=arrivals, duration_s=simulation["duration_s"],
        **{key: simulation[key] for key in ("objective", "seed", "arrival_process", "warmup_s") if key in simulation})
    routing = {}
    if precision:
        routing = {"feasibility_status": "feasible",
                   "precision_status": "converged" if "converged" in precision else "exact",
                   "routing_service_scope": "Calls use the all-outcome service and dynamic energy bounds for each profile"}

    def public_metrics(metrics):
        row = asdict(metrics)
        for key in ("batch_width_counts_by_stage", "batch_calls_by_stage",
                    "output_emissions_by_stage", "inactive_positions_by_stage"):
            row[key] = {labels[stage]: value for stage, value in row[key].items()}
        return row

    return {
        "objective": outcome.objective, "best": public_metrics(outcome.best) if outcome.best else None,
        "candidates": tuple(public_metrics(row) for row in outcome.candidates),
        "request_mix": [asdict(c) for c in requests], "batching": asdict(batching),
        "profiled_shapes": len(profiled_shapes),
        "cohort_source": "endogenous scheduler batches",
        "priority": priority,
        "call_execution": "interleaving between calls",
        "admission": {
            "slots_per_replica": {name: value.max_resident_requests_per_replica
                                  for name, value in compile_resources.items()
                                  if value.max_resident_requests_per_replica is not None},
            **({"handoff": handoff} if handoff else {}),
        },
        "energy_scope": ("Service includes active calls and all resources held by them. Unoccupied ranks draw "
                         "installed static power at the declared temperature or static reference. Installed "
                         "serving adapters draw standby throughout the measurement window."),
        "first_output_milestone": ("terminal prefill sampling" if chunk else "first decode sampling"),
        "analytical_comparison": (
            "The serial analytical point describes end-to-end serial service. Simulated requests may overlap "
            "on independent resources." if analytical_policy == "sequential" else
            "The analytical rate sums resource busy time under its cohort, padding and context policy. "
            "Simulation batches independent arrivals using live contexts and finite KV slots."
        ),
        **({"shared_pool_peak_bytes_per_rank": capacity} if capacity else {}),
        **({"shared_pool_busiest_reticle_bytes": busiest} if busiest else {}),
        **({"expert_pool_peak_bytes_per_rank": expert_capacity} if expert_capacity else {}),
        **routing,
        "scope": ("Independent arrivals from the request population, with scheduler-chosen composition and "
                  "cross-request concurrency. Profiles use padded widths and live contexts. "
                  "Raw throughput counts emissions in the measurement window; SLO and percentiles use arrivals "
                  "in that window, with no drain after the window. TTFT includes emitted first tokens; TPOT "
                  "includes completed multi-token requests. Incomplete arrivals cannot pass the SLO. "
                  "The destination reserves a slot before the source read. The source releases KV only after "
                  "a successful destination write."),
    }
