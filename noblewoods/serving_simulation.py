"""Bridge serving graphs to request-level latency and SLO evaluation."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from types import SimpleNamespace
from functools import lru_cache
from math import gcd, fsum

from noblewoods.fabric import _keys
from noblewoods.hardware_coverage import active_constraints, energy_value, nullable_sum, scale
from noblewoods.latency import (BatchingPolicy, PipelineTiming, PipelineVisit, Resource, ServingPlan, SLO,
                                Stage, StepTiming, TransferLeg, optimize_serving)
from noblewoods.serving_thermal import REQUEST_ENERGY_GAP, unqualified
from noblewoods.pipeline_schedule import pipeline_dependencies
from noblewoods.serving_heat import EndpointHeat
from noblewoods.backends import chosen_backend
from noblewoods.backends.builtin import HotSpotThermal
from noblewoods.serving_transport import (
    copy_seconds, idle_board_watts, installed_idle_board_watts, pace_adapter, streamed_handoff,
)


_EXPERT_PROFILE_CACHE_LIMIT = 64


class UnverifiedProfile(ValueError):
    """An admitted request shape lacks verified expert service."""

    def __init__(self, shape, report):
        status = report.expert_status()
        self.status = {key: status[key] for key in ("feasibility_status", "precision_status")}
        for key in ("unverified_reasons", "precision_reasons"):
            self.status[key] = [f"{shape}: {reason}" for reason in status[key]]
        super().__init__(" ".join(self.status["unverified_reasons"] + self.status["precision_reasons"]))

# An endpoint without a stage adds no stream and no boundary delay.
_NO_STREAM = SimpleNamespace(seconds=0.0, stream_s=())


def _pipeline_program(templates, waves, width, resources, result):
    visits, parents, _, last = pipeline_dependencies("forward", templates, waves)
    indices = {key: index for index, key in enumerate(visits)}
    missing_energy = result["system_energy_j"] is None
    wave_width = width // waves
    program = []
    for key, visit in visits.items():
        owner, phase, wave, _ = key
        occupied = tuple(resources[i] for i in visit.stages)
        if visit.network:
            occupied += (resources["fabric"],)
        terminal = key == last[owner, phase, wave]
        positions = tuple(range(wave * wave_width, (wave + 1) * wave_width)) if terminal and owner == len(templates) - 1 else ()
        program.append(PipelineVisit(
            visit.seconds, None if missing_energy else visit.dynamic_j,
            occupied, tuple(sorted(indices[parent] for parent in parents[key])), (resources[owner], wave),
            None if visit.receiver is None else resources[visit.receiver], terminal, positions,
        ))
    return PipelineTiming(tuple(program), result["pipeline"]["cooldown_s"])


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


def nominal_slo_metrics(row):
    """Preserve nominal latency and goodput while withholding SLO selection."""
    result = dict(row)
    for key, value in row.items():
        if key.startswith("slo_"):
            result.setdefault(f"nominal_{key}", value)
            result[key] = None
    return result


def _withhold_request_energy(row):
    for key in ("energy_j", "output_tokens_per_j", "slo_output_tokens_per_j"):
        row.setdefault(f"nominal_{key}", row[key])
        row[key] = None


def _nominal_energy_scope(reason, scope):
    return f"{reason} Nominal scheduler energy follows the priced service and idle ledger. {scope}".rstrip()


def withhold_unqualified_thermal_metrics(simulation):
    """Publish only nominal scheduler values when the physical schedule lacks joint qualification."""
    def nominal(row):
        row = nominal_slo_metrics(row)
        _withhold_request_energy(row)
        return row

    joint = simulation.get("joint_thermal")
    if not joint:
        joint = unqualified("Repeated arrival, batching and idle heat loads have no joint thermal qualification.",
                            request_energy_unavailable_reason=REQUEST_ENERGY_GAP)
        simulation = {**simulation, "joint_thermal": joint,
                      "energy_scope": _nominal_energy_scope(REQUEST_ENERGY_GAP, simulation.get("energy_scope", ""))}
        if simulation.get("objective") == "tokens_per_j":
            simulation["objective_unavailable_reason"] = REQUEST_ENERGY_GAP
    best = simulation["best"]
    return {**simulation, "nominal_best": nominal(best) if best else None, "best": None,
            "nominal_candidates": [nominal(row) for row in simulation["candidates"]], "candidates": [],
            "feasibility_status": "unverified",
            "unverified_reasons": [*simulation.get("unverified_reasons", ()), joint["scope"]],
            "precision_reasons": simulation.get("precision_reasons", [])}


def simulate_graph(stages, pools, transfers, links, options, profiles, simulation, slo, *,
                   chunk, analytical_policy):
    """Evaluate offered loads using the same model and placement as the isolated graph."""
    from noblewoods.design import _workload
    from noblewoods.fixed_plan import product_input, product_profile
    from noblewoods.layer_pipeline import pipeline_spec
    from noblewoods.pipeline_design import evaluate_pipeline
    from noblewoods.routed_pipeline import uses_layer_schedule
    from noblewoods.serving import (_chunk_handoff_payload, _handoff_geometry, _kv_endpoint, _nonterminal_prompt,
                                    _payload_kv, _pipeline_pool_residence, _prompt_chunk, _prompt_scenario, _shared_stage_plans,
                                    _stage_options, _stage_pool_options, _stage_rules, _stage_score, _terminal_prompt,
                                    _whole_model_scenario)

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
    layer_stages = {name: stage for name, stage in stages.items() if
                    uses_layer_schedule(pools[stage.pool].hardware, stage.scenario, stage.layer_pipeline)}
    layer_pools = {stage.pool for stage in layer_stages.values()}
    window_idle_pools = layer_pools | {name for name, pool in pools.items()
                                     if pool.hardware.meta.get("serving_adapter_idle_w_by_chip")}
    incomplete_timing = set()
    unchecked_feasibility = set()
    thermal_pools = {
        name for name, pool in pools.items()
        if options.get("thermal_policy", pool.hardware.thermal.policy) != "ignore"
        and (pool.hardware.thermal.max_w_per_mm2 is not None or pool.hardware.thermal.tj_max_c)
        and "thermal" not in options["exclude_terms"]
    }
    heat = {name: EndpointHeat(pools[name].hardware, options) for name in thermal_pools
            if layer_stages and transfers and decode is not None
            and (chosen_backend(pools[name].hardware, "thermal", options.get("backends")) != "hotspot"
                 or not HotSpotThermal.generated_for(pools[name].hardware))}
    complete = {name: stage for name, stage in stages.items() if name not in layer_stages}
    residence = {name: {} for name in layer_stages}
    local_resources = {}
    installed_names = {f"pool:{name}" for name in pools} | {f"link:{name}" for name in links}
    for name, stage in layer_stages.items():
        if stage.pool in local_resources:
            continue
        names = {}
        for part in (*range(stage.scenario.parallelism.pp), "fabric"):
            label = f"pool:{stage.pool}/pipeline/{part}"
            while label in installed_names:
                label += "/"
            names[part] = label
            installed_names.add(label)
        local_resources[stage.pool] = names

    profiled_shapes = set()

    def build_call(name, batch, length, prompt_call=None, *, geometry=False):
        stage = _handoff_geometry(stages[name]) if geometry else stages[name]
        if chunk and name == prompt.name:
            if prompt_call is None:
                return _terminal_prompt(stage, batch, length, chunk)
            prefix, width, terminal = prompt_call
            return _prompt_chunk(stage, batch=batch, prefix=prefix, width=width, last=terminal)
        scenario = replace(stage.scenario, batch=batch, seq_len=length)
        if geometry and name in layer_stages:
            scenario = _whole_model_scenario(scenario)
            scenario = replace(scenario, parallelism=replace(scenario.parallelism,
                                                               microbatches=type(scenario.parallelism).microbatches))
        return _workload(stage.source, scenario)

    admitted = {name: build_call(name, *shapes[name]) for name in complete}
    variants = []
    if chunk and prompt is not None and prompt.name in complete:
        width, peak = shapes[prompt.name]
        if peak > chunk:
            variants.append((prompt.name, _nonterminal_prompt(prompt, width, admitted[prompt.name], chunk)))
    pool_plans = _shared_stage_plans(complete, pools, admitted, options, independent_requests=False, include_single=True,
                                    variants=variants)

    def pipeline_scenario(stage, width, length):
        waves = gcd(width, stage.scenario.parallelism.microbatches)
        return replace(stage.scenario, batch=width, seq_len=length,
                       parallelism=replace(stage.scenario.parallelism, microbatches=waves))

    peak_points, peak_reports = {}, {}
    pipeline_capacity = {}

    @lru_cache(maxsize=16)
    def pipeline_profile(name, width, length, call=None):
        profiled_shapes.add((name, width, length, call))
        stage = layer_stages[name]
        pool = pools[stage.pool]
        scenario = pipeline_scenario(stage, width, length)
        if chunk and name == prompt.name:
            if call is None:
                query = (length - 1) % chunk + 1
                call = (length - query, query, True)
            scenario = _prompt_scenario(scenario, width, *call)
        spec = stage.layer_pipeline or pipeline_spec(None, scenario)
        reports, templates = [], []
        slots, peak = shapes[name]
        if decode is not None and stage.pool == decode.pool:
            peak = max(peak, shapes[decode.name][1])
        admission = replace(stage.scenario, batch=slots, seq_len=peak,
                            parallelism=replace(stage.scenario.parallelism, microbatches=1))
        variants = ()
        if chunk and name == prompt.name and name not in peak_points:
            variants = tuple(_prompt_scenario(scenario, width, prefix, min(chunk, length - prefix),
                                              prefix + chunk >= length)
                             for length in sorted({r.prompt_tokens for r in requests})
                             for prefix in range(0, length, chunk))
        with product_profile((name, width, length, call)):
            point = evaluate_pipeline(pool.hardware, stage.source, scenario, spec,
                                      _stage_options(pool, options), _stage_rules(stage, pool, options),
                                      mapped_reports=reports, residence=residence[name],
                                      admission_scenario=admission, residence_scenarios=variants,
                                      visit_observer=templates.extend)
        constraints = point["constraints"]
        label = f"stage {name}"
        if point["results"]["feasible"] is False:
            raise ValueError(f"{label} at batch {width}, context {length} is infeasible: "
                             + "; ".join(constraints["infeasibility_reasons"]))
        if point["results"]["feasible"] is None and (thermal := constraints.get("thermal")):
            unchecked_feasibility.add(f"{label}: {thermal['reason']}")
        if stage.pool in heat:
            for row, report in zip(constraints["stage_constraints"], reports, strict=True):
                heat[stage.pool].profile(row["rank_ids"], report)
        if stage.pool in pipeline_capacity:
            members = [member for member in layer_stages.values() if member.pool == stage.pool]
            current = _pipeline_pool_residence(stage.pool, members, pool, {**peak_points, name: point},
                                               {**peak_reports, name: reports}, reservations=residence)
            summary = pipeline_capacity[stage.pool]
            for tier, row in current.items():
                previous = summary[tier]
                if row["persistent_bytes"] + row["workspace_bytes"] > (
                        previous["persistent_bytes"] + previous["workspace_bytes"]):
                    summary[tier] = row
        for scope, checks in active_constraints(constraints).items():
            for constraint, check in checks.items():
                if check.get("policy") != "ignore":
                    reason = ", ".join(check["missing"]) or check.get("reason", "no physical evidence")
                    unchecked_feasibility.add(f"{label} {scope}: {constraint} unresolved ({reason})")
        if pool.hardware.meta.get("fabric", {}).get("wafer_stitch"):
            reticles = busiest.setdefault(stage.pool, {})
            for report in reports:
                for level in report.levels:
                    if level.busiest_reticle_bytes is not None:
                        reticles[level.name] = max(level.busiest_reticle_bytes, reticles.get(level.name, 0.0))
        if point["results"]["pipeline"]["completion_status"] != "complete":
            incomplete_timing.add(f"{label} has incomplete physical completion timing")
        for term in ("kernel_handoff", "launch_dispatch"):
            timing = point.get("fixed_operation_time", {}).get(term, {})
            if timing.get("status") == "incomplete":
                incomplete_timing.add(f"{label} {term}: {', '.join(timing['missing'])}")
        program = _pipeline_program(templates, scenario.parallelism.microbatches, width,
                                    local_resources[stage.pool], point["results"])
        return program, point, reports

    # Device dispatch only needs the compact visit graph. Keep it across
    # offered loads without retaining every mapped operation report.
    @lru_cache(maxsize=2048)
    def pipeline_program(name, width, length, call=None):
        return pipeline_profile(name, width, length, call)[0]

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
        if stage.pool in heat:
            heat[stage.pool].profile(range(report.chips), report)
        if layer_stages:
            if (report.memory_completion or {}).get("status") != "complete":
                incomplete_timing.add(f"stage {name} has incomplete physical completion timing")
            for check in report.unchecked_constraints().values():
                if check.get("policy") != "ignore":
                    reason = ", ".join(check["missing"]) or check.get("reason", "no physical evidence")
                    unchecked_feasibility.add(f"stage {name}: {check['field']} unresolved ({reason})")
            for term in ("kernel_handoff", "launch_dispatch"):
                timing = (report.fixed_operation_time or {}).get(term, {})
                if timing.get("status") == "incomplete":
                    incomplete_timing.add(f"stage {name} {term}: {', '.join(timing['missing'])}")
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
            if ((report.feasible is None and not report.expert_routing.get("nominal_feasible"))
                    or check == "unverified"):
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

    for stage in complete.values():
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
    for name in layer_stages:
        _, peak_points[name], peak_reports[name] = pipeline_profile(name, *shapes[name])
    layer_idle = {}
    for pool_name in layer_pools:
        members = [stage for stage in layer_stages.values() if stage.pool == pool_name]
        pool = pools[pool_name]
        pipeline_capacity[pool_name] = _pipeline_pool_residence(pool_name, members, pool, peak_points, peak_reports,
                                                                 reservations=residence)
        static = []
        installed_idle = installed_idle_board_watts(pool.hardware, options)
        for stage in members:
            point = peak_points[stage.name]
            if installed_idle is None or any(report.metric_coverage.get("idle_power")
                                             for report in peak_reports[stage.name]):
                static.append(None)
                continue
            placed = fsum(row["static_w_per_rank"] * len(row["rank_ids"])
                          for row in point["constraints"]["stage_constraints"])
            relay = fsum(row["idle_w"] for row in point["constraints"]["relay_ranks"])
            static.append(placed + relay + installed_idle * (pool.hardware.system.chips - point["workload"]["active_ranks"]))
        layer_idle[pool_name] = max(static) if None not in static else None
    admitted_pools = {stage.pool for stage in stages.values()}
    for name, pool in pools.items():
        ranks = pool.hardware.system.chips
        standby = 0.0
        if "serving_adapter_idle_w" not in pool.hardware.meta and "static_power" not in options["exclude_terms"]:
            standby = sum(path["endpoints"][name].idle_w for path in links.values() if name in path["endpoints"])
        idle = expert_idle[name] if name in expert_idle else installed_idle_board_watts(pool.hardware, options)
        window_idle = layer_idle[name] if name in layer_pools else scale(idle, ranks)
        per_chip = pool.hardware.meta.get("serving_adapter_idle_w_by_chip", {})
        if per_chip and window_idle is not None and "static_power" not in options["exclude_terms"]:
            bounds = pool.hardware.meta.get("serving_adapter_idle_w", {})
            window_idle += fsum(fsum(watts) - ranks * bounds[port] for port, watts in per_chip.items())
        compile_resources[f"pool:{name}"] = Resource(
            replicas=pool.replicas, max_batch_size=max_batch, batch_wait_s=simulation.get("batch_wait_s", float()),
            idle_watts_per_replica=window_idle,
            max_resident_requests_per_replica=max_batch if name in admitted_pools else None,
            standby_watts_per_replica=standby * ranks, idle_during_service=name in window_idle_pools)
        if name in layer_pools:
            for label in local_resources[name].values():
                compile_resources[label] = Resource(replicas=pool.replicas, max_batch_size=max_batch)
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
            if stage.pool in window_idle_pools:
                idle = scale(idle_board_watts(report), report.chips * report.step_time_s)
                energy = energy_value(report)
                return StepTiming(report.step_time_s, None if None in (energy, idle) else max(0.0, energy - idle))
            spare = pools[stage.pool].hardware.system.chips - report.chips
            spare_idle = scale(idle_board_watts(report), spare)
            return StepTiming(report.step_time_s, nullable_sum(energy_value(report), scale(spare_idle, report.step_time_s)))

        def prompt_key(request):
            return request.prompt_tokens, request.prompt_progress_tokens

        def timing(batch):
            if chunk and stage.name == prompt.name:
                prompt_tokens, prefix = prompt_key(batch[0])
                width = min(chunk, prompt_tokens - prefix)
                call = (prefix, width, prefix + width == prompt_tokens)
                if stage.name in layer_stages:
                    return pipeline_program(stage.name, len(batch), prefix + width, call)
                return priced(_padded_width(stage, len(batch)), prefix + width, call)
            # The padded invocation keeps its physical width. Inactive rows
            # use the live shape for pricing, with dummy KV traffic and no
            # request residency or write to a finished request's cache.
            length = max((r.prompt_tokens if stage.scenario.phase == "prefill" else
                          r.prompt_tokens + r.generated_tokens) for r in batch if r.active)
            if stage.name in layer_stages:
                return pipeline_program(stage.name, len(batch), length)
            return priced(_padded_width(stage, len(batch)), length, None)
        hw = pools[stage.pool].hardware
        # An interval power/thermal assessment is for one mapped call. Keep
        # its replica exclusive across calls when that assessment is required.
        exclusive = ((hw.package.power_limit_w is not None and "power_limit" not in options["exclude_terms"])
                     or stage.pool in thermal_pools)
        return Stage(stage.name, f"pool:{stage.pool}", timing, pipeline=stage.name in layer_stages,
                     exclusive_pipeline=exclusive)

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
        chip_links = path.get("chip_links")
        by_pool = {stage.pool: stage for stage in (prompt, decode)}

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

        def endpoint_reports(stage, batch):
            length = max(r.prompt_tokens for r in batch if r.active)
            if chunk and stage is decode and (stage.name in expert_admission or stage.name in layer_stages):
                length += 1
            if stage.name in layer_stages:
                _, point, reports = pipeline_profile(stage.name, len(batch), length)
                groups = [tuple(row["rank_ids"]) for row in point["constraints"]["stage_constraints"]]
                return tuple(zip(groups, reports, strict=True))
            report = profile(stage.name, _padded_width(stage, len(batch)), length)[1]
            return ((tuple(range(stage.scenario.parallelism.tp * stage.scenario.parallelism.dp)), report),)

        def endpoint_report(stage, batch):
            return max((report for _, report in endpoint_reports(stage, batch)),
                       key=lambda report: sum(report.pipeline_idle_w.values()))

        def endpoint_owners(stage, batch, sizes):
            owners = {}
            for chips, report in endpoint_reports(stage, batch):
                for row in report.residency:
                    if row.cls == "kv_cache" and not row.is_transient and row.tensor in sizes:
                        if row.tensor in owners and owners[row.tensor] != chips:
                            raise ValueError(f"stages.{stage.name}.workload.pipeline: duplicate KV handoff ownership")
                        owners[row.tensor] = chips
            if owners.keys() != sizes.keys():
                raise ValueError(f"stages.{stage.name}.workload: physical KV ownership misses a handoff tensor")
            return owners

        def observe_endpoint_heat(stage, chips, span, energy, label):
            if stage.pool in heat:
                heat[stage.pool].event(chips, span, energy, label)

        def port_heat(stage, chip, span, joules, label):
            # Without a split of wire dissipation by rail, book its full
            # energy at each endpoint in the local thermal bound only.
            key = f"serving/{transfer['link']}"
            observe_endpoint_heat(stage, (chip,), span, None if joules is None else {key: joules}, label)

        def check_power(stage, static, seconds, joules, leg, *, memory_copy=False, wire=None):
            power = pools[stage.pool].transport_power
            if power is not None:
                label = f"schedule.simulation pool {stage.pool}, {channel} {leg}"
                if layer_stages and (static is None or joules is None):
                    unchecked_feasibility.add(f"{label}: board power unresolved (incomplete energy)")
                if reason := power.check(static, seconds, joules, label, memory_copy=memory_copy, wire=wire):
                    raise ValueError(reason)

        def pace(stage, report, seconds, peak_j, label):
            pool = pools[stage.pool]
            power = pool.transport_power
            limit = power.limit_w if power and stage.name in layer_stages and power.scope == "step" else None
            return copy_seconds(pool.hardware, report, seconds, peak_j, label,
                                additional_idle_w=power.reserve_w if power else 0.0, board_limit_w=limit)

        def observe_copy(label, receipts):
            if layer_stages:
                for receipt in receipts:
                    if (receipt or {}).get("status") != "complete":
                        missing = ", ".join((receipt or {}).get("missing", ()))
                        incomplete_timing.add(f"{label}: incomplete live memory completion"
                                              + (f" ({missing})" if missing else ""))

        def memory_copy(stage, writes):
            def timing(batch):
                hw = pools[stage.pool].hardware
                report = endpoint_report(stage, batch)
                static = idle_board_watts(report)
                sizes = payload(batch)
                label = f"{stage.name} KV {'write' if writes else 'read'}"
                receipts = []
                if stage.name in layer_stages:
                    seconds, dynamic_j = 0.0, 0.0
                    segments = []
                    owners = endpoint_owners(stage, batch, sizes)
                    for chips, physical in endpoint_reports(stage, batch):
                        owned = {tensor: size for tensor, size in sizes.items() if owners[tensor] == chips}
                        if not owned:
                            continue
                        components = Counter() if stage.pool in heat else None
                        span, joules, peak = _kv_endpoint(hw, stage, physical, owned, writes=writes,
                                                         include_rank_peak=True, completions=receipts,
                                                         heat_j=components)
                        span = pace(stage, physical, span, peak, label)
                        observe_endpoint_heat(stage, chips, span, components if peak is not None else None, label)
                        check_power(stage, idle_board_watts(physical), span, peak, "memory copy", memory_copy=True)
                        segments.append((seconds, span, joules))
                        seconds += span
                        dynamic_j = nullable_sum(dynamic_j, joules)
                    observe_copy(label, receipts)
                    return StepTiming(seconds, dynamic_j, energy_intervals=tuple(segments),
                                      payload_bytes=sum(sizes.values()))
                components = Counter() if stage.pool in heat else None
                seconds, dynamic_j, rank_peak_j = _kv_endpoint(
                    hw, stage, report, sizes, writes=writes, include_rank_peak=True, completions=receipts,
                    heat_j=components)
                observe_copy(label, receipts)
                peak_j = rank_peak_j if "serving_adapter_idle_w" in hw.meta else dynamic_j
                seconds = pace(stage, report, seconds, peak_j, label)
                check_power(stage, static, seconds, peak_j, "memory copy", memory_copy=True)
                observe_endpoint_heat(stage, range(report.chips), seconds,
                                      components if rank_peak_j is not None else None, label)
                idle_j = 0.0 if stage.pool in window_idle_pools else scale(static, hw.system.chips * seconds)
                return StepTiming(seconds, nullable_sum(dynamic_j, idle_j),
                                  payload_bytes=sum(sizes.values()) if layer_stages else None)
            return timing

        from noblewoods.range_transport import message_leg

        wire_idle = sum(message_leg(path, 0, 0).endpoint_w.values())
        if chip_links:
            wire_idle *= len(chip_links)
        if wire_idle:
            compile_resources[channel] = replace(compile_resources[channel], idle_watts_per_replica=wire_idle)

        @lru_cache(maxsize=2048)
        def sharded(batch):
            from noblewoods.serving_shards import kv_chip_messages, price_shards

            sizes = payload(batch)
            messages = kv_chip_messages(sizes, endpoint_owners(prompt, batch, sizes),
                                        endpoint_owners(decode, batch, sizes), len(chip_links), transfer["link"])
            physical = {stage.pool: {chip: report for chips, report in endpoint_reports(stage, batch) for chip in chips}
                        for stage in (prompt, decode)}

            def pace_chip(pool, chip, seconds, joules):
                stage = by_pool[pool]
                report = physical[pool][chip]
                seconds = pace(stage, report, seconds, joules, f"{stage.name} chip {chip} KV adapter")
                check_power(stage, idle_board_watts(report), seconds, joules, f"chip {chip} adapter")
                return seconds

            wire, send, receive, rows, _ = price_shards(path, prompt.pool, decode.pool, messages, pace=pace_chip)
            for row in rows:
                chip = row["chip"]
                for stage in (prompt, decode):
                    span, joules = row["wire_hold_s_per_call"], row["wire_j_per_call"]
                    port_heat(stage, chip, span, joules, "wire")
                    if holds:
                        static = idle_board_watts(physical[stage.pool][chip])
                        check_power(stage, static, span, joules, f"chip {chip} wire", wire=transfer["link"])
            return wire, send, receive, rows

        def wire(batch):
            if chip_links:
                leg, _, _, rows = sharded(batch)
            else:
                leg = message_leg(path, sum(payload(batch).values()), 1)
            seconds = leg.hold_s
            streams = {}
            if streamers:
                streams = {stage.name: adapter_leg(stage, batch) for stage in streamers}
                send, receive = (streams.get(stage.name, _NO_STREAM) for stage in (prompt, decode))
                seconds, _, _ = streamed_handoff(
                    (sum(payload(batch).values()) / path["bandwidth_bytes_per_s"],), leg.hold_s, send, receive)
            for stage in (prompt, decode):
                if not chip_links:
                    for chip in range(pools[stage.pool].hardware.system.chips):
                        port_heat(stage, chip, leg.hold_s, leg.dynamic_j, "wire")
                power = pools[stage.pool].transport_power
                if power and (reason := power.overlap_reason(transfer["link"])):
                    unchecked_feasibility.add(reason)
            if layer_stages:
                unknown = sorted({term for link in chip_links or (path,) for term in link.get("timing_unknown", ())})
                if unknown:
                    incomplete_timing.add(f"{channel}: incomplete wire timing ({', '.join(unknown)})")
                if leg.dynamic_j is None and any(pools[stage.pool].transport_power for stage in (prompt, decode)):
                    unchecked_feasibility.add(f"{channel}: board power unresolved (incomplete wire energy)")
            dynamic_j = leg.dynamic_j
            held_idle_j = 0.0
            for stage in (prompt, decode):
                if f"pool:{stage.pool}" in wire_holds:
                    static = idle_board_watts(endpoint_report(stage, batch))
                    power = pools[stage.pool].transport_power
                    if chip_links or power is None:
                        pass
                    elif stage.name in streams:
                        # A streaming board carries its adapter and the wire
                        # together for the message, as in the analytic check.
                        if not (transfer["overlap"] and power.overlap_reason(transfer["link"])) and (
                                reason := power.check_stream(static, streams[stage.name], path,
                                                             f"schedule.simulation pool {stage.pool}, {channel} "
                                                             "adapter and wire stream", wire=transfer["link"])):
                            raise ValueError(reason)
                    else:
                        check_power(stage, static, seconds, dynamic_j, "wire", wire=transfer["link"])
                    if stage.pool not in window_idle_pools:
                        held_idle_j = nullable_sum(held_idle_j, scale(static, seconds * pools[stage.pool].hardware.system.chips))
            intervals = ()
            if chip_links:
                intervals = tuple((0.0, row["wire_hold_s_per_call"], row["wire_j_per_call"]) for row in rows)
                intervals += ((0.0, seconds, nullable_sum(held_idle_j, scale(wire_idle, seconds))),)
            return StepTiming(seconds, nullable_sum(dynamic_j, held_idle_j, scale(wire_idle, seconds)),
                              completion_delay_s=leg.completion_s, energy_intervals=intervals,
                              payload_bytes=sum(payload(batch).values()) if layer_stages else None)

        source_resource = f"pool:{prompt.pool}"
        target_resource = f"pool:{decode.pool}"
        holds = () if transfer["overlap"] else (source_resource, target_resource)
        # A FIFO adapter streams with the wire, as in the analytic handoff:
        # its pool stays engaged for the shared stream, and its own visit keeps
        # only the boundary delay outside the stream.
        streamers = () if chip_links else tuple(
            stage for stage in (prompt, decode) if path["endpoints"][stage.pool].streams)
        wire_holds = tuple(dict.fromkeys((*holds, *(f"pool:{stage.pool}" for stage in streamers))))

        def adapter_leg(stage, batch):
            leg = path["endpoints"][stage.pool].cost(sum(payload(batch).values()), 1)
            paced = pace(stage, endpoint_report(stage, batch), leg.seconds, leg.energy_j, f"{stage.name} KV adapter")
            return pace_adapter(leg, paced)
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
                report = endpoint_report(stage, batch)
                static = idle_board_watts(report)
                intervals = ()
                if chip_links:
                    _, send, receive, rows = sharded(batch)
                    leg, side = (send, "source_adapter") if stage is prompt else (receive, "target_adapter")
                    seconds = leg.seconds
                    intervals = tuple((0.0, row[side]["seconds"], row[side]["energy_j"]) for row in rows)
                    for row in rows:
                        port_heat(stage, row["chip"], row[side]["seconds"], row[side]["energy_j"], "adapter")
                else:
                    leg = adapter_leg(stage, batch)
                    check_power(stage, static, leg.seconds, leg.energy_j, "adapter")
                    for chip in range(hw.system.chips):
                        port_heat(stage, chip, leg.seconds, leg.energy_j, "adapter")
                    seconds = leg.seconds - sum(leg.stream_s) if stage in streamers else leg.seconds
                idle = 0.0 if stage.pool in window_idle_pools else scale(static, hw.system.chips * seconds)
                if intervals and idle != 0.0:
                    intervals += ((0.0, seconds, idle),)
                return StepTiming(seconds, nullable_sum(leg.energy_j, idle), energy_intervals=intervals,
                                  payload_bytes=sum(payload(batch).values()) if layer_stages else None)
            return timing

        plan_stages[read_name] = Stage(read_name, source_resource, memory_copy(prompt, writes=False),
                                       reserve_resources=(target_resource,), bind_batch=bool(chip_links or layer_stages))
        plan_stages[wire_name] = Stage(wire_name, channel, wire, additional_resources=wire_holds)
        if path["endpoints"][prompt.pool].lane_count:
            plan_stages[send_name] = Stage(send_name, source_resource, adapter_timing(prompt))
        if path["endpoints"][decode.pool].lane_count:
            plan_stages[receive_name] = Stage(receive_name, target_resource, adapter_timing(decode))
        plan_stages[write_name] = Stage(write_name, target_resource, memory_copy(decode, writes=True),
                                        release_resources=(source_resource,), unbind_batch=bool(chip_links or layer_stages))
        first_token = (prompt.name, *(name for name in ordered if name in plan_stages), decode.name)
        handoff = {"link": channel, "source": source_resource, "destination": target_resource,
                   "wire_holds": holds, "stream_holds": wire_holds[len(holds):], "destination_reserved_at": labels[read_name],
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
    endpoint_thermal = {}
    for pool, assessment in heat.items():
        endpoint_thermal[pool] = assessment.checks(pool)
        unchecked_feasibility.update(f"pool {pool}: endpoint thermal limit unresolved ({reason})"
                                     for reason in assessment.unchecked)
    routing = {}
    if precision:
        routing = {"feasibility_status": "feasible",
                   "precision_status": "converged" if "converged" in precision else "exact",
                   "routing_service_scope": "Calls use the all-outcome service and dynamic energy bounds for each profile"}
    conditional = bool(incomplete_timing or unchecked_feasibility)
    if conditional:
        routing.update(precision_status="unverified", unverified_reasons=sorted(unchecked_feasibility),
                       precision_reasons=sorted(incomplete_timing))
        if unchecked_feasibility:
            routing["feasibility_status"] = "unverified"

    def public_metrics(metrics):
        row = asdict(metrics)
        active = row.pop("pipeline_replica_seconds")
        cooldown = row.pop("pipeline_cooldown_seconds")
        transfer_service = row.pop("transfer_service_by_stage")
        if transfer_service:
            row["transfer_service_by_stage"] = {labels[stage]: ledger for stage, ledger in transfer_service.items()}
        if layer_pools:
            row["pipeline_replica_availability"] = {}
            for pool in sorted(layer_pools):
                name = f"pool:{pool}"
                occupied = active.get(name, 0.0)
                endpoint = row["resource_busy_seconds"][name]
                total = compile_resources[name].replicas * metrics.measurement_s
                row["pipeline_replica_availability"][name] = {
                    "pipeline_call_replica_seconds": occupied,
                    "cooldown_replica_seconds": cooldown.get(name, 0.0),
                    "endpoint_replica_seconds": endpoint,
                    "no_call_or_endpoint_fraction": max(0.0, 1.0 - (occupied + endpoint) / total),
                }
        for key in ("batch_width_counts_by_stage", "batch_calls_by_stage",
                    "output_emissions_by_stage", "inactive_positions_by_stage"):
            row[key] = {labels[stage]: value for stage, value in row[key].items()}
        if conditional:
            for key in tuple(row):
                if key.startswith("slo_"):
                    row[f"nominal_{key}"] = row[key]
                    row[key] = None
        return row

    cache = pipeline_program.cache_info()
    return {
        "objective": outcome.objective, "best": public_metrics(outcome.best) if outcome.best and not conditional else None,
        "candidates": tuple(public_metrics(row) for row in outcome.candidates),
        "request_mix": [asdict(c) for c in requests], "batching": asdict(batching),
        "profiled_shapes": len(profiled_shapes),
        **({"pipeline_program_cache": {"hits": cache.hits, "misses": cache.misses,
                                      "resident": cache.currsize, "limit": cache.maxsize}}
           if layer_pools else {}),
        "cohort_source": "endogenous scheduler batches",
        "priority": priority,
        "call_execution": ("dependency-ordered layer visits with per-replica stage and fabric occupancy"
                           if layer_stages else "interleaving between calls"),
        "admission": {
            "slots_per_replica": {name: value.max_resident_requests_per_replica
                                  for name, value in compile_resources.items()
                                  if value.max_resident_requests_per_replica is not None},
            **({"pipeline_admission_resources": sorted(f"pool:{name}" for name in layer_pools)}
               if layer_pools else {}),
            **({"handoff": handoff} if handoff else {}),
        },
        "energy_scope": (
            "Visits charge dynamic work on pools with layer execution or dedicated chip ports. Their chips "
            "draw installed static power throughout the window at the admitted operating point. Installed "
            "serving adapters draw standby throughout. Window clipping uses component intervals for serial KV "
            "copies and parallel chip transfers. Coalesced internal compute and collective deposit visits "
            "use uniform energy within each visit."
            if window_idle_pools else
            "Service includes active calls and all resources held by them. Unoccupied chips draw installed "
            "static power at the declared temperature or static reference. Installed serving adapters draw "
            "standby throughout the measurement window."),
        "first_output_milestone": ("terminal prefill sampling" if chunk else "first decode sampling"),
        "analytical_comparison": (
            "The serial analytical point describes end-to-end serial service. Simulated requests may overlap "
            "on independent resources." if analytical_policy == "sequential" else
            "The analytical rate sums resource busy time under its cohort, padding and context policy. "
            "Simulation batches independent arrivals using live contexts and finite KV slots."
        ),
        **({"shared_pool_peak_bytes_per_rank": capacity} if capacity else {}),
        **({"shared_pool_busiest_reticle_bytes": busiest} if busiest else {}),
        **({"pipeline_pool_peak_capacity": pipeline_capacity}
           if layer_stages else {}),
        **({"expert_pool_peak_bytes_per_rank": expert_capacity} if expert_capacity else {}),
        **({"endpoint_thermal": endpoint_thermal} if endpoint_thermal else {}),
        **routing,
        "scope": ("Independent arrivals from the request population, with scheduler-chosen composition and "
                  "cross-request concurrency. Profiles use padded widths and live contexts. "
                  "Raw throughput counts emissions in the measurement window; SLO and percentiles use arrivals "
                  "in that window, with no drain after the window. TTFT includes emitted first tokens; TPOT "
                  "includes completed multi-token requests. Incomplete arrivals cannot pass the SLO. "
                  "The destination reserves a slot before the source read. The source releases KV only after "
                  "a successful destination write."),
    }
