"""Bridge serving graphs to request-level latency and SLO evaluation."""

from dataclasses import asdict, replace
from functools import lru_cache

from noblewoods.evaluate import BITS_PER_BYTE, NS, PJ
from noblewoods.fabric import _keys, _sku
from noblewoods.latency import (BatchingPolicy, RequestClass, Resource, ServingPlan, SLO,
                                Stage, StepTiming, optimize_serving)


def request_profiles(stages, request_mix, simulation):
    """Request shapes and their largest admitted padded calls for each stage."""
    from noblewoods.design import _positive_integer

    _keys(simulation, ["duration_s", "arrival_rates_rps"],
          ["warmup_s", "batching", "max_batch_size", "batch_wait_s", "seed", "arrival_process", "objective"])
    if not isinstance(request_mix, list) or not request_mix:
        raise ValueError("schedule.simulation requires a nonempty schedule.requests.mix")
    requests = []
    for case in request_mix:
        _keys(case, ["prompt_tokens", "output_tokens"], ["weight"])
        requests.append(RequestClass(**case))
    if any(stage.partition or stage.scenario.parallelism.dp != 1 for stage in stages.values()):
        raise ValueError("request simulation uses full prefill/decode stages and one DP group per pool replica")
    prompt_stages = [s for s in stages.values() if s.scenario.phase == "prefill"]
    decode_stages = [s for s in stages.values() if s.scenario.phase == "decode"]
    if len(decode_stages) != 1 or len(prompt_stages) > 1:
        raise ValueError("request simulation needs one decode stage and optionally one prefill stage")
    decode = decode_stages[0]
    max_batch = _positive_integer(simulation.get("max_batch_size", decode.scenario.batch),
                                  "schedule.simulation.max_batch_size")
    for stage in stages.values():
        if stage.source.is_fixed and (max_batch != 1 or stage.scenario.batch != 1 or any(
            r.prompt_tokens != stage.scenario.seq_len
            or (stage.scenario.phase == "decode" and r.output_tokens != 1)
            for r in requests
        )):
            raise ValueError(f"stage {stage.name} uses a fixed operation table. Set "
                             "schedule.simulation.max_batch_size to 1 and use its exact context and a "
                             "single decode output per request, or use a model configuration.")
    shapes = {
        name: (max_batch, max(r.prompt_tokens if stage.scenario.phase == "prefill"
                              else r.prompt_tokens + r.output_tokens - 1 for r in requests))
        for name, stage in stages.items()}
    return requests, shapes


def simulate_graph(stages, pools, transfers, links, options, profiles, simulation, slo, pool_plans):
    """Evaluate offered loads using the same model and placement as the isolated graph."""
    from noblewoods.design import _workload
    from noblewoods.serving import _kv_endpoint, _payload_kv, _stage_pool_options, _stage_score

    if not isinstance(slo, dict) or not {"ttft_s", "tpot_s"} <= slo.keys():
        raise ValueError("schedule.simulation needs both schedule.slo.ttft_s and schedule.slo.tpot_s")
    if len(transfers) > 1 or any(t["tensor"] != "kv_cache" for t in transfers):
        raise ValueError("request simulation supports one causal KV handoff")
    requests, shapes = profiles
    decode = next(s for s in stages.values() if s.scenario.phase == "decode")
    prompt = next((s for s in stages.values() if s.scenario.phase == "prefill"), None)
    max_batch = shapes[decode.name][0]
    batching = BatchingPolicy(simulation.get("batching", BatchingPolicy.mode))
    arrivals = simulation["arrival_rates_rps"]
    if not isinstance(arrivals, list) or not arrivals:
        raise ValueError("schedule.simulation.arrival_rates_rps must be a nonempty list")
    compile_resources, plan_stages, capacity, busiest = {}, {}, {}, {}

    @lru_cache
    def profile(name, batch, length):
        stage = stages[name]
        case = replace(stage.scenario, batch=batch, seq_len=length)
        workload = _workload(stage.source, case)
        pool = pools[stage.pool]
        policy = _stage_pool_options(pool_plans, stage, pool, workload, {**options, "provenance": False})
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
        if not report.feasible:
            raise ValueError(f"stage {name} at batch {batch}, context {length} is infeasible: "
                             + "; ".join(report.infeasibility_reasons))
        return workload, report

    def idle_watts(report):
        return sum(value for name, value in report.energy_by_component.items()
                   if name.partition(":")[0] == "static") / report.step_time_s

    for name, pool in pools.items():
        resident_stages = [s for s in stages.values() if s.pool == name]
        base = resident_stages[0]
        _, representative = profile(base.name, base.scenario.batch, base.scenario.seq_len)
        # A replica has at most the profiled batch's state slots, including queued requests.
        # Test the largest independently legal prompt and final context before admitting jobs.
        for stage in resident_stages:
            profile(stage.name, *shapes[stage.name])
        compile_resources[f"pool:{name}"] = Resource(
            replicas=pool.replicas, max_batch_size=max_batch, batch_wait_s=simulation.get("batch_wait_s", float()),
            idle_watts_per_replica=idle_watts(representative) * pool.hardware.system.chips,
            max_resident_requests_per_replica=max_batch)

    def device_call(stage):
        def timing(batch):
            length = max((r.prompt_tokens if stage.scenario.phase == "prefill" else
                          r.prompt_tokens + r.generated_tokens) for r in batch)
            _, report = profile(stage.name, len(batch), length)
            spare_idle = idle_watts(report) * (pools[stage.pool].hardware.system.chips - report.chips)
            return StepTiming(report.step_time_s, report.system_energy_j + spare_idle * report.step_time_s)
        return Stage(stage.name, f"pool:{stage.pool}", timing)

    plan_stages[decode.name] = device_call(decode)
    first_token = (decode.name,)
    if prompt:
        plan_stages[prompt.name] = device_call(prompt)
        first_token = (prompt.name, *first_token)
    if transfers:
        transfer = transfers[0]
        path = links[transfer["link"]]
        channel = f"link:{transfer['link']}"
        compile_resources[channel] = Resource(max_batch_size=max_batch, replica_affinity=False)
        medium = _sku(path["attachment"], "attachments")
        propagation = path["length_mm"] / medium["propagation_mm_per_ns"] * NS

        @lru_cache
        def kv_bytes(lengths):
            sizes = {}
            for length in lengths:
                source, _ = profile(prompt.name, 1, length)
                target, _ = profile(decode.name, 1, length)
                for tensor, size in _payload_kv(prompt, decode, source, target).items():
                    sizes[tensor] = sizes.get(tensor, float()) + size
            return sizes

        for length in {request.prompt_tokens for request in requests}:
            kv_bytes((length,))

        def payload(batch):
            active = tuple(r.prompt_tokens for r in batch if r.active)
            return kv_bytes(active)

        def memory_copy(stage, writes):
            def timing(batch):
                hw = pools[stage.pool].hardware
                padded_length = max(r.prompt_tokens for r in batch)
                _, report = profile(stage.name, len(batch), padded_length)
                seconds, dynamic_j = _kv_endpoint(hw, stage, report, payload(batch), writes=writes)
                return StepTiming(seconds, dynamic_j + idle_watts(report) * hw.system.chips * seconds)
            return timing

        def wire(batch):
            size = sum(payload(batch).values())
            seconds = size / path["bandwidth_bytes_per_s"] + path["latency_s"] - propagation
            energy = size * BITS_PER_BYTE * path["energy_pj_per_bit"] * PJ
            if holds:
                energy += seconds * sum(compile_resources[name].idle_watts_per_replica for name in holds)
            return StepTiming(seconds, energy, completion_delay_s=propagation)

        source_resource = f"pool:{prompt.pool}"
        target_resource = f"pool:{decode.pool}"
        holds = () if transfer["overlap"] else (source_resource, target_resource)
        ordered = tuple(f"{channel}:{suffix}" for suffix in ("read", "send_adapter", "wire", "receive_adapter", "write"))
        read_name, send_name, wire_name, receive_name, write_name = ordered
        if set(ordered) & plan_stages.keys():
            raise ValueError("a stage name conflicts with a generated KV transfer stage")

        def adapter_timing(stage):
            adapter = path["endpoints"][stage.pool]
            resource = compile_resources[f"pool:{stage.pool}"]

            def timing(batch):
                leg = adapter.cost(sum(payload(batch).values()), len(("batched_kv_payload",)))
                idle = resource.idle_watts_per_replica + adapter.idle_w
                return StepTiming(leg.seconds, leg.energy_j + idle * leg.seconds)
            return timing

        plan_stages[read_name] = Stage(read_name, source_resource, memory_copy(prompt, writes=False))
        plan_stages[send_name] = Stage(send_name, source_resource, adapter_timing(prompt))
        plan_stages[wire_name] = Stage(wire_name, channel, wire, additional_resources=holds)
        plan_stages[receive_name] = Stage(receive_name, target_resource, adapter_timing(decode))
        plan_stages[write_name] = Stage(write_name, target_resource, memory_copy(decode, writes=True),
                                        release_resources=(source_resource,))
        first_token = (prompt.name, *ordered, decode.name)

    plan = ServingPlan(compile_resources, plan_stages, first_token=first_token, token_step=(decode.name,))
    target = SLO(slo["ttft_s"], slo["tpot_s"], **({"attainment": slo["attainment"]} if "attainment" in slo else {}))
    outcome = optimize_serving(
        plan, requests, batching, target, arrival_rates_rps=arrivals, duration_s=simulation["duration_s"],
        **{key: simulation[key] for key in ("objective", "seed", "arrival_process", "warmup_s") if key in simulation})
    return {
        **asdict(outcome), "request_mix": [asdict(c) for c in requests], "batching": asdict(batching),
        "profiled_shapes": profile.cache_info().currsize,
        **({"shared_pool_peak_bytes_per_rank": capacity} if capacity else {}),
        **({"shared_pool_busiest_reticle_bytes": busiest} if busiest else {}),
        "scope": ("Finite-horizon request estimate with queued arrivals, padded batch shapes and pinned pool replicas. "
                  "Worst-context batches bound resident state, including queued requests. The source releases KV "
                  "only after a successful destination write. First token follows prompt, handoff and first decode."),
    }
