"""List scheduling for pipeline microbatches and their network visits."""

from collections import defaultdict
from dataclasses import dataclass, field
from heapq import heappop, heappush

from noblewoods.marginal_trace import accurate_total, maximum


@dataclass(frozen=True)
class Visit:
    seconds: float
    stages: tuple[int, ...]
    network: bool = False
    receiver: int | None = None
    floor_s: float = field(default_factory=float)
    dynamic_j: float = field(default_factory=float)
    # Seconds the pool's shared host is held from the visit's start. It may outlast the visit, so host
    # submission hidden behind device work contends for the host without lengthening this partition.
    host_s: float = field(default_factory=float)


def stage_order(policy, stage, stages, microbatches):
    """Local forward/backward order, including the once-per-step update."""
    forward = [("forward", m) for m in range(microbatches)]
    if policy == "forward":
        return forward
    if policy == "gpipe":
        return forward + [("backward", m) for m in reversed(range(microbatches))] + [("update", 0)]
    warmup = min(stages - stage - 1, microbatches)
    order = forward[:warmup]
    for m in range(microbatches - warmup):
        order.extend((forward[warmup + m], ("backward", m)))
    return order + [("backward", m) for m in range(microbatches - warmup, microbatches)] + [("update", 0)]


def saved_slots(order):
    live = peak = 0
    for direction, _ in order:
        live += (direction == "forward") - (direction == "backward")
        peak = max(peak, live)
    return peak


def pipeline_dependencies(policy, templates, microbatches):
    """Build phase dependencies including rendezvous deposits and mailbox reuse.

    The receiver's deposition is part of the send visit. An inference stage reuses its
    input slot after its previous wave drains. Training has separately reserved mailboxes
    and puts no local-order dependency on receiving a future wave into its mailbox.
    """
    stages = len(templates)
    visits, parents, last, first, sends = {}, {}, {}, {}, {}
    orders = [stage_order(policy, i, stages, microbatches) for i in range(stages)]
    for stage, order in enumerate(orders):
        previous = None
        for phase, wave in order:
            block = (stage, phase, wave)
            first[block] = (*block, 0)
            for index, visit in enumerate(templates[stage](phase, wave).visits):
                key = (*block, index)
                visits[key] = visit
                parents[key] = set() if previous is None else {previous}
                if visit.receiver is not None:
                    sends[(visit.receiver, phase, wave)] = key
                previous = key
            last[block] = previous
    for (stage, phase, wave), send in sends.items():
        parents[first[stage, phase, wave]].add(send)
        if policy == "forward" and wave and stage in visits[send].stages:
            parents[send].add(last[stage, phase, wave - 1])
    if policy == "gpipe":
        forward = {last[i, "forward", microbatches - 1] for i in range(stages)}
        for stage in range(stages):
            parents[first[stage, "backward", microbatches - 1]].update(forward)
    if policy != "forward":
        backward = {last[(i, *orders[i][-2])] for i in range(stages)}
        for stage in range(stages):
            parents[first[stage, "update", 0]].update(backward)

    return visits, parents, first, last


def schedule_pipeline(policy, templates, microbatches, *, trace=False):
    """Schedule the visits on the occupied stage and fabric resources."""
    stages = len(templates)
    visits, parents, _, last = pipeline_dependencies(policy, templates, microbatches)
    completions, causal_floor = {}, {}
    descendants, dependency_end = defaultdict(list), defaultdict(float)
    for key, before in parents.items():
        for parent in before:
            descendants[parent].append(key)
    pending = {key: len(before) for key, before in parents.items()}
    ready = [(0.0, key) for key, count in pending.items() if not count]
    from heapq import heapify

    heapify(ready)
    available = defaultdict(float)
    timeline = []
    stage_service = [0.0] * stages
    fabric_service = host_service = 0.0
    while ready:
        earliest, key = heappop(ready)
        visit = visits[key]
        resources = (*visit.stages, "fabric") if visit.network else visit.stages
        held = ("host",) if visit.host_s else ()
        start = maximum(earliest, *(available[r] for r in (*resources, *held)))
        if ready and (start, key) > ready[0]:
            heappush(ready, (start, key))
            continue
        finish = start + visit.seconds
        completions[key] = finish
        causal_floor[key] = visit.floor_s + maximum((causal_floor[parent] for parent in parents[key]), default=float())
        for resource in resources:
            available[resource] = finish
        for resource in held:
            available[resource] = start + visit.host_s
        host_service += visit.host_s
        for stage in visit.stages:
            stage_service[stage] += visit.seconds
        if visit.network:
            fabric_service += visit.seconds
        if trace:
            stage, phase, wave, index = key
            timeline.append({"stage": stage, "phase": phase, "microbatch": wave, "visit": index,
                             "start_s": start, "finish_s": finish, "occupied_stages": visit.stages,
                             "fabric": visit.network, "receiver": visit.receiver})
        for child in descendants[key]:
            dependency_end[child] = maximum(dependency_end[child], finish)
            pending[child] -= 1
            if not pending[child]:
                heappush(ready, (dependency_end[child], child))
    if len(completions) != len(visits):
        raise ValueError("workload.pipeline.schedule: the stage dependencies contain a cycle")
    # Responses complete with the last visit. The host can still be submitting then; the next step's
    # submissions wait for it, so the service interval and its floor cover that tail.
    completion = maximum(completions.values())
    elapsed = maximum(completion, available["host"]) if host_service else completion
    floor = maximum(*stage_service, fabric_service, host_service)
    result = {"schedule": policy, "microbatches": microbatches, "step_time_s": elapsed,
              "stage_busy_s": stage_service, "fabric_busy_s": fabric_service,
              "resource_service_floor_s": floor, "bubble_factor": elapsed / floor if floor else 1.0,
              "causal_dependency_floor_s": maximum(causal_floor.values()),
              "stage_idle_fraction": 1 - accurate_total(stage_service) / (stages * elapsed) if elapsed else 0.0}
    if host_service:
        result["host_busy_s"] = host_service
    if elapsed > completion:
        result["completion_latency_s"] = completion
    if policy == "forward":
        result["first_microbatch_s"] = completions[last[stages - 1, "forward", 0]]
        result["microbatch_completion_s"] = [completions[last[stages - 1, "forward", m]]
                                             for m in range(microbatches)]
    if trace:
        result["timeline"] = timeline
    return result
