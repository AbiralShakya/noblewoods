"""Queueing, latency and goodput for a serving plan with profiled stage calls."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from heapq import heappop, heappush
from itertools import count
from math import ceil, fsum, isclose, isfinite
from pathlib import Path
from random import Random
from typing import Callable, Mapping, Sequence

import yaml


def _load_defaults():
    path = Path(__file__).with_name("presets") / "fabric" / "serving_latency.yaml"
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


_DEFAULTS = _load_defaults()


def _number(value, label, *, positive=False):
    try:
        finite = type(value) in (int, float) and isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0 or (positive and value == 0):
        constraint = "positive" if positive else "nonnegative"
        raise ValueError(f"{label} must be a finite {constraint} number")


def _positive_int(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


@dataclass(frozen=True)
class RequestClass:
    """One point in the joint prompt/output token distribution."""

    prompt_tokens: int
    output_tokens: int
    weight: float = 1

    def __post_init__(self):
        _positive_int(self.prompt_tokens, "prompt_tokens")
        _positive_int(self.output_tokens, "output_tokens")
        _number(self.weight, "request weight", positive=True)


@dataclass(frozen=True)
class StageRequest:
    """Timing callback input for one batch position."""

    prompt_tokens: int
    output_tokens: int
    generated_tokens: int
    active: bool = True
    prompt_progress_tokens: int = 0


@dataclass(frozen=True)
class StepTiming:
    """Seconds occupying the resources, energy for the call, and optional propagation."""

    seconds: float
    energy_j: float | None
    completion_delay_s: float = 0

    def __post_init__(self):
        _number(self.seconds, "stage service seconds", positive=True)
        if self.energy_j is not None:
            _number(self.energy_j, "stage energy")
        _number(self.completion_delay_s, "stage completion delay")


@dataclass(frozen=True)
class Resource:
    """Parallel replicas of one stage execution resource."""

    replicas: int = 1
    max_batch_size: int = 1
    batch_wait_s: float = 0
    replica_affinity: bool = True
    idle_watts_per_replica: float | None = 0
    max_resident_requests_per_replica: int | None = None
    standby_watts_per_replica: float = 0

    def __post_init__(self):
        _positive_int(self.replicas, "resource replicas")
        _positive_int(self.max_batch_size, "resource max_batch_size")
        _number(self.batch_wait_s, "resource batch_wait_s")
        if self.idle_watts_per_replica is not None:
            _number(self.idle_watts_per_replica, "resource idle_watts_per_replica")
        _number(self.standby_watts_per_replica, "resource standby_watts_per_replica")
        if type(self.replica_affinity) is not bool:
            raise ValueError("resource replica_affinity must be a boolean")
        if self.max_resident_requests_per_replica is not None:
            _positive_int(self.max_resident_requests_per_replica, "resource max_resident_requests_per_replica")
            if not self.replica_affinity:
                raise ValueError("resident request slots require resource replica_affinity")


class TransferLeg(Enum):
    READ = "read"
    SEND = "send_adapter"
    WIRE = "wire"
    RECEIVE = "receive_adapter"
    WRITE = "write"


StageKey = str | TransferLeg


@dataclass(frozen=True)
class Stage:
    name: StageKey
    resource: str
    timing: Callable[[tuple[StageRequest, ...]], StepTiming]
    additional_resources: tuple[str, ...] = ()
    max_batch_size: int | None = None
    release_resources: tuple[str, ...] = ()
    reserve_resources: tuple[str, ...] = ()

    @property
    def resources(self) -> tuple[str, ...]:
        return (self.resource, *self.additional_resources)


@dataclass(frozen=True)
class ServingPlan:
    resources: Mapping[str, Resource]
    stages: Mapping[StageKey, Stage]
    first_token: tuple[StageKey, ...]
    token_step: tuple[StageKey, ...]
    before_decode: tuple[StageKey, ...] = ()
    prompt_chunk_tokens: int | None = None
    priority: tuple[StageKey, ...] = ()

    def __post_init__(self):
        if not self.first_token:
            raise ValueError("first_token must contain at least one serving stage")
        if self.before_decode and not self.token_step:
            raise ValueError("before_decode requires a token_step")
        if self.prompt_chunk_tokens is not None:
            _positive_int(self.prompt_chunk_tokens, "prompt_chunk_tokens")
            if len(self.first_token) < 2 and self.token_step:
                raise ValueError("prompt chunks with decode require a prompt stage followed by a decode route")
        if set(self.priority) - self.stages.keys():
            raise ValueError("stage priority references an unknown stage")
        used = set((*self.first_token, *self.before_decode, *self.token_step))
        if unknown := used - self.stages.keys():
            raise ValueError(f"serving plan references unknown stages: {', '.join(sorted(map(str, unknown)))}")
        if unused := self.stages.keys() - used:
            raise ValueError(f"serving plan has unused stages: {', '.join(sorted(map(str, unused)))}")
        for name, stage in self.stages.items():
            if stage.name != name or not callable(stage.timing):
                raise ValueError(f"stage {name!r} needs a matching name and timing callback")
            if len(stage.resources) != len(set(stage.resources)):
                raise ValueError(f"stage {name!r} holds the same resource more than once")
            for resource in stage.resources:
                if resource not in self.resources:
                    raise ValueError(f"stage {name!r} references unknown resource {resource!r}")
            for resource in stage.release_resources:
                if resource not in self.resources or not self.resources[resource].replica_affinity:
                    raise ValueError(f"stage {name!r} releases {resource!r}, which is not an affinity resource")
            for resource in stage.reserve_resources:
                if (resource in stage.resources or resource not in self.resources
                        or self.resources[resource].max_resident_requests_per_replica is None):
                    raise ValueError(f"stage {name!r} reserves {resource!r}, which needs a separate resident slot")
            if stage.max_batch_size is not None:
                _positive_int(stage.max_batch_size, f"stage {name!r} max_batch_size")

    def batch_limit(self, stage: Stage) -> int:
        limits = []
        for name in (*stage.resources, *stage.reserve_resources):
            resource = self.resources[name]
            limits.append(resource.max_batch_size)
            if resource.max_resident_requests_per_replica is not None:
                limits.append(resource.max_resident_requests_per_replica)
        if stage.max_batch_size is not None:
            limits.append(stage.max_batch_size)
        return min(limits)


@dataclass(frozen=True)
class BatchingPolicy:
    mode: str = "continuous"

    def __post_init__(self):
        if self.mode not in ("static", "continuous"):
            raise ValueError("batching mode must be static or continuous")


@dataclass(frozen=True)
class SLO:
    ttft_s: float
    tpot_s: float
    attainment: float = _DEFAULTS["slo"]["attainment"]

    def __post_init__(self):
        _number(self.ttft_s, "SLO ttft_s", positive=True)
        _number(self.tpot_s, "SLO tpot_s", positive=True)
        _number(self.attainment, "SLO attainment", positive=True)
        if self.attainment > 1:
            raise ValueError("SLO attainment must be at most 1")


@dataclass(frozen=True)
class LatencySummary:
    count: int
    mean_s: float | None
    p50_s: float | None
    p95_s: float | None
    p99_s: float | None


@dataclass(frozen=True)
class ServingMetrics:
    arrival_rate_rps: float
    measurement_s: float
    arrivals: int
    completed_requests: int
    censored_requests: int
    emitted_output_tokens: int
    energy_j: float | None
    service_energy_j: float | None
    idle_energy_j: float | None
    output_tokens_per_s: float
    output_tokens_per_j: float | None
    ttft: LatencySummary
    tpot: LatencySummary
    slo_attainment: float | None
    slo_requests_per_s: float | None
    slo_output_tokens_per_s: float | None
    slo_output_tokens_per_j: float | None
    resource_utilization: dict[str, float]
    peak_resident_requests_per_replica: dict[str, int]
    batch_width_counts_by_stage: dict[StageKey, dict[int, int]]
    batch_calls_by_stage: dict[StageKey, int]
    resource_busy_seconds: dict[str, float]
    output_emissions_by_stage: dict[StageKey, int]
    inactive_positions_by_stage: dict[StageKey, int]


@dataclass(frozen=True)
class ServingOptimization:
    objective: str
    best: ServingMetrics | None
    candidates: tuple[ServingMetrics, ...]


@dataclass
class _Request:
    arrival_s: float
    demand: RequestClass
    generated: int = 0
    first_s: float | None = None
    last_s: float | None = None
    replicas: dict[str, int] = field(default_factory=dict)
    prompt_progress: int = 0

    def snapshot(self) -> StageRequest:
        return StageRequest(
            self.demand.prompt_tokens,
            self.demand.output_tokens,
            self.generated,
            self.generated < self.demand.output_tokens,
            self.prompt_progress,
        )


@dataclass(frozen=True)
class _Work:
    requests: tuple[_Request, ...]
    route: tuple[StageKey, ...]
    ready_s: float
    cohort: bool = False


@dataclass(frozen=True)
class _Dispatch:
    keys: tuple[int, ...]
    work: tuple[_Work, ...]
    slots: dict[str, int]


@dataclass(frozen=True)
class _Available:
    replicas: dict[str, set[int]]
    admissions: dict[str, int]


class _Simulation:
    def __init__(self, plan, policy, duration_s, warmup_s):
        self.plan = plan
        self.static = policy.mode == "static"
        self.duration_s = duration_s
        self.warmup_s = warmup_s
        self.interval = duration_s - warmup_s
        self.events = []
        self.order = count()
        self.pending: dict[StageKey, dict[int, _Work]] = {}
        self.free = {name: set(range(row.replicas)) for name, row in plan.resources.items()}
        self.resident = {
            name: [0] * row.replicas for name, row in plan.resources.items()
            if row.max_resident_requests_per_replica is not None
        }
        self.resident_peak = dict.fromkeys(self.resident, 0)
        self.busy_s = dict.fromkeys(plan.resources, 0.0)
        self.widths = {name: Counter() for name in plan.stages}
        self.emissions = dict.fromkeys(plan.stages, 0)
        self.inactive = dict.fromkeys(plan.stages, 0)
        self.priority = {name: index for index, name in enumerate(plan.priority)}
        self.cohort_limit = min(plan.batch_limit(s) for s in plan.stages.values())
        self.stage_limits = {name: plan.batch_limit(stage) for name, stage in plan.stages.items()}
        self.after_first = (*plan.before_decode, *plan.token_step)
        self.observed: list[_Request] = []
        self.emitted = 0
        self.service_energy = 0.0

    def _event(self, when, callback, *args):
        if when < self.duration_s:
            heappush(self.events, (when, next(self.order), callback, args))

    def _enqueue(self, when, requests, route, *, cohort=False):
        self.pending.setdefault(route[0], {})[next(self.order)] = _Work(requests, route, when, cohort)

    def _arrive(self, when, demand):
        request = _Request(when, demand)
        if when >= self.warmup_s:
            self.observed.append(request)
        self._enqueue(when, (request,), tuple(self.plan.first_token))

    def _release(self, when, slots):
        for name, index in slots.items():
            self.free[name].add(index)

    def _release_residency(self, request, resources):
        for name in resources:
            index = request.replicas.pop(name, None)
            if name in self.resident and index is not None:
                self.resident[name][index] -= 1

    def _emit(self, when, request, name):
        if request.generated == 0:
            request.first_s = when
        request.generated += 1
        request.last_s = when
        if request.generated == request.demand.output_tokens:
            self._release_residency(request, tuple(request.replicas))
        if when >= self.warmup_s:
            self.emitted += 1
            self.emissions[name] += 1

    def _advance(self, when, work):
        name = work.route[0]
        returning = self.plan.stages[name].release_resources
        if returning:
            for request in work.requests:
                self._release_residency(request, returning)
        chunk = self.plan.prompt_chunk_tokens
        if chunk is not None and name == self.plan.first_token[0]:
            for request in work.requests:
                request.prompt_progress = min(request.prompt_progress + chunk, request.demand.prompt_tokens)
            if any(row.prompt_progress < row.demand.prompt_tokens for row in work.requests):
                self._enqueue(when, work.requests, work.route, cohort=work.cohort)
                return
            for request in work.requests:
                self._emit(when, request, name)
            if all(row.generated == row.demand.output_tokens for row in work.requests):
                return
        if len(work.route) > 1:
            self._enqueue(when, work.requests, work.route[1:], cohort=work.cohort)
            return

        remaining = False
        first = False
        for request in work.requests:
            if request.generated == request.demand.output_tokens:
                continue
            if request.generated == 0:
                first = True
            self._emit(when, request, name)
            remaining |= request.generated < request.demand.output_tokens
        if remaining:
            self._enqueue(
                when, work.requests, self.after_first if first else tuple(self.plan.token_step),
                cohort=work.cohort,
            )

    def _eligible_slots(self, stage, work, prior=None):
        """Extend a candidate batch with the replica and residency requirements of this work."""
        replicas = ({**{name: self.free[name] for name in stage.resources},
                     **{name: set(range(self.plan.resources[name].replicas)) for name in stage.reserve_resources}}
                    if prior is None else prior.replicas.copy())
        admissions = {} if prior is None else prior.admissions.copy()
        active = [row for row in work.requests if row.generated < row.demand.output_tokens]
        for name in (*stage.resources, *stage.reserve_resources):
            pinned = {row.replicas[name] for row in active if name in row.replicas}
            if len(pinned) > 1:
                return None
            if pinned:
                replicas[name] = replicas[name] & pinned
            if name in self.resident:
                count_new = sum(name not in row.replicas for row in active)
                admissions[name] = admissions.get(name, 0) + count_new
                cap = self.plan.resources[name].max_resident_requests_per_replica
                replicas[name] = {
                    index for index in replicas[name]
                    if self.resident[name][index] + admissions[name] <= cap
                }
            if not replicas[name]:
                return None
        return _Available(replicas, admissions)

    def _candidate(self, name, queue, now):
        stage = self.plan.stages[name]
        if any(not self.free[resource] for resource in stage.resources):
            return None, None
        limit = self.cohort_limit if self.static else self.stage_limits[name]
        first_batch = None
        compatibility = None
        chunked_prompt = self.plan.prompt_chunk_tokens is not None and name == self.plan.first_token[0]
        cohort = None
        for key, work in queue.items():
            slots = self._eligible_slots(stage, work)
            if slots is None:
                continue
            if work.cohort:
                if first_batch is None:
                    return self._placement((key,), (work,), slots), None
                # A batch waiting to fill need not block an existing fixed cohort.
                if cohort is None:
                    cohort = self._placement((key,), (work,), slots)
                continue
            if first_batch is None:
                first_batch = [key], [work], slots
                if chunked_prompt:
                    request = work.requests[0]
                    compatibility = (request.demand.prompt_tokens, request.prompt_progress)
            else:
                request = work.requests[0]
                if chunked_prompt and (request.demand.prompt_tokens, request.prompt_progress) != compatibility:
                    continue
                keys, works, batch_slots = first_batch
                slots = self._eligible_slots(stage, work, batch_slots)
                if slots is None:
                    continue
                keys.append(key)
                works.append(work)
                first_batch = keys, works, slots
            if len(first_batch[0]) == limit:
                break
        if first_batch is None:
            return None, None
        # The loop may stop upon filling a batch, before considering a later cohort.
        keys, works, slots = first_batch
        if len(keys) == limit:
            return self._placement(keys, works, slots), None
        deadline = works[0].ready_s + self.plan.resources[stage.resource].batch_wait_s
        if deadline <= now:
            return self._placement(keys, works, slots), None
        return cohort, deadline

    def _placement(self, keys, work, available):
        slots = {name: min(indices) for name, indices in available.replicas.items()}
        return _Dispatch(tuple(keys), tuple(work), slots)

    def _pin(self, resource, index, requests):
        if not self.plan.resources[resource].replica_affinity:
            return
        for request in requests:
            if request.generated == request.demand.output_tokens or resource in request.replicas:
                continue
            request.replicas[resource] = index
            if resource in self.resident:
                self.resident[resource][index] += 1
                self.resident_peak[resource] = max(self.resident_peak[resource], self.resident[resource][index])

    def _start(self, now, name, dispatch):
        stage = self.plan.stages[name]
        requests = tuple(request for work in dispatch.work for request in work.requests)
        batch = tuple(request.snapshot() for request in requests)
        if now >= self.warmup_s:
            self.widths[name][len(requests)] += 1
            self.inactive[name] += sum(not row.active for row in batch)
        timing = stage.timing(batch)
        if not isinstance(timing, StepTiming):
            raise ValueError(f"stage {name!r} timing must return StepTiming")
        end = now + timing.seconds
        if not isfinite(end) or end <= now:
            raise ValueError(f"stage {name!r} service time cannot advance the simulation clock")
        overlap = max(0.0, min(end, self.duration_s) - max(now, self.warmup_s))
        if self.service_energy is not None and overlap:
            self.service_energy = (None if timing.energy_j is None else
                                   self.service_energy + timing.energy_j * min(1.0, overlap / timing.seconds))
        for resource, index in dispatch.slots.items():
            self._pin(resource, index, requests)
        occupied = {resource: dispatch.slots[resource] for resource in stage.resources}
        for resource, index in occupied.items():
            self.free[resource].remove(index)
            self.busy_s[resource] += overlap
        for key in dispatch.keys:
            del self.pending[name][key]
        if not self.pending[name]:
            del self.pending[name]

        self._event(end, self._release, occupied)
        completion = end + timing.completion_delay_s
        if self.static:
            self._event(completion, self._advance, _Work(requests, dispatch.work[0].route, now, True))
        else:
            for work in dispatch.work:
                self._event(completion, self._advance, work)

    def _service_ready(self, now):
        while self.pending:
            candidates = []
            deadlines = []
            for name, queue in self.pending.items():
                candidate, deadline = self._candidate(name, queue, now)
                if candidate is not None:
                    candidates.append((self.priority.get(name, len(self.priority)), candidate.keys[0], name, candidate))
                if deadline is not None:
                    deadlines.append(deadline)
            if not candidates:
                return min(deadlines, default=self.duration_s)
            _, _, name, dispatch = min(candidates)
            self._start(now, name, dispatch)
        return self.duration_s

    def run(self, arrivals, requests, weights, mix):
        def next_arrival(when):
            demand = mix.choices(requests, cum_weights=weights)[0]
            self._arrive(when, demand)
            self._event(next(arrivals), next_arrival)

        self._event(next(arrivals), next_arrival)
        now = 0.0
        while now < self.duration_s:
            while self.events and self.events[0][0] <= now:
                when, _, callback, args = heappop(self.events)
                callback(when, *args)
            wake = self._service_ready(now)
            now = min(wake, self.events[0][0]) if self.events else wake

    def metrics(self, arrival_rate, slo):
        ttfts, tpots = [], []
        completed = passed = passed_output = 0
        for request in self.observed:
            ttft = None if request.first_s is None else request.first_s - request.arrival_s
            if ttft is not None:
                ttfts.append(ttft)
            if request.generated != request.demand.output_tokens:
                continue
            completed += 1
            tpot = None
            if request.generated > 1:
                tpot = (request.last_s - request.first_s) / (request.generated - 1)
                tpots.append(tpot)
            if slo and _meets(ttft, slo.ttft_s) and (tpot is None or _meets(tpot, slo.tpot_s)):
                passed += 1
                passed_output += request.generated
        idle = []
        for name, row in self.plan.resources.items():
            seconds = max(0.0, row.replicas * self.interval - self.busy_s[name])
            idle.append(None if seconds and row.idle_watts_per_replica is None
                        else (row.idle_watts_per_replica or 0) * seconds
                        + row.standby_watts_per_replica * row.replicas * self.interval)
        idle = None if None in idle else fsum(idle)
        energy = None if self.service_energy is None or idle is None else self.service_energy + idle
        arrivals = len(self.observed)
        return ServingMetrics(
            arrival_rate_rps=arrival_rate, measurement_s=self.interval,
            arrivals=arrivals, completed_requests=completed, censored_requests=arrivals - completed,
            emitted_output_tokens=self.emitted, energy_j=energy,
            service_energy_j=self.service_energy, idle_energy_j=idle,
            output_tokens_per_s=self.emitted / self.interval,
            output_tokens_per_j=self.emitted / energy if energy else None,
            ttft=_summarize(ttfts), tpot=_summarize(tpots),
            slo_attainment=passed / arrivals if slo and arrivals else None,
            slo_requests_per_s=passed / self.interval if slo else None,
            slo_output_tokens_per_s=passed_output / self.interval if slo else None,
            slo_output_tokens_per_j=passed_output / energy if slo and energy else None,
            resource_utilization={
                name: self.busy_s[name] / (row.replicas * self.interval)
                for name, row in self.plan.resources.items()
            },
            peak_resident_requests_per_replica=self.resident_peak,
            batch_width_counts_by_stage={name: dict(sorted(counts.items())) for name, counts in self.widths.items()},
            batch_calls_by_stage={name: sum(counts.values()) for name, counts in self.widths.items()},
            resource_busy_seconds=self.busy_s,
            output_emissions_by_stage=self.emissions,
            inactive_positions_by_stage=self.inactive,
        )


def _meets(value, target):
    return value <= target or isclose(value, target)


def _summarize(values):
    if not values:
        return LatencySummary(0, None, None, None, None)
    values.sort()
    size = len(values)
    p50, p95, p99 = (values[ceil(q * size) - 1] for q in _DEFAULTS["summary"]["percentiles"])
    return LatencySummary(size, fsum(values) / size, p50, p95, p99)


def _arrival_times(rate, process, seed):
    if process == "regular":
        for index in count():
            yield index / rate
        return
    clock = Random(seed)
    when = 0.0
    while True:
        previous = when
        when += clock.expovariate(rate)
        if when <= previous:
            raise ValueError("arrival rate is too high to advance the simulation clock")
        yield when


def simulate_serving(
    plan: ServingPlan,
    requests: Sequence[RequestClass],
    policy: BatchingPolicy,
    *,
    duration_s: float,
    arrival_rate_rps: float,
    slo: SLO | None = None,
    seed: int = 0,
    arrival_process: str = "poisson",
    warmup_s: float = 0,
) -> ServingMetrics:
    """Simulate from time zero and measure on [warmup_s, duration_s)."""
    _number(duration_s, "duration_s", positive=True)
    _number(warmup_s, "warmup_s")
    _number(arrival_rate_rps, "arrival_rate_rps", positive=True)
    if not requests:
        raise ValueError("request mix must contain at least one request class")
    if any(row.output_tokens > 1 for row in requests) and not plan.token_step:
        raise ValueError("output lengths above one token require a token_step")
    if warmup_s >= duration_s:
        raise ValueError("warmup_s must be less than duration_s")
    if arrival_process not in ("poisson", "regular"):
        raise ValueError("arrival_process must be poisson or regular")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    scale = max(row.weight for row in requests)
    weights = []
    for row in requests:
        weights.append((weights[-1] if weights else 0) + row.weight / scale)

    sim = _Simulation(plan, policy, duration_s, warmup_s)
    sim.run(_arrival_times(arrival_rate_rps, arrival_process, seed), requests, weights, Random(str(seed)))
    return sim.metrics(arrival_rate_rps, slo)


def optimize_serving(
    plan: ServingPlan,
    requests: Sequence[RequestClass],
    policy: BatchingPolicy,
    slo: SLO,
    *,
    arrival_rates_rps: Sequence[float],
    duration_s: float,
    objective: str = "tokens_per_s",
    seed: int = 0,
    arrival_process: str = "poisson",
    warmup_s: float = 0,
) -> ServingOptimization:
    """Maximize qualifying output per second or Joule over the supplied rates."""
    objectives = {"tokens_per_s": "slo_output_tokens_per_s", "tokens_per_j": "slo_output_tokens_per_j"}
    if objective not in objectives:
        raise ValueError("objective must be tokens_per_s or tokens_per_j")
    if not arrival_rates_rps:
        raise ValueError("arrival_rates_rps must include at least one offered load")
    candidate_metrics = tuple(
        simulate_serving(plan, requests, policy, duration_s=duration_s, arrival_rate_rps=rate,
                         slo=slo, seed=seed, arrival_process=arrival_process, warmup_s=warmup_s)
        for rate in arrival_rates_rps
    )
    metric = objectives[objective]
    eligible = (
        row for row in candidate_metrics
        if row.slo_attainment is not None and _meets(slo.attainment, row.slo_attainment)
        and getattr(row, metric) is not None
    )
    best = max(eligible, key=lambda row: (getattr(row, metric), row.slo_attainment, -row.arrival_rate_rps),
               default=None)
    return ServingOptimization(objective, best, candidate_metrics)
