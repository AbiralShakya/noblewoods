from math import nextafter

import pytest

from noblewoods.latency import (
    BatchingPolicy, RequestClass, Resource, SLO, ServingPlan, Stage, StepTiming,
    optimize_serving, simulate_serving,
)


def timing(seconds, joules=0, delay=0):
    return lambda _: StepTiming(seconds, joules, delay)


def run(plan, mix, *, mode="continuous", rate=1, duration=1, **kwargs):
    return simulate_serving(
        plan, mix, BatchingPolicy(mode), duration_s=duration, arrival_rate_rps=rate,
        arrival_process="regular", **kwargs,
    )


@pytest.mark.parametrize("visible_before_transfer", [True, False])
def test_kv_handoff_charges_the_correct_client_interval(visible_before_transfer):
    plan = ServingPlan(
        {"front": Resource(), "wire": Resource(), "back": Resource()},
        {
            "input": Stage("input", "front", timing(0.25, 4)),
            "move": Stage("move", "wire", timing(0.125, 1, 0.0625)),
            "output": Stage("output", "back", timing(0.0625, 2)),
        },
        first_token=("input",) if visible_before_transfer else ("input", "move"),
        before_decode=("move",) if visible_before_transfer else (),
        token_step=("output",),
    )
    result = run(plan, [RequestClass(16, 2)], slo=SLO(0.3, 0.3))
    assert result.ttft.mean_s == (0.25 if visible_before_transfer else 0.4375)
    assert result.tpot.mean_s == (0.25 if visible_before_transfer else 0.0625)
    assert result.ttft.mean_s + result.tpot.mean_s == 0.5
    assert result.energy_j == 7
    assert result.slo_output_tokens_per_s == (2 if visible_before_transfer else 0)


@pytest.mark.parametrize("colocated", [True, False])
def test_wait_for_a_busy_decode_pool_changes_the_next_requests_ttft(colocated):
    resources = {"front": Resource()}
    decode_pool = "front"
    if not colocated:
        resources["back"] = Resource()
        decode_pool = "back"
    plan = ServingPlan(
        resources,
        {"p": Stage("p", "front", timing(1)), "d": Stage("d", decode_pool, timing(1))},
        first_token=("p",), token_step=("d",),
    )
    result = run(plan, [RequestClass(16, 2)], rate=0.8, duration=2.4)
    # The second arrival is at 1.25 s, while the first decoder is busy until 2 s.
    if colocated:
        assert result.ttft.count == 1
        assert result.emitted_output_tokens == 2
    else:
        assert result.ttft.count == 2
        assert result.ttft.mean_s == 1
        assert result.emitted_output_tokens == 3
    assert result.censored_requests == 1


@pytest.mark.parametrize("overlap", [True, False])
def test_nonoverlapped_link_holds_both_endpoints(overlap):
    plan = ServingPlan(
        {name: Resource() for name in ("compute_a", "link", "compute_b")},
        {
            "p": Stage("p", "compute_a", timing(0.125)),
            "l": Stage("l", "link", timing(0.5),
                       additional_resources=() if overlap else ("compute_a", "compute_b")),
            "d": Stage("d", "compute_b", timing(0.125)),
        },
        first_token=("p", "l"), token_step=("d",),
    )
    result = run(plan, [RequestClass(8, 2)], rate=4, duration=0.75)
    # The overlapped link starts another transfer while the first request decodes.
    assert result.resource_utilization["compute_a"] == pytest.approx(0.5 if overlap else 1.0)
    assert result.resource_utilization["compute_b"] == pytest.approx(1 / 6 if overlap else 5 / 6)
    assert result.resource_utilization["link"] == pytest.approx(5 / 6 if overlap else 2 / 3)


@pytest.mark.parametrize("affinity", [True, False])
def test_kv_affinity_prevents_migration_to_an_idle_replica(affinity):
    def prefill(batch):
        return StepTiming(0.125, 0, 0.25) if batch[0].prompt_tokens == 8 else StepTiming(0.5, 0)

    # The short request pinpoints replica 0. When it becomes ready to decode at
    # 0.375 s, the long request has taken replica 0, and replica 1 is idle.
    plan = ServingPlan(
        {"pool": Resource(replicas=2, replica_affinity=affinity)},
        {"p": Stage("p", "pool", prefill),
         "d": Stage("d", "pool", timing(0.0625))},
        first_token=("p",), token_step=("d",),
    )
    result = run(plan, [RequestClass(8, 2), RequestClass(16, 2)], rate=4, duration=0.5)
    assert result.ttft.mean_s == 0.375
    assert result.emitted_output_tokens == (1 if affinity else 2)
    assert result.completed_requests == (0 if affinity else 1)


def test_static_keeps_padded_positions_and_continuous_reuses_them():
    mix = [RequestClass(8, 1), RequestClass(16, 3)]
    snapshots = {}
    for mode in ("static", "continuous"):
        seen = []

        def decode(batch):
            seen.append([(row.output_tokens, row.generated_tokens, row.active) for row in batch])
            return StepTiming(0.125, 1)

        plan = ServingPlan(
            {"pool": Resource(max_batch_size=2, batch_wait_s=0.125)},
            {"p": Stage("p", "pool", timing(0.125)), "d": Stage("d", "pool", decode)},
            first_token=("p",), token_step=("d",),
        )
        result = run(plan, mix, rate=8, duration=1, mode=mode)
        assert result.completed_requests > 0
        snapshots[mode] = seen

    assert any((1, 1, False) in batch for batch in snapshots["static"])
    assert all(active for batch in snapshots["continuous"] for _, _, active in batch)
    assert snapshots["static"] != snapshots["continuous"]


def test_static_padding_survives_release_and_reuse_of_the_finished_kv_slot():
    from noblewoods.latency import _Simulation

    events = []

    def price(stage):
        def call(batch):
            events.append((stage, tuple((row.prompt_tokens, row.active) for row in batch)))
            return StepTiming(0.125, 0)
        return call

    plan = ServingPlan(
        {"pool": Resource(max_batch_size=2, batch_wait_s=0.125, max_resident_requests_per_replica=2)},
        {"p": Stage("p", "pool", price("p")), "d": Stage("d", "pool", price("d"))},
        first_token=("p", "d"), token_step=("d",),
    )
    simulator = _Simulation(plan, BatchingPolicy("static"), duration_s=2, warmup_s=0)
    for arrival, request in ((0, RequestClass(8, 1)), (0.0625, RequestClass(2, 4)), (0.25, RequestClass(4, 1))):
        simulator._event(arrival, simulator._arrive, request)
    simulator.run(iter([float("inf")]), (), (), None)
    measured = simulator.metrics(0, None)
    padded = [index for index, event in enumerate(events) if event == ("d", ((8, False), (2, True)))]
    reuse = events.index(("p", ((4, True),)))
    assert min(padded) < reuse < max(padded)
    assert measured.peak_resident_requests_per_replica == {"pool": 2}
    assert measured.completed_requests == 3
    assert measured.emitted_output_tokens == 6
    assert measured.inactive_positions_by_stage["d"] == 3
    assert sum(width * calls for width, calls in measured.batch_width_counts_by_stage["d"].items()) == 9


@pytest.mark.parametrize("release_on_write", [True, False])
def test_queued_kv_backpressures_prefill_until_the_destination_write(release_on_write):
    prefilled = []

    def prefill(batch):
        prefilled.extend(batch)
        return StepTiming(0.125, 0)

    slot = Resource(max_resident_requests_per_replica=1)
    released = ("front",) if release_on_write else ()
    plan = ServingPlan(
        {"front": slot, "wire": Resource(), "back": slot},
        {
            "p": Stage("p", "front", prefill),
            "link": Stage("link", "wire", timing(0.0625)),
            "write": Stage("write", "back", timing(0.0625), release_resources=released),
            "d": Stage("d", "back", timing(0.5)),
        },
        first_token=("p", "link", "write"), token_step=("d",),
    )
    result = run(plan, [RequestClass(32, 2)], rate=8, duration=1.0625)
    assert result.peak_resident_requests_per_replica == {"front": 1, "back": 1}
    assert result.completed_requests == 1
    # Releasing the source after the write starts the second prefill at 0.25 s.
    # It holds source residency while the destination is occupied until 0.75 s.
    # The third prefill then starts at 0.8125 s, after the second destination write.
    assert len(prefilled) == (3 if release_on_write else 2)
    assert result.ttft.count == 2
    assert result.ttft.p95_s == (0.6875 if release_on_write else 0.875)


def test_residency_limit_requires_replica_local_state():
    with pytest.raises(ValueError, match="resident request slots require resource replica_affinity"):
        Resource(replica_affinity=False, max_resident_requests_per_replica=2)


def test_batch_throughput_under_slo_and_overload():
    plan = ServingPlan(
        {"pool": Resource(max_batch_size=2, batch_wait_s=0.125)},
        {"p": Stage("p", "pool", timing(0.25, 2))},
        first_token=("p",), token_step=(),
    )
    rates = (2, 8, 16)
    result = optimize_serving(
        plan, [RequestClass(16, 1)], BatchingPolicy(), SLO(0.5, 0.015, 0.9),
        arrival_rates_rps=rates, duration_s=10, arrival_process="regular",
    )
    assert result.best.arrival_rate_rps == 8
    assert result.best.slo_output_tokens_per_j == pytest.approx(78 / 79)
    assert result.candidates[-1].slo_attainment < 0.1
    assert result.best.tpot.count == 0
    assert result.best.slo_output_tokens_per_s > result.candidates[0].slo_output_tokens_per_s


def test_warmup_censoring_and_energy_boundary():
    plan = ServingPlan(
        {"pool": Resource(idle_watts_per_replica=4)},
        {"p": Stage("p", "pool", timing(0.5, 8))},
        first_token=("p",), token_step=(),
    )
    result = run(plan, [RequestClass(8, 1)], warmup_s=0.25, duration=1.25, slo=SLO(1, 1))
    assert result.arrivals == result.censored_requests == 1
    assert result.completed_requests == 0
    assert result.slo_attainment == result.slo_output_tokens_per_j == 0
    assert result.emitted_output_tokens == 1  # Warmup request emits in the window.
    assert result.service_energy_j == 8      # Half of each profiled call.
    assert result.idle_energy_j == 2
    assert result.output_tokens_per_j == 0.1


@pytest.mark.parametrize("offset,span,expected_j", [
    pytest.param(1.0, 2**-55, 0.0, id="at-cutoff"),
    pytest.param(nextafter(1.0, 0.0), 2**-55, 3.0, id="inside-cutoff"),
    pytest.param(nextafter(1.0, 0.0), 3 * 2**-54, 2.0, id="straddles-cutoff"),
    pytest.param(nextafter(0.5, 0.0), 3 * 2**-55, 1.0, id="straddles-warmup"),
])
def test_segment_energy_at_measurement_boundary(offset, span, expected_j):
    visit = StepTiming(2.0, 3.0, energy_intervals=((offset, span, 3.0),), payload_bytes=128)
    plan = ServingPlan(
        {"link": Resource()}, {"wire": Stage("wire", "link", lambda _: visit)},
        first_token=("wire",), token_step=(),
    )

    result = run(plan, [RequestClass(8, 1)], warmup_s=0.5, duration=1.0)

    assert result.service_energy_j == expected_j
    assert result.transfer_service_by_stage["wire"]["service_energy_j"] == expected_j


@pytest.mark.parametrize("start_units,cutoff_units,span_units,occupied_units,measured_j", [
    pytest.param(-2, 4, 3, 0, 1, id="releases-at-warmup"),
    pytest.param(-2, 4, 7, 4, 4, id="releases-at-cutoff"),
    pytest.param(4, 8, 5, 4, 4, id="inside-start-releases-at-cutoff"),
    pytest.param(4, 12, 3, 4, 3, id="releases-inside-window"),
])
def test_transfer_occupancy_at_measurement_boundary(start_units, cutoff_units, span_units, occupied_units, measured_j):
    unit = 2**-54
    start = 1.0 + start_units * unit
    duration = 1.0 + cutoff_units * unit
    visit = StepTiming(span_units * unit, span_units, payload_bytes=128)
    plan = ServingPlan(
        {"front": Resource(), "link": Resource(idle_watts_per_replica=4)},
        {"input": Stage("input", "front", timing(start)), "wire": Stage("wire", "link", lambda _: visit)},
        first_token=("input", "wire"), token_step=(),
    )

    result = run(plan, [RequestClass(8, 1)], rate=0.5, warmup_s=1.0, duration=duration)

    assert result.resource_busy_seconds["link"] == occupied_units * unit
    assert result.transfer_service_by_stage["wire"]["occupied_seconds"] == occupied_units * unit
    assert result.idle_energy_j == 4 * (duration - 1.0 - occupied_units * unit)
    assert result.service_energy_j == measured_j
    assert result.transfer_service_by_stage["wire"]["service_energy_j"] == measured_j


def test_energy_and_throughput_optima_can_differ():
    def prefill(batch):
        return StepTiming(0.125, 4 if len(batch) == 2 else 1)

    plan = ServingPlan(
        {"pool": Resource(max_batch_size=2, batch_wait_s=0.125)},
        {"p": Stage("p", "pool", prefill)}, ("p",), (),
    )
    args = (plan, [RequestClass(8, 1)], BatchingPolicy(), SLO(0.5, 0.1, attainment=0.8))
    sweep = {"arrival_rates_rps": (2, 8), "duration_s": 4.0625, "arrival_process": "regular"}

    fastest = optimize_serving(*args, **sweep, objective="tokens_per_s")
    efficient = optimize_serving(*args, **sweep, objective="tokens_per_j")
    assert fastest.best.arrival_rate_rps == 8
    assert efficient.best.arrival_rate_rps == 2
    assert fastest.best.slo_output_tokens_per_j == 0.5
    assert efficient.best.slo_output_tokens_per_j > 0.9


def test_empty_measurement_cohort_is_not_feasible():
    plan = ServingPlan(
        {"pool": Resource()}, {"p": Stage("p", "pool", timing(0.125, 1))},
        first_token=("p",), token_step=(),
    )
    result = optimize_serving(
        plan, [RequestClass(16, 1)], BatchingPolicy(), SLO(1, 1),
        arrival_rates_rps=(0.25,), duration_s=1, warmup_s=0.5, arrival_process="regular",
    )
    assert result.candidates[0].slo_attainment is None
    assert result.best is None


def test_seeded_poisson_replays_and_stage_names_are_general():
    def evaluate(name):
        plan = ServingPlan(
            {name: Resource(max_batch_size=4, batch_wait_s=0.2)},
            {name: Stage(name, name, timing(0.125, 1))},
            first_token=(name,), token_step=(name,),
        )
        return simulate_serving(plan, [RequestClass(8, 1), RequestClass(32, 3, 2)], BatchingPolicy(),
                                duration_s=4, arrival_rate_rps=8, seed=13)

    one = evaluate("cpu")
    two = evaluate("matmul")
    assert one.arrivals == two.arrivals == 34
    assert one.tpot.count > 0
    assert one.ttft == two.ttft and one.tpot == two.tpot
    assert one.resource_utilization["cpu"] == two.resource_utilization["matmul"]


def test_mixed_output_requires_a_decode_path():
    plan = ServingPlan({"x": Resource()}, {"p": Stage("p", "x", timing(0.125))}, ("p",), ())
    with pytest.raises(ValueError, match="output lengths above one token"):
        run(plan, [RequestClass(8, 2)])


def test_chunk_priority_tracks_emission_and_shared_replica_busy_time():
    from random import Random

    from noblewoods.latency import _Simulation

    class Trace(_Simulation):
        def __init__(self, plan):
            super().__init__(plan, BatchingPolicy("continuous"), 9.0, 0.0)
            self.trace = []

        def _start(self, now, name, dispatch):
            self.trace.append((now, name))
            super()._start(now, name, dispatch)

    seen = []

    def prompt(batch):
        seen.append(batch[0].prompt_progress_tokens)
        return StepTiming(1, 2)

    stages = {"load": Stage("load", "chip", prompt), "step": Stage("step", "chip", lambda _: StepTiming(1, 3))}
    plan = ServingPlan({"chip": Resource(max_resident_requests_per_replica=2)}, stages,
                       ("load", "step"), ("step",), prompt_chunk_tokens=1, priority=("load",))
    demand = [RequestClass(2, 2)]
    run = Trace(plan)
    run.run(iter([0, 1.5, 19]), demand, [1], Random(1))
    metrics = run.metrics(1, None)
    assert run.trace == [(0, "load"), (1, "load"), (2, "load"), (3, "load"), (4, "step"), (5, "step")]
    assert seen == [0, 1, 0, 1]
    assert [(request.first_s, request.last_s) for request in run.observed] == [(2, 5), (4, 6)]
    assert metrics.resource_busy_seconds == {"chip": 6}
    assert metrics.resource_utilization["chip"] == 6 / 9 <= 1
    assert metrics.output_emissions_by_stage == {"load": 2, "step": 2}
    assert metrics.service_energy_j == 14
    assert metrics.emitted_output_tokens == 4
    assert metrics.batch_width_counts_by_stage == {"load": {1: 4}, "step": {1: 2}}


def test_chunk_handoff_reserves_both_slots_until_the_destination_write():
    from random import Random

    from noblewoods.latency import _Simulation

    class Trace(_Simulation):
        def __init__(self, plan):
            super().__init__(plan, BatchingPolicy("continuous"), 11.0, 0.0)
            self.trace = []

        def _start(self, now, name, dispatch):
            super()._start(now, name, dispatch)
            self.trace.append((now, name, tuple(self.resident["left"]), tuple(self.resident["right"])))

    call = lambda _: StepTiming(1, 1)
    stages = {
        "load": Stage("load", "left", call),
        "read": Stage("read", "left", call, reserve_resources=("right",)),
        "wire": Stage("wire", "channel", call),
        "write": Stage("write", "right", call, release_resources=("left",)),
        "emit": Stage("emit", "right", call),
    }
    queues = {name: Resource(max_resident_requests_per_replica=1) for name in ("left", "right")}
    plan = ServingPlan({**queues, "channel": Resource(replica_affinity=False)}, stages,
                       tuple(stages), ("emit",), prompt_chunk_tokens=1)
    run = Trace(plan)
    run.run(iter([0, 1.2, 20]), [RequestClass(1, 2)], [1], Random(1))
    assert run.trace[:6] == [
        (0, "load", (1,), (0,)), (1, "read", (1,), (1,)), (2, "wire", (1,), (1,)),
        (3, "write", (1,), (1,)), (4, "load", (1,), (1,)), (4, "emit", (1,), (1,)),
    ]
    assert [(request.first_s, request.last_s) for request in run.observed] == [(1, 5), (5, 9)]
    raw = run.metrics(1, None)
    assert raw.emitted_output_tokens == 4
    assert raw.resource_busy_seconds == {"left": 4, "right": 4, "channel": 2}
    assert max(raw.resource_utilization.values()) <= 1


def test_matched_width_one_pipeline_approaches_shared_link_ceiling():
    from noblewoods.serving import _finish
    from noblewoods.spec import HardwareSpec
    from types import SimpleNamespace

    hardware = HardwareSpec("synthetic pipeline", [], [])
    pools = {name: SimpleNamespace(replicas=1, hardware=hardware) for name in ("a", "b")}
    stage_rows = [{"pool": pool, "name": pool, "phase": phase, "service_seconds_per_request": 1,
                   "calls_per_request": 1, "energy_j_per_request": 1, "feasible": True, "infeasibility_reasons": []}
                  for pool, phase in (("a", "prefill"), ("b", "decode"))]
    transfer = {"link": "pipe", "source_pool": "a", "target_pool": "b", "overlap": True,
                "link_seconds_per_request": 2, "energy_j_per_request": 1, "seconds_per_request": 2,
                "source_copy_s_per_request": 0, "target_copy_s_per_request": 0}
    analytical = _finish("pipeline", stage_rows, [transfer], 1, pools, {}, ())
    serial = _finish("sequential", stage_rows, [transfer], 1, pools, {}, ())
    plan = ServingPlan(
        {"a": Resource(), "b": Resource(), "pipe": Resource(replica_affinity=False)},
        {"a": Stage("a", "a", lambda _: StepTiming(1, 1)),
         "wire": Stage("wire", "pipe", lambda _: StepTiming(2, 1)),
         "b": Stage("b", "b", lambda _: StepTiming(1, 1))}, ("a", "wire", "b"), ("b",))
    sampled = simulate_serving(plan, [RequestClass(1, 1)], BatchingPolicy("continuous"),
                               duration_s=100, warmup_s=20, arrival_rate_rps=8, arrival_process="regular")
    assert analytical["binding"] == "link pipe"
    assert analytical["results"]["tokens_per_s"] == sampled.output_tokens_per_s == 0.5
    assert serial["results"]["tokens_per_s"] == 0.25
    assert sampled.resource_busy_seconds["pipe"] == 80
    assert max(sampled.resource_utilization.values()) <= 1
