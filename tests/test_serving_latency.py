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
