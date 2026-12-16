"""Partition control and boundary signals on the scheduled pipeline, its serving simulation and serial calls."""

from pathlib import Path

import pytest
import yaml

from noblewoods.pipeline_design import Wave, _controlled_templates
from noblewoods.pipeline_schedule import Visit, schedule_pipeline, stage_order
from test_serving_invariants import model, stage

NS = 1e-9
SEQUENCER = {"style": "on_chip_sequencer", "sequencer": {
    "clock_ghz": 1, "issue_cycles": 5000, "initiation_cycles": 2000, "queue_entries": 2,
    "source": {"classification": "characterization", "basis": "Declared cycle counts from sequencer RTL"}}}
HOST = yaml.safe_load((Path(__file__).resolve().parents[1] / "examples" / "design" / "host_dispatch.yaml")
                      .read_text())["options"]["control"]

__all__ = ["model"]


def _static(table):
    def select(phase, wave):
        return table[phase]
    return select


def test_training_phases_share_issue_stalls_and_each_pays_its_own_start_up():
    # Forward and backward device time 3:1; the update is idle. One call's control: 10 ns start-up,
    # 50 ns exposure and 8 ns of host submission.
    table = {"forward": Wave((Visit(3.0, (0,)),), ()), "backward": Wave((Visit(1.0, (0,)),), ()),
             "update": Wave((Visit(0.0, (0,)),), ())}
    orders = [stage_order("1f1b", 0, 1, 1)]
    control = [{"exposed_s": 50 * NS, "startup_s": 10 * NS, "host_s": 8 * NS}]
    chosen, = _controlled_templates([_static(table)], control, {}, orders)
    charged = {phase: sum(visit.seconds for visit in chosen(phase, 0).visits) - table[phase].visits[0].seconds
               for phase in table}
    host = {phase: sum(visit.host_s for visit in chosen(phase, 0).visits) for phase in table}
    assert charged["forward"] == pytest.approx(10 * NS + 40 * NS * 0.75)
    assert charged["backward"] == pytest.approx(10 * NS + 40 * NS * 0.25)
    assert charged["update"] == pytest.approx(10 * NS)
    # Three launched segments pay three start-ups but the call's issue stall and host time once.
    assert sum(charged.values()) == pytest.approx(3 * 10 * NS + 40 * NS)
    assert host == pytest.approx({"forward": 6 * NS, "backward": 2 * NS, "update": 0.0})
    assert chosen("forward", 0) is chosen("forward", 0)


def _two_partitions(control_s, host_s, device_s=5.0, send_s=1.0):
    def build(index):
        def select(phase, wave):
            visits = [Visit(control_s, (index,), host_s=host_s), Visit(device_s, (index,))]
            if index == 0:
                visits.append(Visit(send_s, (0, 1), True, 1))
            return Wave(tuple(visits), ())
        return select
    return [build(0), build(1)]


def test_host_submission_serializes_across_partitions():
    shared = schedule_pipeline("forward", _two_partitions(5.0, 5.0, device_s=1.0, send_s=0.5), 2)["step_time_s"]
    separate = schedule_pipeline("forward", _two_partitions(5.0, 0.0, device_s=1.0, send_s=0.5), 2)["step_time_s"]
    # Four submissions of 5 s each hold the one host back to back.
    assert shared >= 4 * 5.0
    assert shared > separate


def test_host_time_hidden_behind_device_work_holds_only_the_host():
    # Host submission (40) outlasts the control exposure (10) because it continues behind device work.
    def one(phase, wave):
        return Wave((Visit(10.0, (0,), host_s=40.0), Visit(5.0, (0,))), ())

    alone = schedule_pipeline("forward", [one], 1)
    # A single partition's response pays its exposure and device time; the hidden host time is not billed
    # to it again. The next step's submission waits for the host, so the service interval covers its tail.
    assert alone["completion_latency_s"] == pytest.approx(10.0 + 5.0)
    assert alone["stage_busy_s"] == [pytest.approx(15.0)]
    assert alone["step_time_s"] == alone["resource_service_floor_s"] == alone["host_busy_s"] == pytest.approx(40.0)
    # The next partition's submission waits for the host: its input lands at 16, the host frees at 40.
    paired = schedule_pipeline("forward", _two_partitions(10.0, 40.0), 1)
    assert paired["completion_latency_s"] == pytest.approx(40.0 + 10.0 + 5.0)
    # Both submissions hold the one host back to back, so successive requests start 80 apart.
    assert paired["step_time_s"] == paired["resource_service_floor_s"] == pytest.approx(80.0)
    plain = schedule_pipeline("forward", _two_partitions(10.0, 0.0), 1)
    assert plain["step_time_s"] == pytest.approx(16.0 + 15.0) and "completion_latency_s" not in plain


def test_simulated_program_holds_hidden_host_time_separately():
    from noblewoods.latency import PipelineTiming
    from noblewoods.serving_simulation import _pipeline_program

    resources = {0: "s0", 1: "s1", "fabric": "f", "host": "h"}
    result = {"system_energy_j": None, "pipeline": {"cooldown_s": 0.0}}
    timing = _pipeline_program(_two_partitions(10.0, 40.0), 1, 1, resources, result)
    assert isinstance(timing, PipelineTiming)
    controls = [visit for visit in timing.visits if visit.held]
    assert [visit.held for visit in controls] == [(("h", 40.0),), (("h", 40.0),)]
    assert all(visit.seconds == 10.0 and "h" not in visit.resources for visit in controls)


def _pipeline_config(model, control, **options):
    data = {"pools": {"source": {"hardware": "fabric_sram_mesh", "parallelism": {"tp": 2, "pp": 2}}},
            "stages": [stage(model, "extend", "source", "decode")],
            "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1,
                         "mix": [{"prompt_tokens": 16, "output_tokens": 1}]},
                         "slo": {"ttft_s": 0.01, "tpot_s": 0.01},
                         "simulation": {"arrival_rates_rps": [100], "arrival_process": "regular",
                                        "duration_s": 0.05, "warmup_s": 0.01, "max_batch_size": 1}},
            "options": {"estimate_range": False, "control": control, **options}}
    data["stages"][0]["workload"]["batch"] = 1
    del data["stages"][0]["workload"]["parallelism"]
    return data


def _observe_programs(monkeypatch):
    from noblewoods import serving_simulation

    build = serving_simulation._pipeline_program
    seen = []

    def observe(templates, waves, width, resources, result):
        program = build(templates, waves, width, resources, result)
        seen.append((templates, resources, program))
        return program

    monkeypatch.setattr(serving_simulation, "_pipeline_program", observe)
    return seen


def test_simulation_contains_and_pays_partition_control(model, monkeypatch):
    from noblewoods.design import evaluate_config

    seen = _observe_programs(monkeypatch)
    fast = evaluate_config(_pipeline_config(model, SEQUENCER))
    templates, _, _ = seen[-1]
    exposure = [row["exposed_s"] for row in
                fast["fixed_operation_time"]["launch_dispatch"]["call_models"][0]["partition_control"]]
    # Each partition's forward wave opens with its charged control visit, which the simulator schedules.
    for index, select in enumerate(templates):
        first = select("forward", 0).visits[0]
        assert first.seconds == pytest.approx(exposure[index]) and first.stages == (index,)
    slower = {**SEQUENCER, "sequencer": {**SEQUENCER["sequencer"], "issue_cycles": 10000}}
    slow = evaluate_config(_pipeline_config(model, slower))
    fast_ttft, slow_ttft = (result["simulation"]["candidates"][0]["ttft"]["mean_s"] for result in (fast, slow))
    # Both partitions issue 5000 more cycles before their first command on the request's path.
    assert slow_ttft - fast_ttft >= 2 * 5000 * NS * (1 - 1e-6)


def test_simulation_holds_the_shared_host_for_each_partition_submission(model, monkeypatch):
    from noblewoods.design import evaluate_config

    seen = _observe_programs(monkeypatch)
    evaluate_config(_pipeline_config(model, HOST))
    templates, resources, program = seen[-1]
    hosts = [visit for select in templates for visit in select("forward", 0).visits if visit.host_s]
    assert len(hosts) == 2
    held = [visit for visit in program.visits if visit.held]
    # Both partitions' submissions hold the one host resource of the pool in the simulated program,
    # for the call's host time and apart from the partition's own exposure.
    assert len(held) == 2 and all(visit.held == ((resources["host"], hosts[index].host_s),)
                                  for index, visit in enumerate(held))
    assert len({visit.resources[0] for visit in held}) == 2


def test_declared_signal_reaches_the_simulated_request(model):
    from noblewoods.design import evaluate_config

    signal = {"cycles": 1000, "clock_ghz": 1, "source": "Declared flag write and poll cycles."}
    plain, signalled = (evaluate_config(_pipeline_config(model, SEQUENCER, **extra))
                        for extra in ({}, {"handoff": signal}))
    boundary, = [event for event in signalled["fixed_operation_time"]["kernel_handoff"]["events"]
                 if "transport_s" in event]
    assert boundary["signal_s"] == pytest.approx(1000 * NS) and not boundary["missing"]
    # The signal also times hand-offs inside each call, so the boundary share is read against this design's
    # own uncontrolled step: control plus the one boundary signal.
    control, = signalled["fixed_operation_time"]["launch_dispatch"]["call_models"]
    assert control["exposed_s"] == pytest.approx(
        sum(row["exposed_s"] for row in control["partition_control"]) + 1000 * NS)
    ttft = [result["simulation"]["candidates"][0]["ttft"]["mean_s"] for result in (plain, signalled)]
    billed = [result["stages"][0]["service_seconds_per_request"] for result in (plain, signalled)]
    # The simulated request moves with the billed step.
    assert ttft[1] - ttft[0] == pytest.approx(billed[1] - billed[0], rel=1e-6, abs=1e-12)


def _named_config(tmp_path, control, **options):
    from test_routed_pipeline import _tiny_dense_model

    hardware = yaml.safe_load(Path("examples/systems/package_network_hardware.yaml").read_text())
    return {"hardware": hardware, "workload": {"model": str(_tiny_dense_model(tmp_path)), "context": 4,
                                               "parallelism": {"tp": 1, "pp": 3}},
            "options": {"control": control, **options}}


def test_named_hierarchy_charges_partition_control_and_boundary_signals(tmp_path):
    from noblewoods.design import evaluate_config

    base = evaluate_config(_named_config(tmp_path, SEQUENCER))
    dispatch = base["fixed_operation_time"]["launch_dispatch"]
    assert dispatch["status"] == "charged" and not dispatch["missing"]
    assert len(dispatch["partition_control"]) == 3
    # One microbatch crosses the three partitions in order, so the request carries all three.
    assert dispatch["exposed_s"] == pytest.approx(sum(row["exposed_s"] for row in dispatch["partition_control"]))
    assert base["results"]["step_time_s"] == pytest.approx(dispatch["controlled_elapsed_s"])
    handoff = base["fixed_operation_time"]["kernel_handoff"]
    boundaries = [event for event in handoff["events"] if "transport_s" in event]
    assert len(boundaries) == 2 and all(event["transport_s"] > 0 for event in boundaries)
    assert "options.handoff.cycles" in handoff["missing"]
    assert not any(field.startswith("routed_pipeline.") for field in (*handoff["missing"], *dispatch["missing"]))
    slower = {**SEQUENCER, "sequencer": {**SEQUENCER["sequencer"], "issue_cycles": 10000}}
    slow = evaluate_config(_named_config(tmp_path, slower))
    assert slow["results"]["step_time_s"] - base["results"]["step_time_s"] >= 3 * 5000 * NS * (1 - 1e-6)
    signal = {"cycles": 1000, "clock_ghz": 1, "source": "Declared flag write and poll cycles."}
    signalled = evaluate_config(_named_config(tmp_path, SEQUENCER, handoff=signal))
    named = signalled["fixed_operation_time"]["launch_dispatch"]
    assert named["exposed_s"] == pytest.approx(sum(row["exposed_s"] for row in named["partition_control"]) + 2000 * NS)
    assert signalled["results"]["step_time_s"] == pytest.approx(named["service_interval_s"])
    host = evaluate_config(_named_config(tmp_path, HOST))
    events = [event for event in host["fixed_operation_time"]["kernel_handoff"]["events"] if "transport_s" in event]
    assert all(event["signal"] == "controller completion after the deposit" for event in events)
    assert host["fixed_operation_time"]["launch_dispatch"]["status"] == "charged"
    # Host submission holds the one host from each partition's start; only a later partition waits for it.
    clock = free = 0.0
    for row, stage in zip(host["fixed_operation_time"]["launch_dispatch"]["partition_control"],
                          host["constraints"]["stage_constraints"], strict=True):
        start = max(clock, free)
        free, clock = start + row["host_s"], start + row["exposed_s"] + stage["seconds"]
    # Responses complete with the last partition; the next request also waits for the host to finish.
    assert host["results"]["pipeline"]["request_latency_s"] == host["latency"]["ttft_s"] == pytest.approx(clock)
    assert host["results"]["step_time_s"] == pytest.approx(max(clock, free))
    assert host["fixed_operation_time"]["launch_dispatch"]["service_interval_s"] == pytest.approx(max(clock, free))


def test_routed_response_precedes_host_release():
    from noblewoods.design import _single_call_latency
    from noblewoods.routed_pipeline import _response_times

    summary = {"pipeline": _response_times(15., 40.), "step_time_s": 40., "tokens_per_s": 1 / 40,
               "feasible": True, "feasibility_status": "feasible"}
    latency = _single_call_latency(summary, "decode", {"ttft_s": 20., "tpot_s": 45.})
    assert latency["ttft_s"] == 15. and latency["tpot_s"] == 40.
    assert latency["slo_tokens_per_s"] == 1 / 40
    assert _single_call_latency(summary, "decode", {"tpot_s": 30.})["slo_tokens_per_s"] == 0
    assert _single_call_latency(summary, "prefill", {"ttft_s": 14.})["slo_tokens_per_s"] == 0
