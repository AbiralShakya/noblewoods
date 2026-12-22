"""Request-level conservation with placed memory and directed layer handoffs."""

from copy import deepcopy
import json
import os
import pickle
from pathlib import Path
from traceback import format_exc

import pytest

from thermal_boundary import assert_assumed_boundary
from vlsr.backends import hotspot
from vlsr.design import evaluate_config

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")


def _placed_pipeline(tmp_path):
    model = tmp_path / "decoder.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 64,
        "max_position_embeddings": 128, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    }))
    layout = Path(__file__).resolve().parents[1] / "examples" / "floorplans" / "hbm.yaml"
    from test_dram_energy_paths import _reference_dram_circuit

    # Energy conservation needs every rate priced. The preset leaves the HBM array rails and the
    # 40GBASE-KR4 port idle unresolved, so the arms carry a synthetic array circuit (DQ stays priced
    # by the preset's clocked coupon) and the synthetic board transport with a stated zero idle draw.
    circuit = {key: value for key, value in _reference_dram_circuit().items() if key != "dq"}
    hardware = {
        "extends": "fabric_hbm", "floorplan": str(layout), "power_limit_w": None,
        "thermal": {"policy": "ignore"},
        "system": {"packages": 2, "between": {"attachment": "test_board_transport"}},
        "asserted": {"memory.hbm.dram_circuit": {
            "scope": "memory.hbm", "value": circuit,
            "source": "Synthetic circuit fixture for request-level energy conservation."},
            "links.fabric_between.leakage_w_per_lane": {
                "value": 0.0, "scope": "links.fabric_between",
                "source": "Synthetic test transport with no idle draw."}},
    }
    return {
        "pools": {"generation": {"hardware": hardware}},
        "stages": [{"name": "sample", "pool": "generation", "workload": {
            "model": str(model), "phase": "decode", "batch": 2, "context": 8,
            "precision": {"compute": "bf16", "activations": "bf16", "weights": "bf16"},
            "parallelism": {"pp": 2, "microbatches": 2},
            "pipeline": {"stages": [{"name": "input", "layers": 1}, {"name": "output", "layers": 1}]},
        }}],
        "schedule": {
            "policy": "pipeline",
            "requests": {"decode_tokens": 1, "mix": [{"prompt_tokens": 8, "output_tokens": 1}]},
            "slo": {"ttft_s": 0.01, "tpot_s": 0.01},
            "simulation": {"duration_s": 0.003, "arrival_rates_rps": [500],
                           "arrival_process": "regular", "batch_wait_s": 0.0022},
        },
    }


_ARMS = ("nominal", "slower", "capped")


def _placed_arm(tmp_path, arm):
    graph = _placed_pipeline(tmp_path)
    # These checks reconcile the simulated schedule at its installed operating point.
    graph["options"] = {"estimate_range": False}
    if arm == "slower":
        graph["pools"]["generation"]["hardware"]["system"]["between"] = {"attachment": "test_board_transport", "lane_gbps": 4}
    elif arm == "capped":
        graph["pools"]["generation"]["hardware"].update(power_limit_w=500, power_limit_scope="kernel")
        graph["schedule"]["requests"].update(context_policy="final")
        graph["schedule"]["requests"]["mix"][0]["name"] = "eight-token prefix"
    return graph


@pytest.fixture(scope="module")
def placed_run_directory(tmp_path_factory, request):
    config = request.config
    # xdist resets its active distribution options in workers. The parsed arguments still
    # distinguish a local -n run from environments that need independent evaluations.
    options = getattr(config, "known_args_namespace", None)
    share = (os.name == "posix" and hasattr(config, "workerinput") and getattr(options, "numprocesses", None)
             and options.dist != "each" and not options.tx)
    base = tmp_path_factory.getbasetemp()
    # Local workers have separate directories under the controller's run directory.
    return (base.parent if share else base), share


@pytest.fixture
def placed_hotspot_grids(placed_run_directory, monkeypatch, compact_package_mesh):
    from vlsr.backends.hotspot import ENV_CACHE_DIR

    base, _ = placed_run_directory
    # Each case still assesses its own power and thermal constraints. Only
    # complete, validated HotSpot grids are reusable within this test run.
    monkeypatch.setenv(ENV_CACHE_DIR, str(base / "placed_hotspot_grids"))


@pytest.fixture(scope="module")
def placed_arms(tmp_path_factory, placed_run_directory):
    """Share each physical evaluation among this run's cases using hotspot_default."""
    base, share = placed_run_directory
    shared = base / "placed_layer_visits"
    shared.mkdir(exist_ok=True)

    def result(arm):
        cached = shared / f"{arm}.pickle"
        partial = cached.with_suffix(".tmp")

        def publish(value, failure):
            # Preserve the evaluator's Python values, including integer batch-width keys.
            partial.write_bytes(pickle.dumps((value, failure)))
            partial.replace(cached)

        with (shared / f"{arm}.lock").open("a") as lock:
            if share:
                from fcntl import LOCK_EX, flock

                flock(lock, LOCK_EX)
            if cached.exists():
                value, failure = pickle.loads(cached.read_bytes())
                if failure is not None:
                    pytest.fail(f"Placed pipeline arm {arm!r} failed during evaluation:\n{failure}", pytrace=False)
                return value
            # The first case to need the arm evaluates it. Its own assertions run separately.
            try:
                value = evaluate_config(_placed_arm(tmp_path_factory.mktemp(arm), arm), detail=True)
            except Exception:
                publish(None, format_exc())
                raise
            publish(value, None)
            return value

    def observation(arm):
        point, = result(arm)["simulation"]["candidates"]
        busy = point["resource_busy_seconds"]
        return busy["pool:generation/pipeline/fabric"], point["ttft"]["mean_s"], point["service_energy_j"]

    return result, observation


@pytest.mark.parametrize("arm", _ARMS)
@pytest.mark.usefixtures("placed_hotspot_grids", "characterized_test_fabric")
def test_placed_layer_visits_reconcile(placed_arms, arm):
    evaluate, _ = placed_arms
    result = evaluate(arm)
    stage, = result["stages"]
    pipeline = stage["layer_pipeline"]
    point, = result["simulation"]["candidates"]
    base = "pool:generation/pipeline"
    busy = point["resource_busy_seconds"]
    assert result["results"]["feasible"] is True
    assert stage["constraints"]["bandwidth_paths"]["hbm"]["effective_bytes_per_s"] > 0
    assert any(path["from_port"] is not None and path["to_port"] is not None
               for path in stage["constraints"]["path_costs"].values() if path["kind"] == "network")
    assert point["completed_requests"] == point["arrivals"] == point["emitted_output_tokens"] == 2
    assert point["batch_width_counts_by_stage"] == {"sample": {2: 1}}
    assert point["output_emissions_by_stage"] == {"sample": 2}
    assert point["peak_resident_requests_per_replica"] == {"pool:generation": 2}
    assert point["ttft"]["mean_s"] == pytest.approx(
        (0.002 + sum(pipeline["microbatch_completion_s"])) / 2, abs=1e-12)
    assert [busy[f"{base}/{i}"] for i in range(2)] == pytest.approx(pipeline["stage_busy_s"], abs=1e-12)
    assert busy[f"{base}/fabric"] == pytest.approx(pipeline["fabric_busy_s"], abs=1e-12)
    idle_w = sum(row["static_w_per_rank"] * len(row["rank_ids"])
                 for row in stage["constraints"]["stage_constraints"])
    assert point["idle_energy_j"] == pytest.approx(idle_w * point["measurement_s"])
    assert point["service_energy_j"] + idle_w * pipeline["step_time_s"] == pytest.approx(stage["energy_j_per_call"])
    assert point["energy_j"] == pytest.approx(point["service_energy_j"] + point["idle_energy_j"])
    if arm == "capped":
        assert not pipeline["transport_power_pacing"]


@pytest.mark.usefixtures("placed_hotspot_grids", "characterized_test_fabric")
def test_placed_layer_visits_respond_to_link_rate(placed_arms):
    _, observe = placed_arms
    baseline, low_rate = observe("nominal"), observe("slower")
    assert all(slow > fast for fast, slow in zip(baseline[:2], low_rate[:2]))


@pytest.mark.usefixtures("placed_hotspot_grids", "characterized_test_fabric")
def test_placed_layer_visits_hold_under_kernel_power_cap(placed_arms):
    _, observe = placed_arms
    baseline, capped_point = observe("nominal"), observe("capped")
    assert capped_point == pytest.approx(baseline, rel=1e-9, abs=1e-15)


def test_concurrent_pipeline_calls_wait_for_receiver_mailbox():
    from vlsr.latency import (BatchingPolicy, PipelineTiming, PipelineVisit, RequestClass,
                                    Resource, ServingPlan, Stage, simulate_serving)

    resources = {"pipeline": Resource(max_resident_requests_per_replica=2),
                 "input": Resource(), "output": Resource(), "fabric": Resource()}
    timing = PipelineTiming((
        PipelineVisit(2, 2, ("input",), (), ("input", 0)),
        PipelineVisit(1, 1, ("input", "output", "fabric"), (0,), ("input", 0),
                      deposit="output", releases_mailbox=True),
        PipelineVisit(5, 5, ("output",), (1,), ("output", 0),
                      releases_mailbox=True, emission_positions=(0,)),
    ), cooldown_s=0)
    stage = Stage("sample", "pipeline", lambda _: timing, pipeline=True)
    plan = ServingPlan(resources, {"sample": stage}, ("sample",), ("sample",))

    result = simulate_serving(plan, (RequestClass(8, 1),), BatchingPolicy(), arrival_rate_rps=0.5,
                              duration_s=11, arrival_process="regular")
    # The second input computes from t=3 to t=5 while the first output runs.
    # Its deposit waits until t=8 and its output runs from t=9 onward.
    assert result.ttft.mean_s == 8
    assert result.arrivals == 6
    assert result.completed_requests == result.emitted_output_tokens == 1
    assert result.peak_resident_requests_per_replica == {"pipeline": 2}
    assert result.resource_busy_seconds == {"pipeline": 0, "input": 8, "output": 9, "fabric": 2}
    assert result.service_energy_j == 15


def _paired_pipeline_modules(x, mirrored):
    def block(x, y, width, height, **extra):
        return dict(x_mm=x, y_mm=y, width_mm=width, height_mm=height, **extra)

    return {"package": "shared_plane", "hardware": {
        "format": "vlsr.fabric/1", "name": "sram_pipeline",
        "source": "Study assembly for comparing placed layer and KV transfer service.",
        "timing_pipeline": "compact",
        "logic": {"profile": "banked_45nm", "array_count": 1},
        "dies": [{"name": "logic", "role": "logic", "node": "freepdk45", "area_mm2": 440}],
        "tiers": [{"name": "local", "technology": "sram", "attachment": "on_die", "host": "logic",
                   "size": "2MiB", "regions": 1, "active_banks_per_region": 8,
                   "classes": ["weight", "embedding_table", "activation", "kv_cache"]}],
        "system": {"packages": 1, "chips_per_package": 2,
                   "within": {"attachment": "cache_bridge", "host": "logic", "lanes": 8, "lane_gbps": 8,
                              "links_per_chip": 1, "topology": "ring"}},
        "floorplan": {
            "dies": {"logic": {"width_mm": 22, "height_mm": 20, "blocks": {
                "array/0": block(6, 3, 8, 11),
                "sram/local/0/0": block(14, 3, 7, 10),
                "collective/within/0": block(7, 19, 2, 1, side="north", source="Placed layer-transfer port."),
                "serving/state": block(21, 14, 1, 2, side="east", source="Placed KV adapter port."),
            }}},
            "package": {"frame": "shared_plane", "width_mm": 48, "height_mm": 41, "chips": [
                {"dies": {"logic": {"x_mm": x, "y_mm": y, "orientation": orient}}}
                for y, orient in zip((0, 21), ("FN", "S") if mirrored else ("N", "FS"), strict=True)
            ]},
        },
    }}


def test_placed_kv_shards_preserve_pipeline_cohort_and_respond_to_trace_length(tmp_path, isolated_transport_timing):
    pytest.importorskip("vlsr.serving_shards")
    cfg = _placed_pipeline(tmp_path)
    cfg["options"] = {"estimate_range": False}
    cfg["pools"] = {"prompt": _paired_pipeline_modules(0, False),
                    "generation": _paired_pipeline_modules(24, True)}
    decode, = cfg["stages"]
    cfg["stages"].insert(0, {"name": "prepare", "pool": "prompt",
                             "workload": {**deepcopy(decode["workload"]), "phase": "prefill"}})
    cfg["links"] = {"state": {"lanes": 16, "derive": {
        "kind": "serdes", "medium": "interposer", "pitch_um": 45, "clock_ghz": 0.75, "mux_ratio": 9,
        "transceiver": {"clocking": "forwarded", "lanes_per_clock": 16, "ffe_post": "auto"},
        "esd": {"model": "cdm", "target_v": 5},
    }}}
    cfg["transfers"] = [{"from": "prepare", "to": "sample", "tensor": "kv_cache",
                         "link": "state", "overlap": True}]
    shifted = deepcopy(cfg)
    shifted["pools"]["generation"]["hardware"]["floorplan"]["package"]["chips"][1]["dies"]["logic"]["x_mm"] = 25
    timings = []
    for graph in (cfg, shifted):
        result = evaluate_config(graph, detail=True)
        # The fixture keeps both pools off HotSpot, so no placed schedule awaits joint thermal qualification
        # and the scheduler publishes its candidates rather than withholding them as nominal values.
        simulation = result["simulation"]
        assert "nominal_candidates" not in simulation
        candidate, = simulation["candidates"]
        handoff, = result["transfers"]
        prompt, decode = result["stages"]
        assert candidate["completed_requests"] == candidate["emitted_output_tokens"] == 2
        assert candidate["resource_busy_seconds"]["link:state"] == pytest.approx(
            handoff["wire_hold_s_per_request"], abs=1e-12)
        transfer_bytes = sum(row["bytes_per_call"] for row in handoff["placed_shards"])
        # Requests × prefix × layers × K/V × KV heads × head width × bytes.
        assert transfer_bytes == 2 * 8 * 2 * 2 * 2 * 16 * 2
        assert all(row["bytes_per_call"] == transfer_bytes / 2 for row in handoff["placed_shards"])
        ledger = candidate["transfer_service_by_stage"]
        shards = handoff["placed_shards"]
        send_s = max(row["source_adapter"]["seconds"] for row in shards)
        receive_s = max(row["target_adapter"]["seconds"] for row in shards)
        expected = {
            "read": (handoff["source_copy_s_per_request"] - send_s, handoff["source_buffer_j_per_request"]),
            "send_adapter": (send_s, sum(row["source_adapter"]["energy_j"] for row in shards)),
            "wire": (handoff["wire_hold_s_per_request"], handoff["link_energy_j_per_request"]),
            "receive_adapter": (receive_s, sum(row["target_adapter"]["energy_j"] for row in shards)),
            "write": (handoff["target_copy_s_per_request"] - receive_s, handoff["target_buffer_j_per_request"]),
        }
        assert ledger.keys() == {f"link:state:{leg}" for leg in expected}
        for leg, (seconds, joules) in expected.items():
            service = ledger[f"link:state:{leg}"]
            assert service["started_payload_bytes"] == transfer_bytes
            assert service["occupied_seconds"] == pytest.approx(seconds, abs=1e-12)
            assert service["service_energy_j"] == pytest.approx(joules, rel=1e-9, abs=1e-18)
        transfer_standby = sum(handoff[f"{side}_{part}_j_per_request"]
                               for side in ("source", "target") for part in ("clock", "board_standby"))
        assert 0 < transfer_standby <= candidate["idle_energy_j"]
        transfer_service = sum(row["service_energy_j"] for row in ledger.values())
        assert transfer_service + transfer_standby == pytest.approx(handoff["energy_j_per_request"])
        assert candidate["ttft"]["mean_s"] == pytest.approx(
            0.001 + prompt["seconds_per_call"] + handoff["seconds_per_call"]
            + sum(decode["layer_pipeline"]["microbatch_completion_s"]) / 2, abs=1e-12)
        stage_dynamic = 0.0
        for stage in (prompt, decode):
            static = sum(row["static_w_per_rank"] * len(row["rank_ids"])
                         for row in stage["constraints"]["stage_constraints"])
            stage_dynamic += stage["energy_j_per_call"] - static * stage["seconds_per_call"]
        assert candidate["service_energy_j"] == pytest.approx(
            stage_dynamic + transfer_service, abs=1e-12)
        timings.append((handoff["wire_completion_delay_s_per_request"], candidate["ttft"]["mean_s"]))
    assert all(after > before for before, after in zip(*timings))


def test_kernel_cap_paces_mapped_send_without_replacing_system_joules():
    from types import SimpleNamespace

    from vlsr.pipeline_design import _visit_templates

    def record(name, energy, links):
        return SimpleNamespace(name=name, phase="decode", energy_j=energy, time_s=1.0,
                               physical_floor={}, collective_by_link=links)

    send = record("pp.send", 15.0, {"fabric": 1.0})
    receive = record("pp.receive", 2.0, {})
    op = SimpleNamespace(name=send.name, collective="p2p", collective_bytes=1)
    workloads = [SimpleNamespace(ops=[op], meta={"collectives": {send.name: {"group_size": 2}}}),
                 SimpleNamespace(ops=[], meta={})]
    reports = [SimpleNamespace(ops=[visit], provenance={}, pipeline_idle_w={"static": 2.0})
               for visit in (send, receive)]
    charge = SimpleNamespace(transfers=[((0, 2), 1, None)])
    network = SimpleNamespace(
        width=2, stage_of={0: 0, 1: 0, 2: 1, 3: 1},
        edges={(0, 2): {"from_rank": 0, "to_rank": 2, "effective_bytes_per_s": 1.0}},
        charge=lambda *args: charge, rank_energy_bound=lambda _: {0: 11.0, 1: 11.0, 2: 7.0, 3: 7.0},
    )
    for cap, expected_s in ((None, 2.0), (50.0, 2.0), (7.5, 3.0)):
        hw = SimpleNamespace(package=SimpleNamespace(power_limit_scope="kernel", power_limit_w=cap))
        templates, paced = _visit_templates(
            hw, network, workloads, reports, reports, SimpleNamespace(schedule="forward"),
            SimpleNamespace(pp=2, microbatches=1), {}, capture_energy=True)
        visit, = templates[0]("forward", 0).visits
        assert visit.dynamic_j == 34.0
        assert visit.seconds == expected_s
        assert bool(paced) == (expected_s > 2.0)


def test_step_copy_pacing_uses_declared_board_headroom():
    from types import SimpleNamespace

    from vlsr.serving_transport import TransportPower, copy_seconds

    hw = SimpleNamespace(meta={"fabric": {"floorplan": True}})
    report = SimpleNamespace(power_limit_w=None, feasible=True, metric_coverage={}, step_time_s=1.0,
                             energy_by_component={"static": 1.5})
    for concurrent in ({}, {"state": 0.25}):
        power = TransportPower(10.0, "step", 0.5 - sum(concurrent.values()), concurrent)
        seconds = copy_seconds(hw, report, 0.1, 1.0, "KV read",
                               additional_idle_w=power.reserve_w, board_limit_w=power.limit_w)
        assert seconds == 0.125
        assert power.check(1.5, seconds, 1.0, "KV read", memory_copy=True) is None
        with pytest.raises(ValueError, match="no power remains"):
            copy_seconds(hw, report, 0.1, 1.0, "KV read",
                         additional_idle_w=power.reserve_w, board_limit_w=2.0)
    assert "no per-kernel power breakdown" in TransportPower(10.0, "kernel", 0.5, {}).check(
        1.5, 1.0, 1.0, "KV read", memory_copy=True)


def test_transfer_window_clips_each_parallel_component():
    from vlsr.latency import (BatchingPolicy, RequestClass, Resource, ServingPlan, Stage, StepTiming,
                                    simulate_serving)

    timing = StepTiming(4.0, 5.0, energy_intervals=((0.0, 1.0, 1.0), (0.0, 4.0, 4.0)),
                        payload_bytes=128)
    plan = ServingPlan({"link": Resource()}, {"wire": Stage("wire", "link", lambda batch: timing)},
                       ("wire",), ("wire",))
    point = simulate_serving(plan, (RequestClass(8, 1),), BatchingPolicy(), arrival_rate_rps=1,
                             duration_s=3, warmup_s=1, arrival_process="regular")
    assert point.service_energy_j == 2.0
    assert point.transfer_service_by_stage["wire"] == {
        "started_payload_bytes": 0.0, "occupied_seconds": 2.0, "service_energy_j": 2.0}


@pytest.mark.usefixtures("placed_hotspot_grids")
def test_live_pipeline_profiles_hold_fixed_kv_across_widths(tmp_path, monkeypatch):
    from vlsr import pipeline_design

    cfg = _placed_pipeline(tmp_path)
    cfg["options"] = {"estimate_range": False}
    cfg["stages"][0]["workload"]["batch"] = 4
    cfg["pools"]["generation"]["replicas"] = 2
    cfg["schedule"]["requests"]["mix"] = [
        {"name": "short", "prompt_tokens": 6, "output_tokens": 2},
        {"name": "long", "prompt_tokens": 8, "output_tokens": 3},
    ]
    cfg["schedule"]["simulation"].update(batching="static", duration_s=0.002, batch_wait_s=0.0,
                                         arrival_rates_rps=[2000, 4000])

    evaluate = pipeline_design.evaluate_pipeline
    observed = {}

    def observe(hw, source, scenario, spec, options, placement, **kwargs):
        point = evaluate(hw, source, scenario, spec, options, placement, **kwargs)
        if kwargs.get("admission_scenario") is not None:
            per_rank = []
            for stage, report in zip(point["constraints"]["stage_constraints"], kwargs["mapped_reports"], strict=True):
                for tier, cap in stage["constraints"]["capacity_bytes"].items():
                    active = sum(row.charged_bytes for row in report.residency
                                 if row.cls == "kv_cache" and row.level == tier and not row.is_transient)
                    persistent = active + cap["reserved_persistent_state"]
                    if persistent:
                        per_rank.append(persistent)
                    assert cap["required"] <= cap["total"]
            observed[scenario.batch, scenario.seq_len] = per_rank
        return point

    monkeypatch.setattr(pipeline_design, "evaluate_pipeline", observe)
    result = evaluate_config(cfg, detail=True)
    assert {1, 4} <= {width for width, _ in observed}
    # Four slots at ten tokens, one layer per rank, K and V, two heads of
    # width sixteen, and two bytes per element.
    assert all(row == [4 * 10 * 2 * 2 * 16 * 2] * 2 for row in observed.values())
    assert any(c["tpot"]["count"] > 0 for c in result["simulation"]["candidates"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("placed_hotspot_grids")
def test_unchecked_live_pipeline_keeps_nominal_slo_and_withholds_selection(tmp_path, monkeypatch):
    from vlsr import pipeline_design

    cfg = _placed_pipeline(tmp_path)
    cfg["options"] = {"estimate_range": False}
    evaluate = pipeline_design.evaluate_pipeline

    def unresolved(*args, **kwargs):
        point = evaluate(*args, **kwargs)
        if kwargs.get("admission_scenario") is not None:
            point["results"].update(feasible=None, unverified_reasons=["board limit not established"])
            point["constraints"]["unchecked_constraints"] = {
                "pipeline": {"board_power_constraint": {"missing": ["dynamic energy"]}},
            }
            point["fixed_operation_time"]["launch_dispatch"].update(
                status="incomplete", missing=["routed_pipeline.cross_partition_dispatch"])
        return point

    monkeypatch.setattr(pipeline_design, "evaluate_pipeline", unresolved)
    result = evaluate_config(cfg)
    simulation = result["simulation"]
    candidate, = simulation["candidates"]
    assert simulation["best"] is result["slo_cost_proxy"] is None
    # The unchecked dynamic energy, not heat, keeps SLO selection withheld: the scheduler
    # values stay nominal while the joint heat is labelled under the assumed package boundary.
    assert_assumed_boundary(simulation["joint_thermal"], [stage["constraints"].get("thermal")
                                                         for stage in result["stages"] if stage["calls_per_request"]])
    assert candidate["slo_output_tokens_per_s"] is None
    assert candidate["nominal_slo_output_tokens_per_s"] > 0
    assert candidate["ttft"]["count"] == 2
    assert any("dynamic energy" in row for row in simulation["unverified_reasons"])
    assert any("board limit not established" in row for row in simulation["unverified_reasons"])
    assert any("cross_partition_dispatch" in row for row in simulation["precision_reasons"])
