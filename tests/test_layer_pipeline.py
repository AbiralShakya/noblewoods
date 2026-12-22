"""Pipeline schedules, rank ownership and boundary conservation."""

from copy import deepcopy
from dataclasses import dataclass
import json

import pytest

from assumed_boundary_check import check_assumed_boundary
from model_fixtures import integration_mapper

from vlsr.backends import hotspot
from vlsr.cli import main
from vlsr.design import evaluate_config
from vlsr.mappers.accelforge import accelforge_available
from vlsr.pipeline_schedule import Visit, saved_slots, schedule_pipeline, stage_order

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")


@dataclass(frozen=True)
class Block:
    visits: tuple


@pytest.mark.parametrize("waves,expected", [(1, [7]), (2, [7, 12]), (3, [7, 12, 17])])
def test_unequal_forward_stages(waves, expected):
    left = Block((Visit(2, (0,)), Visit(0, (0,), True, 1)))
    right = Block((Visit(5, (1,)),))
    pipeline = schedule_pipeline("forward", [lambda *_: left, lambda *_: right], waves, trace=True)
    assert pipeline["microbatch_completion_s"] == expected
    assert pipeline["step_time_s"] == expected[-1]
    assert pipeline["resource_service_floor_s"] == 5 * waves


def test_independent_link_can_overlap_receiver_compute():
    left = Block((Visit(2, (0,)), Visit(1, (), True, 1)))
    right = Block((Visit(5, (1,)),))
    result = schedule_pipeline("forward", [lambda *_: left, lambda *_: right], 3, trace=True)
    assert result["microbatch_completion_s"] == [8, 13, 18]
    assert result["fabric_busy_s"] == 3


@pytest.mark.parametrize("policy,slots", [("gpipe", (4, 4)), ("1f1b", (2, 1))])
def test_training_timeline_distinguishes_saved_activations(policy, slots):
    def stage(index):
        def wave(phase, _):
            peer = 1 if (phase, index) == ("forward", 0) else 0 if (phase, index) == ("backward", 1) else None
            seconds = {"forward": 1, "backward": 2, "update": 0}[phase]
            return Block((Visit(seconds, (index,), receiver=peer),))
        return wave

    result = schedule_pipeline(policy, [stage(0), stage(1)], 4, trace=True)
    assert result["step_time_s"] == 15
    assert result["stage_busy_s"] == [12, 12]
    assert tuple(saved_slots(stage_order(policy, index, 2, 4)) for index in range(2)) == slots
    for wave in range(4):
        times = {(event["stage"], event["phase"]): event for event in result["timeline"] if event["microbatch"] == wave}
        assert times[1, "forward"]["start_s"] >= times[0, "forward"]["finish_s"]
        assert times[1, "backward"]["start_s"] >= times[1, "forward"]["finish_s"]
        assert times[0, "backward"]["start_s"] >= times[1, "backward"]["finish_s"]


def _design(tmp_path, *, training=False, mapper="accelforge"):
    model = tmp_path / "tiny.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 64,
        "max_position_embeddings": 128, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    }))
    return {
        "hardware": "fabric_hbm_in_package",
        "options": {"mapper": mapper},
        "workload": {"model": str(model), "phase": "train" if training else "decode", "batch": 4, "context": 8,
                     "precision": {"compute": "bf16", "activations": "bf16", "weights": "bf16"},
                     "parallelism": {"pp": 2, "tp": 2, "microbatches": 2},
                     "pipeline": {"schedule": "gpipe" if training else "forward",
                                  "stages": [{"name": "input", "layers": 1}, {"name": "output", "layers": 1}]},
                     **({"optimizer": "adamw"} if training else {})},
    }


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_distinct_microbatch_shape_and_transfer_conservation(tmp_path):
    design = _design(tmp_path)
    result = evaluate_config(design, detail=True)
    metrics, constraints = result["results"], result["constraints"]
    assert metrics["tokens_per_step_system"] == 4
    assert result["workload"]["active_ranks"] == 4
    assert metrics["step_time_s"] >= constraints["physical_floor"]["seconds"]
    edge, = metrics["pipeline"]["transfers"]
    assert edge["bytes_per_rank_per_microbatch"] == 2 * 64 * 2
    assert edge["logical_bytes_per_step"] == 2 * 2 * 2 * 64 * 2
    wire = [row for name, row in constraints["path_costs"].items() if name.startswith("pipeline_send")]
    assert len(wire) == 2
    assert [row["wire_bytes"] for row in wire] == [512, 512]
    assert sum(row["energy_j"] for row in constraints["path_costs"].values()) == pytest.approx(
        metrics["energy_by_component_j"]["interconnect"])
    assert sum(row["energy_j_per_request"] for row in constraints["stage_constraints"]) == pytest.approx(
        metrics["system_energy_j"])
    capacity = constraints["stage_constraints"][0]["constraints"]
    assert sum(v.get("kv_cache", 0) for v in capacity["resident_bytes_by_class"].values()) == 4 * 8 * 16 * 2 * 2
    for name in ("pp.send.read", "pp.receive"):
        records = [op for report in result["reports"] for op in report["ops"] if op["name"] == name]
        assert len(records) == 1
        assert sum(records[0]["bytes_by_level"].values()) == edge["bytes_per_rank_per_microbatch"]


def test_training_sends_gradient_in_reverse_and_updates_once(tmp_path, integration_mapper):
    result = evaluate_config(_design(tmp_path, training=True, mapper=integration_mapper), detail=True)
    metrics = result["results"]
    assert result["kind"] == "training"
    assert metrics["token_kind"] == "training"
    assert metrics["tokens_per_step_system"] == 4 * 8
    activation, gradient = metrics["pipeline"]["transfers"]
    assert gradient["rank_pairs"] == [(b, a) for a, b in activation["rank_pairs"]]
    assert activation["logical_bytes_per_step"] == gradient["logical_bytes_per_step"] == 4 * 8 * 64 * 2 * 2
    timeline = metrics["pipeline"]["timeline"]
    for stage in range(2):
        updates = [row for row in timeline if row["stage"] == stage and row["phase"] == "update"]
        assert {row["microbatch"] for row in updates} == {0}
        assert min(row["start_s"] for row in updates) >= max(row["finish_s"] for row in timeline
                                                            if row["phase"] == "backward")


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_cli_reports_schedule_and_refuses_malformed_stage_count(tmp_path, capsys):
    cfg = _design(tmp_path)
    path = tmp_path / "design.yaml"
    output = tmp_path / "ledger.json"
    path.write_text(json.dumps(cfg))
    assert main(["design", str(path), "--json-out", str(output)]) == 0
    stdout = capsys.readouterr().out
    assert "Pipeline forward | 2 stages | 2 microbatches" in stdout
    assert json.loads(output.read_text())["results"]["pipeline"]["microbatches"] == 2
    cfg["workload"]["pipeline"]["stages"][0]["layers"] = True
    path.write_text(json.dumps(cfg))
    assert main(["design", str(path)]) == 2
    diagnostic = capsys.readouterr().err
    assert len(diagnostic.splitlines()) == 1
    assert "workload.pipeline.stages[0].layers" in diagnostic


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_expert_groups_span_data_replicas_without_duplicating_outputs(tmp_path):
    cfg = _design(tmp_path)
    source = tmp_path / "tiny.json"
    model = json.loads(source.read_text())
    source.write_text(json.dumps({**model, "model_type": "mixtral", "num_local_experts": 4,
                                  "num_experts_per_tok": 2}))
    work = cfg["workload"]
    work.update(batch=8, parallelism={"tp": 2, "dp": 2, "ep": 4, "pp": 2, "microbatches": 2})
    cfg["hardware"] = "fabric_sram_mesh"
    result = evaluate_config(cfg, detail=True)
    metrics = result["results"]
    assert result["workload"]["active_ranks"] == 8
    assert metrics["tokens_per_step_system"] == 8
    transfer, = metrics["pipeline"]["transfers"]
    assert transfer["shape"] == (2, 1, 64)
    assert len(transfer["rank_pairs"]) == 4
    assert transfer["logical_bytes_per_step"] == 4 * 2 * 2 * 64 * 2
    for report in result["reports"]:
        dispatch, = [row for row in report["ops"] if row["name"].endswith("ep_dispatch")]
        assert sum(row["wire_bytes"] for row in dispatch["collective_by_link"].values()) == 256
    assert result["constraints"]["forwarding"]
    assert all(stage["relay_reserved_bytes_per_rank"] > 0 for stage in result["constraints"]["stage_constraints"])
    for stage in result["constraints"]["stage_constraints"]:
        for tier in stage["constraints"]["capacity_bytes"].values():
            assert tier["required"] == tier["used"] + tier["reserved_staging"] + tier["reserved_scratch"]
            assert tier.get("reserved_forwarding", 0) <= tier["reserved_scratch"]


def test_shared_port_directions_have_one_service_budget():
    from vlsr.floorplan_network import phase_times

    branch = {"to": "lane", "source_share": 1, "bandwidth_bytes_per_s": 1e9, "latency_ns": 0}
    def edge(a, b, shared):
        port = {**branch, "shared_directions": shared}
        return {"from_rank": a, "to_rank": b, "from_port": "edge", "to_port": "edge", "from_branches": [port],
                "to_branches": [port], "effective_bytes_per_s": 1e9, "latency_ns": 0}

    assert max(phase_times([(edge(0, 1, True), 100), (edge(1, 0, True), 100)])) == pytest.approx(200e-9)
    assert max(phase_times([(edge(0, 1, False), 100), (edge(1, 0, False), 100)])) == pytest.approx(100e-9)


def _op(report, name):
    return next(op for op in report["ops"] if op["name"] == name)


def _wrap(cfg, *, calls=1):
    return {"pools": {"generation": {"hardware": cfg["hardware"]}},
            "stages": [{"name": "generate", "pool": "generation", "workload": cfg["workload"]}],
            "options": cfg["options"],
            "schedule": {"policy": "sequential", "requests": {"decode_tokens": calls}}}


def _relay_design(tmp_path, preset="fabric_hbm", *, target=2, packages=4):
    cfg = _design(tmp_path)
    cfg["hardware"] = {"extends": preset, "system": {"packages": packages,
                       "between": {"topology": "ring", "links_per_chip": 2 if packages > 2 else 1}}}
    wl = cfg["workload"]
    wl["parallelism"].pop("tp")
    wl["pipeline"]["stages"][0]["ranks"] = [0]
    wl["pipeline"]["stages"][1]["ranks"] = [target]
    return cfg


def test_global_minimax_tie_uses_earliest_cuts():
    from vlsr.layer_pipeline import _balance

    assert _balance([1, 1, 1, 2, 3], 4) == (1, 1, 2, 1)


def test_accumulating_gradient_uses_its_precision_and_scatter_reads_once(tmp_path, integration_mapper):
    cfg = _design(tmp_path, training=True, mapper=integration_mapper)
    cfg["workload"]["parallelism"]["microbatches"] = 4
    cfg["workload"]["pipeline"]["schedule"] = "1f1b"
    result = evaluate_config(cfg, detail=True)
    first, later = result["reports"][0], result["accumulating_reports"][0]
    name = "L0.q_proj.bwd_dw"
    accum = _op(later, name + ".accumulate.0")
    assert accum["flops"] == 32 * 64
    assert accum["compute_fmt"] == "fp32"
    assert any(key.startswith("compute:") and value > 0 for key, value in accum["energy_by_component"].items())
    assert sum(_op(later, name)["bytes_by_level"].values()) - sum(_op(first, name)["bytes_by_level"].values()) == 8192
    scatter = "embed.bwd_scatter_add"
    assert _op(first, scatter)["bytes_by_level"] == _op(later, scatter)["bytes_by_level"]


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_combined_parallel_training_synchronizes_real_gradient_buffers(tmp_path):
    cfg = _design(tmp_path, training=True)
    model = tmp_path / "tiny.json"
    model.write_text(json.dumps({**json.loads(model.read_text()), "model_type": "mixtral",
                                 "num_local_experts": 4, "num_experts_per_tok": 2}))
    cfg["hardware"] = "fabric_sram_mesh"
    cfg["workload"].update(batch=8, parallelism={"tp": 2, "dp": 2, "ep": 4, "pp": 2, "microbatches": 2})
    result = evaluate_config(cfg, detail=True)
    assert result["results"]["tokens_per_step_system"] == 64
    first = result["reports"][0]
    read, write = (_op(first, f"grad_sync.dense.{name}") for name in ("read", "write"))
    assert sum(read["bytes_by_level"].values()) == 34304
    assert sum(write["bytes_by_level"].values()) == 34304
    sync = _op(first, "grad_sync.dense")
    assert read["start_s"] < sync["start_s"] < write["start_s"]
    assert sum(op["flops"] for op in first["ops"] if op["name"].startswith("grad_sync.dense.reduce.")) == 34304 / 8
    assert any(name.startswith("memory:") for name in read["energy_by_component"])
    dispatch = _op(first, "L0.moe.ep_dispatch")
    assert sum(cost["wire_bytes"] for cost in dispatch["collective_by_link"].values()) == 2048


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_wafer_cache_owns_both_microbatches_and_reports_stitch_energy(tmp_path):
    cfg = _relay_design(tmp_path, "fabric_wafer_sram", target=1, packages=2)
    result = evaluate_config(cfg, detail=True)
    for report in result["reports"]:
        cache, = (row for row in report["residency"] if row["cls"] == "kv_cache")
        assert sum(cache["region_bytes"]) == 4096
        assert cache["bytes"] == 4096
    constraints = result["constraints"]
    stitches = [row for row in constraints["path_costs"].values() if row["kind"] == "stitch"]
    assert stitches and all(row["rank_ids"] for row in stitches)
    assert sum(row["energy_j"] for row in stitches) == pytest.approx(
        result["results"]["energy_by_component_j"]["link:wafer_stitch"])
    assert any("wafer_stitch" in name for name in constraints["physical_floor"]["resources"])


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.parametrize("board", [1, None])
def test_serving_uses_the_same_completion_boundary_and_feasibility(tmp_path, board, capsys, integration_mapper):
    cfg = _design(tmp_path, mapper=integration_mapper)
    if board:
        cfg["hardware"] = {"extends": cfg["hardware"], "power_limit_w": board}
    standalone = evaluate_config(cfg)
    graph = _wrap(cfg)
    served = evaluate_config(graph)
    for key in ("ttft_s", "tpot_s", "ttft_basis", "first_microbatch_s"):
        assert standalone["latency"][key] == served["latency"][key]
    assert standalone["results"]["feasible"] == served["results"]["feasible"]
    path = tmp_path / "serving.yaml"
    path.write_text(json.dumps(graph))
    assert main(["design", str(path)]) == (2 if board else 0)
    stdout, stderr = capsys.readouterr()
    assert "Pipeline forward" in (stderr if board else stdout)
    if board:
        cap = served["stages"][0]["constraints"]["evaluated_limits"]["package.power_limit_w"]
        assert cap == standalone["constraints"]["evaluated_limits"]["package.power_limit_w"]
        assert cap["limit_w_per_rank"] == board
        assert cap["max_step_average_w_per_rank"] > board
        assert f"({board:g} W/chip) evaluated across" in stderr


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_composed_prefill_decode_transfers_the_complete_layer_cache(tmp_path, integration_mapper):
    cfg = _design(tmp_path, mapper=integration_mapper)
    graph = _wrap(cfg, calls=2)
    graph["pools"]["prompt"] = dict(graph["pools"]["generation"])
    graph["stages"].insert(0, {"name": "prepare", "pool": "prompt",
                               "workload": {**cfg["workload"], "phase": "prefill"}})
    graph["links"] = {"between_pools": {"attachment": "test_board_transport", "lanes": 8, "lane_gbps": 25}}
    graph["transfers"] = [{"from": "prepare", "to": "generate", "tensor": "kv_cache", "link": "between_pools"}]
    result = evaluate_config(graph, detail=True)
    assert result["results"]["feasible"] is True
    assert result["thermal"]["status"] == "assumed package boundary"
    assert result["results"]["tokens_per_s"] > 0
    assert result["results"]["tokens_per_request"] == 8
    transfer, = result["transfers"]
    assert transfer["bytes_per_call"] == 2 * 4 * 8 * 2 * 16 * 2 * 2
    assert transfer["source_copy_s_per_request"] > 0 and transfer["target_copy_s_per_request"] > 0
    assert all("layer_pipeline" in row for row in result["stages"])
    assert result["latency"]["ttft_s"] > result["latency"]["tpot_s"]
    assert "last microbatch" in result["latency"]["ttft_basis"]
    graph["schedule"] = {"policy": "speculative", "draft": "prepare", "verifier": "generate",
                         "lookahead": 2, "acceptance": 0.5}
    with pytest.raises(ValueError, match=r"schedule.policy.*layer pipeline"):
        evaluate_config(graph)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_energy")
def test_incomplete_phy_withholds_slo_but_can_prove_a_miss(tmp_path, integration_mapper):
    cfg = _design(tmp_path, mapper=integration_mapper)
    cfg["hardware"] = {"extends": cfg["hardware"], "system": {"between": {"attachment": "test_board_transport", "lane_gbps": 60}}}
    cfg["slo"] = {"ttft_s": 1e-3}
    graph = _wrap(cfg)
    graph["schedule"]["slo"] = cfg["slo"]
    standalone, served = evaluate_config(cfg), evaluate_config(graph)
    # Each stage package is solved; layer, transfer and idle heat is not solved jointly, so the rate
    # publishes under the assumed package boundary.
    for point, scope in ((standalone, "Layer, transfer and idle heat are not solved jointly."),
                         (served, "Co-resident, repeated, transfer and idle heat loads are not solved jointly.")):
        thermal = check_assumed_boundary(point.get("thermal") or point["constraints"]["thermal"], scope)
        assert thermal["min_stage_margin_c"] > 0
        assert point["results"]["feasible"] is True
        assert point["results"]["metrics_scope"] == "assumed package boundary"
        assert point["results"]["tokens_per_s"] == pytest.approx(
            standalone["results"]["tokens_per_step_system"] / standalone["results"]["step_time_s"], rel=1e-12)
        # The incomplete PHY timing cannot certify a pass.
        assert point["latency"]["timing_status"] == "incomplete"
        assert point["latency"]["slo_tokens_per_s"] is None
        assert point["latency"]["slo_eligible"] is None
    cfg["slo"]["ttft_s"] = 1e-9
    for point in (evaluate_config(cfg), evaluate_config(graph)):
        # Missing PHY terms only add time, so the modeled TTFT already above the target proves a miss.
        assert point["latency"]["ttft_s"] > cfg["slo"]["ttft_s"]
        assert point["latency"]["slo_tokens_per_s"] == 0
        assert point["latency"]["slo_eligible"] is False


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_implicit_mesh_pipeline_matches_explicit_schedule_and_slo(tmp_path):
    cfg = _design(tmp_path)
    cfg["hardware"] = "fabric_sram_mesh"
    cfg["workload"]["parallelism"] = {"tp": 1, "pp": 2}
    cfg["slo"] = {"ttft_s": 1e-3, "tpot_s": 1e-3}
    observations = []
    for workload in (cfg["workload"], {k: v for k, v in cfg["workload"].items() if k != "pipeline"}):
        arm = {**cfg, "workload": workload}
        graph = _wrap(arm)
        graph["schedule"]["slo"] = cfg["slo"]
        standalone = evaluate_config(arm, detail=True)
        served = evaluate_config(graph, detail=True)
        pipeline = standalone["results"]["pipeline"]
        serving_pipeline = served["stages"][0]["layer_pipeline"]
        assert pipeline["timeline"] and pipeline["transfers"]
        assert pipeline["timeline"] == serving_pipeline["timeline"]
        assert pipeline["transfers"] == serving_pipeline["transfers"]
        constraints = standalone["constraints"]
        path = constraints["bandwidth_paths"]["sram"]
        for stage in constraints["stage_constraints"]:
            assert stage["constraints"]["bandwidth_paths"]["sram"] == path
        candidates = {"supply": path["supplied_bytes_per_s"], "logic_intake": path["logic_intake_bytes_per_s"],
                      **path["other_limits_bytes_per_s"]}
        assert path["effective_bytes_per_s"] == candidates[path["binding"]] == min(candidates.values())
        for point in (standalone, served):
            assert point["results"]["feasible"] is True
            assert point["results"]["tokens_per_s"] > 0
            latency = point["latency"]
            assert latency["timing_status"] == "complete"
            eligible = all(latency[key] <= limit for key, limit in cfg["slo"].items())
            assert latency["slo_eligible"] is eligible
            assert latency["slo_tokens_per_s"] == pytest.approx(point["results"]["tokens_per_s"] if eligible else 0)
        assert standalone["latency"]["slo_eligible"] is served["latency"]["slo_eligible"]
        observations.append((standalone["results"]["step_time_s"], served["latency"]["ttft_s"]))
    assert observations[0] == pytest.approx(observations[1])


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_ring_can_power_a_forwarding_only_rank(tmp_path):
    cfg = _relay_design(tmp_path)
    cfg["workload"]["pipeline"]["relay_ranks"] = [1]
    result = evaluate_config(cfg)
    constraints = result["constraints"]
    relay, = constraints["relay_ranks"]
    assert relay["rank"] == 1
    assert relay["reserved_bytes"] == 256
    assert relay["idle_w"] > 0
    assert result["workload"]["active_ranks"] == 3
    assert [(row["from_rank"], row["to_rank"], row["wire_bytes"])
            for row in constraints["path_costs"].values()] == [(0, 1, 512), (1, 2, 512)]
    assert constraints["forwarding"]["rank_1"]["forwarded_bytes_per_step"] == 512
    cfg["workload"]["pipeline"]["relay_ranks"] = []
    with pytest.raises(ValueError, match=r"workload.pipeline.relay_ranks.*no installed route"):
        evaluate_config(cfg)


@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_switch_capacity_floor_energy_and_public_ledger(tmp_path, capsys):
    cfg = _design(tmp_path)
    switch = {"bandwidth_bytes_per_s": 1e9, "latency_ns": 10, "energy_pj_per_bit": 10, "buffer_bytes": 256}
    switch["source"] = dict.fromkeys(switch, "Explicit synthetic switch fixture")
    cfg["hardware"] = {"extends": cfg["hardware"], "system": {"between": {
        "topology": "switch", "switch_forwarding": switch}}}
    path = tmp_path / "switch.yaml"
    output = tmp_path / "switch.json"
    path.write_text(json.dumps(cfg))
    assert main(["design", str(path), "--json-out", str(output)]) == 0
    assert "switch forwarding" in capsys.readouterr().out
    result = json.loads(output.read_text())
    c = result["constraints"]
    assert len(c["forwarding"]) == 2
    for name, row in c["forwarding"].items():
        assert row["forwarded_bytes_per_step"] == 512
        assert row["energy_j"] == pytest.approx(512 * 8 * 10e-12)
        assert row["service_seconds"] == pytest.approx(512e-9 + 20e-9)
        assert c["physical_floor"]["resources"][f"forwarding:{name}:send"]["seconds"] == pytest.approx(512e-9)
    assert sum(row["energy_j"] for row in (*c["path_costs"].values(), *c["forwarding"].values())) == pytest.approx(
        result["results"]["energy_by_component_j"]["interconnect"])
    switch["buffer_bytes"] -= 1
    with pytest.raises(ValueError, match=r"switch_forwarding.buffer_bytes.*256 B"):
        evaluate_config(cfg)


@pytest.mark.usefixtures("characterized_test_fabric")
def test_step_limit_uses_pipeline_idle_before_pacing(tmp_path, integration_mapper):
    cfg = _design(tmp_path, mapper=integration_mapper)
    nominal = evaluate_config(cfg, detail=True)
    rank_peak = max(p["board_power_upper_w"] for p in nominal["constraints"]["rank_power"].values())
    stage_peak = max(r["power_w"] for r in nominal["reports"])
    assert stage_peak > rank_peak
    cfg["hardware"] = {"extends": cfg["hardware"], "power_limit_w": (rank_peak + stage_peak) / 2}
    capped = evaluate_config(cfg)
    assert capped["results"]["step_time_s"] == nominal["results"]["step_time_s"]
    receipt = capped["constraints"]["evaluated_limits"]["package.power_limit_w"]
    assert receipt["evaluated_ranks"] == len(capped["constraints"]["rank_power"])
    assert receipt["max_step_average_w_per_rank"] == pytest.approx(rank_peak)
    assert receipt["scope"] == "step" and receipt["limit_w_per_rank"] == cfg["hardware"]["power_limit_w"]
    assert capped["constraints"]["clock_limited_by"] == nominal["constraints"]["clock_limited_by"]


def test_receiver_occupancy_delays_the_next_boundary_deposit():
    left = Block((Visit(2, (0,)), Visit(1, (0, 1), True, 1)))
    right = Block((Visit(5, (1,)),))
    result = schedule_pipeline("forward", [lambda *_: left, lambda *_: right], 3, trace=True)
    assert result["microbatch_completion_s"] == [8, 14, 20]
    send = [row for row in result["timeline"] if row["receiver"] == 1]
    assert [row["start_s"] for row in send] == [2, 8, 14]


def test_live_activation_capacity_follows_the_product_training_order(tmp_path, integration_mapper):
    cfg = _design(tmp_path, training=True, mapper=integration_mapper)
    cfg["workload"]["parallelism"]["microbatches"] = 4
    points = {}
    for policy in ("gpipe", "1f1b"):
        cfg["workload"]["pipeline"]["schedule"] = policy
        points[policy] = evaluate_config(cfg, detail=True)
    for index, (gpipe, one) in enumerate(zip(points["gpipe"]["reports"], points["1f1b"]["reports"])):
        name = f"L{index}.block_in"
        a = next(row for row in gpipe["residency"] if row["tensor"] == name)
        b = next(row for row in one["residency"] if row["tensor"] == name)
        size = 8 * 64 * 2
        assert a["bytes"] == 4 * size
        assert b["bytes"] == (2 if index == 0 else 1) * size


def check_training_sram_admission(tmp_path, capsys, mapper):
    cfg = _design(tmp_path, training=True)
    cfg["workload"]["parallelism"]["microbatches"] = 4
    sram = {"name": "sram", "size": "64KiB", "regions": 1, "active_banks_per_region": 1}
    cfg["hardware"] = {"extends": cfg["hardware"], "tiers": [sram]}
    cfg["placement"] = [{"class": "activation", "level": "sram"}]
    cfg["options"] = {"mapper": mapper, "mapper_options": {"coverage": "contractions"}}
    design = tmp_path / "design.json"
    output = tmp_path / "result.json"

    def run():
        design.write_text(json.dumps(cfg))
        return main(["design", str(design), "--json-out", str(output)])

    def required_sram():
        stages = json.loads(output.read_text())["constraints"]["stage_constraints"]
        return [stage["constraints"]["capacity_bytes"]["sram"]["required"] for stage in stages]

    assert run() == 0
    gpipe_bytes = required_sram()
    assert 60 * 1024 < max(gpipe_bytes) <= 64 * 1024
    capsys.readouterr()
    output.unlink()

    sram["size"] = "60KiB"
    assert run() == 2
    error = capsys.readouterr().err
    assert "workload.pipeline.stages[" in error
    assert "is pinned to 'sram' with only" in error
    assert not output.exists()

    cfg["workload"]["pipeline"]["schedule"] = "1f1b"
    assert run() == 0
    interleaved_bytes = required_sram()
    assert all(0 < less < more for less, more in zip(interleaved_bytes, gpipe_bytes, strict=True))


def test_training_schedule_changes_sram_admission_at_macro_boundary(tmp_path, capsys):
    check_training_sram_admission(tmp_path, capsys, "analytic")


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_link_length_perturbation_charges_each_wave_once(tmp_path):
    cfg = _design(tmp_path)
    cfg["hardware"] = {"extends": cfg["hardware"], "system": {"between": {"length_mm": 100}}}
    first = evaluate_config(cfg)
    cfg["hardware"]["system"]["between"]["length_mm"] = 200
    second = evaluate_config(cfg)
    active = [row for name, row in first["constraints"]["path_costs"].items() if name.startswith("pipeline_send")]
    assert [row["wire_bytes"] for row in active] == [512, 512]
    assert second["results"]["step_time_s"] - first["results"]["step_time_s"] == pytest.approx(2 * 100 / (299.792458 / 2) * 1e-9, abs=1e-18)


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_pipeline_transport_accepts_the_same_installed_rates_in_both_hardware_forms(tmp_path):
    from dataclasses import asdict
    from vlsr.design import _hardware_config
    from vlsr.run import load_hw

    cfg = _relay_design(tmp_path, "fabric_sram_mesh", target=1, packages=2)
    physical = evaluate_config(cfg)
    hardware = load_hw(_hardware_config(cfg, tmp_path))
    declared = {key: value for key, value in asdict(hardware).items()
                if key in {"name", "tech", "compute", "memory", "links", "package", "system", "fusion"}}
    declared["meta"] = {"residency": hardware.meta.get("residency", {})}
    cfg["hardware"] = declared
    replay = evaluate_config(cfg)
    assert replay["results"]["pipeline"]["transfers"] == physical["results"]["pipeline"]["transfers"]
    assert replay["constraints"]["path_costs"] == physical["constraints"]["path_costs"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.parametrize("transport_on_die", [True, False])
def test_pipeline_die_power_follows_local_and_routed_clock_hosts(tmp_path, monkeypatch, transport_on_die):
    from dataclasses import replace

    from vlsr import design
    from vlsr.thermal_characterization import internal_energy_sweep, internal_ratio

    config = _relay_design(tmp_path, "fabric_sram_mesh", target=1, packages=2)
    config["hardware"]["system"]["between"]["transfer_clock_ghz"] = 0.4
    # Per-word crossing energy is the subject; the pipelined FIFO prices enabled power instead.
    # Moving both compute units away from the SRAM clock fits on the stock die.
    # A 744 mm² outline leaves room for the compute and SRAM blocks and less
    # room than the handoffs require. Keep the outline fixed to check sizing
    # independently of the reported handoff area.
    separate = deepcopy(config)
    separate["hardware"]["clock_domains"] = {"crossing": "four_phase_handshake",
                                             "domains": {"core": {"members": ["compute:mxu", "compute:vpu"]}}}
    inspected = design.inspect_config(separate)
    logic, = (die for die in inspected["fabric"]["dies"] if die["role"] == "logic")
    budget = logic["placement_budget"]
    handoff_area = sum(row["area_mm2"] for row in inspected["clock_domains"]["crossings"] if row["on_logic_die"])
    assert handoff_area > 0
    assert budget["clock_handoffs_mm2"] == pytest.approx(handoff_area)
    assert budget["die_used_mm2"] <= logic["area_mm2"]
    smaller_area = 744.0
    remaining = smaller_area - (budget["die_used_mm2"] - handoff_area)
    assert 0 < remaining < handoff_area
    separate["hardware"]["dies"] = [{"name": logic["name"], "area_mm2": smaller_area}]
    with pytest.raises(ValueError, match="hardware.clock_domains: clock handoffs need") as refused:
        evaluate_config(separate, detail=True)
    assert (f"need {handoff_area:g} mm² on {logic['name']}, which has {remaining:g} mm² left"
            in str(refused.value))
    # Keep the SRAM ports on the matrix clock for the power comparison.
    config["hardware"]["clock_domains"] = {"crossing": "four_phase_handshake",
                                           "domains": {"core": {"members": ["compute:mxu", "memory:local", "controller:local",
                                                                            "memory:sram", "controller:sram"]},
                                                       "vector": {"members": ["compute:vpu"]}}}
    if not transport_on_die:
        load = design._load_design_hardware

        def with_external_transport(*args, **kwargs):
            hw = load(*args, **kwargs)
            bridges = hw.meta["_clock_bridges"]
            for pair in bridges:
                if "link:fabric_between" in pair:
                    bridges[pair] = replace(bridges[pair], host="external", on_logic_die=False)
            return hw

        monkeypatch.setattr(design, "_load_design_hardware", with_external_transport)
    installed = design._load_design_hardware(design._hardware_config(config, tmp_path))
    result = evaluate_config(config, detail=True)
    constraints = result["constraints"]
    elapsed = result["results"]["step_time_s"]
    def routed(key):
        return key.startswith("clock crossing ") and "link:fabric_between" in key

    # Each of the two ranks transfers the same number of words, one sending and one receiving.
    routed_work_per_rank = sum(joules for stage in constraints["stage_constraints"]
                               for key, joules in stage["energy_by_component_j"].items() if routed(key)) / 2
    assert routed_work_per_rank > 0
    _, curve = internal_energy_sweep()
    for stage in constraints["stage_constraints"]:
        rank, = stage["rank_ids"]
        power = constraints["rank_power"][rank]
        components = stage["energy_by_component_j"]
        thermal = stage["constraints"]["thermal"]
        ratios = thermal["logic_energy"]["compute_clock_internal_energy_ratio"]
        temperatures = thermal["component_service_feedback"]["used_temperature_c"]
        factor = thermal.get("operating_clock_factor", 1.0)
        for unit, watts in installed.meta["compute_powered_idle_w"].items():
            assert watts > 0
            internal = installed.meta["compute_powered_idle_internal_fraction"][unit]
            temperature = temperatures[f"idle:{unit}"] if f"idle:{unit}" in temperatures else temperatures[f"logic:{unit}"]
            ratio = internal_ratio(curve, temperature)
            assert ratios[unit] == ratio
            repriced = watts * (1 + internal * (ratio - 1))
            assert components[f"static:clock:{unit}"] == pytest.approx(repriced * factor * elapsed)
        crossings = stage["constraints"]["clock_domains"]["crossings"]
        # Command crossings report their traffic-qualified component, e.g. "clock crossing a ↔ b (control)".
        local = sum(components.get(row.get("component", "clock crossing " + " ↔ ".join(row["endpoints"])), 0)
                    for row in crossings if all(not port.startswith("link:fabric_between") for port in row["endpoints"]))
        assert local > 0
        local_j = sum(joules for key, joules in components.items()
                      if not key.startswith(("static", "interconnect")) and not routed(key))
        expected_board = stage["static_w_per_rank"] + (local_j + power["network_energy_upper_j"]) / elapsed
        expected_die = expected_board if transport_on_die else expected_board - routed_work_per_rank / elapsed
        assert power["board_power_upper_w"] == pytest.approx(expected_board, rel=1e-10)
        assert power["die_power_upper_w"] == pytest.approx(expected_die, rel=1e-10)


def test_pipeline_consumes_the_common_scoped_link_assertion(tmp_path, capsys, integration_mapper):
    cfg = _design(tmp_path, mapper=integration_mapper)
    # The synthetic board transport supplies the 1000 ns endpoint budget the derived latency below uses.
    cfg["hardware"] = {"extends": cfg["hardware"], "system": {"between": {
        "attachment": "test_board_transport", "length_mm": 100}}}
    design = tmp_path / "design.json"
    output = tmp_path / "result.json"

    def run():
        design.write_text(json.dumps(cfg))
        assert main(["design", str(design), "--json-out", str(output)]) == 0
        return json.loads(output.read_text())

    baseline = run()
    field = "links.fabric_between.latency_ns"
    scope = "links.fabric_between"
    source = "Synthetic link latency probe"
    derived_ns = 1_000 + 100 / (299.792458 / 2)  # The board endpoints and 100 mm of flight.
    latency_ns = derived_ns + 26
    cfg["asserted"] = {field: {"value": latency_ns, "source": source, "scope": scope}}
    changed = run()

    paths = baseline["constraints"]["path_costs"]
    changed_paths = changed["constraints"]["path_costs"]
    assert paths.keys() == changed_paths.keys()
    boundary_paths = [name for name in paths if name.startswith("pipeline_send")]
    assert len(boundary_paths) == 2
    for name in paths:
        if name in boundary_paths:
            assert paths[name]["latency_ns"] == pytest.approx(derived_ns)
            assert changed_paths[name]["latency_ns"] == pytest.approx(latency_ns)
            assert changed_paths[name]["wire_bytes"] == paths[name]["wire_bytes"] == 512
        else:
            assert changed_paths[name] == paths[name]
    receipt = changed["constraints"]["asserted"][field]
    assert receipt["scope"] == scope
    assert receipt["source"] == source
    assert receipt["classification"] == "asserted (user)"
    assert receipt["value"] == pytest.approx(latency_ns)
    assert receipt["derived_value"] == pytest.approx(derived_ns)
    assert changed["results"]["step_time_s"] - baseline["results"]["step_time_s"] == pytest.approx(52e-9)
    assert changed["results"]["asserted"][field] == receipt
    assert f"[asserted (user)] {source} | scope {scope}" in capsys.readouterr().out
