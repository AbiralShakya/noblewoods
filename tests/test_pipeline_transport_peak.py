"""Peak routed endpoint power that a pipeline stage's supplied-die grid carries for other stages' routes."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from noblewoods import pipeline_design
from noblewoods.backends import hotspot
from noblewoods.design import evaluate_config
from noblewoods.power_delivery import JOINT_TRANSPORT_GAP
from noblewoods.thermal import PackageThermal

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "design" / "power_delivery.yaml"
SEND = "pipeline_send:rank_0>rank_1"


@pytest.fixture
def pipeline_grid_config(monkeypatch, tmp_path):
    monkeypatch.setattr(hotspot, "available", lambda: True)

    # Monotone thermal-resistance fixture: the real placement, leakage and grid ledgers with a simple conduction solve.
    def solve(model, watts, *, stack_override=None):
        stack, blocks, _ = model.geometry
        temperatures = {name: 55 + watts[name] * 0.05 for name in blocks}
        model.grid_evaluations += 1
        return {"grid": [stack.grid_rows, stack.grid_cols], "margin_c": 20,
                "tj_c": {"logic": max(temperatures.values())}, "limiting": "logic", "ambient_c": 25,
                "block_temperature_c": temperatures, "block_assignments": blocks, "power_on_stack_w": watts}

    monkeypatch.setattr(PackageThermal, "solve", solve)
    model = tmp_path / "tiny.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 64,
        "max_position_embeddings": 128, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    }))
    config = yaml.safe_load(EXAMPLE.read_text())
    for tier in config["hardware"]["tiers"]:
        tier.pop("classes", None)
    config["hardware"]["system"].update(packages=2, between={
        "attachment": "test_board_transport", "host": "logic", "lanes": 8, "lane_gbps": 45,
        "links_per_chip": 2, "topology": "ring", "source": "Test input: two packages on a board ring.",
    })
    config["hardware"]["asserted"] = {"links.fabric_between.leakage_w_per_lane": {
        "value": 0.01, "source": "Test input: synthetic board endpoint standby.", "scope": "links.fabric_between",
    }}
    config["placement"] = []
    config["workload"] = {
        "model": str(model), "phase": "decode", "batch": 4, "context": 8,
        "precision": {"compute": "bf16", "activations": "bf16", "weights": "bf16"},
        "parallelism": {"pp": 2, "tp": 1, "microbatches": 2},
        "pipeline": {"schedule": "forward", "stages": [{"name": "input", "layers": 1}, {"name": "output", "layers": 1}]},
    }
    return config


def _delivery(result, stage):
    return result["constraints"]["stage_constraints"][stage]["constraints"]["thermal"]["power_delivery"]


def _assert_unchecked(result):
    # Without a joint bound the grid loss stays unknown: no step energy and no checked board power.
    constraints = result["constraints"]
    assert constraints["energy_j_system"] is None and result["results"]["system_energy_j"] is None
    cap = constraints["unchecked_constraints"]["pipeline"]["board_power_constraint"]
    assert cap["missing"] and cap["status"] == "unchecked"
    assert "package.power_limit_w" not in constraints.get("evaluated_limits", {})
    metrics = result["results"]
    assert metrics["feasible"] is constraints["feasible"] is None
    assert metrics["feasibility_status"] == "unverified"
    assert metrics["tokens_per_s"] is metrics["tokens_per_j"] is None
    assert result["latency"]["slo_eligible"] is None
    for stage in constraints["stage_constraints"]:
        assert stage["constraints"]["thermal"]["power_delivery"]["status"] == "unqualified"


def test_stage_grid_carries_the_peak_power_of_routes_it_does_not_place(pipeline_grid_config):
    result = evaluate_config(deepcopy(pipeline_grid_config))
    constraints = result["constraints"]
    assert result["results"]["feasible"] is True
    assert not any(JOINT_TRANSPORT_GAP in path for paths in constraints.get("metric_coverage", {}).values()
                   for path in paths)
    send = constraints["path_costs"][SEND]
    assert send["stage"] == 0 and (send["from_rank"], send["to_rank"]) == (0, 1)
    # Stage 0 places its own send; stage 1 terminates it and carries the send's power while it moves.
    record, = constraints["grid_transport_bounds"]
    assert record["stage"] == 1
    assert record["classification"] == "upper bound"
    burst_w = send["energy_j"] / send["seconds"]
    assert record["routed_endpoint_w"] == pytest.approx(burst_w, rel=1e-9)
    assert record["w_per_rank"] == pytest.approx(burst_w, rel=1e-9)
    # Spreading the same energy over the stage's busy time would understate the burst.
    busy = constraints["stage_constraints"][1]["stage_busy_s"]
    assert record["routed_endpoint_w"] > 10 * send["energy_j"] / busy
    thermal = constraints["stage_constraints"][1]["constraints"]["thermal"]
    assert thermal["grid_transport_bound"] == {key: value for key, value in record.items() if key != "stage"}
    assert "grid_transport_bound" not in constraints["stage_constraints"][0]["constraints"]["thermal"]
    assert any("largest power any route charged by another stage" in line for line in result["assumptions"])


def test_peak_route_power_raises_the_receiving_stage_grid_loss_and_drop(pipeline_grid_config):
    base = evaluate_config(deepcopy(pipeline_grid_config))
    hot_config = deepcopy(pipeline_grid_config)
    hot_config["hardware"]["asserted"]["links.fabric_between.energy_pj_per_bit"] = {
        "value": 300, "source": "Test input: a power-hungry board endpoint.", "scope": "links.fabric_between"}
    hot = evaluate_config(hot_config)
    (low,), (high,) = base["constraints"]["grid_transport_bounds"], hot["constraints"]["grid_transport_bounds"]
    send = hot["constraints"]["path_costs"][SEND]
    assert high["routed_endpoint_w"] == pytest.approx(send["energy_j"] / send["seconds"], rel=1e-9)
    added_w = high["routed_endpoint_w"] - low["routed_endpoint_w"]
    assert added_w > 0.5
    before, after = _delivery(base, 1), _delivery(hot, 1)
    # The bound is load on every rank of the supplied die: the drop rises by its current through the grid.
    assert after["dc_drop_check_v"] - before["dc_drop_check_v"] == pytest.approx(
        after["peak_drop_ohm"] * added_w / after["vdd_v"], rel=1e-2)
    assert after["active_grid_loss_w_per_rank"] > before["active_grid_loss_w_per_rank"]
    # The sending stage places its own send, so its drop is not raised by the bound.
    assert _delivery(hot, 0)["dc_drop_check_v"] == pytest.approx(_delivery(base, 0)["dc_drop_check_v"], rel=1e-6)


def test_insufficient_second_pass_bound_keeps_the_joint_transport_gap(pipeline_grid_config, monkeypatch):
    computed = pipeline_design._transport_bounds
    calls = []

    def understated(*args):
        bounds = computed(*args)
        calls.append(bounds)
        # Each pipeline evaluation's first pass charges half the bound; its second-pass check must catch it.
        return {stage: watts / 2 for stage, watts in bounds.items()} if len(calls) % 2 else bounds

    monkeypatch.setattr(pipeline_design, "_transport_bounds", understated)
    result = evaluate_config(deepcopy(pipeline_grid_config))
    assert calls and len(calls) % 2 == 0 and all(bounds[1] > 0 for bounds in calls)
    constraints = result["constraints"]
    assert "grid_transport_bounds" not in constraints
    assert any(JOINT_TRANSPORT_GAP in path for path in constraints["metric_coverage"]["step_energy"])
    _assert_unchecked(result)
    assert not any("largest power any route charged by another stage" in line for line in result["assumptions"])
    assert "joint endpoint load" in _delivery(result, 1)["reason"]


def test_unknown_route_energy_keeps_the_joint_transport_gap(pipeline_grid_config, monkeypatch):
    monkeypatch.setattr(pipeline_design, "_route_peak_w", lambda network, route: None)
    result = evaluate_config(deepcopy(pipeline_grid_config))
    constraints = result["constraints"]
    assert "grid_transport_bounds" not in constraints
    assert any(JOINT_TRANSPORT_GAP in path for path in constraints["metric_coverage"]["step_energy"])
    _assert_unchecked(result)
