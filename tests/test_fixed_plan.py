"""Fixed-work interventions go through the same evaluator and graph schedule."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import yaml

from model_fixtures import COMPACT_DECODER, compact_decode, compact_expert_decode, compact_prefill, long_prefill
from noblewoods.design import evaluate_config
from noblewoods.evaluate import set_path
from noblewoods.fixed_plan import capture_plan, capture_product
from noblewoods.mappers import CapacityError
from test_evaluate_helpers import gemm, toy_hw, wl_of


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples/design").glob("*.yaml")) + sorted((ROOT / "examples/serving").glob("*.yaml"))
LARGE_REPLAYS = {
    path for path in EXAMPLES
    if path.stem in {"hbm_mapping_decode", "layer_pipeline_decode", "mixed_traffic", "mixtral_experts",
                     "prefill_decode", "request_distribution"}
    or long_prefill(path)
}


def test_explicit_call_plan_survives_unretained_product_capture():
    hw = toy_hw()
    workload = wl_of([gemm("projection", 8, 4, 4)])
    (report, local), product = capture_product(capture_plan, hw, workload, mapper="analytic",
                                               observe=True, retain_if=lambda _: False)
    assert not product.evaluations
    assert [entry[2] for entry in product.observations] == [report]
    assert local.replay(hw).to_dict() == report.to_dict()


@pytest.mark.parametrize("config", [
    path for path in EXAMPLES if path not in LARGE_REPLAYS
], ids=lambda p: p.stem)
def test_reference_replay_is_bit_identical(config):
    base, plan = capture_product(evaluate_config, config, detail=True)
    assert json.dumps(base) == json.dumps(plan.replay())
    if config.stem == "speculative":
        assert len(plan.evaluations) == 3


@pytest.mark.parametrize("reference", sorted(LARGE_REPLAYS), ids=lambda p: p.stem)
def test_compact_reference_replay_is_bit_identical(reference, tmp_path):
    if reference.stem == "mixtral_experts":
        config = compact_expert_decode(reference, tmp_path)
    elif long_prefill(reference):
        config = compact_prefill(reference)
    elif reference.parent.name == "serving":
        config = yaml.safe_load(reference.read_text())
        for stage in config["stages"]:
            workload = stage["workload"]
            workload["model"] = str(COMPACT_DECODER)
            if reference.stem == "prefill_decode":
                workload["context"] = 32
                workload.pop("revision", None)
    else:
        config = compact_decode(reference)

    if reference.stem != "hbm_mapping_decode":
        config.setdefault("options", {})["mapper"] = "analytic"
    base, plan = capture_product(evaluate_config, config, detail=True)
    assert base["results"]["feasible"]
    assert json.dumps(base) == json.dumps(plan.replay())


def test_routed_stage_replay_is_bit_identical(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 96, "intermediate_size": 192,
        "num_hidden_layers": 4, "num_attention_heads": 6, "num_key_value_heads": 3,
        "vocab_size": 96, "max_position_embeddings": 128, "tie_word_embeddings": True,
    }))
    config = {"hardware": "fabric_sram_mesh", "workload": {
        "model": str(model), "phase": "decode", "batch": 1, "context": 32,
        "precision": {"weights": "int4"}, "parallelism": {"tp": 3, "pp": 4},
    }}
    base, plan = capture_product(evaluate_config, config, detail=True)
    assert len(plan.evaluations) == 4
    assert json.dumps(base) == json.dumps(plan.replay())
    from noblewoods.marginal import _pricer, metrics, walk
    from noblewoods.marginal_resources import hardware_resources

    link = next(resource for resource in hardware_resources(None, plan.hardware[None])
                if resource.kind == "collective_link")
    pricer = _pricer(plan, link, "fixed_clock")
    response = walk(pricer, metrics(base), link, "fixed_clock", -1)["objectives"]["throughput"]
    rate = link.value * 1.000001
    measured = (pricer(link.value / rate, None)["throughput"].seconds -
                base["results"]["step_time_s"]) / (rate - link.value)
    assert "d_seconds_d_unit" in response, response
    assert response["d_seconds_d_unit"] == pytest.approx(measured, rel=1e-5, abs=1e-14)
    assert measured < 0


def test_replay_refuses_spilling_captured_tensors(monkeypatch):
    hw = toy_hw()
    op = gemm("projection", 8, 4, 4)
    wl = wl_of([op])
    base, plan = capture_plan(hw, wl, mapper="analytic")
    assert base.levels[0].used_bytes > 0

    def no_search(*_args, **_kwargs):
        raise AssertionError("replay invoked search")

    monkeypatch.setattr("noblewoods.evaluate.plan_residency", no_search)
    monkeypatch.setattr("noblewoods.mappers.builtin.AnalyticMapper.map", no_search)
    assert plan.replay().to_dict() == base.to_dict()
    smaller = set_path(hw, f"memory.{hw.memory[0].name}.capacity_bytes", 1)
    with pytest.raises(CapacityError, match="capacity_bytes: fixed plan requires"):
        plan.replay(smaller)


def test_analytic_intake_reprices_cached_work():
    hw = toy_hw()
    op = gemm("projection", 8, 4, 4)
    wl = wl_of([op, replace(op, name="another projection")])
    _, plan = capture_plan(hw, wl, mapper="analytic", include_latency=False)
    slowed = set_path(hw, f"compute.{hw.compute[0].name}.operand_ingress_bytes_per_s", 1000)
    result = plan.replay(slowed, view="fixed_clock")
    assert [row.time_s for row in result.ops] == pytest.approx([0.096, 0.096])


def test_timed_dram_service_reprices_drain_without_changing_pin_supply():
    from noblewoods.fixed_plan import with_dram_service_rate
    from noblewoods.presets import load_preset

    hw = load_preset("fabric_hbm")
    op = gemm("projection", 8, 4, 4)
    base, plan = capture_plan(hw, wl_of([op]), mapper="analytic",
                              pin={access.tensor.name: "hbm" for access in op.accesses}, floor_boundary={})
    relaxed = plan.replay(with_dram_service_rate(hw, "hbm", 0.001), view="fixed_clock")
    first, second = base.ops[0], relaxed.ops[0]
    assert second.terms_s["memory:hbm"] == pytest.approx(1000 * first.terms_s["memory:hbm"])
    assert second.terms_s["link:hbm_attachment"] == first.terms_s["link:hbm_attachment"]
    assert second.time_s > first.time_s
    assert second.memory_completion["paths"][0]["last_beat_s"] > (
        first.memory_completion["paths"][0]["last_beat_s"])
    assert relaxed.physical_floor == base.physical_floor
    assert relaxed.levels[0].reserved_scratch_bytes == base.levels[0].reserved_scratch_bytes


def test_fixed_plan_checks_installed_controller_read_windows():
    from noblewoods.presets import load_preset

    hw = load_preset("fabric_hbm")
    _, plan = capture_plan(hw, wl_of([gemm("projection", 8, 4, 4)]), mapper="analytic")
    link = hw.links["logic_controller_to_bank"]
    slower = replace(hw, links={**hw.links, link.name: replace(link, lane_rate_gbps=link.lane_rate_gbps / 1000)})
    with pytest.raises(CapacityError, match="installed controller read windows need"):
        plan.replay(slower)
