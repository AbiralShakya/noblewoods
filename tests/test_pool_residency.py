from dataclasses import replace

import pytest

from noblewoods.design import _constraints
from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers import CapacityError
from noblewoods.pool_residency import plan_pool_residence
from test_evaluate_helpers import toy_hw, wl_of


def call(*tensors, retained=()):
    return wl_of([Op("consume", "vector", "decode", 1, "bf16",
                     tuple(Access(t, read_bytes=t.bytes) for t in tensors), vector_ops={"add": 1})],
                 retained_activations=list(retained))


def test_shared_residence_prices_real_spill_and_retains_boundary_outputs():
    hw = toy_hw()
    hw = replace(hw, memory=[replace(hw.memory[0], capacity_bytes=128), hw.memory[1]])
    weight = Tensor("model", "weight", 80, "bf16")
    exported = Tensor("result", "activation", 16, "bf16")
    cache = Tensor("history", "kv_cache", 16, "bf16")
    temp = Tensor("workspace", "activation", 32, "bf16")

    owner = call(weight, exported, cache, retained=[exported.name])
    early = call(weight, exported, replace(cache, bytes=8), retained=[exported.name])
    consumer = call(temp)
    rules = [{"class": "weight", "level": "sram"}]
    plan = plan_pool_residence(hw, {"first": (owner, rules), "second": (consumer, [])}, {})
    first = plan.options("first", early, rules, {})
    second = plan.options("second", consumer, [], {})
    assert first["_pool_reserved_bytes"]["sram"] == 8
    assert second["_pool_reserved_bytes"]["sram"] == 112
    report = evaluate(hw, consumer, **second)
    assert report.residency[0].level == "dram"
    assert _constraints(report)["capacity_bytes"]["sram"]["pool_required"] == 112
    assert _constraints(report)["capacity_bytes"]["dram"]["pool_required"] == 32
    assert report.system_energy_j > evaluate(hw, consumer).system_energy_j


def test_binding_stage_workspace_precedes_flexible_peer_data():
    hw = toy_hw()
    hw = replace(hw, memory=[replace(hw.memory[0], capacity_bytes=96), hw.memory[1]])
    param = Tensor("array", "weight", 80, "bf16")
    temp = Tensor("work", "activation", 48, "bf16")
    rules = [{"tensor": "work", "level": "sram"}]
    stages = {"upstream": (call(param), []), "downstream": (call(temp), rules)}
    plan = plan_pool_residence(hw, stages, {})
    assert plan.homes["upstream"]["array"].level == "dram"
    # The same necessity can come from tier class eligibility without a pin.
    policy = {"allowed_classes": {"dram": ["weight"]}}
    assert plan_pool_residence(hw, {**stages, "downstream": (call(temp), [])}, policy).homes["upstream"]["array"].level == "dram"
    with pytest.raises(CapacityError):
        plan_pool_residence(hw, {**stages, "upstream": (call(param), [{"tensor": "array", "level": "sram"}])}, {})


def test_speculative_outputs_keep_their_source_placement_rules_and_pins():
    from noblewoods.evaluate import plan_residency
    from noblewoods.pipeline import _proposal_outputs, compose_pipeline
    from noblewoods.placement import prepare_placement

    logits = Tensor("buf.logits", "activation", 32, "fp32")
    token = Tensor("buf.sampled_token", "activation", 4, "int32")
    wl = wl_of([Op("head", "vector", "decode", 1, "fp32", (Access(logits, write_bytes=32),)),
                Op("select", "vector", "decode", 1, "int32", (Access(logits, read_bytes=32), Access(token, write_bytes=4)))])
    stages = [("a", _proposal_outputs(wl, i)) for i in range(2)]
    for branch in (stages, [*stages, ("a", wl)]):
        program = compose_pipeline(branch)
        rules = [{"tensor": "a.buf.logits", "level": "dram"}, {"tensor": "a.buf.sampled_*", "level": "sram"}]
        prepared, preferences, _ = prepare_placement(program, rules)
        homes, _, _ = plan_residency(toy_hw(), prepared, preferred=preferences, pin={"a.buf.sampled_token": "dram"})
        for position in range(2):
            assert preferences[f"a.proposal_scores.{position}"] == ("dram",)
            assert preferences[f"a.proposal_token.{position}"] == ("sram",)
            assert homes[f"a.proposal_scores.{position}"] == homes[f"a.proposal_token.{position}"] == "dram"


@pytest.mark.parametrize("staged", [False, True])
def test_stage_buffer_requires_a_tier_that_fits_its_physical_extent(staged):
    hw = toy_hw()
    near = replace(hw.memory[0], capacity_bytes=100, staging_buffer_bytes={"dram": 64} if staged else {})
    far = replace(hw.memory[1], capacity_bytes=140 if staged else 40)
    hw = replace(hw, memory=[near, far])
    weight, work = Tensor("param", "weight", 20, "bf16"), Tensor("temp", "activation", 100, "bf16")
    stages = {"first": (call(weight), ()), "second": (call(work), ())}
    plan = plan_pool_residence(hw, stages, {})
    assert plan.homes["first"]["param"].level == "dram"
    report = evaluate(hw, call(work), **plan.options("second", call(work), (), {}))
    assert report.residency[0].level == "sram"



def test_tier_candidates_use_padded_resident_extent():
    hw = toy_hw()
    hw = replace(hw, meta={**hw.meta, "fabric": {"wafer_stitch": {"region_stripe_bytes": 64}}},
                 memory=[replace(hw.memory[0], capacity_bytes=128), replace(hw.memory[1], capacity_bytes=100)])
    weight, work = Tensor("param", "weight", 20, "bf16"), Tensor("tile", "activation", 100, "bf16")
    plan = plan_pool_residence(hw, {"first": (call(weight), ()), "second": (call(work), ())}, {})
    assert plan.homes["first"]["param"].level == "dram"
    assert plan.bytes_by_tier == {"sram": 0, "dram": 64}


def test_shared_checkpoint_uses_same_expert_shards_for_all_consumers():
    bank = Tensor("expert_bank", "weight", 128, "bf16")
    workload = call(bank)
    workload.meta["expert_banks"] = {bank.name: {"experts": {
        "0": {"expected_reads": 1, "probability": 0.5}, "1": {"expected_reads": 1, "probability": 0.5}}}}
    rules = [{"class": "weight", "experts": [0], "level": "dram"},
             {"class": "weight", "experts": [1], "level": "sram"}]
    owners = {"take": ("checkpoint", "first"), "use": ("checkpoint", "second")}
    plan = plan_pool_residence(toy_hw(), {"take": (workload, rules), "use": (workload, [])}, {}, owners=owners)
    assert plan.bytes_by_tier == {"sram": 64, "dram": 64}
    for stage, policy in (("take", rules), ("use", [])):
        report = evaluate(toy_hw(), workload, placement=policy, **plan.options(stage, workload, policy, {}))
        assert {(r.tensor, r.level, r.traffic_bytes) for r in report.residency} == {
            ("expert_bank#expert=0", "dram", 64), ("expert_bank#expert=1", "sram", 64)}
