from dataclasses import replace

import pytest

from noblewoods.design import _constraints
from noblewoods.evaluate import evaluate, plan_residency
from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers import CapacityError
from test_evaluate_helpers import toy_hw, wl_of


def op(name, *accesses, deps=(), group=None):
    return Op(name, "vector", "decode", 1, "bf16", accesses, deps=deps, fusion_group=group,
              vector_ops={"add": 1})


def buffer(name, size=64):
    return Tensor(name, "activation", size, "bf16", scratch=True)


def write(t):
    return Access(t, write_bytes=t.bytes)


def read(t):
    return Access(t, read_bytes=t.bytes)


def test_disjoint_complete_values_share_one_slot_without_reducing_traffic():
    a, b = buffer("a"), buffer("b", 96)
    ops = [op("produce", write(a)), op("consume", read(a)), op("intervening", write(b)),
           op("use", read(b)), op("produce_again", write(a)), op("consume_again", read(a))]
    wl = wl_of(ops)
    hw = toy_hw()
    report = evaluate(hw, wl)
    charged = _constraints(report)
    assert charged["resident_bytes_by_class"]["sram"] == {"activation": 96}
    assert charged["capacity_bytes"]["sram"]["used"] == 96
    records = {r.tensor: r for r in report.residency}
    assert records["a"].storage_slot == records["b"].storage_slot
    assert {r.tensor: r.bytes for r in report.residency} == {"a": 64, "b": 96}
    assert sum(r.charged_bytes for r in report.residency) == 96
    assert sum(r.traffic_bytes for r in report.residency) == 4 * 64 + 2 * 96
    separate = wl_of([replace(o, accesses=tuple(replace(acc, tensor=replace(acc.tensor, scratch=False))
                                                for acc in o.accesses)) for o in ops])
    reference = evaluate(hw, separate)
    assert reference.levels[0].used_bytes == 160
    assert report.energy_by_component == reference.energy_by_component
    assert report.levels[0].bytes_moved == reference.levels[0].bytes_moved
    assert report.step_time_s == reference.step_time_s

    hw = replace(hw, memory=[replace(hw.memory[0], capacity_bytes=96)])
    assert plan_residency(hw, wl, pin={"cls:activation": "sram"})[2] == {"sram": 96}
    with pytest.raises(CapacityError):
        plan_residency(hw, wl, reserved_bytes={"sram": 1})


@pytest.mark.parametrize("case", ["concurrent", "fused", "partial", "imported", "retained", "operand", "train_fwd"])
def test_live_or_unordered_values_keep_distinct_storage(case):
    a, b = buffer("a"), buffer("b")
    ops = [op("start"), op("produce_a", write(a)), op("consume_a", read(a)),
           op("produce_b", write(b)), op("consume_b", read(b))]
    if case == "concurrent":
        ops[3] = replace(ops[3], deps=("start",))
    elif case == "fused":
        ops[2:4] = [replace(o, fusion_group="layer.norm") for o in ops[2:4]]
    elif case == "partial":
        ops.extend([op("patch", Access(a, write_bytes=8)), op("result", read(a))])
    elif case == "imported":
        ops[1] = op("external_input", read(a))
    elif case == "operand":
        # The unsequenced operand descriptor must conservatively keep the
        # allocation even if the scheduler has no RAW edge for its zero traffic.
        ops[2] = op("staged", Access(a, operand_bytes=a.bytes), deps=("start",))
    wl = wl_of(ops, retained_activations=["a"] if case == "retained" else [])
    if case == "train_fwd":
        wl.phase = case
    _, records, used = plan_residency(toy_hw(), wl)
    assert used["sram"] == 128
    if case == "retained":
        assert next(r for r in records if r.tensor == "a").retained


def test_in_place_collective_finishes_before_its_slot_is_reused():
    a, b = buffer("a"), buffer("b")
    wl = wl_of([op("produce", write(a)),
                Op("reduce", "collective", "decode", 0, "bf16", collective="all_reduce", collective_bytes=64),
                op("next", write(b))])
    assert plan_residency(toy_hw(), wl, comm_overlap=False)[2]["sram"] == 64
    assert plan_residency(toy_hw(), wl, comm_overlap=True)[2]["sram"] == 128


def test_retained_fused_output_materializes_its_final_version_and_in_place_updates():
    from noblewoods.evaluate import classify_transients, fused_groups

    t = replace(buffer("out"), transient=True)
    group = "stage.norm"
    ops = [op("discarded", write(t), group=group), op("use_discarded", read(t), group=group),
           op("export", write(t), group=group), op("update", Access(t, 8, 8), group=group),
           op("partial_write", Access(t, write_bytes=8), group=group), op("use_final", read(t), group=group)]
    wl = wl_of(ops, retained_activations=["out"])
    hw = toy_hw()
    states = classify_transients(wl, fused_groups(hw, wl))
    assert [states[i, 0] for i in range(len(ops))] == [True, True, False, False, False, False]
    report = evaluate(hw, wl, pin={"out": "dram"})
    r, = report.residency
    assert r.level == "dram" and r.retained and not r.is_transient and r.storage_slot is None
    assert sum(row.bytes_by_level.get("dram", 0) for row in report.ops) >= 2 * t.bytes + 24

    descriptor = wl_of([op("external", Access(t))], retained_activations=["out"])
    r, = evaluate(hw, descriptor, pin={"out": "dram"}).residency
    assert r.level == "dram" and r.retained and not r.is_transient and r.traffic_bytes == 0


@pytest.mark.parametrize("names", [["missing"], ["weight"], "out", None, [True]])
def test_invalid_retained_names_are_diagnosed_before_placement_or_composition(names):
    from noblewoods.pipeline import compose_pipeline

    w = Tensor("weight", "weight", 8, "bf16")
    wl = wl_of([op("produce", read(w), write(buffer("out")))], retained_activations=names)
    with pytest.raises(ValueError, match="retained_activations"):
        plan_residency(toy_hw(), wl)
    with pytest.raises(ValueError, match="retained_activations"):
        compose_pipeline([("stage", wl)])


def test_slices_validate_and_project_retained_outputs():
    from noblewoods.stage_workload import partition_workload

    a, b = buffer("a"), buffer("b")
    wl = wl_of([op("embed", write(a)), op("mix", read(a), write(b))],
               serving_ops={"embed": {"region": "embedding", "application": 0},
                            "mix": {"region": "attention", "application": 0}},
               retained_activations=["a", "b"])
    stage = partition_workload(wl, "embedding")
    assert stage.workload.retained_activations() == {"a"}
    exported, = stage.workload.tensors().values()
    assert not exported.scratch
    assert next(iter(stage.outputs[0].values())) == exported
