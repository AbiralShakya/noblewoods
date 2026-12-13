"""Native online attention state, mask domains and shared-ledger integration."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from noblewoods.cli import main
from noblewoods.ir import SoftmaxReduction
from noblewoods.mappers.accelforge import AccelForgeMapper, accelforge_available
from noblewoods.mappers.attention import attention_candidates, build_attention
from noblewoods.mappers.base import CapacityError, WorkspaceBudget
from noblewoods.mappers.online_attention import build_online_attention
from noblewoods.run import load_hw, save_workload
from test_design_accelforge import _evaluate, _external_attention_pins, _hardware, _typed_attention

pytestmark = pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")


def _direct_plans(ops, *, online_keys=8, free=8192):
    hw = _hardware(shape=(4, 4))
    local, external = hw.memory
    homes = {access.tensor.name: local if access.tensor.transient else external
             for op in ops for access in op.accesses}
    args = ops, hw.compute[0], hw, homes, local, WorkspaceBudget(free, 1, 8)
    return build_attention(*args)[0], build_online_attention(*args, 1, online_keys)[0]


def test_online_and_full_row_use_the_same_dense_contractions_and_backing_tensor_boundary():
    ops = _typed_attention(2, 24, depth=8)
    full, online = _direct_plans(ops)
    assert full.plan.attention_schedule.algorithm == "full_row"
    assert online.plan.attention_schedule.algorithm == "online"
    for index in (0, 2):
        assert online.members[index].issued_macs == full.members[index].issued_macs == ops[index].flops / 2
    assert online.plan.attention_schedule.compulsory_bytes_by_level == full.plan.attention_schedule.compulsory_bytes_by_level
    assert online.members[1].issued_vector_ops == {
        "compare": 52, "reduce": 48, "add": 52, "exp": 52, "div": 16, "fma": 36,
    }
    assert full.members[1].issued_vector_ops == dict.fromkeys(("compare", "reduce", "add", "exp", "div"), 48)
    q_reads = sum(a.count for a in online.plan.native_actions
                  if a.operand == "Q" and a.action == "read" and a.storage == "resident")
    assert q_reads == ops[0].accesses[0].read_bytes * 8
    panel, = online.plan.panels
    assert panel.entry_roles == ("Q",)
    assert panel.arithmetic_entry_roles == ("Q", "K")
    assert panel.array_input_roles == ("Q", "K", "V")
    assert panel.issued_macs == sum(member.issued_macs for member in (online.members[0], online.members[2]))
    assert panel.post_array_member == 1
    assert panel.post_array_ops == {"fma": 16, "div": 16}
    assert set(panel.boundary_by_member[0]["dram"]) == {"Q", "K"}
    assert set(panel.boundary_by_member[1]["dram"]) == {"O"}
    assert set(panel.boundary_by_member[2]["dram"]) == {"V"}
    for previous in ("PreviousMax", "PreviousSum", "PreviousOutput"):
        assert any(a.operand == previous and a.storage == "workspace" and a.action == "read"
                   for a in online.plan.native_actions)
    assert [(binding.incoming_operand, binding.outgoing_operand)
            for binding in online.plan.attention_schedule.online_state_bindings] == [
        ("PreviousMax", "CurrentMax"), ("PreviousSum", "CurrentSum"), ("PreviousOutput", "CurrentOutput"),
    ]
    hw = _hardware(shape=(4, 4))
    local, dram = hw.memory
    homes = {a.tensor.name: local if a.tensor.transient else dram for op in ops for a in op.accesses}
    candidates, reason = attention_candidates(ops, hw.compute[0], hw, homes, local, WorkspaceBudget(8192, 1, 8))
    assert reason is None
    assert {candidate.plan.attention_schedule.algorithm for candidate in candidates} == {"full_row", "online"}


@pytest.mark.parametrize("window", [None, 5])
def test_online_mask_fragments_match_the_reference_softmax_on_each_query(window):
    queries, keys, depth = 12, 20, 8
    mask = SoftmaxReduction("causal" if window is None else "sliding", query_offset=3,
                            key_extent=keys, window=window)
    pairs = sum(right - left for left, right in (mask.key_interval(q, keys) for q in range(queries)))
    qk, softmax, pv = _typed_attention(queries, keys, depth=depth)
    classes = dict.fromkeys(("add", "compare", "div", "exp", "reduce"), pairs)
    ops = (replace(qk, flops=2 * pairs * depth), replace(softmax, vector_ops=classes, softmax_reduction=mask),
           replace(pv, flops=2 * pairs * depth))
    _, mapped = _direct_plans(ops)
    rng = np.random.default_rng(17)
    scores = rng.normal(size=(queries, keys)) * 200
    values = rng.normal(size=(keys, depth))
    for q in range(queries):
        left, right = mask.key_interval(q, keys)
        expected_weights = np.exp(scores[q, left:right] - max(scores[q, left:right]))
        result = np.zeros(depth)
        running_max, total = -np.inf, 0.0
        previous_slot = None
        covered = []
        steps = [s for b in mapped.plan.attention_schedule.blocks for s in b.online_tiles
                 if s.query_start <= q < s.query_stop]
        for index, s in enumerate(steps):
            start, end = max(left, s.key_start), min(right, s.key_stop)
            assert start < end
            assert s.continues == bool(index)
            assert s.finishes == (index == len(steps) - 1)
            assert s.previous_slot == previous_slot
            assert s.state_slot in (0, 1) and s.state_slot != previous_slot
            previous_slot = s.state_slot
            covered.extend(range(start, end))
            tile = scores[q, start:end]
            next_max = max(running_max, max(tile))
            carried = np.exp(running_max - next_max)
            weights = np.exp(tile - next_max)
            total = total * carried + weights.sum()
            result = result * carried + weights @ values[start:end]
            running_max = next_max
        assert covered == list(range(left, right))
        np.testing.assert_allclose(result / total, expected_weights @ values[left:right] / expected_weights.sum(),
                                   rtol=1e-12, atol=1e-12)


def test_long_online_attention_fits_with_short_lifetimes_and_uses_the_shared_service_ledger(monkeypatch):
    ops = _typed_attention(1, 4096, depth=64)
    hw = _hardware(shape=(16, 16), size=16384)
    local, dram = hw.memory
    homes = {a.tensor.name: local if a.tensor.transient else dram for op in ops for a in op.accesses}
    with pytest.raises(CapacityError):
        build_attention(ops, hw.compute[0], hw, homes, local, WorkspaceBudget(16384, 1, 8))
    def fixed_key_width(self, ops, units, hw, homes, local, budgets, kind):
        group, reason = build_online_attention(ops, units[0], hw, homes, local, budgets[local.name], 1, 16)
        return (group,), reason

    monkeypatch.setattr(AccelForgeMapper, "group_candidates", fixed_key_width)
    pin = _external_attention_pins(ops)
    baseline = _evaluate(hw, ops, pin=pin).ops[0]
    slow = _evaluate(replace(hw, memory=[local, replace(dram, bandwidth_bytes_per_s=1e5)]), ops, pin=pin).ops[0]
    plan, = baseline.tile_plans.values()
    assert plan.reserved_bytes[local.name] <= 16384
    assert len(plan.attention_schedule.blocks[0].online_tiles) == 256
    assert baseline.mapped_traffic == slow.mapped_traffic
    assert slow.terms_s["memory:dram"] > baseline.terms_s["memory:dram"]
    assert slow.time_s > baseline.time_s
    assert baseline.native_gemms == [ops[0].name, ops[2].name]
    matrix, vector = hw.compute
    vector = replace(vector, vector_rates={**vector.vector_rates, "exp": 1})
    slower_exp = _evaluate(replace(hw, compute=[matrix, vector]), ops, pin=pin).ops[0]
    assert baseline.mapped_traffic == slower_exp.mapped_traffic
    assert slower_exp.terms_s["compute:vpu"] > baseline.terms_s["compute:vpu"]
    assert slower_exp.time_s > baseline.time_s


@pytest.mark.parametrize("fma_rate", [None, 0])
def test_an_unsupported_online_vector_class_does_not_prevent_full_row_mapping(fma_rate):
    ops = _typed_attention(2, 12, depth=4)
    hw = _hardware()
    matrix, vector = hw.compute
    rates = {cls: rate for cls, rate in vector.vector_rates.items() if cls != "fma"}
    if fma_rate is not None:
        rates["fma"] = fma_rate
    vector = replace(vector, vector_rates=rates)
    kernel = _evaluate(replace(hw, compute=[matrix, vector]), ops, pin=_external_attention_pins(ops)).ops[0]
    plan, = kernel.tile_plans.values()
    assert plan.attention_schedule.algorithm == "full_row"
    assert kernel.native_gemms == [ops[0].name, ops[2].name]


def test_physical_floor_follows_online_output_normalization():
    ops = _typed_attention(2, 96, depth=4)
    hw = _hardware()
    matrix, vector = hw.compute
    vector = replace(vector, rate_ceiling_ghz=vector.freq_ghz, vector_rates={**vector.vector_rates, "div": 0.0001})
    report = _evaluate(replace(hw, compute=[matrix, vector]), ops, pin=_external_attention_pins(ops), floor_boundary={})
    kernel, = report.ops
    plan, = kernel.tile_plans.values()
    assert plan.attention_schedule.algorithm == "online"
    division = kernel.physical_floor["members"][ops[1].name]["resources"]["compute:vpu:div"]
    assert division["required_work"] == 8
    assert division["seconds"] <= kernel.time_s


def test_wafer_online_attention_reports_the_context_in_console_and_json(tmp_path, capsys, monkeypatch):
    from noblewoods import design
    from noblewoods.mappers import split_attention

    monkeypatch.setattr(split_attention, "split_attention_candidates", lambda *args: ())

    model = Path(__file__).resolve().parents[1] / "examples/models/Llama-3.1-8B.config.json"
    workload = {"model": str(model), "phase": "decode", "batch": 1, "context": 4096, "parallelism": {"tp": 4}}
    source = design._source(workload, tmp_path)
    real = design._workload(source, design._scenario_for_source(source, workload))
    ops = [op for op in real.ops if op.fusion_group == "L0.attention"]
    # Use only the cited layer's attention group to exercise the same bank-local fit.
    metadata = {name: value for name, value in real.meta.items() if name != "precision"}
    save_workload(replace(real, ops=ops, meta=metadata), tmp_path / "attention.json")
    config = tmp_path / "wafer.yaml"
    config.write_text(yaml.safe_dump({
        "hardware": "fabric_wafer_sram", "workload": {"model": "attention.json", "parallelism": {"tp": 4}},
        "options": {"exclude_terms": ["thermal"]},
    }))
    out = tmp_path / "result.json"
    assert main(["design", str(config), "--detail", "--json-out", str(out)]) == 0
    output = capsys.readouterr().out
    result = json.loads(out.read_text())
    group, = result["report"]["ops"]
    plan, = group["tile_plans"].values()
    assert result["constraints"]["mapping"]["native_online_attention_groups"] == 1
    assert "Online softmax    1 fused" in output
    assert plan["attention_schedule"]["keys"] == 4096
    hw = load_hw("fabric_wafer_sram")
    assert plan["reserved_bytes"]["local"] <= hw.memory[0].capacity_bytes
    assert group["native_gemms"] == ["L0.qk", "L0.pv"]
