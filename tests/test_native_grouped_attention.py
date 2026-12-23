"""Grouped heads, cache views and local mask coordinates in joined attention."""
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from vlsr import design
from vlsr.pipeline import compose_pipeline
from vlsr.mappers.accelforge import accelforge_available
from vlsr.mappers.attention import _blocks, bind_attention, build_attention
from vlsr.mappers.base import WorkspaceBudget
from vlsr.ir import SoftmaxReduction
from test_design_accelforge import _hardware


def _workload(tmp_path, phase, window=None, context=19):
    ref = Path(__file__).resolve().parents[1] / "examples/models/Llama-3.2-1B.config.json"
    model = json.loads(ref.read_text())
    if window is not None:
        model.update(model_type="mistral", sliding_window=window)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    cfg = dict(model=str(path), phase=phase, batch=1, context=context, parallelism={"tp": 4})
    source = design._source(cfg, tmp_path)
    return design._workload(source, design._scenario_for_source(source, cfg))


pytestmark = pytest.mark.usefixtures("int8_formats")          # a group with its int8 to bf16 casts


def _group(tmp_path, phase, window=None, context=19):
    workload = _workload(tmp_path, phase, window, context)
    return [op for op in workload.ops if op.fusion_group == "L0.attention"]


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_native_plan_cache_rebinds_arbitrary_names_and_separates_masks(tmp_path, monkeypatch):
    from vlsr.mappers.accelforge import AccelForgeMapper
    from vlsr.mappers.native_plan_cache import NativePlanCache, native_plan_scope, native_plans

    ops = _group(tmp_path, "decode", window=5)
    hw = _hardware(count=4, shape=(16, 16))
    local, dram = hw.memory
    units = [hw.compute[0 if op.kind == "matmul" else 1] for op in ops]
    mapper = AccelForgeMapper()
    direct = mapper.group_candidates
    calls = []

    def counted(*args):
        calls.append(args[0][0].name)
        return direct(*args)

    monkeypatch.setattr(mapper, "group_candidates", counted)

    def inputs(members):
        return (members, units, hw, {
            access.tensor.name: local if access.tensor.transient else dram
            for op in members for access in op.accesses
        }, local, {local.name: WorkspaceBudget(65536, 4, 8)}, "attention")

    names = {access.tensor.name: f"tensor-{output}"
             for output, access in enumerate(access for op in ops for access in op.accesses)}
    # Use an input name that collides with the new softmax's scratch name.
    op_names = [f"member-{len(ops) - index}" for index in range(len(ops))]
    names[ops[-2].accesses[0].tensor.name] = f"{op_names[-2]}.Max"
    renamed = [replace(op, name=name, layer=None, fusion_group="arbitrary-group",
                       stack_kind="other-stack-entry", stack_roles=(name,), stack_group_roles=("other-layer",),
                       accesses=tuple(replace(access, tensor=replace(access.tensor, name=names[access.tensor.name]))
                                      for access in op.accesses))
               for name, op in zip(op_names, ops)]
    with native_plan_scope():
        original, reason = native_plans().candidates(mapper, *inputs(ops))
        assert reason is None and original
        with native_plan_scope():
            rebound, reason = native_plans().candidates(mapper, *inputs(renamed))
            assert reason is None
            assert rebound == direct(*inputs(renamed))[0]
            assert len(calls) == 1
        _, reason = native_plans().candidates(mapper, *inputs(renamed))
        assert reason is None and len(calls) == 1
        shifted = [replace(op, softmax_reduction=replace(op.softmax_reduction,
                   query_offset=op.softmax_reduction.query_offset + 1,
                   key_offset=op.softmax_reduction.key_offset + 1)) if op.softmax_reduction else op for op in renamed]
        native_plans().candidates(mapper, *inputs(shifted))
        assert len(calls) == 2
    native_plans().candidates(mapper, *inputs(renamed))
    assert len(calls) == 3

    ops = _group(tmp_path, "prefill")
    hw = _hardware(count=4, shape=(16, 16))
    repriced = replace(hw, compute=[replace(unit, freq_ghz=unit.freq_ghz / 2) for unit in hw.compute],
                       memory=[replace(level, bandwidth_bytes_per_s=level.bandwidth_bytes_per_s / 2)
                               for level in hw.memory])
    resized = replace(repriced, compute=[replace(repriced.compute[0], shape=(8, 16)), *repriced.compute[1:]])
    mapper = AccelForgeMapper()
    compile_group = mapper.group_candidates
    compiled = []

    def count_compilation(*args):
        compiled.append(args[2])
        return compile_group(*args)

    monkeypatch.setattr(mapper, "group_candidates", count_compilation)

    def repricing_inputs(hardware):
        local, dram = hardware.memory
        units = [hardware.compute[0 if op.kind == "matmul" else 1] for op in ops]
        homes = {access.tensor.name: local if access.tensor.transient else dram
                 for op in ops for access in op.accesses}
        return ops, units, hardware, homes, local, {local.name: WorkspaceBudget(65536, 4, 8)}, "attention"

    cache = NativePlanCache()
    original, reason = cache.candidates(mapper, *repricing_inputs(hw))
    assert reason is None and original
    replay, reason = cache.candidates(mapper, *repricing_inputs(repriced))
    assert reason is None and replay == original == compile_group(*repricing_inputs(repriced))[0]
    assert compiled == [hw]
    viewed, reason = cache.candidates(mapper, *repricing_inputs(repriced), share_panels=True)
    reused, _ = cache.candidates(mapper, *repricing_inputs(repriced), share_panels=True)
    assert reason is None and viewed == reused == original
    assert viewed[0].plan.panels is reused[0].plan.panels
    assert viewed[0].plan.panels is not replay[0].plan.panels

    changed, reason = cache.candidates(mapper, *repricing_inputs(resized))
    assert reason is None and changed and changed != original
    assert changed == compile_group(*repricing_inputs(resized))[0]
    assert compiled == [hw, resized]


@pytest.mark.parametrize("phase,window,layout,key_offset", [
    ("decode", None, "packed", 0), ("decode", 5, "packed", 14), ("prefill", 5, "separate", 0),
])
def test_workload_describes_which_keys_share_storage(tmp_path, phase, window, layout, key_offset):
    ops = _group(tmp_path, phase, window)
    reduction = ops[-2].softmax_reduction
    assert (reduction.query_heads_per_kv, reduction.kv_layout, reduction.key_offset) == (4, layout, key_offset)
    operands, bits = bind_attention(ops)
    assert (operands["K"] == operands["V"]) == (layout == "packed")
    assert bind_attention(ops[1:]) is None
    assert bind_attention([replace(ops[0], vector_ops={"convert": 1}), *ops[1:]]) is None
    qk = ops[-3]
    assert qk.accesses[1].read_bytes == qk.count * reduction.key_extent * qk.k * bits["K"] / 8
    expected = min(19, window or 19) if phase == "decode" else sum(min(q + 1, window) for q in range(19))
    assert qk.flops == 2 * qk.k * expected * 4 * qk.count


def test_sliding_tiles_cover_the_exact_window_and_skip_expired_keys():
    mask = SoftmaxReduction("sliding", query_offset=3, window=3)
    blocks = list(_blocks(mask, 8, 11, 2, 2))
    assert [(b.key_start, b.key_stop) for b in blocks] == [(0, 6), (2, 8), (4, 10), (6, 11)]
    for block in blocks:
        for q in range(block.query_start, block.query_stop):
            left, right = mask.key_interval(q, 11)
            assert (left, right) == (q + 1, q + 4)
            assert block.key_start <= left < right <= block.key_stop


@pytest.mark.parametrize("change", [{"compute_fmt": "fp32"}, {"phase": "train_bwd"}])
def test_attention_cast_must_match_the_consuming_projection(tmp_path, change):
    cast, *attention = _group(tmp_path, "decode")
    assert bind_attention([cast, *attention])
    assert bind_attention([replace(cast, **change), *attention]) is None


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("capacity,head_tile", [(65536, 4), (512, 2)])
def test_joined_grouped_sliding_decode_reloads_kv_only_for_separate_cohorts(tmp_path, capacity, head_tile):
    ops = _group(tmp_path, "decode", window=5)
    qk = ops[-3]
    hw = _hardware(shape=(16, 16), size=65536)
    local, dram = hw.memory
    homes = {a.tensor.name: local if a.tensor.transient else dram for op in ops for a in op.accesses}
    result, reason = build_attention(ops, hw.compute[0], hw, homes, local, WorkspaceBudget(capacity, 1, 8))
    assert reason is None
    plan = result.plan
    assert plan.tile["head"] == head_tile
    assert plan.reserved_bytes["sram"] <= capacity
    repeats = 4 // head_tile
    assert len(plan.panels) == 1 and plan.panels[0].repetitions == qk.count * repeats
    assert (plan.attention_schedule.window, plan.attention_schedule.key_offset) == (5, 14)
    actions = plan.native_actions
    assert {a.action for a in actions if a.component == "Vector"} >= {
        "CastQ", "Maximum", "Exponential", "Summation", "Normalize"
    }
    for role in ("K", "V"):
        assert sum(a.count / 8 for a in actions if
                   (a.component, a.operand, a.action) == ("dram", role, "read")) == qk.accesses[1].read_bytes * repeats
    assert result.members[0].issued_vector_ops == ops[0].vector_ops
    assert result.members[1].issued_macs == qk.flops / 2
    assert plan.native_stationary_values == 2 * 5 * qk.k * qk.count * repeats


def test_earlier_decode_reads_only_its_prefix_in_a_shared_packed_cache(tmp_path):
    early = _workload(tmp_path, "decode", context=19)
    late = _workload(tmp_path, "decode", context=20)
    joint = compose_pipeline([("draft", early), ("draft", late)])
    first, last = [[op for op in joint.ops if op.fusion_group == group]
                   for group in ("draft.0.L0.attention", "draft.1.L0.attention")]
    cache = first[-3].accesses[1].tensor
    assert cache is last[-3].accesses[1].tensor
    assert cache.bytes == last[-3].accesses[1].read_bytes + last[-1].accesses[1].read_bytes
    reads = first[-3].accesses[1].read_bytes + first[-1].accesses[1].read_bytes
    assert reads == cache.bytes * 19 / 20
    assert bind_attention(first) and bind_attention(last)

    undersized = replace(cache, bytes=reads - 1)
    invalid = [replace(op, accesses=tuple(replace(a, tensor=undersized) if a.tensor == cache else a
                                          for a in op.accesses)) for op in first]
    assert bind_attention(invalid) is None


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_attention_candidates_trade_kv_reloads_for_active_banks(tmp_path):
    from vlsr.mappers.attention import attention_candidates

    ops = _group(tmp_path, "decode", window=5)
    hw = _hardware(count=8, shape=(16, 16))
    local, dram = hw.memory
    homes = {a.tensor.name: local if a.tensor.transient else dram for op in ops for a in op.accesses}
    args = (ops, hw.compute[0], hw, homes, local)
    candidates, reason = attention_candidates(*args, WorkspaceBudget(65536, 8, 8))
    assert reason is None
    full_rows = [candidate for candidate in candidates if candidate.plan.attention_schedule.algorithm == "full_row"]
    assert [candidate.plan.tile["head"] for candidate in full_rows] == [4, 2, 1]
    assert [candidate.plan.active_banks for candidate in full_rows] == [2, 4, 8]
    for candidate in candidates:
        assert all(panel.arithmetic_entry_roles == ("Q", "K") and "V" in panel.array_input_roles
                   for panel in candidate.plan.panels)
        replicas = 4 // candidate.plan.tile["head"]
        assert candidate.members[-3].issued_macs == ops[-3].flops / 2
        for role in ("K", "V"):
            reads = sum(action.count / 8 for action in candidate.plan.native_actions
                        if (action.component, action.operand, action.action) == ("dram", role, "read"))
            assert reads == replicas * ops[-3].accesses[1].read_bytes
    smaller, _ = attention_candidates(*args, WorkspaceBudget(512, 8, 8))
    assert [candidate.plan.tile["head"] for candidate in smaller
            if candidate.plan.attention_schedule.algorithm == "full_row"] == [2, 1]
    invalid, reason = build_attention(*args, WorkspaceBudget(65536, 8, 8), head_tile=3)
    assert invalid is None and "divisor" in reason


@pytest.mark.skipif(not accelforge_available() or not os.environ.get("VLSR_HAYSTACK"),
                    reason="requires pinned AccelForge and HayStack")
def test_native_gqa_cache_preserves_packed_kv_sharing(tmp_path):
    from collections import Counter

    from vlsr.cache_stream import count_affine
    from vlsr.mappers.attention import attention_candidates
    from vlsr.spec import MemoryLevel

    ops = _group(tmp_path, "decode")
    hw = _hardware(count=8, shape=(16, 16))
    local, dram = hw.memory
    line = 32
    capacity = 32768
    cache = MemoryLevel("tagged", capacity, 32e9, 2, kind="cache", access_granularity_bytes=line,
                        cache=dict(line_bytes=line, ways=capacity // line, banks=1, slices=1, replacement="lru",
                                   write_policy="write_back", write_allocate=True, inclusivity="non_inclusive",
                                   next_tier=dram.name))
    hw = replace(hw, memory=[local, cache, dram])
    homes = {a.tensor.name: local if a.tensor.transient else dram for op in ops for a in op.accesses}
    candidates, _ = attention_candidates(ops, hw.compute[0], hw, homes, local, WorkspaceBudget(65536, 8, 8))
    plan = next(candidate for candidate in candidates if candidate.plan.attention_schedule.algorithm == "full_row"
                and candidate.plan.tile["head"] == 1)
    tensors = {a.tensor.name: int(a.tensor.bytes) for op in ops for a in op.accesses if not a.tensor.transient}
    program = plan.cache_stream
    counts = count_affine(program, tensors, capacity=capacity, line_bytes=line)
    totals = Counter()
    for row in counts:
        totals[row.tensor, row.write] += row.useful_bytes
    for tensor in tensors:
        assert totals[tensor, False] == sum(member.accesses.get(dram.name, {}).get(tensor).read_bytes
                                           for member in plan.members if tensor in member.accesses.get(dram.name, {}))
    kv = plan.plan.operands["K"]
    assert kv == plan.plan.operands["V"]
    reads = [row for row in counts if row.tensor == kv]
    assert sum(row.compulsory for row in reads) == tensors[kv] // line
    assert sum(row.requests for row in reads) == 4 * tensors[kv] // line


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_pipelined_columns_wait_before_reusing_live_accumulators():
    from test_design_accelforge import _typed_attention

    ops = _typed_attention(1, 128, depth=64)
    hw = _hardware(shape=(16, 16))
    unit = replace(hw.compute[0], weight_load_rows_per_cycle=16)
    local, dram = hw.memory
    homes = {a.tensor.name: local if a.tensor.transient else dram for op in ops for a in op.accesses}
    roomy = WorkspaceBudget(65536, 1, 8)
    separate, _ = build_attention(ops, replace(unit, fold_pipelining="double_buffered"), hw, homes, local, roomy)
    compact_budget = replace(roomy, bytes_per_bank=separate.plan.reserved_bytes[local.name])
    compact, _ = build_attention(ops, unit, hw, homes, local, compact_budget)
    streaming, _ = build_attention(ops, unit, hw, homes, local, roomy)

    # Eight QK column folds, four depth folds each. Thirty cycles drain one array.
    assert compact.members[0].cycles == 8 * (4 + 30)
    assert streaming.members[0].cycles == 8 * 4 + 30
    stripes = {part.operand: part.bytes_per_bank for part in streaming.plan.lifetimes}
    assert stripes["score_accumulator_inflight"] == 7 * stripes["score_accumulator"]
    assert stripes["output_accumulator_inflight"] == 3 * stripes["output_accumulator"]
    assert compact.plan.native_actions == streaming.plan.native_actions
    assert compact.plan.stationary_loads == streaming.plan.stationary_loads
