"""Joined projection traffic, precision, tile capacity and class counts."""

from dataclasses import replace

import pytest

from noblewoods.ir import Precision, Scenario
from noblewoods.mappers.accelforge import accelforge_available
from noblewoods.mappers.base import WorkspaceBudget
from noblewoods.mappers.projections import bind_projection, build_projection
from test_design_accelforge import _hardware
from workloads.builders import BuildOptions, build_workload
from workloads.hf import config_from_dict


def groups(fmt="bf16", bias=False, vocab=12):
    model = config_from_dict(dict(model_type="llama", hidden_size=8, intermediate_size=12,
                                  num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                                  vocab_size=vocab, torch_dtype="bfloat16", attention_bias=bias))
    workload = build_workload(model, Scenario("decode", batch=1, seq_len=4, precision=Precision(weights=fmt)),
                              BuildOptions(sampling_implementation="row_epilogue"))
    by_name = {}
    for op in workload.ops:
        by_name.setdefault(op.fusion_group, []).append(op)
    return by_name


def plan(ops, budget=8192):
    hw = _hardware(count=2)
    local, external = hw.memory
    binding = bind_projection(ops)
    assert binding is not None
    homes = {a.tensor.name: local if a.tensor.transient else external for op in ops for a in op.accesses}
    return build_projection(ops, [hw.compute[0 if op.kind == "matmul" else 1] for op in ops], hw,
                            homes, local, {local.name: WorkspaceBudget(budget, 2, 8)})[0]


def test_missing_conversion_annotation_is_not_inferred_from_vector_shape():
    ops = groups("int4")["L0.q_proj.gemm_epilogue"]
    assert bind_projection(ops)
    assert bind_projection([replace(ops[0], projection_operand=None), *ops[1:]]) is None


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("fmt,bits", [("int4", 4), ("int8", 8)])
def test_joined_conversion_and_gated_pair(fmt, bits, monkeypatch):
    from noblewoods import vector as vector_model
    from test_design_accelforge import _evaluate

    ops = groups(fmt)["L0.mlp.gate_up.gemm_epilogue"]
    mapped = plan(ops)
    actions = mapped.plan.native_actions
    matrix = ops[1]
    assert sum(a.count for a in actions if a.storage == "resident" and a.operand in ("BGate", "BUp")
               and a.action == "read") == matrix.k * matrix.n * bits
    assert mapped.members[0].issued_vector_ops == {"convert": matrix.k * matrix.n}
    assert mapped.members[1].issued_macs == matrix.flops / 2
    assert mapped.members[2].issued_vector_ops == ops[2].vector_ops
    assert mapped.plan.native_stationary_values == matrix.k * matrix.n
    assert {role for panel in mapped.plan.panels for role in panel.entry_roles} == {"BGate"}
    assert {a.operand for a in actions if a.stage == ops[2].name and a.action == "read"} == {"ZGate", "ZUp"}
    assert sum(x.bytes_per_bank for x in mapped.plan.lifetimes) * 2 == mapped.plan.reserved_bytes["sram"]

    conversion = replace(ops[0], vector_conversions=())
    ops = [conversion, *ops[1:]]
    hw = _hardware(count=2)
    matrix_bank, generic = hw.compute
    generic = replace(generic, count=matrix_bank.count)
    directional = replace(generic, name="directional", vector_rates={"bf16_to_float": 1},
                          energy_pj_per_vector_op={"bf16_to_float": 1})
    infer_formats = vector_model.conversion_mix

    def guarded_conversion_mix(op):
        if op.name == conversion.name:
            pytest.fail("a pinned generic conversion should not infer directional operand formats")
        return infer_formats(op)

    monkeypatch.setattr(vector_model, "conversion_mix", guarded_conversion_mix)
    pin = {a.tensor.name: "dram" for op in ops for a in op.accesses if not a.tensor.transient}
    options = {"constraints": [{"op": conversion.name, "unit": generic.name}]}
    result = _evaluate(replace(hw, compute=[matrix_bank, generic, directional]), ops, pin=pin,
                       mapper_options=options).ops[0]
    assert result.tile_plans
    assert result.energy_by_component["compute:vpu"] > 0
    assert "compute:directional" not in result.energy_by_component


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_sample_consumes_complete_vocabulary_row_in_working_storage():
    ops = groups()["lm_head.gemm_epilogue"]
    mapped = plan(ops)
    assert mapped.plan.tile["n"] == ops[-1].n
    assert mapped.members[-1].issued_vector_ops == ops[-1].vector_ops
    assert not any(a.storage == "resident" and a.stage == ops[-1].name for a in mapped.plan.native_actions)
    assert {"Exp", "Maximum", "Sum"} <= {x.operand for x in mapped.plan.lifetimes}


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_packed_quantized_bias_remains_a_separate_weight_view():
    ops = groups("int4", bias=True)["L0.q_proj.gemm_epilogue"]
    mapped = plan(ops)
    _, matrix, _ = ops
    physical = mapped.plan.native_actions
    assert mapped.plan.operands["Bias"] == mapped.plan.operands["B"]
    assert sum(a.count for a in physical if a.operand == "Bias" and a.action == "read") == matrix.n * 4
    assert mapped.plan.native_stationary_values == matrix.n * matrix.k
    assert mapped.members[0].issued_vector_ops == ops[0].vector_ops


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_sample_replays_exponentials_when_only_logits_fit():
    ops = groups()["lm_head.gemm_epilogue"]
    normal = plan(ops)
    reserved = sum(b.bytes_per_bank for b in normal.plan.lifetimes)
    mapped = plan(ops, reserved - 1)
    assert "Exp" not in {x.operand for x in mapped.plan.lifetimes}
    expected = dict(ops[-1].vector_ops)
    for cls in ("exp", "add"):
        expected[cls] += ops[-1].m * ops[-1].n
    assert mapped.members[-1].issued_vector_ops == expected
    assert plan(ops, budget=1) is None


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_joined_int4_projection_responds_to_the_evaluator_dram_rate():
    from test_design_accelforge import _evaluate

    ops = groups("int4")["L0.mlp.gate_up.gemm_epilogue"]
    pin = {a.tensor.name: "dram" for op in ops for a in op.accesses if not a.tensor.transient}
    hw = _hardware()
    local, dram = hw.memory
    slower = replace(hw, memory=[local, replace(dram, bandwidth_bytes_per_s=1000)])
    fast = _evaluate(hw, ops, pin=pin).ops[0]
    slow = _evaluate(slower, ops, pin=pin).ops[0]

    assert fast.native_gemms == slow.native_gemms == [ops[1].name]
    assert len(fast.tile_plans) == 1
    assert fast.mapped_traffic == slow.mapped_traffic
    assert slow.bound_by == "memory:dram"
    assert slow.terms_s["memory:dram"] == pytest.approx(slow.bytes_by_level["dram"] / 1000)
    assert slow.time_s > fast.time_s


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_parallel_projection_banks_share_physical_sram_regions():
    from test_design_accelforge import _evaluate

    ops = groups("int4")["L0.mlp.gate_up.gemm_epilogue"]
    pin = {a.tensor.name: "dram" for op in ops for a in op.accesses if not a.tensor.transient}
    hw = _hardware(count=3)
    local, dram = hw.memory
    hw = replace(hw, compute=[hw.compute[0], replace(hw.compute[1], count=3)],
                 memory=[replace(local, bandwidth_bytes_per_s=2000), dram],
                 meta={**hw.meta, "residency": {"bank_regions": {local.name: 2},
                                               "bank_stripe_bytes": {local.name: 16}}})
    kernel = _evaluate(hw, ops, pin=pin).ops[0]

    (plan,) = kernel.tile_plans.values()
    assert kernel.native_gemms == [ops[1].name]
    assert len(plan.panels) == 1 and plan.active_banks == 3
    # Three equal panels occupy two regions. One region serves two panels
    # at 1000 B/s while the other serves one.
    bytes_per_panel = kernel.bytes_by_level["sram"] / 3
    assert kernel.terms_s["memory:sram"] == pytest.approx(2 * bytes_per_panel / 1000)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_one_sampling_row_can_use_the_only_active_slot_in_each_sram_region():
    from test_design_accelforge import _evaluate

    ops = groups()["lm_head.gemm_epilogue"]
    pin = {a.tensor.name: "dram" for op in ops for a in op.accesses if not a.tensor.transient}
    hw = _hardware(count=3, size=192)
    hw = replace(hw, compute=[hw.compute[0], replace(hw.compute[1], count=3)],
                 meta={**hw.meta, "residency": {"bank_regions": {"sram": 2},
                                               "bank_stripe_bytes": {"sram": 16}}})
    result = _evaluate(hw, ops, pin=pin)
    kernel, = result.ops
    sample, = kernel.tile_plans.values()
    assert sample.active_banks == 1
    assert 96 < sample.reserved_bytes["sram"] <= 192
    assert kernel.native_gemms == [ops[0].name]


def sampling_candidates(*, corridor=True, exchange_per_bank=8192, local_per_bank=8192, banks=2, vocab=12):
    from noblewoods.mappers.projections import projection_candidates

    ops = groups(vocab=vocab)["lm_head.gemm_epilogue"]
    hw = _hardware(count=banks)
    local, dram = hw.memory
    if corridor:
        hw = replace(hw, meta={**hw.meta, "fabric": {"controller_routes": {
            "logic": {"link": dram.link, "lane_count": 2 * banks, "lanes_per_bank": 2}}}})
    homes = {a.tensor.name: local if a.tensor.transient else dram for op in ops for a in op.accesses}
    budgets = {local.name: WorkspaceBudget(local_per_bank, banks, 8),
               dram.name: WorkspaceBudget(exchange_per_bank, banks, 32)}
    candidates, reason = projection_candidates(ops, hw.compute, hw, homes, local, budgets)
    assert reason is None
    return ops, candidates


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_vocabulary_shards_have_a_complete_routed_row_before_sampling():
    ops, (whole, sharded) = sampling_candidates()
    tile = sharded.plan
    workers, (coordinator,) = tile.panel_phases
    assert tile.active_banks == 2 and whole.plan.active_banks == 1
    assert [p.columns for p in workers] == [8, 4]
    assert coordinator.columns == ops[-1].n
    assert sum(p.repetitions * p.columns for p in workers) == coordinator.columns
    assert sharded.members[0].issued_macs == whole.members[0].issued_macs
    assert sharded.members[0].cycles < whole.members[0].cycles
    assert sharded.members[-1].issued_vector_ops == {**ops[-1].vector_ops, "compare": 26}
    assert sharded.members[-1].bank_work_by_class["compare"] == pytest.approx((8 + 2 + 12) / 26)
    assert sharded.members[-1].bank_work_by_class["exp"] == 1
    assert tile.reserved_bytes["dram"] == 128
    for role in ("Z", "ShardMax"):
        writes = sum(p.operand_traffic_by_level["dram"][role].write_bytes * p.repetitions for p in workers)
        assert writes == 64
        assert coordinator.operand_traffic_by_level["dram"][role].read_bytes == writes
    assert sum(a.count for a in tile.derived_actions if a.operand == "ShardMax" and
               a.action == "write") == (64 - 2 * 2) * 8
    for tier, tensor in (("dram", tile.operands["ShardMax"]), ("sram", tile.operands["Sum"])):
        physical = sum(t.bytes * p.repetitions for p in tile.panels
                       for r, t in p.operand_traffic_by_level.get(tier, {}).items() if tile.operands[r] == tensor)
        assert sum(m.accesses[tier][tensor].bytes for m in sharded.members if tensor in m.accesses.get(tier, {})) == physical


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_vocabulary_shards_require_routed_shared_storage_and_mailbox_capacity():
    assert len(sampling_candidates(corridor=False)[1]) == 1
    assert len(sampling_candidates(exchange_per_bank=63)[1]) == 1


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("macs_per_pe", [0.125, 0.625])
def test_vocabulary_shards_require_whole_active_columns(macs_per_pe):
    from noblewoods.mappers.projections import projection_candidates

    ops = groups()["lm_head.gemm_epilogue"]
    hw = _hardware(count=2)
    local, dram = hw.memory
    matrix, vector = hw.compute
    matrix = replace(matrix, macs_per_pe_per_cycle={"bf16": macs_per_pe})
    hw = replace(hw, compute=[matrix, vector], meta={**hw.meta, "fabric": {"controller_routes": {
        "logic": {"link": dram.link, "lane_count": 4, "lanes_per_bank": 2}}}})
    homes = {a.tensor.name: local if a.tensor.transient else dram for op in ops for a in op.accesses}
    budgets = {local.name: WorkspaceBudget(8192, 2, 8), dram.name: WorkspaceBudget(8192, 2, 32)}
    candidates, reason = projection_candidates(ops, hw.compute, hw, homes, local, budgets)
    assert not candidates
    assert "integral active array width" in reason


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_shards_can_sample_when_a_complete_local_row_does_not_fit():
    ops, (sharded,) = sampling_candidates(banks=8, vocab=64, local_per_bank=64)
    assert sharded.plan.active_banks == 8
    assert sharded.members[-1].issued_vector_ops["exp"] == 2 * ops[-1].vector_ops["exp"]
    assert sharded.members[-1].issued_vector_ops["add"] == 2 * ops[-1].vector_ops["add"]
    (_, (coordinator,)) = sharded.plan.panel_phases
    assert coordinator.operand_traffic_by_level["dram"]["Z"].read_bytes == 2 * 64 * 4


def force_sharded_sampling(monkeypatch):
    from noblewoods.mappers.accelforge import AccelForgeMapper
    candidates = AccelForgeMapper.group_candidates

    def sharded_only(self, *args):
        plans, reason = candidates(self, *args)
        return tuple(plan for plan in plans if plan.plan.panel_phases), reason

    monkeypatch.setattr(AccelForgeMapper, "group_candidates", sharded_only)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("weight_class", ["weight", "embedding_table"])
def test_sharded_wafer_sampling_reads_local_mailboxes_over_the_mesh(monkeypatch, weight_class):
    from noblewoods.run import load_hw
    from noblewoods.wafer import WaferTraffic
    from test_design_accelforge import _evaluate

    hw = load_hw("fabric_wafer_sram")
    ops = groups(vocab=32)["lm_head.gemm_epilogue"]
    ops = [replace(op, accesses=tuple(replace(a, tensor=replace(a.tensor, cls=weight_class))
                                     if a.tensor.cls == "weight" else a for a in op.accesses)) for op in ops]
    pin = {a.tensor.name: "sram" for op in ops for a in op.accesses if not a.tensor.transient}
    force_sharded_sampling(monkeypatch)
    result = _evaluate(hw, ops, pin=pin, include_latency=True)
    kernel, = result.ops
    plan, = kernel.tile_plans.values()
    workers, (coordinator,) = plan.panel_phases
    worker, = workers
    assert plan.active_banks == worker.repetitions == 4
    assert plan.sampling_exchange == "sram"
    assert plan.bank_local_input_roles == ("B",)
    assert kernel.native_gemms == [ops[0].name]
    assert plan.reserved_bytes["sram"] >= sum(item.write_bytes for item in worker.operand_traffic_by_level["sram"].values()) * 4

    mesh = WaferTraffic(hw)
    transfers = tuple(mesh.mailbox(plan, hw.compute[0].count))
    activation = tuple(mesh.mapped_inputs(workers, hw.compute[0].count, {"A"}, plan.shared_input_roles))
    hops = sum(range(4))
    expected = sum(coordinator.operand_traffic_by_level["sram"][role].read_bytes / 4 * hops
                   for role in ("Z", "ShardMax"))
    assert sum(payload for t in transfers for payload, _ in t.edge_usage.values()) == pytest.approx(expected)
    assert kernel.terms_s["link:wafer_stitch"] >= sum(t.seconds for t in transfers)
    assert kernel.energy_by_component["link:wafer_stitch"] == pytest.approx(
        sum(mesh.energy(t) for t in (*activation, *transfers)))
    assert kernel.energy_by_component["link:wafer_stitch"] == pytest.approx(
        sum(path["energy_j"] for path in result.path_costs.values()))
    per_reticle = hw.memory[1].bandwidth_bytes_per_s / len(mesh.nodes)
    assert kernel.terms_s["memory:sram"] >= worker.resident_reads["B"] / per_reticle
    _, read_phase = kernel.memory_completion["mapped_wave_boundaries"]
    assert read_phase["stitch_service_s"] == pytest.approx(sum(t.seconds for t in transfers))
    # Routed stitch receive offsets bound the mailbox read phase.
    assert "mapped wafer operands: stitch-arrival offsets" not in kernel.memory_completion["missing"]
    assert "routed stitch receiver offsets" in kernel.memory_completion["mapped_wave_scope"]
    received = read_phase["stitch_receive_not_before_s"]
    assert read_phase["phase_start_not_before_s"] < received["mailbox_first_beat"] <= received["mailbox_last_beat"]
    assert read_phase["terminal_compute_release_not_before_s"] >= received["mailbox_last_beat"]
    assert read_phase["completion_not_before_s"] >= (
        read_phase["phase_start_not_before_s"] + read_phase["stitch_service_with_crossings_s"])


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_wafer_vocabulary_capacity_is_local_to_each_reticle():
    from noblewoods.mappers import CapacityError
    from noblewoods.mappers.projections import projection_candidates
    from noblewoods.run import load_hw

    hw = load_hw("fabric_wafer_sram")
    local, sram = hw.memory
    regions = hw.meta["fabric"]["wafer_stitch"]["regions"]
    # The 512 B weight matrix exceeds a single reticle's capacity.
    sram = replace(sram, capacity_bytes=regions * 256)
    hw = replace(hw, memory=[local, sram])
    ops = groups(vocab=32)["lm_head.gemm_epilogue"]
    homes = {a.tensor.name: local if a.tensor.transient else sram for op in ops for a in op.accesses}
    budgets = {local.name: WorkspaceBudget(8192, hw.compute[0].count, 8),
               sram.name: WorkspaceBudget(256, regions, 8)}
    candidates, reason = projection_candidates(ops, hw.compute, hw, homes, local, budgets)
    chosen, = candidates
    assert reason is None and chosen.plan.active_banks == 4
    # This budget covers the sum of the mailbox slices, but no reticle can
    # hold its own logits and maximum.
    assert chosen.plan.reserved_bytes["sram"] <= 8 * regions
    budgets[sram.name] = WorkspaceBudget(8, regions, 8)
    with pytest.raises(CapacityError, match="producer reticle"):
        projection_candidates(ops, hw.compute, hw, homes, local, budgets)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_wafer_vocabulary_preserves_other_sram_residents_at_each_producer():
    from noblewoods.ir import Access, Op, Tensor
    from noblewoods.mappers import CapacityError
    from noblewoods.run import load_hw
    from test_design_accelforge import _evaluate

    hw = load_hw("fabric_wafer_sram", {"tiers.sram.size": "1MiB", "tiers.sram.regions": 128})
    model = config_from_dict(dict(model_type="llama", hidden_size=512, intermediate_size=2048,
                                  num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                                  vocab_size=32, torch_dtype="bfloat16"))
    workload = build_workload(model, Scenario("decode", batch=1, seq_len=4, precision=Precision(weights="bf16")),
                              BuildOptions(sampling_implementation="row_epilogue"))
    ops = [op for op in workload.ops if op.fusion_group == "lm_head.gemm_epilogue"]
    filler = Tensor("filler", "weight", 64 * 9216, "bf16")
    ops.append(Op("other_resident_weight", "vector", "decode", 1, "bf16", (Access(filler, 2),),
                  vector_ops={"add": 1}))
    pin = {a.tensor.name: "sram" for op in ops for a in op.accesses if not a.tensor.transient}
    with pytest.raises(CapacityError, match="one reticle.*after other residents"):
        _evaluate(hw, ops, pin=pin, include_latency=True)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_wafer_complete_vocabulary_rows_route_one_resident_weight_copy():
    from noblewoods.run import load_hw
    from noblewoods.wafer import WaferTraffic
    from test_design_accelforge import _evaluate

    hw = load_hw("fabric_wafer_sram", {
        "tiers.sram.size": "1MiB", "tiers.sram.regions": 128, "tiers.local.size": "256KiB",
        "tiers.local.regions": 64, "tiers.local.active_banks_per_region": 1,
    })
    model = config_from_dict(dict(model_type="llama", hidden_size=8, intermediate_size=12,
                                  num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                                  vocab_size=512, torch_dtype="bfloat16"))
    workload = build_workload(model, Scenario("decode", batch=4, seq_len=4, precision=Precision(weights="bf16")),
                              BuildOptions(sampling_implementation="row_epilogue"))
    ops = [op for op in workload.ops if op.fusion_group == "lm_head.gemm_epilogue"]
    pin = {a.tensor.name: "sram" for op in ops for a in op.accesses if not a.tensor.transient}
    result = _evaluate(hw, ops, pin=pin, include_latency=True)
    kernel, = result.ops
    plan, = kernel.tile_plans.values()
    assert (plan.grid["m"], plan.grid["n"], plan.active_banks) == (4, 1, 4)
    record, = (row for row in result.residency if row.tensor == plan.operands["B"])
    # The weight occupies whole region stripes across the installed reticles.
    stripe = hw.meta["fabric"]["wafer_stitch"]["region_stripe_bytes"]
    assert (record.logical_bytes, record.traffic_bytes) == (8192, 8192)
    assert record.bytes == -(-8192 // stripe) * stripe
    assert "sram" not in plan.reserved_bytes
    mesh = WaferTraffic(hw)
    expected = mesh.mapped_inputs(plan.panels, hw.compute[0].count, {"A", "B"}, ("B",))
    assert kernel.energy_by_component["link:wafer_stitch"] == pytest.approx(sum(mesh.energy(t) for t in expected))
    activation_only = mesh.mapped_inputs(plan.panels, hw.compute[0].count, {"A"}, ())
    assert kernel.energy_by_component["link:wafer_stitch"] > sum(mesh.energy(t) for t in activation_only)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_sharded_sampling_waits_for_the_routed_mailbox(monkeypatch, compact_package_mesh):
    from noblewoods.run import load_hw
    from test_design_accelforge import _evaluate

    ops = groups(vocab=512)["lm_head.gemm_epilogue"]
    pin = {a.tensor.name: "hbm" if a.tensor.cls == "weight" else "sram"
           for op in ops for a in op.accesses if not a.tensor.transient}
    hw = load_hw("fabric_hbm")
    force_sharded_sampling(monkeypatch)
    fast = _evaluate(hw, ops, pin=pin, include_latency=True).ops[0]
    transport = hw.link("hbm_attachment")
    slow_hw = replace(hw, links={**hw.links, transport.name:
                                 replace(transport, write_latency_ns=transport.write_latency_ns + 10000)})
    slow = _evaluate(slow_hw, ops, pin=pin, include_latency=True).ops[0]
    assert len(next(iter(fast.tile_plans.values())).panel_phases) == 2
    assert slow.bytes_by_level == fast.bytes_by_level
    # At least one BF16 projection weight per input feature and vocabulary entry crosses HBM.
    assert fast.bytes_by_level["hbm"] >= 8 * 512 * 2
    assert slow.time_s > fast.time_s
    assert slow.terms_s["memory_completion"] > fast.terms_s.get("memory_completion", 0)
    hbm = {(path["dependency_phase"], path["direction"]) for path in slow.memory_completion["paths"]
           if path["tier"] == "hbm"}
    assert hbm == {(0, "read"), (0, "write"), (1, "read")}
    workers, coordinator = slow.memory_completion["mapped_wave_boundaries"]
    assert workers["completion_not_before_s"] == coordinator["phase_start_not_before_s"]
    assert workers["last_output_beat_not_before_s"] > workers["terminal_compute_release_not_before_s"]
    assert coordinator["terminal_compute_release_not_before_s"] > coordinator["first_wave_input_ready_not_before_s"]
    assert any(read["entry"] and read["role"] == "ShardMax" for read in coordinator["first_wave_reads"])
    assert not any(read["role"] == "Z" for read in workers["first_wave_reads"])
    assert not any(read["role"] == "Decision" for read in coordinator["first_wave_reads"])
    assert {write["role"] for write in workers["last_wave_writes"]} == {"ShardMax"}
    assert all(barrier["materialized_roles"] == ["Z"] and
               barrier["write_to_vector_release_s"] > barrier["bank_vector_service_s"] > 0
               for barrier in workers["post_array_barriers"])
    assert workers["post_array_barriers"]
    unit = hw.unit("vpu")
    slower = replace(unit, vector_rates={**unit.vector_rates, "max": 0.04})
    slower_hw = replace(hw, compute=[slower if original is unit else original for original in hw.compute])
    vector_limited = _evaluate(slower_hw, ops, pin=pin, include_latency=True).ops[0]
    normal, _ = fast.memory_completion["mapped_wave_boundaries"]
    limited, after = vector_limited.memory_completion["mapped_wave_boundaries"]
    assert limited["post_array_barriers"][0]["bank_vector_service_s"] > normal["post_array_barriers"][0]["bank_vector_service_s"]
    assert limited["terminal_compute_release_not_before_s"] > normal["terminal_compute_release_not_before_s"]
    assert after["phase_start_not_before_s"] == limited["completion_not_before_s"]


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.usefixtures("hotspot_default")
@pytest.mark.usefixtures("characterized_test_energy")
def test_weight_conversion_enters_before_the_activation_arrives_but_mac_waits(monkeypatch, compact_package_mesh):
    from noblewoods.run import load_hw
    from test_design_accelforge import _evaluate

    # Two complete 32-column BF16 folds suffice for distinct worker shards.
    ops = groups("int4", vocab=64)["lm_head.gemm_epilogue"]
    pin = {access.tensor.name: "hbm" if access.tensor.cls == "weight" else "sram"
           for op in ops for access in op.accesses if not access.tensor.transient}
    hw = load_hw("fabric_hbm")
    activation_latency_ns = 10_000
    hw = replace(hw, memory=[replace(tier, latency_ns=activation_latency_ns) if tier.name == "sram" else tier
                             for tier in hw.memory])
    force_sharded_sampling(monkeypatch)
    result = _evaluate(hw, ops, pin=pin, include_latency=True)
    kernel, = result.ops
    plan, = kernel.tile_plans.values()
    assert plan.active_banks == 2
    assert kernel.native_gemms == [ops[1].name]
    worker, coordinator = kernel.memory_completion["mapped_wave_boundaries"]
    early = {(record["role"], record["tier"]) for record in worker["first_wave_reads"] if record["entry"]}
    assert early == {("B", "hbm")}
    activations = [record for record in worker["first_wave_reads"] if record["role"] == "A"]
    assert activations and all(record["arithmetic_entry"] and not record["entry"] for record in activations)
    assert {record["tier"] for record in activations} == {"sram"}
    assert worker["first_wave_input_ready_not_before_s"] < worker["first_wave_arithmetic_ready_not_before_s"]
    first_activation = min(record["first_beat_not_before_s"] for record in activations)
    activation_latency_s = activation_latency_ns * 1e-9
    assert worker["first_wave_input_ready_not_before_s"] < activation_latency_s <= first_activation
    assert worker["first_wave_arithmetic_ready_not_before_s"] >= first_activation
    assert worker["post_array_barriers"]
    assert all(record["shard_write_complete_not_before_s"] > first_activation
               for record in worker["post_array_barriers"])
    assert coordinator["phase_start_not_before_s"] > first_activation
    assert coordinator["phase_start_not_before_s"] == worker["completion_not_before_s"]
    thermal = result.thermal_detail
    assert thermal["model"] == "hotspot"
    assert "leakage_feedback" in thermal, thermal.get("reason")
    assert thermal["leakage_feedback"]["status"] == "converged"


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_sharded_sampling_names_the_busiest_vector_class_on_the_bank(monkeypatch):
    from noblewoods.run import load_hw
    from test_design_accelforge import _evaluate

    ops = groups(vocab=512)["lm_head.gemm_epilogue"]
    pin = {a.tensor.name: "hbm" if a.tensor.cls == "weight" else "sram"
           for op in ops for a in op.accesses if not a.tensor.transient}
    hw = load_hw("fabric_hbm")
    matrix, vector = hw.compute
    native_rate = vector.vector_rates["int_shift_left"]
    vector = replace(vector, vector_rates={**vector.vector_rates, "int_shift_left": native_rate / 10_000})
    force_sharded_sampling(monkeypatch)
    kernel = _evaluate(replace(hw, compute=[matrix, vector]), ops, pin=pin).ops[0]

    # Exp range reconstruction issues two exponent shifts per result.
    assert kernel.bound_by == "compute:vpu:int_shift_left"


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("exp_lanes", [1, 8])
def test_joined_sampling_validates_the_vector_unit_that_runs_each_class(exp_lanes, compact_package_mesh):
    from noblewoods.run import load_hw
    from noblewoods.spec import internal_energy_problems
    from test_design_accelforge import _evaluate

    ops = groups(vocab=512)["lm_head.gemm_epilogue"]
    pin = {a.tensor.name: "hbm" if a.tensor.cls == "weight" else "sram"
           for op in ops for a in op.accesses if not a.tensor.transient}
    hw = load_hw("fabric_hbm")
    matrix, vector = hw.compute
    exp = hw.meta["fabric"]["logic"]["vector"]["recipes"]["exp"]
    # Exercise the legacy separate-unit dispatch contract with a legacy unit.
    # The characterized bank instead binds both resources inside one instance.
    vector = replace(vector, vector_instructions={}, vector_resources={}, vector_resource_width={}, clock_pj_per_cycle=0,
                     vector_rates={**vector.vector_rates, "compare": vector.vector_rates["max"],
                                   "convert": vector.vector_rates["float_to_bf16"]},
                     energy_pj_per_vector_op={**vector.energy_pj_per_vector_op,
                                             "convert": vector.energy_pj_per_vector_op["float_to_bf16"]})
    # The separate unit carries only the exponent recipe, so its internal-energy split is that
    # recipe's routed internal share; a split of an operation it lacks is invalid hardware.
    exponent = replace(vector, name="separate_exp", count=exp_lanes,
                       vector_rates={"exp": exp["ideal_results_per_cycle"]},
                       energy_pj_per_vector_op={"exp": exp["dynamic_pj"]},
                       internal_energy_fraction={"energy_pj_per_vector_op:exp": exp["internal_pj"] / exp["dynamic_pj"]})
    for unit in (vector, exponent):
        assert not [key for key, value in unit.internal_energy_fraction.items()
                    if internal_energy_problems(unit, key, value)]
    result = _evaluate(replace(hw, compute=[matrix, vector, exponent]), ops, pin=pin, include_latency=True).ops[0]

    assert result.terms_s["compute:separate_exp"] > 0
    if exp_lanes == matrix.count:
        assert result.tile_plans
    else:
        assert not result.tile_plans
        assert any("'separate_exp' has 1 lanes" in reason for reason in result.mapping_fallbacks.values())
