"""Native split-KV state, routing and shared-ledger regressions."""

from dataclasses import replace
from importlib import import_module
import math

import numpy as np
import pytest

from model_fixtures import COMPACT_DECODER, full_workload
from vlsr.backends import hotspot
from vlsr.ir import Access, Op, Tensor
from vlsr.mappers.accelforge import AccelForgeMapper, accelforge_available
from vlsr.mappers.base import CapacityError, WorkspaceBudget
from vlsr.mappers.split_attention import MERGE_SCANS, build_split_attention
from vlsr.run import load_hw
from vlsr.wafer import WaferTraffic, _routed_edges
from test_design_accelforge import _evaluate, _external_attention_pins, _hardware, _typed_attention
from test_evaluate_helpers import gemm
from thermal_boundary import assert_assumed_boundary

pytestmark = [pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable"),
              pytest.mark.usefixtures("hotspot_default")]


def _direct(ops, *, capacity=8192, tile=12):
    hw = _hardware(count=8)
    local, exchange = hw.memory
    homes = {a.tensor.name: local if a.tensor.transient else exchange for op in ops for a in op.accesses}
    budgets = {local.name: WorkspaceBudget(8192, 8, 8), exchange.name: WorkspaceBudget(capacity, 8, 8)}
    result, reason = build_split_attention(ops, hw.compute[0], hw, homes, local, budgets,
                                          1, tile, exchange)
    assert reason is None
    return result


def test_split_kv_issues_and_merges_complete_tail_shards(monkeypatch):
    from vlsr.mappers.native_plan_cache import NativePlanCache

    ops = _typed_attention(1, 43, depth=8, heads=2)
    result = _direct(ops)
    plan = result.plan
    assert plan.active_banks == 8
    assert plan.grid["key_shards"] == 4
    assert plan.attention_schedule.algorithm == "split_kv"
    intervals = [(b.key_start, b.key_stop) for b in plan.attention_schedule.blocks]
    assert intervals == [(0, 12), (12, 24), (24, 36), (36, 43)]
    assert result.members[0].issued_macs == result.members[2].issued_macs == 2 * 43 * 8
    assert result.members[1].issued_vector_ops == {
        "compare": 94, "add": 94, "exp": 94, "reduce": 86, "div": 16, "fma": 72,
    }
    workers, (maximum,), (reducer,) = plan.panel_phases
    assert plan.exchange_scans == MERGE_SCANS
    mailbox = [phase.operand_traffic_by_level[plan.mailbox_tier] for phase in (maximum, reducer)]
    for role in plan.exchange_operands:
        written = sum(p.repetitions * p.operand_traffic_by_level[plan.mailbox_tier][role].write_bytes for p in workers)
        assert sum(phase[role].read_bytes for phase in mailbox if role in phase) == (
            written * sum(role in scan for scan in plan.exchange_scans))
    assert result.members[1].phase_vector_ops[1:] == (
        {"compare": 8}, {"add": 8, "exp": 8, "fma": 72, "div": 16})
    with pytest.raises(CapacityError, match="split-KV mailbox"):
        _direct(ops, capacity=8)

    hw = _hardware(count=8)
    local, external = hw.memory
    units = (hw.compute[0], hw.compute[1], hw.compute[0])
    budgets = {tier.name: WorkspaceBudget(8192, 8, 8) for tier in hw.memory}
    mapper = AccelForgeMapper()
    calls = []

    def compile_split(members, *args):
        calls.append(tuple(op.name for op in members))
        return (_direct(members),), None

    def cached(members):
        homes = {a.tensor.name: local if a.tensor.transient else external for op in members for a in op.accesses}
        return cache.candidates(mapper, members, units, hw, homes, local, budgets, "attention")

    monkeypatch.setattr(mapper, "group_candidates", compile_split)
    cache = NativePlanCache()
    assert cached(ops) == ((result,), None)
    names = {op.name: f"next.{op.name}" for op in ops}
    renamed = [replace(op, name=names[op.name], deps=tuple(names[dep] for dep in op.deps), accesses=tuple(
        replace(access, tensor=replace(access.tensor, name=(
            "next.second.Alpha" if access.tensor.name == "q" else f"next.{access.tensor.name}")))
        for access in op.accesses)) for op in ops]
    assert cached(renamed) == ((_direct(renamed),), None)
    assert len(calls) == 1


def test_split_log_sum_exp_matches_whole_row_softmax_on_uneven_ranges():
    ops = _typed_attention(1, 43, depth=8, heads=2, causal=True, offset=41)
    result = _direct(ops)
    blocks = result.plan.attention_schedule.blocks
    rng = np.random.default_rng(29)
    scores = rng.normal(size=(2, 43)) * 200
    values = rng.normal(size=(43, 8))
    partial = []
    for block in blocks:
        start, stop = block.key_start, block.key_stop
        region = scores[:, start:stop]
        maximum = region.max(axis=1)
        probabilities = np.exp(region - maximum[:, None])
        partial.append((maximum, probabilities.sum(axis=1), probabilities @ values[start:stop]))
    maximum = np.maximum.reduce([record[0] for record in partial])
    scale = [np.exp(record[0] - maximum) for record in partial]
    denominator = sum(share * record[1] for share, record in zip(scale, partial))
    numerator = sum(share[:, None] * record[2] for share, record in zip(scale, partial))
    valid = scores[:, :42]
    weights = np.exp(valid - valid.max(axis=1)[:, None])
    np.testing.assert_allclose(numerator / denominator[:, None], (weights @ values[:42]) / weights.sum(axis=1)[:, None],
                               rtol=1e-12, atol=1e-12)


def _fixed_split(monkeypatch, keys):
    normal = AccelForgeMapper.group_candidates

    def split(self, *args):
        plans, reason = normal(self, *args)
        return tuple(group for group in plans
                     if group.plan.attention_schedule.algorithm == "split_kv" and group.plan.tile["key"] == keys), reason

    monkeypatch.setattr(AccelForgeMapper, "group_candidates", split)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_energy")
def test_split_kv_mailbox_uses_hbm_controller_and_common_energy_ledger(monkeypatch, compact_package_mesh):
    # Two complete 64-key folds per head exercise both mailbox scans.
    depth, heads = 16, 2
    ops = _typed_attention(1, 128, depth=depth, heads=heads)
    pin = {name: "hbm" for name in _external_attention_pins(ops)}
    hw = load_hw("fabric_hbm")
    _fixed_split(monkeypatch, 64)
    result = _evaluate(hw, ops, pin=pin, include_latency=True)
    base, = result.ops
    plan, = base.tile_plans.values()
    assert plan.mailbox_tier == "hbm"
    assert plan.active_banks == 4
    assert base.native_gemms == [ops[0].name, ops[2].name]
    barrier, maximum, merge = base.memory_completion["mapped_wave_boundaries"]
    assert barrier["completion_not_before_s"] == maximum["phase_start_not_before_s"]
    assert maximum["completion_not_before_s"] == merge["phase_start_not_before_s"]
    assert {path["role"] for path in maximum["first_wave_reads"]} == {"PartialMax"}
    assert {path["role"] for path in merge["first_wave_reads"]} == set(plan.exchange_operands)
    assert {path["role"] for path in barrier["last_wave_writes"]} == set(plan.exchange_operands)
    for paths in (barrier["last_wave_writes"], maximum["first_wave_reads"], merge["first_wave_reads"]):
        assert {path["tier"] for path in paths} == {"hbm"}

    # Each head and key partition writes a BF16 maximum, sum and depth-wide
    # numerator. The maximum crosses HBM twice, once in each scan.
    hbm = next(level for level in hw.memory if level.name == "hbm")
    burst = hbm.access_granularity_bytes
    values_per_record = {"PartialMax": 1, "PartialSum": 1, "PartialOutput": depth}
    for role, values in values_per_record.items():
        written = heads * 2 * math.ceil(values * 2 / burst) * burst
        traffic = base.mapped_traffic["hbm"][plan.operands[role]]
        assert traffic.write_bytes == written
        assert traffic.read_bytes == (2 if role == "PartialMax" else 1) * written

    transport = hw.link("hbm_attachment")
    slowed = replace(hw, links={**hw.links, transport.name: replace(transport, latency_ns=transport.latency_ns + 10000)})
    slow_result = _evaluate(slowed, ops, pin=pin, include_latency=True)
    slow, = slow_result.ops
    assert slow.mapped_traffic == base.mapped_traffic
    assert slow.time_s > base.time_s
    assert slow.terms_s["memory_completion"] > base.terms_s.get("memory_completion", 0)
    for report in (result, slow_result):
        thermal = report.thermal_detail
        assert thermal["model"] == "hotspot"
        assert "leakage_feedback" in thermal, thermal.get("reason")
        assert thermal["leakage_feedback"]["status"] == "converged"
        ledger = thermal["energy_balance"]
        assert ledger["mapped_stage_j_installed"] + ledger["pipeline_bubble_static_j_installed"] == pytest.approx(
            report.system_energy_j, rel=1e-12)


def test_split_kv_mesh_carries_each_shard_state_in_scan_order(monkeypatch):
    ops = _typed_attention(1, 128, depth=16, heads=2)
    pin = {name: "sram" for name in _external_attention_pins(ops)}
    hw = load_hw("fabric_wafer_sram")
    _fixed_split(monkeypatch, 64)
    result = _evaluate(hw, ops, pin=pin, include_latency=True)
    kernel, = result.ops
    plan, = kernel.tile_plans.values()
    assert plan.mailbox_tier == "sram" and plan.active_banks == 4
    wafer = WaferTraffic(hw)
    first, second = wafer._mailbox_streams(plan, hw.compute[0].count)
    assert first[0] == ("PartialMax",)
    assert second[0] == plan.exchange_operands
    assert [node for node, _ in first[1]] == [node for node, _ in second[1]] == wafer.nodes[:4]
    packets = tuple(wafer.mailbox(plan, hw.compute[0].count))
    assert packets[0].seconds > 0 and packets[1].seconds > packets[0].seconds
    for index, packet in enumerate(packets, 1):
        assert math.isclose(packet.seconds, kernel.memory_completion["mapped_wave_boundaries"][index]["stitch_service_s"])
    assert kernel.energy_by_component["link:wafer_stitch"] == pytest.approx(
        sum(path["energy_j"] for path in result.path_costs.values()))

    # Cohorts have independent query values. Only workers over different
    # key partitions of the same cohort can share a multicast.
    query_packets, sources = wafer.split_query_delivery(plan, hw.compute[0].count)
    packets, = query_packets.values()
    transfer = wafer._schedule(packets)
    query = plan.panel_phases[0][0].resident_reads["Q"]
    expected = wafer._schedule(wafer._striped_messages((
        ((wafer.nodes[0], wafer.nodes[2]), query),
        ((wafer.nodes[1], wafer.nodes[3]), query),
    )))
    assert transfer == expected
    wave, = sources["sram"].values()
    assert len(wave) == len(wafer.nodes)
    assert all(access[plan.operands["Q"]].read_bytes == 2 * query / len(wave) for access in wave.values())
    copies = tuple(wafer.mapped_inputs(plan.panel_phases[0], hw.compute[0].count, {"Q"}, ()))
    assert sum(b for b, _ in transfer.edge_usage.values()) < sum(
        b for copy in copies for b, _ in copy.edge_usage.values())


def test_projection_gemv_activity_reports_tiling_and_installed_utilization():
    hw = load_hw("fabric_wafer_sram")
    op = gemm("projection", 1, 64, 32)
    result = _evaluate(hw, [op], pin={a.tensor.name: "sram" for a in op.accesses})
    kernel, = result.ops
    activity = result.provenance["projection_gemv_activity"]
    plan, = kernel.tile_plans.values()
    assert activity["column_tiled_kernels"] == int(plan.grid["n"] > 1)
    assert activity["single_wave_kernels"] == plan.waves == 1
    peak = hw.compute[0].peak_macs_per_s(op.compute_fmt)
    assert activity["issued_macs_per_rank"] == op.flops / 2
    assert activity["installed_utilization"] == pytest.approx(
        activity["issued_macs_per_rank"] / (peak * activity["array_seconds_per_rank"]))
    assert activity["installed_utilization"] < activity["occupied_bank_utilization"]
    local, backing = hw.memory
    homes = {a.tensor.name: backing for a in op.accesses}
    candidates, reason = AccelForgeMapper().plan_candidates(
        op, hw.compute[0], hw, homes, {local.name: WorkspaceBudget(16384, hw.compute[0].count, 8)})
    assert reason is None
    assert any(candidate.plan.grid["n"] > 1 for candidate in candidates)


def test_wafer_prefill_and_split_decode_use_the_same_packed_cache_owners(monkeypatch):
    hw = load_hw("fabric_wafer_sram")
    keys, depth = 128, 16
    cache = Tensor("packed_kv", "kv_cache", 2 * keys * depth * 2, "bf16")

    def group(prefix, queries, phase):
        result = []
        for op in _typed_attention(queries, keys, depth=depth, causal=True, offset=keys - queries):
            accesses = tuple(replace(a, tensor=cache if a.tensor.name in ("k", "v")
                                     else replace(a.tensor, name=f"{prefix}.{a.tensor.name}")) for a in op.accesses)
            reduction = replace(op.softmax_reduction, kv_layout="packed") if op.softmax_reduction else None
            result.append(replace(op, name=f"{prefix}.{op.name}", phase=phase, accesses=accesses,
                                  fusion_group=f"{prefix}.attention", softmax_reduction=reduction,
                                  deps=tuple(f"{prefix}.{dep}" for dep in op.deps)))
        return result

    normal = AccelForgeMapper.group_candidates

    def requested(self, ops, *args):
        candidates, reason = normal(self, ops, *args)
        algorithm = "full_row" if ops[-1].phase == "prefill" else "split_kv"
        return tuple(group for group in candidates if group.plan.attention_schedule.algorithm == algorithm
                     and (algorithm == "full_row" or group.plan.tile["key"] == 64)), reason

    monkeypatch.setattr(AccelForgeMapper, "group_candidates", requested)
    ops = group("prefill", 2, "prefill") + group("decode", 1, "decode")
    pin = {a.tensor.name: "sram" for op in ops for a in op.accesses if not a.tensor.transient}
    report = _evaluate(hw, ops, pin=pin, include_latency=True)
    record, = (entry for entry in report.residency if entry.tensor == cache.name)
    assert (record.logical_bytes or record.bytes) == cache.bytes
    mesh = WaferTraffic(hw)
    mesh.place_cache((ops[:3], ops[3:]), report.residency)
    for op, split in zip(report.ops, (False, True)):
        plan, = op.tile_plans.values()
        packets, sources = mesh.cache_delivery(plan, hw.compute[0].count)
        transfers = tuple(mesh._schedule(wave) for wave in packets.values())
        # Both plans read from the same owners even where their panels differ.
        layout = mesh.cache_layouts[cache.name]
        nodes = tuple(mesh.nodes)

        def distance(key):
            owner = nodes[key // layout.block_keys]
            recipient = nodes[int(split and key >= keys // 2)]
            return len(_routed_edges(owner, recipient, nodes))
        expected = sum(distance(key) * 2 * depth * 2 for key in range(keys))
        assert sum(payload for transfer in transfers for payload, _ in transfer.edge_usage.values()) == expected
        assert sum(entry[cache.name].read_bytes for wave in sources["sram"].values()
                   for entry in wave.values()) == cache.bytes
        link_floor = sum(max((seconds for _, seconds in transfer.edge_usage.values()), default=0)
                         for transfer in transfers)
        assert op.terms_s["link:wafer_stitch"] >= link_floor


def _packed_attention(keys, depth):
    cache = Tensor("packed_kv", "kv_cache", keys * depth * 2 * 2, "bf16")
    return [
        replace(op, accesses=tuple(replace(a, tensor=cache) if a.tensor.name in ("k", "v") else a for a in op.accesses),
                softmax_reduction=replace(op.softmax_reduction, kv_layout="packed") if op.softmax_reduction else None)
        for op in _typed_attention(1, keys, depth=depth)
    ]


def test_one_wafer_source_read_serves_both_query_cohorts(monkeypatch):
    from vlsr.mappers.attention import build_attention

    keys, depth, heads = 8, 16, 4
    cache = Tensor("packed_kv", "kv_cache", keys * depth * 4, "bf16")
    ops = _typed_attention(1, keys, depth=depth, heads=heads)
    qk, softmax, pv = ops
    qk = replace(qk, m=heads, count=1,
                 accesses=(qk.accesses[0], Access(cache, cache.bytes / 2), qk.accesses[2]))
    pv = replace(pv, m=heads, count=1,
                 accesses=(pv.accesses[0], Access(cache, cache.bytes / 2), pv.accesses[2]))
    mask = replace(softmax.softmax_reduction, query_heads_per_kv=heads, kv_layout="packed")
    softmax = replace(softmax, m=heads, count=1, softmax_reduction=mask)
    ops = (qk, softmax, pv)

    def two_cohorts(self, members, units, hw, homes, local, budgets, kind):
        result, reason = build_attention(members, units[0], hw, homes, local, budgets[local.name], head_tile=2)
        assert result is not None, reason
        return (result,), None

    monkeypatch.setattr(AccelForgeMapper, "group_candidates", two_cohorts)
    hw = load_hw("fabric_wafer_sram")
    pin = {name: "sram" for name in _external_attention_pins(ops)}
    report = _evaluate(hw, ops, pin=pin, include_latency=True)
    kernel, = report.ops
    plan, = kernel.tile_plans.values()
    assert plan.active_banks == 2
    mesh = WaferTraffic(hw)
    mesh.place_cache((ops,), report.residency, operations=ops)
    packets, sources = mesh.cache_delivery(plan, hw.compute[0].count)
    assert all(len(destinations) == 2 for wave in packets.values() for _, destinations, _ in wave)
    assert sum(amount for wave in packets.values() for _, _, amount in wave) == cache.bytes
    assert sum(access[cache.name].read_bytes for wave in sources["sram"].values()
               for access in wave.values()) == cache.bytes
    assert kernel.mapped_traffic["sram"][cache.name].read_bytes == cache.bytes


def test_wafer_stripes_cache_when_a_standalone_gemm_reads_it():
    hw = load_hw("fabric_wafer_sram")
    ops = _packed_attention(32, 1)
    cache = ops[0].accesses[1].tensor
    reader = gemm("cache_reader", 1, 1, int(cache.bytes / 2), w=cache)
    cached, weights, output = reader.accesses
    reader = replace(reader, deps=(ops[-1].name,),
                     accesses=(cached, replace(weights, tensor=replace(weights.tensor, cls="weight")), output))
    ops.append(reader)
    pin = {a.tensor.name: "sram" for op in ops for a in op.accesses if not a.tensor.transient}
    report = _evaluate(hw, ops, pin=pin, include_latency=True)
    mesh = WaferTraffic(hw)
    mesh.place_cache((ops[:-1],), report.residency, operations=ops)
    assert cache.name not in mesh.cache_layouts
    attention, gemm_result = report.ops
    plan, = gemm_result.tile_plans.values()
    assert plan.active_banks == 1
    assert gemm_result.mapped_traffic["sram"][cache.name].read_bytes == cache.bytes
    assert attention.terms_s["link:wafer_stitch"] > 0
    assert gemm_result.terms_s["link:wafer_stitch"] > 0


def test_wafer_routes_cache_when_attention_fusion_is_disabled():
    hw = load_hw("fabric_wafer_sram")
    hw = replace(hw, fusion=replace(hw.fusion, patterns=("none",)))
    ops = _packed_attention(32, 1)
    cache = ops[0].accesses[1].tensor
    pin = {name: "sram" for name in _external_attention_pins(ops)}
    report = _evaluate(hw, ops, pin=pin, include_latency=True)
    assert len(report.ops) == len(ops)
    mesh = WaferTraffic(hw)
    for kernel in (report.ops[0], report.ops[-1]):
        plan, = kernel.tile_plans.values()
        assert kernel.mapped_traffic["sram"][cache.name].read_bytes > 0
        transfers = mesh.mapped_inputs(plan.panels, hw.compute[0].count, plan.operands, plan.shared_input_roles)
        assert kernel.terms_s["link:wafer_stitch"] == pytest.approx(sum(transfer.seconds for transfer in transfers))


@pytest.mark.parametrize("peer_residence", [False, True])
def test_wafer_rejects_a_cache_owner_that_overfills_one_reticle(peer_residence):
    hw = load_hw("fabric_wafer_sram")
    tier = hw.memory[1]
    stripe = hw.meta["fabric"]["wafer_stitch"]["region_stripe_bytes"]
    occupied = tier.capacity_bytes - 3 * stripe
    ops = _packed_attention(1, 16)
    peer = {tier.name: occupied} if peer_residence else {}
    if not peer_residence:
        operand = Tensor("striped_occupant", "activation", occupied, "bf16")
        ops.insert(0, Op("occupant_read", "vector", "prefill", 1, "bf16", (Access(operand, 2),), vector_ops={"add": 1}))
    pin = {a.tensor.name: tier.name for op in ops for a in op.accesses if not a.tensor.transient}
    with pytest.raises(CapacityError, match="busiest reticle"):
        _evaluate(hw, ops, pin=pin, include_latency=True, _pool_reserved_bytes=peer)


def test_wafer_regional_ports_charge_cache_mailbox_and_output_at_their_owners(monkeypatch):
    evaluator = import_module("vlsr.evaluate")
    original = evaluator._kernel_terms
    observed = []

    def capture(hw, kernel, *args, **kwargs):
        if kernel.ordered_memory and kernel.tile_plans:
            plan, = kernel.tile_plans.values()
            tier = plan.mailbox_tier
            producer = kernel.ordered_memory[0]
            _, _, (read_runs,) = producer.banked_memory_accesses[tier]
            query = plan.operands["Q"]
            query_source_bytes = sum(per_tensor[query].read_bytes * count for per_tensor, count in read_runs
                                     if query in per_tensor)
            first = plan.panel_phases[0][0]
            assert query_source_bytes == first.resident_reads["Q"] * first.repetitions
            for phase in (kernel.ordered_memory[0], kernel.ordered_memory[-1]):
                _, _, (entries,) = phase.banked_memory_accesses[tier]
                tracked = sum(item.write_bytes * count for per_tensor, count in entries
                              for item in per_tensor.values())
                committed = sum(item.write_bytes for item in phase.access[tier].values())
                observed.append((tracked, committed))
        return original(hw, kernel, *args, **kwargs)

    ops = _packed_attention(128, 16)
    pin = {name: "sram" for name in _external_attention_pins(ops)}
    _fixed_split(monkeypatch, 64)
    monkeypatch.setattr(evaluator, "_kernel_terms", capture)
    _evaluate(load_hw("fabric_wafer_sram"), ops, pin=pin, include_latency=True)
    assert observed and all(tracked == committed > 0 for tracked, committed in observed)



def _headed_cache_call(tag, heads, fraction, depth=128):
    from test_evaluate_helpers import wl_of

    sram = next(tier for tier in load_hw("fabric_wafer_sram").memory if tier.name == "sram")
    keys = int(fraction * sram.capacity_bytes // (heads * depth * 2 * 2))
    cache = Tensor(f"kv_{tag}", "kv_cache", heads * keys * depth * 2 * 2, "bf16")
    ops = [replace(op, accesses=tuple(replace(a, tensor=cache) if a.tensor.name in ("k", "v") else a
                                      for a in op.accesses),
                   softmax_reduction=replace(op.softmax_reduction, kv_layout="packed") if op.softmax_reduction else None)
           for op in _typed_attention(1, keys, depth=depth, heads=heads)]
    return wl_of(ops), [{"tensor": name, "level": "sram"} for name in ("q", cache.name, "o")], cache


def _headed_cache_stage(tmp_path, tag, heads, fraction, depth=128):
    from vlsr.run import save_workload

    workload, rules, cache = _headed_cache_call(tag, heads, fraction, depth)
    path = tmp_path / f"attention_{tag}.json"
    save_workload(workload, path)
    return {"name": tag, "pool": "wafer", "workload": {"model": str(path)}, "placement": rules}, cache


# The refused case stops on capacity before any thermal solve, so only the admitted cases need HotSpot.
needs_hotspot = pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")


@pytest.mark.parametrize("first, second, fits", [
    ((40, 0.38), (40, 0.38), False),   # both caches own reticles 0..39
    pytest.param((40, 0.38), (20, 0.40), True, marks=needs_hotspot),    # the second cache covers all sixty reticles
    pytest.param((40, 0.30), (40, 0.30), True, marks=needs_hotspot),    # shared owners with room to spare
])
def test_wafer_pool_charges_co_resident_caches_on_their_owner_reticles(tmp_path, capsys, first, second, fits):
    from vlsr.design import evaluate_config
    from vlsr.wafer import WaferTraffic

    hw = load_hw("fabric_wafer_sram")
    regions = len(WaferTraffic(hw).nodes)
    per_reticle = next(tier for tier in hw.memory if tier.name == "sram").capacity_bytes / regions
    stages, owners = [], {}
    for tag, (heads, fraction) in zip("ab", (first, second)):
        stage, cache = _headed_cache_stage(tmp_path, tag, heads, fraction)
        stages.append(stage)
        # Forty heads leave one whole-head block on each of reticles 0..39.
        # Twenty heads leave three blocks per head across all sixty reticles.
        owners[tag] = ([cache.bytes / heads if region < heads else 0.0 for region in range(regions)]
                       if regions // heads == 1 else [cache.bytes / regions] * regions)
    busiest = max(a + b for a, b in zip(owners["a"], owners["b"]))
    assert (busiest <= per_reticle) == fits
    # The tier-wide sum fits in every case, so per-reticle placement alone decides.
    assert sum(owners["a"]) + sum(owners["b"]) < 0.8 * per_reticle * regions
    cfg = {"pools": {"wafer": {"hardware": "fabric_wafer_sram", "parallelism": {"tp": 1}}},
           "stages": stages, "schedule": {"policy": "mixed", "requests": {"a": 1, "b": 1}},
           "options": {"exclude_terms": ["thermal"]}}
    if not fits:
        with pytest.raises(CapacityError, match="busiest reticle"):
            evaluate_config(cfg)
        return
    result = evaluate_config(cfg, detail=True)
    # The co-resident caches' joint heat is not solved, so the mix publishes under the assumed package
    # boundary. Thermal is excluded here, so no stage package margin is claimed.
    assert_assumed_boundary(result["thermal"], [stage["constraints"].get("thermal") for stage in result["stages"]
                                                if stage["calls_per_request"]])
    assert result["results"]["feasible"] is True
    assert result["results"]["metrics_scope"] == "assumed package boundary"
    assert result["results"]["tokens_per_s"] == (
        result["results"]["tokens_per_request"] / result["schedule"]["throughput_interval_s"])
    assert all(stage["feasible"] is True for stage in result["stages"])
    stage_peaks = []
    for stage, peer in (("a", "b"), ("b", "a")):
        detail = result["detail"][stage]
        assert list(detail["options"]["pool_reserved_regions"]["sram"]) == pytest.approx(owners[peer], rel=1e-4)
        record = next(r for r in detail["residency"] if r["cls"] == "kv_cache")
        assert list(record["region_bytes"]) == pytest.approx(owners[stage], rel=1e-4)
        row = next(row for row in result["stages"] if row["name"] == stage)["constraints"]["capacity_bytes"]["sram"]
        assert row["reticle_total"] == per_reticle
        buffers = (row["reserved_staging"] + row["reserved_scratch"]) / regions
        assert row["busiest_reticle"] == pytest.approx(busiest + buffers, rel=1e-4)
        stage_peaks.append(row["busiest_reticle"])
    pool = result["schedule"]["shared_pool_capacity"]["wafer"]["sram"]
    assert pool["busiest_reticle_bytes"] == max(stage_peaks) <= pool["reticle_capacity_bytes"] == per_reticle

    # The console reports the same fullest reticle as the JSON.
    from vlsr.cli import main
    import yaml

    path = tmp_path / "serving.yaml"
    path.write_text(yaml.safe_dump(cfg))
    capsys.readouterr()
    assert main(["design", str(path)]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines()
                if line.strip().startswith("sram") and "resident +" in line and "workspace" in line)
    assert line.endswith(f"busiest reticle {pool['busiest_reticle_bytes'] / 2**20:.2f} / {per_reticle / 2**20:.2f}")


@pytest.mark.parametrize("variant, peer, fits", [(0.38, 0.38, False), (0.30, 0.30, True)])
def test_wafer_pool_holds_the_largest_cache_shape_on_its_owner_reticles(variant, peer, fits):
    from vlsr.evaluate import evaluate
    from vlsr.pool_residency import plan_pool_residence

    small, rules_a, _ = _headed_cache_call("a", 40, 0.10)
    large, _, _ = _headed_cache_call("a", 40, variant)
    other, rules_b, _ = _headed_cache_call("b", 40, peer)
    # The joined attention kernel of the native mapper owns the packed layout.
    policy = {"mapper": "accelforge", "include_latency": True, "exclude_terms": ("thermal",)}
    plan = plan_pool_residence(load_hw("fabric_wafer_sram"), {"a": (small, rules_a), "b": (other, rules_b)}, policy,
                               variants=[("a", (large, rules_a))])
    options = plan.options("a", small, rules_a, policy)
    # The current call is small, but its cache keeps room for the larger shape on the shared owners.
    regions = options["_pool_reserved_regions"]["sram"]
    sram = next(tier for tier in load_hw("fabric_wafer_sram").memory if tier.name == "sram")
    held = (variant - 0.10 + peer) * sram.capacity_bytes / 40
    assert regions[:40] == pytest.approx([held] * 40, rel=1e-4) and max(regions[40:]) < 1e-3 * held
    if fits:
        assert evaluate(load_hw("fabric_wafer_sram"), small, placement=rules_a, **options).feasible
    else:
        with pytest.raises(CapacityError, match="busiest reticle"):
            evaluate(load_hw("fabric_wafer_sram"), small, placement=rules_a, **options)


def test_wafer_native_workspace_budget_excludes_peer_bytes_on_the_busiest_reticle(monkeypatch):
    from vlsr.evaluate import evaluate
    from vlsr.pool_residency import plan_pool_residence

    budgets = []
    original = AccelForgeMapper.group_candidates

    def observe(self, members, units, hw, homes, local, budget, kind):
        budgets.append(budget["sram"].bytes_per_bank)
        return original(self, members, units, hw, homes, local, budget, kind)

    monkeypatch.setattr(AccelForgeMapper, "group_candidates", observe)
    hw = load_hw("fabric_wafer_sram")
    stages = {tag: _headed_cache_call(tag, 40, 0.30)[:2] for tag in "ab"}
    policy = {"mapper": "accelforge", "include_latency": True}
    plan = plan_pool_residence(hw, stages, policy)
    options = plan.options("a", *stages["a"], policy)
    evaluate(hw, stages["a"][0], placement=stages["a"][1], **options)
    # The logic temperature fixed point maps once per trial, so the even evaluation starts here.
    start = len(budgets)
    even = {key: value for key, value in options.items() if key != "_pool_reserved_regions"}
    evaluate(hw, stages["a"][0], placement=stages["a"][1], **even)
    # The peer cache shares the owner reticles, so less bank workspace remains there.
    assert budgets[0] < budgets[start]


def test_attention_split_option_removes_only_split_kv_schedules(monkeypatch):
    ops = _typed_attention(1, 256, depth=16, heads=2)
    pin = {name: "hbm" for name in _external_attention_pins(ops)}
    hw = load_hw("fabric_hbm")
    normal = AccelForgeMapper.group_candidates
    offered = []

    def record(self, *args):
        plans, reason = normal(self, *args)
        offered.append({group.plan.attention_schedule.algorithm for group in plans})
        return plans, reason

    monkeypatch.setattr(AccelForgeMapper, "group_candidates", record)
    algorithms = {}
    for choice in ("auto", "disabled"):
        offered.clear()
        result = _evaluate(hw, ops, pin=pin, mapper_options={"attention_split": choice})
        # The logic temperature fixed point maps once per trial; every trial offers one candidate set.
        algorithms[choice], = {frozenset(algorithm) for algorithm in offered}
        assert result.options["mapper_options"] == {"attention_split": choice}
        plan, = result.ops[0].tile_plans.values()
        assert plan.attention_schedule.algorithm in algorithms[choice]
    assert "split_kv" in algorithms["auto"]
    assert algorithms["disabled"] == algorithms["auto"] - {"split_kv"}
    with pytest.raises(Exception, match="attention_split must be one of auto, disabled"):
        AccelForgeMapper(attention_split="never")


def test_attention_split_option_is_validated_and_reported(tmp_path, capsys, full_workload):
    import json

    import yaml

    from vlsr.cli import main
    from vlsr.design import evaluate_config

    from pathlib import Path

    examples = Path(__file__).resolve().parents[1] / "examples"
    base = yaml.safe_load((examples / "design" / "wafer_decode.yaml").read_text())
    base["workload"]["model"] = str(examples / "models" / "Llama-3.2-1B.config.json" if full_workload else COMPACT_DECODER)
    base["workload"]["context"] = 1024 if full_workload else 32
    base.setdefault("options", {})["mapper_options"] = {"attention_split": "sometimes"}
    base["options"]["exclude_terms"] = ["thermal"]
    with pytest.raises(ValueError, match="options.mapper_options.attention_split must be one of auto, disabled"):
        evaluate_config(base)
    base["options"]["mapper_options"] = yaml.safe_load("attention_split: off")
    with pytest.raises(ValueError, match="not False .YAML reads an unquoted off or no as false"):
        evaluate_config(base)
    base["options"]["mapper_options"] = {"attention_split": "disabled"}
    path = tmp_path / "disabled.yaml"
    path.write_text(yaml.safe_dump(base))
    capsys.readouterr()
    assert main(["design", str(path), "--json-out", str(tmp_path / "disabled.json")]) == 0
    out = capsys.readouterr().out
    result = json.loads((tmp_path / "disabled.json").read_text())
    mapping = result["constraints"]["mapping"]
    assert mapping["attention_split"] == "disabled"
    assert mapping["native_split_attention_groups"] == 0
    assert mapping["native_attention_groups"] > 0
    assert "not searched (mapper option attention_split: disabled)" in out

    # The command-line override takes the same validation and reporting path.
    base["options"].pop("mapper_options")
    plain = tmp_path / "plain.yaml"
    plain.write_text(yaml.safe_dump(base))
    capsys.readouterr()
    assert main(["design", str(plain), "--mapper-option", "attention_split=disabled",
                 "--json-out", str(tmp_path / "flag.json")]) == 0
    flagged = capsys.readouterr().out
    flag_result = json.loads((tmp_path / "flag.json").read_text())
    assert flag_result["constraints"]["mapping"] == mapping
    assert "not searched (mapper option attention_split: disabled)" in flagged
    # Both runs record the options they used; only the flag run names an override.
    assert flag_result["options"] == result["options"]
    assert result["option_overrides"] == {}
    assert flag_result["option_overrides"] == {"mapper_options": {"attention_split": "disabled"}}
    assert "Command-line options  mapper_options: attention_split=disabled" in flagged
    assert "Command-line options" not in out
    assert main(["design", str(plain), "--mapper-option", "attention_split=sometimes"]) == 2
    assert "options.mapper_options.attention_split must be one of auto, disabled" in capsys.readouterr().err
