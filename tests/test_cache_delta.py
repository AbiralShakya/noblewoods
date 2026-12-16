"""Ordered cache demand at the physical and public design boundaries."""
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cache_reference import replay

from noblewoods.cache_stream import Affine, AffineAnalysisTimeout, AffineCounterError, Demand, Scan
from noblewoods import cache_stream
from noblewoods.cache_traffic import BUDGET_EXHAUSTED, QUERY_OVER_BUDGET, CacheAccounting
from noblewoods.design import _read_mapping, evaluate_config, inspect_config
from noblewoods.dram_timing import memory_access_directions
from noblewoods.ir import Access, AddressSpan, Op, Tensor, Workload
from noblewoods.mappers.base import LevelTraffic
from noblewoods.physical_floor import Boundaries
from noblewoods.spec import MemoryLevel


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "examples/design/on_die_tagged_cache.yaml"
needs_engine = pytest.mark.skipif(not os.environ.get("NOBLEWOODS_HAYSTACK"),
                                  reason="requires the pinned HayStack executable")


def organization(line, ways, backing="backing", **options):
    return dict(line_bytes=line, ways=ways, banks=1, slices=1, next_tier=backing, replacement="lru",
                inclusivity="non_inclusive", write_policy="write_back", write_allocate=True, **options)


def ledger_for(line, tensor, backing):
    tagged = MemoryLevel("tagged", 8 * line, 32e9, 2, kind="cache", access_granularity_bytes=line,
                         cache=organization(line, 8, backing.name))
    return CacheAccounting(SimpleNamespace(memory=[tagged, backing]), {tensor.name: tensor})


def test_independent_cache_lines_never_round_as_one_contiguous_burst():
    rng = random.Random(1101)
    for line, burst, write, run_length in product((8, 16, 32, 64, 128), (16, 32, 64), (False, True), range(2, 7)):
        check_independent_lines(line, burst, rng.sample(range(41), run_length), write)


def check_independent_lines(line, burst, locations, write):
    backing = MemoryLevel("backing", 8192, 32e9, 4, dram_timing={
        "organization": {"burst_bytes": burst, "pseudochannels_per_instance": 1}, "instances": 1,
    })
    tensor = Tensor("x", "weight", backing.capacity_bytes, "int8")
    direction = "write" if write else "read"
    amounts = {direction + "_bytes": len(locations) * line}
    spans = tuple(AddressSpan("x", address * line, line, direction) for address in locations)
    op = Op("ordered", "vector", "decode", 1, "int8", (Access(tensor, **amounts),), ordered_spans=spans)
    counter = len(locations)
    with patch("noblewoods.cache_traffic.count_affine", return_value=(Demand("x", write, counter, counter, 0,
                                                                             counter * line),)):
        result, _ = ledger_for(line, tensor, backing).apply(
            op, {"backing": {"x": LevelTraffic(**amounts)}}, record=True)
    access = result["backing"]["x"]
    (_, billed), = memory_access_directions(backing, [access])
    # The model does not merge blocking transfers even if two lines happen
    # to fall in the same physical burst.
    addresses = {byte // burst for address in locations for byte in range(address * line, (address + 1) * line)}
    expected = counter * max(line, burst)
    assert billed.read_bytes == expected >= len(addresses) * burst
    assert billed.write_bytes == (expected if write else 0)


def test_backing_floor_never_exceeds_distinct_ordered_bytes():
    rng = random.Random(1402)
    for run_length in range(1, 6):
        for _ in range(32):
            spans = tuple(AddressSpan("x", rng.randint(50, 100), rng.randint(1, 16),
                                      rng.choice(("read", "write")), rng.randint(1, 5), rng.randint(-8, 8))
                          for _ in range(run_length))
            check_ordered_floor(spans)


def check_ordered_floor(spans):
    tensor = Tensor("x", "weight", 256, "int8")
    unique = {"read": set(), "write": set()}
    amounts = {"read": 0, "write": 0}
    for span in spans:
        amounts[span.direction] += span.count * span.size_bytes
        for k in range(span.count):
            offset = span.offset_bytes + k * span.stride_bytes
            unique[span.direction].update(range(offset, offset + span.size_bytes))
    op = Op("ordered", "vector", "decode", 1, "int8", (Access(tensor, amounts["read"], amounts["write"]),),
            ordered_spans=spans)
    floor = Boundaries()
    floor.record(op, {"x": SimpleNamespace(name="backing")}, frozenset(), frozenset(), False)
    count = floor.extents["backing", "x"]
    assert count.read_bytes <= len(unique["read"])
    assert count.write_bytes <= len(unique["write"])
    if len(spans) == 1:
        assert count.read_bytes == len(unique["read"])
        assert count.write_bytes == len(unique["write"])


def test_affine_budget_bounds_search_and_selected_analysis_independently(monkeypatch):
    backing = MemoryLevel("backing", 128, 4e9, 1)
    tensor = Tensor("x", "weight", 64, "int8")
    ledger = ledger_for(8, tensor, backing)
    op = Op("ordered", "vector", "decode", 1, "int8", (Access(tensor, read_bytes=24),),
            ordered_spans=(AddressSpan("x", 0, 8, "read", count=3),))
    demand = {"backing": {"x": LevelTraffic(read_bytes=24)}}
    calls = []

    def timeout(*args, **kwargs):
        # Each refused query charges 30 projected seconds, more than either whole-call budget.
        calls.append(1)
        cache_stream.analysis_budget.get().remaining -= 30
        raise AffineAnalysisTimeout("test query timeout")

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", timeout)
    monkeypatch.setattr("noblewoods.cache_traffic._engine", lambda: "haystack")
    for record in (False, False, True, True):
        traffic, _ = ledger.apply(op, demand, record=record)
        assert traffic["tagged"]["x"].read_bytes == 24
        assert traffic["backing"]["x"].independent_lines == ((8, 3, 0),)
    report = ledger.report()["tagged"]
    assert report["candidate_analysis_timeouts"] == report["analysis_timeouts"] == 1
    assert not report["uncovered_reasons"]
    assert report["affine_windows"] == {"eligible": 2, "bounded": 2}
    assert report["bounded_reasons"] == {QUERY_OVER_BUDGET: 1, BUDGET_EXHAUSTED: 1}
    assert report["bounded_analysis"]["backing_bytes_lower"] == 8
    assert report["bounded_analysis"]["backing_bytes_upper"] == 48
    assert report["by_tensor_class"]["weight"]["read_hits"] == 0
    assert len(calls) == 2


def test_affine_line_demands_match_small_enumerated_spans():
    from noblewoods.cache_stream import Affine, Repeat, Scan, affine_line_demand

    for stride, inner_stride, units, size in product((-17, -1, 0, 3, 64), (0, 7, 18), (1, 8), (1, 7, 8, 26, 121)):
        span = Scan("x", Affine(128, (stride, inner_stride)), size, bits=units == 8)
        program = (Repeat(5, (Repeat(4, (span,)),)),)
        starts = [128 + i * stride + j * inner_stride for i, j in product(range(5), range(4))]
        lines = [set(range(start // (8 * units), (start + size - 1) // (8 * units) + 1))
                 for start in starts]
        ((_, requests, distinct, useful),) = affine_line_demand(program, {"x": 1024}, 8)
        assert requests == sum(map(len, lines))
        assert 0 < distinct <= len(set.union(*lines))
        assert useful == len(starts) * size / units


def test_native_modulo_consumes_nested_iterators_with_warmup(monkeypatch):
    from noblewoods.cache_stream import Repeat

    monkeypatch.setattr(cache_stream, "_engine", lambda: "haystack")

    def unexpected_symbolic(*args, **kwargs):
        pytest.fail("the small modulo stream must use native replay")

    monkeypatch.setattr(cache_stream, "_count_affine", unexpected_symbolic)
    warm = Scan("x", Affine(0), 8)
    read = Scan("x", Affine(0, (16,)), 8)
    expected = (Demand("x", False, 2, 1, 0, 16), Demand("x", False, 1, 0, 1, 8))
    for warmup in ((warm,), iter((warm,))):
        program = iter((Repeat(2, iter((read,))), warm))
        assert cache_stream.count_affine(
            program, {"x": 24}, capacity=16, line_bytes=8, sets=2, warmup=warmup,
        ) == expected


def design_for(tmp_path, addresses, ranks=1):
    config = _read_mapping(REFERENCE)
    model = json.loads(REFERENCE.with_suffix(".json").read_text())
    model["meta"]["parallelism"] = {"tp": ranks}
    model["tensors"] = [{"name": "x", "cls": "weight", "fmt": "bf16", "bytes": 512}]
    model["ops"] = [{
        "name": "read", "kind": "vector", "phase": "prefill", "compute_fmt": "bf16", "flops": 1,
        "accesses": [{"tensor": "x", "read_bytes": sum(count for _, count in addresses)}],
        "ordered_spans": [{"tensor": "x", "offset_bytes": address, "size_bytes": 1, "count": count,
                           "stride_bytes": 0, "direction": "read"} for address, count in addresses],
    }]
    path = tmp_path / "ordered.json"
    path.write_text(json.dumps(model))
    config["workload"]["model"] = str(path)
    return config


def with_ordered_ops(tmp_path, operations):
    config = design_for(tmp_path, [(0, 1)])
    path = Path(config["workload"]["model"])
    workload = json.loads(path.read_text())
    template, = workload["ops"]
    workload["ops"] = [
        {**template, "name": f"op_{i}", "accesses": [{"tensor": "x", f"{direction}_bytes": count}],
         "ordered_spans": [{"tensor": "x", "offset_bytes": offset, "size_bytes": 1,
                            "count": count, "stride_bytes": stride, "direction": direction}]}
        for i, (offset, count, stride, direction) in enumerate(operations)
    ]
    path.write_text(json.dumps(workload))
    config["hardware"]["tiers"][1]["size"] = 256
    return config


def test_history_retention_preserves_hits_outside_the_capacity_suffix(tmp_path, monkeypatch):
    from noblewoods.cache_traffic import cache_lines

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", replay)
    line = 64
    config = with_ordered_ops(tmp_path, [(line, 1, 0, "read"), (0, 4, 2 * line, "read"), (line, 1, 0, "read")])
    cache = config["hardware"]["tiers"][1]
    for ways, full_fills, full_cold in ((2, 5, 5), (4, 6, 5)):
        cache["cache"]["ways"] = ways
        for mode, expected in (("full", full_fills), ("capacity", 6)):
            if mode == "full":
                cache["cache"].pop("history_retention", None)
            else:
                cache["cache"]["history_retention"] = mode
            rows = evaluate_config(config)["constraints"]["hardware_cache"]
            tagged = rows["tagged"]
            assert tagged["history_retention"] == mode
            assert tagged["hit_count_kind"] == (
                "lower bound" if mode == "capacity" and ways == 2 else "exact for declared index and address order"
            )
            counts = tagged["by_tensor_class"]["weight"]
            assert (counts["read_requests"], counts["read_hits"], counts["fill_reads"], counts["writebacks"]) == (
                6, 6 - expected, expected, 0
            )
            assert counts["cold_misses"] == (full_cold if mode == "full" else 6)
            assert counts["cache_backing_bytes"] == expected * line
            base = tagged["sensitivity_base"]
            other = "capacity" if mode == "full" else "full"
            trial = next(row for row in tagged["sensitivity"] if row["scenario"] == f"within-call history {other}")
            other_fills = 6 if mode == "full" else full_fills
            assert base["fills"] == expected
            assert trial["fills"] == other_fills
            assert trial["backing_bytes"] == other_fills * line
            assert f"History retention {mode}." in "\n".join(cache_lines(rows))
    cache["cache"]["history_retention"] = True
    with pytest.raises(ValueError, match=r"cache\.history_retention: choose full or capacity"):
        evaluate_config(config)


def test_history_sensitivity_replays_the_live_serving_window_in_both_directions(monkeypatch):
    from noblewoods.fixed_plan import capture_product

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", replay)
    hardware = _read_mapping(REFERENCE)["hardware"]
    cache = hardware["tiers"][1]
    cache["size"] = 256
    cache["cache"]["ways"] = 2
    model = str(ROOT / "examples/models/Llama-3.2-1B.config.json")
    tensor = Tensor("x", "weight", 512, "bf16")

    def workload(stage, context, chunk):
        phase = stage.scenario.phase
        spans = [AddressSpan("x", 64, 1, "read")]
        if phase == "prefill":
            spans.append(AddressSpan("x", 0, 1, "read", count=4, stride_bytes=128))
        ops = [Op(f"op_{i}", "vector", phase, 1, "bf16", (Access(tensor, read_bytes=span.count),),
                  ordered_spans=(span,)) for i, span in enumerate(spans)]
        return Workload("ordered reuse", phase, 1, context, 1, ops)

    monkeypatch.setattr("noblewoods.serving._serving_workload", workload)
    design = {
        "pools": {"one": {"hardware": hardware}},
        "stages": [{"name": phase, "pool": "one", "workload": {"model": model, "phase": phase, "context": 1}}
                   for phase in ("prefill", "decode")],
        "schedule": {"policy": "sequential", "requests": {"decode_tokens": 1}},
    }
    for start, alternate in (("full", "capacity"), ("capacity", "full")):
        cache["cache"]["history_retention"] = start
        _, plan = capture_product(evaluate_config, design, observe=True)
        observed = []
        unchanged = plan.replay(observations=observed)["stages"][1]["constraints"]["hardware_cache"]["tagged"]
        assert observed and len(observed) == len(plan.observations)
        assert all(replayed[2] is not captured[2] for captured, replayed in zip(plan.observations, observed))
        assert unchanged["sensitivity_base"]["backing_bytes"] == 64 * (start == "capacity")
        hw = plan.hardware["one"]
        levels = [replace(level, cache={**level.cache, "history_retention": alternate})
                  if level.kind == "cache" else level for level in hw.memory]
        decode = plan.replay(hardware={"one": replace(hw, memory=levels)})["stages"][1]
        tagged = decode["constraints"]["hardware_cache"]["tagged"]
        trial = next(row for row in tagged["sensitivity"] if row["scenario"] == f"within-call history {start}")
        expected = int(alternate == "capacity")
        assert tagged["sensitivity_base"]["fills"] == trial["fills"] == expected
        assert tagged["sensitivity_base"]["backing_bytes"] == trial["backing_bytes"] == 64 * expected


def test_full_history_reuses_one_prefix_for_a_long_scan_sequence(tmp_path, monkeypatch):
    prefixes = set()

    def count(program, extents, **options):
        prefixes.add(len(options.get("warmup", ())))
        return replay(program, extents, **options)

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", count)
    operations = 128
    config = with_ordered_ops(tmp_path, [(0, 8, 64, "read")] * operations)
    config["hardware"]["tiers"][1]["cache"]["ways"] = 4
    tagged = evaluate_config(config)["constraints"]["hardware_cache"]["tagged"]
    assert prefixes == {0, 1}
    assert tagged["affine_windows"] == {"eligible": operations, "symbolic": operations}
    counts = tagged["by_tensor_class"]["weight"]
    assert counts["fill_reads"] == 8 * operations
    assert counts["cold_misses"] == 8
    assert counts["replacement_misses"] == 8 * (operations - 1)


def test_source_compilation_obeys_the_whole_call_analysis_budget(monkeypatch):
    import subprocess

    launched = []

    def timeout(command, *, timeout, **options):
        launched.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    backing = MemoryLevel("backing", 128, 4e9, 1)
    tensor = Tensor("x", "weight", 64, "int8")
    ledger = ledger_for(8, tensor, backing)
    monkeypatch.setattr(cache_stream, "_engine", lambda: "haystack")
    monkeypatch.setattr("noblewoods.cache_traffic._engine", lambda: "haystack")
    monkeypatch.setattr(cache_stream.subprocess, "run", timeout)
    one = cache_stream.projected_query_seconds(1)
    # Less than one projected query remains: the window is bounded before HayStack starts.
    ledger.analysis_seconds[True] = one / 2
    ledger.apply(None, {"backing": {"x": LevelTraffic(read_bytes=8)}}, (Scan("x", Affine(0), 8),), record=True)
    tagged = ledger.report()["tagged"]
    assert tagged["bounded_reasons"] == {BUDGET_EXHAUSTED: 1}
    assert tagged["analysis_timeouts"] == 0
    assert tagged["by_tensor_class"]["weight"]["fill_reads"] == 1
    assert ledger.analysis_seconds[True] == one / 2
    assert launched == []

    budget = cache_stream.QUERY_BUDGET_SECONDS
    scan = (Scan("x", Affine(0), 8),)
    wide = tuple(Scan("x", Affine(0), 8) for _ in range(40))
    assert cache_stream.projected_query_seconds(40) > budget > one
    for program, remaining, exception, message in (
            (scan, one / 2, cache_stream.AffineAnalysisBudgetExhausted,
             r"the next 1-reference HayStack query is projected at 0.0165 s and 0.00825 s remain"),
            (wide, 2 * budget, AffineAnalysisTimeout,
             r"the 40-reference HayStack query is projected at 2.415 s, over the 1 s per-query budget"),
            (wide, None, AffineAnalysisTimeout, r"over the 1 s per-query budget")):
        state = None if remaining is None else cache_stream.AnalysisBudget(remaining)
        token = cache_stream.analysis_budget.set(state)
        try:
            with pytest.raises(exception, match=message) as failure:
                cache_stream.count_affine(program, {"x": 64}, capacity=64, line_bytes=8)
            assert type(failure.value) is exception
        finally:
            cache_stream.analysis_budget.reset(token)
        if exception is AffineAnalysisTimeout and state is not None:
            # A refused query costs the per-query budget, as one stopped at that limit would.
            assert state.remaining == remaining - budget
    assert launched == []
    # An admitted query that outlives the host hang guard is an error, never a bounded result.
    state = cache_stream.AnalysisBudget(2 * budget)
    token = cache_stream.analysis_budget.set(state)
    try:
        with pytest.raises(cache_stream.AffineHostTimeout, match="host hang guard after 120 seconds") as failure:
            cache_stream.count_affine(scan, {"x": 64}, capacity=64, line_bytes=8)
        assert not isinstance(failure.value, AffineAnalysisTimeout)
    finally:
        cache_stream.analysis_budget.reset(token)
    assert launched == [cache_stream.HANG_GUARD_SECONDS]
    assert state.remaining == 2 * budget - one


def test_failed_optional_history_counter_leaves_capacity_result_available(tmp_path, monkeypatch):
    message = "hardware.cache: HayStack returned malformed access counts"

    def count(program, extents, **options):
        if len(options.get("warmup", ())) > 1:
            raise AffineCounterError(message)
        return replay(program, extents, **options)

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", count)
    config = with_ordered_ops(tmp_path, [(64, 1, 0, "read"), (0, 4, 128, "read"), (64, 1, 0, "read")])
    cache = config["hardware"]["tiers"][1]["cache"]
    cache.update(ways=2, history_retention="capacity")
    tagged = evaluate_config(config)["constraints"]["hardware_cache"]["tagged"]
    assert tagged["affine_windows"] == {"eligible": 3, "symbolic": 3}
    assert tagged["sensitivity_base"]["backing_bytes"] == 384
    assert {"scenario": "within-call history full", "reason": message} in tagged["sensitivity"]
    cache["history_retention"] = "full"
    with pytest.raises(AffineCounterError, match="malformed access counts"):
        evaluate_config(config)


def test_opaque_residues_and_truncated_history_keep_physical_fill_lower_bounds(monkeypatch):
    monkeypatch.setattr("noblewoods.cache_traffic._engine", lambda: "haystack")
    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", replay)
    backing = MemoryLevel("backing", 8192, 32e9, 4)

    def accounting(ways, tensors, **options):
        tagged = MemoryLevel("tagged", 2 * ways * 64, 32e9, 2, kind="cache", access_granularity_bytes=64,
                             cache=organization(64, ways, **options))
        return CacheAccounting(SimpleNamespace(memory=[tagged, backing]),
                               {name: Tensor(name, "weight", size, "int8") for name, size in tensors.items()})

    def read(ledger, name, offset, *, count=1, stride=0):
        op = Op("ordered", "vector", "decode", 1, "int8", (Access(ledger.tensors[name], read_bytes=count),),
                ordered_spans=(AddressSpan(name, offset, 1, "read", count=count, stride_bytes=stride),))
        return ledger.apply(op, {"backing": {name: LevelTraffic(read_bytes=count)}}, record=True)[0]

    def timeout(*args, **kwargs):
        raise AffineAnalysisTimeout("test query timeout")

    opaque = accounting(1, {"a": 64, "b": 64, "x": 128}, allocation_gap_lines=1)
    assert opaque.allocations["tagged"]["x"] == (128, 256)
    read(opaque, "x", 64)
    opaque.apply(None, {"backing": {name: LevelTraffic(read_bytes=1) for name in ("a", "b")}}, record=True)
    assert read(opaque, "x", 64)["backing"]["x"].read_bytes == 0
    tagged = opaque.report()["tagged"]
    assert tagged["opaque_history_windows"] == 1
    assert tagged["hit_count_kind"] == "lower bound"

    # The distinct even lines reach the capacity cap but cannot evict x.
    capped = accounting(2, {"x": 128, "y": 512}, history_retention="capacity")
    read(capped, "x", 64)
    read(capped, "y", 0, count=4, stride=128)
    assert capped.history["tagged"].truncated
    assert "x" not in capped.history["tagged"].names
    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", timeout)
    for ledger in (opaque, capped):
        read(ledger, "x", 64)
        bound = ledger.report()["tagged"]["bounded_analysis"]
        assert (bound["backing_bytes_lower"], bound["backing_bytes_upper"]) == (0, 64)


def test_writeback_sensitivity_labels_the_billed_endpoint(tmp_path, monkeypatch):
    from noblewoods.cache_traffic import cache_lines

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", replay)
    config = with_ordered_ops(tmp_path, [(0, 1, 0, "read"), (64, 4, 64, "read"), (0, 2, 0, "write")])
    config["hardware"]["tiers"][1]["cache"]["ways"] = 4
    rows = evaluate_config(config)["constraints"]["hardware_cache"]
    tagged = rows["tagged"]
    base = tagged["sensitivity_base"]
    trial = next(row for row in tagged["sensitivity"] if row["scenario"] == "within-call history capacity")
    assert base["fills"] == trial["fills"] == 6
    assert base["writebacks_lower_bound"] == trial["writebacks_lower_bound"] == 1
    assert (base["billed_writebacks"], trial["billed_writebacks"]) == (2, 1)
    assert base["backing_bytes"] - trial["backing_bytes"] == 64
    assert base["step_seconds"] > trial["step_seconds"]
    assert base["cache_energy_j"] > trial["cache_energy_j"]
    assert "2 billed write-backs (1 lower bound)" in "\n".join(cache_lines(rows))


@needs_engine
def test_fixed_mapping_reports_index_and_control_endpoints(tmp_path):
    from noblewoods.fixed_plan import capture_product

    config = design_for(tmp_path, [(offset, 1) for offset in (0, 64, 128, 0)])
    cache = config["hardware"]["tiers"][1]
    cache["size"] = 512
    cache["cache"].update(ways=2, banks=2)
    result, plan = capture_product(evaluate_config, config, detail=True)
    assert plan.replay()["constraints"]["hardware_cache"] == result["constraints"]["hardware_cache"]
    tagged = result["constraints"]["hardware_cache"]["tagged"]
    assert tagged["indexing_source"] == tagged["port_schedule_source"] == "exploratory default"
    points = {point["scenario"]: point for point in tagged["sensitivity"]}
    base = tagged["sensitivity_base"]
    assert base["backing_bytes"] == 192
    assert points["index unknown"]["backing_bytes"] == 256
    assert points["index unknown"]["step_seconds"] > base["step_seconds"]
    assert points["ports balanced"]["step_seconds"] < base["step_seconds"]
    control = points["twice the control latency and energy budgets"]
    assert control["backing_bytes"] == base["backing_bytes"]
    assert control["cache_energy_j"] > base["cache_energy_j"]
    assert control["step_seconds"] > base["step_seconds"]


def test_fixed_mapping_reprices_bank_and_control_on_the_same_bounded_windows(tmp_path, monkeypatch):
    from noblewoods import cache_traffic
    from noblewoods import clock_domains as clocks
    from noblewoods.fixed_plan import EvaluationPlan

    config = design_for(tmp_path, [(0, 4)])
    cache = config["hardware"]["tiers"][1]
    cache["size"] = 512
    cache["cache"].update(ways=2, banks=2)
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise AffineAnalysisTimeout("test query timeout")

    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", timeout)
    monkeypatch.setattr("noblewoods.cache_traffic._engine", lambda: "haystack")
    replay_policy = EvaluationPlan.replay
    add_sensitivity = cache_traffic.add_cache_sensitivity
    comparisons = []

    def observed_sensitivity(*args, **kwargs):
        reports = clocks._REPORTS.get()
        count = len(reports)
        replay_count = len(comparisons)

        def observed_replay(plan, *args, **kwargs):
            assert kwargs["_cache_comparison"]
            assert clocks._REPORTS.get() is not reports
            comparisons.append(1)
            return replay_policy(plan, *args, **kwargs)

        with monkeypatch.context() as observe:
            observe.setattr(EvaluationPlan, "replay", observed_replay)
            add_sensitivity(*args, **kwargs)
        assert len(reports) == count
        assert len(comparisons) - replay_count == 2

    with clocks.collect_mapped_reports(), monkeypatch.context() as observe:
        observe.setattr(cache_traffic, "add_cache_sensitivity", observed_sensitivity)
        result = evaluate_config(config, detail=True)["constraints"]["hardware_cache"]["tagged"]
    assert comparisons
    assert calls == [1]
    assert result["affine_windows"] == {"eligible": 1, "bounded": 1}
    base = result["sensitivity_base"]
    alternatives = {row["scenario"]: row for row in result["sensitivity"]}
    assert "no window resolved symbolically" in alternatives["index unknown"]["reason"]
    balanced = alternatives["ports balanced"]
    control = alternatives["twice the control latency and energy budgets"]
    for alternative in (balanced, control):
        assert alternative["backing_bytes"] == base["backing_bytes"] == 256
        assert alternative["bounded_windows"] == base["bounded_windows"] == 1
    assert balanced["step_seconds"] < base["step_seconds"] < control["step_seconds"]
    assert control["cache_energy_j"] > base["cache_energy_j"]

    def modulo_timeout(*args, **options):
        if options.get("sets", 1) > 1:
            return timeout()
        return replay(*args, **options)

    cache["cache"]["indexing"] = "unknown"
    monkeypatch.setattr("noblewoods.cache_traffic.count_affine", modulo_timeout)
    result = evaluate_config(config, detail=True)["constraints"]["hardware_cache"]["tagged"]
    alternatives = {row["scenario"]: row for row in result["sensitivity"]}
    assert result["affine_windows"] == {"eligible": 1, "symbolic": 1}
    assert alternatives["index modulo"] == {
        "scenario": "index modulo",
        "reason": f"the alternate index could not resolve cache window 1 ({QUERY_OVER_BUDGET})",
    }
    assert alternatives["ports balanced"]["backing_bytes"] == result["sensitivity_base"]["backing_bytes"] == 64


@needs_engine
@pytest.mark.parametrize("policy", ("sequential", "pipeline"))
def test_serving_reports_fixed_mapping_cache_sensitivity_per_stage(tmp_path, policy):
    import subprocess
    import sys

    model = json.loads((ROOT / "examples/models/Llama-3.2-1B.config.json").read_text())
    model.update(hidden_size=32, intermediate_size=64, head_dim=8, num_attention_heads=4,
                 num_key_value_heads=2, num_hidden_layers=1, vocab_size=32)
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(model))
    hardware = _read_mapping(ROOT / "noblewoods/presets/hw/fabric_hbm.yaml")
    tagged = deepcopy(_read_mapping(REFERENCE)["hardware"]["tiers"][1])
    tagged.update(host="logic", size=256)
    tagged["cache"].update(ways=2, banks=2, indexing="unknown", next_tier="hbm")
    tagged["arrays"]["address_bits"] = 52
    hardware["tiers"].insert(2, tagged)
    serving = {
        "pools": {"one": {"hardware": hardware, "parallelism": {"tp": 2}}},
        "stages": [{"name": phase, "pool": "one", "workload":
                    {"model": str(model_path), "context": 2, "batch": 1, "phase": phase}}
                   for phase in ("prefill", "decode")],
        "schedule": {"policy": policy, "requests": {"decode_tokens": 1}},
    }
    design, output = tmp_path / "serving.json", tmp_path / "result.json"
    design.write_text(json.dumps(serving))
    completed = subprocess.run([sys.executable, "-m", "noblewoods.cli", "design", str(design),
                                "--json-out", str(output)], capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    stages = json.loads(output.read_text())["stages"]
    assert [stage["name"] for stage in stages] == ["prefill", "decode"]
    for stage in stages:
        cache = stage["constraints"]["hardware_cache"]["tagged"]
        nominal = cache["sensitivity_base"]
        alternatives = {case["scenario"]: case for case in cache["sensitivity"]}
        assert cache["port_schedule_source"] == "exploratory default"
        assert cache["history_retention"] == "full"
        assert nominal["step_seconds"] == stage["seconds_per_call"]
        modulo = alternatives["index modulo"]
        assert "reason" not in modulo, (stage["name"], cache["affine_windows"], cache["bounded_reasons"], modulo)
        assert modulo["covered_bytes"] == nominal["covered_bytes"] > 0
        assert modulo["bounded_windows"] == nominal["bounded_windows"] == 0
        # Both calls have one opaque embedding read, which fits in one HBM
        # burst. Every addressed fill transfers a complete 64-byte line.
        for point in (nominal, modulo):
            assert point["billed_writebacks"] == 0
            assert point["backing_bytes"] == point["fills"] * 64 + 32
        assert modulo["fills"] <= nominal["fills"]
        assert alternatives["ports balanced"]["step_seconds"] < nominal["step_seconds"]
        assert alternatives["ports balanced"]["backing_bytes"] == nominal["backing_bytes"]
        control = alternatives["twice the control latency and energy budgets"]
        assert control["step_seconds"] > nominal["step_seconds"]
        assert control["cache_energy_j"] > nominal["cache_energy_j"]
        assert control["backing_bytes"] == nominal["backing_bytes"]
        counts = cache["by_tensor_class"].values()
        control_visits = sum(row["read_requests"] + row["write_requests"] + row["writebacks"] for row in counts)
        control_visits += cache["terminal_tag_sets_scanned"]
        extra_joules = control_visits * tagged["arrays"]["control"]["energy_pj_per_request"] * 1e-12
        assert control["cache_energy_j"] - nominal["cache_energy_j"] == pytest.approx(extra_joules, rel=1e-12, abs=0)
    for label in ("index modulo", "ports balanced", "twice the control latency and energy budgets"):
        assert completed.stdout.count(f"Fixed mapping, {label}:") == 2


@needs_engine
def test_ordered_repeats_charge_a_cache_port_and_only_distinct_backing_bytes(tmp_path):
    result = evaluate_config(design_for(tmp_path, [(0, 512)]), detail=True)
    constraints = result["constraints"]
    rows = constraints["physical_floor"]["resources"]
    assert rows["memory:backing:read"]["required_work"] == 1
    assert rows["cache_port:tagged"]["required_work"] == 512
    assert constraints["hardware_cache"]["tagged"]["by_tensor_class"]["weight"]["cache_backing_read_bytes"] == 64
    assert result["results"]["step_time_s"] >= constraints["physical_floor"]["seconds"]


@needs_engine
@pytest.mark.parametrize("explicit_reticle", [False, True])
def test_wafer_tagged_island_occupies_and_routes_a_physical_reticle(tmp_path, explicit_reticle):
    config = design_for(tmp_path, [(0, 1), (0, 1), (128, 1)])
    tagged = deepcopy(config["hardware"]["tiers"][1])
    wafer = _read_mapping(ROOT / "noblewoods/presets/hw/fabric_wafer_sram.yaml")
    tagged.update(host="wafer")
    tagged["cache"]["next_tier"] = "sram"
    tagged["arrays"]["address_bits"] = 52
    if explicit_reticle:
        hardware = inspect_config({"hardware": wafer})["fabric"]
        point = hardware["wafer_stitch"]["reticles"][-1]
        tagged["wafer_reticle"] = [point["row"], point["column"]]
    wafer["tiers"].insert(1, tagged)
    config["hardware"] = wafer
    result = evaluate_config(config, detail=True)
    constraints = result["constraints"]
    assert constraints["hardware_cache"]["tagged"]["by_tensor_class"]["weight"]["read_hits"] == 1
    assert constraints["energy_j_per_rank"]["link:wafer_stitch"] > 0
    assert "wafer_reticle" in result["hardware"]["memory"]["tagged"]


@needs_engine
def test_public_rates_package_cache_charges_shared_endpoint(tmp_path):
    config = design_for(tmp_path, [(0, 1), (0, 1)], ranks=2)
    config["options"] = {"include_latency": False}
    assertion = "Synthetic values for the shared-cache endpoint regression."
    config["hardware"] = {
        "format": "noblewoods.rates/1", "name": "Shared package test", "tech": "freepdk45",
        "limitations": ["Synthetic rate fixture."],
        "system": {"chips": 2, "assertion": assertion}, "package": {},
        "compute": [{"name": "lane", "kind": "vector", "count": 1, "freq_ghz": 1, "flops_per_cycle": 1,
                     "assertion": assertion}],
        "memory": [
            {"name": "tagged", "capacity_bytes": 256, "bandwidth_bytes_per_s": 32e9, "latency_ns": 6,
             "energy_pj_per_bit": 1.0,
             "technology": "sram", "stream_efficiency": 1.0, "kind": "cache", "scope": "per_package",
             "location": "package_25d", "attachment": "shared interposer", "link": "cache_route",
             "io_included": False, "drives_link": False,
             "access_granularity_bytes": 64, "cache": organization(64, 4), "assertion": assertion},
            {"name": "backing", "capacity_bytes": 262144, "bandwidth_bytes_per_s": 32e9, "latency_ns": 3,
             "energy_pj_per_bit": 1.0, "attachment": "on die",
             "technology": "sram", "stream_efficiency": 1.0, "staged_through": [], "assertion": assertion},
        ],
        "links": {"cache_route": {"kind": "interposer_25d", "lanes": 8, "lane_rate_gbps": 8,
                                  "energy_pj_per_bit": 1.0, "activity": 0.5, "wires_per_bit": 1,
                                  "shared_directions": True, "assertion": assertion}},
        "meta": {"chips_per_package": 2, "assertion": assertion},
    }
    result = evaluate_config(config, detail=True)
    tagged = result["constraints"]["hardware_cache"]["tagged"]
    assert tagged["merged_rank_streams"] == 2
    assert tagged["by_tensor_class"]["weight"]["read_hits"] == 1
    assert result["constraints"]["critical_path_seconds"]["link:cache_route"] >= 48e-9


def test_cache_mixed_type_keys_name_the_table(tmp_path):
    config = design_for(tmp_path, [(0, 1)])
    config["hardware"]["tiers"][1]["cache"].update({0: "invalid", "unexpected": "invalid"})
    with pytest.raises(ValueError, match=r"tiers\.tagged\.cache: field name 0 must be a string"):
        evaluate_config(config)


def test_missing_engine_has_installation_diagnostic(tmp_path, monkeypatch):
    monkeypatch.delenv("NOBLEWOODS_HAYSTACK", raising=False)
    monkeypatch.setattr("noblewoods.cache_stream.shutil.which", lambda _: None)
    config = design_for(tmp_path, [(0, 1)])
    result = evaluate_config(config)
    tagged = result["constraints"]["hardware_cache"]["tagged"]
    assert tagged["uncovered_reasons"] == {"HayStack executable unavailable": 1}


def test_unused_line_transactions_do_not_leak_into_the_report_schema():
    from noblewoods.evaluate import _report_fields

    assert "independent_lines" not in asdict(LevelTraffic(read_bytes=8), dict_factory=_report_fields)
    traffic = LevelTraffic(read_bytes=8, independent_lines=((8, 1, 0),))
    assert asdict(traffic, dict_factory=_report_fields)["independent_lines"] == ((8, 1, 0),)


@needs_engine
@pytest.mark.parametrize("include_latency", [False, True])
def test_two_distant_fills_pay_two_bursts_in_the_hbm_attachment(tmp_path, include_latency):
    config = design_for(tmp_path, [(0, 1), (128, 1)])
    tagged = deepcopy(config["hardware"]["tiers"][1])
    hardware = _read_mapping(ROOT / "noblewoods/presets/hw/fabric_hbm.yaml")
    tagged.update(host="logic", size=64)
    tagged["cache"].update(next_tier="hbm", line_bytes=8, ways=8)
    tagged["arrays"]["address_bits"] = 52
    hardware["tiers"].insert(2, tagged)
    config["hardware"] = hardware
    config["options"] = {"include_latency": include_latency}
    # The 45 nm, 4 mm, 73 um-pitch HBM3 reference at 5.6 Gb/s has zero fixed
    # cost and 0.4537552139062357 pJ/toggle at a data activity of one half.
    burst_bytes = 32
    joules_per_burst = burst_bytes * 8 * (0.5 * 0.4537552139062357) * 1e-12

    result = evaluate_config(config, detail=True)
    constraints = result["constraints"]
    weights = constraints["hardware_cache"]["tagged"]["by_tensor_class"]["weight"]
    assert weights["fill_reads"] == 2
    assert weights["cache_backing_read_bytes"] == weights["bypass_backing_read_bytes"] == 2 * burst_bytes
    assert constraints["energy_j_per_rank"]["link:hbm_attachment"] == pytest.approx(2 * joules_per_burst, abs=1e-16)

    config["workload"] = design_for(tmp_path, [(0, 1), (0, 1)])["workload"]
    control = evaluate_config(config, detail=True)["constraints"]
    weights = control["hardware_cache"]["tagged"]["by_tensor_class"]["weight"]
    assert weights["fill_reads"] == weights["read_hits"] == 1
    assert weights["cache_backing_read_bytes"] == burst_bytes
    assert control["energy_j_per_rank"]["link:hbm_attachment"] == pytest.approx(joules_per_burst, abs=1e-16)


def test_inspection_reports_serial_hit_ceiling_separately():
    raw = inspect_config(REFERENCE)["fabric"]["memory"]["tagged"]["bandwidth"]
    assert raw["installed_data_bytes_per_s"] == 12.8e9
    assert raw["installed_tag_and_data_hit_bytes_per_s"] == pytest.approx(3.2e9)
    # The request and payload FIFOs are sized for the stream, so the serial
    # tag-then-data hit, not the clock handoff, sets the rate.
    assert raw["binding"] == "serial tag and data hit"
    assert raw["effective_weight_bytes_per_s"] == pytest.approx(3.2e9)
    assert raw["clock_handoff_bytes_per_s"] >= raw["effective_weight_bytes_per_s"]

    config = _read_mapping(REFERENCE)
    config["hardware"]["clock_domains"] = {"mode": "shared"}
    shared = inspect_config(config)["fabric"]["memory"]["tagged"]["bandwidth"]
    assert shared["effective_weight_bytes_per_s"] == shared["installed_tag_and_data_hit_bytes_per_s"] == pytest.approx(3.2e9)


def test_tagged_clock_domain_must_match_the_characterized_array_clock():
    config = _read_mapping(REFERENCE)
    hardware = config["hardware"]
    hardware["clock_domains"] = {"domains": {"tagged": {"members": ["controller:tagged"], "clock_ghz": 0.1}}}
    with pytest.raises(ValueError, match=r"clock_domains\.domains\.tagged\.clock_ghz.*arrays\.clock_ghz"):
        inspect_config(config)
    config["workload"]["model"] = str(REFERENCE.with_name(config["workload"]["model"]))
    with pytest.raises(ValueError, match=r"clock_domains\.domains\.tagged\.clock_ghz.*arrays\.clock_ghz"):
        evaluate_config(config)

    tier = next(tier for tier in hardware["tiers"] if tier.get("kind") == "cache")
    tier["arrays"]["clock_ghz"] = 0.1
    tagged = inspect_config(config)["fabric"]["memory"]["tagged"]
    assert tagged["cache"]["lookup_service_s"] == pytest.approx(25e-9)
    assert tagged["bandwidth"]["installed_data_bytes_per_s"] == pytest.approx(6.4e9)
    assert tagged["bandwidth"]["installed_tag_and_data_hit_bytes_per_s"] == pytest.approx(64 / 35e-9)


@needs_engine
def test_grouped_attention_ranks_and_reports_post_cache_clock_work(tmp_path, monkeypatch):
    import importlib

    from noblewoods.clock_domains import bridge_component, handoffs

    evaluator = importlib.import_module("noblewoods.evaluate")
    work_for = evaluator.kernel_handoffs
    ranked, selected = set(), {}

    def verify_visits(hw, kernel):
        work = work_for(hw, kernel)
        if kernel.fused and kernel.cache_rewritten_levels and kernel.access.get("tagged"):
            expected = {pair: words for pair, words in handoffs(hw, kernel.access, kernel.units).items()
                        if "controller:tagged" in pair and words}
            assert expected, kernel.name
            assert {pair: words for pair, (words, _) in work.items() if "controller:tagged" in pair} == expected
            if kernel.ops:
                selected[kernel.name] = {
                    bridge_component(pair): words * hw.meta["_clock_bridges"][pair].send_pj * 1e-12
                    for pair, words in expected.items()
                }
            else:
                ranked.add(kernel.name)
        return work

    monkeypatch.setattr(evaluator, "kernel_handoffs", verify_visits)
    config = _read_mapping(REFERENCE.with_name("causal_attention.yaml"))
    config["workload"]["model"] = str(REFERENCE.with_name("causal_attention.json"))
    tagged = deepcopy(_read_mapping(REFERENCE)["hardware"]["tiers"][1])
    tagged.update(host="logic", size="32KiB")
    tagged["cache"]["next_tier"] = "hbm"
    tagged["arrays"]["address_bits"] = 52
    hardware = _read_mapping(ROOT / "noblewoods/presets/hw/fabric_hbm.yaml")
    hardware["tiers"].insert(2, tagged)
    config.update(hardware=hardware, options={"estimate_range": False})
    report = evaluate_config(config, detail=True)["report"]
    op, = report["ops"]
    assert selected[op["name"]]
    for component, joules in selected[op["name"]].items():
        assert op["energy_by_component"][component] == pytest.approx(joules)

    model = tmp_path / "grouped.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128, "max_position_embeddings": 1024,
        "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    }))
    config["workload"] = {"model": str(model), "phase": "prefill", "batch": 1, "context": 128,
                          "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
    evaluate_config(config, detail=True)
    assert {"L0.attention", "L1.attention"} <= ranked


def test_physical_same_die_package_cache_is_a_public_declaration():
    hardware = _read_mapping(REFERENCE)["hardware"]
    hardware["tiers"][1]["scope"] = "per_package"
    inspected = inspect_config({"hardware": hardware})
    tagged = next(level for level in inspected["memory"] if level["name"] == "tagged")
    assert tagged["scope"] == "per_package"


def check_modulo_whole_decoder(tmp_path, context, *, timeout, hbm_circuit=None):
    import resource
    import subprocess
    import sys
    from time import monotonic

    config = _read_mapping(ROOT / "examples/design/hbm_decode.yaml")
    tagged = deepcopy(_read_mapping(REFERENCE)["hardware"]["tiers"][1])
    hardware = _read_mapping(ROOT / "noblewoods/presets/hw/fabric_hbm.yaml")
    tagged.update(host="logic", size=65536)
    tagged["cache"].update(ways=8, indexing="modulo", next_tier="hbm")
    tagged["arrays"]["address_bits"] = 52
    hardware["tiers"].insert(2, tagged)
    if hbm_circuit is not None:
        assertions = hardware.setdefault("asserted", {})
        key = "memory.hbm.dram_circuit"
        assert key not in assertions, f"{key} is already specified by the hardware preset"
        assertions[key] = hbm_circuit
    config["hardware"] = hardware
    config["workload"]["context"] = context
    config["workload"]["model"] = str(ROOT / "examples/models/Llama-3.2-1B.config.json")
    design = tmp_path / "decoder.json"
    output = tmp_path / "results.json"
    design.write_text(json.dumps(config))
    start = monotonic()
    finished = subprocess.run([sys.executable, "-m", "noblewoods.cli", "design", str(design),
                               "--json-out", str(output)], capture_output=True, text=True, timeout=timeout)
    elapsed = monotonic() - start
    assert finished.returncode == 0, finished.stderr
    constraints = json.loads(output.read_text())["constraints"]
    cache = constraints["hardware_cache"]["tagged"]
    assert cache["coverage"] in ("partial", "modeled")
    windows = cache["affine_windows"]
    assert windows["eligible"] == windows.get("symbolic", 0) + windows.get("bounded", 0)
    if context == 4096:
        assert windows["eligible"] >= 318
        assert sum(row["covered_read_bytes"] + row["covered_write_bytes"]
                   for row in cache["by_tensor_class"].values()) >= 180_000_000
    assert not set(cache["uncovered_reasons"]) & {QUERY_OVER_BUDGET, BUDGET_EXHAUSTED}
    if windows.get("bounded"):
        lower, upper = (cache["bounded_analysis"][f"backing_bytes_{end}"] for end in ("lower", "upper"))
        assert upper > lower >= 0
    assert any(row["read_requests"] for row in cache["by_tensor_class"].values())
    energy = constraints["energy_j_per_rank"]
    assert energy is not None, constraints.get("metric_coverage", {}).get("step_energy")
    assert energy["memory:tagged"] > 0
    if hbm_circuit is not None:
        assert energy["memory:hbm"] > 0
        assert energy["link:hbm_attachment"] > 0
    coverage = [(kind, row["read_requests"], row["write_requests"],
                 row["covered_read_bytes"] + row["covered_write_bytes"],
                 row["uncovered_read_bytes"] + row["uncovered_write_bytes"])
                for kind, row in cache["by_tensor_class"].items()]
    print(f"Context {context}, wall {elapsed:.3f} s, cumulative child peak "
          f"{resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss} KiB, per-class covered event counts and bytes "
          f"{coverage}, windows {windows}, bounded scope {cache.get('bounded_analysis')}, "
          f"uncovered reasons {cache['uncovered_reasons']}, "
          f"candidate timeouts {cache['candidate_analysis_timeouts']}.")


@needs_engine
@pytest.mark.parametrize("context", (1024,))
def test_modulo_whole_decoder_returns_a_priced_result_within_180_seconds(tmp_path, context):
    check_modulo_whole_decoder(tmp_path, context, timeout=180)
