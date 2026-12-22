"""The cache analysis budget is projected HayStack seconds, so host speed cannot change a result."""
import json
import sys
import time

import pytest

from cache_reference import replay
from test_cache_delta import with_ordered_ops

from vlsr import cache_stream, cache_traffic
from vlsr.cache_traffic import BUDGET_EXHAUSTED
from vlsr.design import evaluate_config


@pytest.fixture
def counter(monkeypatch):
    """Exact LRU counts behind the real admission, charging and hang-guard path of count_affine."""
    compiled, launched = {}, []
    real_compile = cache_stream.compile_program

    def compile_and_keep(program, extents, line_bytes, **options):
        code, references = real_compile(program, extents, line_bytes, **options)
        compiled[code] = program, extents, options, references
        return code, references

    def count(path, code, capacity, line_bytes, guard_s):
        program, extents, options, references = compiled[code]
        sets = options.get("sets", 1)
        demands = replay(program, extents, capacity=capacity * sets, line_bytes=line_bytes, sets=sets,
                         warmup=options.get("warmup", ()), allocation_bases=options.get("allocation_bases"),
                         allocation_gap_lines=options.get("allocation_gap_lines", 0))
        rows = [(ref.source_line, "wr" if ref.write else "rd", 1, 1, 0) for ref in references if ref.warmup]
        rows += [(ref.source_line, "wr" if ref.write else "rd", row.requests, row.compulsory, row.capacity)
                 for ref, row in zip((ref for ref in references if not ref.warmup), demands, strict=True)]
        launched.append(guard_s)
        return tuple(rows)

    monkeypatch.setattr(cache_stream, "compile_program", compile_and_keep)
    monkeypatch.setattr(cache_stream, "_count_affine", count)
    monkeypatch.setattr(cache_stream, "_engine", lambda: "haystack")
    monkeypatch.setattr(cache_traffic, "_engine", lambda: "haystack")
    return launched


def skew_every_clock(monkeypatch):
    """Advance every clock an hour per read, as on a node so loaded that every query looks slow."""
    skew = iter(range(1, 10**9))
    for name in ("monotonic", "perf_counter", "time"):
        real = getattr(time, name)
        jumped = (lambda real: lambda: real() + 3600 * next(skew))(real)
        monkeypatch.setattr(time, name, jumped)
        for module in [m for key, m in sys.modules.items() if key.startswith("vlsr") and m is not None]:
            if getattr(module, name, None) is real:
                monkeypatch.setattr(module, name, jumped)


def tagged_report(config):
    return json.dumps(evaluate_config(config, detail=True)["constraints"]["hardware_cache"]["tagged"],
                      sort_keys=True, default=str)


def test_clock_jumps_leave_a_budget_bound_cache_result_identical(tmp_path, monkeypatch, counter):
    pytest.importorskip("numba", reason="numba is required for the native modulo replay")
    line = 64
    config = with_ordered_ops(tmp_path, [(offset * line // 2, 2 + offset % 3, line, "read") for offset in range(6)])
    config["hardware"]["tiers"][1]["cache"]["ways"] = 2
    full = json.loads(tagged_report(config))
    assert full["affine_windows"] == {"eligible": 6, "symbolic": 6} and not full["bounded_reasons"]
    # Make the whole-call budgets bind part way through the selected windows.
    one = cache_stream.projected_query_seconds(2)
    monkeypatch.setattr(cache_traffic, "MAPPING_ANALYSIS_SECONDS", 3 * one)
    monkeypatch.setattr(cache_traffic, "SELECTED_ANALYSIS_SECONDS", 3 * one)
    steady = tagged_report(config)
    bounded = json.loads(steady)
    assert bounded["bounded_reasons"] == {BUDGET_EXHAUSTED: bounded["affine_windows"]["bounded"]}
    assert 0 < bounded["affine_windows"]["symbolic"] < 6
    launched = len(counter)
    skew_every_clock(monkeypatch)
    assert tagged_report(config) == steady
    # The process already holds these counts; each query is still charged, so the result is the same.
    assert len(counter) > launched


def test_a_repeated_query_in_one_call_is_charged_once(monkeypatch, counter):
    budget = cache_stream.AnalysisBudget(1.0)
    token = cache_stream.analysis_budget.set(budget)
    program = (cache_stream.Scan("x", cache_stream.Affine(0), 8),)
    try:
        for _ in range(3):
            cache_stream.count_affine(program, {"x": 64}, capacity=64, line_bytes=8)
    finally:
        cache_stream.analysis_budget.reset(token)
    assert budget.remaining == pytest.approx(1.0 - cache_stream.projected_query_seconds(1))
    assert len(budget.charged) == 1
    assert counter == [cache_stream.HANG_GUARD_SECONDS] * 3
