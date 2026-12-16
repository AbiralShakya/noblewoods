"""Completion of rewritten cache paths that have no native wave boundaries."""
from math import fsum

import pytest

from noblewoods.evaluate import _Kernel, _kernel_terms, unordered_completion_gaps
from noblewoods.mappers.base import LevelTraffic
from noblewoods.memory_completion import completion, memory_paths
from noblewoods.spec import HardwareSpec, MemoryLevel

COMPUTE_S = 2e-7
PANEL_GAPS = {"mapper without ordered panel boundaries: operand beat readiness",
              "mapper without ordered panel boundaries: output beat release"}


def _tier(name, latency_ns):
    return MemoryLevel(name, 1 << 20, 8e9, 1, access_granularity_bytes=32, stream_efficiency=1, latency_ns=latency_ns)


def _panel_kernel(tiers, access, **fields):
    hw = HardwareSpec("serial rank", [], list(tiers), {})
    paths = memory_paths(hw, access)
    kernel = _Kernel("panel", [0], ("array",), True, access=access, memory_paths=paths,
                     comp_cycles_s={"array": COMPUTE_S}, tile_plans={"matmul": object()}, **fields)
    return hw, kernel, paths


def _rewritten(tiers, access):
    return _panel_kernel(tiers, access, serial_service=True, cache_rewritten_levels={tiers[0].name})


def test_separate_operand_and_output_tiers_are_charged_in_sequence():
    access = {"lhs": {"a": LevelTraffic(read_bytes=4096)}, "rhs": {"b": LevelTraffic(read_bytes=2048)},
              "out": {"y": LevelTraffic(write_bytes=4096)}}
    hw, kernel, paths = _rewritten([_tier("lhs", 10), _tier("rhs", 20), _tier("out", 15)], access)
    assert kernel.serial_rank_completion
    assert not unordered_completion_gaps(kernel, paths)
    assert sorted((path.tier, path.direction) for path in paths) == [
        ("lhs", "read"), ("out", "write"), ("rhs", "read")]
    # One path per tier, so each standalone completion holds its own tier floor exactly once.
    standalone = fsum(completion((path,))[0] for path in paths)
    seconds, _, _ = _kernel_terms(hw, kernel, 1.0, True)
    assert seconds >= (standalone + COMPUTE_S) * (1 - 1e-12)
    _, overlapped, _ = _panel_kernel([_tier("lhs", 10), _tier("rhs", 20), _tier("out", 15)], access)
    assert seconds > _kernel_terms(hw, overlapped, 1.0, True)[0]


def test_one_tier_orders_its_walks_and_charges_its_shared_floor_once():
    access = {"sram": {"a": LevelTraffic(read_bytes=4096), "b": LevelTraffic(read_bytes=2048),
                       "y": LevelTraffic(write_bytes=4096)}}
    hw, kernel, paths = _rewritten([_tier("sram", 10)], access)
    # Tensors on one tier share one path per direction and one charged service for both directions.
    assert sorted(path.direction for path in paths) == ["read", "write"]
    aggregate, events = completion(paths, details=True)
    last = {event["direction"]: event["last_beat_s"] for event in events}
    ordered = last["read"] + COMPUTE_S + last["write"]
    seconds, _, _ = _kernel_terms(hw, kernel, 1.0, True)
    assert seconds == pytest.approx(max(ordered, COMPUTE_S + aggregate), rel=1e-12)


@pytest.mark.parametrize("fields", [
    {},                                                    # overlapped panels
    {"serial_service": True},                              # serial service without a rewritten cache path
    {"cache_rewritten_levels": {"sram"}},                  # rewritten path that still overlaps compute
])
def test_panels_without_boundaries_or_serial_rewrite_keep_beat_dependencies_unknown(fields):
    access = {"sram": {"a": LevelTraffic(read_bytes=4096), "y": LevelTraffic(write_bytes=4096)}}
    _, kernel, paths = _panel_kernel([_tier("sram", 10)], access, **fields)
    assert not kernel.serial_rank_completion
    assert unordered_completion_gaps(kernel, paths) == PANEL_GAPS
