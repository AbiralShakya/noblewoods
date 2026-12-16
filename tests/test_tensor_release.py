"""Producer-to-consumer tensor release at kernel boundaries."""

from types import SimpleNamespace

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.fixed_operation_time import hardware_terms
from noblewoods.ir import Access, Op, Tensor
from test_evaluate_helpers import toy_hw, wl_of

VISIBILITY = {"cycles": 3, "clock_ghz": 1, "source": "Test input: completion register and two synchronizer stages."}


def _shared_pair():
    # Two outputs leave the producer on one tier path and enter the consumer on one.
    x, y, z, w = (Tensor(name, "activation", 64, "bf16", shared_across_batch=False) for name in "xyzw")
    produce = Op("produce", "vector", "decode", 1, "bf16",
                 (Access(x, x.bytes), Access(y, 0.0, y.bytes), Access(z, 0.0, z.bytes)), vector_ops={"add": 64})
    consume = Op("consume", "vector", "decode", 1, "bf16",
                 (Access(y, y.bytes), Access(z, z.bytes), Access(w, 0.0, w.bytes)), vector_ops={"add": 64})
    return wl_of([produce, consume])


def _paths(report, index):
    return {(path["tier"], path["direction"]): path
            for path in report.ops[index].memory_completion["paths"] if "dependency_phase" not in path}


@pytest.mark.parametrize("handoff", [None, VISIBILITY])
def test_shared_tier_release_is_bounded_at_producer_completion(handoff):
    report = evaluate(toy_hw(), _shared_pair(), include_latency=True, handoff=handoff)
    term = report.fixed_operation_time["kernel_handoff"]
    assert "kernel_dependencies.tensor_release_offsets" not in term["missing"]
    bounded = [row for row in term["events"] if row.get("bounded_event_count")]
    assert [row["bounded_event_count"] for row in bounded] == [2]
    assert "producer completion" in bounded[0]["release_offset"]
    write, read = _paths(report, 0), _paths(report, 1)
    tier = bounded[0]["consumer_tiers"][0]
    expected = write[(tier, "write")]["tail_after_release_s"] + read[(tier, "read")]["first_beat_s"]
    assert expected > 0
    assert bounded[0]["local_s"] == pytest.approx(2 * expected)
    if handoff is None:
        assert term["missing"] == ["options.handoff.cycles"]
        assert term["status"] == "incomplete"
    else:
        assert term["missing"] == []
        assert term["status"] == "conservative bound"
        signal = next(row for row in term["events"] if "source" in row)
        assert signal["local_s"] == pytest.approx(3e-9)
        assert term["exposed_s"] == pytest.approx(3e-9)


def test_release_without_a_priced_consumer_path_stays_unresolved():
    traffic = {"y": SimpleNamespace(read_bytes=0, write_bytes=64)}
    reads = {"y": SimpleNamespace(read_bytes=64, write_bytes=0), "w": SimpleNamespace(read_bytes=64, write_bytes=0)}
    producer = SimpleNamespace(name="produce", access={"sram": traffic}, pipeline_edges=(), pipeline_missing=())
    consumer = SimpleNamespace(name="consume", access={"sram": reads}, pipeline_edges=(), pipeline_missing=())
    write = {"tier": "sram", "direction": "write", "tail_after_release_s": 1e-9, "first_beat_s": 1e-9,
             "first_beat_service_s": 0.0, "stages": []}
    # The consumer read is a dependency phase only, so no unloaded read path prices the arrival.
    read = {"tier": "sram", "direction": "read", "first_beat_s": 1e-9, "dependency_phase": "staged",
            "first_beat_service_s": 0.0, "stages": []}
    report = SimpleNamespace(ops=[SimpleNamespace(time_s=1e-6, memory_completion={"paths": [write]}),
                                  SimpleNamespace(time_s=1e-6, memory_completion={"paths": [read]})])
    terms = hardware_terms(toy_hw(), [producer, consumer], report, lambda index, clock: 1.0, 1.0, True,
                           [{}, {0: ("y",)}], None, None)
    term = terms["kernel_handoff"]
    assert term["status"] == "incomplete"
    assert term["missing"] == ["kernel_dependencies.tensor_release_offsets", "options.handoff.cycles"]
    assert term["local_s"] is None
