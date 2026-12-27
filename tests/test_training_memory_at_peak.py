"""vlsr rack counts a backward pass's activations at the most that is alive at once, as vlsr.training_step does, and not saved values and all their gradients together."""
import pytest

from vlsr import rack
from vlsr.bundled import model

SHAPE = rack.model_shape(str(model("qwen3_0p6b")))


def _memory(phase, batch):
    graph = rack._graph(SHAPE, {"build": {"hybrid_training": True, "gdn_chunk_size": 64}, "context": 512}, phase, batch, {})
    held = {}
    for tensor in graph.tensors().values():
        if not tensor.transient and not tensor.scratch:
            held[tensor.cls] = held.get(tensor.cls, 0.0) + tensor.bytes
    return {"level": "hbm", "capacity_bytes": 1e12, "resident_bytes": held, "reserved_bytes": 0.0, "phase": phase, "batch": batch, "context": 512, "build": {"hybrid_training": True, "gdn_chunk_size": 64}}


def test_the_backward_pass_and_the_whole_step_have_one_peak():
    from vlsr.training_step import held
    backward, step = _memory("train_bwd", 2), _memory("train", 2)
    peak = held(rack._graph(SHAPE, step, "train", 2, {}).ops)["activation"]
    for memory in (backward, step):
        assert rack._at_the_peak(SHAPE, memory)["activation"] == pytest.approx(peak)
        assert 0.4 < peak / memory["resident_bytes"]["activation"] < 0.7, "the saved values, and few of their gradients"
        rest = sum(v for k, v in memory["resident_bytes"].items() if k != "activation")
        assert rack.memory_per_chip(SHAPE, memory, "dp", 8)["needed_bytes"] == pytest.approx(peak + rest)


@pytest.mark.parametrize("phase", ["train_fwd", "decode"])
def test_other_steps_count_as_before(phase):
    memory = _memory(phase, 2)
    assert rack._at_the_peak(SHAPE, memory) == memory["resident_bytes"]


def _refusal(batch):
    from vlsr.roofline import roofline_report
    with pytest.raises(ValueError) as refused:
        roofline_report(str(model("qwen3_8b")), "nvidia_b200", phase="train_bwd", batch=batch, context=4096)
    return str(refused.value)


def test_one_chip_counts_the_same_way_and_refuses_with_one_total():
    import re

    from vlsr.roofline import roofline_report
    runs = roofline_report(str(model("qwen3_8b")), "nvidia_b200", phase="train_bwd", batch=4, context=4096)
    assert any("GB of hbm at the peak" in line for line in runs["assumptions"])
    said = _refusal(16)
    totals = [float(x) for x in re.findall(r"needs ([\d.,]+) GB", said)]
    assert len(totals) == 1 and 452 <= totals[0] <= 454.5, said
    assert "resident per rank" not in said and "optimizer moments" not in said
