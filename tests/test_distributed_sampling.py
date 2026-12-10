"""Tensor-parallel inference transfers and consumes complete vocabulary rows."""

from dataclasses import replace
from math import ceil

import pytest

from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Parallelism, Scenario
from noblewoods.stage_workload import partition_workload
from workloads.builders import BuildOptions, build_workload
from workloads.hf import config_from_dict
from test_evaluate_helpers import toy_hw


def workload(tp, *, phase="decode", options=None, softcap=None, vocab=17):
    cfg = config_from_dict({
        "model_type": "llama", "hidden_size": 96, "intermediate_size": 192, "num_hidden_layers": 1,
        "num_attention_heads": 12, "num_key_value_heads": 12, "vocab_size": max(24, ceil(vocab / 8) * 8),
        "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    })
    cfg = replace(cfg, unpadded_vocab_size=vocab, logit_softcap=softcap)
    scenario = Scenario(phase=phase, batch=2, seq_len=6, parallelism=Parallelism(tp=tp),
                        optimizer="adamw" if phase == "train_fwd" else None)
    if tp > 1 and phase != "train_fwd":
        options = replace(options or BuildOptions(), sampling_implementation="materialized")
    return build_workload(cfg, scenario, options)


@pytest.mark.parametrize("tp", [2, 3, 4])
@pytest.mark.parametrize("phase,options,rows", [
    ("decode", BuildOptions(), 2),
    ("prefill", BuildOptions(), 2),
    ("prefill", BuildOptions(prefill_logits="all"), 12),
    ("decode", BuildOptions(decode_tokens=3), 6),
])
def test_shards_are_gathered_before_one_global_draw(phase, options, rows, tp):
    wl = workload(tp, phase=phase, options=options)
    ops = {op.name: op for op in wl.ops}
    head, gather, sample = (ops[name] for name in ("lm_head", "logits.tp_allgather", "sample"))
    assert [o.name for o in (head, gather, sample)] == ["lm_head", "logits.tp_allgather", "sample"]
    assert [o.name for o in wl.ops].count("sample") == 1
    assert (head.m, head.n, head.k) == (rows, ceil(17 / tp), 96)
    local = head.accesses[-1].tensor
    gathered = gather.accesses[-1].tensor
    assert head.accesses[-1] == Access(local, write_bytes=local.bytes)
    assert local.bytes == rows * head.n * 4
    assert gathered != local and gathered.bytes == local.bytes * tp
    assert gather.accesses == (Access(local, read_bytes=local.bytes), Access(gathered, write_bytes=gathered.bytes))
    assert gather.collective == "all_gather" and gather.collective_bytes == gathered.bytes
    assert wl.meta["collectives"][gather.name] == {"axis": "tp", "group_size": tp, "payload_bytes": gathered.bytes}
    assert not local.transient and not gathered.transient
    assert (sample.m, sample.n, sample.compute_fmt) == (rows, 17, "int32")
    assert sample.fusion_group is None and sample.projection_epilogue is None
    scores = Access(gathered, read_bytes=rows * 17 * 4)
    maximum, weights = ops["sample.max"], ops["sample.weights"]
    assert maximum.accesses[0] == weights.accesses[0] == scores
    assert weights.accesses[1].tensor == maximum.accesses[-1].tensor
    assert weights.vector_ops == dict(add=rows * 17, exp=rows * 17)
    levels = [weights.accesses[-1].tensor]
    for depth, width in enumerate([9, 5, 3, 2], 1):
        combine = ops[f"sample.sum.{depth}"]
        child = levels[-1]
        mass = combine.accesses[-1].tensor
        assert combine.accesses == (Access(child, read_bytes=child.bytes), Access(mass, write_bytes=mass.bytes))
        assert mass.bytes == rows * (width + width % 2) * 4
        levels.append(mass)
    assert levels[0].bytes == rows * 18 * 4
    parent = wl.tensors()["buf.sample_uniform"]
    for depth in reversed(range(1, len(levels))):
        split = ops[f"sample.split.{depth}"]
        child = levels[depth]
        assert split.accesses == (Access(parent, read_bytes=child.bytes / 2), Access(child, child.bytes, child.bytes))
        parent = child
    select = ops["sample.select"]
    assert select.accesses[:2] == (Access(parent, read_bytes=rows * 9 * 4),
                                  Access(levels[0], read_bytes=levels[0].bytes))
    flags = select.accesses[-1].tensor
    assert sample.accesses == (Access(flags, read_bytes=rows * 17 * 4),
                               Access(wl.tensors()["buf.sampled_token"], write_bytes=rows * 4))


def test_softcap_and_widening_are_charged_on_the_valid_entries():
    ops = {o.name: o for o in workload(2, options=BuildOptions(score_fmt="bf16"), softcap=30.).ops}
    n = 2 * 17
    cap, maximum, weights = (ops[name] for name in ("sample.cap", "sample.max", "sample.weights"))
    assert cap.accesses[0].read_bytes == n * 2 and cap.accesses[0].tensor.name == "buf.gathered_logits"
    capped = cap.accesses[-1].tensor
    assert not capped.transient and capped.bytes == n * 4
    assert maximum.accesses[0] == weights.accesses[0] == Access(capped, read_bytes=capped.bytes)
    assert weights.accesses[1].tensor == maximum.accesses[-1].tensor
    assert cap.vector_ops == dict(convert=n, compare=4 * n, add=n, exp=n, div=2 * n, mul=2 * n)
    assert maximum.vector_ops == dict(compare=n)
    assert weights.vector_ops == dict(add=n, exp=n)


@pytest.mark.parametrize("vocab", [1, 2])
def test_one_sibling_pair_selects_without_an_internal_level(vocab):
    ops = {o.name: o for o in workload(4, vocab=vocab).ops}
    assert not any(name.startswith(("sample.sum", "sample.split")) for name in ops)
    assert ops["sample.weights"].accesses[-1].tensor.bytes == 2 * 2 * 4
    assert ops["sample.select"].accesses[0].tensor.name == "buf.sample_uniform"
    assert ops["sample"].n == vocab


def test_explicit_single_rank_projection_uses_its_sampling_epilogue():
    wl = workload(1, options=BuildOptions(sampling_implementation="row_epilogue"))
    head, sample = wl.ops[-2:]
    assert (head.name, sample.name, sample.n) == ("lm_head", "sample", 17)
    assert head.fusion_group == sample.fusion_group and sample.projection_epilogue == "row_sample"
    assert sample.accesses == (Access(head.accesses[-1].tensor, read_bytes=2 * 17 * 4),)
    assert head.accesses[-1].tensor.transient
    assert "logits.tp_allgather" not in wl.meta["collectives"]


def test_training_keeps_vocabulary_parallel_loss():
    wl = workload(4, phase="train_fwd")
    head, loss, reduction = wl.ops[-3:]
    assert (head.name, loss.name, reduction.name) == ("lm_head", "cross_entropy", "ce.tp_allreduce")
    assert (loss.m, loss.n) == (12, 5)
    assert reduction.collective_bytes == 3 * 12 * 4 and not reduction.accesses
    assert head.fusion_group == loss.fusion_group
    assert loss.accesses == (Access(head.accesses[-1].tensor, read_bytes=12 * 5 * 4),)
    assert not any(o.name == "sample" for o in wl.ops)


def test_overlapped_schedule_pays_for_the_gather_and_waits_for_its_result():
    wl = partition_workload(workload(2), "head").workload
    hw = toy_hw(system={"chips": 2, "interconnect": {"topology": "ring", "link_bandwidth": "1GB/s",
                                                     "links_per_chip": 1, "latency_us": 1, "energy_pj_per_bit": 1}})
    report = evaluate(hw, wl, comm_overlap=True)
    by_name = {r.name: r for r in report.ops}
    head, gather, sample = [by_name[name] for name in ("lm_head", "logits.tp_allgather", "sample")]
    assert gather.start_s >= head.start_s + head.time_s
    ranks = [head, gather, *[r for r in report.ops if r.name.startswith("sample")]]
    for upstream, downstream in zip(ranks, ranks[1:]):
        assert downstream.start_s >= upstream.start_s + upstream.time_s - 1e-18
    for op in wl.ops:
        if op.vector_dependency:
            assert by_name[op.name].terms_s["vector_dependency"] == pytest.approx(len(op.vector_dependency) * 1e-9)
            assert by_name[op.name].time_s >= len(op.vector_dependency) * 1e-9 - 1e-18
    assert by_name["sample.max"].time_s >= 5e-9
    assert sample.time_s >= 6e-9
    assert report.tokens_per_step == 2
    placed = {p.tensor: p for p in report.residency}
    local = placed["buf.logits"]
    full = placed["buf.gathered_logits"]
    assert (local.bytes, full.bytes) == (2 * 9 * 4, 2 * 18 * 4)
    assert local.traffic_bytes == 2 * local.bytes
    assert full.traffic_bytes == full.bytes + 2 * 2 * 17 * 4
    assert sum(gather.bytes_by_level.values()) == local.bytes + full.bytes
    assert gather.energy_by_component["memory:sram"] == pytest.approx((local.bytes + full.bytes) * 8 * 0.25e-12)
    assert gather.energy_by_component["interconnect"] > 0
    assert sum(sample.bytes_by_level.values()) == 2 * 17 * 4 + 2 * 4
    level_bytes = sum(r.bytes for r in report.residency if r.tensor.startswith("buf.sample_mass."))
    assert level_bytes == 2 * (18 + 10 + 6 + 4 + 2) * 4


def test_balanced_mass_levels_preserve_small_probabilities_across_shards():
    """Interpret the emitted level extents on rows with many small positive masses."""
    import numpy as np

    vocab = 128_255
    wl = workload(4, vocab=vocab)
    ops = {op.name: op for op in wl.ops}
    rng_uniform = np.array([0.9995, 0.625], dtype=np.float32)
    # Store a different row in each query's slice of the rank-major gather.
    # A huge value in the padded lane would dominate either row if sampled.
    local_width = ops["lm_head"].n
    rank_blocks = np.full((4, 2, local_width), -18, dtype=np.float32)
    rank_blocks[0, 0, 0] = 0
    rank_blocks[-1, 1, -2] = 0
    rank_blocks[-1, :, -1] = 100
    values = rank_blocks.transpose(1, 0, 2).reshape(2, -1)[:, :ops["sample.max"].n]
    mass = np.exp(values - values.max(axis=1, keepdims=True))

    def store_level(op, valid):
        buf = op.accesses[-1].tensor
        level = np.zeros((2, int(buf.bytes) // (2 * 4)), dtype=np.float32)
        level[:, :valid.shape[1]] = valid
        return level

    levels = [store_level(ops["sample.weights"], mass)]
    for op in wl.ops:
        if op.name.startswith("sample.sum."):
            child = levels[-1].reshape(2, op.n, 2)
            levels.append(store_level(op, child.sum(axis=2)))
    threshold = rng_uniform[:, None] * levels[-1].sum(axis=1, keepdims=True)
    for level in reversed(levels):
        left, right = level[:, ::2], level[:, 1::2]
        threshold = threshold[:, :left.shape[1]]
        choose_right = (threshold >= left) & (right > 0)
        child = np.empty_like(level)
        child[:, ::2] = np.where(choose_right, -1, threshold)
        residual = np.zeros_like(left)
        np.subtract(threshold, left, where=choose_right, out=residual)
        child[:, 1::2] = np.where(choose_right, residual, -1)
        threshold = child
    assert np.all(np.sum(threshold >= 0, axis=1) == 1)
    actual = np.argmax(threshold >= 0, axis=1)
    assert np.all(actual < vocab)
    # Compare probability intervals, allowing fp32 rounding of the root mass and draw.
    # One threshold must reach the low-probability tail on another rank.
    reference = np.cumsum(mass, axis=1, dtype=np.float64)
    draws = rng_uniform * reference[:, -1]
    for row, index in enumerate(actual):
        lower = reference[row, index - 1] if index else 0
        tol = 4 * np.finfo(np.float32).eps * reference[row, -1]
        assert lower - tol <= draws[row] <= reference[row, index] + tol
    assert actual[0] > local_width and actual[1] == vocab - 1


def test_dependency_uses_each_executing_units_clock_and_survives_export():
    from noblewoods.ir import Op
    from noblewoods.mappers import EvaluationError
    from noblewoods.run import workload_from_dict, workload_to_dict
    from test_evaluate_helpers import wl_of

    hw = toy_hw()
    matrix, vector = hw.compute
    exp_unit = replace(vector, name="exponent", freq_ghz=0.5, vector_rates={"exp": 256})
    vector = replace(vector, vector_rates={k: v for k, v in vector.vector_rates.items() if k != "exp"},
                     concurrent_with=("exponent",))
    hw = replace(hw, compute=(matrix, vector, exp_unit))
    op = Op("transform", "vector", "decode", 3., "fp32", vector_ops={"add": 2., "exp": 1.},
            vector_dependency=("add", "exp", "add"))
    wl = workload_from_dict(workload_to_dict(wl_of([op])))
    assert wl.ops[0] == op
    row, = evaluate(hw, wl).ops
    assert row.terms_s["vector_dependency"] == pytest.approx(4e-9, abs=1e-16)
    assert row.time_s >= 4e-9
    with pytest.raises(EvaluationError, match="vector_dependency"):
        evaluate(hw, wl_of([replace(op, vector_dependency=("exp", "exp"))]))


def test_fp32_softcap_is_finite_for_extreme_logits():
    import numpy as np

    # Interpret the softcap stages on both sides of zero and at saturation.
    op = next(o for o in workload(2, softcap=30.).ops if o.name == "sample.cap")
    assert op.vector_dependency == ("div", "compare", "mul", "exp", "add", "div", "compare", "mul", "compare")
    values = np.array([-1500., -2., -1.e-10, 0., 1.e-10, 2., 1500.], dtype=np.float32)
    def softcap(values, cap):
        with np.errstate(over="ignore", under="ignore", invalid="raise"):
            ratio = np.abs(values / cap)
            z = np.expm1(-2 * ratio)
            return np.where(ratio <= 2**-12, values, cap * np.copysign(z / (2 + z), values))

    cap = np.float32(30.)
    capped = softcap(values, cap)
    weights = np.exp(capped - capped.max())
    np.testing.assert_allclose(capped, cap * np.tanh(values.astype(np.float64) / cap), rtol=2e-7)
    assert weights[-1] == 1 and np.isfinite(weights).all()
    tiny = np.array([-1.e-7, 1.e-7], dtype=np.float32)
    np.testing.assert_array_equal(softcap(tiny, np.finfo(np.float32).max), tiny)
    # Adjacent scores need not retain their ordering after approximate vector math.
    adjacent = np.array([1827883887, 1827883888], dtype=np.uint32).view(np.float32)
    capped = softcap(adjacent, np.float32(2**90))
    with np.errstate(over="raise", invalid="raise"):
        weights = np.exp(capped - capped.max())
    assert weights.max() == 1 and np.isfinite(weights).all()
    for invalid in (float("nan"), float("inf"), -1, 1.e-60, 1.e60):
        with pytest.raises(ValueError, match="logit softcap"):
            workload(2, softcap=invalid)
