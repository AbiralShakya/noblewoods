"""Physical accounting and numerical checks for bounded vocabulary sampling."""

from dataclasses import replace
from math import ceil

import numpy as np
import pytest

from vlsr.evaluate import evaluate
from vlsr.ir import Access, Parallelism, Scenario
from vlsr.stage_workload import partition_workload
from test_evaluate_helpers import toy_hw
from workloads.builders import BuildOptions, build_workload
from workloads.hf import config_from_dict


def workload(vocab=17, tp=3, *, phase="decode", softcap=None, batch=2, **options):
    options.setdefault("sampling_implementation", "streaming")   # this file tests the streaming lowering
    cfg = config_from_dict({
        "model_type": "llama", "hidden_size": 96, "intermediate_size": 192, "num_hidden_layers": 1,
        "num_attention_heads": 12, "num_key_value_heads": 12, "vocab_size": max(24, ceil(vocab / 8) * 8),
        "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    })
    scenario = Scenario(phase, batch, 6, parallelism=Parallelism(tp=tp),
                        optimizer="adamw" if phase in ("train", "train_fwd") else None)
    return build_workload(replace(cfg, unpadded_vocab_size=vocab, logit_softcap=softcap),
                          scenario, BuildOptions(**options))


@pytest.mark.parametrize("policy,passes", [("categorical", ("max", "sum", "select")), ("greedy", ("greedy",))])
@pytest.mark.parametrize("vocab,tp,columns", [(17, 3, 4), (1, 4, 2), (25, 2, 1)])
def test_each_pass_prices_full_shard_slices_and_operates_on_valid_ids(policy, passes, vocab, tp, columns):
    wl = workload(vocab, tp, decode_tokens=3, sampling_tile_columns=columns, sampling_policy=policy,
                  score_fmt="bf16")
    rows, shard = 6, ceil(vocab / tp)
    tile = wl.tensors()["buf.sample_tile"]
    local = wl.tensors()["buf.logits"]
    chosen = wl.tensors()["buf.sampled_token"]
    width = min(columns, shard) * tp
    assert tile.bytes == 4 * rows * (1 << (width - 1).bit_length())
    assert local.bytes == rows * shard * 2
    assert chosen.bytes == rows * 4 and chosen.fmt == "int32" and not chosen.scratch
    assert all(t.bytes == rows * 4 for n, t in wl.tensors().items()
               if n.startswith("buf.sample") and t != tile)
    assert wl.meta["sampling"]["passes"] == len(passes)
    assert wl.meta["sampling"]["tile_bytes_per_rank"] == tile.bytes
    ops = {op.name: op for op in wl.ops}
    gathers = [op for op in wl.ops if op.name.startswith("sample.") and op.collective]
    assert len(gathers) == len(passes) * ceil(shard / columns)
    for phase in passes:
        for offset in range(0, shard, columns):
            count = min(columns, shard - offset)
            valid = sum(min(count, max(0, vocab - rank * shard - offset)) for rank in range(tp))
            root = f"sample.{phase}.{offset}."
            gather = ops[root + "allgather"]
            received = rows * count * tp * 2
            assert gather.collective == "all_gather" and gather.collective_bytes == received
            payload = received / tp
            if count < shard:
                pack = ops[root + "pack"]
                assert pack.gather_rows == rows and pack.gather_row_bytes == count * 2
                assert pack.accesses == (Access(local, read_bytes=payload), Access(tile, write_bytes=payload))
                assert gather.accesses == (Access(tile, read_bytes=payload, write_bytes=received - payload),)
            else:
                assert root + "pack" not in ops
                assert gather.accesses == (Access(local, read_bytes=payload), Access(tile, write_bytes=received))
            assert wl.meta["collectives"][gather.name]["group_size"] == tp
            action = ops[root + ("scores" if phase in ("max", "greedy") else "weights")]
            assert (action.m, action.n) == (rows, valid)
            assert action.vector_ops["convert"] == rows * valid
            if phase in ("sum", "select"):
                assert action.vector_ops["exp"] == rows * valid
            assert next(a for a in action.accesses if a.tensor == tile).read_bytes == rows * valid * 2
    assert sum(op.collective_bytes for op in gathers) == len(passes) * tp * local.bytes
    assert wl.ops[-1].accesses[-1].tensor == chosen


def test_head_only_report_charges_every_tile_and_its_resident_route():
    tp, vocab = 3, 17
    wl = partition_workload(workload(vocab, tp, sampling_tile_columns=4), "head").workload
    hw = toy_hw(system={"chips": tp, "interconnect": {"topology": "ring", "link_bandwidth": "1GB/s",
                                                      "links_per_chip": 1, "latency_us": 1, "energy_pj_per_bit": 1}})
    report = evaluate(hw, wl, comm_overlap=True)
    ops = {op.name: op for op in wl.ops}
    rows = {o.name: o for o in report.ops}
    gathers = [o for o in wl.ops if o.collective == "all_gather"]
    assert len(gathers) == 6
    for gather in gathers:
        row = rows[gather.name]
        assert sum(row.bytes_by_level.values()) == gather.read_bytes + gather.write_bytes
        assert row.energy_by_component["memory:sram"] == pytest.approx(
            (gather.read_bytes + gather.write_bytes) * 8 * 0.25e-12)
        assert row.energy_by_component["interconnect"] == pytest.approx(gather.collective_bytes * (tp-1)/tp * 8e-12)
        assert row.start_s + 1.e-18 >= rows["lm_head"].start_s + rows["lm_head"].time_s
        pack = rows[gather.name.rsplit(".", 1)[0] + ".pack"]
        assert sum(pack.bytes_by_level.values()) == 2 * gather.read_bytes
        assert row.start_s + 1.e-18 >= pack.start_s + pack.time_s
        phase = gather.name.split(".")[1]
        consume = rows[gather.name.rsplit(".", 1)[0] + (".maximum" if phase == "max" else ".weights")]
        assert consume.start_s + 1.e-18 >= row.start_s + row.time_s
    draw = rows["sample.draw"]
    last_total = rows["sample.sum.4.accumulate"]
    assert draw.start_s + 1.e-18 >= last_total.start_s + last_total.time_s
    assert rows["sample.select.0.root"].start_s + 1.e-18 >= draw.start_s + draw.time_s
    assert report.tokens_per_step == 2
    for row in rows.values():
        if ops[row.name].vector_dependency:
            assert row.terms_s["vector_dependency"] >= len(ops[row.name].vector_dependency) * 1e-9 - 1e-18


def _tiles(wl, logits, phase):
    """Recover rank-major tile IDs from emitted gather payloads, including physically padded lanes."""
    rows, vocab = logits.shape
    shard = wl.meta["sampling"]["tile_columns_per_shard"]
    groups = {}
    for op in wl.ops:
        parts = op.name.split(".")
        if parts[:2] == ["sample", phase]:
            groups.setdefault(int(parts[2]), {})[".".join(parts[3:])] = op
    for offset, ops in groups.items():
        if "allgather" in ops:
            gather = ops["allgather"]
            tp = wl.meta["collectives"][gather.name]["group_size"]
        else:
            gather = ops["load"]
            tp = 1
        count = int(gather.read_bytes / (rows * 4))
        assert count == min(shard, ceil(vocab / tp) - offset)
        ids = np.arange(count)[None, :] + offset + ceil(vocab / tp) * np.arange(tp)[:, None]
        ids = ids.ravel()
        valid = ids[ids < vocab]
        yield ops, valid, logits[:, valid], 1 << (len(ids) - 1).bit_length()


def _scores(logits, cap):
    if not cap:
        return logits
    # Evaluate the charged small-argument predicate and expm1 softcap in binary32.
    with np.errstate(over="ignore", under="ignore"):
        c = np.float32(cap)
        ratio = np.abs(logits / c)
        z = np.expm1(np.float32(-2) * ratio)
        return np.where(ratio <= 2**-12, logits, c * np.copysign(z / (2 + z), logits))


def _draw(wl, logits, u, cap=None):
    rows, vocab = logits.shape
    maximum = np.full(rows, -np.inf, dtype=np.float32)
    chosen = np.full(rows, -1, dtype=np.int32)
    greedy = wl.meta["sampling"]["policy"] == "greedy"
    for ops, ids, values, _ in _tiles(wl, logits, "greedy" if greedy else "max"):
        scores = _scores(values, cap)
        tile_max = scores.max(axis=1)
        if greedy:
            tile_id = ids[np.argmax(scores, axis=1)]
            if "order" in ops:
                assert "keep_id" in ops and "keep_max" in ops
            else:
                assert "start_id" in ops and "start_max" in ops
            chosen = np.where(tile_max > maximum, tile_id,
                              np.where(tile_max == maximum, np.minimum(chosen, tile_id), chosen))
        maximum = np.maximum(maximum, tile_max)
    if greedy:
        return chosen

    temperature = np.float32(wl.meta["sampling"]["temperature"])
    for phase in ("sum", "select"):
        prefix = np.zeros(rows, dtype=np.float32)
        carry = np.zeros_like(prefix)
        for ops, ids, values, width in _tiles(wl, logits, phase):
            score = _scores(values, cap)
            with np.errstate(over="ignore", under="ignore"):
                if temperature > 1:
                    shift = ((score / 2 - maximum[:, None] / 2) / temperature) * 2
                else:
                    shift = (score - maximum[:, None]) / temperature
                tree = np.zeros((rows, width), dtype=np.float32)
                tree[:, :len(ids)] = np.exp(shift)
            layers = width.bit_length() - 1
            for depth in range(layers):
                op = ops[f"reduce.{depth}"]
                step = 1 << depth
                left, right = tree[:, step-1::2*step], tree[:, 2*step-1::2*step]
                assert op.vector_ops["add"] == left.size
                empty_right = right == 0
                right += left
                if phase == "select":
                    assert op.vector_ops["compare"] == 2 * left.size
                    left[empty_right] = np.inf
            mass = tree[:, -1]
            before = prefix
            y = mass - carry
            prefix = np.where(mass > 0, np.maximum(before, before + y), before)
            carry = np.where(mass > 0, (prefix - before) - y, carry)
            if phase == "sum":
                acc = ops["accumulate"]
                if "pack" in ops and ids[0]:
                    assert acc.vector_ops["add"] >= 4 * rows
                    assert {a.tensor.name for a in acc.accesses if a.read_bytes} >= {
                        "buf.sample_sum", "buf.sample_compensation"}
                continue
            assert "root" in ops
            tree[:, -1] = np.where((before <= threshold) & (threshold < prefix), threshold - before, -1)
            for depth in reversed(range(layers)):
                step = 1 << depth
                split, t = tree[:, step-1::2*step], tree[:, 2*step-1::2*step]
                assert ops[f"descend.{depth}"].vector_ops["add"] == split.size
                right = (t >= split) & (t >= 0)
                left_value = np.where(right, -1, t)
                # A +infinity split marks a zero-mass right branch.
                t[:] = np.subtract(t, split, out=np.full_like(t, -1), where=right)
                split[:] = left_value
            assert "active" in ops and "id" in ops
            chosen = np.maximum(chosen, np.max(np.where(tree[:, :len(ids)] >= 0, ids, -1), axis=1))
        if phase == "sum":
            assert any(op.name == "sample.draw" for op in wl.ops)
            threshold = prefix * u
    return chosen


def _assert_probability_interval(wl, logits, chosen, uniforms, cap):
    """Independent float64 CDF in the announced rank-block traversal order."""
    order = np.concatenate([ids for _, ids, _, _ in _tiles(wl, logits, "max")])
    np.testing.assert_array_equal(np.sort(order), np.arange(logits.shape[1]))
    score = logits[:, order].astype(np.float64)
    if cap:
        score = cap * np.tanh(score / cap)
    score = (score - score.max(axis=1)[:, None]) / wl.meta["sampling"]["temperature"]
    mass = np.exp(score)
    cumulative = np.cumsum(mass, axis=1)
    targets = uniforms.astype(np.float64) * cumulative[:, -1]
    for row, token in enumerate(chosen):
        index, = np.where(order == token)[0]
        assert mass[row, index] > 0
        tol = 4 * np.finfo(np.float32).eps * cumulative[row, -1]
        lo = cumulative[row, index - 1] if index else 0
        assert lo - tol <= targets[row] <= cumulative[row, index] + tol


@pytest.mark.parametrize("vocab,tp,cols,cap,temp", [(1, 4, 2, None, 1), (3, 4, 2, None, 0.5),
                                                    (17, 3, 4, 2., 3.), (17, 3, 1, None, 2.)])
def test_inverse_cdf_at_endpoints_and_interior(vocab, tp, cols, cap, temp):
    wl = workload(vocab, tp, softcap=cap, sampling_temperature=temp, sampling_tile_columns=cols)
    values = np.random.default_rng(31).normal(size=(2, vocab)).astype(np.float32)
    values[0, 0], values[1, -1] = np.finfo(np.float32).max, -np.finfo(np.float32).max
    for uniforms in ([0, np.nextafter(np.float32(1), np.float32(0))], [.321, .728]):
        u = np.asarray(uniforms, dtype=np.float32)
        selected = _draw(wl, values, u, cap)
        _assert_probability_interval(wl, values, selected, u, cap)


def test_compensated_row_state_preserves_many_small_tile_masses():
    vocab, tp = 4097, 2
    wl = workload(vocab, tp, sampling_tile_columns=16)
    values = np.full((2, vocab), -21., dtype=np.float32)
    values[0, 0] = values[1, -1] = 0
    u = np.asarray([1 - 2**-20, .5], dtype=np.float32)
    chosen = _draw(wl, values, u)
    assert chosen[0] != 0 and chosen[1] == vocab - 1
    _assert_probability_interval(wl, values, chosen, u, None)


def test_greedy_ties_use_smallest_global_id_across_tiles_and_ranks():
    wl = workload(sampling_policy="greedy", sampling_tile_columns=2)
    values = np.zeros((2, 17), dtype=np.float32)
    # ID 6 is in the first tile. ID 2 arrives in the next tile.
    values[0, [2, 6]] = 1
    values[1, [9, 16]] = 3
    np.testing.assert_array_equal(_draw(wl, values, None), [2, 9])
    assert "buf.sample_uniform" not in wl.tensors()


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_single_rank_default_draw_reads_local_tiles_and_returns_global_ids(phase):
    vocab = 2051
    wl = workload(vocab, 1, phase=phase)
    policy = wl.meta["sampling"]
    assert (policy["implementation"], policy["policy"], policy["passes"]) == ("streaming", "categorical", 3)
    assert not any(op.collective for op in wl.ops)
    assert all(op.projection_epilogue != "row_sample" for op in wl.ops)
    rows, columns = policy["rows_per_rank"], policy["tile_columns_per_shard"]
    assert rows == 2 and 0 < columns < vocab
    local, tile = (wl.tensors()[n] for n in ("buf.logits", "buf.sample_tile"))
    assert tile.bytes == 4 * rows * (1 << (columns - 1).bit_length())
    assert tile.bytes < local.bytes
    for pass_name in ("max", "sum", "select"):
        loads = [o for o in wl.ops if o.name.startswith("sample." + pass_name + ".") and o.name.endswith(".load")]
        assert len(loads) == ceil(vocab / columns)
        for offset, load in zip(range(0, vocab, columns), loads, strict=True):
            payload = 4 * rows * min(vocab - offset, columns)
            assert load.accesses == (Access(local, read_bytes=payload), Access(tile, write_bytes=payload))
    values = np.full((rows, vocab), -120, dtype=np.float32)
    values[0, [1, vocab - 1]], values[1, columns] = 0, 0
    u = np.array([.75, 0], dtype=np.float32)
    selected = _draw(wl, values, u)
    np.testing.assert_array_equal(selected, [vocab - 1, columns])
    _assert_probability_interval(wl, values, selected, u, None)
    report = evaluate(toy_hw(), wl)
    assert report.feasible and report.tokens_per_step == wl.tokens_per_step
    assert report.energy_by_component.get("interconnect", 0) == 0
    assert next(r for r in report.residency if r.tensor == local.name).traffic_bytes == 4 * local.bytes
    assert report.ops[-1].name == wl.ops[-1].name and report.ops[-1].time_s > 0


def test_single_rank_tile_must_fit_its_physical_placement():
    from vlsr.mappers import CapacityError

    wl = partition_workload(workload(17, 1, sampling_tile_columns=4), "head").workload
    tile = wl.tensors()["buf.sample_tile"]
    hardware = toy_hw()
    def size_sram(size):
        return replace(hardware, memory=[replace(hardware.memory[0], capacity_bytes=size), hardware.memory[1]])
    pinned = {tile.name: "sram"}
    fit = evaluate(size_sram(tile.bytes), wl, pin=pinned)
    assert fit.feasible and fit.levels[0].used_bytes == tile.bytes
    assert next(r for r in fit.residency if r.tensor == tile.name).level == "sram"
    with pytest.raises(CapacityError, match="sample_tile.*pinned to 'sram'"):
        evaluate(size_sram(tile.bytes - 1), wl, pin=pinned)


def test_single_rank_streaming_and_materialized_policies_obey_the_same_capacity():
    from vlsr.mappers import CapacityError

    hardware = toy_hw()
    near, bulk = hardware.memory
    constrained = replace(hardware, memory=[replace(near, capacity_bytes=4096), bulk])
    pin = {"cls:activation": "sram", "cls:weight": "dram", "cls:embedding_table": "dram"}
    streamed = partition_workload(workload(257, 1, sampling_tile_columns=8), "head").workload
    materialized = partition_workload(workload(257, 1, sampling_implementation="materialized"), "head").workload
    assert not any(op.collective for op in materialized.ops)
    assert "buf.gathered_logits" not in materialized.tensors()
    assert materialized.ops[-1].accesses[-1].tensor.name == "buf.sampled_token"
    assert evaluate(constrained, streamed, pin=pin).levels[0].used_bytes <= 4096
    assert evaluate(hardware, materialized, pin=pin).levels[0].used_bytes > 4096
    with pytest.raises(CapacityError, match="pinned to 'sram'"):
        evaluate(constrained, materialized, pin=pin)


@pytest.mark.parametrize("tp,opts", [(2, {}), (1, {"sampling_temperature": 2}), (1, {"sampling_policy": "greedy"})])
def test_fused_row_epilogue_requires_compatible_request(tp, opts):
    with pytest.raises(ValueError, match="row_epilogue.*one TP rank.*categorical.*unit temperature"):
        workload(tp=tp, sampling_implementation="row_epilogue", **opts)


def test_training_keeps_the_distributed_cross_entropy():
    training = workload(phase="train_fwd")
    assert training.ops[-1].name == "ce.tp_allreduce"
    assert all(not op.name.startswith("sample") for op in training.ops)


@pytest.mark.parametrize("opts", [
    {"sampling_tile_columns": 0}, {"sampling_tile_columns": True}, {"sampling_tile_columns": 1.5},
    {"sampling_policy": "top_k"}, {"sampling_implementation": "unknown"},
    {"sampling_temperature": 0}, {"sampling_temperature": float("inf")}, {"sampling_temperature": True},
    {"sampling_implementation": "materialized", "sampling_temperature": 2},
    {"sampling_policy": "greedy", "sampling_temperature": 2},
])
def test_invalid_sampler_configuration_is_rejected(opts):
    with pytest.raises(ValueError, match="sampling"):
        workload(**opts)


def test_standalone_model_prices_full_draw_in_the_decode_step():
    hw = toy_hw(system={"chips": 2, "interconnect": {"topology": "ring", "link_bandwidth": "1GB/s",
                                                     "links_per_chip": 1, "latency_us": 1, "energy_pj_per_bit": 1}})
    wl = workload(17, 2, sampling_tile_columns=4)
    report = evaluate(hw, wl)
    assert report.tokens_per_step == wl.batch == 2
    placed = {r.tensor: r for r in report.residency}
    assert placed["buf.logits"].traffic_bytes == 4 * placed["buf.logits"].bytes
    assert placed["buf.sample_uniform"].traffic_bytes == wl.batch * 4
    assert report.ops[-1].name == "sample.select.8.id"
    assert report.ops[-1].time_s > 0
    assert report.energy_by_component["interconnect"] > 0
    assert report.system_energy_j == pytest.approx(2 * sum(report.energy_by_component.values()))


def test_vector_class_order_does_not_depend_on_string_hashing():
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    tests = Path(__file__).resolve().parent
    script = ("import json; from test_streaming_sampling import workload; "
              "print(json.dumps([[op.name, list(op.vector_ops)] for op in workload(17, 3).ops if op.vector_ops]))")
    orders = []
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed,
               "PYTHONPATH": os.pathsep.join([str(tests.parent), str(tests), os.environ.get("PYTHONPATH", "")])}
        done = subprocess.run([sys.executable, "-c", script], cwd=tests, env=env, capture_output=True, text=True,
                              check=True)
        orders.append(json.loads(done.stdout))
    assert any(len(classes) > 1 for _, classes in orders[0])
    assert orders[0] == orders[1] == orders[2]


# Gumbel-max lowering. Hand counts per valid score (workloads/sampling.py): widen 1 (bf16 scores), Philox4x32-10
# amortised 10 + 1 multiplies, 15 add-class ops, 1 int-to-float convert; two logs (exp class), one noise add,
# compare + select for the running maximum.
@pytest.mark.parametrize("tp", [1, 3])
def test_gumbel_max_reads_each_score_once_with_hand_counted_work(tp):
    vocab, rows = 17, 6
    wl = workload(vocab, tp, decode_tokens=3, sampling_implementation="gumbel_max", score_fmt="bf16")
    shard = ceil(vocab / tp)
    points = rows * shard
    ops = {op.name: op for op in wl.ops if op.name.startswith("sample.")}
    draw = ops["sample.gumbel"]
    assert draw.vector_ops == pytest.approx({"convert": 2 * points, "exp": 2 * points, "add": 16 * points,
                                             "compare": 2 * points, "mul": 11 * points})
    logits = wl.tensors()["buf.logits"]
    assert sum(a.read_bytes for a in draw.accesses if a.tensor is logits) == points * 2
    assert wl.meta["sampling"]["passes"] == 1
    if tp == 1:
        assert set(ops) == {"sample.gumbel"}
    else:
        gather = ops["sample.pairs_allgather"]
        assert gather.collective == "all_gather" and gather.collective_bytes == rows * tp * 8
        assert ops["sample.combine"].vector_ops == {"compare": 2 * rows * (tp - 1)}


def test_gumbel_max_greedy_is_one_compare_pass():
    # Greedy: widen (bf16 -> fp32) and compare + select per score, no generator and no logs.
    wl = workload(17, 1, decode_tokens=3, sampling_implementation="gumbel_max", sampling_policy="greedy",
                  score_fmt="bf16")
    points = 6 * 17
    draw = {op.name: op for op in wl.ops}["sample.gumbel"]
    assert draw.vector_ops == pytest.approx({"convert": points, "compare": 2 * points})
