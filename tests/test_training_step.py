"""What a training step keeps, runs again and shares out (vlsr.training_step), against counts by hand."""
from collections import defaultdict
from pathlib import Path

import pytest

from vlsr import split_step, training_step
from vlsr.run import make_scenario
from workloads.builders import BuildOptions
from workloads.hf import load_config

ROOT = Path(__file__).resolve().parents[1]
BF16 = dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")


def step(name, tokens, *, optimizer="adamw", batch=1, **edit):
    edit = split_step.StepEdit(**edit)
    options = BuildOptions(gdn_chunk_size=64, hybrid_training=True, **({"muon_ns_iterations": 5} if optimizer == "muon" else {}))
    return split_step.rank_workload(load_config(str(ROOT / "data/models" / name / "config.json")), make_scenario("train", batch, tokens, BF16, None, optimizer), options, edit)


def flops(wl):
    out = defaultdict(float)
    for op in wl.ops:
        if op.kind == "matmul":
            out["again" if op.name.endswith(training_step.AGAIN) else op.phase] += op.flops
    return out


D, HEADS, KV, FF, LAYERS, VOCAB = 4096, 4096, 1024, 12288, 36, 151936          # Qwen3-8B


def test_peak_of_the_dense_step():
    """The peak is at the loss: everything kept, the scores and their gradient (FP32), and the last hidden vectors' neighbours."""
    tokens = 4096
    peak = training_step.peak_activations(step("qwen3_8b", tokens).ops)
    layer = 2 * tokens * (2 * D + 2 * D + 2 * (HEADS + KV) + KV + HEADS + 3 * FF)
    assert peak["at"] == "cross_entropy.bwd"
    assert peak["bytes"] == pytest.approx(LAYERS * layer + 2 * 4 * tokens * VOCAB, rel=0.01)


def test_recomputation_by_hand():
    tokens = 4096
    kept, again = step("qwen3_8b", tokens), step("qwen3_8b", tokens, recompute="layers")
    work, more = flops(kept), flops(again)
    assert (more["train_fwd"], more["train_bwd"]) == (work["train_fwd"], work["train_bwd"])
    # Everything the backward pass reads is made again. The last product of a layer, mlp.down, is not: only the next layer reads its result.
    attention = 2 * (HEADS + KV) * 0 + 2 * 2 * 32 * 128 * tokens * (tokens + 1) / 2
    layer = 2 * tokens * D * (HEADS + 2 * KV + HEADS + 2 * FF) + attention
    assert more["again"] == pytest.approx(LAYERS * layer, rel=1e-9)
    assert not [op for op in again.ops if op.name.endswith("mlp.down.again")]
    peak = training_step.peak_activations(again.ops)["bytes"]
    assert peak == pytest.approx(LAYERS * 2 * tokens * D + 2 * 4 * tokens * VOCAB, rel=0.02)      # one hidden vector a layer, and the loss


@pytest.mark.parametrize("name", ["qwen3_5_2b", "nemotron_cascade3_30b_a3b", "glm5_3_flash", "kimi_k3_1_pro", "deepseek_v4_1_flash"])
def test_recomputation_reads_only_what_exists(name):
    """Every value a replayed or backward operation reads was kept across layers or made again before it."""
    wl = step(name, 512, recompute="layers")
    made, forward_only = set(), set()
    for op in wl.ops:
        for a in op.accesses:
            t = a.tensor
            if t.name.startswith("again.") and a.read_bytes:
                assert t.name in made, (op.name, t.name)
            if a.write_bytes:
                made.add(t.name)
    assert training_step.peak_activations(wl.ops)["bytes"] < training_step.peak_activations(step(name, 512).ops)["bytes"] / 1.5


def test_zero_shares_the_optimizer():
    whole, shared = step("qwen3_8b", 1024, parallelism={"dp": 8}, batch=1), step("qwen3_8b", 1024, parallelism={"dp": 8}, batch=1, zero=True)
    a, b = split_step.held_bytes(whole), split_step.held_bytes(shared)
    parameters = 8.19e9
    assert a["optimizer_state"] == pytest.approx(8 * parameters, rel=1e-3) and b["optimizer_state"] == pytest.approx(a["optimizer_state"] / 8)
    assert b["master_weight"] == pytest.approx(a["master_weight"] / 8) and b["gradient"] <= a["gradient"]
    sums = lambda wl: [row for row in split_step.rank_collectives(wl) if row[0] == "p2p"]
    sent = lambda wl: sum(size * count for _, size, _, count, _ in sums(wl))
    gradient = 4 * parameters
    assert sent(whole) == pytest.approx(2 * 7 / 8 * gradient, rel=1e-3)                          # a ring: reduce-scatter, then all-gather
    assert sent(shared) == pytest.approx(7 / 8 * gradient, rel=1e-3)                             # its first half
    (gather,) = [row for row in split_step.rank_collectives(shared) if row[0] == "all_gather"]
    assert gather[1] == pytest.approx(2 * parameters, rel=1e-3)                                  # new BF16 weights


def test_zero_hands_muon_whole_matrices():
    whole, shared = (step("qwen3_0p6b", 512, optimizer="muon", parallelism={"dp": 4}, zero=z) for z in (False, True))
    work = [sum(op.flops for op in wl.ops if op.phase == "optimizer" and op.kind == "matmul") for wl in (whole, shared)]
    assert 0.25 <= work[1] / work[0] < 0.26                                                       # 196 matrices divide almost evenly over 4 chips


def test_muon_flops_by_hand():
    """Five iterations of X <- aX + (bA + cA^2) X, A = X X^T: 2 m^2 n + 2 m^3 + 2 m^2 n, m the shorter side (Jordan et al., 2024)."""
    work = sum(op.flops for op in step("qwen3_0p6b", 512, optimizer="muon").ops if op.phase == "optimizer" and op.kind == "matmul")
    d, ff = 1024, 3072
    sides = [(d, 2048), (d, 1024), (d, 1024), (d, 2048), (d, ff), (d, ff), (d, ff)]               # q, k, v, o, gate, up, down
    assert work == 28 * 5 * sum(4 * m * m * n + 2 * m ** 3 for m, n in sides)


# ---------------------------------------------------------------- recipes and lookup tables (docs/predictions/training_memory.md)

TABLE = 160_003_584 * 128                               # Qwen4-35B-A3B's n-gram table: rows x width


def bytes_of(wl):
    return training_step.held(wl.ops)


@pytest.mark.parametrize("recipe, a_parameter", [(None, 18), ("megatron", 18), ("precision-aware", 14), ("precision-aware-bf16", 10), ("adamw-8bit", 10 + 2 * (1 + 4 / 256))])
def test_bytes_a_parameter(recipe, a_parameter):
    held = bytes_of(step("llama3_1_8b", 512, train_format=recipe))
    parameters = 8_030_261_312                          # the 32,000 or so bytes of fixed rotary tables are activations here
    assert sum(v for k, v in held.items() if k != "activation") == pytest.approx(a_parameter * parameters, rel=1e-3)


def test_a_table_updated_by_rows():
    dense, rows, host = (bytes_of(step("qwen4_35b_a3b", 2048, train_table=t)) for t in (None, "rows", "host"))
    touched = 2048 * 16 * 128
    assert dense["gradient"] - rows["gradient"] == pytest.approx(4 * (TABLE - touched), rel=1e-9)
    assert rows["optimizer_state"] == dense["optimizer_state"] and rows["master_weight"] == dense["master_weight"]
    assert dense["master_weight"] - host["master_weight"] == 4 * TABLE
    assert dense["optimizer_state"] - host["optimizer_state"] == 8 * TABLE
    assert dense["embedding_table"] - host["embedding_table"] == 2 * TABLE


def test_the_optimizer_touches_only_those_rows():
    ops = {op.name: op for op in step("qwen4_35b_a3b", 2048, train_table="host").ops}
    assert not any(name.endswith("ple.gather.grad_zero") for name in ops)
    update = ops["opt.L1.ple.table.adamw_rows"]
    assert update.m == 2048 * 16 and update.n == 128
    assert sum(a.read_bytes for a in update.accesses) == 4 * 4 * 2048 * 16 * 128         # master, two moments and the gradient in FP32


def test_what_crosses_the_host_link():
    edit = split_step.StepEdit(train_table="host")
    split_step.rank_workload(load_config(str(ROOT / "data/models/qwen4_35b_a3b/config.json")), make_scenario("train", 1, 2048, BF16, None, "adamw"),
                             BuildOptions(gdn_chunk_size=64, hybrid_training=True), edit)
    (row,) = edit.moved
    assert row["bytes"] == 2048 * 16 * 128 * 12 and row["off_chip_bytes"] == 12 * TABLE


def test_a_remainder_is_read_with_its_weight():
    """FP32 master = the BF16 weight and 16 more bits, so the update reads both: 2 + 2 + 2 + 8 bytes in and 2 + 2 + 8 out."""
    op = next(o for o in step("qwen3_8b", 256, train_format="precision-aware").ops if o.name == "opt.L0.attn.q_proj.adamw")
    n = 4096 * 4096
    assert (sum(a.read_bytes for a in op.accesses), sum(a.write_bytes for a in op.accesses)) == (14 * n, 12 * n)


def test_refusals_say_why():
    with pytest.raises(ValueError, match="Adam only"):
        step("qwen3_8b", 256, optimizer="muon", train_format="precision-aware")
    with pytest.raises(ValueError, match="no n-gram lookup table"):
        step("qwen3_8b", 256, train_table="rows")
    with pytest.raises(ValueError, match="train_format"):
        step("qwen3_8b", 256, train_format="fp4")
