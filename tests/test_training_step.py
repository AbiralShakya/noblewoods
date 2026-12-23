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
