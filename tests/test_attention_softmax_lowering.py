"""Inference attention softmax with deferred normalization (FlashAttention-2, ICLR 2024, Section 3.1.1 and Algorithm 1
line 12; flash-attention csrc/flash_attn/src/softmax.h lines 179 and 183 at 0d03763): per score the max compare, the
subtract, the exp and the sum; one divide (the reciprocal of the row sum) per query row; one normalization
multiply per score (tests/test_softmax_reciprocal.py). Counts below are derived by hand from the model configs."""

import json
from pathlib import Path

import pytest

from vlsr.ir import Scenario
from vlsr.mappers.attention import bind_attention
from workloads.builders import BuildOptions, build_workload
from workloads.hf import config_from_dict

CONFIGS = Path(__file__).parent / "fixtures" / "hf_configs"


def _workload(model, batch, context, phase="decode"):
    raw = json.loads((CONFIGS / model / "config.json").read_text())
    scenario = Scenario(phase, batch=batch, seq_len=context, optimizer="adamw" if phase == "train" else None)
    return build_workload(config_from_dict(raw.get("config", raw)), scenario, BuildOptions(gdn_chunk_size=64))


def _softmaxes(wl):
    return [op for op in wl.ops if op.name.split(".", 1)[-1] == "softmax"]


@pytest.mark.parametrize("batch,context", [(1, 4096), (2, 32768)])
def test_qwen3_5_2b_decode_divides_once_per_row(batch, context):
    # 24 layers, full attention every 4th -> 6 attention layers; 8 heads, head_dim 256; one new query per sequence
    ops = _softmaxes(_workload("qwen3_5_2b", batch, context))
    assert len(ops) == 6
    rows, scores = batch * 8, batch * 8 * context
    for op in ops:
        assert op.vector_ops["div"] == rows
        for cls in ("compare", "add", "exp", "reduce"):
            assert op.vector_ops[cls] == scores
        assert op.vector_ops["mul"] == 2 * scores      # per-score scale + the normalization by the reciprocal
    total = sum(op.vector_ops["div"] for op in ops)
    assert total / batch == 48                                  # was 6 x 8 x context: 196,608 at 4k


def test_qwen3_5_2b_attention_group_still_binds():
    wl = _workload("qwen3_5_2b", 1, 4096)
    sm = _softmaxes(wl)[0]
    group = [op for op in wl.ops if op.fusion_group == sm.fusion_group]
    assert [op.kind for op in group] == ["matmul", "vector", "matmul"]
    assert bind_attention(group) is not None


def test_qwen4_indexed_attention_divides_once_per_row():
    # 10 attention layers x 16 heads; the indexer reads at most indexer_budget = 2048 keys per query
    for context in (4096, 32768):
        ops = _softmaxes(_workload("qwen4_35b_a3b", 1, context))
        assert len(ops) == 10
        assert sum(op.vector_ops["div"] for op in ops) == 160          # was 10 x 16 x 2048 = 327,680
        assert all(op.vector_ops["exp"] == 16 * 2048 for op in ops)


def test_training_softmax_keeps_a_divide_per_score():
    wl = _workload("qwen3_5_2b", 1, 256, phase="train")
    ops = _softmaxes(wl)
    assert ops
    for op in ops:
        assert op.vector_ops["div"] == op.vector_ops["exp"]
