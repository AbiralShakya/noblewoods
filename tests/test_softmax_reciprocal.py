"""Attention softmax normalizes with one reciprocal per query row, not a divide per score.

p_i = e_i / sum_j e_j is computed as r = 1 / sum (once per row) and p_i = e_i * r (once per score), as softmax
kernels and FlashAttention's final rescale do. Charging a divide per score made the attention softmax cost
B x heads x context divides per layer; on the 45 nm fabric's VPU, whose divider issues far below its multiply
rate, that capped high-batch decode (``compute:vpu:div``). The compare/exp/sum work per score is unchanged.
"""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from vlsr.ir import Scenario
from vlsr.mappers.attention import bind_attention
from vlsr.mappers.base import vector_cycles
from workloads.builders import build_workload
from workloads.hf import load_config

QWEN3_8B = Path(__file__).resolve().parent / "fixtures" / "hf_configs" / "qwen3_8b"


@pytest.fixture(scope="module")
def config():
    return load_config(str(QWEN3_8B))


def _attention(config, phase, batch, seq_len):
    wl = build_workload(config, Scenario(phase=phase, batch=batch, seq_len=seq_len))
    group = [op for op in wl.ops if op.fusion_group == "L0.attention"]
    return group, next(op for op in group if op.name == "L0.softmax")


@pytest.mark.parametrize(("phase", "batch", "seq_len", "queries"), [
    ("decode", 64, 4096, 1),
    ("prefill", 1, 2048, 2048),
])
def test_one_reciprocal_per_query_row_and_one_multiply_per_score(config, phase, batch, seq_len, queries):
    _, softmax = _attention(config, phase, batch, seq_len)
    heads = json.loads((QWEN3_8B / "config.json").read_text())["num_attention_heads"]
    rows = softmax.m * softmax.count
    scores = softmax.vector_ops["exp"]
    assert rows == batch * heads * queries
    assert softmax.vector_ops["div"] == rows
    for cls in ("compare", "add", "reduce"):
        assert softmax.vector_ops[cls] == scores
    # Score scale plus normalization multiply, one each per score.
    assert softmax.vector_ops["mul"] == 2 * scores
    assert scores >= 1024 * rows


def test_decode_divides_scale_with_rows_not_context(config):
    _, short = _attention(config, "decode", 64, 1024)
    _, long_ = _attention(config, "decode", 64, 8192)
    assert short.vector_ops["div"] == long_.vector_ops["div"]
    assert long_.vector_ops["exp"] == pytest.approx(8 * short.vector_ops["exp"], rel=1e-3)


@pytest.mark.parametrize(("phase", "batch", "seq_len"), [("decode", 8, 4096), ("prefill", 1, 512)])
def test_builder_attention_still_binds_for_fused_mapping(config, phase, batch, seq_len):
    group, softmax = _attention(config, phase, batch, seq_len)
    assert bind_attention(tuple(group)) is not None
    scores = softmax.vector_ops["exp"]
    # The per-score divide form (hand-written IR, e.g. tests/golden) is still recognized.
    legacy = {**softmax.vector_ops, "div": scores, "mul": scores}
    assert bind_attention(tuple(replace(op, vector_ops=legacy) if op is softmax else op for op in group)) is not None
    # A per-row reciprocal without the normalization multiply is not a softmax.
    broken = {**softmax.vector_ops, "mul": scores}
    assert bind_attention(tuple(replace(op, vector_ops=broken) if op is softmax else op for op in group)) is None


def test_slow_divider_prices_rows_not_scores(config):
    """Rate-based pricing on a unit whose divide issues at 1/24 of its multiply rate (the 45 nm VPU's ratio)."""
    _, softmax = _attention(config, "decode", 64, 4096)
    unit = NS(name="vpu", count=1, direct_rate=False, vector_instructions=None, flops_per_cycle=16.0,
              vector_rates={"compare": 16.0, "add": 16.0, "exp": 16.0, "reduce": 16.0, "mul": 16.0,
                            "convert": 16.0, "div": 16.0 / 24})
    _, by_class = vector_cycles(softmax, unit)
    rows, scores = softmax.m * softmax.count, softmax.vector_ops["exp"]
    assert by_class["div"] == pytest.approx(rows * 24 / 16.0)
    assert by_class["mul"] == pytest.approx(2 * scores / 16.0)
    # Before: scores * 24 / 16 divide cycles alone, 12x the whole new normalization cost at 4K context.
    assert by_class["div"] + by_class["mul"] < scores * 24 / 16.0 / 10
