"""GEMM achieved-rate term (hardware meta gemm_stream), against a hand derivation, and absent-field invariance.

docs/predictions/a100_gemm_stream.md: a single decode GEMM y[M, N] = x[M, K] W^T on the A100 vLLM description with
gemm_stream {eta_stream 0.825, beta_tensor 0.296} (fitted on Run 3 only): time >= H / 0.825 + 0.296 x C + its memory completion,
H = HBM bytes / (2,039 GB/s x 0.857296), C = 2 M N K / 312 TFLOP/s (bf16 datasheet peak). For M = 64,
N = 12,288, K = 2,048 (an MLP gate_up): weights 50.33 MB -> H = 28.79 us; C = 10.32 us -> floor 34.90 + 3.06 =
37.96 us (x and y stay on chip in this op table, so H is the weights' bytes alone).
"""
from pathlib import Path

import pytest

from vlsr.design import evaluate_config

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "examples" / "systems" / "nvidia_a100_sxm4_80gb_vllm_graph.yaml"


def _table(tmp_path, m, n, k):
    """One bf16 linear as an op table (examples/design/causal_attention.json format)."""
    import json
    w, x, y = n * k * 2, m * k * 2, m * n * 2
    table = {"name": "one_linear", "phase": "decode", "batch": m, "seq_len": 1, "tokens_per_step": m,
             "meta": {"precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")},
             "tensors": [{"name": "W", "cls": "weight", "bytes": w, "fmt": "bf16"},
                         {"name": "x", "cls": "activation", "bytes": x, "fmt": "bf16", "shared_across_batch": False},
                         {"name": "y", "cls": "activation", "bytes": y, "fmt": "bf16", "shared_across_batch": False}],
             "ops": [{"name": "gate_up", "kind": "matmul", "phase": "decode", "flops": 2.0 * m * n * k,
                      "m": m, "n": n, "k": k, "compute_fmt": "bf16",
                      "accesses": [{"tensor": "W", "read_bytes": w, "write_bytes": 0.0},
                                   {"tensor": "x", "read_bytes": x, "write_bytes": 0.0},
                                   {"tensor": "y", "read_bytes": 0.0, "write_bytes": y}]}]}
    path = tmp_path / "linear.json"
    path.write_text(json.dumps(table))
    return path


def _step(tmp_path, hw, model):
    r = evaluate_config({"hardware": str(hw), "workload": {"model": str(model)},
                         "options": {"exclude_terms": ["launch", "thermal", "kernel_fixed"]}}, detail="operation_times")
    op = r["report"]["ops"][0]
    return op["time_s"], op["terms_s"]


def test_floor_matches_hand(tmp_path):
    model = _table(tmp_path, 64, 12288, 2048)
    t, terms = _step(tmp_path, HW, model)
    h_weights = 12288 * 2048 * 2 / (2.039e12 * 0.857296)
    c = 2 * 64 * 12288 * 2048 / 312e12
    assert "gemm_stream" in terms
    floor = terms["gemm_stream"] - terms.get("memory_completion", 0.0)
    assert h_weights / 0.825 + 0.296 * c == pytest.approx(37.96e-6, rel=2e-3)
    # the floor uses the kernel's HBM bytes; here x and y stay on chip, so H is the weights' alone
    assert floor == pytest.approx(h_weights / 0.825 + 0.296 * c, rel=1e-9)
    assert t == pytest.approx(terms["gemm_stream"], rel=1e-9)


def test_absent_field_is_unchanged(tmp_path):
    model = _table(tmp_path, 64, 12288, 2048)
    plain = tmp_path / "plain.yaml"
    plain.write_text(f"extends: {HW}\nmeta:\n  gemm_stream: null\n")
    _, terms = _step(tmp_path, plain, model)
    assert "gemm_stream" not in terms
