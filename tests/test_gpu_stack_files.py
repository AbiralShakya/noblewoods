"""The measured GPU stack files still describe the ops the model builder emits.

Two silent failures these catch (Dec 21 2026): the GPU files fused kernels of kind ``attn`` while the builder's are
``attention``, so attention scores were written to HBM and read back; and the lowering renamed ``qk_l2norm_gates`` to
``qk_gates``, so its kernel-count rule stopped applying and every Gated DeltaNet layer gained one kernel."""
from pathlib import Path

import pytest

from vlsr import kernel_counts
from vlsr.design import evaluate_config

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "tests" / "fixtures" / "hf_configs"
STACKS = ["nvidia_a100_sxm4_80gb_vllm_graph", "nvidia_b300_sxm6_vllm_graph"]


def _run(stack, model, phase, context, batch=1, **workload):
    return evaluate_config({"hardware": str(REPO / "examples" / "systems" / f"{stack}.yaml"),
                            "workload": {"model": str(CONFIGS / model), "phase": phase, "batch": batch, "context": context,
                                         "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16"),
                                         **workload}}, detail=True)


@pytest.mark.parametrize("stack", STACKS)
def test_every_kernel_rule_applies_to_the_model_it_was_measured_on(stack):
    _run(stack, "qwen3_5_2b", "decode", 8192)
    assert kernel_counts.LAST["unused_rules"] == []


@pytest.mark.parametrize("stack", STACKS)
def test_attention_scores_stay_out_of_hbm(stack):
    """Fused attention streams keys and values past on-chip scores: bytes grow with context, not with its square."""
    moved = {}
    for context in (512, 1024):
        result = _run(stack, "qwen3_0p6b", "prefill", context)
        moved[context] = result["constraints"]["bytes_moved_by_tier"]["hbm"]
        assert not [op["name"] for op in result["report"]["ops"] if op["name"].endswith(".softmax")]
    assert moved[1024] < 2 * moved[512]


def test_unused_rules_are_reported():
    unused = []
    spec = {"rules": [{"match": "renamed", "kernels": 0}, {"fuse": "a|b", "kernels": 1}]}
    assert kernel_counts.counts(["L0.a", "L0.b"], [1, 1], [0, 0], spec, unused) == [1.0, 0.0]
    assert unused == ["renamed"]
