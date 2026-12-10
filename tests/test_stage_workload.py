"""Regional serving workloads keep physical tensor interfaces and shard metadata."""

import json

import pytest

from noblewoods.run import ModelSource, make_scenario
from noblewoods.stage_workload import partition_workload


@pytest.fixture
def model_sources(tmp_path):
    common = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "vocab_size": 1024,
        "max_position_embeddings": 512,
        "torch_dtype": "bfloat16",
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    models = {
        "dense": {**common, "model_type": "llama"},
        "moe": {**common, "model_type": "qwen3_moe", "head_dim": 16, "decoder_sparse_step": 1,
                "moe_intermediate_size": 48, "num_experts": 8, "num_experts_per_tok": 2,
                "norm_topk_prob": True, "mlp_only_layers": []},
    }
    sources = {}
    for label, config in models.items():
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(config))
        sources[label] = ModelSource(str(path))
    return sources


def decode(source, tp):
    precision = {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"}
    return source.workload(make_scenario("decode", 2, 128, precision, {"tp": tp}))


@pytest.mark.parametrize("variant", ("dense", "moe"))
def test_attention_and_ffn_use_matching_interfaces_at_different_tp(model_sources, variant):
    model = model_sources[variant]
    whole_attention_tp = decode(model, 4)
    whole_ffn_tp = decode(model, 2)
    attention = partition_workload(whole_attention_tp, "attention")
    ffn = partition_workload(whole_ffn_tp, "ffn")

    assert attention.outputs == ffn.inputs
    assert ffn.outputs == attention.inputs
    assert set(attention.outputs) == {0, 1}
    assert set(ffn.outputs) == {0, 1}
    # The residual is replicated on each TP rank. One INT8 64-wide residual
    # for each of two queries gives 128 bytes at every boundary for either TP.
    assert all(sum(t.bytes for t in row.values()) == 2 * 64 for row in ffn.outputs.values())
    assert all(sum(t.bytes for t in row.values()) == 2 * 64 for row in attention.outputs.values())
    assert {t.name for t in attention.workload.tensors().values() if t.cls == "kv_cache"} == {"L0.kv", "L1.kv"}
    assert not any(t.cls == "kv_cache" for t in ffn.workload.tensors().values())
    assert "embed_tokens" in attention.workload.tensors()
    assert "lm_head" in attention.workload.tensors()
    assert attention.workload.meta["parallelism"]["tp"] == 4
    assert ffn.workload.meta["parallelism"]["tp"] == 2
    if variant == "moe":
        assert ffn.workload.meta["expert_banks"]
        assert not attention.workload.meta["expert_banks"]
        expert_weights = set(ffn.workload.meta["expert_banks"])
        assert any(op.kind == "matmul" and any(a.tensor.name in expert_weights for a in op.accesses)
                   for op in ffn.workload.ops)


def test_layer_slices_cover_builder_ops_flops_and_local_collectives(model_sources):
    wl = decode(model_sources["dense"], 2)
    slices = [partition_workload(wl, role, layer=i) for i in range(2) for role in ("attention", "ffn")]
    names = [op.name for piece in slices for op in piece.workload.ops]
    assert sorted(names) == sorted(op.name for op in wl.ops)
    assert pytest.approx(sum(op.flops for piece in slices for op in piece.workload.ops)) == sum(
        op.flops for op in wl.ops)
    placed_collectives = {name for piece in slices for name in piece.workload.meta["collectives"]}
    assert placed_collectives == set(wl.meta["collectives"])
    assert "embed_tokens" in slices[0].workload.tensors()
    assert "lm_head" in slices[2].workload.tensors()
    assert "embed_tokens" not in slices[2].workload.tensors()
    assert "lm_head" not in slices[0].workload.tensors()
    assert slices[0].outputs == slices[1].inputs
    assert slices[1].outputs == {0: slices[2].inputs[0]}
    assert slices[3].outputs == {1: slices[2].inputs[1]}
