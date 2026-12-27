"""gpt-oss, Phi-4, OLMo 2, Falcon-H1 and Granite 4 read from their config.json: parameters against the checkpoints' tensor headers, one layer's operations and bytes against docs/predictions/five_families.md."""
import json
import warnings
from pathlib import Path

import pytest

from vlsr.run import make_scenario
from workloads.builders import build_workload, workload_param_count
from workloads.hf import config_from_dict

MODELS = {k: v for k, v in json.loads((Path(__file__).parent / "fixtures" / "five_families.json").read_text()).items() if k != "_about"}
T = 2048


def config(name, **changed):
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # a field nobody understood would be a warning
        return config_from_dict({**MODELS[name]["config"], **changed}, name=name)


@pytest.mark.parametrize("name", MODELS)
def test_parameters_equal_the_checkpoint(name):
    cfg = config(name)
    assert cfg.text_params() == MODELS[name]["parameters"]
    assert workload_param_count(build_workload(cfg, make_scenario("decode", 1, 64))) == cfg.text_params(), "the graph's own tensors hold as many"


# By hand, before the importer existed: matrix operations, bytes of the weights, bytes of cache and of state.
HAND = {("phi-4", 0): (1438835015680, 681594880, 10485760, 0), ("OLMo-2-1124-7B", 0): (863305203712, 809566208, 67108864, 0),
        ("gpt-oss-20b", 1): (551156711424, 476863552, 4194304, 0), ("gpt-oss-20b", 0): (520941993984, 476863552, 262144, 0),
        ("Falcon-H1-7B-Instruct", 0): (654485487616, 308483216, 2097152, 3145728 + 28672),
        ("granite-4.0-h-small", 0): (901137825792, 1601883392, 0, 4194304 + 67584), ("granite-4.0-h-small", 5): (671239634944, 1481195520, 8388608, 0)}


@pytest.mark.parametrize("name, layer", HAND)
def test_one_layer_of_a_forward_pass_is_the_hand_count(name, layer):
    graph = build_workload(config(name), make_scenario("prefill", 1, T, None, None, None))
    ops = [op for op in graph.ops if op.name.startswith(f"L{layer}.")]
    held = {}
    for tensor in {a.tensor.name: a.tensor for op in ops for a in op.accesses}.values():
        if not tensor.transient and tensor.name.startswith(f"L{layer}."):
            held[tensor.cls] = held.get(tensor.cls, 0) + tensor.bytes
    assert (sum(op.flops for op in ops if op.kind == "matmul"), held["weight"], held.get("kv_cache", 0), held.get("recurrent_state", 0)) == HAND[name, layer]


@pytest.mark.parametrize("name", ["gpt-oss-20b", "phi-4", "OLMo-2-1124-7B", "Falcon-H1-7B-Instruct", "granite-4.0-h-small"])
def test_a_backward_pass_does_each_product_twice_more_and_a_split_keeps_the_work(name):
    from workloads.builders import BuildOptions

    def products(phase, batch=1, parallel=None):
        train = phase.startswith("train")
        graph = build_workload(config(name), make_scenario(phase, batch, 256, None, parallel, "adamw" if train else None), BuildOptions(hybrid_training=True) if train else None)
        return sum(op.flops for op in graph.ops if op.kind == "matmul")
    assert products("train_bwd") == pytest.approx(2 * products("train_fwd"), rel=0.02)
    assert 2 * products("decode", 4, {"tp": 2}) == pytest.approx(products("decode", 4), rel=0.05)


@pytest.mark.parametrize("name, changed, field", [
    ("phi-4", {"mlp_bias": True}, "mlp_bias"), ("gpt-oss-20b", {"layer_types": ["mamba"] * 24}, "layer_types"),
    ("gpt-oss-20b", {"quantization_config": {"quant_method": "mxfp4", "modules_to_not_convert": ["lm_head"]}}, "modules_to_not_convert"),
    ("Falcon-H1-7B-Instruct", {"projectors_bias": True}, "projectors_bias"), ("Falcon-H1-7B-Instruct", {"mamba_d_head": 100}, "mamba_d_head"),
    ("granite-4.0-h-small", {"normalization_function": "layernorm"}, "normalization_function"), ("granite-4.0-h-small", {"position_embedding_type": "learned"}, "position_embedding_type"),
    ("OLMo-2-1124-7B", {"model_type": "olmo9"}, "model_type")])
def test_a_refusal_names_the_field(name, changed, field):
    with pytest.raises((ValueError, NotImplementedError), match=field):
        config(name, **changed)


def test_the_circuits_page_takes_a_model_the_workbench_imported(monkeypatch, tmp_path):
    from vlsr import model_import
    from vlsr.stack.point import model_path
    folder = tmp_path / "openai"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(MODELS["gpt-oss-20b"]["config"]))
    asked = []
    monkeypatch.setattr(model_import, "cached_directory", lambda ref: asked.append((ref.repo_id, ref.revision)) or folder)
    commit = MODELS["gpt-oss-20b"]["commit"]
    assert model_path(f"openai/gpt-oss-20b@{commit}") == str(folder) and asked == [("openai/gpt-oss-20b", commit)]
    assert model_path(str(folder / "config.json")) == str(folder / "config.json")
    assert Path(model_path("qwen3_8b")).name == "qwen3_8b"
    monkeypatch.setattr(model_import, "cached_directory", lambda ref: None)
    for gone in (f"openai/gpt-oss-20b@{commit}", str(tmp_path / "none.json"), str(folder)):
        with pytest.raises(ValueError, match="Import it again"):
            model_path(gone)
    with pytest.raises(ValueError, match="bundled"):
        model_path("..")
