"""Very large models: bytes, links and prices of one chip's share, each against a count by hand, and the copied layers against every layer simulated."""
import json
from pathlib import Path

import pytest

from vlsr import rack, split_step
from vlsr.run import make_scenario
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config

ROOT = Path(__file__).resolve().parents[1]
KIMI = str(ROOT / "data/models/kimi_k3_1_pro/config.json")
MXFP4 = 4.25 / 8           # 4 bits a value and one 8-bit scale for 32
CHIP = "chip: test\nbase: design:interposer_25d\n"


def config(name):
    c = json.loads((ROOT / "data/models" / name / "config.json").read_text())
    return c.get("text_config", c)


def graph(name, *, formats="released", batch=16, context=4096, phase="decode", **par):
    edit = split_step.StepEdit(formats=formats, parallelism=par)
    cfg = load_config(str(ROOT / "data/models" / name / "config.json"))
    return split_step.rank_workload(cfg, make_scenario(phase, batch, context, {}), BuildOptions(), edit)


@pytest.fixture(autouse=True)
def no_reruns(monkeypatch):
    import vlsr.asserted
    monkeypatch.setattr(vlsr.asserted, "sensitivities", lambda *a, **k: {})


# ---------------------------------------------------------------- bytes a chip holds

def kimi_dense_parameters():
    """Everything in Kimi-K3.1-Pro that is not a routed expert, from the widths in its config."""
    c = config("kimi_k3_1_pro")
    d, latent, lin = c["hidden_size"], c["routed_expert_hidden_size"], c["linear_attn_config"]
    heads = lin["num_heads"] * lin["head_dim"]
    moe = c["num_hidden_layers"] - c["first_k_dense_replace"]
    # queries, keys, values, full-rank gate, output; the forget gate through 128; one write strength a head
    kda = 5 * d * heads + lin["head_dim"] * (d + heads) + d * lin["num_heads"]
    q, kv = c["q_lora_rank"], c["kv_lora_rank"]
    n, nope, rope, v = c["num_attention_heads"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    # latent attention: q down and up, one latent row and its rotary part, up to keys and values, output, and a gate of the output's width
    # and the index of its sparse selection: queries from the squeezed query, one key a token
    ix = c["dsa_config"]
    mla = (d * q + q * n * (nope + rope) + d * (kv + rope) + kv * n * (nope + v) + 2 * n * v * d
           + q * ix["index_num_heads"] * ix["index_head_dim"] + d * ix["index_head_dim"])
    return {"linear_attn": len(lin["kda_layers"]) * kda, "attn": len(lin["full_attn_layers"]) * mla,
            "shared_expert": moe * 3 * d * c["num_shared_experts"] * c["moe_intermediate_size"], "moe_latent": moe * 2 * d * latent,
            "router": moe * d * c["num_experts"], "mlp": c["first_k_dense_replace"] * 3 * d * c["intermediate_size"], "embed_tokens": c["vocab_size"] * d,
            "lm_head": c["vocab_size"] * d}


def test_kimi_bytes_by_component():
    held = {row["component"]: row for row in split_step.weight_bytes(graph("kimi_k3_1_pro"))}
    for component, parameters in kimi_dense_parameters().items():
        assert held[component]["parameters"] == pytest.approx(parameters, rel=1e-3), component
        assert held[component]["format"] == "bf16" and held[component]["bytes"] == 2 * held[component]["parameters"]
    c = config("kimi_k3_1_pro")
    experts = 92 * c["num_experts"] * 3 * c["routed_expert_hidden_size"] * c["moe_intermediate_size"]
    assert held["experts"]["parameters"] == experts and held["experts"]["format"] == "mxfp4"
    assert held["experts"]["bytes"] == pytest.approx(experts * MXFP4) == pytest.approx(1446.5e9, rel=1e-4)
    assert sum(2 * p for p in kimi_dense_parameters().values()) == pytest.approx(113.8e9, rel=2e-3)


def test_where_the_210_gb_came_from():
    """vlsr rack's default ledger: the dense share of the RELEASED bytes, times the run's INT8 total, plus the caches."""
    released, int8 = graph("kimi_k3_1_pro"), graph("kimi_k3_1_pro", formats=None)
    dense = sum(r["bytes"] for r in split_step.weight_bytes(released) if r["component"] != "experts")
    share = dense / sum(r["bytes"] for r in split_step.weight_bytes(released))
    assert share == pytest.approx(0.0730, abs=1e-4)
    total = sum(r["parameters"] for r in split_step.weight_bytes(int8))           # one byte each
    state = split_step.held_bytes(released)["recurrent_state"]
    assert (share * total + state) / 1e9 == pytest.approx(210.4, abs=0.5)
    # 290.5 and 250.2 GB, the refusals: that plus 1/32 and 1/64 of the experts, and the cache is inside the rounding of the two-point fit.
    experts = (1 - share) * total
    for chips, refused in ((32, 290.5), (64, 250.2)):
        assert (share * total + state + experts / chips) / 1e9 == pytest.approx(refused, rel=0.005)


@pytest.mark.parametrize("chips", [32, 64])
def test_experts_dealt_out_dense_copied(chips):
    held = split_step.held_bytes(graph("kimi_k3_1_pro", dp=chips, ep=chips))
    dense = sum(2 * p for p in kimi_dense_parameters().values())
    assert held["weight"] + held["embedding_table"] == pytest.approx(dense + 1446.46e9 / chips, rel=2e-3)
    lin = config("kimi_k3_1_pro")["linear_attn_config"]
    per_head = lin["head_dim"] ** 2 + 3 * lin["short_conv_kernel_size"] * lin["head_dim"]        # one matrix, and four kept columns of query, key and value
    assert held["recurrent_state"] == 16 * len(lin["kda_layers"]) * lin["num_heads"] * per_head * 4                            # fp32


def test_dense_parts_split_by_tensor():
    """Groups of 8 cut the attention, shared experts, embedding and head by 8; the routers and the projections around the experts are copied."""
    rows = {row["component"]: row["bytes"] for row in split_step.weight_bytes(graph("kimi_k3_1_pro", batch=128, tp=8, dp=8, ep=64))}
    p = kimi_dense_parameters()
    for component in ("shared_expert", "mlp", "embed_tokens", "lm_head"):
        assert rows[component] == pytest.approx(2 * p[component] / 8, rel=1e-3), component
    for component in ("router", "moe_latent"):
        assert rows[component] == pytest.approx(2 * p[component], rel=1e-3), component
    assert rows["linear_attn"] == pytest.approx(2 * p["linear_attn"] / 8, rel=0.02)              # the forget gate's first half is copied
    assert rows["experts"] == pytest.approx(1446.46e9 / 64, rel=1e-4)


# ---------------------------------------------------------------- bytes on the links

def test_links_of_the_flat_split():
    """Each expert layer sends every token's 16 copies out and back, in the experts' 3,584 values of BF16."""
    rows = split_step.rank_collectives(graph("kimi_k3_1_pro", dp=64, ep=64))
    assert rows == [("all_to_all", 16 * 16 * 3584 * 2.0, 64, 2 * 92, "decode")]


def test_links_with_groups_of_eight():
    tokens, d, latent = 128, 7168, 3584
    rows = {(kind, size, group): count for kind, size, group, count, _ in split_step.rank_collectives(graph("kimi_k3_1_pro", batch=tokens, tp=8, dp=8, ep=64))}
    # one sum of the hidden vectors after each of 93 mixers, 92 shared experts and 1 dense block, and after the split embedding
    assert rows["all_reduce", tokens * d * 2.0, 8] == 93 + 92 + 1 + 1
    assert rows["all_to_all", tokens * 8 / 64 * 16 * latent * 2.0, 64] == 2 * 92
    assert rows["all_gather", tokens * latent * 2.0, 8] == 92                                   # experts are whole: each chip returns its own tokens
    assert rows["all_reduce", tokens * 4096 * 4.0, 8] == 24                                     # index scores of 4,096 keys, fp32, in 24 sparse layers


def test_expert_ranks():
    assert split_step.expert_ranks([896], 64, 1) == 64
    assert split_step.expert_ranks([288], 64, 1) == 32 and split_step.expert_ranks([288], 72, 8) == 72         # 288 = 2^5 x 9
    cfg = load_config(KIMI)
    assert split_step.layout(cfg, "pp_ep_tp", 64, 8, 8) == {"tp": 8, "pp": 8, "dp": 1, "ep": 8}
    with pytest.raises(ValueError, match="do not make"):
        split_step.layout(cfg, "ep_tp", 60, 8, 1)


def test_a_pipeline_holds_the_cache_of_every_microbatch():
    whole = graph("kimi_k3_1_pro", batch=128, tp=8, ep=8)
    cfg = load_config(KIMI)
    stages = [split_step.rank_workload(cfg, make_scenario("decode", 128, 4096, {}), BuildOptions(),
                                       split_step.StepEdit(formats="released", parallelism=dict(tp=8, ep=8, pp=8), stage=s)) for s in range(8)]
    weights = [split_step.held_bytes(s)["weight"] for s in stages]
    assert sum(weights) == pytest.approx(split_step.held_bytes(whole)["weight"], rel=1e-6)
    hop = [c for s in stages for c in split_step.rank_collectives(s) if c[0] == "p2p"]
    assert len(hop) == 7
    saved = {round(size / (128 * 7168 * 2)) for _, size, _, _, _ in hop}                        # the stream and one saved vector for every 12 layers behind
    assert min(saved) >= 2 and max(saved) <= 9


# ---------------------------------------------------------------- formats

def test_native_products_skip_the_cast():
    wide, native = graph("kimi_k3_1_pro"), graph("kimi_k3_1_pro", formats="native")
    casts = [op for op in wide.ops if op.name.endswith("experts.gate_up.rest.dequant")]
    assert casts and casts[0].vector_conversions[0][:2] == ("mxfp4", "bf16")
    assert not [op for op in native.ops if op.name.endswith(".dequant")]
    assert {op.compute_fmt for op in native.ops if ".experts." in op.name and op.kind == "matmul"} == {"mxfp8"}
    assert split_step.held_bytes(wide) == split_step.held_bytes(native)
    used = split_step.formats_used(native)
    assert used["stored"]["mxfp4"] == pytest.approx(0.927, abs=1e-3) and set(used["products"]) == {"mxfp8", "bf16", "fp32"}


def test_nothing_runs_unless_asked():
    assert split_step.current() is None
    from vlsr.run import ModelSource
    scenario = make_scenario("decode", 1, 1024, {})
    path = str(ROOT / "data/models/qwen3_0p6b/config.json")
    assert [repr(op) for op in ModelSource(path).workload(scenario).ops] == [repr(op) for op in build_workload(load_config(path), scenario).ops]


# ---------------------------------------------------------------- layers simulated once

def nw45(tmp_path):
    import yaml
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr.yaml").read_text())
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    path = tmp_path / "chip.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return str(path)


def both(model, chip, **point):
    point = {"build": None, "options": None, "precision": None, **point}
    path = str(ROOT / "data/models" / model / "config.json")
    return [split_step._simulate(path, chip, split_step.StepEdit(reuse=reuse), point) for reuse in (True, False)]


@pytest.mark.parametrize("model, chip, phase, batch, context, time_error, energy_error", [
    ("qwen3_0p6b", "nw45", "decode", 16, 4096, 1e-9, 1e-3), ("qwen4_35b_a3b", "nw45", "decode", 16, 4096, 1e-3, 1e-3),
    ("nemotron_cascade3_30b_a3b", "nvidia_b200", "decode", 16, 4096, 1e-9, 1e-9), ("glm5_3_flash", "nvidia_b200", "decode", 16, 4096, 1e-3, 1e-3)])
def test_copied_layers_match_simulated_ones(tmp_path, model, chip, phase, batch, context, time_error, energy_error):
    (fast, fast_result), (full, full_result) = both(model, nw45(tmp_path) if chip == "nw45" else chip, phase=phase, batch=batch, context=context)
    assert fast["summary"]["step_time_s"] == pytest.approx(full["summary"]["step_time_s"], rel=time_error)
    assert fast["summary"]["step_energy_j"] == pytest.approx(full["summary"]["step_energy_j"], rel=energy_error)
    rows, every = ({op["name"]: op for op in r["report"]["ops"]} for r in (fast_result, full_result))
    assert rows.keys() == every.keys()
    reuse = fast_result["report"]["layer_reuse"]
    assert len(reuse["simulated"]) < reuse["layers"] / 2
    assert [op["name"] for op in fast_result["report"]["ops"]] == [op["name"] for op in full_result["report"]["ops"]]


def test_split_rack_adds_up():
    """GLM on 72 chips: tokens, network and energy from the parts it reports."""
    row = split_step.split_rack(str(ROOT / "data/models/glm5_3_flash/config.json"), "nvidia_b200", chips=72, split="ep", formats="released")
    (stage,) = row["stages"]
    assert row["step_s"] == pytest.approx(stage["chip_s"] + stage["network_s"]) and row["tokens_per_s"] == pytest.approx(72 * 16 / row["step_s"])
    (exchange,) = stage["network"]["collectives"]
    c = config("glm5_3_flash")
    assert exchange["buffer_bytes"] == 16 * c["num_experts_per_tok"] * c["hidden_size"] * 2 and exchange["chips"] == 72
    one = rack.elapsed(rack.collective("all_to_all", exchange["buffer_bytes"], 72, rack.levels("nvl72", 72)))
    assert stage["network_s"] == pytest.approx(exchange["count"] * one)
    assert row["j_per_token"] * 72 * 16 == pytest.approx(sum(row["energy_j_per_step"].values()))
    assert row["memory_per_chip"]["needed_bytes"] < 193.3e9
