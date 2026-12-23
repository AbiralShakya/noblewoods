"""``vlsr_swap`` and the operation counts of the mixer study, each count worked out by hand in the comment beside it."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vlsr.run import make_scenario
from workloads.builders import BuildOptions, build_workload
from workloads.hf import config_from_dict, load_config, mixer_params

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/results/arch_models"
BASE = json.loads((ROOT / "data/models/qwen3_5_2b/config.json").read_text())
MIXERS = ("gqa", "mla", "dsa", "gdn", "kda", "mamba2")
S = 32768


def config(name):
    return load_config(str(STUDY / "configs" / name / "config.json"))


def layer0(name, phase="decode", context=S, batch=1):
    wl = build_workload(config(name), make_scenario(phase, batch, context, {"activations": "bf16", "kv_cache": "bf16"}),
                        BuildOptions(gdn_chunk_size=64, gdn_fused_decode=True))
    return {op.name[3:]: op for op in wl.ops if op.name.startswith("L0.")}, wl


def moved(op, tensor, way):
    return sum(getattr(a, f"{way}_bytes") for a in op.accesses if a.tensor.name.endswith(tensor))


def test_gqa_counts():
    ops, _ = layer0("gqa")
    assert ops["q_proj"].flops == 2 * 2048 * 8 * 256 * 2                 # query and gate, 8 heads of 256
    assert ops["qk"].flops == ops["pv"].flops == 2 * 8 * 256 * S         # every head against every key
    assert moved(ops["qk"], ".kv", "read") + moved(ops["pv"], ".kv", "read") == 2048 * S      # 2 KV heads x 256 x (K, V) x 2 B


def test_mla_counts():
    ops, _ = layer0("mla")
    assert ops["q_absorb"].flops == 2 * 16 * 128 * 512                   # each head's query through W_uk
    assert ops["qk"].flops == 2 * 16 * (512 + 64) * S                    # 16 heads on one latent row a token
    assert ops["pv"].flops == 2 * 16 * 512 * S
    assert ops["v_absorb"].flops == 2 * 16 * 512 * 128
    assert moved(ops["qk"], ".kv", "read") == (512 + 64) * 2 * S         # the latent row, once


def test_dsa_counts():
    ops, _ = layer0("dsa")
    assert ops["indexer_scores"].flops == 2 * 8 * 128 * S                # 8 index heads on one 128-wide key a token
    assert moved(ops["indexer_scores"], ".index_k", "read") == 128 * 2 * S
    assert ops["qk"].flops == 2 * 16 * 576 * 2048                        # the 2,048 kept tokens
    assert moved(ops["kv_select"], ".kv", "read") == 1152 * 2048
    assert ops["indexer_topk"].vector_ops["compare"] == S


def test_gdn_counts():
    ops, _ = layer0("gdn")
    cells = 11 * 128 * 128                                               # 11 heads, 128 x 128 state
    fused = ops["state_fused"]
    assert ops["in_proj_qkv"].flops == 2 * 2048 * 3 * 11 * 128
    assert moved(fused, "gdn_state", "read") == moved(fused, "gdn_state", "write") == 4 * cells       # fp32
    norms = 3 * 2 * 11 * 128                                             # q and k normalized in the same kernel: 3 each
    assert fused.vector_ops["fma"] == 3 * cells                          # predict, update, read out
    assert fused.vector_ops["mul"] == cells + 11 * 128 + norms           # decay, beta, the norms
    assert fused.vector_ops["exp"] == 11                                 # one decay a head


def test_kda_counts():
    ops, _ = layer0("kda")
    cells = 11 * 128 * 128
    assert ops["forget_a"].flops == 2 * 2048 * 128 and ops["forget_b"].flops == 2 * 128 * 11 * 128
    assert ops["state_fused"].vector_ops["exp"] == 11 * 128              # one decay a state row, not a head
    assert ops["state_fused"].vector_ops["fma"] == 3 * cells
    assert moved(ops["state_fused"], "gdn_state", "read") == 4 * cells


def test_mamba2_counts():
    ops, _ = layer0("mamba2")
    inner, cells = 36 * 64, 36 * 64 * 128
    assert ops["ssm_in_proj"].flops == 2 * 2048 * (2 * inner + 2 * 128 + 36)      # gate, x, B, C, one step a head
    assert ops["ssm_update"].vector_ops["fma"] == 2 * cells + inner      # input into the state, read-out; skip
    assert ops["ssm_update"].vector_ops["mul"] == cells + inner          # decay; skip
    assert moved(ops["ssm_update"], "ssm_state", "read") == moved(ops["ssm_update"], "ssm_state", "write") == 4 * cells


def test_prefill_counts():
    n = 4096
    ops, _ = layer0("gqa", "prefill", n)
    assert ops["qk"].flops == 2 * 8 * 256 * n * (n + 1) / 2              # causal: query i sees i keys
    ops, _ = layer0("mla", "prefill", n)
    assert ops["qk"].flops == 2 * 16 * 192 * n * (n + 1) / 2             # expanded: per-head keys of 128 + 64
    ops, _ = layer0("dsa", "prefill", n)
    assert ops["indexer_scores"].flops == 2 * 8 * 128 * n * (n + 1) / 2  # the index still scores every key
    assert ops["qk"].flops == 2 * 16 * 192 * (2048 * 2049 / 2 + 2048 * 2048)
    ops, _ = layer0("gdn", "prefill", n)
    assert ops["chunk_kk"].flops == 11 * (n / 64) * 2 * 64 * 64 * 128    # a 64 x 64 product per head and chunk
    ops, _ = layer0("mamba2", "prefill", n)
    assert ops["ssm_chunk_mix"].flops == 36 * (n / 128) * 2 * 128 * 128 * 64


@pytest.mark.parametrize("name", MIXERS)
def test_mixers_have_the_base_attention_parameters_and_nothing_else_moves(name):
    base, cfg = config_from_dict(BASE), config(name)
    target = 2048 * (2 * 2048 + 2 * 512 + 2048) + 512                    # Qwen3.5-2B's attention layer
    got = [sum(mixer_params(l.mixer, l.index, 2048).values()) for l in cfg.layers]
    assert len(set(got)) == 1 and got[0] == pytest.approx(target, rel=0.016)
    assert [l.mlp for l in cfg.layers] == [l.mlp for l in base.layers]
    assert (cfg.hidden_size, cfg.schedule, cfg.vocab_size) == (base.hidden_size, base.schedule, base.vocab_size)


def test_only_attention_caches_grow_with_context():
    for name in MIXERS:
        held = [sum(t.bytes for t in layer0(name, context=s)[1].tensors().values() if t.cls in ("kv_cache", "recurrent_state"))
                for s in (4096, 8192)]
        assert held[1] == (held[0] if name in ("gdn", "kda", "mamba2") else 2 * held[0]), name


def test_without_the_key_a_config_reads_as_before():
    from workloads.hf import _config_from_dict
    plain = _config_from_dict(BASE, quant_config=None, name=None, provenance=None, strict=False, routed=False)
    assert config_from_dict(BASE) == plain
    assert config_from_dict({**BASE, "vlsr_swap": {"loop": {"layers": 12, "passes": 2}}}).provenance["config_sha256"] \
        != plain.provenance["config_sha256"]


@pytest.mark.parametrize("swap", [None, {}, [], {"mixr": {}}, {"mixer": {"type": "lstm"}}, {"mixer": {"type": "gqa"}},
                                  {"mixer": {"type": "gqa", "heads": 8}}, {"mixer": {"type": "dsa"}}, {"mixer": 3},
                                  {"loop": {"layers": 99, "passes": 2}}, {"layers": [99], "mlp": {"kind": "dense", "intermediate": 8}},
                                  {"residual": {"type": "none"}}, {"mlp": {"kind": "sparse", "intermediate": 8}}])
def test_a_bad_swap_is_refused(swap):
    with pytest.raises(ValueError, match="vlsr_swap"):
        config_from_dict({**BASE, "vlsr_swap": swap})


def test_partial_and_block_swaps():
    mixer = json.loads((STUDY / "configs/mla/config.json").read_text())["vlsr_swap"]["mixer"]
    cfg = config_from_dict({**BASE, "vlsr_swap": {"mixer": mixer, "layers": [3]}})
    base = config_from_dict(BASE)
    assert [i for i, (a, b) in enumerate(zip(cfg.layers, base.layers)) if a != b] == [3]
    assert config("hc4").n_streams == config("mhc4").n_streams == 4
    assert config("moe").active_params() == pytest.approx(base.active_params(), rel=0.01)
    loop = config("loop2")
    assert len(loop.layers) == 12 and len(loop.schedule) == 24
    _, wl = layer0("loop2")
    assert {"L3.p0.kv", "L3.p1.kv"} <= set(wl.tensors())                 # each pass has a cache of its own


def test_the_shipped_configs_are_what_the_script_writes():
    sys.path.insert(0, str(STUDY))
    try:
        import make_variants
        written = make_variants.configs()
    finally:
        sys.path.remove(str(STUDY))
    shipped = {p.parent.name: json.loads(p.read_text()) for p in (STUDY / "configs").rglob("config.json")}
    assert shipped == json.loads(json.dumps(written))


# ---- choices: {attention_folds: overlapped}

SPEC = {"chip": "t", "base": "design:interposer_25d", "compute": {"arrays": {"count": 8, "fold": "pipelined"}}}


def array():
    """nw45_vlsr's array for bf16: 64 rows, 32 result columns, 32 rows loaded a cycle, 224 cycles to drain."""
    return SimpleNamespace(fold_pipelining="pipelined", weight_load_rows_per_cycle=32, fill_drain_cycles=lambda fmt: 224)


def test_overlapped_key_blocks_by_hand():
    from vlsr.mappers.online_attention import _fold_service
    from vlsr.mappers.online_stripes import reserve, service
    unit, op = array(), SimpleNamespace(name="qk", compute_fmt="bf16")
    # Scores of one query on 8,192 keys of 256: 256 blocks of 32 keys, 4 folds of 2 cycles each.
    assert _fold_service(unit, 1, 8192, 256, 64, 32, "bf16")[0] == 256 * (4 * 2 + 224)
    budget, local = SimpleNamespace(granule_bytes=16, bytes_per_bank=65536), SimpleNamespace(name="local")
    held, added = reserve(unit, local, budget, (), ((op, 32, 8192, 256),), 1, 64, 32)
    assert held == {"qk": 1 + 224 // 8} and added[0].bytes_per_bank == 28 * 32 * 4      # 28 more stripes of 32 fp32 sums
    assert service(unit, 1, 8192, 256, 64, 32, "bf16", held["qk"]) == (256 * 8 + 224, 1024, 1)
    budget.bytes_per_bank = 128                                          # room for one more stripe: drain every second block
    held, _ = reserve(unit, local, budget, (), ((op, 32, 8192, 256),), 1, 64, 32)
    assert service(unit, 1, 8192, 256, 64, 32, "bf16", held["qk"]) == (256 * 8 + 128 * 224, 1024, 128)
    budget.bytes_per_bank = 0                                            # no room: the shipped plan
    held, added = reserve(unit, local, budget, (), ((op, 32, 8192, 256),), 1, 64, 32)
    assert not added and service(unit, 1, 8192, 256, 64, 32, "bf16", 1) == _fold_service(unit, 1, 8192, 256, 64, 32, "bf16")


def test_the_choice_is_off_unless_stated():
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import _design_scope
    from vlsr.mappers.online_stripes import enabled
    plain, chosen = compile_chip(SPEC), compile_chip({**SPEC, "choices": {"attention_folds": "overlapped"}})
    assert "attention_folds" not in plain.design_edits and plain.hash != chosen.hash
    assert not enabled(array())
    with _design_scope(plain.design_edits):
        assert not enabled(array())
    with _design_scope(chosen.design_edits):
        assert enabled(array())
    assert not enabled(array())
    with pytest.raises(ValueError, match="attention_folds"):
        compile_chip({**SPEC, "choices": {"attention_folds": "fast"}})
