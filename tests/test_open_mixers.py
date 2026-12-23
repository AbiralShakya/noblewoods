"""Token mixers added as one function (workloads/open_mixer.py), Mamba-3 and RWKV-7 counted by hand, and ReplaySSM's option."""
import json
from pathlib import Path

import pytest

from vlsr.run import make_scenario
from workloads.builders import BuildOptions, build_workload
from workloads.hf import config_from_dict
from workloads.open_mixer import count, mixer

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / "data/models/llama3_2_1b/config.json").read_text())
FORMATS = {**dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16"), "state": "fp32"}
M2 = dict(type="mamba2", n_heads=64, head_dim=64, state_size=128, n_groups=1, conv_kernel=4, chunk_size=128)
GDN = dict(type="gdn", n_qk_heads=16, n_v_heads=16, k_head_dim=128, v_head_dim=128, conv_kernel=4)


@mixer
def test_only_rnn(m, x, heads, width):
    v = m.linear("v", x, 2 * heads * width)
    s = m.state("s", heads * width * width)
    m.elements("update", (heads * width, width), reads=[v], state=[s], fma=2 * heads * width**2)
    m.product("mix", width, width, 4, heads)
    m.out(v, heads * width)


test_only_rnn.__test__ = False


def layer0(swap, batch=8, phase="decode", **build):
    cfg = config_from_dict({**BASE, "num_hidden_layers": 1, "vlsr_swap": {"mixer": swap}})
    wl = build_workload(cfg, make_scenario(phase, batch, 4096 if phase == "decode" else 256, FORMATS), BuildOptions(gdn_chunk_size=64, **build))
    return cfg, [op for op in wl.ops if op.layer == 0 and not any(w in op.name for w in ("mlp", "norm.", "residual_add", "input_norm", "post_attn"))]


def moved(ops):
    return sum(a.read_bytes + a.write_bytes for op in ops for a in op.accesses if a.tensor.cls in ("recurrent_state", "kv_cache") and "conv" not in a.tensor.name)


def test_the_builder_and_the_hand_counter_agree():
    sizes = dict(heads=4, width=32)
    c = count("test_only_rnn", **sizes)
    assert c.params == {"v": 2048 * 256, "out": 128 * 2048}
    assert (c.flops, c.element_ops, c.kept_bytes_moved) == (2 * (2048 * 256 + 128 * 2048) + 2 * 32 * 32 * 4 * 4, 4 * 4 * 32 * 32, 2 * 4 * 4 * 32 * 32)
    cfg, ops = layer0(dict(type="test_only_rnn", **sizes), batch=8)
    assert sum(op.flops for op in ops if op.kind == "matmul") == 8 * c.flops
    assert sum(op.flops for op in ops if op.kind == "vector") == 8 * c.element_ops
    assert moved(ops) == 8 * c.kept_bytes_moved
    assert cfg.text_params() - config_from_dict({**BASE, "num_hidden_layers": 1}).text_params() == sum(c.params.values()) - 2048 * 2048 * 2 - 2048 * 512 * 2


def test_mamba3_by_hand():
    one, four = (count("mamba3", heads=64, width=64, state=128, rank=r) for r in (1, 4))
    cells = 64 * 64 * 128
    # in_proj: gate and X 2 x 4,096, B and C 2 x 128 x rank, 3 scalars a head, 32 angles (mamba_ssm/modules/mamba3.py, d_in_proj)
    assert one.params == {"in": 2048 * (8192 + 256 + 192 + 32), "out": 4096 * 2048} and four.params["in"] == 2048 * (8192 + 1024 + 192 + 32)
    assert one.by_kind["mul"] >= cells and one.by_kind["fma"] == 3 * cells + 2 * 4096 and four.by_kind["fma"] == 12 * cells + 2 * 4096 * 4
    # the fp32 state both ways, bf16 B' and X' both ways, fp32 angles both ways
    assert one.kept_bytes_moved == 2 * (4 * cells + 2 * (64 * 128 + 4096) + 4 * 64 * 32)
    matrix = count("mamba3", heads=64, width=64, state=128, rank=4, products="matrix")
    assert matrix.flops - four.flops == 64 * (2 * 128 * 64 * 8 + 2 * 64 * 4 * 128)          # one product of rank 8, one readout


def test_rwkv7_by_hand():
    c = count("rwkv7", heads=32, width=64)
    # r, k, v; four 128-wide bottlenecks in and out; the output
    assert sum(c.params.values()) == 2048 * (3 * 2048 + 4 * 128) + 4 * 128 * 2048 + 2048 * 2048 and c.kept_bytes_moved == 2 * 4 * 32 * 64 * 64


@pytest.mark.parametrize("swap,message", [(dict(type="mamba3", heads=64), "it takes heads, width, state, rank, products"), (dict(type="mamba4"), "or an open mixer: ")])
def test_a_wrong_block_says_what_is_right(swap, message):
    with pytest.raises(ValueError, match=message):
        config_from_dict({**BASE, "vlsr_swap": {"mixer": swap}})


def test_prefill_and_taken_names_are_refused():
    with pytest.raises(NotImplementedError, match="decode"):
        layer0(dict(type="rwkv7", heads=32, width=64), phase="prefill")
    with pytest.raises(ValueError, match="taken"):
        mixer(type("f", (), {"__name__": "mamba2"})())


def test_replay_for_mamba2_by_hand():
    cells, L = 64 * 64 * 128, 16
    _, before = layer0(M2, batch=1)
    _, after = layer0(M2, batch=1, recurrent_replay_window=L)
    row = 2 * (4096 + 128 + 64)                                       # v, k and a decay for every head, bf16
    assert moved(before) == 8 * cells and moved(after) == pytest.approx(4 * cells * (1 + 1 / L) + row * (7.5 + 1))
    fma = {n: sum(op.vector_ops.get("fma", 0) for op in ops if op.name.startswith("L0.ssm_") and "conv" not in op.name and "norm" not in op.name) for n, ops in (("b", before), ("a", after))}
    assert fma == {"b": 2 * cells + 4096, "a": 2 * cells + 8.5 * (128 + 4096) + 4096}
    _, matrix = layer0(M2, batch=1, recurrent_replay_window=L, recurrent_replay_products="matrix")
    flush = next(op for op in matrix if op.name.endswith("ssm_flush"))
    assert (flush.m, flush.n, flush.k, flush.count, flush.flops) == (64, 128, 16, 4, 2 * cells)


def test_replay_for_gated_deltanet_rebuilds_the_state():
    cells, L = 16 * 128 * 128, 16
    _, before = layer0(GDN, batch=1, gdn_fused_decode=True)
    _, after = layer0(GDN, batch=1, gdn_fused_decode=True, recurrent_replay_window=L)
    step = next(op for op in after if op.name.endswith("state_replayed"))
    assert step.vector_ops["fma"] == pytest.approx((2 + 7.5) * cells + 16 * 256)
    assert moved(after) == pytest.approx(4 * cells * (1 + 1 / L) + 8.5 * 2 * (16 * 129 + 16 * 128)) and moved(before) == 8 * cells
    with pytest.raises(ValueError, match="gdn_fused_decode"):
        layer0(GDN, recurrent_replay_window=L)


@pytest.mark.parametrize("bad", [{"recurrent_replay_window": 0.5}, {"recurrent_replay_window": 8, "recurrent_replay_products": "cube"}])
def test_a_bad_window_is_refused(bad):
    with pytest.raises(ValueError, match="recurrent_replay"):
        layer0(M2, **bad)


def test_the_chip_spec_choice():
    import yaml
    from vlsr.chipspec import compile_chip
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr.yaml").read_text())
    assert "recurrent_replay_window" not in compile_chip(spec).design_edits
    spec["choices"].update(recurrent_replay_window=16, recurrent_replay_products="matrix")
    edits = compile_chip(spec).design_edits
    assert (edits["recurrent_replay_window"], edits["recurrent_replay_products"]) == (16, "matrix")


def test_mixers_from_a_file(tmp_path):
    from workloads import open_mixer
    path = tmp_path / "mine.py"
    path.write_text("from workloads.open_mixer import mixer\n@mixer\ndef from_a_file(m, x, w):\n    m.out(m.linear('a', x, w), w)\n")
    open_mixer.load(str(path))
    open_mixer.load(str(path))                 # twice is the same file, so no clash
    assert open_mixer.count("from_a_file", w=8).flops == 2 * 2 * 2048 * 8
