"""The workload builder's backward pass against PyTorch's autograd: the same blocks written in PyTorch on the meta device, matrix FLOPs counted by
``torch.utils.flop_counter`` forward and backward. The builder counts visible pairs of a causal attention; PyTorch multiplies whole squares."""
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from vlsr.run import make_scenario  # noqa: E402
from workloads.builders import BuildOptions, build_workload  # noqa: E402
from workloads.hf import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T, C = 256, 64


def path(name):
    own = ROOT / "data/models" / name / "config.json"
    return own if own.is_file() else ROOT / "docs/results/arch_models/configs" / name / "config.json"


def built(name, layer):
    """Matrix FLOPs of one layer by leaf name and pass, repeated scores apart."""
    cfg = load_config(str(path(name)))
    fmts = {k: "bf16" for k in ("weights", "activations", "kv_cache", "compute")}
    wl = build_workload(cfg, make_scenario("train", 1, T, fmts, None, "adamw"), BuildOptions(gdn_chunk_size=C, hybrid_training=True))
    out = {"forward": defaultdict(float), "backward": defaultdict(float), "again": defaultdict(float)}
    for op in wl.ops:
        if op.layer == layer and op.kind == "matmul" and op.phase != "optimizer":
            leaf = re.sub(r"^L\d+\.(p\d+\.)?", "", op.name)
            where = "forward" if op.phase == "train_fwd" else "again" if leaf.endswith(".recompute") else "backward"
            out[where][re.sub(r"\.(bwd_d\w|recompute)$", "", leaf)] += op.flops
    return cfg, cfg.layers[layer], out


def counted(run, *shapes):
    """(forward, backward) FLOPs of ``run(*tensors)``, every tensor needing its gradient."""
    tensors = [torch.empty(*s, device="meta", requires_grad=True) for s in shapes]
    with FlopCounterMode(display=False) as forward:
        y = run(*tensors)
    with FlopCounterMode(display=False) as both:
        run(*tensors).sum().backward()
    assert y.shape
    return forward.get_total_flops(), both.get_total_flops() - forward.get_total_flops()


def agree(ops, names, run, *shapes, visible=1.0):
    forward, backward = counted(run, *shapes)
    assert sum(ops["forward"][n] for n in names) == pytest.approx(forward * visible, rel=2e-3), names
    assert sum(ops["backward"][n] for n in names) == pytest.approx(backward * visible, rel=2e-3), names


CAUSAL = (T + 1) / (2 * T)


def scores_and_values(q, k, v):
    return torch.softmax(q @ k.transpose(-1, -2), -1) @ v


def test_grouped_attention():
    cfg, layer, ops = built("qwen3_8b", 1)
    a, d = layer.mixer, cfg.hidden_size
    for name, width in (("q_proj", a.n_heads * a.head_dim), ("k_proj", a.n_kv_heads * a.head_dim), ("v_proj", a.n_kv_heads * a.head_dim)):
        agree(ops, [name], torch.matmul, (T, d), (d, width))
    agree(ops, ["o_proj"], torch.matmul, (T, a.n_heads * a.head_dim), (a.n_heads * a.head_dim, d))
    agree(ops, ["qk", "pv"], scores_and_values, *[(a.n_heads, T, a.head_dim)] * 3, visible=CAUSAL)
    assert ops["again"]["qk"] == ops["forward"]["qk"]                       # flash attention scores again: no one keeps T x T numbers
    f = layer.mlp.intermediate
    agree(ops, ["mlp.gate_up", "mlp.down"], lambda x, g, u, w: (torch.nn.functional.silu(x @ g) * (x @ u)) @ w, (T, d), (d, f), (d, f), (f, d))


def test_sliding_window_attention():
    cfg, layer, ops = built("muse_glimmer_30b", 0)
    a = layer.mixer
    assert a.window and a.window >= T
    agree(ops, ["qk", "pv"], scores_and_values, *[(a.n_heads, T, a.head_dim)] * 3, visible=CAUSAL)


def test_latent_attention():
    cfg, layer, ops = built("mla", 0)
    a, d, h = layer.mixer, cfg.hidden_size, layer.mixer.n_heads
    agree(ops, ["q_a_proj", "q_b_proj"], lambda x, wa, wb: x @ wa @ wb, (T, d), (d, a.q_lora_rank), (a.q_lora_rank, h * a.q_head_dim))
    agree(ops, ["kv_a_proj"], torch.matmul, (T, d), (d, a.latent_dim))
    agree(ops, ["k_b_proj", "v_b_proj"], lambda z, k, v: (z @ k).sum() + (z @ v).sum() + 0 * z, (T, a.kv_lora_rank), (a.kv_lora_rank, h * a.q_nope_head_dim),
          (a.kv_lora_rank, h * a.v_head_dim))
    agree(ops, ["qk", "pv"], scores_and_values, (h, T, a.q_head_dim), (h, T, a.q_head_dim), (h, T, a.v_head_dim), visible=CAUSAL)


def test_the_index_is_charged_as_if_it_were_trained_with_the_step():
    """Autograd gives the index scores of sparse attention no gradient from the kept set. The builder charges both products of dScores: the
    cost of the index's own loss (DeepSeek V3.2 trains it so), without that loss's target."""
    cfg, layer, ops = built("dsa", 0)
    ix = layer.mixer.indexer
    agree(ops, ["indexer_scores"], lambda q, k: torch.softmax(q @ k.T, -1), (ix.n_heads * T, ix.head_dim), (T, ix.head_dim), visible=CAUSAL)


def test_compressed_attention():
    cfg, layer, ops = built("deepseek_v4_pro", 5)
    a, d = layer.mixer, cfg.hidden_size
    rows = ops["forward"]["qk"] / (2 * a.n_heads * a.head_dim)               # visible (query, row) pairs of the window and the pooled rows
    share = rows / (T * (T + T // a.compress_ratio))
    agree(ops, ["qk", "pv"], scores_and_values, (a.n_heads * T, a.head_dim), *[(T + T // a.compress_ratio, a.head_dim)] * 2, visible=share)
    width = a.n_heads * a.head_dim // a.o_groups
    agree(ops, ["o_a_proj"], torch.bmm, (a.o_groups, T, width), (a.o_groups, width, a.o_lora_rank))
    agree(ops, ["o_b_proj"], torch.matmul, (T, a.o_groups * a.o_lora_rank), (a.o_groups * a.o_lora_rank, d))
    agree(ops, ["compressor_proj"], torch.matmul, (T, d), (d, ops["forward"]["compressor_proj"] / (2 * T * d).__int__() and int(ops["forward"]["compressor_proj"] / (2 * T * d))))


CHUNK = ("chunk_kk", "chunk_qk", "chunk_state_k", "chunk_state_q", "chunk_intra_av", "chunk_state_update")


@pytest.mark.parametrize("name, layer", [("gdn", 0), ("kda", 0)])
def test_delta_nets_in_chunks(name, layer):
    cfg, spec, ops = built(name, layer)
    a = spec.mixer
    h, n, dk, dv = a.n_v_heads, a.n_v_heads * T // C, a.k_head_dim, a.v_head_dim
    for leaf, left, right in (("chunk_kk", (C, dk), (dk, C)), ("chunk_qk", (C, dk), (dk, C)), ("chunk_state_k", (C, dk), (dk, dv)),
                              ("chunk_state_q", (C, dk), (dk, dv)), ("chunk_intra_av", (C, C), (C, dv)), ("chunk_state_update", (dk, C), (C, dv))):
        agree(ops, [leaf], torch.bmm, (n, *left), (n, *right))
    # The solve: a half-full triangle forward; back, the same solve again and the full product dA = -dB X^T.
    once = 2 * n * (dk + dv) * C * (C - 1) / 2
    assert ops["forward"]["chunk_solve"] == once
    assert ops["backward"]["chunk_solve"] == once + 2 * n * C * C * (dk + dv)


def test_mamba2_in_chunks():
    cfg, spec, ops = built("mamba2", 0)
    m = spec.mixer
    length = min(m.chunk_size, T)
    chunks = T // length
    cells = chunks * m.n_heads
    for leaf, left, right, count in (("ssm_chunk_gram", (length, m.state_size), (m.state_size, length), chunks * m.n_groups), ("ssm_chunk_mix", (length, length), (length, m.head_dim), cells),
                                     ("ssm_chunk_state", (m.state_size, length), (length, m.head_dim), cells), ("ssm_chunk_readout", (length, m.state_size), (m.state_size, m.head_dim), cells)):
        agree(ops, [leaf], torch.bmm, (count, *left), (count, *right))
    for leaf in ("ssm_in_proj", "ssm_out_proj"):
        assert ops["backward"][leaf] == 2 * ops["forward"][leaf]


def test_experts_router_and_shared():
    cfg, spec, ops = built("mixtral_8x7b", 0)
    m, d = spec.mlp, cfg.hidden_size
    agree(ops, ["router"], torch.matmul, (T, d), (d, m.n_experts))
    rows = T * m.top_k // m.n_experts                                        # uniform routing, every expert touched
    names = [n for n in ops["forward"] if n.startswith("experts.")]
    agree(ops, names, lambda x, g, u, w: torch.bmm(torch.bmm(x, g) * torch.bmm(x, u), w), (m.n_experts, rows, d), *[(m.n_experts, d, m.intermediate)] * 2,
          (m.n_experts, m.intermediate, d))


@pytest.mark.parametrize("name, layer", [("glm5_3_flash", 5), ("kimi_k3_1_pro", 14), ("inkling_2_mini", 10), ("qwen4_35b_a3b", 6), ("nemotron_cascade3_30b_a3b", 3)])
def test_every_weight_product_has_two_backward_products(name, layer):
    """Hyper-connections, attention residuals, loops, latent experts: each product with a weight costs its own FLOPs twice more going back."""
    if name == "inkling_2_mini":
        globals_path = ROOT / "tests/fixtures/hf_configs/inkling_2_mini/config.json"
        cfg = load_config(str(globals_path))
    else:
        cfg = load_config(str(path(name)))
    fmts = {k: "bf16" for k in ("weights", "activations", "kv_cache", "compute")}
    wl = build_workload(cfg, make_scenario("train", 1, T, fmts, None, "adamw"), BuildOptions(gdn_chunk_size=C, hybrid_training=True))
    forward, backward = {}, defaultdict(float)
    for op in wl.ops:
        if op.kind == "matmul" and op.layer == layer and op.phase == "train_fwd" and any(a.tensor.cls == "weight" for a in op.accesses):
            forward[op.name] = op
        elif op.phase == "train_bwd" and op.kind == "matmul" and re.search(r"\.bwd_d[xw]$", op.name):
            backward[op.name.rsplit(".", 1)[0]] += op.flops
    assert len(forward) >= 3
    for leaf, op in forward.items():
        assert backward[leaf] == 2 * op.flops, leaf
        dx, dw = (next(o for o in wl.ops if o.name == f"{leaf}.bwd_{part}") for part in ("dx", "dw"))
        assert (dx.m, dx.k, dx.n, dx.count) == (op.m, op.n, op.k, op.count) and (dw.m, dw.k, dw.n, dw.count) == (op.k, op.m, op.n, op.count)
