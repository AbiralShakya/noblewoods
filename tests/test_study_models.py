"""The edits of docs/studies/models.md keep their books, counted by hand, and change nothing when they are not used."""
import json
from collections import defaultdict

import pytest

from vlsr.ir import Parallelism, Precision, Scenario
from vlsr.ideas.library.study_models_fsdp import OP_POLICY, PRECISION, eager_loss, fsdp, halves, out_of_place, peak, selective
from vlsr.training_step import recompute_layers
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config


def step(model="smollm2_135m", batch=1, tokens=1024, optimizer="adamw"):
    from vlsr import bundled
    return build_workload(load_config(bundled.model(model)), Scenario("train", batch, tokens, Precision(**PRECISION), Parallelism(), optimizer=optimizer),
                          BuildOptions(muon_ns_iterations=5 if optimizer == "muon" else None))


def bytes_by(ops, rename=lambda n: n):
    """Read and write bytes for each tensor, the names passed through ``rename``."""
    out = defaultdict(float)
    for op in ops:
        for a in op.accesses:
            out[rename(a.tensor.name), "read"] += a.read_bytes
            out[rename(a.tensor.name), "write"] += a.write_bytes
    return dict(out)


def test_halves_moves_every_byte_to_one_of_two_tensors():
    s = step()
    h = halves(s, "mlp_up")
    back = lambda n: n.removesuffix(".gate").removesuffix(".up")
    assert bytes_by(h.ops, back) == pytest.approx(bytes_by(s.ops))
    assert sum(op.flops for op in h.ops) == sum(op.flops for op in s.ops)
    up = {a.tensor.name: a.tensor.bytes for op in h.ops for a in op.accesses}
    assert up["L0.mlp_up.gate"] == up["L0.mlp_up.up"] == 1024 * 1536 * 2          # SmolLM2: 1,536 wide, bf16, half of the packed 3,072
    with pytest.raises(ValueError, match="no layer has a tensor 'mlp_upp'"):
        halves(s, "mlp_upp")


def test_out_of_place_rope_reads_the_old_value_and_everything_after_it_the_new():
    s = step()
    o = out_of_place(s)
    ops = {op.name: op for op in o.ops}
    rope = ops["L0.rope"]
    assert {a.tensor.name for a in rope.accesses if a.read_bytes} >= {"L0.attn_q", "L0.attn_k"}
    assert {a.tensor.name for a in rope.accesses if a.write_bytes} == {"L0.attn_q.rope", "L0.attn_k.rope"}
    assert {a.tensor.name for a in ops["L0.qk"].accesses} >= {"L0.attn_q.rope", "L0.attn_k.rope"}
    back = lambda n: n.removesuffix(".rope")
    assert bytes_by(o.ops, back) == pytest.approx(bytes_by(s.ops))
    with pytest.raises(ValueError, match="no layer has a forward operation 'ropee'"):
        out_of_place(s, "ropee")


def test_the_eager_loss_by_hand():
    s = step()
    e = eager_loss(s)
    n = 1024 * 49152                                                      # SmolLM2: 49,152 logits a token
    new, old = bytes_by(e.ops), bytes_by(s.ops)
    pair = lambda name, table: (table.get((name, "read")), table.get((name, "write")))
    assert pair("logits.bf16", new) == (2 * n, 2 * n)                     # written by the output layer, read by the cast
    assert pair("logits.float", new) == (4 * n, 4 * n)                    # written by the cast, read by log-softmax
    assert pair("log_softmax", new) == (4 * n, 4 * n)                     # written forward, read by its backward
    assert pair("grad.log_softmax", new) == (4 * n, 4 * n)
    assert pair("grad.logits", new) == pair("grad.logits", old)
    assert pair("logits", new) == (None, None)
    assert sum(op.flops for op in e.ops) == sum(op.flops for op in s.ops) + 2 * n     # the cast and the gradient of the mean
    # at the start of the backward pass three FP32 tensors of the logits' size are alive, against two of the fused loss and its log-sum-exp
    assert peak(e)["activation"] - peak(s)["activation"] == 4 * n - 4 * 1024


def test_selective_with_nothing_kept_is_full_recomputation_and_keeping_everything_runs_nothing_again():
    s = step()
    assert selective(s, ()).ops == recompute_layers(s).ops
    assert recompute_layers(s, keep=lambda name: False).ops == recompute_layers(s).ops
    every = selective(s, (r".",))
    assert not [op for op in every.ops if op.name.endswith(".again")]
    with pytest.raises(ValueError, match="no activation written in the forward pass matches"):
        selective(s, (r"\.attn_qq$",))


def test_fsdp_shards_the_state_and_gathers_each_layer_by_hand():
    s = step()
    f = fsdp(s, 8)
    fixed = lambda w: {k: v for k, v in peak(w).items() if k in ("master_weight", "optimizer_state", "gradient")}
    whole = fixed(s)
    assert fixed(f) == pytest.approx({k: v / 8 for k, v in whole.items()}, rel=1e-12)
    assert "weight" not in peak(f) and "embedding_table" not in peak(f)
    passes = sum(op.flops for op in s.ops if op.phase != "optimizer")
    assert sum(op.flops for op in f.ops if op.phase != "optimizer") == passes
    assert sum(op.flops for op in f.ops if op.phase == "optimizer") == pytest.approx(sum(op.flops for op in s.ops if op.phase == "optimizer") / 8)
    layer = {a.tensor.name: a.tensor.bytes for op in s.ops if op.layer == 3 and op.phase == "train_fwd" for a in op.accesses if a.tensor.cls == "weight"}
    ops = {op.name: op for op in f.ops}
    assert ops["fsdp.L3.fwd.all_gather"].collective_bytes == ops["fsdp.L3.bwd.all_gather"].collective_bytes == sum(layer.values())
    assert ops["fsdp.L3.reduce_scatter"].collective_bytes == 2 * sum(layer.values())     # FP32 gradients of bf16 parameters
    gathers = [op for op in f.ops if op.collective == "all_gather"]
    assert len(gathers) == 1 + 30 + 29                                    # the root once; 30 layers forward; all but the last again backward
    assert "fsdp.L29.bwd.all_gather" not in ops
    with pytest.raises(ValueError, match="two or more chips"):
        fsdp(s, 1)
    with pytest.raises(ValueError, match="Muon needs whole matrices"):
        fsdp(step(optimizer="muon"), 8)


def test_the_llama_8b_peak_of_question_1_by_hand():
    """FSDP over 8, TorchTitan's selective policy, the eager loss: every byte alive at the start of the backward pass, counted from the config."""
    s = step("llama3_1_8b", batch=2, tokens=8192)
    p = peak(fsdp(selective(eager_loss(out_of_place(halves(s, "mlp_up"))), OP_POLICY), 8))
    T, L, d, kv, ff, V = 2 * 8192, 32, 4096, 1024, 14336, 128256
    kept = T * L * 2 * (d + d + kv + ff + d)          # the layer input, wq's output, wv's, w1's, the attention output
    loss = 3 * T * V * 4                              # FP32 log-softmax, its gradient, the logits' gradient
    layer = 2 * (d * d + 2 * d * kv + d * d + 3 * d * ff + 2 * d)       # one layer's bf16 parameters, two norms included
    gathered = 2 * V * d + layer + 2 * d              # the output layer, the last layer, the final norm
    small = 2 * (2 * T * d) + 8192 * 128 * 2 + 4 * T  # the embedding's output and the final norm's (read by the backward pass), rotary factors, the final 1/rms
    assert p["activation"] == kept + loss + gathered + small
    assert p["master_weight"] + p["optimizer_state"] + p["gradient"] == pytest.approx(16 * 8030261248 / 8, rel=1e-9)


def test_a_chip_idea_keeps_a_relative_extends(tmp_path):
    from vlsr.ideas import _rebased
    (tmp_path / "base.yaml").write_text("extends: nvidia_h100_sxm\n")
    data = _rebased({"extends": "base.yaml", "system": {"chips": 8}}, tmp_path)
    assert data["extends"] == str((tmp_path / "base.yaml").resolve())
    assert _rebased({"extends": "nvidia_h100_sxm"}, tmp_path) == {"extends": "nvidia_h100_sxm"}       # a preset name stays a name


def test_the_all_mla_config_differs_from_the_release_only_in_its_layers():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "docs/studies/models"
    a, b = (json.loads((root / f / "config.json").read_text()) for f in ("kimi_linear_48b", "kimi_mla_48b"))
    assert b["linear_attn_config"]["full_attn_layers"] == list(range(1, 28)) and b["linear_attn_config"]["kda_layers"] == []
    strip = lambda c: {k: v for k, v in c.items() if k not in ("linear_attn_config", "_vlsr_note")}
    assert strip(a) == strip(b)
    assert {k: v for k, v in a["linear_attn_config"].items() if k not in ("full_attn_layers", "kda_layers")} == \
           {k: v for k, v in b["linear_attn_config"].items() if k not in ("full_attn_layers", "kda_layers")}
