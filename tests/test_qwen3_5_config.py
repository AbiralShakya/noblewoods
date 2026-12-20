"""Qwen3.5 text configs parse through the Qwen3-Next layout (Gated DeltaNet + gated attention, dense MLP)."""
from pathlib import Path

import pytest

from workloads.hf import config_from_dict, load_config

CFG = Path(__file__).parent / "fixtures" / "hf_configs" / "qwen3_5_2b" / "config.json"


def test_layout_and_shapes():
    c = load_config(str(CFG))
    kinds = [type(l.mixer).__name__ for l in c.layers]
    assert kinds.count("LinearAttentionSpec") == 18 and kinds.count("AttentionSpec") == 6
    assert all(kinds[i] == "AttentionSpec" for i in (3, 7, 11, 15, 19, 23))
    assert {l.mlp.kind for l in c.layers} == {"dense"} and c.layers[0].mlp.intermediate == 6144
    attn = c.layers[3].mixer
    assert attn.rotary_dim == 64 and attn.output_gate == "fused_q" and attn.n_kv_heads == 2
    assert c.tie_word_embeddings and c.provenance["unrecognized_fields"] == []


def test_text_params_by_hand():
    # embedding 248320 x 2048 (tied) + 18 GDN layers (in_proj_qkv 2048 x 6144, z and out 2048 x 2048, a/b 2048 x 32,
    # MLP 3 x 2048 x 6144) + 6 attention layers (q with gate 2048 x 4096, k and v 2048 x 512, o 2048 x 2048, MLP)
    mlp = 3 * 2048 * 6144
    gdn = 2048 * 6144 + 2 * 2048 * 2048 + 2048 * 32 + mlp
    att = 2048 * 4096 + 2 * 2048 * 512 + 2048 * 2048 + mlp
    hand = 248320 * 2048 + 18 * gdn + 6 * att
    assert load_config(str(CFG)).text_params() == pytest.approx(hand, rel=0.01)


def test_output_gate_off_refused():
    import json
    raw = json.loads(CFG.read_text())
    raw["text_config"]["attn_output_gate"] = False
    with pytest.raises(NotImplementedError, match="attn_output_gate"):
        config_from_dict(raw)
