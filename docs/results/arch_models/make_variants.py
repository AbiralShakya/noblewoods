"""Write configs/<name>/config.json: Qwen3.5-2B with one part swapped (``vlsr_swap``, workloads/architecture_swap.py).

Mixer variants put one mixer in all 24 layers and size it to the parameter count of Qwen3.5-2B's own attention layer by one
free dimension, named in each comment. Widths come from the published 2,048-wide or proportionally scaled models.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from workloads.architecture_swap import make_mixer, matched_mixer  # noqa: E402
from workloads.hf import mixer_params  # noqa: E402

D = 2048
BASE = json.loads((HERE.parents[2] / "data/models/qwen3_5_2b/config.json").read_text())
GQA = dict(type="gqa", n_heads=8, n_kv_heads=2, head_dim=256, qk_norm=True, output_gate="fused_q", rotary_dim=64)
# DeepSeek-V2-Lite is 2,048 wide: 16 heads, latent 512, rotary key 64, q/k 128 and v 128 per head. Free: the query's rank.
MLA = dict(type="mla", n_heads=16, q_nope_head_dim=128, rope_head_dim=64, v_head_dim=128, kv_lora_rank=512)
# DeepSeek-V3.2 gives its indexer half as many heads as the attention, 128 wide, and keeps 2,048 tokens.
DSA = dict(MLA, type="dsa", indexer=dict(n_heads=8, head_dim=128, budget_tokens=2048))
RECURRENT = dict(k_head_dim=128, v_head_dim=128, conv_kernel=4)        # Qwen3.5, Kimi Linear. Free: the head count.
MAMBA2 = dict(type="mamba2", head_dim=64, state_size=128, n_groups=1, conv_kernel=4, chunk_size=128)
LAYERS = dict(BASE.get("text_config", BASE))["num_hidden_layers"]


def params(mixer):
    return sum(mixer_params(make_mixer(mixer), 0, D).values())


def mixers():
    target = params(GQA)
    rank, heads = range(64, 2049, 8), range(1, 65)
    sized = {
        "mla": matched_mixer(lambda n: dict(MLA, q_lora_rank=n), target, D, rank),
        "dsa": matched_mixer(lambda n: dict(DSA, q_lora_rank=n), target, D, rank),
        "gdn": matched_mixer(lambda n: dict(RECURRENT, type="gdn", n_qk_heads=n, n_v_heads=n), target, D, heads),
        "kda": matched_mixer(lambda n: dict(RECURRENT, type="kda", n_qk_heads=n, n_v_heads=n, forget_rank=128, gate_rank=0,
                                            decay_scales=n), target, D, heads),
        "mamba2": matched_mixer(lambda n: dict(MAMBA2, n_heads=n), target, D, heads),
    }
    return {"gqa": GQA, **sized}


BLOCKS = {
    # as many active feed-forward parameters as the dense 6,144: 8 of 128 experts, each 768 wide
    "moe": {"mlp": dict(kind="moe", intermediate=768, n_experts=128, top_k=8)},
    "hc4": {"residual": dict(type="hyper_connections", n_streams=4, lowrank=256)},                 # Qwen4's
    "mhc4": {"residual": dict(type="mhc", n_streams=4, sinkhorn_iters=20)},                        # DeepSeek V4's kind
    "loop2": {"loop": dict(layers=LAYERS // 2, passes=2)},                                         # half stored, run twice
}


def qwen4():
    """Qwen4-35B-A3B with one published setting changed at a time, for docs/results/architecture_boundaries.md."""
    base = json.loads((HERE.parents[2] / "data/models/qwen4_35b_a3b/config.json").read_text())
    n = base["text_config"]["num_hidden_layers"]
    edits = {
        "q4_hc1": dict(hc_count=1),                                                       # one residual stream, not four
        "q4_all_attn": dict(layer_types=["full_attention"] * n, full_attention_interval=1),
        "q4_all_gdn": dict(layer_types=["linear_attention"] * n, full_attention_interval=None),
        "q4_moe_coarse": dict(num_experts=128, moe_intermediate_size=1024, num_experts_per_tok=4),
        "q4_moe_fine": dict(num_experts=512, moe_intermediate_size=256, num_experts_per_tok=16),
        "q4_vocab152k": dict(vocab_size=151936),                                          # Qwen3's vocabulary
    }
    return {name: {**base, "text_config": {k: v for k, v in {**base["text_config"], **edit}.items() if v is not None
                                           or k in base["text_config"] and k not in edit}} for name, edit in edits.items()}


def configs():
    swaps = {**{name: {"mixer": mixer} for name, mixer in mixers().items()}, **BLOCKS}
    return {**{name: {**BASE, "vlsr_swap": swap} for name, swap in swaps.items()}, **qwen4()}


def main():
    for name, config in configs().items():
        folder = HERE / "configs" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    for name, mixer in mixers().items():
        print(f"{name:7s} {params(mixer) / 1e6:6.2f} M  {params(mixer) / params(GQA) - 1:+.1%}")


if __name__ == "__main__":
    main()
