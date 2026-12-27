"""Three attention layouts of one model on two chips: docs/results/next_stranger.md. About a minute. `python repro/next_stranger/three_layouts.py`

The model is nobody's: a config.json of the Llama family, made for this. Decode, 16 users, 4,096 tokens."""
import vlsr

MODEL = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 3072, "intermediate_size": 8192, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 96,
         "num_hidden_layers": 32, "vocab_size": 64000, "max_position_embeddings": 32768, "rms_norm_eps": 1e-5, "hidden_act": "silu", "tie_word_embeddings": False, "torch_dtype": "bfloat16"}

if __name__ == "__main__":
    print(f"{'chip':22s}{'KV heads':>9s}{'tokens/s':>10s}{'mJ a token':>11s}{'attention ms':>14s}")
    for chip in ("nw45_vlsr_realistic", "nvidia_h100_sxm"):
        of = {heads: vlsr.study(chip, MODEL, users=16).change(model={"attention.kv_heads": heads}) for heads in (32, 8, 1)}
        for heads, study in of.items():
            r = study.run()
            print(f"{chip:22s}{heads:9d}{r.tokens_per_s:10.1f}{1e3 * r.j_per_token:11.1f}{1e3 * sum(o['time_s'] for o in r.operations if o['layer'] == 'attention'):14.2f}")
        rows = of[1].against(of[8])
        print(f"  1 against 8: x{rows.row('chip.tokens_per_s').ratio:.2f}; order kept in {rows.settled} of 100 (95 is clear)")
