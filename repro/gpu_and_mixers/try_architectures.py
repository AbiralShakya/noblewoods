"""Ask VLSR for architectures it does not list, the way a user would, and print exactly what it answers. python try_architectures.py"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vlsr.run import make_scenario  # noqa: E402
from workloads.builders import BuildOptions, build_workload  # noqa: E402
from workloads.hf import load_config  # noqa: E402

BASE = json.loads((REPO / "data/models/llama3_2_1b/config.json").read_text())
SWAP = {  # what a user would write in vlsr_swap
    "Mamba-3": dict(type="mamba3", n_heads=64, head_dim=64, state_size=128, rank=4),
    "Mamba-3 as Mamba-2 with a rank": dict(type="mamba2", n_heads=64, head_dim=64, state_size=128, n_groups=1, conv_kernel=4, chunk_size=64, mimo_rank=4),
    "RWKV-7": dict(type="rwkv7", n_heads=32, head_dim=64),
    "convolutional mixer": dict(type="conv", kernel=8192),
    "block-sparse attention": dict(type="gqa", n_heads=16, n_kv_heads=4, head_dim=128, block_size=512, keep_blocks=8),
    "test-time training": dict(type="ttt", inner_width=2048),
}
HF = {"Mamba-3": "mamba3", "RWKV-7": "rwkv7", "diffusion (LLaDA)": "llada", "diffusion (Dream)": "Dream", "Mamba-2": "mamba2"}


def attempt(label, config, phase="decode", batch=1, tokens=4096, **build):
    path = Path(tempfile.mkdtemp(prefix="vlsr-mixers-")) / "config.json"
    path.write_text(json.dumps(config))
    try:
        wl = build_workload(load_config(str(path)), make_scenario(phase, batch, tokens, dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16"), optimizer="adamw" if phase == "train" else None), BuildOptions(gdn_chunk_size=64, **build))
        flops = sum(op.flops for op in wl.ops if op.kind == "matmul")
        print(f"{label}: builds, {flops / 1e9:.1f} GFLOP of products")
        return wl
    except Exception as e:  # noqa: BLE001  the message is the result
        print(f"{label}: {type(e).__name__}: {str(e)[:300]}")


for name, mixer in SWAP.items():
    attempt(f"vlsr_swap {name}", {**BASE, "vlsr_swap": {"mixer": mixer}})
for name, kind in HF.items():
    attempt(f"config.json {name}", {**BASE, "model_type": kind, "architectures": [kind]})
attempt("sliding window through vlsr_swap", {**BASE, "vlsr_swap": {"mixer": dict(type="gqa", kind="sliding", window=1024, n_heads=16, n_kv_heads=4, head_dim=128)}})
attempt("diffusion step as a prompt with a causal mask", BASE, "prefill")
attempt("diffusion step as a prompt, every pair scored", BASE, "prefill", attention_impl="dense_masked")
attempt("train a recurrent mixer", {**BASE, "vlsr_swap": {"mixer": dict(type="mamba2", n_heads=64, head_dim=64, state_size=128, n_groups=1, conv_kernel=4, chunk_size=64)}}, "train")
