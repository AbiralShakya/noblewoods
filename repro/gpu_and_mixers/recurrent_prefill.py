"""Why a recurrent prefill is too fast: VLSR's recurrence kernels beside the released kernels' bytes and depth. python recurrent_prefill.py OUT.json a100:8192 | a100:16384 | h100

One layer of each model. The per-kernel times do not depend on the number of layers."""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from gpu_points import REPO, config, point  # noqa: E402

A100 = str(REPO / "examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml")
NAMES = ("qk_l2norm_gates", "chunk_", "state_", "ssm_chunk", "ssm_step")


def recurrence(r, layer):
    return {k["name"][len(layer):]: {"us": round(k["s"] * 1e6, 1), "MB": round(k["hbm"] / 1e6, 1), "bound": k["bound"]} for k in r["kernels"]
            if k["name"].startswith(layer) and k["name"][len(layer):].startswith(NAMES)}


def main(out, what):
    folder, (gpu, _, s) = tempfile.mkdtemp(prefix="vlsr-mixers-"), what.partition(":")
    if gpu == "a100":
        text = json.loads((REPO / "data/models/qwen3_5_2b/config.json").read_text())
        text["text_config"].update(num_hidden_layers=1, layer_types=["linear_attention"])
        model = Path(folder) / "gdn1" / "config.json"
        model.parent.mkdir()
        model.write_text(json.dumps(text))
        r = point(A100, str(model), "prefill", 1, int(s), {"state": "fp32"}, mapper="analytic")
    else:
        mixer = dict(type="mamba2", n_heads=16, head_dim=128, state_size=128, n_groups=16, conv_kernel=4, chunk_size=64)
        r = point("nvidia_h100_sxm", config(folder, "m2", num_hidden_layers=1, intermediate_size=2048, vlsr_swap={"mixer": mixer}), "prefill", 8, 4096, {"state": "bf16"})
    rows = r if "error" in r else recurrence(r, "L0.")
    if "error" not in r:
        print(what, round(sum(v["us"] for v in rows.values())), "us", round(sum(v["MB"] for v in rows.values())), "MB")
    for name, v in rows.items():
        print("  ", name, v)
    Path(out).write_text(json.dumps({what: rows}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
