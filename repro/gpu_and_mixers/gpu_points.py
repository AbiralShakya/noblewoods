"""VLSR on NVIDIA GPUs beside published kernel measurements. python gpu_points.py OUT.json GROUP [GROUP ...]   (no engine file is changed)

Groups: attn_h100, attn_b200, attn_a100, m3_decode, m3_prefill. Graph mode, launches left out, so a kernel's time is its own.
Attention follows the FlashAttention papers' benchmark: 2,048 wide, heads of 64, 128 or 256, bf16, batch x length = 16k (32k on the B200).
"""
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vlsr.run import make_scenario, run  # noqa: E402

BF16 = dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")
A100_FILE = REPO / "examples/systems/calibrated/a100_train_kernels.yaml"


def config(folder, name, **text):
    base = json.loads((REPO / "data/models/llama3_2_1b/config.json").read_text())
    path = Path(folder) / name / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**base, **text}))
    return str(path)


def attention_only(folder, head_dim):
    return config(folder, f"attn{head_dim}", hidden_size=2048, num_attention_heads=2048 // head_dim, num_key_value_heads=2048 // head_dim,
                  head_dim=head_dim, num_hidden_layers=1, intermediate_size=2048)


def recurrent(folder, kind, state):
    """The Mamba-3 paper's 1.5B models: 2,048 wide, 24 layers, feed-forward 4,096 (Appendix C, G.2). Vocabulary assumed Llama 3's."""
    mixer = {"mamba2": dict(type="mamba2", n_heads=64, head_dim=64, state_size=state, n_groups=1, conv_kernel=4, chunk_size=128),
             "gdn": dict(type="gdn", n_qk_heads=2048 // state, n_v_heads=2048 // state, k_head_dim=state, v_head_dim=state, conv_kernel=4)}[kind]
    return config(folder, f"{kind}{state}", num_hidden_layers=24, intermediate_size=4096, vlsr_swap={"mixer": mixer})


def point(hw, model, phase, batch, tokens, precision=None, overrides=None, mapper=None, exclude=("launch",), **build):
    build = {"gdn_chunk_size": 64, "sampling_implementation": "gumbel_max", **build}
    if phase == "decode":
        build["gdn_fused_decode"] = True
    out = run(hw, model, [make_scenario(phase, batch, tokens, {**BF16, **(precision or {})})], overrides=overrides,
              options={"launch_mode": "graph", "exclude_terms": list(exclude), **({"mapper": mapper} if mapper else {})}, build=build)["results"][0]
    if "error" in out:
        return {"error": out["error"][:400]}
    r = out["report"]
    kernels = [{"name": k["name"], "s": k["time_s"], "bound": k["bound_by"], "terms": k["terms_s"], "hbm": k["bytes_by_level"].get("hbm", 0.0),
                "flops": k["flops"]} for k in r["ops"]]
    return {"step_s": r["step_time_s"], "tokens_per_s": r["tokens_per_s"], "kernels": kernels}


def attention(hw, folder, lengths, total, heads=(64, 128, 256), overrides=None, exclude=("launch",)):
    rows = []
    for d in heads:
        for s in lengths:
            r = point(hw, attention_only(folder, d), "prefill", total // s, s, overrides=overrides, exclude=exclude)
            row = {"head_dim": d, "length": s, "batch": total // s}
            if "error" in r:
                rows.append({**row, **r})
                continue
            k = [k for k in r["kernels"] if k["name"].startswith("L0.attention")]
            t = sum(x["s"] for x in k)
            rows.append({**row, "s": t, "causal_tflops": 2 * s * s * 2048 * (total // s) / t / 1e12, "bound": [x["bound"] for x in k], "terms": k[0]["terms"], "names": [x["name"] for x in k]})
            print(hw if len(str(hw)) < 30 else Path(hw).stem, d, s, round(rows[-1]["causal_tflops"]), rows[-1]["bound"], flush=True)
    return rows


def recurrent_kernels(r, layer="L0."):
    groups = defaultdict(float)
    for k in r["kernels"]:
        if k["name"].startswith(layer):
            groups[k["name"][len(layer):]] += k["s"]
    return dict(groups)


def main(out, groups):
    folder, result = tempfile.mkdtemp(prefix="vlsr-mixers-"), {}
    for g in groups:
        if g == "attn_h100":
            result[g] = attention("nvidia_h100_sxm", folder, (512, 1024, 2048, 4096, 8192, 16384), 16384)
        elif g == "attn_a100":
            result[g] = attention(str(A100_FILE), folder, (512, 1024, 2048, 4096, 8192, 16384), 16384, (64, 128))
        elif g.startswith("schedule_"):         # the same points through the engine with meta.attention_schedule
            gpu = g.split("_")[1]
            tokens, extra = (32768, {"memory.hbm.stream_efficiency": 0.931, **{f"compute.{u}.launch_overhead_us": 2.77 for u in ("sm_tensor", "sm_fp32", "sm_sfu")}}) if gpu == "b200" else (16384, None)
            result[g] = attention(str(REPO / f"examples/systems/calibrated/{gpu}_flash_attention.yaml"), folder, (tokens // 32, tokens), tokens, (128,), extra, ("launch", "power_limit") if gpu == "b200" else ("launch",))
        elif g == "attn_a100_shipped":
            result[g] = attention("nvidia_a100_sxm4_80gb", folder, (512, 4096, 16384), 16384, (64, 128))
        elif g == "attn_b200":
            result[g] = attention("nvidia_b200", folder, (1024, 4096, 32768), 32768, (128,),
                                  {"memory.hbm.stream_efficiency": 0.931, "compute.sm_tensor.launch_overhead_us": 2.77,
                                   "compute.sm_fp32.launch_overhead_us": 2.77, "compute.sm_sfu.launch_overhead_us": 2.77})
        elif g == "m3_decode":
            for kind in ("mamba2", "gdn"):
                for state, fmt in ((128, "fp32"), (128, "bf16"), (64, "fp32"), (64, "bf16")):
                    r = point("nvidia_h100_sxm", recurrent(folder, kind, state), "decode", 128, 1024, {"state": fmt})
                    result.setdefault(g, {})[f"{kind}/{state}/{fmt}"] = r if "error" in r else {"step_s": r["step_s"], "layer0": recurrent_kernels(r)}
                    print(kind, state, fmt, r.get("step_s", r.get("error")), flush=True)
        elif g == "m3_prefill":
            for kind in ("mamba2", "gdn"):
                for s in (512, 4096):
                    r = point("nvidia_h100_sxm", recurrent(folder, kind, 128), "prefill", 128 if s == 512 else 16, s)
                    result.setdefault(g, {})[f"{kind}/{s}"] = r if "error" in r else {"step_s": r["step_s"], "tokens_per_s": r["tokens_per_s"], "layer0": recurrent_kernels(r)}
                    print(kind, s, r.get("tokens_per_s", r.get("error")), flush=True)
            for s in (512, 4096):
                r = point("nvidia_h100_sxm", str(REPO / "data/models/llama3_2_1b/config.json"), "prefill", 128 if s == 512 else 16, s)
                result[g][f"llama/{s}"] = r if "error" in r else {"step_s": r["step_s"], "tokens_per_s": r["tokens_per_s"], "layer0": recurrent_kernels(r)}
                print("llama", s, r.get("tokens_per_s", r.get("error")), flush=True)
    Path(out).write_text(json.dumps(result, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
