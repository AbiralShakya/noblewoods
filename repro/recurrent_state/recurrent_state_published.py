"""The update against published measurements: vLLM's pull request 62004 (ReplaySSM for Gated DeltaNet, Apache-2.0), Qwen3.5-4B on one H100, FP32 state, buffer of 16.

    python repro/recurrent_state/recurrent_state_published.py CONFIG.json      # Qwen/Qwen3.5-4B's config.json, not kept here

Read after the predictions of docs/predictions/recurrent_state.md. Nothing was fitted to it."""
import json
import sys

import recurrent_state_study as study

URL = "https://github.com/vllm-project/vllm/pull/62004"
SHARE_OF_PEAK = {1: 0.090, 8: 0.352, 32: 0.713, 128: 0.845, 256: 0.863, 512: 0.875}         # HBM bandwidth the one-pass kernel reaches, cold L2
SPEEDUP = {1: 0.88, 8: 1.34, 32: 1.54, 128: 1.66, 256: 1.68, 512: 1.67}                     # of the kernel that writes once in 16 steps
STEP = {1: 0.99, 8: 1.03, 32: 1.08, 128: 1.21, 256: 1.27, 512: 1.30}                         # of the whole step
BEST_BUFFER = {8: 1.58, 16: 1.68, 32: 1.59}                                                 # the same at 256 users, by buffer length
PEAK = 3.35e12
HELD = study.HERE / "published.json"


def bytes_with_half_pairs(window, side=128):
    """A cell's bytes when the pairs are kept in 16 bits, as that kernel keeps them: least at window = side / 8, 16 here."""
    return 4 * (1 + 1 / window) + 2 * ((window - 1) / 2 + 1) * 2 / side


def simulate(config, users):
    """Seconds of the update, one pass and deferred by the engine's own option, which rebuilds the state on the matrix units as that kernel does."""
    import yaml
    from vlsr.design import evaluate_config
    file, out = study.ROOT / study.FILES["h100"], {}
    for name, extra in (("one pass", {}), ("deferred", {"recurrent_replay_window": 16, "recurrent_replay_products": "matrix"})):
        r = evaluate_config({"hardware": yaml.safe_load(file.read_text()), "options": {"exclude_terms": ["launch"], "estimate_range": False},
                             "workload": {"model": str(config), "phase": "decode", "batch": users, "context": 1024, "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16"),
                                          "build": {"sampling_implementation": "gumbel_max", "gdn_fused_decode": True, **extra}}}, detail="operation_times", config_dir=file.parent)
        ops = [o for o in r["report"]["ops"] if any(k in o["name"] for k in ("state_fused", "state_replayed", "replay_state", "gdn_recurrent"))]
        out[name] = (sum(o["time_s"] for o in ops), r["results"]["step_time_s"])
    return out


def main(config):
    from pathlib import Path
    config = Path(config).resolve()
    t = json.loads(config.read_text())
    t = t.get("text_config", t)
    layers = t["num_hidden_layers"] * 3 // 4
    moved = 8 * t["linear_num_value_heads"] * t["linear_key_head_dim"] * t["linear_value_head_dim"] * layers
    held = {}
    for users in SHARE_OF_PEAK:
        r = simulate(config, users)
        one, late = r["one pass"], r["deferred"]
        held[users] = {"share_of_peak": moved * users / one[0] / PEAK, "speedup": one[0] / late[0], "step": one[1] / late[1]}
        h = held[users]
        print(f"{users:4d} users: share of peak {h['share_of_peak']:.3f}, measured {SHARE_OF_PEAK[users]:.3f}; faster when deferred {h['speedup']:.2f}, measured {SPEEDUP[users]:.2f}; step {h['step']:.2f}, measured {STEP[users]:.2f}")
    HELD.write_text(json.dumps(held, indent=1) + "\n")
    print({w: round(8 / bytes_with_half_pairs(w), 2) for w in BEST_BUFFER}, "by bytes alone, measured", BEST_BUFFER)


if __name__ == "__main__":
    main(sys.argv[1])
