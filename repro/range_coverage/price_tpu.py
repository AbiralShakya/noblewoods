"""The same for the TPU passes of repro/crosscheck_runs/tpu_ours.py, with its fill-ins. Writes steps_tpu.json.   python repro/range_coverage/price_tpu.py [jobs]"""
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import yaml
from price import HERE, ROOT, keep

# The published config of Qwen2.5-0.5B; SmolLM2's is in data/models.
QWEN = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_act": "silu", "hidden_size": 896, "intermediate_size": 4864, "max_position_embeddings": 32768, "num_attention_heads": 14,
        "num_hidden_layers": 24, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "tie_word_embeddings": True, "torch_dtype": "bfloat16", "use_sliding_window": False, "vocab_size": 151936}


def filled(gen):
    """Inputs Google does not publish: on-chip memory never the limit, energies zero (only time is used)."""
    from vlsr.spec import load_yaml
    d = load_yaml(str(ROOT / f"vlsr/presets/hw/real/google_tpu_{gen}.yaml"))
    d.pop("unpublished", None)
    for m in d["memory"]:
        if m["name"] == "vmem":
            m.update(bandwidth="60000GB/s", stream_efficiency=1.0)
            m.pop("bandwidth_bytes_per_s", None)
        if m["name"] == "hbm" and m.get("stream_efficiency") is None:
            m["stream_efficiency"] = 0.819
    for part in [*d["compute"], *d["memory"], d["package"]]:
        for k in part:
            if part[k] is None and any(t in k for t in ("pj", "energy", "leakage", "static_power", "latency_us", "idle_w")):
                part[k] = 0.0
    for m in d["memory"]:
        m.setdefault("energy_pj_per_bit", 0.0)
    d["system"] = {"chips": 1}
    return d


def one(x):
    import workloads.builders as b
    import workloads.hf as h
    from vlsr.evaluate import evaluate
    from vlsr.ir import Precision, Scenario
    from vlsr.spec import load_hardware
    name = f"tpu {x['chip']} {x['model']} {x['batch']}x{x['seq']}"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "chip.yaml").write_text(yaml.safe_dump(filled(x["chip"][3:]), sort_keys=False))
            Path(tmp, "config.json").write_text(json.dumps(QWEN))
            hw = load_hardware(f"{tmp}/chip.yaml")
            config = h.load_config(tmp if x["model"].startswith("qwen") else str(ROOT / "data/models/smollm2_135m"))
        precision = Precision(weights="bf16", activations="bf16", compute="bf16", kv_cache="bf16")
        wl = b.build_workload(config, Scenario("prefill", x["batch"], x["seq"], precision=precision), b.BuildOptions(prefill_logits="all", attention_impl="dense_masked"))
        last = max(i for i, o in enumerate(wl.ops) if o.name.startswith("lm_head"))
        wl = replace(wl, ops=[o for i, o in enumerate(wl.ops) if i <= last and o.kind != "gather" and "sampl" not in o.name and not o.name.startswith(("logits.", "next"))])
        report = evaluate(hw, wl).to_dict()
        name, step = keep(name, hw, report)
        return name, {**step, "stored_ms": x["ours_ms"]}
    except Exception as e:
        return name, {"refused": f"{type(e).__name__}: {e}"[:200]}


if __name__ == "__main__":
    rows = json.loads((ROOT / "data/validation/crosscheck/tpu_scalesim.json").read_text())["rows"]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        found = dict(pool.map(one, rows))
    (HERE / "steps_tpu.json").write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in found.items()) + "\n}\n")
    for k, v in found.items():
        print(k, v.get("refused") or f"{1e3 * v['step_s']:.3f} ms now, {v['stored_ms']} stored")
