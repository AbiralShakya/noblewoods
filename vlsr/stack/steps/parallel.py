"""Splitting a model: one layer's matrices for each bundled model, what vlsr.rack needs of it, and the simulated shares.

``simulated`` is data/rack/arch_scale_realistic.json: each chip's own share run through the engine (vlsr.arch_scale) on
examples/chips/nw45_vlsr_realistic.yaml, the chip the page opens on, at batch 16 and 4,096 tokens of context. ``ranks`` holds those
shares' own steps (data/rack/arch_scale_steps_realistic.json). ``simulated_at`` says when and with which command they were made.
"""


def _config(path):
    """The model's config.json. vlsr.rack.model_shape reads a file and two bundled models are named by their folder."""
    from vlsr._resources import resource_path
    p = resource_path(path)
    return str(p / "config.json" if p.is_dir() else p)


def _matrices(cfg):
    """One layer's weight matrices as [name, inputs, outputs, how tensor parallel cuts it, copies]. The layer drawn is the first
    whose mixer is ordinary attention, else the first of any kind with heads; the MLP is that layer's own."""
    h, runs = cfg.hidden_size, [cfg.layers[i] for i, _ in cfg.schedule]
    full = next((r for r in runs if all(hasattr(r.mixer, k) for k in ("n_heads", "n_kv_heads", "head_dim"))), None)
    layer = full or next((r for r in runs if hasattr(r.mixer, "n_qk_heads")), runs[0])
    m, out, note = layer.mixer, [], None
    if full is not None:
        q, kv = m.n_heads * m.head_dim, m.n_kv_heads * m.head_dim
        out = [["Query", h, q, "out", 1], ["Key and value", h, 2 * kv, "kv", 1], ["Output", q, h, "in", 1]]
    elif hasattr(m, "n_qk_heads"):
        qk, v = m.n_qk_heads * m.k_head_dim, m.n_v_heads * m.v_head_dim
        out = [["Query and key", h, 2 * qk, "out", 1], ["Value", h, v, "out", 1], ["Output", v, h, "in", 1]]
    else:
        note = "This model's token mixer is not drawn: its matrices are not in a form this page reads."
    mlp = layer.mlp if layer.mlp is not None and layer.mlp.kind == "moe" else next((r.mlp for r in runs if r.mlp is not None and r.mlp.kind == "moe"), layer.mlp)
    if mlp is None:
        mlp = next((r.mlp for r in runs if r.mlp is not None), None)
    if mlp is not None:
        wide, copies = (2 if mlp.gated else 1) * mlp.intermediate, max(1, int(mlp.n_experts or 1))
        out += [["Expert up" if copies > 1 else "MLP up", h, wide, "out", copies], ["Expert down" if copies > 1 else "MLP down", mlp.intermediate, h, "in", copies]]
    return out, note


def data():
    import json

    from vlsr import rack, ui_engine
    from vlsr._resources import resource_path
    from workloads.hf import load_config

    models = {}
    for m in ui_engine.MODELS:
        try:
            path = _config(m["path"])
            s, (sheets, note) = rack.model_shape(path, "int8"), _matrices(load_config(path))
            models[m["id"]] = {"name": m.get("name") or m.get("label") or m["id"], "matrices": sheets, "note": note,
                               "shape": {"hidden": s["hidden"], "layers": s["layers"], "runs": len(s["schedule"]), "moe_runs": s["moe_runs"],
                                         "hop_vectors": list(s["hop_vectors"]), "experts": s["experts"], "top_k": s["top_k"], "heads": s["heads"],
                                         "kv_heads": s["kv_heads"]}}
        except Exception as error:                       # one unreadable model must not hide the rest
            models[m["id"]] = {"error": f"{type(error).__name__}: {error}"[:200]}
    stored = json.loads(resource_path("data", "rack", "arch_scale_realistic.json").read_text())
    steps = json.loads(resource_path("data", "rack", "arch_scale_steps_realistic.json").read_text())
    ids = {"qwen4_35b_a3b_config": "qwen4_35b_a3b"}
    keep = ("strategy", "gpus", "latency", "compute", "compute_s", "comm_s", "step_s", "scaling_efficiency")
    simulated = [{"model": ids.get(r["model"], r["model"]), **{k: r[k] for k in keep}} for r in stored["scaling"]
                 if ids.get(r["model"], r["model"]) in models and r["algorithm"] == "switch" and r["port_fraction"] == 1]
    repeated = {{"mixtral": "mixtral_8x7b", "qwen4": "qwen4_35b_a3b"}.get(k, k): {"r": v["r"], "ranks": v["ranks"]} for k, v in stored["repeated"].items()}
    return {"models": models, "simulated": simulated, "repeated": {k: v for k, v in repeated.items() if k in models},
            "ranks": _ranks(steps, models), "simulated_at": {"phase": "decode", "batch": 16, "context": 4096, **stored["made"]}, "published": PUBLISHED}


def _ranks(steps, models):
    """{model: {"one": its step on one chip, "tp": {chips: one chip's share, in seconds}, "ep": ...}}."""
    out, names = {}, {"mixtral": "mixtral_8x7b", "qwen4": "qwen4_35b_a3b"}
    for key, step in steps.items():
        m, _, split = key.partition("/")
        model = names.get(m, m)
        if model in models and "step_s" in step:
            row = out.setdefault(model, {"tp": {}, "ep": {}})
            if split:
                row[split[:2]][int(split[2:])] = step["step_s"]
            else:
                row["one"] = step["step_s"]
    return out


# Read 2026-12-22.
PUBLISHED = [
    {"what": "Megatron-LM, 3,072 A100s, 2021", "value": "52% of peak, training 1 trillion parameters cut by tensor, pipeline and data",
     "quote": "training iterations on a model with 1 trillion parameters at 502 petaFLOP/s on 3072 GPUs (per-GPU throughput of 52% of theoretical peak)",
     "source": "D. Narayanan et al., Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM, SC 2021", "url": "https://arxiv.org/abs/2104.04473"},
    {"what": "DeepSeek-V3 serving, 144 H800s, 2025", "value": "expert parallel over 144 chips, 14,800 tokens/s for each 8 chips",
     "quote": "Decoding Phase [Routed Expert EP144, MLA/Shared Expert DP144]: Each deployment unit spans 18 nodes ... Each H800 node delivers an average throughput of ... ~14.8k tokens/s output during decoding",
     "source": "DeepSeek, DeepSeek-V3/R1 Inference System Overview, 2025",
     "url": "https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md"},
    {"what": "Llama-3.1-70B, tensor parallel on GB200, 2026", "value": "8.7% less time per token from faster all-reduce alone",
     "quote": "from 11.0 µs for NCCL ring to 2.37 µs, yielding an 8.7% ITL reduction for the inference workload of Llama-3.1-70B",
     "source": "S. Shen et al., Every µs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives, arXiv 2607.16100, 2026",
     "url": "http://spcl.inf.ethz.ch/Publications/.pdf/shen-low-latency-nccl.pdf"},
]
