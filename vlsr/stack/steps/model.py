"""Model on the chip: every bundled model's layers and operations, read from its config.json by the engine's own workload builder.

``_model_ops.json`` is the table, written by ``python -m vlsr.stack.steps.model`` (about a minute; no chip is involved). It holds, for one
sequence, each matrix product's shape and FLOPs per token, at each length in ``LENGTHS``. A layer's time, energy and bytes come from the run.
"""
from __future__ import annotations

import dataclasses
import json
import re
from collections import OrderedDict
from pathlib import Path

TABLE = Path(__file__).with_name("_model_ops.json")
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
MIXERS = OrderedDict(gqa="Grouped attention (GQA)", mla="Latent attention (MLA)", dsa="Sparse attention (DSA)", gdn="Gated DeltaNet", kda="Kimi Delta Attention", mamba2="Mamba-2")
MIXER_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
SAVED_LENGTHS = (1024, 2048)

# docs/results/a100_muon_whole_steps.md: milliseconds of GPU kernels, [measured, predicted]. One A100-SXM4-80GB, eager PyTorch 2.14, bf16.
A100_STEPS = [
    {"model": "qwen3_0p6b", "name": "Qwen3-0.6B", "batch": 1, "tokens": 2048, "forward": [42.8, 42.1], "backward": [84.7, 85.4], "adamw": [9.9, 9.5], "muon": [109.7, 95.8]},
    {"model": "qwen3_0p6b", "name": "Qwen3-0.6B", "batch": 1, "tokens": 8192, "forward": [179.6, 165.4], "backward": [370.5, 360.4], "adamw": [9.9, 9.5], "muon": [112.2, 95.8]},
    {"model": "qwen3_0p6b", "name": "Qwen3-0.6B", "batch": 2, "tokens": 4096, "forward": [158.4, 146.1], "backward": [319.1, 308.6], "adamw": [9.9, 9.5], "muon": [111.9, 95.8]},
    {"model": "llama3_2_1b", "name": "Llama-3.2-1B", "batch": 1, "tokens": 2048, "forward": [43.7, 41.4], "backward": [84.5, 81.9], "adamw": [20.6, 19.8], "muon": [275.4, 238.9]},
    {"model": "llama3_2_1b", "name": "Llama-3.2-1B", "batch": 1, "tokens": 4096, "forward": [81.2, 77.3], "backward": [159.7, 158.0], "adamw": [20.7, 19.8], "muon": [275.6, 238.9]},
    {"model": "llama3_2_1b", "name": "Llama-3.2-1B", "batch": 2, "tokens": 4096, "forward": [150.8, 141.2], "backward": [294.0, 289.0], "adamw": [20.6, 19.8], "muon": [275.3, 238.9]},
]
# docs/results/arch_models.md, decode at batch 16, tokens per second at 4,096 and 32,768 tokens of context: the engine on two chip files.
# The 45 nm column is the older chip file; the page shows the realistic one, docs/results/arch_models/nw45_vlsr_realistic.json.
MIXER_RUNS = {"gqa": {"nw45": [2670, 139], "a100": [2907, 869]}, "mla": {"nw45": [1131, 179], "a100": [3169, 1300]}, "dsa": {"nw45": [1314, 946], "a100": [2828, 2006]},
              "gdn": {"nw45": [3312, 3312], "a100": [4033, 4033]}, "kda": {"nw45": [3249, 3249], "a100": [3863, 3863]}, "mamba2": {"nw45": [3418, 3418], "a100": [3903, 3903]}}

# Opened and read on Dec 22 2026. ``quote`` is the sentence or row the figure comes from.
PUBLISHED = {
    "mixers": [
        {"what": "Kimi Linear 48B, 1M tokens of context", "figure": "1.84 ms per token against 11.48 ms with MLA", "who": "Moonshot AI, 2025",
         "cite": "Kimi Team, Kimi Linear: An Expressive, Efficient Attention Architecture, arXiv:2510.26692, 2025, Figure 1",
         "quote": "a 6.3x faster TPOT (1.84ms vs. 11.48ms) than MLA at 1M tokens"},
    ],
    "training": [
        {"what": "Llama 3 405B, 8,192 to 16,384 H100s", "figure": "MFU 38 to 43%", "who": "Meta, 2024",
         "cite": "Llama Team, The Llama 3 Herd of Models, arXiv:2407.21783, 2024, Table 4 and section 3.3.2",
         "quote": "an overall BF16 Model FLOPs Utilization (MFU; Chowdhery et al. (2023)) of 38-43% for the configurations shown in Table 4"},
        {"what": "PaLM 540B, 6,144 TPU v4", "figure": "MFU 46.2%", "who": "Google, 2022",
         "cite": "Chowdhery et al., PaLM: Scaling Language Modeling with Pathways, arXiv:2204.02311, 2022, Table 2 and appendix B",
         "quote": "very high efficiency of 46.2% in model FLOPs utilization"},
        {"what": "Muon on Llama 3 405B, 16M tokens a step", "figure": "0.5% more FLOPs", "who": "Jordan et al., 2024",
         "cite": "K. Jordan et al., Muon: An optimizer for hidden layers in neural networks, 2024, https://kellerjordan.github.io/posts/muon/",
         "quote": "each step of the NS iteration requires 2(2nm^2 + m^3) matmul FLOPs; the overhead of using Muon for this training would be 5*16384/16000000 = 0.5%"},
    ],
}


def _short(name):
    return re.sub(r"\d+", "#", re.sub(r"^L\d+\.", "", name))


def _mixer(m):
    """What the mixer is, as [label, value] rows, and its family."""
    kind = type(m).__name__
    if m is None:
        return {"family": "none", "label": "No token mixer", "rows": []}
    if kind == "AttentionSpec":
        rows = [["Query heads", m.n_heads], ["Key-value heads", m.n_kv_heads], ["Head width", m.head_dim]]
        label = f"{m.n_heads // m.n_kv_heads}:1 grouped attention" if m.n_kv_heads < m.n_heads else "Attention"
        if m.window:
            rows.append(["Window, tokens", m.window])
            label = "Sliding-window attention"
        if m.indexer:
            rows += [["Tokens kept per query", m.indexer.budget_tokens], ["Index heads", m.indexer.n_heads], ["Tokens per index key", m.indexer.compress_ratio]]
            label = "Sparse attention"
        return {"family": "sparse" if m.indexer else "attention", "label": label, "rows": rows, "heads": m.n_heads, "kv": m.n_kv_heads}
    if kind == "LatentAttentionSpec":
        rows = [["Heads", m.n_heads], ["Latent row", f"{m.kv_lora_rank} + {m.rope_head_dim}"], ["Query rank", m.q_lora_rank or "full"]]
        if m.selection:
            rows.append(["Tokens kept per query", m.selection.budget_tokens])
        return {"family": "latent", "label": "Latent attention, sparse" if m.selection else "Latent attention (MLA)", "rows": rows, "heads": m.n_heads, "kv": 1}
    if kind == "CompressedAttentionSpec":
        rows = [["Heads", m.n_heads], ["Window, tokens", m.window], ["Tokens per compressed row", m.compress_ratio or "none"], ["Rows kept", m.selected_rows or "all"]]
        return {"family": "sparse", "label": "Compressed attention" if m.compress_ratio else "Sliding-window attention", "rows": rows, "heads": m.n_heads, "kv": 1}
    if kind == "Mamba2Spec":
        return {"family": "recurrent", "label": "Mamba-2", "rows": [["Heads", m.n_heads], ["Head width", m.head_dim], ["State per head channel", m.state_size]], "heads": m.n_heads, "kv": 0}
    label = "Kimi Delta Attention" if kind == "KimiDeltaAttentionSpec" else "Gated DeltaNet"
    return {"family": "recurrent", "label": label, "rows": [["Heads", m.n_v_heads], ["State per head", f"{m.k_head_dim} x {m.v_head_dim}, {m.state_fmt}"]], "heads": m.n_v_heads, "kv": 0}


def _mlp(m):
    if m is None:
        return {"kind": "none", "label": "No feed-forward block", "rows": []}
    if m.n_experts:
        rows = [["Experts", m.n_experts], ["Used per token", m.top_k], ["Expert width", m.intermediate]]
        if m.n_shared_experts:
            rows.append(["Shared experts", m.n_shared_experts])
        return {"kind": "moe", "label": "Mixture of experts", "rows": rows, "experts": m.n_experts, "top": m.top_k}
    return {"kind": "dense", "label": "Feed-forward", "rows": [["Width", m.intermediate], ["Gated", "yes" if m.gated else "no"]]}


def _streams(cfg):
    h = cfg.hyper_connections
    if h is not None:
        return {"n": h.n_streams, "label": "Hyper-connections" if type(h).__name__ == "HyperConnectionSpec" else "Manifold hyper-connections (mHC)"}
    return {"n": 1, "label": "Attention residuals" if cfg.attn_residual else "One residual stream"}


def _pack(values):
    """One number when it is the same at every length."""
    return values[0] if all(v == values[0] for v in values) else values


def _workload(cfg, phase, tokens, batch=1):
    from vlsr.run import make_scenario
    from workloads.builders import BuildOptions, build_workload
    return build_workload(cfg, make_scenario(phase, batch, tokens, {"activations": "bf16", "kv_cache": "bf16"}), BuildOptions(gdn_chunk_size=64, gdn_fused_decode=True))


def _products(ops, per):
    """Matrix products by the name the engine reports them under: [flops per token, m, n, k, count, holds weights]. A fused attention is one row."""
    out = OrderedDict()
    for op in ops:
        if op.kind != "matmul" or not op.flops:
            continue
        name = re.sub(r"\.rest$", "", _short(op.name))
        if (op.fusion_group or "").endswith(".attention"):
            name = "attention"
        weights = any(a.tensor.cls in ("weight", "embedding_table") for a in op.accesses)
        if name in out:
            out[name][0] += op.flops / per
        else:
            out[name] = [op.flops / per, op.m, op.n, op.k, op.count, int(weights)]
    return out


def _table(cfg, phase):
    """{layer index or None: {name: row packed over LENGTHS}}."""
    seen = {}
    for tokens in LENGTHS:
        by_layer = OrderedDict()
        for op in _workload(cfg, phase, tokens).ops:
            found = re.match(r"^L(\d+)\.", op.name)
            by_layer.setdefault(int(found.group(1)) if found else None, []).append(op)
        for layer, ops in by_layer.items():
            for name, row in _products(ops, tokens if phase == "prefill" else 1).items():
                seen.setdefault(layer, OrderedDict()).setdefault(name, []).append(row)
    return {layer: {name: [_pack(list(column)) for column in zip(*rows)] for name, rows in table.items() if len(rows) == len(LENGTHS)} for layer, table in seen.items()}


def _saved(cfg, tokens):
    """Bytes of activations each layer writes in the forward pass and a backward operation reads, for one sequence."""
    from vlsr.run import make_scenario
    from workloads.builders import BuildOptions, build_workload
    scenario = dataclasses.replace(make_scenario("train", 1, tokens, {k: "bf16" for k in ("weights", "activations", "compute")}), optimizer="adamw")
    wrote, kept, done = {}, {}, set()
    for op in build_workload(cfg, scenario, BuildOptions(gdn_chunk_size=64, hybrid_training=True)).ops:
        for a in op.accesses:
            t = a.tensor
            if t.cls != "activation" or t.transient:
                continue
            if op.phase == "train_fwd" and a.write_bytes:
                wrote.setdefault(t.name, op.layer)
            elif op.phase == "train_bwd" and a.read_bytes and t.name in wrote and t.name not in done:
                done.add(t.name)
                kept[wrote[t.name]] = kept.get(wrote[t.name], 0.0) + t.bytes
    return kept


def describe(cfg):
    from workloads.describe import architecture_kind
    decode, prefill = _table(cfg, "decode"), _table(cfg, "prefill")
    try:
        saved = [_saved(cfg, n) for n in SAVED_LENGTHS]
    except Exception:           # the builder has no backward pass for this architecture
        saved = None
    types, index = [], []
    for i, layer in enumerate(cfg.layers):
        t = {"mixer": _mixer(layer.mixer), "mlp": _mlp(layer.mlp), "decode": decode.get(i, {}), "prefill": prefill.get(i, {})}
        if t not in types:
            types.append(t)
        index.append(types.index(t))
    out = {"name": cfg.name, "kind": architecture_kind(cfg), "d": cfg.hidden_size, "vocab": cfg.vocab_size, "tied": cfg.tie_word_embeddings, "streams": _streams(cfg),
           "passes": len(cfg.schedule) // max(1, len(cfg.layers)) if cfg.loop else 1, "types": types, "layers": index,
           "head": {"decode": decode.get(None, {}), "prefill": prefill.get(None, {})}}
    if saved:
        n = len(cfg.layers)
        out["saved"] = {"layers": [[s.get(i, 0.0) for i in range(n)] for s in saved], "rest": [sum(v for k, v in s.items() if k is None or k >= n) for s in saved]}
        if len(set(out["saved"]["layers"][0])) == 1:
            out["saved"]["layers"] = [[row[0]] for row in out["saved"]["layers"]]
    return out


def mixers():
    """One layer's token mixer for one token: matrix FLOPs, element operations, and bytes of cache or state read and written, at each length."""
    from vlsr._resources import resource_path
    from workloads.hf import load_config
    out = OrderedDict()
    for key, label in MIXERS.items():
        cfg, rows = load_config(str(resource_path("docs", "results", "arch_models", "configs", key, "config.json"))), []
        for tokens in MIXER_LENGTHS:
            flops = elements = context = weights = 0.0
            for op in _workload(cfg, "decode", tokens).ops:
                if op.layer != 0 or re.search(r"mlp|input_norm|post_attn_norm|residual_add", op.name):
                    continue
                flops += op.flops if op.kind == "matmul" else 0.0
                elements += op.flops if op.kind != "matmul" else 0.0
                for a in op.accesses:
                    if a.tensor.cls in ("kv_cache", "recurrent_state") and not a.tensor.transient:
                        context += a.read_bytes + a.write_bytes
                    elif a.tensor.cls == "weight":
                        weights += a.read_bytes
            rows.append([flops, elements, context, weights])
        out[key] = {"label": label, **{k: _pack(list(c)) for k, c in zip(("flops", "elements", "context_bytes", "weight_bytes"), zip(*rows))}}
    return out


def build():
    from vlsr import ui_engine
    from vlsr._resources import resource_path
    from workloads.hf import load_config
    models = OrderedDict()
    for m in ui_engine.MODELS:
        path = resource_path(*m["path"].split("/")) if isinstance(m["path"], str) else m["path"]
        models[m["id"]] = {**describe(load_config(str(path))), "label": m["name"], "lab": m.get("lab"), "params_b": m.get("params_b"), "active_params_b": m.get("active_params_b")}
        print(m["id"], len(models[m["id"]]["types"]), "layer types")
    return {"lengths": LENGTHS, "saved_lengths": SAVED_LENGTHS, "models": models, "mixer_lengths": MIXER_LENGTHS, "mixers": mixers()}


def data():
    from vlsr._resources import resource_path
    own = json.loads(resource_path("docs", "results", "arch_models", "nw45_vlsr_realistic.json").read_text())
    runs = {k: {"a100": v["a100"], "realistic": [round(own["runs"][k][c]["tokens_per_s"]) for c in ("4096", "32768")]} for k, v in MIXER_RUNS.items()}
    return {**json.loads(TABLE.read_text()), "a100_steps": A100_STEPS, "mixer_runs": runs, "mixer_runs_made": own["made"], "published": PUBLISHED}


if __name__ == "__main__":
    TABLE.write_text(json.dumps(build(), separators=(",", ":")))
