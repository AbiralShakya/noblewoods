"""Splits priced by the engine against published runs whose answers were known beforehand: not blind.

    python repro/ideas_parallel_known.py splits          # one step on four A100s, seven ways, modelled
    python repro/ideas_parallel_known.py llama405b       # time to first token of 128,000 tokens on 8, 16 and 32 H100s, arXiv:2411.01783
    python repro/ideas_parallel_known.py striped [--all] # striped over contiguous ring, training on 8 A100s, arXiv:2311.09431
"""
import dataclasses
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlsr.ideas import Idea, compare                                                  # noqa: E402
from vlsr.ideas.library.parallel_context import ring                                  # noqa: E402
from vlsr.ideas.library.parallel_mirrored import mirrored_ring                        # noqa: E402
from vlsr.ideas.parallel import networked, split                                             # noqa: E402
from vlsr.ideas.schedule import Cluster, Wire                                         # noqa: E402


# ---------------------------------------------------------------- four A100s, modelled

def _ways():
    from vlsr.ideas.library.parallel_context import all_gather, all_to_all
    context = lambda how: (lambda s: split(s, context=4, how=how))
    return {"tensor": lambda s: split(s, tensor=4), "all-gather, tokens in order": context(all_gather), "ring, in order": context(ring), "ring, striped": context(lambda a, m: ring(a, m, striped=True)),
            "ring, mirrored": context(mirrored_ring), "all-to-all over heads": context(all_to_all), "pipeline, between two results": lambda s: split(s, pipeline=4)}


def _priced(job):
    name, tokens = job
    found = compare(Idea(name, step=_ways()[name]), "qwen3_0p6b", str(ROOT / "examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml"), phase="train_fwd", batch=1, context=tokens)
    return job, _parts(found.before), _parts(found.after)


def splits():
    jobs = [(name, tokens) for tokens in (4096, 32768) for name in _ways()]
    with ProcessPoolExecutor(4) as pool:
        rows = {job: (a, b) for job, a, b in pool.map(_priced, jobs)}
    for tokens in (4096, 32768):
        one = rows["tensor", tokens][0]
        print(f"Qwen3 0.6B, forward, {tokens:,} tokens, ms: one A100 {one['step'] * 1e3:.1f}, of which attention {one['attention'] * 1e3:.1f}")
        for name in _ways():
            p = rows[name, tokens][1]
            print(f"  {name:32s}{p['step'] * 1e3:8.1f}   attention {p['attention'] * 1e3:6.1f}, network {p.get('network', 0) * 1e3:5.1f}")


# ---------------------------------------------------------------- 405B

H100 = str(ROOT / "examples/systems/calibrated/h100_flash_attention.yaml")            # its attention is within 5% of FlashAttention-3's published speeds
MEASURED = {"8, tensor": 42.010, "16, context": 21.042, "16, tensor": 29.917, "32, context": 10.950, "32, tensor": 19.841}
RUNS = {"8, tensor": dict(tensor=8), "16, context": dict(tensor=8, context=2), "16, tensor": dict(tensor=16), "32, context": dict(tensor=8, context=4), "32, tensor": dict(tensor=32)}


@contextmanager
def the_papers_gpu(clock=800 / 989.4, memory=2.4 / 3.35):
    """The paper's H100s are held to 500 W: 800 TFLOP/s in bf16 instead of 989, and 2.4 TB/s of memory instead of 3.35 (its appendix on MFU)."""
    import vlsr.design as design
    load = design._load_design_hardware

    def slower(*args, **kwargs):
        hw = load(*args, **kwargs)
        shrink = lambda m: dataclasses.replace(m, bandwidth_bytes_per_s=m.bandwidth_bytes_per_s * memory, shared_ceiling_bytes_per_s=m.shared_ceiling_bytes_per_s * memory, capacity_bytes=96e9) if m.name == "hbm" else m
        return dataclasses.replace(hw, compute=[dataclasses.replace(u, freq_ghz=u.freq_ghz * clock) for u in hw.compute], memory=[shrink(m) for m in hw.memory])
    design._load_design_hardware = slower
    try:
        yield
    finally:
        design._load_design_hardware = load


def first_token(job):
    name, stock = job
    how = dict(RUNS[name])
    if "context" in how:
        how.update(how=mirrored_ring, machine=Cluster(how["context"], 1, link=Wire(450e9), nic=Wire(50e9)))
    chip = networked({"hardware": {"extends": H100}}, int(name.split(",")[0]) // 8, 50e9, 20.0)
    from contextlib import nullcontext
    with nullcontext() if stock else the_papers_gpu():
        after = _after(Idea(name, step=lambda s: split(s, **how)), str(ROOT / "data/validation/llama3_1_405b/config.json"), chip, phase="prefill", batch=1, context=128000,
                       build={"sampling_implementation": "gumbel_max"}, precision={"weights": "fp8_e4m3", "activations": "bf16", "kv_cache": "bf16", "compute": "fp8_e4m3"})
    return name, stock, _parts(after)


def _after(idea, model, chip, **point):
    """The split side only: the step before it does not fit one chip."""
    from vlsr import cli_input, export
    from vlsr.evaluate import without_assertion_replays
    from vlsr.ideas import Side, applied
    folder = tempfile.mkdtemp()
    path = Path(folder) / "chip.json"
    path.write_text(json.dumps(chip))
    with applied(idea.step), without_assertion_replays():
        return Side(*export.capture(cli_input.check_model(model), str(path), **point))


def _parts(side):
    ops = side.result["report"]["ops"]
    group = lambda o: "network" if o["kind"] == "collective" else "attention" if "attention" in o["name"] else "other"
    out = {"step": side.report["summary"]["step_time_s"]}
    for o in ops:
        out[group(o)] = out.get(group(o), 0.0) + o["time_s"]
    return out


def llama405b():
    jobs = [(n, stock) for stock in (False, True) for n in RUNS]
    with ProcessPoolExecutor(4) as pool:
        rows = {(n, s): p for n, s, p in pool.map(first_token, jobs)}
    for stock in (False, True):
        print("the stock H100" if stock else "the paper's H100: 800 TFLOP/s, 2.4 TB/s")
        print(f"  {'GPUs, split':14s}{'measured s':>11s}{'model s':>9s}{'error':>8s}{'speedup: measured':>19s}{'model':>7s}   attention, network, other (s)")
        for n in RUNS:
            p, base = rows[n, stock], rows["8, tensor", stock]["step"]
            print(f"  {n:14s}{MEASURED[n]:11.2f}{p['step']:9.2f}{p['step'] / MEASURED[n] - 1:+8.0%}{MEASURED['8, tensor'] / MEASURED[n]:19.2f}{base / p['step']:7.2f}   {p['attention']:.2f}, {p.get('network', 0):.2f}, {p['other']:.2f}")


# ---------------------------------------------------------------- striped over contiguous

SIZES = {"1B": (2048, 5504, 22, 16), "3B": (3200, 8640, 26, 32), "7B": (4096, 11008, 32, 32)}      # width, feed-forward, layers, heads: the paper's table of hyperparameters
SPEEDUPS = {"1B": {16384: 0.95, 32768: 1.07, 65536: 1.22, 131072: 1.35, 262144: 1.41}, "3B": {16384: 0.94, 32768: 1.09, 65536: 1.23, 131072: 1.36, 262144: 1.45},
            "7B": {16384: 0.94, 32768: 1.07, 65536: 1.23, 131072: 1.36, 262144: 1.43}}                 # its appendix, 8 A100s, mesh 2 x 4
TILE = 2048, 4096                                                                                      # queries by keys that its code computes or skips as one, on the A100


def tiled(layer, w):
    """Pairs computed when a tile is skipped only if the mask hides all of it."""
    from vlsr.ideas.schedule import positions
    q, k = positions(w.queries), positions(w.keys)
    return sum(len(q[i:i + TILE[0]]) * min(len(k), TILE[1] * -(-int((k <= q[i:i + TILE[0]][-1]).sum()) // TILE[1])) for i in range(0, len(q), TILE[0]))


def training(job):
    from vlsr.ideas.schedule import Attention
    from vlsr.roofline import _enlarged_memory
    size, tokens, striped = job
    d, ff, layers, heads = SIZES[size]
    folder = Path(tempfile.mkdtemp()) / "config.json"
    folder.write_text(json.dumps(dict(architectures=["LlamaForCausalLM"], model_type="llama", attention_bias=False, mlp_bias=False, hidden_act="silu", hidden_size=d, intermediate_size=ff,
                                      num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads, vocab_size=32000, max_position_embeddings=2**20, rms_norm_eps=1e-6,
                                      rope_theta=1e4, tie_word_embeddings=False, torch_dtype="bfloat16")))
    how = lambda layer, machine: ring(layer, machine, striped=striped)
    with _enlarged_memory():                    # the engine keeps every activation, the paper's runs recompute them: at 262,144 tokens the 7B step would need 1.3 TB a GPU
        p = _parts(_after(Idea("ring", step=lambda s: split(s, tensor=2, context=4, keep=False, how=how)), str(folder), {"hardware": {"extends": "nvidia_a100_sxm4_80gb"}}, phase="train", batch=1,
                          context=tokens, precision=dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")))
    layer = Attention(tokens, heads // 2, heads // 2, d // heads)
    work = [w for q in how(layer, Cluster(1, 4, link=Wire(1.0))).phases for w in q.work if w.rank == 3]
    p["tiles"] = sum(tiled(layer, w) for w in work) / sum(layer.pairs(w.queries, w.keys) for w in work)
    return job, p


def striped():
    every = "--all" in sys.argv                 # all three models and five lengths take three minutes, the 1B model's three lengths half of one
    points = {m: {s: v for s, v in SPEEDUPS[m].items() if every or s in (16384, 65536, 262144)} for m in (SIZES if every else ("1B",))}
    jobs = [(m, s, x) for m in points for s in points[m] for x in (False, True)]
    with ProcessPoolExecutor(4) as pool:
        rows = dict(pool.map(training, jobs))
    print("Striped over contiguous ring, training step, 2 GPUs of tensor by 4 of context, attention in bf16 (the paper: TensorFloat-32, which this engine's training step does not have)")
    print(f"  {'model':6s}{'tokens':>8s}{'measured':>10s}{'model':>7s}{'error':>7s}{'with its tiles':>16s}{'error':>7s}   attention's share of the contiguous step")
    for m in points:
        for s, value in points[m].items():
            a, b = rows[m, s, False], rows[m, s, True]
            whole = lambda p: p["step"] + p["attention"] * (p["tiles"] - 1)
            print(f"  {m:6s}{s:8d}{value:10.2f}{a['step'] / b['step']:7.2f}{a['step'] / b['step'] / value - 1:+7.0%}{whole(a) / whole(b):16.2f}{whole(a) / whole(b) / value - 1:+7.0%}   {a['attention'] / a['step']:.0%}")


if __name__ == "__main__":
    {"llama405b": llama405b, "splits": splits, "striped": striped}[sys.argv[1]]()
