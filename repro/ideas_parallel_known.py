"""Splits priced by the engine against published runs whose answers were known beforehand: not blind.

    python repro/ideas_parallel_known.py llama405b       # time to first token of 128,000 tokens on 8, 16 and 32 H100s, arXiv:2411.01783
    python repro/ideas_parallel_known.py striped         # striped over contiguous ring, training on 8 A100s, arXiv:2311.09431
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


if __name__ == "__main__":
    {"llama405b": llama405b}[sys.argv[1]]()
