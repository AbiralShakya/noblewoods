"""What Muon costs over AdamW when each of 8 data-parallel GPUs updates whole matrices: docs/studies/models.md, question 3.

    python -m vlsr.ideas.library.study_models_optimizer          # Qwen3-30B-A3B, 8 B300-class GPUs, about a minute

A GPU's step is ``micro`` micro-batches of forward and backward, then one optimizer step over its share of the parameters. The engine's training step is one
micro-batch with its optimizer (``hooks.training.passes``), so the step is put together from those passes. ``LAYERWISE`` is ``vlsr.training_step.shard_optimizer``:
Muon takes whole parameters, largest first, each to the least loaded GPU, as Megatron's layer-wise distributed optimizer assigns whole layers; AdamW takes an
eighth of every tensor. Either way the new weights are all-gathered after the update, the same bytes for both. Left out, and the same for both optimizers:
the experts' all-to-all, the gradients' reduce-scatter, and any overlap of those with the passes."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from vlsr.ideas import Idea
from vlsr.training_step import shard_optimizer

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "docs/studies/models/qwen3_30b_a3b"
CHIP = ROOT / "examples/systems/nvidia_b300_sxm6_pytorch_train.yaml"
PRECISION = {"weights": "bf16", "activations": "bf16", "kv_cache": "bf16", "compute": "bf16"}      # the checkpoint's, stated


def layerwise(ranks: int) -> Idea:
    return Idea(f"optimizer over {ranks} data-parallel GPUs", step=lambda s: shard_optimizer(s, ranks),
                chip=lambda c: {**c, "system": {**(c.get("system") or {}), "chips": ranks}},
                source="ZeRO stage 1 (arXiv:1910.02054); Megatron Core layer_wise_optimizer.py for whole matrices",
                assumes=("the chip file's own NVLink describes the 8 GPUs of one board",))


def passes(job):
    """(optimizer, sequences a micro-batch, tokens, ranks) -> the seconds of forward, backward and optimizer on the busiest GPU."""
    from vlsr.ideas import compare
    from vlsr.roofline import _enlarged_memory
    optimizer, batch, tokens, ranks = job
    with _enlarged_memory():                      # all 30.5 B parameters with their state do not fit one GPU before the split
        found = compare(layerwise(ranks), str(MODEL), str(CHIP), phase="train", batch=batch, context=tokens, optimizer=optimizer, precision=PRECISION)
    return job, {k: v["time_s"] for k, v in found.after.report["hooks"]["training"]["passes"].items()}


def step(optimizer: str, *, batch: int = 8, micro: int = 8, tokens: int = 4096, ranks: int = 8):
    """Seconds of one GPU's step: ``micro`` micro-batches of ``batch`` sequences, then the optimizer."""
    _, p = passes((optimizer, batch, tokens, ranks))
    return micro * (p["train_fwd"] + p["train_bwd"]) + p["optimizer"], p


if __name__ == "__main__":
    micro = 8                                     # global batch 512, micro-batch 8, 8 GPUs: Megatron-Bridge 26.02, Qwen3_30B_a3B on DGX-GB300
    with ProcessPoolExecutor(2) as pool:
        rows = dict(pool.map(passes, [(o, 8, 4096, 8) for o in ("adamw", "muon")]))
    for (o, *_), p in rows.items():
        print(f"{o:6s} forward {p['train_fwd']:.4f} s, backward {p['train_bwd']:.4f} s a micro-batch; optimizer {p['optimizer']:.4f} s; step {micro * (p['train_fwd'] + p['train_bwd']) + p['optimizer']:.3f} s")
    a, m = (micro * (p["train_fwd"] + p["train_bwd"]) + p["optimizer"] for p in rows.values())
    print(f"Muon's step is {m / a - 1:+.2%} of AdamW's; on a step of S seconds, {(m - a):.4f} / S")
    sys.exit(0)
