"""Kimi Linear (3 KDA layers to 1 MLA) against the same model with MLA in every layer, one sequence, on an H100: docs/studies/models.md, question 2.

    python -m vlsr.ideas.library.study_models_hybrid decode            # time per output token, 4k to 1M tokens of context, about a minute
    python -m vlsr.ideas.library.study_models_hybrid prefill           # time of one prompt, 4k, 128k and 1M tokens
    python -m vlsr.ideas.library.study_models_hybrid decode --tiled    # the same with the fused attention's loads beside its products

The two models are configs (docs/studies/models/kimi_linear_48b, kimi_mla_48b): a mixer swap is a change of model, not an edit of a step. The one edit
here is of the chip: ``TILED`` sets ``fusion.overlap.attention: tiled`` (docs/results/decode_attention_overlap.md), which the H100 preset leaves off.
Neither model fits one 80 GB H100 in bf16 (98 GB), so each is priced on the same chip with enough memory, as ``vlsr rack`` does: a cost of the model, not a machine."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from vlsr.ideas import Idea

ROOT = Path(__file__).resolve().parents[3]
MODELS = {"hybrid": ROOT / "docs/studies/models/kimi_linear_48b", "mla": ROOT / "docs/studies/models/kimi_mla_48b"}
CHIP = ROOT / "examples/systems/nvidia_h100_sxm_vllm_graph.yaml"
# Stated, so that a change of the default format does not move these numbers: both checkpoints are bf16, and KDA keeps its state in FP32 as the config says.
PRECISION = {"weights": "bf16", "activations": "bf16", "kv_cache": "bf16", "compute": "bf16", "state": "fp32"}
CONTEXTS = {"decode": (4096, 131072, 262144, 524288, 1048576), "prefill": (4096, 131072, 1048576)}
TILED = Idea("fused attention loads a later block while it computes an earlier one",
             chip=lambda c: {**c, "fusion": {**(c.get("fusion") or {}), "overlap": {**((c.get("fusion") or {}).get("overlap") or {}), "attention": "tiled"}}},
             source="docs/results/decode_attention_overlap.md; vllm-project/flash-attention hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp",
             assumes=("the H100 overlaps a fused attention kernel's loads with its products, as the A100, B200 and B300 descriptions already say",))


def chip(tiled: bool):
    import yaml
    data = yaml.safe_load(CHIP.read_text())
    data = {**data, "extends": str((CHIP.parent / data["extends"]).resolve()) if str(data.get("extends", "")).endswith(".yaml") else data.get("extends")}
    return TILED.chip(data) if tiled else data


def point(job):
    """(model, phase, context, tiled) -> the step and what bound it, from one evaluation."""
    from vlsr import export
    from vlsr.roofline import _enlarged_memory
    name, phase, context, tiled = job
    with _enlarged_memory():
        report, result = export.capture(str(MODELS[name]), chip(tiled), phase=phase, batch=1, context=context, precision=PRECISION,
                                         build={"sampling_implementation": "gumbel_max"})
    ops = result["report"]["ops"]
    attention = sum(o["time_s"] for o in ops if o["name"].split(".", 1)[-1] == "attention")
    return {"model": name, "phase": phase, "context": context, "tiled": tiled, "step_s": report["summary"]["step_time_s"], "attention_s": attention,
            "bound": report["summary"].get("time_bound_by")}


def table(phase: str, tiled: bool):
    jobs = [(m, phase, s, tiled) for s in CONTEXTS[phase] for m in MODELS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(point, jobs))
    by = {(r["model"], r["context"]): r for r in rows}
    unit, scale = ("ms", 1e3) if phase == "decode" else ("s", 1.0)
    print(f"{phase}, one sequence, H100, fused attention {'tiled' if tiled else 'in turn (the preset)'}")
    print(f"  {'context':>9s}{'MLA ' + unit:>12s}{'hybrid ' + unit:>12s}{'MLA / hybrid':>14s}   attention share: MLA, hybrid")
    for s in CONTEXTS[phase]:
        a, b = by["mla", s], by["hybrid", s]
        print(f"  {s:9d}{a['step_s'] * scale:12.4g}{b['step_s'] * scale:12.4g}{a['step_s'] / b['step_s']:14.3f}   {a['attention_s'] / a['step_s']:.0%}, {b['attention_s'] / b['step_s']:.0%}")
    return rows


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "decode"
    rows = table(phase, "--tiled" in sys.argv)
    if "--json" in sys.argv:
        print(json.dumps(rows))
