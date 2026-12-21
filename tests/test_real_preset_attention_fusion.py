"""Real presets that cite a FlashAttention-style kernel fuse the model builder's attention groups.

The HF builder names each layer's QK -> softmax -> PV group ``L<i>.attention`` (fusion kind ``attention``).
The real presets declared only ``fusion.patterns: [attn]``, which no built model uses, so every model ran
attention unfused: the B x heads x S x S score matrix was written to and read back from HBM, and prefill
time grew with S^2 bytes of HBM traffic (QA report, B200 prefill: 6.7 ms at 2K -> 265.7 ms at 16K). The fused
kernel keeps the scores in the per-SM scratch level; its QK and PV FLOPs are the same ops as unfused.
"""
from dataclasses import replace
from pathlib import Path

import pytest

from vlsr.evaluate import classify_transients, fused_groups
from vlsr.ir import Scenario
from vlsr.presets import resolve_hardware_path
from vlsr.spec import load_hardware
from workloads.builders import build_workload
from workloads.hf import load_config

QWEN3_8B = Path(__file__).resolve().parent / "fixtures" / "hf_configs" / "qwen3_8b"

FLASH_ATTENTION_PRESETS = (
    "nvidia_a100_sxm4_80gb", "nvidia_b200", "amd_mi300x", "intel_gaudi3", "aws_trainium2",
    "google_tpu_v4", "google_tpu_v5p", "google_tpu_v6e", "tenstorrent_blackhole_p150", "tenstorrent_wormhole_n150",
)


@pytest.fixture(scope="module")
def prefill():
    return build_workload(load_config(str(QWEN3_8B)), Scenario(phase="prefill", batch=1, seq_len=2048))


def _score_accesses(wl):
    return [(i, j) for i, op in enumerate(wl.ops) for j, a in enumerate(op.accesses)
            if a.tensor.name.startswith("buf.attn_scores")]


def test_builder_names_attention_groups_with_kind_attention(prefill):
    kinds = {op.fusion_kind for op in prefill.ops if op.name.endswith((".qk", ".softmax", ".pv"))}
    assert kinds == {"attention"}


@pytest.mark.parametrize("preset", FLASH_ATTENTION_PRESETS)
def test_real_preset_fuses_builder_attention_and_keeps_scores_on_chip(preset, prefill):
    hw = load_hardware(resolve_hardware_path(preset))
    assert "attention" in hw.fusion.patterns
    # Every fused pattern must state its overlap (evaluate refuses the kernel otherwise); keep it equal to attn's.
    assert hw.fusion.overlap.get("attention") == hw.fusion.overlap.get("attn")
    groups = fused_groups(hw, prefill)
    layers = {op.layer for op in prefill.ops if op.name.endswith(".qk")}
    attention = [g for g in groups if g.endswith(".attention")]
    assert len(attention) == len(layers)
    internal = classify_transients(prefill, groups)
    scores = _score_accesses(prefill)
    assert scores and all(internal[ij] for ij in scores), "S x S scores must stay inside the fused kernel"


def test_unfused_pattern_still_materializes_scores(prefill):
    """Control: [none] keeps the materialized (eager) path, so S x S scores round-trip to their home level."""
    hw = load_hardware(resolve_hardware_path("nvidia_b200"))
    hw = replace(hw, fusion=replace(hw.fusion, patterns=("none",)))
    groups = fused_groups(hw, prefill)
    internal = classify_transients(prefill, groups)
    assert not groups and not any(internal[ij] for ij in _score_accesses(prefill))
