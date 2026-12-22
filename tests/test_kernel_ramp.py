"""Per-kernel ramp (ComputeUnit.kernel_ramp_us): every launched kernel adds the ramp to its modelled time.

Hand derivation: with the ramp asserted at 2.84 us on every A100 unit and launch excluded (CUDA-graph replay), a
step of K launched kernels that run one after another is longer by exactly K x 2.84 us than the same step with
the term excluded (docs/predictions/a100_graph_small_kernels.md). The preset's per-step framework kernels (meta
framework_kernels: 79 x 3.523 us, docs/predictions/framework_and_recurrent_fusion.md) are part of the same
kernel_fixed term and are counted in kernels_per_step, so the step grows by (K - 79) x 2.84 + 79 x 3.523 us."""
from pathlib import Path

import pytest

from vlsr.design import evaluate_config

ROOT = Path(__file__).resolve().parents[1]
HW = str(ROOT / "examples" / "systems" / "nvidia_a100_sxm4_80gb_vllm_graph.yaml")
MODEL = str(ROOT / "examples" / "design" / "causal_attention.json")


def _run(excluded):
    design = {"hardware": HW, "workload": {"model": MODEL}, "options": {"exclude_terms": excluded}}
    return evaluate_config(design)["results"]


def test_ramp_adds_per_launched_kernel():
    with_ramp = _run(["launch"])
    without = _run(["launch", "kernel_fixed"])
    kernels = with_ramp["kernels_per_step"]
    assert kernels >= 1
    framework = 79
    assert kernels >= 1 + framework
    assert with_ramp["step_time_s"] - without["step_time_s"] == pytest.approx(
        (kernels - framework) * 2.84e-6 + framework * 3.523e-6, rel=1e-6)
