"""Regression tests for nvidia_a100_sxm4_80gb evaluation performance and numerical equivalence."""
import json
import time
from pathlib import Path

import pytest

from vlsr.design import evaluate_config
from vlsr.ui_engine import model_path

ROOT = Path(__file__).resolve().parents[1]
QWEN = str(model_path("qwen3_8b"))
LLAMA = str(ROOT / "examples" / "models" / "Llama-3.2-1B.config.json")


def _config(hw, model, phase, batch, context):
    return {
        "hardware": hw,
        "workload": {"model": model, "phase": phase, "batch": batch, "context": context,
                     "parallelism": {"tp": 4}},
        "options": {"estimate_range": False},
    }


# Reference values captured from the optimized code (verified identical to pre-optimization).
REFERENCE = {
    "a100_qwen_decode": {
        "tokens_per_s": 25.652313776845087,
        "step_time_s": 0.03898283830063876,
        "power_w": 83.95059996220644,
        "tokens_per_j": 0.03946009580140984,
    },
    "a100_qwen_prefill": {
        "tokens_per_s": 48950.16715927466,
        "step_time_s": 0.08367693590651866,
        "power_w": 262.53667810916227,
        "tokens_per_j": 35.87599591322677,
    },
    "a100_llama_decode": {
        "tokens_per_s": 34.6483061736857,
        "step_time_s": 0.02886143971907835,
        "power_w": 79.59072959204119,
        "tokens_per_j": 0.054767555547855215,
    },
    "fabric_hbm_qwen_decode": {
        "tokens_per_s": 11.796455254489231,
        "step_time_s": 0.08477122817207672,
        "power_w": 49.10624604099484,
        "tokens_per_j": 0.0600557780605003,
    },
    "amd_mi300x_qwen_decode": {
        "tokens_per_s": 203.31421905639112,
        "step_time_s": 0.004918495148254439,
        "power_w": 158.85688055370383,
        "tokens_per_j": 0.17180115827663636,
    },
}


def _assert_exact_match(result, ref_key):
    ref = REFERENCE[ref_key]
    res = result["results"]
    for key in ("tokens_per_s", "step_time_s", "power_w"):
        assert res[key] == pytest.approx(ref[key], rel=1e-12), f"{ref_key}.{key}: {res[key]} != {ref[key]}"
    if res.get("tokens_per_j") is not None:
        assert res["tokens_per_j"] == pytest.approx(ref["tokens_per_j"], rel=1e-12), \
            f"{ref_key}.tokens_per_j: {res['tokens_per_j']} != {ref['tokens_per_j']}"


class TestA100NumericalEquivalence:
    """Verify optimized code produces identical numerical results."""

    def test_a100_qwen_decode(self):
        result = evaluate_config(_config("nvidia_a100_sxm4_80gb", QWEN, "decode", 1, 4096))
        _assert_exact_match(result, "a100_qwen_decode")

    def test_a100_qwen_prefill(self):
        result = evaluate_config(_config("nvidia_a100_sxm4_80gb", QWEN, "prefill", 1, 4096))
        _assert_exact_match(result, "a100_qwen_prefill")

    def test_a100_llama_decode(self):
        result = evaluate_config(_config("nvidia_a100_sxm4_80gb", LLAMA, "decode", 1, 1024))
        _assert_exact_match(result, "a100_llama_decode")

    def test_fabric_hbm_qwen_decode(self):
        result = evaluate_config(_config("fabric_hbm", QWEN, "decode", 1, 4096))
        _assert_exact_match(result, "fabric_hbm_qwen_decode")

    def test_amd_mi300x_qwen_decode(self):
        result = evaluate_config(_config("amd_mi300x", QWEN, "decode", 1, 4096))
        _assert_exact_match(result, "amd_mi300x_qwen_decode")


class TestA100PerformanceSpeedup:
    """Verify the A100 evaluation meets performance targets."""

    def test_a100_decode_under_30s(self):
        """A100 qwen3_8b decode B=1 ctx=4096 must complete in under 30s (was 80-111s)."""
        t0 = time.perf_counter()
        result = evaluate_config(_config("nvidia_a100_sxm4_80gb", QWEN, "decode", 1, 4096))
        elapsed = time.perf_counter() - t0
        assert elapsed < 30.0, f"A100 decode took {elapsed:.1f}s, expected < 30s"
        _assert_exact_match(result, "a100_qwen_decode")

    def test_a100_prefill_under_35s(self):
        """A100 qwen3_8b prefill B=1 ctx=4096 must complete in under 35s (was ~110s)."""
        t0 = time.perf_counter()
        result = evaluate_config(_config("nvidia_a100_sxm4_80gb", QWEN, "prefill", 1, 4096))
        elapsed = time.perf_counter() - t0
        assert elapsed < 35.0, f"A100 prefill took {elapsed:.1f}s, expected < 35s"
        _assert_exact_match(result, "a100_qwen_prefill")

    def test_a100_llama_decode_under_20s(self):
        """A100 llama3_2_1b decode B=1 ctx=1024 must complete in under 20s (was ~80s)."""
        t0 = time.perf_counter()
        result = evaluate_config(_config("nvidia_a100_sxm4_80gb", LLAMA, "decode", 1, 1024))
        elapsed = time.perf_counter() - t0
        assert elapsed < 20.0, f"A100 llama decode took {elapsed:.1f}s, expected < 20s"
        _assert_exact_match(result, "a100_llama_decode")


class TestA100TimeByComponent:
    """Verify critical_path_seconds and energy_by_component are preserved."""

    def test_a100_decode_components(self):
        result = evaluate_config(_config("nvidia_a100_sxm4_80gb", QWEN, "decode", 1, 4096))
        constraints = result["constraints"]
        time_components = constraints["critical_path_seconds"]
        energy_components = constraints["energy_j_per_rank"]
        assert "launch" in time_components
        assert "interconnect" in time_components
        assert "memory:hbm" in time_components
        assert "memory:hbm" in energy_components
        assert "compute:sm_tensor" in energy_components
        assert "static" in energy_components
        assert time_components["launch"] == pytest.approx(0.021508904662665803, rel=1e-12)

    def test_fabric_hbm_decode_components(self):
        result = evaluate_config(_config("fabric_hbm", QWEN, "decode", 1, 4096))
        constraints = result["constraints"]
        time_components = constraints["critical_path_seconds"]
        assert "compute:mxu" in time_components
        assert time_components["compute:mxu"] == pytest.approx(0.06881841154590944, rel=1e-12)


class TestVerifiedTokensCacheSafety:
    """Verify the verified_tokens optimization does not break cache invalidation."""

    def test_different_hw_produces_different_tokens(self):
        """Different hardware presets must still produce different results."""
        r1 = evaluate_config(_config("nvidia_a100_sxm4_80gb", QWEN, "decode", 1, 4096))
        r2 = evaluate_config(_config("fabric_hbm", QWEN, "decode", 1, 4096))
        assert r1["results"]["tokens_per_s"] != r2["results"]["tokens_per_s"]
        _assert_exact_match(r1, "a100_qwen_decode")
        _assert_exact_match(r2, "fabric_hbm_qwen_decode")

    def test_repeated_evaluations_stable(self):
        """Running the same config twice must produce identical results."""
        r1 = evaluate_config(_config("nvidia_a100_sxm4_80gb", QWEN, "decode", 1, 4096))
        r2 = evaluate_config(_config("nvidia_a100_sxm4_80gb", QWEN, "decode", 1, 4096))
        assert r1["results"]["tokens_per_s"] == r2["results"]["tokens_per_s"]
        assert r1["results"]["step_time_s"] == r2["results"]["step_time_s"]
