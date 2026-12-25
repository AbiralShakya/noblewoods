"""Regression tests for nvidia_a100_sxm4_80gb evaluation performance and numerical equivalence."""
import time
from functools import lru_cache
from pathlib import Path

import pytest

from vlsr.design import evaluate_config
from vlsr.mappers.accelforge import accelforge_available
from vlsr.ui_engine import model_path

ROOT = Path(__file__).resolve().parents[1]
QWEN = str(model_path("qwen3_8b"))
LLAMA = str(ROOT / "examples" / "models" / "Llama-3.2-1B.config.json")


def _config(hw, model, phase, batch, context, mapper=None):
    return {
        "hardware": hw,
        "workload": {"model": model, "phase": phase, "batch": batch, "context": context,
                     "parallelism": {"tp": 4},
                     # The references are for INT8 weights and products and a BF16 cache. Unstated, a design now gets the checkpoint's own format.
                     "precision": {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"},
                     # The sampler these references were captured with. GPUs now default to a serving stack's one-pass sampler (docs/GPU_SAMPLER.md).
                     **({"build": {"sampling_implementation": "streaming"}} if phase == "decode" else {})},
        "options": {"estimate_range": False, **({"mapper": mapper} if mapper else {})},
    }


# Captured on 2026-12-22. Three intended model changes moved these from the first capture; turning the first off
# (fusion patterns: [attn] only) gives the old A100 decode numbers back bit for bit.
# 1. Attention fusion on the A100 and MI300X, and the softmax reciprocal: 2464 -> 2356 kernels per rank, so A100 decode,
#    whose time is kernel launches, went 25.65 -> 26.44 tok/s, and fabric_hbm (no fusion) 11.80 -> 12.18.
# 2. Overlap of tiled transfers with the kernel they feed: A100 prefill 68.3k -> 71.9k tok/s.
# 3. The A100's NVLink latency and energy are per link crossed. The preset gave the GPU-to-GPU figure (10.38 us) and the
#    engine charged it for both links of the switch: prefill 71.9k -> 83.8k tok/s, link energy halved. Decode keeps its
#    speed (the launches in flight hide the links).
# 4. 2026-12-23: HBM carries random data and pays for its rows (vlsr/dram_published_energy.py), so the MI300X draws 158.85 -> 161.65 W at the same speed.
#    The A100's HBM energy is a published total and did not move.
# test_references_are_inside_the_datasheet checks them against NVIDIA's own limits.
REFERENCE = {
    "a100_qwen_decode": {
        "tokens_per_s": 26.441009711592763,
        "step_time_s": 0.03782003830063877,
        "power_w": 84.10074898039868,
        "tokens_per_j": 0.04063577790924603,
    },
    "a100_qwen_prefill": {
        "tokens_per_s": 89921.09188365964,
        "step_time_s": 0.0455510483046561,
        "power_w": 288.15281456985053,
        "tokens_per_j": 61.30044839801763,
    },
    "a100_llama_decode": {
        "tokens_per_s": 35.280039185924636,
        "step_time_s": 0.028344639719078347,
        "power_w": 79.59940662255745,
        "tokens_per_j": 0.055763058007345954,
    },
    # Power with random HBM data, the default since 23 December 2026; with hbm_data: zeros both give 49.18707556736778 and 49.27117861972292 W, as recorded before.
    "fabric_hbm_qwen_decode": {
        "tokens_per_s": 12.178493636199805,
        "step_time_s": 0.08211196145207672,
        "power_w": 49.30205002826489,
        "tokens_per_j": 0.061754499200428116,
    },
    # The same with the AccelForge mapper, the default where it is installed. It finds an array schedule a fifth shorter.
    "fabric_hbm_qwen_decode_accelforge": {
        "tokens_per_s": 12.438647717496353,
        "step_time_s": 0.08039459133434479,
        "power_w": 49.3896615026634,
        "tokens_per_j": 0.06296179878062934,
    },
    "amd_mi300x_qwen_decode": {
        "tokens_per_s": 203.45245160019337,
        "step_time_s": 0.0049151533546772435,
        "power_w": 161.64909676064804,
        "tokens_per_j": 0.1703106202258531,
    },
}

CASES = {
    "a100_qwen_decode": ("nvidia_a100_sxm4_80gb", QWEN, "decode", 1, 4096),
    "a100_qwen_prefill": ("nvidia_a100_sxm4_80gb", QWEN, "prefill", 1, 4096),
    "a100_llama_decode": ("nvidia_a100_sxm4_80gb", LLAMA, "decode", 1, 1024),
    # The mapper is named: the default is AccelForge where it is installed and the analytic one elsewhere, and only an array chip tells them apart.
    "fabric_hbm_qwen_decode": ("fabric_hbm", QWEN, "decode", 1, 4096, "analytic"),
    "fabric_hbm_qwen_decode_accelforge": ("fabric_hbm", QWEN, "decode", 1, 4096, "accelforge"),
    "amd_mi300x_qwen_decode": ("amd_mi300x", QWEN, "decode", 1, 4096),
}


def _loop_seconds():
    """CPU time of a fixed Python loop: what this machine, as busy as it is now, takes for a known amount of work."""
    start, table = time.process_time(), {}
    for i in range(1_000_000):
        table[i & 1023] = table.get(i & 1023, 0) + i * 0.5
    return time.process_time() - start


@lru_cache(maxsize=None)
def _run(case):
    """(result, cost) of a case's first evaluation in this process; cost is its CPU time in fixed loops."""
    before = min(_loop_seconds() for _ in range(3))
    start = time.process_time()
    result = evaluate_config(_config(*CASES[case]))
    spent = time.process_time() - start
    return result, spent / ((before + min(_loop_seconds() for _ in range(3))) / 2)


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

    @pytest.mark.parametrize("case", CASES)
    def test_reference(self, case):
        if case.endswith("_accelforge") and not accelforge_available():
            pytest.skip("pinned AccelForge is unavailable")
        _assert_exact_match(_run(case)[0], case)

    def test_references_are_inside_the_datasheet(self):
        """A100-SXM4-80GB datasheet: 400 W, 2,039 GB/s, 1,248 TOPS int8 (the presets' default format)."""
        layers = 6.95e9                                  # Qwen3-8B weights in its 36 layers, one multiply each per token
        decode, prefill = REFERENCE["a100_qwen_decode"], REFERENCE["a100_qwen_prefill"]
        assert decode["step_time_s"] > layers / 4 / 2039e9                      # each of the 4 GPUs reads its int8 weights
        assert prefill["step_time_s"] > 2 * layers * 4096 / 4 / 1248e12
        assert all(ref["power_w"] < 400 for name, ref in REFERENCE.items() if name.startswith("a100"))
        # Tokens/s x J/token is the board's power: four working GPUs and the four idle ones the HGX board installs.
        for name in ("a100_qwen_decode", "a100_qwen_prefill", "a100_llama_decode"):
            results = _run(name)[0]["results"]
            idle = results["thermal_detail"]["installed_idle"]
            board = 4 * results["power_w"] + idle["idle_rank_slots"] * idle["power_w"] / idle["idle_rank_slots"]
            assert results["tokens_per_s"] / results["tokens_per_j"] == pytest.approx(board, rel=1e-9)


class TestA100PerformanceSpeedup:
    """The A100 evaluation stays several times cheaper than before it was optimized (80-111 s then).

    Wall-clock limits (30, 35 and 20 s) failed on a busy machine: at a load of 40 on 18 cores the same work took 36-54 s.
    The cost is CPU time over that of a fixed loop run beside it, which a busy or slow machine stretches alike. Limits are
    1.5 x the cost measured on 2026-12-22 (415, 468 and 259 loops); the evaluation before the optimization was 3-4 x."""

    @pytest.mark.parametrize("case,loops", [("a100_qwen_decode", 620), ("a100_qwen_prefill", 700),
                                            ("a100_llama_decode", 390)])
    def test_cost(self, case, loops):
        cost = _run(case)[1]
        assert cost < loops, f"{case} cost {cost:.0f} loops, expected < {loops}"


class TestA100TimeByComponent:
    """Verify critical_path_seconds and energy_by_component are preserved."""

    def test_a100_decode_components(self):
        result = _run("a100_qwen_decode")[0]
        constraints = result["constraints"]
        time_components = constraints["critical_path_seconds"]
        energy_components = constraints["energy_j_per_rank"]
        assert "launch" in time_components
        assert "interconnect" in time_components
        assert "memory:hbm" in time_components
        assert "memory:hbm" in energy_components
        assert "compute:sm_tensor" in energy_components
        assert "static" in energy_components
        assert time_components["launch"] == pytest.approx(0.031759243176613286, rel=1e-12)     # the same step; the network's share fell from 8.10 to 4.79 ms

    def test_fabric_hbm_decode_components(self):
        result = _run("fabric_hbm_qwen_decode")[0]
        constraints = result["constraints"]
        time_components = constraints["critical_path_seconds"]
        assert "compute:mxu" in time_components
        assert time_components["compute:mxu"] == pytest.approx(0.07974055805955609, rel=1e-12)


class TestVerifiedTokensCacheSafety:
    """Verify the verified_tokens optimization does not break cache invalidation."""

    def test_different_hw_produces_different_tokens(self):
        """Different hardware presets must still produce different results."""
        r1, r2 = _run("a100_qwen_decode")[0], _run("fabric_hbm_qwen_decode")[0]
        assert r1["results"]["tokens_per_s"] != r2["results"]["tokens_per_s"]

    def test_repeated_evaluations_stable(self):
        """Running the same config twice must produce identical results."""
        first, again = _run("a100_qwen_decode")[0], evaluate_config(_config(*CASES["a100_qwen_decode"]))
        assert first["results"]["tokens_per_s"] == again["results"]["tokens_per_s"]
        assert first["results"]["step_time_s"] == again["results"]["step_time_s"]
