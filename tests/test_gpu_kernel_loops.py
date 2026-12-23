"""Floors from two GPU kernels' own loops (vlsr/gpu_kernel_loops.py, docs/results/gpu_training_kernels.md)."""
import csv
import json
import math
import re
from pathlib import Path

import pytest
import yaml

from vlsr.gpu_kernel_loops import attention_makespan, attention_specs, check, gemm_cycles, last_finish, optimizer_launches, ATTENTION_FIELDS

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ROOT / "examples/systems"


def test_one_block_a_column_and_the_last_sm_sets_the_time():
    assert attention_makespan(1, 256, 64, 128, 10, 1, sms=2, causal=False) == 41          # two columns of four rows, side by side
    assert attention_makespan(1, 256, 64, 128, 10, 1, sms=1, causal=True) == 4 * 10 + 1 + 2 * 10 + 1
    assert attention_makespan(3, 128, 64, 128, 10, 1, sms=2, causal=False) == 42          # the third block waits for an SM


def test_a_product_takes_whole_waves_of_the_largest_tile_that_gives_160():
    big, half = 256 * 128, 128 * 64                                                         # K = 1,024: a tile's area in cycles
    assert gemm_cycles(1, 4096, 1024, 1024, 0, 108) == 3 * 128 * 128                        # 128 of the largest are too few; 256 at 128 x 128, 3 waves
    assert gemm_cycles(1, 4096, 1024, 1024, 3000, 108) == 3 * (128 * 128 + 3000)            # the wave's cost does not change the tile
    assert gemm_cycles(1, 2048, 576, 1024, 0, 108) == 2 * half                              # 128 x 64 gives 144, 64 x 128 gives 160
    assert gemm_cycles(1, 128, 128, 1024, 0, 108) == 64 * 64                                # never 160: the smallest
    assert gemm_cycles(2, 8192, 1024, 1024, 0, 108) == math.ceil(2 * 256 / 108) * big       # both products share the waves
    work = 32768 * 12288 * 12288 / 1024 / 108
    assert work < gemm_cycles(1, 32768, 12288, 12288, 0, 108) < 1.01 * work                 # a large product rounds little


def test_the_engine_gives_the_blind_runs_second_prediction(monkeypatch):
    """Registered before the run (validation/a100_train_blind2/predict_rule_b), adopted after it: the same number, to the digit."""
    folder = ROOT / "validation/a100_train_blind2"
    if not folder.exists():
        pytest.skip("the validation folder is private")
    for phase in ("train_fwd", "train_bwd"):
        said = json.loads((folder / f"predict_rule_b/smollm2_360m_{phase}_b1_c1024.json").read_text())["ops"]
        now = {o["name"]: o["time_s"] for o in ops_of(monkeypatch, str(folder / "smollm2_360m"), phase, 1, 1024)}
        assert now == pytest.approx({o["name"]: o["time_s"] for o in said}, rel=1e-9)


def test_a_spec_with_a_missing_field_is_refused():
    with pytest.raises(ValueError, match="give exactly"):
        check("attention_loops", {"block_m": 64}, ATTENTION_FIELDS)


def test_forward_rows_grow_under_a_mask_and_blocks_share_an_sm():
    assert attention_makespan(1, 256, 64, 128, 10, 1, sms=1, causal=True, forward=True, causal_block_cycles=5) == (1 + 1 + 2 + 2) * 10 + 4 * 6
    assert attention_makespan(1, 256, 64, 128, 10, 1, sms=1, causal=False, forward=True, causal_block_cycles=5) == 4 * 21
    assert last_finish([10, 10], 1, per_sm=2) == 20                 # two at half speed each
    assert last_finish([10, 30], 1, per_sm=2) == 40                 # the longer one has the SM to itself after 20
    assert last_finish([10, 30, 10], 1, per_sm=2) == 50 and last_finish([10] * 3, 3, per_sm=2) == 10
    assert last_finish([4, 9, 2], 2, per_sm=1) == 9


def test_the_optimizer_packs_tensors_into_launches():
    assert optimizer_launches([10] * 5, 100, tensors=2, chunks=50) == [1, 0, 1, 0, 1]
    assert optimizer_launches([1000, 1000], 100, tensors=9, chunks=15) == [1, 1]                 # the second tensor is split over two launches
    assert optimizer_launches([4000], 100, tensors=9, chunks=15) == [3]
    assert sum(optimizer_launches([151936 * 1024, 1], 65536, 252, 2240)) == 2


def test_one_entry_a_head_width_and_direction():
    entry = {"pass": "forward", "head_dim": 64, "block_m": 1, "block_n": 1, "blocks_per_sm": 1, "loop_cycles": 1, "block_cycles": 0,
             "causal_block_cycles": 0, "sms": 1, "source": "x"}
    assert list(attention_specs([entry, entry | {"pass": "backward"}])) == [("forward", 64), ("backward", 64)]
    for bad in ([entry, entry], [entry | {"pass": "both"}], [entry | {"loop_cycles": 0}]):
        with pytest.raises(ValueError):
            attention_specs(bad)


def test_the_published_causal_curves_and_held_out_sweep_rows_are_reproduced():
    path = ROOT / "validation/gpu_model/kernel_loops.json"
    if not path.exists():
        pytest.skip("the validation folder is private")
    c = json.loads(path.read_text())
    curves = {k: v["error_pct"]["causal"] for k, v in c["flash_attention_2"].items()}
    assert max(map(abs, curves["backward_128"])) < 3.5 and max(map(abs, curves["backward_64"])) < 3.5
    assert max(map(abs, curves["forward_64"][1::2])) < 1.2 and max(map(abs, curves["forward_128"][1::2])) < 6.5
    train, serve = (yaml.safe_load((SYSTEMS / "calibrated/a100_train_kernels.yaml").read_text()) for _ in range(2))
    specs = attention_specs(train["meta"]["attention_loops"])
    assert len(specs) == 4
    for (way, d), spec in specs.items():
        assert all(spec[k] == c["flash_attention_2"][f"{way}_{d}"][k] for k in ("loop_cycles", "block_cycles", "causal_block_cycles"))
    for f in (train, serve):
        assert (f["meta"]["gemm_tiles"]["wave_cycles"], f["compute"][0]["efficiency"]["matmul"]) == (3000, 0.96)
    # LLMCompass's two published sweeps; 24 us of host launch fitted with them (matmul_tile_rules.py). Rows 1, 3, .. of each were held out.
    rows = [r for r in csv.reader((ROOT / "validation/gpu_model/published/llmcompass_matmul_A100.csv").open()) if r]
    errors = []
    for m, n, k, ms, *_ in rows[:10][1::2] + rows[10:][1::2]:
        m, n, k = int(m), int(n), int(k)
        s = max(gemm_cycles(1, m, n, k, 3000, 108) / 0.96 / 1.41e9, 2 * (n * k + m * k + m * n) / 1.748e12) + 24e-6
        errors.append(abs(s / (float(ms.strip()[:-2]) * 1e-3) - 1))
    assert max(errors) < 0.06 and sorted(errors)[5] < 0.03
    source = re.sub(r'""".*?"""', "", (ROOT / "validation/gpu_model/kernel_loops.py").read_text(), flags=re.S)
    assert "results" not in source                                     # calibration opens no run of ours


def ops_of(monkeypatch, model, phase, batch, length):
    import vlsr.asserted
    from vlsr.design import evaluate_config
    monkeypatch.setattr(vlsr.asserted, "sensitivities", lambda *a, **k: {})
    return evaluate_config({"hardware": str(SYSTEMS / "calibrated/a100_train_kernels.yaml"), "workload": {
        "model": str(ROOT / "tests/fixtures/hf_configs" / model), "phase": phase, "batch": batch, "context": length, "optimizer": "adamw",
        "precision": {"weights": "bf16", "compute": "bf16", "optimizer": "fp32"}, "build": {"hybrid_training": True}},
        "options": {"exclude_terms": ["launch"]}}, detail="operation_times")["report"]["ops"]


@pytest.mark.parametrize("model, heads, width, layers", [("qwen3_0p6b", 16, 128, 28), ("smollm2_135m", 9, 64, 30)])
@pytest.mark.parametrize("way", ["forward", "backward"])
@pytest.mark.parametrize("batch, length", [(1, 1024), (4, 2048), (1, 8192)])
def test_the_engine_charges_an_attention_kernel_its_loop(monkeypatch, model, heads, width, layers, way, batch, length):
    train = yaml.safe_load((SYSTEMS / "calibrated/a100_train_kernels.yaml").read_text())
    c = attention_specs(train["meta"]["attention_loops"])[way, width]
    kernels = [o for o in ops_of(monkeypatch, model, {"forward": "train_fwd", "backward": "train_bwd"}[way], batch, length)
               if o["name"].endswith((".attention", ".attention.bwd"))]
    cycles = attention_makespan(heads * batch, length, c["block_m"], c["block_n"], c["loop_cycles"], c["block_cycles"], 108, True,
                                way == "forward", c["blocks_per_sm"], c["causal_block_cycles"])
    assert len(kernels) == layers
    for o in kernels:       # never more than the loop: the softmax is inside the published speed
        assert o["time_s"] == pytest.approx(cycles / 1.41e9 + 2.84e-6, rel=5e-3)


@pytest.mark.parametrize("model, launches", [("qwen3_0p6b", 5), ("smollm2_135m", 1)])
def test_adamw_pays_for_its_launches_not_for_its_tensors(monkeypatch, model, launches):
    ops = ops_of(monkeypatch, model, "optimizer", 1, 1024)
    assert len(ops) > 200
    assert sum(o["terms_s"].get("kernel_fixed", 0.0) for o in ops) == pytest.approx(launches * 2.84e-6)
