"""The attention tile schedule (hardware meta attention_schedule): hand cases, its files, and that it is off unless stated."""
from pathlib import Path

import pytest
import yaml

from vlsr import gpu_attention_schedule as schedule

ROOT = Path(__file__).resolve().parents[1]
FILES = {g: ROOT / f"examples/systems/calibrated/{g}_flash_attention.yaml" for g in ("a100", "h100", "b200")}


def spec(gpu):
    return yaml.safe_load(FILES[gpu].read_text())["meta"]["attention_schedule"]


def steady(s, k):
    return schedule._steady(schedule._freeze(s, k, False))


def test_registers_make_tensor_cores_and_exponentials_take_turns():
    s = {**spec("h100"), "tensor_efficiency": 1.0}
    k = schedule.kernel(s, "forward", 128, False)
    cycles, busy = steady(s, k)
    # 128 rows, so two warpgroup turns: each two products of 64 x 176 x 128 at 2,048 a clock, and 64 x 176 exponentials at 16 a clock
    assert cycles == pytest.approx(2 * (1408 + 704)) and dict(busy)["tensor"] == pytest.approx(2 * 1408) and dict(busy)["exponential"] == pytest.approx(2 * 704)


def test_tensor_memory_overlaps_them_up_to_the_loop():
    s = {**spec("b200"), "tensor_efficiency": 1.0}
    k = {**schedule.kernel(s, "forward", 128, False), "emulated_exponentials": 0.0}
    cycles, busy = steady(s, k)
    busy = dict(busy)
    assert busy["tensor"] == pytest.approx(1024) and busy["exponential"] == pytest.approx(1024) and busy["smem"] == pytest.approx(768)      # FlashAttention-4, Table 1
    chain = 2 * 512 + 64 + 128 + 1024 + 96              # Q K^T, load, maximum, exponentials, sum and store, P V: one tile's loop
    assert max(1024, chain / 2) <= cycles < 1024 + 1024


def test_backward_holds_the_papers_table_three():
    s = {**spec("b200"), "tensor_efficiency": 1.0}
    cycles, busy = steady(s, schedule.kernel(s, "backward", 128, False))
    busy = dict(busy)
    assert (busy["tensor"], busy["smem"], busy["exponential"]) == (pytest.approx(2560), pytest.approx(2688), pytest.approx(1024)) and cycles == pytest.approx(2688)


def test_fp8_halves_only_the_tensor_cores():
    s = spec("h100")
    k = schedule.kernel(s, "forward", 256, False)
    a, b = (dict(schedule._steady(schedule._freeze(s, k, fp8))[1]) for fp8 in (False, True))
    assert b["tensor"] == pytest.approx(a["tensor"] / 2) and b["exponential"] == a["exponential"]


@pytest.mark.parametrize("change", [{"accumulator": "cache"}, {"order": "random"}, {"sms": 0}, {"tensor_efficiency": 1.2}, {"extra": 1}])
def test_a_bad_declaration_is_refused(change):
    with pytest.raises(ValueError, match="attention_schedule"):
        schedule.check({**spec("h100"), **change})


def test_the_files_are_valid_and_share_the_one_fitted_constant():
    rows = {g: spec(g) for g in FILES}
    for s in rows.values():
        schedule.check(s)
    assert len({s["row_cycles"] for s in rows.values()}) == 1


def test_no_preset_states_it():
    for path in (ROOT / "vlsr/presets").rglob("*.yaml"):
        assert "attention_schedule" not in path.read_text(), path


def run(tmp_path, hw):
    import json
    from vlsr.run import make_scenario, run as go
    base = json.loads((ROOT / "data/models/llama3_2_1b/config.json").read_text())
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**base, "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 128, "num_hidden_layers": 1}))
    formats = dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")
    out = go(str(hw), str(path), [make_scenario("prefill", 1, 16384, formats)], options={"launch_mode": "graph", "exclude_terms": ["launch"], "mapper": "analytic"},
             build={"sampling_implementation": "gumbel_max"})["results"][0]
    return next(k for k in out["report"]["ops"] if k["name"].startswith("L0.attention"))


def test_the_engine_uses_it_only_when_stated(tmp_path):
    s = spec("a100")
    k = run(tmp_path, FILES["a100"])
    cycles = schedule.attention_cycles(s, schedule.kernel(s, "forward", 128, True), 16, 16384, True)["cycles"]
    assert k["time_s"] == pytest.approx(cycles / 1.41e9) and k["bound_by"] == "attention_schedule"
    assert "attention_schedule" not in run(tmp_path, "nvidia_a100_sxm4_80gb")["terms_s"]
