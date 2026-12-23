"""Memory service a vendor does not publish: priced from the memory's organization, only after a refusal."""
import json
from pathlib import Path

import pytest

from vlsr import api, lookup_bound, roofline
from vlsr.design import evaluate_config
from vlsr.run import load_hw

MODELS = Path(__file__).resolve().parents[1] / "data" / "models"
SMALL = str(MODELS / "smollm2_135m" / "config.json")
GPU = {"sampling_implementation": "gumbel_max"}


def point(chip, model=SMALL, **workload):
    return {"hardware": {"extends": chip}, "options": {"mapper": "analytic"},
            "workload": {"model": model, "phase": "decode", "batch": 2, "context": 256, "build": GPU, **workload}}


def results(chip, **workload):
    return evaluate_config(point(chip, **workload), detail="operation_times")["results"]


@pytest.mark.parametrize("technology, page_ns", [("hbm2", 31 * 4 * .833 + (17 + 6 + 17) * .833),
                                                 ("hbm2e", 31 * 5 * .624 + (23 + 8 + 23) * .624),
                                                 ("hbm3", 31 * 4 * .625 + (31 + 9 + 26) * .625)])
def test_a_page_costs_one_whole_row_cycle(technology, page_ns):
    page = lookup_bound.dram(technology)
    assert page["page_bytes"] == 1024
    assert page["page_ns"] == pytest.approx(page_ns)
    assert page["slow"] < page["fast"] < 1


@pytest.mark.parametrize("chip", ["google_tpu_v4", "google_tpu_v5p", "google_tpu_v6e", "aws_trainium2"])
def test_chips_that_refused_every_model_answer_with_a_range(chip):
    found = results(chip)
    slow, fast = found["bounded_inputs"]["tokens_per_s"]
    assert found["feasible"] and slow == found["tokens_per_s"] and slow <= fast
    paths = {row["path"] for row in found["bounded_inputs"]["inputs"]}
    assert any(path.startswith("memory.hbm.") for path in paths)
    assert all(row["low"] <= row["value"] and row["source"] for row in found["bounded_inputs"]["inputs"])
    assert any("is the slow end" in text for text in found["warnings"])


def test_h100_runs_the_one_row_size_it_refused(tmp_path):
    config = json.loads(Path(SMALL).read_text())
    config.update(hidden_size=1024, num_attention_heads=16, num_key_value_heads=4)      # 2,048 bytes a row in bf16
    model = tmp_path / "config.json"
    model.write_text(json.dumps(config))
    bf16 = dict.fromkeys(("weights", "activations", "compute"), "bf16")
    found = results("nvidia_h100_sxm", model=str(model), precision=bf16)
    assert found["feasible"]
    assert [row["path"] for row in found["bounded_inputs"]["inputs"]] == ["memory.hbm.indexed_consumer_intake"]


def test_a_value_stated_for_one_row_size_serves_the_others():
    found = results("google_tpu_v5e")                       # 576-byte rows; the preset measured 2,048
    row, = found["bounded_inputs"]["inputs"]
    assert found["feasible"] and row["path"] == "memory.hbm.random_access_efficiency" and row["value"] == 0.178


def test_the_lookup_is_a_sliver_of_the_step():
    report = evaluate_config(point("google_tpu_v5p", model=str(MODELS / "llama3_2_1b" / "config.json"), batch=16,
                                   context=4096), detail="operation_times")
    embed = next(op for op in report["report"]["ops"] if op["name"] == "embed")
    assert embed["time_s"] < 1e-3 * report["results"]["step_time_s"]


def test_a_point_that_ran_never_reaches_the_bound(monkeypatch):
    def unreachable(*_):
        raise AssertionError("the bound was used")
    monkeypatch.setattr(lookup_bound, "_dram", unreachable)
    found = results("nvidia_h100_sxm")
    assert "bounded_inputs" not in found
    hw = load_hw("google_tpu_v5p")
    assert lookup_bound.fill(hw) is hw and hw.memory[1].access_granularity_bytes is None


def test_stated_values_are_kept():
    with lookup_bound.bounding() as rows:
        hbm = next(m for m in load_hw("google_tpu_v4").memory if m.name == "hbm")
    assert (hbm.access_granularity_bytes, hbm.indexed_read_issue_ns) == (512, pytest.approx(3.413333333))
    assert not any(path.startswith("memory.hbm.") and "granularity" in path for path in rows)


@pytest.mark.parametrize("chip", ["google_tpu_v4", "aws_trainium2"])
@pytest.mark.parametrize("width", [576, 4096])
def test_every_way_in_gives_an_answer(chip, width, tmp_path):
    """Rows of 8,192 bytes stream, so the first thing missing is the scratchpad's rate, refused in other words."""
    from vlsr.run import make_scenario, run
    from vlsr.ui_engine import run_point

    config = json.loads((MODELS / "llama3_1_8b" / "config.json").read_text())
    config.update(num_hidden_layers=1, hidden_size=width, num_attention_heads=width // 64, num_key_value_heads=width // 64,
                  head_dim=64, intermediate_size=2 * width)
    model = tmp_path / "config.json"
    model.write_text(json.dumps(config))
    report, = run(chip, str(model), [make_scenario("decode", 2, 256)], options={"mapper": "analytic"}, build=GPU)["_reports"]
    assert report.feasible and any("is the slow end" in text for text in report.warnings)
    card = api.run(str(model), chip, batch=2, context=256, build=GPU)
    assert card.feasible, card.infeasible
    shown = run_point(point(chip, model=str(model)), "fast", str(tmp_path))
    assert shown["feasible"], shown
    assert roofline.roofline_report(str(model), chip, batch=2, context=256, build=GPU)["summary"]["tokens_per_s"] > 0


def test_roofline_gives_the_reason_of_a_partial_answer(monkeypatch):
    import vlsr.design as design
    partial = {"kind": "partial", "results": {"feasible": None, "memory_completion": {
        "missing": ["memory.hbm.random_access_efficiency"]}}}
    monkeypatch.setattr(design, "evaluate_config", lambda *a, **k: partial)
    with pytest.raises(ValueError, match="random_access_efficiency") as refused:
        roofline.roofline_report(SMALL, "google_tpu_v5p", batch=2, context=256)
    assert "operation_times" not in str(refused.value)


def test_python_call_and_card():
    card = api.run(SMALL, "google_tpu_v5p", batch=2, context=256, build=GPU)
    assert card.feasible and card.tokens_per_s > 0
