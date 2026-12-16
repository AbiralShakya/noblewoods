"""First output of a routed serving call versus the service interval that a shared host tail lengthens."""

from pathlib import Path

import pytest
import yaml

from test_serving_invariants import model, stage

HOST = yaml.safe_load((Path(__file__).resolve().parents[1] / "examples" / "design" / "host_dispatch.yaml")
                      .read_text())["options"]["control"]
TAIL_S = 40e-9

__all__ = ["model"]


def _config(model, batch, context_policy):
    data = {"pools": {"source": {"hardware": "fabric_sram_mesh", "parallelism": {"tp": 2, "pp": 2}}},
            "stages": [stage(model, "emit", "source", "decode")],
            "schedule": {"policy": "pipeline",
                         "requests": {"decode_tokens": 3, "context_policy": context_policy}},
            "options": {"estimate_range": False, "control": HOST}}
    data["stages"][0]["workload"]["batch"] = batch
    del data["stages"][0]["workload"]["parallelism"]
    return data


def _with_host_tail(monkeypatch):
    """Hold the route for a further host tail after each real call's response completes."""
    from noblewoods import serving_routed

    evaluate = serving_routed.evaluate_routed_pipeline

    def tailed(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        raw = result["results"]
        response = raw["pipeline"].get("completion_latency_s", raw["step_time_s"])
        raw["pipeline"] = {**raw["pipeline"], "completion_latency_s": response}
        raw["step_time_s"] += TAIL_S
        return result

    monkeypatch.setattr(serving_routed, "evaluate_routed_pipeline", tailed)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("context_policy", ["final", "growing"])
def test_routed_first_output_excludes_the_host_tail_that_later_outputs_pay(model, monkeypatch, batch,
                                                                            context_policy):
    from noblewoods.design import evaluate_config

    data = _config(model, batch, context_policy)
    base = evaluate_config(data)
    _with_host_tail(monkeypatch)
    tailed = evaluate_config(data)
    before, after = base["stages"][0], tailed["stages"][0]
    # The first output waits for the first call's response only.
    assert after["first_response_seconds"] == pytest.approx(before["first_response_seconds"])
    assert after["response_tail_seconds"] - before["response_tail_seconds"] == pytest.approx(TAIL_S)
    assert tailed["latency"]["ttft_s"] == pytest.approx(base["latency"]["ttft_s"])
    assert tailed["latency"]["ttft_s"] == pytest.approx(after["first_response_seconds"])
    # Each later output, the cohort's request service and throughput wait for the host.
    assert tailed["latency"]["tpot_s"] - base["latency"]["tpot_s"] == pytest.approx(TAIL_S)
    assert after["service_seconds_per_request"] - before["service_seconds_per_request"] == pytest.approx(3 * TAIL_S)
    assert tailed["schedule"]["throughput_interval_s"] - base["schedule"]["throughput_interval_s"] == pytest.approx(
        3 * TAIL_S / tailed["stages"][0]["replicas"])


def test_routed_cohorts_screen_first_response_separately_from_interval(model, monkeypatch):
    from noblewoods.design import evaluate_config

    data = _config(model, 2, "growing")
    del data["stages"][0]["workload"]["context"]
    data["schedule"]["requests"] = {"context_policy": "growing", "mix": [
        {"prompt_tokens": 8, "output_tokens": 2}, {"prompt_tokens": 16, "output_tokens": 3}]}
    base = evaluate_config(data)
    _with_host_tail(monkeypatch)
    tailed = evaluate_config(data)
    before, after = base["latency"], tailed["latency"]
    assert len(after["service_classes"]) == 2
    for old, new in zip(before["service_classes"], after["service_classes"], strict=True):
        assert new["ttft_s"] == pytest.approx(old["ttft_s"], abs=1e-12, rel=1e-10)
        assert new["tpot_s"] - old["tpot_s"] == pytest.approx(TAIL_S)
    assert tailed["stages"][0]["latency"]["ttft_contribution_s"] == pytest.approx(after["ttft_s"])
