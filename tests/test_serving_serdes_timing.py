"""Charged timing of a derived interposer SerDes serving leg."""

import json
from copy import deepcopy

import pytest

from noblewoods import serving_serdes
from noblewoods.design import evaluate_config
from test_serving_pipeline_simulation import _paired_pipeline_modules, _placed_pipeline

pytestmark = pytest.mark.usefixtures("board_test_transport", "isolated_transport_timing")

KEY = "links.state.phy_protocol_completion.word_periods"


def _graph(tmp_path, clocking="forwarded"):
    cfg = _placed_pipeline(tmp_path)
    cfg["options"] = {"estimate_range": False}
    cfg["pools"] = {"prompt": _paired_pipeline_modules(0, False),
                    "generation": _paired_pipeline_modules(24, True)}
    decode, = cfg["stages"]
    cfg["stages"].insert(0, {"name": "prepare", "pool": "prompt",
                             "workload": {**deepcopy(decode["workload"]), "phase": "prefill"}})
    cfg["links"] = {"state": {"lanes": 16, "derive": {
        "kind": "serdes", "medium": "interposer", "pitch_um": 45, "clock_ghz": 0.75, "mux_ratio": 9,
        "transceiver": {"clocking": clocking, "lanes_per_clock": 16, "ffe_post": "auto"},
        "esd": {"model": "cdm", "target_v": 5},
    }}}
    cfg["transfers"] = [{"from": "prepare", "to": "sample", "tensor": "kv_cache",
                         "link": "state", "overlap": True}]
    return cfg


def _missing(handoff):
    return (handoff.get("memory_completion") or {}).get("missing", ())


def test_forwarded_serdes_protocol_completion_is_a_labeled_estimate_in_charged_time(tmp_path, monkeypatch):
    cfg = _graph(tmp_path)
    nominal = evaluate_config(deepcopy(cfg), detail=True)
    handoff, = nominal["transfers"]

    # The stage is charged, not reported missing, and carries its basis at the derived word clock.
    assert not any(path.startswith("links.state.") for path in _missing(handoff))
    estimate = handoff["link_circuits"]["timing_estimates"]["phy_protocol_completion"]
    assert estimate["classification"] == "engineering estimate" and estimate["clocking"] == "forwarded"
    assert estimate["word_periods"] == 6 and estimate["word_clock_ghz"] == 0.75
    assert estimate["charged_ns"] == pytest.approx(6 / 0.75)
    assert "no clock recovery" in estimate["basis"] and "Not measured" in estimate["basis"]
    record = nominal["default_assumptions"][KEY]
    assert record["value"] == 6 and record["unit"] == "word periods" and record["conditional"] is True
    assert record["basis"] == estimate["basis"]
    assert tuple(record["sensitivity_values"]) == (3, 12)
    assert nominal["results"]["evidence_status"] == "conditional"

    # Without the stage, completion shortens by exactly its per-message delay; holds are unchanged.
    monkeypatch.setitem(serving_serdes.PROTOCOL_COMPLETION_PERIODS, "forwarded", (("none", 0),))
    bare = evaluate_config(deepcopy(cfg), detail=True)
    without, = bare["transfers"]
    per_message = estimate["charged_ns"] * 1e-9
    for charged, plain in zip(handoff["placed_shards"], without["placed_shards"], strict=True):
        assert charged["messages_per_call"] == plain["messages_per_call"] > 0
        assert charged["wire_completion_s_per_call"] - plain["wire_completion_s_per_call"] == pytest.approx(
            charged["messages_per_call"] * per_message, rel=1e-9)
        assert charged["wire_hold_s_per_call"] == plain["wire_hold_s_per_call"]
    assert handoff["seconds_per_call"] > without["seconds_per_call"]
    timed = [result["simulation"]["candidates"][0]["ttft"]["mean_s"] for result in (nominal, bare)]
    assert timed[0] > timed[1]


def test_asserted_phy_latency_supersedes_the_protocol_estimate(tmp_path):
    cfg = _graph(tmp_path)
    cfg["asserted"] = {"links.state.phy_latency_s": {
        "value": 2e-8, "scope": "links.state", "source": "Test input: asserted PHY latency."}}
    handoff, = evaluate_config(cfg, detail=True)["transfers"]
    circuits = handoff["link_circuits"]
    assert "timing_estimates" not in circuits
    superseded = circuits["superseded_estimates"]["phy_protocol_completion"]
    assert superseded["superseded_by"] == "links.state.phy_latency_s"
    assert handoff["latency_s"] == pytest.approx(handoff["propagation_s"] + 2e-8, rel=1e-12)
    assert not any(path.startswith("links.state.") for path in _missing(handoff))


def test_cdr_serdes_charges_its_elastic_buffer_and_keeps_lock_after_idle_open(tmp_path):
    result = evaluate_config(_graph(tmp_path, "cdr"), detail=True)
    handoff, = result["transfers"]
    estimate = handoff["link_circuits"]["timing_estimates"]["phy_protocol_completion"]
    assert estimate["clocking"] == "cdr" and estimate["word_periods"] == 7
    assert estimate["charged_ns"] == pytest.approx(7 / 0.75)
    assert "recovered-to-local" in estimate["basis"] and "no clock recovery" not in estimate["basis"]
    assert "acquisition" in estimate["basis"]
    assert _missing(handoff) == ["links.state.cdr_lock_after_idle"]
    assert handoff["memory_completion"]["status"] == "incomplete"


@pytest.mark.parametrize("clocking", ["forwarded", "cdr"])
def test_serdes_wire_lists_its_charged_protocol_estimate_on_the_collective_side(tmp_path, capsys, clocking):
    from noblewoods.cli import _print_serving_result

    result = evaluate_config(_graph(tmp_path, clocking), detail=True)
    handoff, = result["transfers"]
    completion = handoff["memory_completion"]
    charged = "links.state.phy_protocol_completion"
    opened = ["links.state.cdr_lock_after_idle"] if clocking == "cdr" else []
    # The wire charges the protocol completion in its latency, so the transfer record lists it as an estimate on
    # the collective side. With clock recovery the lock after idle stays open beside it.
    assert completion["collective"] == {"status": "incomplete" if opened else "complete", "missing": opened,
                                        "estimated": [charged]}
    assert charged in completion["estimated"] and charged not in completion["missing"]
    local = completion["local_memory"]
    assert not any(stage.startswith("links.state.") for stage in (*local["missing"], *local.get("estimated", ())))
    assert sorted({*local["missing"], *opened}) == completion["missing"]
    assert sorted({*local.get("estimated", ()), charged} - set(completion["missing"])) == completion["estimated"]
    _print_serving_result(result)
    console = capsys.readouterr().out
    side = ("    Collective completion incomplete\n      Open stages: links.state.cdr_lock_after_idle\n" if opened
            else "    Collective completion complete\n")
    assert side + f"      Estimated stages: {charged}\n" in console


def test_protocol_estimate_sensitivity_replays_the_pipelined_serving_plan(tmp_path):
    from noblewoods.default_assumptions import replaying_defaults
    from noblewoods.fixed_plan import capture_product

    cfg = _graph(tmp_path)
    base, plan = capture_product(evaluate_config, deepcopy(cfg), detail=True, observe=True)
    # Each layer-pipelined stage profile keeps both of its pipeline-stage calls.
    assert {profile[0]: len(calls) for profile, calls in plan.profiled.items()} == {"prepare": 2, "sample": 2}
    assert json.dumps(plan.replay()) == json.dumps(base)

    with replaying_defaults():
        result = evaluate_config(deepcopy(cfg), detail=True)
    low, high = result["default_assumptions"][KEY]["sensitivity"]
    assert (low["value"], high["value"]) == (3, 12)
    assert low["status"] == high["status"] == "priced", (low.get("reason"), high.get("reason"))
    assert low["metrics"]["ttft_s"] < result["latency"]["ttft_s"] < high["metrics"]["ttft_s"]
