"""The package_serdes attachment: a published in-package link's energy and latency, on serving legs and networks."""

import json
from copy import deepcopy

import pytest

from vlsr.design import evaluate_config
from vlsr.fabric import _link, _port_rate, _sku
from vlsr.serdes_links import energy_pj_per_bit, load_rows
from test_serving_pipeline_simulation import _paired_pipeline_modules, _placed_pipeline

pytestmark = pytest.mark.usefixtures("board_test_transport", "isolated_transport_timing")

KEY = "attachments.package_serdes.published_link.latency_ns"


def _graph(tmp_path):
    cfg = _placed_pipeline(tmp_path)
    cfg["options"] = {"estimate_range": False}
    cfg["pools"] = {"prompt": _paired_pipeline_modules(0, False),
                    "generation": _paired_pipeline_modules(24, True)}
    decode, = cfg["stages"]
    cfg["stages"].insert(0, {"name": "prepare", "pool": "prompt",
                             "workload": {**deepcopy(decode["workload"]), "phase": "prefill"}})
    cfg["links"] = {"state": {"attachment": "package_serdes", "lanes": 16, "lane_gbps": 6.75, "transfer_clock_ghz": 0.75}}
    cfg["transfers"] = [{"from": "prepare", "to": "sample", "tensor": "kv_cache",
                         "link": "state", "overlap": True}]
    return cfg


def _missing(handoff):
    return (handoff.get("memory_completion") or {}).get("missing", ())


def test_the_link_is_the_published_one():
    """0.29 pJ/bit and 3.5 ns of row melek2026_jssc_ap, plus 0.5 mm of flight at half the speed of light: 0.00334 ns."""
    row = next(r for r in load_rows() if r["id"] == "melek2026_jssc_ap")
    assert row["link_class"] == "die_to_die_interposer"
    link = _link(_sku("package_serdes", "attachments"), _port_rate(160, 8), 0.5, 160)
    assert link["energy_pj_per_bit"] == energy_pj_per_bit(row) == 0.29
    assert link["latency_ns"] == pytest.approx(3.5 + 0.5 / (299.792458 / 2))
    # An idle lane draws 0.15 of 0.29 pJ/bit x 8 Gb/s = 2.32 mW.
    assert link["leakage_w_per_lane"] == pytest.approx(0.15 * 2.32e-3)
    assert "timing_unknown" not in link and link["kind"] == "serdes"
    assert row["url"] in link["assumptions"]["energy_pj_per_bit"]


def test_a_serving_leg_charges_the_published_link(tmp_path):
    result = evaluate_config(_graph(tmp_path), detail=True)
    handoff, = result["transfers"]
    assert not any(path.startswith("links.state.") for path in _missing(handoff))
    # 2 mm of trace at half the speed of light.
    assert handoff["latency_s"] == pytest.approx(3.5e-9 + 2 / (299.792458 / 2) * 1e-9)
    for shard in handoff["placed_shards"]:
        assert shard["wire_j_per_call"] == pytest.approx(shard["bytes_per_call"] * 8 * 0.29e-12)
    assert tuple(result["default_assumptions"][KEY]["sensitivity_values"]) == (1.75, 7)


def test_the_link_stands_idle_at_both_ends_of_every_chip(tmp_path):
    """16 lanes x 0.15 x 0.29 pJ/bit x 6.75 Gb/s = 4.698 mW an endpoint, beside the same adapter on a link without it."""
    from vlsr.design import inspect_config

    cfg = _graph(tmp_path)
    routed = deepcopy(cfg)
    routed["links"]["state"]["attachment"] = "hbm_interposer"
    ours, other = (inspect_config(graph)["links"]["state"]["chip_links"] for graph in (cfg, routed))
    assert len(ours) == 2
    for hop, bare in zip(ours, other, strict=True):
        for pool, adapter in hop["endpoints"].items():
            assert adapter["idle_w"] - bare["endpoints"][pool]["idle_w"] == pytest.approx(4.698e-3)


@pytest.mark.parametrize("example", ["package_scaleup_decode", "layer_pipeline_decode"])
def test_designs_on_the_link_report_energy(example):
    from pathlib import Path

    from vlsr.spec import load_yaml

    config = load_yaml(Path(__file__).parents[1] / "examples/design" / f"{example}.yaml")
    config["workload"]["model"] = str(Path(__file__).parents[1] / "examples/design" / config["workload"]["model"])
    config["options"] = {**config.get("options", {}), "estimate_range": False}
    result = evaluate_config(config)["results"]
    assert result["feasible"] is True and result["tokens_per_s"] > 0 and result["tokens_per_j"] > 0


def test_a_derived_serving_link_is_refused_in_one_line(tmp_path):
    cfg = _graph(tmp_path)
    cfg["links"] = {"state": {"lanes": 16, "derive": {"kind": "serdes", "medium": "interposer", "pitch_um": 45,
                                                     "clock_ghz": 0.75, "mux_ratio": 9}}}
    with pytest.raises(ValueError, match="links.state.derive.*name an attachment such as package_serdes") as error:
        evaluate_config(cfg)
    assert "\n" not in str(error.value) and "asserted links.state.energy_pj_per_bit" in str(error.value)


def test_a_stated_energy_and_latency_replace_the_published_ones(tmp_path):
    cfg = _graph(tmp_path)
    cfg["asserted"] = {f"links.state.{field}": {"value": value, "scope": "links.state", "source": "Test input."}
                       for field, value in (("phy_latency_s", 2e-8), ("energy_pj_per_bit", 0.6))}
    handoff, = evaluate_config(cfg, detail=True)["transfers"]
    assert handoff["latency_s"] == pytest.approx(handoff["propagation_s"] + 2e-8, rel=1e-12)
    for shard in handoff["placed_shards"]:
        assert shard["wire_j_per_call"] == pytest.approx(shard["bytes_per_call"] * 8 * 0.6e-12)
    assert not any(path.startswith("links.state.") for path in _missing(handoff))


def test_latency_sensitivity_replays_the_pipelined_serving_plan(tmp_path):
    from vlsr.default_assumptions import replaying_defaults
    from vlsr.fixed_plan import capture_product

    cfg = _graph(tmp_path)
    base, plan = capture_product(evaluate_config, deepcopy(cfg), detail=True, observe=True)
    # Each layer-pipelined stage profile keeps both of its pipeline-stage calls.
    assert {profile[0]: len(calls) for profile, calls in plan.profiled.items()} == {"prepare": 2, "sample": 2}
    assert json.dumps(plan.replay()) == json.dumps(base)

    with replaying_defaults():
        result = evaluate_config(deepcopy(cfg), detail=True)
    low, high = result["default_assumptions"][KEY]["sensitivity"]
    assert (low["value"], high["value"]) == (1.75, 7)
    assert low["status"] == high["status"] == "priced", (low.get("reason"), high.get("reason"))
    assert low["metrics"]["ttft_s"] < result["latency"]["ttft_s"] < high["metrics"]["ttft_s"]
