"""Speculative cooling must cover actual work from every reachable branch."""

import json
from dataclasses import replace
from math import fsum

import pytest

from model_fixtures import COMPACT_DECODER, integration_mapper
from vlsr.backends import hotspot
from vlsr.design import evaluate_config
from vlsr import serving_speculative_heat as heat


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_speculative_dispatch_qualifies_with_complete_round_receipts(
        tmp_path, compact_package_mesh, integration_mapper, monkeypatch):
    model = {**json.loads(COMPACT_DECODER.read_text()), "eos_token_id": 2}
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {"word": 0, "</s>": 2}},
    }))
    stages = []
    for name, config in (("propose", {**model, "num_hidden_layers": 1}), ("verify", model)):
        filename = f"{name}.json"
        (tmp_path / filename).write_text(json.dumps(config))
        stages.append({"name": name, "pool": "device", "workload": {"model": filename, "context": 16}})
    design = {
        "pools": {"device": {"hardware": {"extends": "fabric_sram_mesh",
                                        "fusion_patterns": ["none"],
                                        "system": {"packages": 1, "between": None}},
                             "asserted": {"compute.mxu.clock_pj_per_cycle": {
                                 "value": 2.0, "source": "Declared clock load per installed matrix bank.",
                                 "scope": "mxu",
                             }}}},
        "stages": stages,
        "schedule": {"policy": "speculative", "draft": "propose", "verifier": "verify",
                     "lookahead": 2, "acceptance": 0.5},
        "options": {"mapper": integration_mapper},
    }

    qualify = heat.qualify_speculative
    captured = []

    def observe(*args):
        receipt = qualify(*args)
        captured.append((receipt, args))
        return receipt

    monkeypatch.setattr(heat, "qualify_speculative", observe)
    result = evaluate_config(design, detail=True, config_dir=tmp_path)
    verdict = result["thermal"]
    assert verdict["status"] == heat.QUALIFIED, verdict["scope"]
    assert result["results"]["feasible"] is True
    assert set(verdict["cooling_boundaries"]) == {"device"}
    assert result["schedule"]["shared_pool_capacity"]["device"]
    branches = verdict["branches"]
    normal, catchup = branches["without_catchup"], branches["with_catchup"]
    assert catchup["proposal"]["dynamic_j"] > normal["proposal"]["dynamic_j"] > 0
    assert catchup["duration_s"] > normal["duration_s"]
    assert normal["verifier"] == catchup["verifier"]
    assert fsum(row["duration_s"] * row["probability"] for row in branches.values()) == pytest.approx(
        result["schedule"]["throughput_interval_s"])
    assert sum(row["energy_j_per_request"] for row in result["stages"]) == pytest.approx(
        result["results"]["energy_j_per_request"])

    args, = (args for receipt, args in captured if receipt is verdict)
    pools, draft, verify, report, branches, transfers, links, buffers, capacity, options = args
    assert report.energy_by_component["clock:mxu"] > 0
    incomplete = replace(report, memory_completion={"status": "incomplete"})
    corrupt = replace(report, energy_by_component={**report.energy_by_component, "static": 1.0})
    for bad in (incomplete, corrupt):
        bad._scheduled_heat = report._scheduled_heat
        refused = qualify(pools, draft, verify, bad, branches, transfers, links, buffers, capacity, options)
        assert refused["status"] != heat.QUALIFIED
    assert qualify(pools, draft, verify, report, branches, transfers, links, buffers, {}, options)[
        "status"] != heat.QUALIFIED


def test_split_edges_account_for_coincident_load_on_separate_coolers(monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    from vlsr.evaluate import BITS_PER_BYTE, PJ
    from vlsr.serving_transport import EndpointRoute

    from test_serving_linked_thermal import _module

    pools = {"sender": _module((0,), (0.5,), 90, 11), "receiver": _module((0,), (0.75,), 90, 11)}
    packages = {}
    for name, pool in pools.items():
        pool.package = name
        pool.transport_power = None
        standby = pool.hardware.meta["serving_adapter_idle_w_by_chip"]["edge"][0]
        pool.hardware.meta["serving_adapter_idle_w"] = {"edge": standby}
        if name == "receiver":
            pool.hardware = replace(pool.hardware, thermal=replace(pool.hardware.thermal, ambient_c=50))
        package = packages[name] = heat._PackageHeat(name, pool, {"exclude_terms": ()})
        package.standby(name, (0,), pool.hardware,
                        {"static:endpoint:logic:array/0": 1.0, "static:serving_adapter:edge": standby}, None)

    def solve(assembly, power):
        stack, blocks, _ = assembly.geometry
        temperature = stack.cooling.ambient_c + fsum(power.values())
        return {"status": heat.QUALIFIED, "ambient_c": stack.cooling.ambient_c, "tj_c": {"logic": temperature},
                "block_temperature_c": dict.fromkeys(blocks, temperature)}

    monkeypatch.setattr(heat._Assembly, "qualify", solve)
    monkeypatch.setattr(heat, "_copy", lambda *args, **kwargs: (1.0, 1.0, {"endpoint:logic:array/0": 1.0}))

    adapter = EndpointRoute(
        name="edge", host="logic", layer="metal", bandwidth_bytes_per_s=8.0, requested_bytes_per_s=8.0,
        latency_s=0.0, energy_pj_per_bit=1.0 / (8 * BITS_PER_BYTE * PJ), idle_w=0.5,
        area_mm2=1.0, available_cell_area_mm2=1.0, track_area_mm2=1.0, track_budget_mm2=1.0,
        lane_count=1, lane_rate_gbps=1.0, lane_pitch_um=1.0, corridor_width_mm=1.0, corridor_budget_mm=1.0,
        route_length_mm=1.0, clock_ghz=1.0, source="Specified test adapter", assumptions={},
    )
    path = {
        "bandwidth_bytes_per_s": 8.0, "energy_pj_per_bit": 2.0 / (8 * BITS_PER_BYTE * PJ),
        "latency_s": 1.0, "endpoint_placements": dict.fromkeys(pools, {"block": "serving/edge"}),
        "endpoints": {"sender": adapter, "receiver": replace(adapter, idle_w=0.75)},
    }
    report = SimpleNamespace(chips=1, thermal_detail={"clock_domain": {"factor": 1.0}},
                             options={}, power_limit_w=None, clock_limited_by=[])
    calls = dict.fromkeys(("draft", "verify"), report)
    powers = {pool: Counter() for pool in pools}
    row = {
        "link": "edge", "tensor": "tokens", "from": "draft", "to": "verify",
        "source_pool": "sender", "target_pool": "receiver",
        "memory_completion": {"status": "complete", "missing": []},
        "bytes_per_call": 8, "calls_per_request": 1, "messages_per_call": 1,
        "link_energy_j_per_request": 2.0, "wire_completion_delay_s_per_request": 1.0,
        "seconds_per_call": 7.0, "seconds_per_request": 7.0, "link_seconds_per_request": 1.0,
        "source_buffer_j_per_request": 1.0, "source_adapter_j_per_request": 1.0,
        "source_copy_j_per_request": 2.0, "source_copy_s_per_request": 2.0,
        "target_buffer_j_per_request": 2.0, "target_adapter_j_per_request": 1.0,
        "target_copy_j_per_request": 3.0, "target_copy_s_per_request": 3.0,
        "energy_j_per_request": 7.0,
    }
    buffers = {("draft", "verify", tensor): (["source"], ["target"], []) for tensor in ("tokens", "logits")}
    for tensor in ("tokens", "logits"):
        edge = heat._edge(packages, {**row, "tensor": tensor}, path, calls, buffers, powers)
        assert edge["dynamic_j"] == 7.0  # Wire energy appears once in the source ledger.
    for pool, package in packages.items():
        package.transfer_group(pool, powers[pool])
    sender, receiver = (packages[pool].verdict(pool) for pool in pools)
    assert sender["envelope"]["tj_c"]["logic"] == 54.5
    assert receiver["envelope"]["tj_c"]["logic"] == 61.75
    assert sender["board"]["upper_w_by_chip"] == [9.5]
    assert receiver["board"]["upper_w_by_chip"] == [11.75]
    assert not packages["sender"].reasons
    assert any("board power" in reason for reason in packages["receiver"].reasons)

    with pytest.raises(heat.hs.StackError, match="complete scalar wire"):
        heat._edge(packages, {**row, "unknown_network_stages": {"phy": None}}, path, calls, buffers, powers)
