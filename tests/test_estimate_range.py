"""Hand checks for additional physical costs and retained-work scenarios."""

from dataclasses import replace
from pathlib import Path

import pytest

from vlsr import cli
from vlsr.backends import hotspot
from vlsr.design import evaluate_config
from vlsr.fixed_plan import capture_plan
from vlsr.mappers.accelforge import accelforge_available
from vlsr.mappers.base import EvaluationError, LevelTraffic, link_path, reservation_bytes
from vlsr.memory_completion import BeatStage, MemoryPath, completion, memory_paths, path_timing
from vlsr.range_credits import CreditPath, resolve_windows
from vlsr.range_inputs import range_options
from vlsr.range_transport import message_leg
from vlsr.run import load_hw
from test_evaluate_helpers import gemm, toy_hw, wl_of
from test_serving_invariants import model

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NS = 1e-9
SOURCE = {"url": "https://example.com/port", "section": "Synthetic derivation", "classification": "derivation"}


def term(kind, name, low, high=None, *, unit="ns", **target):
    return {"id": "test_term", "target": {"kind": kind, "name": name, **target}, "unit": unit,
            "low": low, "high": low if high is None else high, "source": SOURCE,
            "includes": "Scoped characterization of the named physical endpoint."}


def config(terms=(), **options):
    return {"hardware": "fabric_hbm", "workload": {"model": str(EXAMPLES / "design/causal_attention.json")},
            "options": {"estimate_range": {"terms": list(terms)}, **options}}


def test_zero_and_excluded_ranges_keep_all_baseline_fields():
    target = term("memory_port", "sram", 0.0, direction="read")
    zero = evaluate_config(config([target]), detail=True)
    base = evaluate_config(config(estimate_range=False), detail=True)
    estimate = zero.pop("estimate_range")
    assert estimate["replays"] == 0
    assert estimate["realistic"]["metrics"] == estimate["optimistic"]["metrics"]
    assert estimate["realistic"]["plan_id"] == estimate["optimistic"]["plan_id"]
    assert estimate["terms"]["test_term"]["cases"]["realistic"]["event_count"] == 0
    zero.pop("options")
    base.pop("options")
    assert zero == base
    target["high"] = 60
    for exclusion in ({"exclude_terms": ["test_term"]}, {"include_latency": False}):
        result = evaluate_config(config([target], **exclusion))
        estimate = result["estimate_range"]
        assert estimate["replays"] == 0
        assert estimate["excluded_terms"][0]["id"] == "test_term"
        assert estimate["realistic"]["metrics"] == estimate["optimistic"]["metrics"]


@pytest.mark.parametrize("edit, error", [
    ({"unit": "ps"}, r"terms\[0\].unit"), ({"low": True}, r"terms\[0\].low"),
    ({"high": -1}, r"terms\[0\].high"), ({"low": 2.0}, r"terms\[0\].high"),
    ({"source": {"url": "file", "section": "Table", "classification": "standard"}}, r"terms\[0\].source\[0\].url"),
    ({"target": {"kind": [], "name": "sram"}}, r"terms\[0\].target.kind"),
])
def test_invalid_term_names_the_field(edit, error):
    target = {**term("memory_port", "sram", 1, direction="read"), **edit}
    with pytest.raises(ValueError, match=error):
        range_options({"terms": [target]}, Path.cwd())


def test_target_resolution_and_conflict(tmp_path):
    import json

    target = term("memory_port", "not_a_tier", 1, direction="read")
    path = tmp_path / "term.json"
    path.write_text(json.dumps({"terms": [target]}))
    cfg = tmp_path / "design.json"
    cfg.write_text(json.dumps(config(estimate_range={"terms": "term.json"})))
    with pytest.raises(ValueError, match=r"terms\[0\].target: no compiled memory tier"):
        evaluate_config(cfg)
    target["target"]["name"] = "sram"
    with pytest.raises(ValueError, match=r"terms\[1\].target: conflicts"):
        evaluate_config(config([target, {**target, "id": "duplicate_boundary"}]))


def test_stalled_stream_with_separate_propagation_and_serialized_compute():
    read = MemoryPath("tier", "read", (
        BeatStage("fixed request", 8 * NS, 0, 0, before_payload=True),
        BeatStage("DRAM", 7 * NS, 2 * NS, 6 * NS, resource="memory:tier"),
        BeatStage("link", 3 * NS, 1 * NS, 9 * NS, resource="link:route"),
    ), frozenset())
    write = MemoryPath("other", "write", (BeatStage("write", 2 * NS, 1 * NS, 5 * NS),), frozenset())
    assert path_timing(read)[:2] == pytest.approx((21 * NS, 29 * NS), abs=1e-18)
    assert completion((read, write), compute_s=10 * NS, materialized=True)[0] == pytest.approx(34 * NS, abs=1e-18)
    assert completion((read, write), compute_s=10 * NS, materialized=True,
                      serial=True)[0] == pytest.approx(46 * NS, abs=1e-18)
    assert path_timing(read, stream_scale={"link:route": 2})[1] == pytest.approx(38 * NS, abs=1e-18)


def test_one_credit_unloaded_first_response_and_mixed_dq_at_operating_clock():
    def path(beats):
        return MemoryPath("tier", "read", (
            BeatStage("request", 80 * NS, 0, 0, before_payload=True),
            BeatStage("device", 10 * NS, 10 * NS, beats * 10 * NS, "memory", resource="memory:tier"),
        ), frozenset(), service_s=(beats + 1) * 10 * NS, service_domain="memory")

    single = replace(path(1), service_s=10 * NS)
    write = MemoryPath("tier", "write", (
        BeatStage("write DQ", 0, 10 * NS, 10 * NS, "memory", resource="memory:tier"),
    ), frozenset(), service_s=40 * NS, service_domain="memory")
    for n, end in ((1, 100), (3, 300)):
        base = single if n == 1 else path(n)
        read = replace(base, read_credits=CreditPath("SRAM", n, 1, single, 32))
        total, events = completion((read,) if n == 1 else (read, write), details=True, materialized=True, serial=True)
        assert total == pytest.approx((end + (10 if n > 1 else 0)) * NS, abs=1e-18)
        assert events[0]["first_beat_s"] == pytest.approx(100 * NS, abs=1e-18)
        assert events[0]["read_credits"]["binding"] is (n > 1)
        if n == 3:
            assert events[1]["last_beat_s"] == pytest.approx(10 * NS, abs=1e-18)
            assert events[1]["tier_service_complete_not_before_s"] == pytest.approx(40 * NS, abs=1e-18)
            assert completion((read, write), memory=.5, materialized=True, serial=True)[0] == pytest.approx(
                380 * NS, abs=1e-18)
            from vlsr.fixed_plan import ReplayUnavailable

            with pytest.raises(ReplayUnavailable, match="mixed read/write DQ needs the command order"):
                completion((read, write))


def test_near_full_sram_keeps_whole_slots_and_limits_only_reads():
    hardware = {
        "clock_domains": {"mode": "shared"},
        "tiers": [{"name": "local", "size": "512KiB", "active_banks_per_region": 16, "classes": ["weight"]}],
    }
    derived = load_hw("fabric_hbm", patch=hardware)
    hbm = next(tier for tier in derived.memory if tier.dram_timing)
    window = derived.meta["fabric"]["memory"][hbm.name]["read_window"]
    granule = window["transaction_bytes"]
    sram = window["buffer_tier"]
    buffer = next(tier for tier in derived.memory if tier.name == sram)
    op = gemm("projection", 1024, 512, 256)
    weight, activation, output = (access.tensor for access in op.accesses)
    assert weight.bytes == 256 * 1024
    # Pin the BF16 weight in SRAM. Declare a response bound whose window fills the other half
    # to within one whole credit, which can still fit inside its last charged bank stripe.
    slots = int((buffer.capacity_bytes - weight.bytes) // granule) - 1
    assert slots > window["minimum_outstanding_transactions"]
    hw = load_hw("fabric_hbm", patch={**hardware, "asserted": {f"memory.{hbm.name}.read_window.round_trip_s": {
        "value": (slots - .5) * granule / hbm.bandwidth_bytes_per_s, "scope": hbm.name,
        "source": "Declared controller response bound ending the window inside a bank stripe"}}})
    hbm = next(tier for tier in hw.memory if tier.name == hbm.name)
    old = hw.meta["fabric"]["memory"][hbm.name]["read_window"]
    assert old["minimum_outstanding_transactions"] == slots and old["reserved_bytes"] == slots * granule
    one_way = link_path(hbm)[0]
    report, plan = capture_plan(hw, wl_of([op]), mapper="analytic", include_latency=True,
                                pin={weight.name: sram, activation.name: hbm.name, output.name: "sram"})
    row = next(row for row in report.levels if row.name == sram)
    assert row.used_bytes == weight.bytes
    assert row.used_bytes + row.reserved_staging_bytes + row.reserved_scratch_bytes == row.capacity_bytes
    single, = memory_paths(hw, {hbm.name: {"read": LevelTraffic(read_bytes=old["transaction_bytes"])}},
                           initial_state=False)
    slight = resolve_windows(hw, replace(hw, meta={**hw.meta, "range_memory_delays": {
        ("link_delay", one_way, "read"): ("return", 1, False)}}), [report])
    slight_path, = memory_paths(slight, {hbm.name: {"read": LevelTraffic(read_bytes=granule)}}, initial_state=False)
    assert slight.meta["range_read_windows"][hbm.name]["slots"] == slots
    floor = old["nominal_round_trip_s"]
    assert path_timing(slight_path.read_credits.single_read)[1] < floor
    _, (unloaded,) = completion((slight_path,), details=True)
    assert unloaded["read_credits"]["credit_round_trip_s"] == pytest.approx(floor)
    slow = {"logic": 0.125, "memory": 0.125}
    slow_return = path_timing(slight_path.read_credits.single_read, **slow)[1]
    assert slow_return > floor
    _, (slower,) = completion((slight_path,), details=True, **slow)
    assert slower["read_credits"]["credit_round_trip_s"] == pytest.approx(slow_return)
    issue, release = single.credit_cut
    controller_only = replace(single, stages=single.stages[issue:release], credit_cut=None)
    next_slot = (old["minimum_outstanding_transactions"] + .5) * old["transaction_bytes"] / hbm.bandwidth_bytes_per_s
    addition = (next_slot - path_timing(controller_only)[1]) * hbm.controller_pipeline["clock_ghz"] / NS
    tight = resolve_windows(hw, replace(hw, meta={**hw.meta, "range_memory_delays": {
        ("controller_stage", hbm.name, "response"): ("return", addition, False)}}), [report])
    tight_window = tight.meta["range_read_windows"][hbm.name]
    assert tight_window["requested_bytes"] == old["reserved_bytes"] + old["transaction_bytes"]
    # The next whole credit fits inside the SRAM stripe already charged.
    assert tight_window["reservation_bytes"] == tight_window["requested_bytes"]
    buffer = next(tier for tier in hw.memory if tier.name == sram)
    assert reservation_bytes(hw, buffer, tight_window["reservation_bytes"]) == reservation_bytes(
        hw, buffer, old["reserved_bytes"])
    changed = resolve_windows(hw, replace(hw, meta={**hw.meta, "range_memory_delays": {
        ("link_delay", one_way, "read"): ("return", 50_000, False)}}), [report])
    window = changed.meta["range_read_windows"][hbm.name]
    assert window["requested_bytes"] > tight_window["requested_bytes"]
    assert window["reservation_bytes"] == old["reserved_bytes"]
    assert window["slots"] == old["minimum_outstanding_transactions"]
    access = {hbm.name: {"stream": LevelTraffic(read_bytes=1 << 22, write_bytes=256)}}
    read, write = memory_paths(changed, access)
    old_read, old_write = memory_paths(hw, access)
    assert write == old_write and read.service_s == old_read.service_s
    assert changed.link(one_way).bandwidth_bytes_per_s == hw.link(one_way).bandwidth_bytes_per_s
    _, events = completion((read, write), details=True, materialized=True, serial=True)
    assert events[0]["read_credits"]["binding"]
    replayed = plan.replay(changed, view="fixed_clock")
    replayed_sram = next(level for level in replayed.levels if level.name == sram)
    assert replayed_sram.used_bytes == weight.bytes
    assert replayed_sram.reserved_scratch_bytes == row.reserved_scratch_bytes
    assert any(event["tier"] == hbm.name and event["direction"] == "read"
               and event.get("read_credits", {}).get("binding")
               for kernel in replayed.ops for event in kernel.memory_completion["paths"])
    assert replayed.step_time_s > report.step_time_s


def test_wire_hold_and_propagation_use_disjoint_boundaries_in_both_directions():
    path = {"attachment": "test_board_transport", "length_mm": 150, "bandwidth_bytes_per_s": 8e9,
            "latency_s": 21 * NS, "energy_pj_per_bit": 2.0, "endpoints": {"a": None, "b": None},
            "range_costs": {("serving_completion", None): ("propagation", 3),
                            ("serving_hold", None): ("hold", 2), ("serving_event", None): ("dynamic", 16),
                            ("serving_standby", "a"): ("standby", 4)}}
    forward = message_leg(path, 80, 2)
    backward = message_leg({**path, "endpoints": {"b": None, "a": None}}, 80, 2)
    assert forward == backward
    assert forward.hold_s == pytest.approx((10 + 2 * 2) * NS, abs=1e-18)
    assert forward.completion_s == pytest.approx(48 * NS, abs=1e-18)
    assert forward.dynamic_j == pytest.approx((80 * 8 * 2 + 2 * 16) * 1e-12)
    assert forward.endpoint_w == {"a": 4, "b": 0}


def test_console_uses_exported_points_and_exclusions(capsys, tmp_path):
    import json

    file = tmp_path / "config.json"
    output = tmp_path / "result.json"
    file.write_text(json.dumps(config([term("memory_port", "sram", 2, direction="read")],
                                     include_latency=False)))
    assert cli.main(["design", str(file), "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())["estimate_range"]
    console = capsys.readouterr().out
    rate = result["optimistic"]["metrics"]["tokens_per_s"]
    assert f"{rate:.4g} (realistic) to {rate:.4g} tokens/s (optimistic)" in console
    assert "TTFT " in console and " ms" in console
    excluded = result["excluded_terms"][0]
    assert f"Excluded {excluded['id']} | options.include_latency: false" in console
    lines = console.splitlines()
    # The HBM DQ characterization names its own centered read window; no range diagnostics print.
    assert "Captured plan" not in console
    assert not [line for line in lines if "read window" in line and "Centered read window margin" not in line]
    price = next(index for index, line in enumerate(lines) if "Installed cost proxy" in line)
    # fabric_hbm leaves HBM array energy open, so the energy rate is withheld on the same line.
    assert ("tokens/J" in lines[price - 1] or "energy unavailable" in lines[price - 1]) and "TTFT" in lines[price + 1]
    assert "Estimate range" in lines[price + 2]

    file.write_text(json.dumps(config(estimate_range=False)))
    assert cli.main(["design", str(file)]) == 0
    disabled = capsys.readouterr().out
    assert "Estimate range" not in disabled
    assert disabled.count("Installed cost proxy") == 1


@pytest.mark.parametrize("name", ["causal_attention", "sram_mesh_decode"])
def test_cached_timing_matches_rebuilt_paths(monkeypatch, name):
    import vlsr.fixed_plan as fixed_plan

    example = EXAMPLES / f"design/{name}.yaml"
    fast = evaluate_config(example)["estimate_range"]
    timing_context = fixed_plan._memory_timing_context
    monkeypatch.setattr(fixed_plan, "_memory_timing_context",
                        lambda plan, changes, cache: timing_context(plan, changes, None))
    full = evaluate_config(example)["estimate_range"]
    # Entry-state retiming can change DRAM horizons and credit release.
    # The fixed plan takes the full pricing path when it cannot preserve them.
    assert fast["replays"] == full["replays"]
    for name, term in full["terms"].items():
        for label, case in term["cases"].items():
            quick = fast["terms"][name]["cases"][label]["delta_from_optimistic"]
            for key in ("elapsed_s", "energy_j"):
                assert quick[key] == pytest.approx(case["delta_from_optimistic"][key], abs=1e-15)


def test_policy_can_reverse_a_positive_causal_increment():
    hw = toy_hw()
    compute = [replace(unit, power_limited_freq_ghz=.5) for unit in hw.compute]
    hw = replace(hw, compute=compute)
    wl = wl_of([gemm("projection", 64, 256, 256)])
    uncapped, _ = capture_plan(hw, wl, mapper="analytic", include_latency=True)
    hw = replace(hw, package=replace(hw.package, power_limit_w=.8 * uncapped.power_w))
    optimistic, plan = capture_plan(hw, wl, mapper="analytic", include_latency=True)
    additional = uncapped.step_time_s * 0.4 / NS
    changed = replace(hw, meta={**hw.meta, "range_memory_delays": {
        ("memory_port", "sram", "read"): ("first data", additional, True)}})
    fixed = plan.replay(changed, view="fixed_clock")
    realistic = plan.replay(changed)
    assert optimistic.effective_clock_ghz["mxu"] == pytest.approx(.5)
    assert realistic.effective_clock_ghz["mxu"] == pytest.approx(1)
    assert optimistic.clock_limited_by and not realistic.clock_limited_by
    assert fixed.step_time_s > optimistic.step_time_s > realistic.step_time_s

    from vlsr.estimate_range import capture_estimate, estimate_range
    from vlsr.evaluate import evaluate
    from vlsr.fixed_plan import product_hardware

    def price(_cfg, _root, _detail):
        fitted = product_hardware(None, lambda: replace(hw, meta={**hw.meta, "fabric": {}}))
        call = evaluate(fitted, wl, mapper="analytic", include_latency=True)
        return {"results": call.summary()}

    port = {**term("memory_port", "sram", additional, direction="read"), "mode": "replace"}
    baseline, captured = capture_estimate(price, config([port]), Path.cwd(), False)
    block = estimate_range(baseline, *captured)
    assert block["realistic"]["metrics"]["tokens_per_s"] < block["optimistic"]["metrics"]["tokens_per_s"]
    assert block["optimistic"]["operating_points"][0]["logic_ghz"]["mxu"] == pytest.approx(.5)
    assert block["realistic"]["operating_points"][0]["logic_ghz"]["mxu"] == pytest.approx(.5)


def test_refresh_and_standby_replacement_keep_device_service_and_activity():
    hw = load_hw("fabric_hbm")
    dram = next(tier for tier in hw.memory if tier.dram_timing)
    wl = wl_of([gemm("projection", 8, 4, 4)])
    pin = {access.tensor.name: dram.name for access in wl.ops[0].accesses}
    base, plan = capture_plan(hw, wl, mapper="analytic", include_latency=True, pin=pin, exclude_terms=("thermal",))
    added_watts = dram.leakage_w
    rated = replace(dram, leakage_w=dram.leakage_w + added_watts)
    changed = replace(hw, memory=[rated if m is dram else m for m in hw.memory])
    priced = plan.replay(changed, view="fixed_clock")
    assert priced.dram_timing == base.dram_timing
    assert priced.step_time_s == base.step_time_s
    assert priced.energy_by_component[f"memory:{dram.name}"] == base.energy_by_component[f"memory:{dram.name}"]
    # The added device leakage is static power, so every installed rank slot draws it: the mapped
    # ranks and the idle installed slots alike.
    idle = priced.thermal_detail["installed_idle"]
    assert idle == {**base.thermal_detail["installed_idle"], "power_w": idle["power_w"], "energy_j": idle["energy_j"]}
    assert idle["mapped_ranks"] == base.chips and idle["idle_rank_slots"] > 0
    assert (priced.system_energy_j - base.system_energy_j) == pytest.approx(
        added_watts * base.step_time_s * (base.chips + idle["idle_rank_slots"]))


@pytest.mark.usefixtures("isolated_thermal")
def test_console_infeasible_scenario_keeps_optimistic_metrics(capsys, tmp_path):
    import json

    from test_evaluate_helpers import characterized_fabric

    standby = {**term("memory_standby", "sram", 1000, unit="W"), "rails": "Dedicated SRAM standby rail"}
    cfg = config([standby])
    # The board check needs complete standby, so the fixture characterizes HBM and the KR4 lanes.
    cfg["hardware"] = characterized_fabric({"extends": "fabric_hbm", "power_limit_w": 100})
    file = tmp_path / "config.json"
    output = tmp_path / "result.json"
    file.write_text(json.dumps(cfg))
    assert cli.main(["design", str(file), "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())["estimate_range"]
    console = capsys.readouterr().out
    assert result["optimistic"]["feasible"]
    assert not result["realistic"]["feasible"]
    # The 1000 W standby term puts the realistic scenario's static power over the 100 W board limit (and, on
    # HotSpot, outside the leakage characterization): a physical infeasibility, which the assumed package
    # boundary does not cover. Its rates stay withheld with the reasons named; the optimistic rates publish.
    assert result["optimistic"]["metrics"]["tokens_per_s"] is not None
    assert result["realistic"]["metrics"]["tokens_per_s"] is None
    assert result["realistic"]["infeasibility_reasons"]
    assert "realistic (infeasible" in console
    assert all(reason in console for reason in result["realistic"]["infeasibility_reasons"])


def test_board_network_names_the_uncharacterized_endpoint():
    from vlsr.design import _read_design

    path = Path(__file__).parent / "fixtures/board_endpoint_range.yaml"
    data, _ = _read_design(path)
    data["workload"]["model"] = str((path.parent / data["workload"]["model"]).resolve())
    result = evaluate_config(data)
    omitted = result["estimate_range"]["optimistic"]["omitted"]
    # The KR4 endpoint delay is charged at the IEEE allocation, an upper bound. The uncharacterized MAC client
    # stages carry no delay and stay open.
    assert "links.fabric_between.actual_endpoint_latency_ns" not in omitted
    for field in ("mac_client_dma_and_intake", "mac_client_framing_and_tail_completion"):
        assert f"links.fabric_between.{field}" in omitted
    assert all("endpoint" not in entry["id"] for entry in result["estimate_range"]["terms"].values())


@pytest.mark.usefixtures("characterized_test_fabric")
def test_serving_consumers_share_hold_and_causal_delay(model, isolated_transport_timing):
    from test_evaluate_helpers import characterized_fabric
    from test_serving_invariants import hardware, stage

    hold = {**term("serving_hold", "uplink", 25), "id": "hold"}
    completion_cost = {**term("serving_completion", "uplink", 40), "id": "tail"}
    standby = {**term("serving_standby", "uplink", 2, unit="W", endpoint="east"), "id": "standby",
               "rails": "External receive-module standby rail"}
    graph = {
        "pools": {"west": {"hardware": characterized_fabric(hardware())},
                  "east": {"hardware": characterized_fabric(hardware())}},
        "stages": [stage(model, "prompt", "west", "prefill"), stage(model, "generation", "east", "decode")],
        "links": {"uplink": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 20, "length_mm": 150}},
        "transfers": [{"from": "prompt", "to": "generation", "tensor": "kv_cache", "link": "uplink", "overlap": False}],
        "schedule": {"policy": "sequential",
                     "requests": {"decode_tokens": 1, "mix": [{"prompt_tokens": 16, "output_tokens": 1}]},
                     "slo": {"ttft_s": 1, "tpot_s": 1},
                     "simulation": {"duration_s": .0555, "arrival_rates_rps": [100],
                                    "max_batch_size": 1, "arrival_process": "regular"}},
        "options": {"estimate_range": {"terms": [hold, completion_cost, standby]}},
    }
    result = evaluate_config(graph)
    estimate = result["estimate_range"]
    realistic, optimistic = estimate["realistic"], estimate["optimistic"]
    assert realistic["simulation"]["status"] == "evaluated"
    assert realistic["delta_from_optimistic"]["ttft_s"] == pytest.approx(65 * NS, abs=1e-15)
    first, = realistic["serving_wire"]
    old, = result["transfers"]
    assert first["wire_hold_s_per_request"] - old["link_seconds_per_request"] == pytest.approx(25 * NS, abs=1e-18)
    assert first["wire_completion_delay_s_per_request"] == pytest.approx(old["latency_s"] + 40 * NS, abs=1e-18)
    sim_new, sim_old = realistic["simulation"]["best"], optimistic["simulation"]["best"]
    assert sim_new["ttft"]["mean_s"] - sim_old["ttft"]["mean_s"] == pytest.approx(65 * NS, abs=1e-15)
    assert sim_new["slo_output_tokens_per_s"] == sim_old["slo_output_tokens_per_s"]
    local = estimate["terms"]["standby"]["cases"]["realistic"]
    assert local["event_count"] == 1
    assert local["simulated_endpoint_standby_j"] == pytest.approx(2 * sim_new["measurement_s"])
    assert local["delta_from_optimistic"]["energy_j"] == pytest.approx(2 * optimistic["metrics"]["elapsed_s"])
    assert realistic["plan_id"] == optimistic["plan_id"]


def test_controller_credit_releases_before_downstream_consumer():
    hw = load_hw("fabric_hbm")
    hbm = next(tier for tier in hw.memory if tier.dram_timing)
    downstream = link_path(hbm)[-1]
    changed = replace(hw, meta={**hw.meta, "range_memory_delays": {
        ("link_delay", downstream, "read"): ("downstream", 50000, False)}})
    resolved = resolve_windows(hw, changed, [])
    row = resolved.meta["range_read_windows"][hbm.name]
    assert row["reservation_bytes"] == row["requested_bytes"] == row["baseline_bytes"]
    assert hbm.name not in resolved.meta["range_read_credits"]
    access = {hbm.name: {"read": LevelTraffic(read_bytes=32)}}
    base, = memory_paths(hw, access)
    longer, = memory_paths(resolved, access)
    assert path_timing(longer)[1] - path_timing(base)[1] == pytest.approx(50_000 * NS, abs=1e-18)


def test_asserted_credit_limit_is_reserved_and_charged_at_reuse():
    from vlsr.design import _hardware, _load_design_hardware

    config = _hardware("fabric_hbm", Path.cwd())
    path = "memory.hbm.read_window.slots"
    config["asserted"] = {path: {"value": 1, "source": "Declared controller capacity", "scope": "hbm"}}
    hw = _load_design_hardware(config)
    window = hw.meta["fabric"]["memory"]["hbm"]["read_window"]
    assert window["reserved_bytes"] == window["transaction_bytes"]
    assert hw.meta["asserted_inputs"][path]["derived_value"] > 1
    access = {"hbm": {"read": LevelTraffic(read_bytes=4 * window["transaction_bytes"])}}
    read, = memory_paths(hw, access)
    assert read.read_credits.slots == 1
    assert read.read_credits.transactions == 4
    config["asserted"]["memory.hbm.read_window.round_trip_s"] = {
        "value": "0.01 ns", "source": "Invalid response bound", "scope": "hbm"}
    with pytest.raises(ValueError, match=r"asserted.memory.hbm.read_window.round_trip_s.value"):
        _load_design_hardware(config)


def test_write_command_cost_uses_resolved_clock():
    path = MemoryPath("tier", "write", (
        BeatStage("data", 0, NS, NS, command_can_precede_payload=True),
    ), frozenset(), command=(BeatStage("command", 2 * NS, 0, 0, "memory", range_cost="cycles"),))
    _, events = completion((path,), memory=.5, details=True)
    command = events[0]["stages"][0]
    assert command["local_added_s"] == pytest.approx(4 * NS, abs=1e-18)
    assert command["first_beat_s"] == command["local_added_s"]


def test_small_fixed_operation_widens_more_than_bandwidth_paced_stream():
    def delay(transfer_ns):
        nominal = MemoryPath("tier", "read", (BeatStage("payload", 0, NS, transfer_ns * NS),), frozenset())
        changed = replace(nominal, stages=(BeatStage("request", 50 * NS, 0, 0), *nominal.stages))
        base, _ = completion((nominal,))
        realistic, _ = completion((changed,))
        return (realistic - base) / base

    assert delay(5) == pytest.approx(10)
    assert delay(5000) == pytest.approx(.01)


def test_generic_lane_does_not_imply_the_endpoint_profile():
    data = config()
    data["hardware"] = {"extends": "fabric_hbm", "system": {"between": {"attachment": "test_board_transport", "lanes": 1, "lane_gbps": 100}}}
    point = evaluate_config(data)["estimate_range"]
    assert point["terms"] == {} and point["replays"] == 0
    data["hardware"]["system"]["between"].update(endpoint_profile="f_tile_100ge_endpoint", lane_gbps=90)
    with pytest.raises(ValueError, match="endpoint_profile: unrecognized field"):
        evaluate_config(data)


def test_energy_only_preserves_pipeline_service_and_weights_repeated_decode(model, isolated_transport_timing):
    from test_evaluate_helpers import fabric_test_hbm_circuit
    from test_serving_invariants import hardware, link, stage

    pool_hardware = {**hardware(), **fabric_test_hbm_circuit()}
    event = {**term("serving_event", "uplink", 1, unit="pJ"), "id": "message",
             "rails": "External transceiver event rail"}
    standby = {**term("memory_standby", "sram", 1, unit="W", pool="east"), "id": "standby",
               "rails": "Additional SRAM standby rail"}
    graph = {
        "pools": {"west": {"hardware": pool_hardware}, "east": {"hardware": pool_hardware}},
        "stages": [stage(model, "prompt", "west", "prefill"), stage(model, "generation", "east", "decode")],
        "links": {"uplink": link()},
        "transfers": [{"from": "prompt", "to": "generation", "tensor": "kv_cache", "link": "uplink"}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3}},
        "options": {"include_latency": False, "estimate_range": {"terms": [event, standby]}},
    }
    result = evaluate_config(graph)
    point = result["estimate_range"]
    earlier, later = point["optimistic"]["metrics"], point["realistic"]["metrics"]
    assert later["tokens_per_s"] == earlier["tokens_per_s"]
    assert later["ttft_s"] == earlier["ttft_s"]
    local = point["terms"]["standby"]["cases"]["realistic"]
    assert local["event_count"] == 3
    decode = next(row for row in result["stages"] if row["name"] == "generation")
    decode_s = decode["service_seconds_per_request"]
    east_s = result["schedule"]["pool_seconds_per_request"]["east"]
    # The receiving replica draws standby while the KV handoff holds it.
    assert east_s > decode_s
    assert local["local_added_j"] == pytest.approx(standby["high"] * decode_s, rel=0, abs=1e-15)
    standby_j = standby["high"] * east_s
    assert local["delta_from_optimistic"]["energy_j"] == pytest.approx(standby_j, rel=0, abs=1e-15)
    assert later["energy_j"] - earlier["energy_j"] == pytest.approx(standby_j + 1e-12, rel=0, abs=1e-15)


def test_complete_console_exports_same_metrics(capsys, tmp_path):
    import json

    data = config(include_latency=False)
    data["hardware"] = "fabric_sram_mesh"
    file, output = tmp_path / "config.json", tmp_path / "result.json"
    file.write_text(json.dumps(data))
    assert cli.main(["design", str(file), "--json-out", str(output)]) == 0
    point = json.loads(output.read_text())["estimate_range"]
    console = capsys.readouterr().out
    assert point["optimistic"]["status"] == point["realistic"]["status"] == "complete"
    rate = point["optimistic"]["metrics"]["tokens_per_s"]
    assert f"{rate:.4g} (realistic) to {rate:.4g} tokens/s (optimistic)" in console


@pytest.mark.parametrize("system, target, parallelism", [
    ("fabric_hbm_in_package", "fabric_within", {"tp": 4}),
    ("fabric_sram_mesh", "fabric_between", {"tp": 2, "pp": 2}),
])
def test_hierarchy_and_mesh_reprice_their_physical_startup(model, system, target, parallelism, request):
    if "pp" in parallelism:
        # Startup repricing is a timing subject; the routed pipeline is jointly unqualified on HotSpot.
        request.getfixturevalue("isolated_thermal")
    data = {"hardware": system,
            "workload": {"model": model, "phase": "decode", "context": 16, "parallelism": parallelism},
            "options": {"estimate_range": {"terms": [term("network_startup", target, 20)]}}}
    estimate = evaluate_config(data)["estimate_range"]
    record = estimate["terms"]["test_term"]["cases"]["realistic"]
    assert record["event_count"] > 1
    assert record["local_added_s"] == pytest.approx(record["event_count"] * 20 * NS)
    assert estimate["realistic"]["metrics"]["elapsed_s"] > estimate["optimistic"]["metrics"]["elapsed_s"]
    assert estimate["realistic"]["plan_id"] == estimate["optimistic"]["plan_id"]


@pytest.mark.usefixtures("isolated_thermal")
def test_wafer_reprices_directed_router_hops(model):
    data = {"hardware": "fabric_wafer_sram", "workload": {"model": model, "phase": "decode", "context": 16},
            "options": {"estimate_range": {"terms": [term("wafer_router", "wafer_stitch", 2, unit="cycles")]}}}
    estimate = evaluate_config(data)["estimate_range"]
    local = estimate["terms"]["test_term"]["cases"]["realistic"]
    assert local["event_count"] > 1
    assert local["local_added_s"] > 0.0
    assert estimate["realistic"]["metrics"]["elapsed_s"] >= estimate["optimistic"]["metrics"]["elapsed_s"]


def test_added_wafer_router_cycles_never_shorten_a_packet_schedule():
    from vlsr.wafer import WaferTraffic

    def delayed(cycles):
        link = hw.links["wafer_stitch"]
        router = {**link.router_pipeline, "cycles": link.router_pipeline["cycles"] + cycles}
        return WaferTraffic(replace(hw, links={**hw.links, link.name: replace(link, router_pipeline=router)},
                                    meta={**hw.meta, "range_wafer_router": ("router", cycles)}))

    hw = load_hw("fabric_wafer_sram")
    base, slower = WaferTraffic(hw), delayed(2)
    nodes = tuple(base.nodes)
    flit = base.bandwidth * base.period_s
    shortened = 0
    for flits in range(1, 9):
        packets = tuple((origin, (node,), flits * flit) for origin in nodes for node in nodes[::3] if node != origin)
        raw = WaferTraffic._physical_schedule(nodes, slower.period_s, slower.latency_s, slower.bandwidth, packets, False)
        before, after = base._schedule(packets), slower._schedule(packets)
        shortened += raw.seconds < before.seconds
        assert after.seconds == max(raw.seconds, before.seconds)
        assert before.first_receive_s < after.first_receive_s <= after.seconds
        assert after.edge_usage == raw.edge_usage
        assert slower._schedule_links(packets).seconds == after.seconds
    assert shortened  # first-fit reservation alone does finish some of these sooner with the longer hop


def test_speculative_wire_counts_each_direction_once_per_expected_round(model):
    from io import StringIO

    from vlsr.range_output import print_estimate_range
    from test_serving_invariants import hardware, link, stage

    start = term("serving_completion", "pair", 30)
    data = {
        "pools": {"a": {"hardware": hardware()}, "b": {"hardware": hardware()}},
        "stages": [stage(model, "draft", "a", "decode"), stage(model, "verify", "b", "decode")],
        "links": {"pair": link()},
        "transfers": [{"from": source, "to": dest, "tensor": tensor, "link": "pair"}
                      for source, dest, tensor in (("draft", "verify", "tokens"), ("draft", "verify", "logits"),
                                                   ("verify", "draft", "tokens"))],
        "schedule": {"policy": "speculative", "draft": "draft", "verifier": "verify",
                     "lookahead": 3, "acceptance": 0.8},
        "options": {"estimate_range": {"terms": [start]}},
    }
    estimate = evaluate_config(data)["estimate_range"]
    local = estimate["terms"]["test_term"]["cases"]["realistic"]
    assert local["event_count"] == pytest.approx(3)
    assert local["local_added_s"] == pytest.approx(90 * NS, abs=1e-18)
    assert local["delta_from_optimistic"]["elapsed_s"] is not None
    optimistic = estimate["optimistic"]["serving_throughput"]["throughput_interval_s"]
    realistic = estimate["realistic"]["serving_throughput"]["throughput_interval_s"]
    assert realistic - optimistic == pytest.approx(90 * NS, abs=1e-15)
    assert {wire["source_pool"] for wire in estimate["realistic"]["serving_wire"]} == {"a", "b"}
    output = StringIO()
    print_estimate_range(estimate, file=output)
    calls = sum(point["evaluations"] for point in estimate["realistic"]["operating_points"])
    assert f"Joint timing resolves {calls} captured workload calls" in output.getvalue()


def test_overlap_credit_join_with_an_independent_output_cannot_hide_a_shared_dq_conflict():
    from vlsr.fixed_plan import ReplayUnavailable

    def read(beats):
        return MemoryPath("dram", "read", (BeatStage("request", 5 * NS, 0, 0, before_payload=True),
                                           BeatStage("DQ", 0, 10 * NS, beats * 10 * NS, resource="memory:dram")),
                          frozenset(), service_s=(beats + 1) * 10 * NS)

    limited = replace(read(3), read_credits=CreditPath("SRAM", 3, 1, read(1), 32))
    write = MemoryPath("dram", "write", (BeatStage("DQ", 0, 10 * NS, 10 * NS, resource="memory:dram"),),
                       frozenset(), service_s=40 * NS)
    small = MemoryPath("local", "write", (BeatStage("SRAM", 0, NS, NS),), frozenset())
    assert completion((limited,), materialized=True)[0] == pytest.approx(45 * NS)
    # The shortest pre-write gap is insufficient for the 10 ns write. A
    # separate fast output has no effect on contention at the DRAM port.
    with pytest.raises(ReplayUnavailable, match="memory.SRAM.capacity_bytes: dram has 1 credits in 32 B"):
        completion((limited, write, small), materialized=True, serial=False)
    assert completion((limited, write, small), materialized=True, serial=True)[0] == pytest.approx(56 * NS)


@pytest.mark.parametrize("id_", ["test_term.typo", "f_tile_100ge_endpoint.typo"])
def test_exclusion_typo_is_never_treated_as_a_valid_cost(id_):
    target = term("memory_port", "sram", 2, direction="read")
    with pytest.raises((ValueError, EvaluationError), match="exclude_terms.*typo"):
        evaluate_config(config([target], exclude_terms=[id_]))


def test_throttled_serving_copy_requires_its_own_operating_clock():
    from types import SimpleNamespace

    from vlsr.fixed_plan import ReplayUnavailable
    from vlsr.range_transport import require_copy_clock

    base = MemoryPath("tier", "read", (BeatStage("memory", 0, NS, NS),), frozenset())
    changed = replace(base, stages=(*base.stages, BeatStage("extension", NS, 0, 0, range_cost="port")))
    throttled = SimpleNamespace(clock_limited_by=["power limit"])
    require_copy_clock(throttled, (base,), "KV copy")
    require_copy_clock(SimpleNamespace(clock_limited_by=[]), (changed,), "KV copy")
    with pytest.raises(ReplayUnavailable, match="KV copy: characterized endpoint memory copy needs its operating clock"):
        require_copy_clock(throttled, (changed,), "KV copy")


def test_fifo_phase_and_declared_controller_charge_only_unpriced_cycles():
    from vlsr.memory_completion import _controller
    from vlsr.range_defaults import hardware_terms, nominal_hardware

    hw = nominal_hardware(load_hw("fabric_hbm", patch={"clock_domains": {"mode": "shared"}}))
    level = next(level for level in hw.memory if level.dram_timing)
    terms = {term.id: (term, charged) for term, charged in hardware_terms(hw) if term.target["name"] == level.name}
    fifo, priced_fifo = terms["fifo_phase"]
    assert set(terms) == {"fifo_phase", "refresh_alignment", "first_row_conflict"}
    assert (priced_fifo, fifo.low, fifo.high) == (2.5, 2, 3)
    assert fifo.parameters["uniform_phase_mean_cycles"] == 2.5
    pipeline = {**level.controller_pipeline, "clock_ghz": 2,
                "clock_crossing": {**level.controller_pipeline["clock_crossing"], "host_clock_ghz": 1}}
    level = replace(level, controller_pipeline=pipeline)
    changed = replace(hw, meta={**hw.meta, "range_memory_delays": {
        ("crossing_phase", level.name, None): ("phase", .5, True),
        ("controller_stage", level.name, "request"): ("controller", 1, True),
    }})
    for direction in ("request", "response", "payload"):
        stages = _controller(changed, level, direction, set())
        path = MemoryPath(level.name, "read", stages, frozenset())
        original = replace(path, stages=_controller(hw, level, direction, set()))
        # The native command launch can absorb the added FIFO phase at its edge.
        expected = .5 * NS / (1 if direction == "response" else 2)
        if direction == "request":
            from vlsr.memory_interface import device_edge_ns

            launch = (pipeline["clock_crossing"]["receiving_cycles"] + pipeline["request_cycles"]) / 2
            expected = (device_edge_ns(launch + .25, .5) - device_edge_ns(launch, .5) + .5) * NS
        assert path_timing(path)[0] - path_timing(original)[0] == pytest.approx(expected, abs=1e-18)
        assert path_timing(path, logic=.5, memory=.5)[0] == pytest.approx(2 * path_timing(path)[0])


@pytest.mark.parametrize("domains,credit", [(1, 0), (1, 8), (4, 0), (4, 8), (32, 0), (32, 8)])
def test_refresh_closed_forms_match_random_phase_simulation(domains, credit):
    from random import Random
    from statistics import mean

    from vlsr.range_refresh import residual_mean

    rng = Random(273)
    samples = 30_000
    interval, duration = 200, 40
    # Draw explicit times since the last REF command on each independently
    # phased channel. For synchronized channels one draw serves all of them.
    waits = [max(0, duration - min(rng.uniform(0, interval) for _ in range(domains)) - credit)
             for _ in range(samples)]
    assert residual_mean(domains, interval, duration, credit) == pytest.approx(mean(waits), abs=.18)


def test_refresh_wait_reuses_occupied_allowance_and_respects_step_budget():
    from vlsr.memory_completion import _bank_start, _drain_at_charged_rate
    from vlsr.range_refresh import entry_delay, refresh_horizons

    hw = load_hw("fabric_hbm")
    level = next(level for level in hw.memory if level.dram_timing)
    level = replace(level, dram_timing={**level.dram_timing, "refresh_rate_multiplier": 1, "refresh_mode": "per_bank",
                                       "timings_ns": {"tREFI": 200, "tREFI_bank_command": 25, "tRFC_bank": 40}})
    core = BeatStage("array", 10 * NS, 5 * NS, 5 * NS, "memory", resource=f"memory:{level.name}",
                     native_stream_s=5 * NS, pseudochannels=1)
    charged = {core.resource: 100 * NS}

    def timing(refresh=0):
        fitted = replace(hw, meta={**hw.meta, "range_memory_delays": {
            ("first_refresh", level.name, None): ("refresh", refresh, False)}}) if refresh else hw
        token = refresh_horizons.set({level.name: (200 * NS, 1)})
        try:
            prefix = _bank_start(fitted, level, core)
        finally:
            refresh_horizons.reset(token)
        path = MemoryPath(level.name, "read", _drain_at_charged_rate((*prefix, core), charged), frozenset(),
                          service_s=100 * NS, service_domain="memory")
        return path_timing(path)[:2], completion((path,))[0], path

    baseline, elapsed, _ = timing()
    assert baseline == pytest.approx((15 * NS, 110 * NS), abs=1e-18)
    assert elapsed == pytest.approx(110 * NS)
    refreshing, elapsed, path = timing(refresh=32)
    # One touched PC even in the independent-phase case. E[R] is 4 ns.
    # The 20 ns of steady allowance leaves E[(R - 20)+] = 1 ns.
    assert refreshing == pytest.approx((19 * NS, 111 * NS), abs=1e-18)
    assert elapsed == pytest.approx(111 * NS)
    assert path.stages[0].range_cost == "refresh"
    # The device's ns interval and duration stay fixed when service slows.
    # The slower service now includes enough refresh time to cover the mean.
    assert path_timing(path, memory=.5)[:2] == pytest.approx((34 * NS, 220 * NS), abs=1e-18)
    # Twenty densely spaced visits in one refresh interval cannot spend
    # more than one 40 ns refresh, including the 1 ns already priced each.
    gross, overlap, chance = entry_delay(1, 200, 40, service=5, horizon=10, visits=20)
    assert chance == pytest.approx(.2)
    # One entry residual and only the disjoint part of the interval remain.
    assert gross - overlap == pytest.approx((40 - 1)**2 / (2 * 200) / 20 + 1)
    assert 20 * (gross - overlap + 1) <= 40 + 40**2 / (2 * 200)


def test_refresh_mode_selects_device_duration_and_target_revisit_interval():
    from vlsr.range_refresh import refresh_period

    timing = {"tREFI": 3900, "tREFI_bank_command": 3900 / 16, "tRFC_bank": 200, "tRFC_all": 410}
    record = {"timings_ns": timing, "refresh_rate_multiplier": 2, "refresh_mode": "all_bank"}
    assert refresh_period(record) == (1950, 410)
    assert refresh_period({**record, "refresh_mode": "per_bank"}) == (1950, 200)


def test_mixed_dq_read_tail_uses_only_its_directional_refresh_credit():
    from vlsr.memory_completion import _drain_at_charged_rate
    from vlsr.range_refresh import RefreshEntry

    array = BeatStage("read data", 10 * NS, 5 * NS, 5 * NS, resource="memory:dram", native_stream_s=5 * NS)
    stages = _drain_at_charged_rate((array,), {"memory:dram": 10 * NS})
    start = BeatStage("entry refresh", 0, 0, 0, range_cost="refresh",
                      refresh=RefreshEntry(1, 200 * NS, 40 * NS, 200 * NS, 1))
    read = MemoryPath("dram", "read", (start, *stages), frozenset(), service_s=100 * NS)
    _, last, _, trace = path_timing(read, details=True)
    assert last == pytest.approx(23.61 * NS, abs=1e-18)
    assert trace[0]["already_priced_s"] == pytest.approx(3 * NS)
    assert trace[0]["directional_credit_s"] == pytest.approx(.39 * NS)
    assert completion((read,))[0] == pytest.approx(111 * NS)



def test_initial_bank_state_is_single_in_mixed_dq_and_absent_from_credit_reuse():
    from vlsr.range_refresh import refresh_horizons

    hw = load_hw("fabric_hbm")
    level = next(level for level in hw.memory if level.dram_timing)
    new = replace(hw, meta={**hw.meta, "range_memory_delays": {
        ("first_refresh", level.name, None): ("refresh", 1, False)}})
    token = refresh_horizons.set({level.name: (1e-6, 1)})
    try:
        for reads, writes, affected in ((32, 32, ["read"]), (0, 32, ["write"])):
            access = {level.name: {"A": LevelTraffic(read_bytes=reads, write_bytes=writes)}}
            paths = memory_paths(new, access)
            assert [path.direction for path in paths
                    if any(stage.range_cost == "refresh" for stage in (*path.stages, *path.command))] == affected
            assert memory_paths(new, access, initial_state=False) == memory_paths(hw, access, initial_state=False)
    finally:
        refresh_horizons.reset(token)


def test_native_wave_edges_share_the_aggregate_refresh_budget():
    from vlsr.mapped_timing import boundary_timing, compile_boundaries
    from vlsr.mappers.base import Panel, TilePlan
    from vlsr.range_refresh import refresh_horizons

    hw = load_hw("fabric_hbm")
    tier = next(level.name for level in hw.memory if level.dram_timing)
    unit = next(unit for unit in hw.compute if unit.kind == "systolic")
    data = {
        0: {tier: {"input": LevelTraffic(read_bytes=32), "partial": LevelTraffic(write_bytes=32)}},
        1: {tier: {"partial": LevelTraffic(read_bytes=32)}},
    }
    panel = Panel(2, 2, 1, 4, 0, {}, boundary_by_member=data, entry_roles=("input",),
                  post_array_member=1, issued_macs=8)
    plan = TilePlan({}, {}, {}, (), (), {}, 2, 1, 0, 0, 0, panels=(panel,))
    changed = replace(hw, meta={**hw.meta, "range_memory_delays": {
        ("first_refresh", tier, None): ("refresh", 1, False)}})
    token = refresh_horizons.set({tier: (200 * NS, 1)})
    try:
        expected = compile_boundaries(hw, unit, plan, "bf16", lambda access: access)
        projected = compile_boundaries(changed, unit, plan, "bf16", lambda access: access)
        assert boundary_timing(projected, logic=1, memory=1) == boundary_timing(expected, logic=1, memory=1)
        aggregate = memory_paths(changed, {tier: {"input": LevelTraffic(read_bytes=32, write_bytes=32)}})
        assert sum(stage.refresh is not None for path in aggregate for stage in (*path.command, *path.stages)) == 1
    finally:
        refresh_horizons.reset(token)


@pytest.mark.parametrize("payload_ns,extra_ns", [(0, 1), (11, 0), (12, 0), (100, 0)])
def test_write_refresh_credit_cannot_shorten_a_late_payload(payload_ns, extra_ns):
    from vlsr.memory_completion import _drain_at_charged_rate
    from vlsr.range_refresh import RefreshEntry

    array = BeatStage("write data", 10 * NS, 5 * NS, 5 * NS, resource="memory:dram",
                      command_can_precede_payload=True, service_overlap_s=5 * NS, native_stream_s=5 * NS)
    charged = {"memory:dram": 100 * NS}
    normal = MemoryPath("dram", "write", _drain_at_charged_rate((array,), charged), frozenset(),
                        service_s=100 * NS)
    start = BeatStage("entry refresh", 0, 0, 0, range_cost="refresh",
                      refresh=RefreshEntry(1, 200 * NS, 40 * NS, 200 * NS, 1))
    changed = replace(normal, command=(start,))
    base = path_timing(normal, release_s=payload_ns * NS)[1]
    _, end, _, trace = path_timing(changed, release_s=payload_ns * NS, details=True)
    assert end == pytest.approx(base + extra_ns * NS, abs=1e-18)
    assert trace[0]["gross_entry_wait_s"] == pytest.approx(4 * NS)
    assert trace[0]["already_priced_s"] == pytest.approx(min(3, max(0, 14 - payload_ns)) * NS, abs=1e-18)
    assert trace[0]["local_added_s"] == pytest.approx(extra_ns * NS, abs=1e-18)


def test_idle_endpoint_subtracts_the_known_slice_and_leaves_fifo_and_state_separate():
    from vlsr.memory_completion import _idle_endpoint

    stages = (
        BeatStage("h request clock crossing", 3 * NS, 0, 0, in_idle_slice=False),
        BeatStage("h controller request", 10 * NS, 0, 0),
        BeatStage("h first bank state", 40 * NS, 0, 0, in_idle_slice=False),
        BeatStage("h PHY array and DQ", 50 * NS, 5 * NS, 5 * NS),
        BeatStage("h controller response", 5 * NS, 0, 0),
    )
    idle, = _idle_endpoint(("hbm", 122.2, False), stages)
    assert idle.range_priced_s == pytest.approx(70 * NS, abs=1e-18)
    assert idle.delay_s == pytest.approx(52.2 * NS, abs=1e-18)
    cheaper, = _idle_endpoint(("hbm", 60, False), stages)
    assert cheaper.delay_s == 0


def test_registered_issue_prices_one_dependent_kernel_without_repricing_compute():
    from vlsr.evaluate import _Kernel, _kernel_terms

    hw = toy_hw()
    unit = hw.compute[0]
    k = _Kernel(name="dependent", ops=[0], units=(unit.name,), fused=False)
    k.comp_cycles_s[unit.name] = 5 * NS
    k.deps.add(0)
    changed = replace(hw, meta={**hw.meta, "range_operation_issue": ("sequencer", 1)})
    base, base_terms, _ = _kernel_terms(hw, k, 1.0, True)
    slow, terms, _ = _kernel_terms(changed, k, .5, True)
    assert base == pytest.approx(5 * NS, abs=1e-18)
    assert terms["hardware_issue"] == pytest.approx(2 * NS / unit.freq_ghz, abs=1e-18)
    assert slow == pytest.approx(2 * base + terms["hardware_issue"], abs=1e-18)
    assert terms[f"compute:{unit.name}"] == 2 * base_terms[f"compute:{unit.name}"]
    k.deps.clear()
    assert "hardware_issue" not in _kernel_terms(changed, k, 1.0, True)[1]


@pytest.mark.parametrize("hardware", ["fabric_sram_mesh", "fabric_hbm"])
def test_cached_memory_replay_matches_full_path_rebuild(monkeypatch, hardware):
    import vlsr.fixed_plan as fixed_plan

    cfg = config(estimate_range=True)
    cfg["hardware"] = hardware
    result = evaluate_config(cfg)
    monkeypatch.setattr(fixed_plan, "fixed_memory_replay", lambda: None)
    rebuilt = evaluate_config(cfg)
    assert result["estimate_range"] == rebuilt["estimate_range"]


def test_unexhausted_or_pin_rate_credit_never_binds_mixed_service():
    from vlsr.range_credits import credit_completion

    def unloaded(*args):
        return 0, 100 * NS

    # Four requests never use the last slot. A reconstruction of the
    # trailing beat from spacing can round just above the actual endpoint.
    full = CreditPath("sram", 4, 8599, None, 16)
    expected = 23.1 * NS
    end, info = credit_completion(full, 21.2 * NS, expected, 1, 1, {}, unloaded)
    assert end == expected and not info["binding"]
    # Four slots and 25 ns of installed DQ spacing cover a 100 ns trip.
    covered = CreditPath("sram", 21, 4, None, 16, 25 * NS)
    end, info = credit_completion(covered, 100 * NS, 580 * NS, 1, 1, {}, unloaded)
    assert end == 580 * NS and not info["binding"]
    tight = replace(covered, slots=3)
    end, info = credit_completion(tight, 100 * NS, 580 * NS, 1, 1, {}, unloaded)
    assert end == pytest.approx(748 * NS, abs=1e-18)
    assert info["binding"]


def one_dram_access(tmp_path):
    import json

    model_path = tmp_path / "read.json"
    model_path.write_text(json.dumps({
        "name": "one read", "phase": "prefill", "batch": 1, "seq_len": 1, "tokens_per_step": 1,
        "meta": {"precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")},
        "tensors": [{"name": "input", "cls": "kv_cache", "bytes": 32, "fmt": "bf16"}],
        "ops": [{"name": "read", "kind": "vector", "phase": "prefill", "compute_fmt": "bf16", "flops": 1,
                 "vector_ops": {"add": 1}, "accesses": [{"tensor": "input", "read_bytes": 32}]}],
    }))
    return {"hardware": {"extends": "fabric_hbm",
                         "system": {"packages": 1, "chips_per_package": 1, "between": None},
                         "tiers": [{"name": "hbm", "technology": "hbm3_8high"}]},
            "workload": {"model": str(model_path)}, "placement": [{"class": "kv_cache", "level": "hbm"}],
            "options": {"exclude_terms": ["registered_issue", "fifo_phase", "buffered_controller"]}}


def test_one_refresh_keeps_the_residual_past_the_nominal_finish(tmp_path):
    data = one_dram_access(tmp_path)
    data["options"]["estimate_range"] = False
    result = evaluate_config(data, detail=True)
    paths = result["report"]["ops"][0]["memory_completion"]["paths"]
    entry, = [stage for path in paths for stage in path["stages"] if "gross_entry_wait_s" in stage]
    duration, interval = 350, 3900
    allowance = result["report"]["ops"][0]["terms_s"]["memory:hbm"] / NS * duration / interval
    gross = duration**2 / (2 * interval) * NS
    net = (duration - allowance)**2 / (2 * interval) * NS
    assert entry["touched_pseudochannels"] == 1
    assert entry["gross_entry_wait_s"] == pytest.approx(gross, abs=1e-18)
    assert entry["already_priced_s"] == pytest.approx(gross - net, abs=1e-18)
    assert entry["local_added_s"] == pytest.approx(net, abs=1e-18)


def test_row_state_uses_standard_range_and_labels_an_override(tmp_path):
    data = one_dram_access(tmp_path)
    result = evaluate_config(data, detail=True)
    estimate = result["estimate_range"]
    cost = estimate["terms"]["first_row_conflict"]
    low, high = cost["cases"]["realistic_low"], cost["cases"]["realistic_high"]
    banks = cost["parameters"]["banks_per_pseudochannel"]
    expected = (1 - 350 / 3900) / banks
    assert low["added_value"] == 0
    assert high["event_count"] == 1
    assert high["local_added_s"] == pytest.approx(20 * (1 - 350 / 3900) * NS, abs=1e-18)
    assert cost["priced_value"] == pytest.approx(expected)
    data["hardware"]["tiers"] = [{"name": "hbm", "technology": "hbm3_8high", "dram_timing_overrides": {"timings_ns": {"tRP": 300}}}]
    revised = evaluate_config(data)["estimate_range"]
    assert "first_row_conflict" not in revised["terms"]
    assert "User-supplied tRP 300 ns" in revised["optimistic"]["omitted"]["memory.hbm.first_row_conflict"]


def test_gather_row_reuse_changes_expected_conflict_but_not_high_precharge():
    hw = load_hw("fabric_hbm")
    level = next(tier for tier in hw.memory if tier.dram_timing)
    level = replace(level, dram_timing={**level.dram_timing, "random_row_hit_fraction": .75})
    hw = replace(hw, memory=[level if tier.name == level.name else tier for tier in hw.memory])
    for probability, expected in ((0.125, (0.125, 0.03125)), (1, (1, 1))):
        scenario = replace(hw, meta={**hw.meta, "range_memory_delays": {
            ("first_row_conflict", level.name, None): ("row", probability, False)}})
        for disperse, chance in zip((False, True), expected):
            access = {level.name: {"A": LevelTraffic(read_bytes=32, write_bytes=32, random=disperse)}}
            read, write = memory_paths(scenario, access)
            assert next(s for s in read.stages if s.range_cost == "row").row_conflict_probability == chance
            assert all(s.range_cost is None for s in (*write.command, *write.stages))
        write, = memory_paths(scenario, {level.name: {"A": LevelTraffic(write_bytes=32)}})
        assert next(s for s in write.command if s.range_cost == "row").row_conflict_probability == expected[0]
        assert memory_paths(scenario, access, initial_state=False) == memory_paths(hw, access, initial_state=False)


def handoff_graph(model, terms, *, length=0, characterized=False):
    from test_evaluate_helpers import characterized_fabric
    from test_serving_invariants import hardware, stage

    pool = characterized_fabric(hardware()) if characterized else hardware()

    stages = [stage(model, "prompt", "west", "prefill"), stage(model, "generation", "east", "decode")]
    for stage_ in stages:
        stage_["workload"]["batch"] = 1
    return {
        "pools": {"west": {"hardware": pool}, "east": {"hardware": pool}},
        "stages": stages,
        "links": {"uplink": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 20, "length_mm": length}},
        "transfers": [{"from": "prompt", "to": "generation", "tensor": "kv_cache", "link": "uplink", "overlap": True}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1}, "slo": {"ttft_s": .001, "tpot_s": .001}},
        "options": {"estimate_range": {"terms": terms}},
    }


@pytest.mark.parametrize("propagation", [0, 150])
@pytest.mark.usefixtures("characterized_test_fabric")
def test_pipeline_completion_delay_keeps_nonbinding_wire_rate_and_goodput(model, propagation, isolated_transport_timing):
    data = handoff_graph(model, [term("serving_completion", "uplink", 350)], length=propagation, characterized=True)
    data["schedule"]["slo"]["ttft_s"] = .01
    result = evaluate_config(data)
    estimate = result["estimate_range"]
    optimistic, realistic = (estimate[key]["metrics"] for key in ("optimistic", "realistic"))
    rate = 1 / result["schedule"]["throughput_interval_s"]
    assert realistic["tokens_per_s"] == optimistic["tokens_per_s"] == pytest.approx(rate)
    assert realistic["slo_tokens_per_s"] == optimistic["slo_tokens_per_s"] == pytest.approx(rate)
    assert realistic["ttft_s"] - optimistic["ttft_s"] == pytest.approx(350 * NS, abs=1e-18)
    wire, = estimate["realistic"]["serving_wire"]
    assert wire["wire_hold_s_per_request"] == pytest.approx(
        result["transfers"][0]["link_seconds_per_request"], abs=1e-18)


def test_serving_link_assertions_use_fixed_plan_sensitivity(model, isolated_transport_timing):
    data = handoff_graph(model, [], length=150)
    data["options"]["estimate_range"] = False
    baseline = evaluate_config(data)
    path = "links.uplink.completion_delay_s"
    data["asserted"] = {path: {"value": "350 ns", "source": "Declared completion hold", "scope": "uplink"}}
    point = evaluate_config(data)
    receipt = point["results"]["asserted"][path]
    assert receipt["classification"] == "asserted (user)"
    assert receipt["source"] == "Declared completion hold"
    assert receipt["derived_value"] == 0
    assert receipt["fixed_plan_delta"]["ttft_s"] == pytest.approx(350 * NS)
    assert point["transfers"][0]["link_seconds_per_request"] == baseline["transfers"][0]["link_seconds_per_request"]
    assert point["latency"]["ttft_s"] - baseline["latency"]["ttft_s"] == pytest.approx(350 * NS)
    assert "estimate_range" not in point
    field = "links.uplink.propagation_s"
    data["asserted"] = {field: {"value": "0.1 ns", "source": "Invalid flight", "scope": "uplink"}}
    with pytest.raises(ValueError, match=r"asserted.links.uplink.propagation_s.value"):
        evaluate_config(data)


@pytest.mark.parametrize("bad", [[], "range", True, None, {"exclude_terms": True}, {"exclude_terms": [{}]}])
def test_bad_range_options_are_single_line_cli_errors(capsys, tmp_path, bad):
    import json

    path = tmp_path / "design.json"
    path.write_text(json.dumps({**config(), "options": bad}))
    assert cli.main(["design", str(path)]) == 2
    error, = capsys.readouterr().err.splitlines()
    assert "error: options" in error


@pytest.mark.parametrize("rate", [24, 25, 26, 45, 50, 51])
@pytest.mark.usefixtures("compact_package_mesh")
def test_generic_board_lanes_have_uncharacterized_endpoints(model, rate):
    data = handoff_graph(model, [])
    data["options"] = {"estimate_range": {"terms": [], "defaults": True}}
    data["links"]["uplink"].update(lanes=1, lane_gbps=rate)
    point = evaluate_config(data)["estimate_range"]
    assert all(row["target"]["name"] != "uplink" for row in point["terms"].values())
    label = "realistic_high" if "realistic_high" in point else "realistic"
    assert "uncharacterized" in point[label]["omitted"]["links.uplink.phy_and_protocol_endpoint"]


@pytest.mark.usefixtures("isolated_thermal")
def test_board_wire_keeps_the_endpoint_budget_without_a_timing_pipeline(model):
    from vlsr.fabric import catalog

    data = handoff_graph(model, [], length=150)
    [link] = data["links"].values()
    medium = catalog()["attachments"][link["attachment"]]
    for pool in data["pools"].values():
        pool["hardware"]["timing_pipeline"] = None
    row, = evaluate_config(data)["transfers"]
    flight = link["length_mm"] / medium["propagation_mm_per_ns"] * NS
    assert row["latency_s"] == pytest.approx(flight + medium["endpoint_budget"]["latency_ns"] * NS, abs=1e-18)
    assert "links.uplink.phy_and_protocol_endpoint" in row["unknown_network_stages"]
    expected_hold = row["bytes_per_call"] / row["bandwidth_bytes_per_s"] * row["calls_per_request"]
    assert row["link_seconds_per_request"] == pytest.approx(expected_hold, abs=1e-18)
    assert row["calls_per_request"] == 1
    # FIFO adapters stream with the wire, so the call is credited the adapter time that overlaps it.
    assert row["adapter_stream_overlap_s_per_request"] > 0
    assert row["seconds_per_call"] == pytest.approx(
        row["source_copy_s_per_request"] + row["link_seconds_per_request"] + row["target_copy_s_per_request"]
        - row["adapter_stream_overlap_s_per_request"] + row["latency_s"], rel=1e-12, abs=0)


@pytest.mark.usefixtures("isolated_thermal")
def test_kr4_serving_reserves_the_gap_after_final_frame_without_delaying_arrival(model):
    from vlsr.ethernet import serialization_seconds

    data = handoff_graph(model, [], length=150)
    data["links"]["uplink"].update(attachment="scaleup_board", lane_gbps=100)
    for pool in data["pools"].values():
        pool["hardware"]["timing_pipeline"] = None
    with pytest.raises(ValueError, match="400GBASE-KR4 electrical endpoints are unsupported on FreePDK45"):
        evaluate_config(data)
    data["links"]["uplink"].update(attachment="scaleup_board_40g_kr4", lane_gbps=10)
    row, = evaluate_config(data)["transfers"]
    assert row["ethernet"] == "40GBASE-KR4"
    assert row["mac_bytes_per_s"] == 5e9
    assert row["raw_signaling_bytes_per_s"] == 41.25e9 / 8
    assert row["calls_per_request"] == row["messages_per_call"] == 1
    size, rate, mode = row["bytes_per_call"], row["bandwidth_bytes_per_s"], row["ethernet"]
    arrival = serialization_seconds(size, rate, mode)
    occupancy = serialization_seconds(size, rate, mode, drain=True)
    assert row["link_seconds_per_request"] == pytest.approx(occupancy, abs=1e-16, rel=0)
    assert row["wire_completion_delay_s_per_request"] == pytest.approx(
        row["latency_s"] - 12 / 5e9, abs=1e-16, rel=0)
    assert row["seconds_per_call"] == pytest.approx(
        row["source_copy_s_per_request"] + arrival + row["target_copy_s_per_request"]
        - row.get("adapter_stream_overlap_s_per_request", 0) + row["latency_s"], abs=1e-16, rel=0)


@pytest.mark.parametrize("rate", [25, 50, 100])
def test_removed_board_vendor_modes_cannot_bind(model, rate):
    data = handoff_graph(model, [])
    data["links"]["uplink"].update(lanes=1, lane_gbps=rate, endpoint_profile=f"f_tile_{rate}ge_endpoint")
    with pytest.raises(ValueError, match="links.uplink.endpoint_profile"):
        evaluate_config(data)


def test_range_catalog_sources_and_scope_cover_the_compiled_terms():
    from vlsr.design import _hardware, _load_design_hardware
    from vlsr.range_defaults import hardware_terms, nominal_hardware

    matched = {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"},
               "tiers": [{"name": "hbm", "technology": "hbm3_8high"}]}
    hardware = [_hardware(ref, EXAMPLES) for ref in (matched, "fabric_wafer_sram")]
    terms = {term.id: term for config_ in hardware for term, _ in hardware_terms(_load_design_hardware(config_))}
    assert set(terms) == {"fifo_phase", "first_row_conflict", "refresh_alignment"}
    assert all(row.scope and row.limits and row.source and row.unit == row.boundary.unit for row in terms.values())
    assert terms["fifo_phase"].source[0]["classification"] == "derivation"
    assert terms["first_row_conflict"].parameters["precharge_ns"] == 20
    assert terms["first_row_conflict"].source[0]["classification"] == "standard"


def test_ordinary_console_and_json_show_resolved_idle_quote_and_exclusion(capsys, tmp_path):
    import json

    from test_evaluate_helpers import characterized_fabric

    data = one_dram_access(tmp_path)
    # The selected HBM3 stack has no clocked DQ characterization, so the fixture circuit prices DQ too.
    data["hardware"] = characterized_fabric(data["hardware"], dq=True)
    quote = {**term("memory_idle_read", "hbm", 20, 80), "mode": "replace"}
    omitted = {**term("memory_port", "sram", 100, direction="write"), "id": "omitted_term"}
    data["options"] = {"estimate_range": {"terms": [quote, omitted]}, "exclude_terms": ["omitted_term"]}
    name, output = tmp_path / "design.json", tmp_path / "out.json"
    name.write_text(json.dumps(data))
    assert cli.main(["design", str(name), "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())["estimate_range"]
    console = capsys.readouterr().out
    assert "Excluded omitted_term | options.exclude_terms" in console
    terms = result["terms"]["test_term"]["cases"]
    assert terms["realistic_low"]["value"] == 20
    assert terms["realistic_low"]["already_priced_s"] > 20 * NS
    assert terms["realistic_low"]["added_value"] == 0
    assert "20 ns quoted, 0 added" in console
    assert terms["realistic_high"]["added_value"] > 0
    assert terms["realistic_high"]["delta_from_optimistic"]["energy_j"] > 0


@pytest.mark.parametrize("both", [False, True])
def test_standby_omissions_identify_only_uncharacterized_ports(model, both, isolated_transport_timing):
    costs = [{**term("serving_standby", "uplink", watts, unit="W", endpoint=pool),
              "id": pool, "rails": "External endpoint rail"} for pool, watts in (("west", 3), ("east", 2))]
    result = evaluate_config(handoff_graph(model, costs if both else costs[:1], characterized=True))
    scenario = result["estimate_range"]["realistic"]
    standby = {key for key in scenario["omitted"] if key.endswith(".standby")}
    assert standby == (set() if both else {"links.uplink.endpoints.east.standby"})
    assert scenario["delta_from_optimistic"]["energy_j"] == pytest.approx(
        (5 if both else 3) * result["schedule"]["throughput_interval_s"], abs=1e-15)


def test_device_array_budget_is_charged_and_disclosed():
    config_ = config(estimate_range=True)
    config_["hardware"] = {"extends": "fabric_direct_dram", "clock_domains": {"mode": "shared"}}
    config_["placement"] = [{"class": "kv_cache", "level": "dram"}]
    result = evaluate_config(config_)
    costs = result["estimate_range"]["realistic_high"]["omitted"]
    # The allocated array budgets are charged on every path, so the range omits no array timing term.
    assert not any(key.endswith(".device_array_timing") for key in costs)
    window = result["hardware"]["memory"]["dram"]["read_window"]
    assert "memory.dram.device_array_timing" in window["estimated"]


@pytest.mark.usefixtures("characterized_test_fabric")
def test_zero_slo_simulation_renders_zero_goodput_and_keeps_trials(model, tmp_path, capsys, isolated_transport_timing):
    import json

    data = handoff_graph(model, [term("serving_completion", "uplink", 475)], characterized=True)
    data["schedule"]["requests"]["mix"] = [{"prompt_tokens": 16, "output_tokens": 1}]
    data["schedule"]["slo"]["ttft_s"] = 1
    data["schedule"]["simulation"] = {"duration_s": .0555, "arrival_rates_rps": [100],
                                      "max_batch_size": 1, "arrival_process": "regular"}
    loose = evaluate_config(data)["estimate_range"]
    a, b = (loose[key]["simulation"]["best"]["ttft"]["mean_s"] for key in ("optimistic", "realistic"))
    data["schedule"]["slo"]["ttft_s"] = (a + b) / 2
    path, output = tmp_path / "serving.json", tmp_path / "out.json"
    path.write_text(json.dumps(data))
    assert cli.main(["design", str(path), "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())["estimate_range"]
    console = capsys.readouterr().out
    simulation = result["realistic"]["simulation"]
    assert simulation["status"] == "evaluated" and simulation["best"] is None
    trial, = simulation["candidates"]
    assert trial["completed_requests"] > 0 and trial["slo_attainment"] == 0
    assert result["realistic"]["metrics"]["simulated_slo_tokens_per_s"] == 0
    assert result["realistic"]["metrics"]["simulated_slo_tokens_per_j"] == 0
    assert "Simulated goodput 0 tokens/s" in console and "Simulated SLO efficiency 0 tokens/J" in console


@pytest.mark.parametrize("kind,delay,held", [("serving_completion", 10, 0), ("serving_hold", .1, .1)])
@pytest.mark.parametrize("overlap", [True, False])
def test_binding_wire_fixed_time_cannot_raise_throughput(model, kind, delay, held, overlap, isolated_transport_timing):
    data = handoff_graph(model, [term(kind, "uplink", delay)])
    for pool in data["pools"].values():
        pool["hardware"]["clock_domains"] = {"mode": "shared"}
    data["links"]["uplink"].update(lanes=1, lane_gbps=.025, length_mm=500)
    data["transfers"][0]["overlap"] = overlap
    result = evaluate_config(data)
    base, extra = (result["estimate_range"][point] for point in ("optimistic", "realistic"))
    assert base["operating_points"] == extra["operating_points"]
    binding = base["serving_throughput"]["binding"]
    assert (binding == "link uplink") if overlap else binding.startswith("pool ")
    assert extra["metrics"]["tokens_per_s"] <= base["metrics"]["tokens_per_s"]
    seconds = result["transfers"][0]["link_seconds_per_request"]
    assert extra["serving_throughput"]["link_seconds_per_request"]["uplink"] - seconds == pytest.approx(
        held * NS, abs=1e-16)
    assert extra["metrics"]["ttft_s"] - base["metrics"]["ttft_s"] == pytest.approx(delay * NS, abs=1e-16)


@pytest.mark.usefixtures("characterized_test_fabric")
def test_uncaptured_shared_shape_keeps_the_cli_result(tmp_path, capsys, isolated_transport_timing):
    import json
    import re
    from test_serving_invariants import hardware

    model_path = tmp_path / "transformer.json"
    model_path.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 64, "num_attention_heads": 4,
        "num_key_value_heads": 4, "num_hidden_layers": 2, "intermediate_size": 96, "vocab_size": 256,
        "max_position_embeddings": 8192, "torch_dtype": "bfloat16", "hidden_act": "silu",
        "eos_token_id": 2, "tie_word_embeddings": False,
    }))
    data = {
        "pools": {"ember": {"hardware": hardware()}},
        "stages": [{"name": name, "pool": "ember", "workload": {"model": str(model_path), "phase": phase,
                    "context": 6, "batch": 1}} for name, phase in (("encode", "prefill"), ("extend", "decode"))],
        "schedule": {
            "policy": "pipeline",
            "requests": {"decode_tokens": 2, "mix": [{"prompt_tokens": 6, "output_tokens": 5},
                         {"prompt_tokens": 8, "output_tokens": 4, "weight": .3}]},
            "slo": {"ttft_s": .005, "tpot_s": .005},
            "simulation": {"duration_s": .002, "arrival_rates_rps": [15000],
                           "max_batch_size": 3, "arrival_process": "regular"},
        },
        "options": {"estimate_range": {"terms": [term("device_first_beat", "hbm", 10000,
                                                    direction="read", pool="ember")]}},
    }
    config_path, out = tmp_path / "design.json", tmp_path / "out.json"
    config_path.write_text(json.dumps(data))
    assert cli.main(["design", str(config_path), "--json-out", str(out)]) == 0
    result = json.loads(out.read_text())["estimate_range"]
    assert result["optimistic"]["simulation"]["status"] == "evaluated"
    assert result["realistic"]["metrics"]["tokens_per_s"] > 0
    simulation = result["realistic"]["simulation"]
    if simulation["status"] == "unavailable":
        assert re.fullmatch(r"stage (encode|extend): uncaptured shared-residency batch [1-3], context \d+",
                            simulation["reason"])
        assert simulation["reason"] in capsys.readouterr().out
    else:
        assert simulation["status"] == "evaluated"
        assert result["realistic"].get("metric_limits", {}) == {}


def test_reference_design_guide_identifies_local_and_hub_inputs():
    import json
    import re
    from hashlib import sha256

    import yaml

    directory = EXAMPLES / "design"
    guide = (directory / "README.md").read_text()
    checkpoint_directories = set()
    hub_id = r"\w(?:[\w.-]*\w)?/\w(?:[\w.-]*\w)?"
    commit = r"[0-9a-fA-F]{40}"
    for path in directory.glob("*.yaml"):
        config = yaml.safe_load(path.read_text())
        workloads = [config["workload"]] if "workload" in config else [stage["workload"] for stage in config["stages"]]
        row = next(line for line in guide.splitlines() if line.startswith(f"| `{path.name}` |"))
        model_input = row.rsplit("|", 2)[1].strip()
        for workload in workloads:
            model = workload["model"]
            local = path.parent / model
            if local.is_file():
                assert model_input.startswith("Local "), (path, model_input)
                assert isinstance(json.loads(local.read_bytes()), dict), local
                continue
            if local.is_dir():
                checkpoint = local / "config.json"
                sidecar = local / "_source.json"
                assert checkpoint.is_file() and sidecar.is_file(), local
                payload = checkpoint.read_bytes()
                assert isinstance(json.loads(payload), dict), checkpoint
                source = json.loads(sidecar.read_bytes())
                assert re.fullmatch(hub_id, source["repo_id"]), sidecar
                assert re.fullmatch(commit, source["revision"]), sidecar
                assert source["files_sha256"]["config.json"] == sha256(payload).hexdigest(), sidecar
                assert model_input == f"Local `config.json` from the pinned `{source['repo_id']}` checkpoint", row
                checkpoint_directories.add(path.name)
                continue
            assert not local.exists() and not local.is_symlink(), local
            assert re.fullmatch(hub_id, model) and ".." not in model and "--" not in model, (path, model)
            assert not model.endswith((".git", ".json", ".yaml", ".yml")), (path, model)
            revision = workload.get("revision", "")
            assert re.fullmatch(commit, revision), (path, revision)
            assert model_input == f"Pinned Hub `{model}`, revision `{revision}`, or its cache", row

    assert "qwen3_8b_prefill.yaml" in checkpoint_directories


@pytest.mark.parametrize("pipeline,cycles", [("compact", .5), ("buffered", 0)])
@pytest.mark.parametrize("detail", [False, True])
def test_fifo_range_only_adds_time_and_replays_changed_points(tmp_path, pipeline, cycles, detail):
    data = one_dram_access(tmp_path)
    data["hardware"]["clock_domains"] = {"mode": "shared"}
    data["hardware"]["timing_pipeline"] = pipeline
    data["hardware"]["tiers"] = [{"name": "hbm", "technology": "hbm3_8high", "initial_row_state": "precharged"}]
    data["options"] = {"estimate_range": {"defaults": True, "terms": [
        term("device_first_beat", "hbm", 0, 4, direction="read")]},
        "exclude_terms": ["refresh_alignment", "first_row_conflict"]}
    result = evaluate_config(data, detail=detail)
    estimate = result["estimate_range"]
    base, low, high = (estimate[key] for key in ("optimistic", "realistic_low", "realistic_high"))
    assert low["operating_points"] == high["operating_points"] == base["operating_points"]
    assert low["metrics"] == base["metrics"]
    assert 0 < high["metrics"]["tokens_per_s"] < base["metrics"]["tokens_per_s"]
    fifo, = (name for name, record in estimate["terms"].items()
             if record["target"]["kind"] == "crossing_phase" and record["target"]["name"] == "hbm")
    assert high["values"][fifo] == cycles
    cases = estimate["terms"][fifo]["cases"]
    assert cases["realistic_low"]["added_value"] == 0
    assert cases["realistic_high"]["added_value"] == cycles
    assert (cases["realistic_high"]["event_count"] > 0) == bool(cycles)


@pytest.mark.parametrize("state", ["hit", "conflict", "precharged"])
@pytest.mark.parametrize("direction", ["read", "write"])
def test_declared_bank_state_owns_exactly_one_entry_path(tmp_path, state, direction):
    import json
    from pathlib import Path

    data = one_dram_access(tmp_path)
    path = Path(data["workload"]["model"])
    model = json.loads(path.read_text())
    model["ops"][0]["accesses"][0] = {"tensor": "input", f"{direction}_bytes": 32}
    path.write_text(json.dumps(model))
    data["hardware"]["tiers"] = [{"name": "hbm", "technology": "hbm3_8high", "initial_row_state": state}]
    data["options"]["estimate_range"] = False
    result = evaluate_config(data, detail=True)
    op = result["report"]["ops"][0]
    event, = op["memory_completion"]["paths"]
    core, = (row for row in event["stages"] if row["component"] == f"hbm {direction} data")
    refresh = [row for row in event["stages"] if "gross_entry_wait_s" in row]
    if state == "precharged":
        wait, = refresh
        assert wait["gross_entry_wait_s"] == pytest.approx(350**2 / (2 * 3900) * NS, abs=1e-18)
    else:
        assert refresh == []
    device = result["hardware"]["memory"]["hbm"]["dram_timing"]
    timing = device["timings_ns"]
    assert op["terms_s"]["memory:hbm"] > 0
    if direction == "read":
        from vlsr.memory_interface import device_edge_ns

        controller = result["hardware"]["memory"]["hbm"]["controller_pipeline"]
        ck_ns = 1 / core["clock_ghz"]
        slot_ns = (controller["write_slot_cycles"] / controller["clock_ghz"]
                   if controller.get("column_issue_cycles") else ck_ns)
        index = event["stages"].index(core)
        # The JEDEC read pin sample time follows the read latency on every entry state.
        ns = device_edge_ns(timing["tCL"], ck_ns) + controller.get("read_pin_sample_ns", 0.0)
        if state != "hit":
            ns += controller["activate_framing_ns"] + device_edge_ns(timing["tRCD_read"], slot_ns)
        if state == "conflict":
            ns += device_edge_ns(timing["tRP"], slot_ns)
        assert core["first_beat_s"] - event["stages"][index - 1]["first_beat_s"] == pytest.approx(
            ns * NS + core["beat_service_s"], abs=1e-18)


def test_refresh_multiplier_provenance_and_monotonic_range(tmp_path, capsys):
    data = one_dram_access(tmp_path)
    data["hardware"]["tiers"] = [{
        "name": "hbm",
        "technology": "hbm3_8high",
        "dram_timing_overrides": {"refresh_rate_multiplier": 10, "refresh_mode": "all_bank"},
    }]
    import json

    config_path, out = tmp_path / "design.json", tmp_path / "out.json"
    config_path.write_text(json.dumps(data))
    assert cli.main(["design", str(config_path), "--json-out", str(out)]) == 0
    estimate = json.loads(out.read_text())["estimate_range"]
    refresh = estimate["terms"]["refresh_alignment"]
    assert refresh["parameters"]["target_refresh_interval_ns"] == 390
    assert refresh["parameters"]["reference_refresh_interval_ns"] == 3900
    assert refresh["parameters"]["refresh_rate_multiplier"] == 10
    assert any(source["classification"] == "user-supplied override"
               and source["field"].endswith("refresh_rate_multiplier") for source in refresh["source"])
    console = capsys.readouterr().out
    assert "User-supplied override | memory.hbm.dram_timing_overrides.refresh_rate_multiplier = 10" in console
    assert "User-supplied override | memory.hbm.dram_timing_overrides.refresh_mode = all_bank" in console
    base, low, high = (estimate[key] for key in ("optimistic", "realistic_low", "realistic_high"))
    assert base["operating_points"] == low["operating_points"] == high["operating_points"]
    assert all(point["metrics"]["tokens_per_s"] <= base["metrics"]["tokens_per_s"] for point in (low, high))


def test_inspect_and_evaluate_use_same_fifo_and_window(tmp_path):
    from vlsr.design import inspect_config

    data = one_dram_access(tmp_path)
    data["hardware"] = {"extends": "fabric_hbm_hybrid_cache", "clock_domains": {"mode": "shared"}}
    data["options"]["estimate_range"] = False
    inspect = inspect_config(data)["fabric"]["memory"]["hbm"]
    normal = evaluate_config(data)["hardware"]["memory"]["hbm"]
    assert inspect["controller_pipeline"]["clock_crossing"] == normal["controller_pipeline"]["clock_crossing"]
    assert inspect["read_window"] == normal["read_window"]


def test_hbm_controller_clock_agrees_in_inspection_completion_and_console(tmp_path, capsys):
    import json

    from vlsr.design import inspect_config

    config = one_dram_access(tmp_path)
    config["hardware"]["clock_domains"] = {"domains": {
        "hbm_controller": {"members": ["controller:hbm"], "clock_ghz": 0.2},
    }}
    path = tmp_path / "design.json"
    output = tmp_path / "evaluated.json"
    path.write_text(json.dumps(config))
    inspected = inspect_config(path)
    pipe = next(row["controller_pipeline"] for row in inspected["memory"] if row["name"] == "hbm")
    assert pipe["clock_ghz"] == 0.2
    assert inspected["fabric"]["memory"]["hbm"]["controller_pipeline"] == pipe
    assert cli.main(["design", str(path), "--detail", "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    assert "hbm memory controller" in console and ") at 0.2 GHz." in console
    result = json.loads(output.read_text())
    assert result["hardware"]["memory"]["hbm"]["controller_pipeline"] == pipe
    op, = result["report"]["ops"]
    assert {row["component"]: row["clock_ghz"] for leg in op["memory_completion"]["paths"] for row in leg["stages"]
            if row["component"] in {"hbm controller request", "hbm controller response"}} == {
                "hbm controller request": 0.2, "hbm controller response": 0.2,
            }


def test_hbm3_refresh_requires_matching_organization():
    from vlsr.range_defaults import standard_dram

    hw = load_hw("fabric_hbm")
    level = next(tier for tier in hw.memory if tier.dram_timing)
    record = level.dram_timing
    matched = standard_dram(level)
    assert matched[0][1].startswith("JESD238A §6.3.2.5")
    assert record["refresh_mode"] == "all_bank"
    assert record["timings_ns"]["tRFC_all"] == 410
    mismatched = replace(level, dram_timing={**record, "organization": {
        **record["organization"], "banks_per_pseudochannel": 32,
    }})
    assert standard_dram(mismatched) is None


def test_lpddr5_refresh_requires_matching_device_density():
    from vlsr.range_defaults import standard_dram

    hw = load_hw("fabric_edge")
    level = next(tier for tier in hw.memory if tier.dram_timing)
    record = level.dram_timing
    assert record["technology"] == "lpddr5"
    assert record["timings_ns"]["tRFC_all"] == 280
    assert standard_dram(level)[0][1].startswith("JESD209-5C")
    mismatched = replace(level, dram_timing={**record, "instance_capacity_bytes": 1 << 30})
    assert standard_dram(mismatched) is None


def test_declared_fifo_preserves_user_timing_even_with_the_same_topology_source(tmp_path):
    data = one_dram_access(tmp_path)
    data["hardware"]["clock_domains"] = {"mode": "shared"}
    default = evaluate_config(data)["hardware"]["memory"]["hbm"]["controller_pipeline"]
    crossing = default["clock_crossing"]
    crossing["receiving_cycles"] = 2
    from vlsr.fabric_path_timing import timing_profiles

    crossing["source"] = timing_profiles()["clock_crossing"]["source"]
    del data["hardware"]["clock_domains"]
    data["hardware"]["tiers"][0]["controller_pipeline"] = default
    result = evaluate_config(data)
    selected = result["hardware"]["memory"]["hbm"]["controller_pipeline"]["clock_crossing"]
    assert selected == crossing
    assert all(term["target"]["kind"] != "crossing_phase" or term["target"]["name"] != "hbm"
               for term in result["estimate_range"]["terms"].values())


@pytest.mark.parametrize("staged", [False, True])
def test_fifo_assertion_replaces_the_nominal_phase_and_attribution(tmp_path, staged):
    data = one_dram_access(tmp_path)
    if staged:
        data["hardware"]["tiers"][0].update(staged_through=["sram"], staging_buffer_bytes={"sram": "1MiB"})
    path = "memory.hbm.controller_pipeline.clock_crossing.receiving_cycles"
    data["asserted"] = {path: {"value": 2, "source": "Stated local clock relation", "scope": "hbm"}}
    result = evaluate_config(data, detail=True)
    crossing = result["hardware"]["memory"]["hbm"]["controller_pipeline"]["clock_crossing"]
    assert crossing["receiving_cycles"] == 2
    assert crossing["source"] == "asserted (user): Stated local clock relation"
    assert result["results"]["asserted"][path]["derived_value"] == 2.5
    host_edge = ("controller:hbm", "link:logic_controller_to_bank")
    assert all(tuple(row["endpoints"]) != host_edge
               for row in result["constraints"]["clock_domains"]["crossings"])
    op, = result["report"]["ops"]
    assert "clock crossing " + " ↔ ".join(host_edge) not in op["terms_s"]
    fifo = {row["component"]: row["clock_ghz"] for path in op["memory_completion"]["paths"] for row in path["stages"]
            if row["component"] in {"hbm request clock crossing", "hbm response clock crossing"}}
    assert fifo == {"hbm request clock crossing": result["hardware"]["memory"]["hbm"]["controller_pipeline"]["clock_ghz"],
                    "hbm response clock crossing": crossing["host_clock_ghz"]}


def test_capture_keeps_a_changed_low_point_when_high_is_covered(tmp_path, monkeypatch):
    from vlsr.range_resolve import ResolvedTerm

    data = one_dram_access(tmp_path)
    data["options"]["estimate_range"] = {"terms": [
        term("device_first_beat", "hbm", 4, direction="read")]}
    original = ResolvedTerm.added

    def added(entry, point):
        # Exercise retention independently of the built-in phase cases.
        if entry.term.id == "test_term" and point == "high":
            return 0.0
        return original(entry, point)

    monkeypatch.setattr(ResolvedTerm, "added", added)
    estimate = evaluate_config(data)["estimate_range"]
    base, low, high = (estimate[key] for key in ("optimistic", "realistic_low", "realistic_high"))
    assert low["plan_id"] == base["plan_id"]
    assert 0 < low["metrics"]["tokens_per_s"] < base["metrics"]["tokens_per_s"]
    assert high["metrics"] == base["metrics"]


def test_reference_readme_lists_numeric_named_ranges_for_every_example():
    import importlib.util
    import re

    from vlsr.spec import load_yaml

    root = EXAMPLES.parent
    spec = importlib.util.spec_from_file_location("readme_ranges", root / "tools" / "readme_ranges.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    number = r"\d+(?:\.\d+)?(?:e[+-]\d+)?"
    rows, headers = {}, None
    for line in (root / "docs" / "REFERENCE.md").read_text().splitlines():
        if header := tool.HEADER.match(line):
            headers = [cell.strip() for cell in header.group(1).split("|")]
        elif match := tool.ROW.match(line):
            _, path, rest = match.groups()
            assert path not in rows
            values = [cell.strip() for cell in rest.split("|")]
            assert len(values) == len(headers)
            rows[path] = (tool.table_kind(headers), dict(zip(headers, values)))
    # The full-stack reference opts into HotSpot and is reported unverified until co-resident heat loads
    # have a joint thermal qualification, so it has no estimate row (README limitations say so).
    unverified = {"examples/design/fullstack_reference.yaml"}
    examples = {str(path.relative_to(root)) for group in ("design", "serving")
                for path in (EXAMPLES / group).glob("*.yaml")} - unverified
    # A product whose published inputs leave memory service incomplete gets a partial assessment, with no rates.
    partial = {path for path in examples - rows.keys() if evaluate_config(root / path)["kind"] == "partial"}
    assert rows.keys() == examples - partial
    assert rows["examples/design/power_delivery.yaml"][0] == "delivery"
    for path, (kind, values) in rows.items():
        graph = tool.op_graph(path)
        if kind == "delivery":
            for header in tool.DELIVERY:
                assert re.fullmatch(number, values[header]), (path, header)
            assert values["Workload"] == tool.workload_text(graph)
            continue
        # A tokens/s row runs a language model; a single op graph reports calls/s and names its graph.
        assert (graph is None) == (kind == "model"), path
        unit = "tokens/s" if kind == "model" else "calls/s"
        if kind == "kernel":
            assert values["Workload"] == tool.workload_text(graph)
        optimistic, realistic = values[f"Optimistic {unit}"], values[f"Realistic {unit}"]
        if load_yaml(root / path).get("options", {}).get("estimate_range") is False:
            assert (optimistic, realistic) == ("Disabled", "Disabled")
            continue
        if path == "examples/design/wafer_decode.yaml":
            wafer = evaluate_config(root / path)
            assert wafer["results"]["thermal_checked"] is True
            if hotspot.available():
                assert wafer["constraints"]["thermal"]["status"] == "within modeled junction limit"
                assert wafer["constraints"]["thermal"]["margin_c"] > 0
            else:
                assert wafer["constraints"]["thermal"]["status"] == "unchecked"
            if accelforge_available():  # the documented rates come from the default mapper, AccelForge
                assert (optimistic, realistic) == tool._range(wafer["estimate_range"], 1)
            # The KR4 board lanes carry labeled engineering estimates of traffic energy and standby.
            assert not {"links.fabric_between.energy_pj_per_bit", "links.fabric_between.leakage_w_per_lane"} & set(
                wafer["constraints"]["thermal"].get("missing") or ())
            lane = wafer["hardware"]["link_circuits"]["fabric_between"]["complete_link_estimate"]
            assert lane["classification"] == "engineering estimate"
            assert set(lane["applied"]) == {"energy_pj_per_bit", "leakage_w_per_lane"}
            assert all(value > 0 for value in lane["applied"].values())
        if optimistic == "unavailable":
            # Only a withheld rate in the actual evaluation can justify an unavailable table entry.
            result = evaluate_config(root / path)
            estimate = result["estimate_range"]
            assert estimate["optimistic"]["metrics"].get("tokens_per_s") is None
            assert estimate["optimistic"]["feasible"] is not False
            assert (optimistic, realistic) == tool._range(estimate, graph["tokens_per_step"] if graph else 1)
            continue
        assert re.fullmatch(number, optimistic)
        if " / " in realistic:
            match = re.fullmatch(f"({number}) low / ({number}) high", realistic)
            assert match
            low, high = map(float, match.groups())
            assert 0 < high <= low <= float(optimistic)
        else:
            assert re.fullmatch(number, realistic)
            assert 0 < float(realistic) <= float(optimistic)
    if not accelforge_available():
        return
    example = "examples/design/causal_attention.yaml"
    per_call = tool.op_graph(example)["tokens_per_step"]
    estimate = evaluate_config(root / example)["estimate_range"]
    values = rows[example][1]
    assert values["Optimistic calls/s"] == f"{estimate['optimistic']['metrics']['tokens_per_s'] / per_call:.6g}"
    if "realistic" in estimate:
        assert values["Realistic calls/s"] == f"{estimate['realistic']['metrics']['tokens_per_s'] / per_call:.6g}"
    else:
        low, high = (estimate[f"realistic_{arm}"]["metrics"]["tokens_per_s"] / per_call for arm in ("low", "high"))
        assert values["Realistic calls/s"] == f"{low:.6g} low / {high:.6g} high"
