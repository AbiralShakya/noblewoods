"""End-to-end checks for named pool schedules and physical data transfer costs."""

import json
import math
from pathlib import Path

import pytest

from model_fixtures import integration_mapper
from thermal_boundary import assert_assumed_boundary

from vlsr.backends import hotspot
from vlsr.clock_domains import COMPONENT_PREFIX
from vlsr.design import evaluate_config
from vlsr.mappers.accelforge import accelforge_available
from vlsr.serving_thermal import ISOLATED_ENERGY_BASIS
from vlsr.ir import Access, Op, Tensor, Workload
from vlsr.run import load_hw, save_workload
from priced_inputs import bonded_dram_assertion, priced, standby_assertion


pytestmark = pytest.mark.usefixtures("board_test_transport", "compact_package_mesh", "hotspot_default", "int8_formats")


def _stage_thermals(result):
    thermal = []
    for row in result["stages"]:
        if row["calls_per_request"]:
            constraints = row["constraints"]
            profiles = constraints.get("branches", {}).values() or (constraints,)
            thermal.extend(profile.get("thermal") for profile in profiles)
    return thermal


def _assumed_boundary(result):
    """Joint heat is not solved, so the design publishes under the stated JESD51 package boundary."""
    stages = _stage_thermals(result)
    assert_assumed_boundary(result["thermal"], stages)
    assert result["results"]["feasible"] is True
    assert result["results"]["metrics_scope"] == "assumed package boundary"
    if "simulation" in result:
        joint = result["simulation"]["joint_thermal"]
        assert_assumed_boundary(joint, stages)
        assert joint["request_energy_basis"] == ISOLATED_ENERGY_BASIS
        assert "request_energy_unavailable_reason" not in joint


PRECISION = {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"}


@pytest.fixture
def model(tmp_path):
    config = {
        "model_type": "llama",
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "vocab_size": 1024,
        "max_position_embeddings": 128,
        "eos_token_id": 2,
        "torch_dtype": "bfloat16",
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    path = tmp_path / "transformer.json"
    path.write_text(json.dumps(config))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "</s>": 2}}}))
    return str(path)


_HBM_PRESETS = {"fabric_hbm", "fabric_hbm_in_package", "fabric_hbm_hybrid_cache", "fabric_speculative"}


def hardware(name="fabric_hbm", ranks=1, *, rails=None):
    """The preset with the scoped test inputs it leaves unresolved (priced_inputs): synthetic HBM
    array rails, and the synthetic board transport with zero idle between packages."""
    system = {"packages": ranks, "chips_per_package": 1}
    if ranks == 1:
        system["between"] = None
    elif ranks == 2:
        system["between"] = {"links_per_chip": 1}
    rails = name in _HBM_PRESETS if rails is None else rails
    return priced({"extends": name, "system": system}, rails=rails, transport=ranks > 1)


def _sram_hardware(ranks=1):
    """Use the preset's sourced SRAM tier for priced serving tests."""
    return {**hardware(ranks=ranks, rails=False), "tiers": [
        {"name": "hbm", "_delete": True},
        {"name": "sram", "auto_classes": ["activation", "kv_cache", "recurrent_state", "weight", "embedding_table"]},
    ]}


def unknown_array_energy(tier, rails=None):
    """Request unknown DRAM array energy for ``tier``: a circuit with no terms opts out of the estimate."""
    return {f"memory.{tier}.dram_circuit": {
        "scope": f"memory.{tier}", "value": {} if rails is None else {"rails_v": rails},
        "source": "No array energy characterization for this device."}}


def stage(model, name, pool, phase, tp=1):
    return {
        "name": name, "pool": pool,
        "workload": {"model": model, "phase": phase, "batch": 2, "context": 16,
                     "precision": PRECISION, "parallelism": {"tp": tp}},
    }


def link():
    return {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 20, "length_mm": 100}


def assert_published_boundary(result):
    """Joint schedule heat is unsolved, so the rates publish under the stated JESD51 package boundary."""
    from vlsr.serving_thermal import ASSUMED_BOUNDARY

    stage_thermals = _stage_thermals(result)
    records = [result["thermal"]] + ([result["simulation"]["joint_thermal"]] if result.get("simulation") else [])
    for thermal in records:
        assert thermal["model"] == "hotspot"
        assert thermal["status"] == "assumed package boundary" and thermal["assumed"] is True
        unsolved, boundary = thermal["scope"].rsplit(" Assumed", 1)
        assert "not solved jointly" in unsolved and boundary == " standard package boundary."
        for condition in ("board", "environment", "schedule"):
            assert thermal["conditions"][condition] == ASSUMED_BOUNDARY["conditions"][condition]
        assert "JESD51-7" in thermal["conditions"]["board"]
        assert "JESD51-2A" in thermal["conditions"]["environment"]
        assert [ref.split(",")[0] for ref in thermal["references"]] == [
            "JEDEC JESD51-2A", "JEDEC JESD51-7", "JEDEC JESD51"]
        assert thermal["effect"] == ASSUMED_BOUNDARY["effect"]
        margins = [row["margin_c"] for row in stage_thermals if isinstance(row.get("margin_c"), (int, float))]
        if margins:
            # Each pool's package is solved at its steady point and publication rests on its junction margin.
            assert all(row["status"] == "within modeled junction limit" for row in stage_thermals)
            assert thermal["conditions"]["package"] == ASSUMED_BOUNDARY["conditions"]["package"]
            assert thermal["min_stage_margin_c"] == min(margins) > 0
        else:
            # The design excludes the thermal term: no package is solved and no junction margin is claimed.
            assert all(row["status"] == "counterfactual: thermal excluded" for row in stage_thermals)
            assert "min_stage_margin_c" not in thermal and "default_assumptions" not in thermal
    assert result["results"]["feasible"] is True and result["results"]["feasibility_status"] == "feasible"
    assert all(row["feasible"] is True for row in result["stages"])
    # Nothing is withheld for heat, so no nominal record stands beside the published one.
    assert not {key for key in result["results"] if key.startswith("nominal_")}
    if result.get("simulation"):
        assert "nominal_candidates" not in result["simulation"] and "nominal_best" not in result["simulation"]
    assert result["results"]["tokens_per_s"] > 0
    assert result["results"]["tokens_per_j"] is not None, {
        row.get("name", index): row.get("constraints", {}).get("metric_coverage", {})
        for index, row in enumerate(result["stages"])
    }
    assert result["results"]["tokens_per_j"] > 0


def _adapter_service(adapter, payload, *, receive=False, service_factor=1.0):
    """Independent one-message service from the installed carrier and clock geometry."""
    carrier = payload / adapter["bandwidth_bytes_per_s"] if adapter["lane_count"] else 0.0
    elapsed = carrier + adapter["latency_s"] if adapter["lane_count"] else 0.0
    stream = 0.0
    for crossing in adapter.get("handoffs", ()):
        words = math.ceil(payload / crossing["word_bytes"])
        groups = math.ceil(words / crossing["parallel_words"])
        source, target = crossing["source_ghz"], crossing["destination_ghz"]
        if crossing["style"] == "pipelined_async_fifo":
            receiver = source if receive else target
            fill = (crossing["synchronizer_stages"] + 1.5) / receiver / 1e9
            beat = 1 / (min(source, target) * crossing["saturation_fraction"]) / 1e9
            elapsed += service_factor * fill
            stream = max(stream, (groups - (not adapter["lane_count"])) * beat * service_factor, carrier)
        else:
            assert crossing["style"] == "four_phase_handshake"
            period = crossing["service_cycles_each_side"] * (1 / source + 1 / target) / 1e9
            elapsed += groups * (service_factor * period)
    return elapsed + max(0.0, stream - carrier), stream


@pytest.mark.parametrize("external_clock", [0.4, 0.5])
@pytest.mark.usefixtures("isolated_thermal")
def test_serving_adapter_reports_priced_handoff_evidence_and_sensitivity(model, tmp_path, capsys, external_clock):
    from vlsr.cli import main

    prefill = stage(model, "prepare", "west", "prefill")
    decode = stage(model, "generate", "east", "decode")
    for row in (prefill, decode):
        row["workload"]["batch"] = 1
    handshake = {"crossing": "four_phase_handshake"}
    config = {
        "pools": {"west": {"hardware": {**_sram_hardware(), "clock_domains": handshake}},
                  "east": {"hardware": {**_sram_hardware(), "clock_domains": handshake}}},
        "stages": [prefill, decode],
        "links": {"pipe": {**link(), "transfer_clock_ghz": external_clock}},
        "transfers": [{"from": "prepare", "to": "generate", "tensor": "kv_cache", "link": "pipe", "overlap": True}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2, "prefill_fraction": 1.0}},
    }
    design, output = tmp_path / "serving.json", tmp_path / "result.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    evaluated = json.loads(output.read_text())
    transfer, = evaluated["transfers"]
    adapters = [transfer[f"{side}_adapter"] for side in ("source", "target")]
    assert adapters[0]["external_clock_ghz"] == external_clock
    model = transfer["adapter_clock_handoff"]
    handoffs = [{**handoff, **visit} for side, adapter in zip(("source", "target"), adapters, strict=True)
                for handoff, visit in zip(adapter["handoffs"], model["visits"][side], strict=True)]
    assert len(handoffs) == 4 and transfer["messages_per_call"] == 1
    switching = 0.0
    for row in handoffs:
        assert row["kind"] == "default_assumption" and row["source_class"] == "local_characterization"
        assert row["width_extrapolated"] and row["word_bytes"] > 8
        assert row["words"] == math.ceil(transfer["bytes_per_call"] / row["word_bytes"])
        periods = 1 / row["source_ghz"] + 1 / row["destination_ghz"]
        busy = math.ceil(row["words"] / row["parallel_words"]) * row["service_cycles_each_side"] * periods * 1e-9
        energy = row["words"] * row["send_pj"] * 1e-12
        assert row["seconds_per_call"] == pytest.approx(busy)
        assert row["dynamic_j_per_call"] == pytest.approx(energy, abs=0)
        assert f"{row['word_bytes']} B/word · extrapolated width" in console
        switching += energy
    installed_idle = math.fsum(row["leakage_w"] + row["idle_clock_w"] for row in handoffs)
    model_rows = {row["path"]: row for row in model["default_assumptions"]}
    time = transfer["seconds_per_call"]
    occupied = time - transfer["wire_completion_delay_s_per_request"] / transfer["calls_per_request"]
    energy = transfer["energy_j_per_request"] / transfer["calls_per_request"]
    payload = transfer["bytes_per_call"]
    assert transfer["overlap"] and "adapter_stream_overlap_s_per_request" not in transfer
    endpoint_standby = [
        math.fsum((transfer[f"{side}_clock_j_per_request"], transfer[f"{side}_board_standby_j_per_request"]))
        / transfer[f"{side}_copy_s_per_request"] for side in ("source", "target")
    ]
    for arm, change in (("lower", -0.5), ("upper", 0.5)):
        service = model_rows["adapter_clock_handoff.word_service"]["sensitivity"][arm]
        power = model_rows["adapter_clock_handoff.power"]["sensitivity"][arm]
        width = model_rows["adapter_clock_handoff.width_extrapolation"]["sensitivity"][arm]
        service_deltas = [
            _adapter_service(adapter, payload, receive=receive, service_factor=1 + change)[0]
            - _adapter_service(adapter, payload, receive=receive)[0]
            for adapter, receive in zip(adapters, (False, True), strict=True)
        ]
        extra = math.fsum(service_deltas)
        # Full-leg subtraction can lose a few bits across equivalent period orders.
        # A relative bound on the perturbation itself still requires its sign and magnitude.
        assert service["seconds_per_call_change_fraction"] == pytest.approx(extra / time, rel=1e-12, abs=0)
        assert f"transfer time {service['seconds_per_call_change_fraction']:+.2%}" in console
        adapter_idle_w = math.fsum(adapter["idle_w"] for adapter in adapters)
        extra_j = math.fsum(delta * (adapter_idle_w + watts)
                            for delta, watts in zip(service_deltas, endpoint_standby, strict=True))
        assert service["energy_j_per_call_change_fraction"] == pytest.approx(extra_j / energy, rel=1e-12, abs=0)
        assert f"energy {service['energy_j_per_call_change_fraction']:+.2%}" in console
        # Reconstructing occupancy by subtracting the wire delay can round differently.
        assert power["energy_j_per_call_change_fraction"] == pytest.approx(
            change * (switching + installed_idle * occupied) / energy, rel=1e-12, abs=0)
        assert power["installed_standby_w_change"] == change * installed_idle
        assert width["seconds_per_call_change_fraction"] == service["seconds_per_call_change_fraction"]
        assert f"energy {power['energy_j_per_call_change_fraction']:+.2%}" in console
    assert "Pre-layout Nangate45 clock handoff estimate" in console
    assert "Adapter clock sensitivity" in console
    assert main(["design", str(design), "--inspect", "--json-out", str(output)]) == 0
    inspection = capsys.readouterr().out
    assert "extrapolated width" in inspection and "Mapped cell-clock limit" in inspection
    inspected = json.loads(output.read_text())
    area_key = "available_cell_area_mm2"
    for pool, adapter in zip(("west", "east"), adapters, strict=True):
        declared = inspected["links"]["pipe"]["endpoints"][pool]
        assert {key: value for key, value in adapter.items() if key != area_key} == {
            key: value for key, value in declared.items() if key != area_key}
        evaluated_pool = evaluated["hardware"]["pools"][pool]
        inspected_pool = inspected["pools"][pool]
        handoff_areas = []
        for record, pool_report in ((adapter, evaluated_pool), (declared, inspected_pool)):
            die, = (die for die in pool_report["fabric"]["dies"] if die["name"] == record["host"])
            budget = die["placement_budget"]
            assert record[area_key] == die["area_mm2"] - budget["die_used_mm2"]
            handoff_areas.append(budget["clock_handoffs_mm2"])
        # A mapped die can reserve less crossing area than the inspected upper bound.
        assert adapter[area_key] - declared[area_key] == pytest.approx(handoff_areas[1] - handoff_areas[0], abs=1e-12)
    installed = inspected["links"]["pipe"]["endpoints"]["west"]["handoffs"]
    assert all(row["kind"] == "default_assumption" and row["width_extrapolated"] for row in installed)


def _one_message_fifo_service(transfer, wire):
    """A shared stream occupies the slowest link or endpoint, plus serial fill."""
    assert transfer["messages_per_call"] == 1
    payload = transfer["bytes_per_call"]
    ends = {side: _adapter_service(transfer[f"{side}_adapter"], payload, receive=side == "target")
            for side in ("source", "target")}
    assert all(stream > 0 for _, stream in ends.values())
    hold = max(wire, *(stream for _, stream in ends.values()))
    for side, (_, stream) in ends.items():
        assert transfer[f"{side}_wire_block_s_per_batch"] == pytest.approx(
            (hold - stream) * transfer["calls_per_batch"], rel=1e-12, abs=0)
    credit = sum(elapsed for elapsed, _ in ends.values()) - sum(
        elapsed - stream for elapsed, stream in ends.values())
    assert credit > 0
    assert transfer["adapter_stream_overlap_s_per_batch"] == pytest.approx(
        credit * transfer["calls_per_batch"], rel=1e-12, abs=0)
    return hold, credit, ends


def _width_one_handoff(model, *, pool_hardware=hardware):
    stages = [stage(model, "prime", "north", "prefill", tp=2), stage(model, "step", "south", "decode", tp=2)]
    for row in stages:
        row["workload"].update(batch=1)
        row["workload"].pop("context")
        row["workload"].pop("precision")
    return {
        "pools": {name: {"hardware": pool_hardware(ranks=2)} for name in ("north", "south")},
        "stages": stages,
        "links": {"wire": {"attachment": "test_board_transport", "length_mm": 100, "lanes": 1, "lane_gbps": 10}},
        "transfers": [{"from": "prime", "to": "step", "tensor": "kv_cache", "link": "wire", "overlap": False}],
        "options": {"exclude_terms": ["thermal"]},
        "schedule": {
            "policy": "pipeline", "requests": {"context_policy": "growing"},
            "slo": {"ttft_s": 1, "tpot_s": 1},
            "simulation": {"duration_s": 0.005, "arrival_rates_rps": [2000],
                           "arrival_process": "regular", "max_batch_size": 1},
        },
    }


# The HBM attachment's analog PHY completion is unpublished, which leaves service timing conditional
# and withholds the simulation's best point; the fixture supplies synthetic completion timing.
@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("characterized_test_fabric")
@pytest.mark.parametrize("include_decode", [False, True])
def test_terminal_prefill_reserves_only_reachable_kv(model, include_decode):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "vocab_size": 128}))
    cfg = _width_one_handoff(model)
    cfg["pools"]["south"]["hardware"]["tiers"] = [
        {"name": "sram", "size": "4KiB", "regions": 1, "active_banks_per_region": 1}]
    cfg["pools"]["south"]["placement"] = [{"class": "kv_cache", "level": "sram"}]
    mix = [{"name": "terminal", "prompt_tokens": 40, "output_tokens": 1}]
    if include_decode:
        mix.append({"name": "continued", "prompt_tokens": 4, "output_tokens": 2})
    cfg["schedule"]["requests"].update(mix=mix, prompt_chunk_tokens=16)
    # Five regular arrivals with a drain interval after the final arrival.
    cfg["schedule"]["simulation"].update(duration_s=0.049, arrival_rates_rps=[100])
    result = evaluate_config(cfg, detail=True)
    # Repeated prefill/decode/idle heat is not solved jointly: published under the assumed boundary.
    _assumed_boundary(result)
    assert result["results"]["token_kind"] == "output"
    assert result["results"]["tokens_per_request"] == (1.5 if include_decode else 1)
    rows = {row["name"]: row for row in result["stages"]}
    assert set(rows) == ({"prime", "step"} if include_decode else {"prime"})
    cohorts = result["schedule"]["request_distribution"]["cohorts"]
    terminal = next(row for row in cohorts if "terminal" in row["counts"])
    assert terminal["decode_calls"] == 0 and terminal["peak_decode_context"] is None
    assert terminal["link_seconds"] == {}
    assert "south" not in terminal["pool_seconds"]
    if include_decode:
        assert rows["step"]["representative_cohort"] == {"continued": 1}
        assert rows["step"]["calls_per_request"] == 0.5
        assert result["transfers"][0]["calls_per_request"] == 0.5
        assert result["schedule"]["shared_pool_capacity"]["south"]["sram"]["persistent_bytes"] == 640
    else:
        assert result["transfers"] == []
        assert "south" not in result["schedule"]["shared_pool_capacity"]
    candidate, = result["simulation"]["candidates"]
    assert result["simulation"]["best"] == candidate
    assert ("pool:south" in candidate["peak_resident_requests_per_replica"]) == include_decode
    assert candidate["arrivals"] == candidate["completed_requests"] == 5
    assert candidate["censored_requests"] == 0
    if not include_decode:
        assert candidate["output_emissions_by_stage"] == {"prime": 5}


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_transfer_stage_identity_is_independent_of_user_stage_names(model):
    cfg = _width_one_handoff(model)
    for pool in cfg["pools"].values():
        pool["hardware"] = _sram_hardware(ranks=2)
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 8, "output_tokens": 2}], prompt_chunk_tokens=4)
    ordinary = evaluate_config(cfg)
    collision = "link:wire:read"
    cfg["stages"][0]["name"] = cfg["transfers"][0]["from"] = collision
    renamed = evaluate_config(cfg)
    assert ordinary["results"] == renamed["results"]
    assert ordinary["latency"] == renamed["latency"]
    _assumed_boundary(ordinary)
    _assumed_boundary(renamed)
    first, = ordinary["simulation"]["candidates"]
    second, = renamed["simulation"]["candidates"]
    for field in ("batch_width_counts_by_stage", "batch_calls_by_stage",
                  "output_emissions_by_stage", "inactive_positions_by_stage"):
        assert second[field].pop(f"{collision} (transfer)") == first[field].pop(collision)
        assert second[field].pop(collision) == first[field].pop("prime")
    assert first == second


def test_chunked_cohort_hands_off_only_continuing_prefixes(model):
    cfg = _width_one_handoff(model)
    for row in cfg["stages"]:
        row["workload"].pop("batch")
    cfg["schedule"].pop("simulation")
    cfg["schedule"]["requests"].update(
        mix=[{"name": "terminal", "prompt_tokens": 40, "output_tokens": 1},
             {"name": "continued", "prompt_tokens": 4, "output_tokens": 2}],
        batches=[{"width": 2, "counts": {"terminal": 1, "continued": 1}}],
        prompt_chunk_tokens=16,
    )
    result = evaluate_config(cfg)
    cohort, = result["schedule"]["request_distribution"]["cohorts"]
    assert cohort["padded_prompt_tokens"] == 40
    assert cohort["peak_decode_context"] == 5
    assert cohort["decode_calls"] == 1
    assert cohort["padded_decode_positions"] == cohort["active_decode_positions"] == 1
    handoff, = result["transfers"]
    assert handoff["bytes_per_call"] == 4 * 2 * 2 * 16 * 2 * 2  # positions, layers, heads, width, K/V, BF16
    distribution = result["schedule"]["request_distribution"]
    demand = distribution["busy_seconds_per_batch_by_class"]
    wire = handoff["bytes_per_call"] / handoff["bandwidth_bytes_per_s"]
    hold, _, endpoints = _one_message_fifo_service(handoff, wire)
    assert demand["link wire"] == pytest.approx({"continued": hold, "terminal": 0})
    assert distribution["busy_fraction_by_class"]["link wire"] == {"continued": 1, "terminal": 0}
    assert demand["pool south"]["terminal"] == 0
    decode = result["stages"][1]["service_seconds_per_batch"]
    assert distribution["padding_busy_seconds_per_batch"]["pool south"] == pytest.approx(decode / 2)
    target_block = hold - endpoints["target"][1]
    source_block = hold - endpoints["source"][1]
    prefill = result["stages"][0]["service_seconds_per_batch"]
    assert 0 < target_block < hold
    assert demand["pool south"]["continued"] == pytest.approx(
        decode / 2 + handoff["target_copy_s_per_batch"] + target_block, rel=1e-12, abs=0)
    assert demand["pool north"]["terminal"] == pytest.approx(prefill / 2, rel=1e-12, abs=0)
    assert demand["pool north"]["continued"] == pytest.approx(
        prefill / 2 + handoff["source_copy_s_per_batch"] + source_block, rel=1e-12, abs=0)
    for kind in ("pool", "link"):
        for name, seconds in result["schedule"][f"{kind}_seconds_per_batch"].items():
            resource = f"{kind} {name}"
            assert sum(demand[resource].values()) + distribution["padding_busy_seconds_per_batch"].get(
                resource, 0) == pytest.approx(seconds, rel=1e-12)

    # Multiple continuing classes share the coalesced legs by payload, not by head count.
    cfg["schedule"]["requests"]["mix"][0] = {"name": "terminal", "prompt_tokens": 16, "output_tokens": 3}
    changed = evaluate_config(cfg)["schedule"]["request_distribution"]
    assert changed["busy_fraction_by_class"]["link wire"] == pytest.approx({"continued": 0.2, "terminal": 0.8})

    # A divided cohort needs an explicit uniform placement of its continuing rows.
    for row in cfg["stages"]:
        row["workload"]["parallelism"] = {"dp": 2}
    with pytest.raises(ValueError, match=r"schedule.requests.batches.*parallelism.dp"):
        evaluate_config(cfg)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize("overlap", [True, False])
def test_public_saturation_matches_width_one_kv_admission(model, tmp_path, capsys, overlap, integration_mapper):
    from vlsr.cli import main

    cfg = _width_one_handoff(model, pool_hardware=_sram_hardware)
    cfg["options"] = {"mapper": integration_mapper}
    cfg["links"]["wire"]["lane_gbps"] = 0.25
    cfg["transfers"][0]["overlap"] = overlap
    cfg["schedule"]["requests"]["mix"] = [{"prompt_tokens": 8, "output_tokens": 1}]
    path, output = tmp_path / "schedule.json", tmp_path / "result.json"
    rates = []
    for policy, duration, warmup in (("pipeline", 0.02, 0.005), ("sequential", 0.04, 0.015)):
        cfg["schedule"]["policy"] = policy
        cfg["schedule"]["simulation"].update(arrival_rates_rps=[50_000], duration_s=duration, warmup_s=warmup)
        path.write_text(json.dumps(cfg))
        assert main(["design", str(path), "--json-out", str(output)]) == 0
        result = json.loads(output.read_text())
        console = capsys.readouterr().out
        prefill, decode = [row["service_seconds_per_request"] for row in result["stages"]]
        transfer, = result["transfers"]
        wire = 8 * 2 * 2 * 16 * 2 * 2 / (0.25e9 / 8)  # positions, layers, heads, width, K/V, BF16
        hold, credit, adapters = _one_message_fifo_service(transfer, wire)
        assert transfer["link_seconds_per_request"] == pytest.approx(hold, rel=1e-12, abs=0)
        source = transfer["source_copy_s_per_request"]
        target = transfer["target_copy_s_per_request"]
        completion = transfer["latency_s"]
        serial_handoff = source + wire + completion + target
        streamed_handoff = source + hold + completion + target - credit
        assert streamed_handoff < serial_handoff
        assert transfer["seconds_per_request"] == pytest.approx(streamed_handoff, rel=1e-12, abs=0)
        # The first slot pair is acquired at source read. After the write the
        # next prompt and current decode can run together. Both must complete
        # before the following handoff. Dispatch and analytical saturation
        # stream both FIFO adapters with the wire, and each streaming pool stays
        # engaged for the shared stream.
        period = streamed_handoff + max(prefill, decode)
        busy = {"pool:north": prefill + source - adapters["source"][1] + hold,
                "pool:south": decode + target - adapters["target"][1] + hold, "link:wire": hold}
        # Analytical saturation charges the same busy time: a streaming pool is
        # held for its message's wire hold with or without overlap.
        expected_interval = (max(busy.values()) if policy == "pipeline" else
                             prefill + streamed_handoff + decode)
        assert_published_boundary(result)
        assert "Thermal boundary [assumed]" in console
        nominal_rate = result["results"]["tokens_per_s"]
        assert nominal_rate == pytest.approx(1 / expected_interval)
        simulation = result["simulation"]
        held = [] if overlap else ["pool:north", "pool:south"]
        assert simulation["admission"]["handoff"]["wire_holds"] == held
        assert simulation["admission"]["handoff"]["stream_holds"] == ([] if held else ["pool:north", "pool:south"])
        assert "KV slots per replica  pool:north 1, pool:south 1" in console
        candidate, = simulation["candidates"]
        assert candidate["peak_resident_requests_per_replica"] == {"pool:north": 1, "pool:south": 1}
        assert candidate["peak_resident_requests_per_replica"] == simulation["admission"]["slots_per_replica"]
        measured = duration - warmup
        assert abs(candidate["emitted_output_tokens"] - measured / period) <= 1
        rates.append(candidate["output_tokens_per_s"])
        for name, seconds in busy.items():
            assert abs(candidate["resource_busy_seconds"][name] - measured / period * seconds) <= seconds
            assert candidate["resource_utilization"][name] <= 1
        assert all(set(counts) == {"1"} for counts in candidate["batch_width_counts_by_stage"].values())
        assert candidate["emitted_output_tokens"] == candidate["output_emissions_by_stage"]["step"]
        assert candidate["arrivals"] == pytest.approx(50_000 * measured, abs=1)
        assert candidate["arrivals"] == candidate["completed_requests"] + candidate["censored_requests"]
        assert candidate["slo_output_tokens_per_s"] == candidate["completed_requests"] / measured
        assert candidate["slo_attainment"] == candidate["completed_requests"] / candidate["arrivals"]
        assert candidate["completed_requests"] < candidate["emitted_output_tokens"]
        if policy == "pipeline":
            assert candidate["output_tokens_per_s"] < nominal_rate
        else:
            # Dispatch overlaps the next prompt with the current decode, which the
            # sequential nominal interval does not.
            assert period < expected_interval
            assert candidate["output_tokens_per_s"] > nominal_rate
    assert rates[0] == pytest.approx(rates[1], abs=1 / 0.015 + 1 / 0.025)


@pytest.mark.parametrize("evidence", [pytest.param("sram", marks=pytest.mark.skipif(
    not hotspot.available(), reason="HotSpot not installed")), "estimated-dram", "missing-dram-evidence"])
def test_kv_handoff_charges_endpoint_copies_and_matches_graph_denominators(model, evidence, capsys, monkeypatch):
    from vlsr import serving
    from vlsr.cli import _print_serving_result

    ledgers = {}
    record = serving.copy_energy_parts

    def recorded_parts(hw, level, accesses, backend, missing):
        # Pass through, keeping the last priced copy of each pool's tier.
        accesses = list(accesses)
        rows = list(record(hw, level, accesses, backend, missing))
        if any(traffic.bytes for traffic in accesses):
            ledgers[hw.name, level.name] = (accesses, rows)
        yield from rows

    monkeypatch.setattr(serving, "copy_energy_parts", recorded_parts)

    source, target = stage(model, "prompt", "west", "prefill"), stage(model, "decode", "east", "decode")
    for spec in (source, target):
        spec["workload"]["context"] = 3
    characterized = evidence == "sram"
    west = _sram_hardware() if characterized else hardware()
    east = _sram_hardware() if characterized else hardware("fabric_direct_dram")
    if evidence == "missing-dram-evidence":
        # An array circuit that states only its rails requests unknown array energy instead of the estimate.
        east["asserted"] = {**east.get("asserted", {}), **unknown_array_energy(
            "dram", {"VDDC": 1.1, "VDDQ": 1.1, "VDDQL": 0.4, "VPP": 1.8})}
    if characterized:
        west["tiers"].append({"name": "local", "classes": ["kv_cache"]})
        east["tiers"].append({"name": "local", "_delete": True})
    source_level = "local" if characterized else "hbm"
    target_level = "sram" if characterized else "dram"
    source["placement"] = [{"class": "kv_cache", "level": source_level}]
    target["placement"] = [{"class": "kv_cache", "level": target_level}]
    data = {
        "pools": {"west": {"hardware": west, "replicas": 2}, "east": {"hardware": east}},
        "stages": [source, target],
        "links": {"pipe": link()},
        "transfers": [{"from": "prompt", "to": "decode", "tensor": "kv_cache", "link": "pipe", "overlap": True}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "prefill_fraction": 0.5}},
        "options": {"floor_boundary": {"resources": {f"memory:{source_level}": {"write_credit_bytes": 16}}}},
    }
    for pool in data["pools"].values():
        pool["hardware"]["clock_domains"] = {"mode": "shared"}
    result = evaluate_config(data)
    transfer, = result["transfers"]
    # Two layers, two queues, three positions, two KV heads of width 16, K and V, BF16.
    bytes_per_layer = 2 * 3 * 2 * 16 * 2 * 2
    payload = 2 * bytes_per_layer
    assert transfer["bytes_per_call"] == payload
    assert transfer["link_seconds_per_request"] == pytest.approx(
        payload / transfer["bandwidth_bytes_per_s"] * 0.5)
    assert transfer["seconds_per_request"] == pytest.approx(
        transfer["source_copy_s_per_request"] + transfer["target_copy_s_per_request"]
        + transfer["link_seconds_per_request"] + transfer["latency_s"] * 0.5)
    assert transfer["link_energy_j_per_request"] == pytest.approx(payload * 8 * transfer["energy_pj_per_bit"] * 1e-12 * 0.5)
    report = result["results"]
    if evidence == "missing-dram-evidence":
        missing = "memory.dram.energy_pj_per_bit"
        assert transfer["target_buffer_j_per_request"] is None
        assert missing in transfer["missing_energy"]["target"]
        assert transfer["memory_completion"]["status"] == "incomplete"
        assert transfer["memory_completion"]["missing"]
        assert f"transfers.prompt.decode.target.{missing}" in report["metric_coverage"]["request_energy"]
        assert report["feasible"] is True
        assert report["energy_j_per_request"] is report["tokens_per_j"] is None
        interval = result["schedule"]["throughput_interval_s"]
        assert report["tokens_per_s"] == pytest.approx(report["tokens_per_request"] / interval)
        _print_serving_result(result)
        assert "tokens/s (output tokens) | energy unavailable" in capsys.readouterr().out
        return
    if evidence == "estimated-dram":
        from vlsr.dram_timing import controller_burst_bytes

        # The labeled DRAM current estimates price each copy from its own components. The array charge is
        # column energy per bit plus one page open per opened row. Background current is excluded from both:
        # the estimate subtracts it, and board standby charges it once per occupied second.
        assert not transfer.get("missing_energy")
        for side, fixture, name, direction, preset in (
                ("source", west, source_level, "read", "fabric_hbm"),
                ("target", east, target_level, "write", "fabric_direct_dram")):
            tier = next(level for level in load_hw(fixture).memory if level.name == name)
            per_bit = tier.energy_pj_per_bit if direction == "read" else tier.write_energy_pj_per_bit
            assert per_bit > 0 and tier.activation_energy_pj_per_page > 0
            accesses, rows = ledgers[preset, name]
            # One K and one V slice of 768 B per rank; each opens three rows.
            assert [traffic.bytes for traffic in accesses] == [payload / 2, payload / 2]
            assert [getattr(traffic, f"{direction}_bytes") for traffic in accesses] == [payload / 2] * 2
            array_pj = payload / 2 * 8 * per_bit + 3 * tier.activation_energy_pj_per_page
            burst_pj = tier.controller_pipeline["activity_pj_per_burst"][direction]
            controller_pj = payload / 2 / controller_burst_bytes(tier) * burst_pj
            assert [value for component, _, value in rows if component == "memory"] == pytest.approx(
                [array_pj] * 2, rel=1e-12)
            assert [value for component, _, value in rows if component == "controller"] == pytest.approx(
                [controller_pj] * 2, rel=1e-12)
            # The remaining charges are the request and data wires of the route, all positive.
            assert {component for component, _, value in rows} == {"memory", "controller", "request", "link"}
            assert all(value > 0 for _, _, value in rows)
            # Half the requests carry a prefill handoff: the copy charges exactly its ledger, nothing more.
            assert transfer[f"{side}_buffer_j_per_request"] == pytest.approx(
                0.5 * math.fsum(value for _, _, value in rows) * 1e-12, rel=1e-12, abs=0)
        assert transfer["source_buffer_j_per_request"] > payload * 8 * 0.5e-12 * next(
            level for level in load_hw(west).memory if level.name == source_level).energy_pj_per_bit
        assert not any(".memory." in term for term in report.get("metric_coverage", {}).get("request_energy", ()))
        assert report["energy_j_per_request"] > 0
        assert report["tokens_per_j"] == pytest.approx(report["tokens_per_request"] / report["energy_j_per_request"],
                                                       rel=1e-12)
        return

    completion = transfer["memory_completion"]
    assert completion["status"] == "incomplete"
    assert "links.pipe.phy_and_protocol_endpoint" in completion["missing"]
    assert completion["missing"] == sorted(transfer["unknown_network_stages"])
    # The wire between pools is the collective side: its open stages and every stage its latency charges from a
    # labeled estimate. The endpoint copies are local memory, here complete.
    charged = sorted(f"links.pipe.{stage}" for stage in transfer.get("link_circuits", {}).get("timing_estimates", ()))
    assert completion["collective"] == {"status": "incomplete", "missing": completion["missing"],
                                        **({"estimated": charged} if charged else {})}
    assert set(charged) <= set(completion.get("estimated", ()))
    assert completion["local_memory"]["status"] == "complete" and completion["local_memory"]["missing"] == []
    assert not any(stage.startswith("links.pipe.") for stage in completion["local_memory"].get("estimated", ()))
    for copies in transfer["endpoint_memory_events"].values():
        for copy in copies:
            assert not any(stage.startswith("links.pipe.") for stage in copy["missing"])
    capsys.readouterr()
    _print_serving_result(result)
    console = capsys.readouterr().out
    assert "    Local memory completion complete\n" in console
    assert "    Collective completion incomplete\n      Open stages: " + ", ".join(completion["missing"]) + "\n" + (
        "      Estimated stages: " + ", ".join(charged) + "\n" if charged else "") in console
    assert not transfer.get("missing_energy")
    for side, fixture, name, direction in (
            ("source", west, source_level, "read"), ("target", east, target_level, "write")):
        hw = load_hw(fixture)
        tier = next(level for level in hw.memory if level.name == name)
        per_bit = tier.energy_pj_per_bit if direction == "read" else tier.write_energy_pj_per_bit
        assert per_bit is not None and per_bit > 0
        assert transfer[f"{side}_buffer_j_per_request"] == pytest.approx(
            payload * 8 * per_bit * 0.5e-12, rel=1e-12, abs=0)
    for side in ("source", "target"):
        endpoint = transfer[f"{side}_adapter"]
        active = payload * 8 * endpoint["energy_pj_per_bit"] * 1e-12
        occupied = (transfer["source_copy_s_per_request"] + transfer["wire_hold_s_per_request"]
                    + transfer["target_copy_s_per_request"]) / transfer["calls_per_request"]
        standby = endpoint["idle_w"] * occupied
        expected_adapter = (active + standby) * transfer["calls_per_request"]
        assert transfer[f"{side}_adapter_j_per_request"] == pytest.approx(expected_adapter, rel=1e-15, abs=0)
    assert report["tokens_per_request"] == 2 * 3
    prompt, turn = result["stages"]
    prompt_floor = prompt["constraints"]["physical_floor"]
    assert prompt_floor["resources"][f"memory:{source_level}:write"]["boundary_credit"] == 16
    decode_floor = turn["constraints"]["physical_floor"]
    assert decode_floor["boundary_credits"]["by_resource"] == {}
    prompt_s = 0.5 * prompt["seconds_per_call"]
    decode_s = 3 * turn["seconds_per_call"]
    west_s = prompt_s + transfer["source_copy_s_per_request"]
    east_s = decode_s + transfer["target_copy_s_per_request"]
    # West has two pool replicas. Both may overlap wire transfer while
    # the causal latency still includes the link and both endpoint copies.
    assert result["schedule"]["throughput_interval_s"] == pytest.approx(
        max(west_s / 2, east_s, transfer["link_seconds_per_request"]))
    assert result["schedule"]["expected_request_latency_s"] == pytest.approx(
        prompt_s + decode_s + transfer["seconds_per_request"])
    assert report["energy_j_per_request"] == pytest.approx(
        sum(row["energy_j_per_request"] for row in result["stages"]) + transfer["energy_j_per_request"])
    # The unsolved joint transfer and idle heat publishes under the stated JESD51 package boundary,
    # which rests on both endpoint packages solved within their junction limits.
    assert_assumed_boundary(result["thermal"], [row["constraints"]["thermal"] for row in result["stages"]])
    assert {row["constraints"]["thermal"]["status"] for row in result["stages"]} == {"within modeled junction limit"}
    assert report["feasible"] is True and report["metrics_scope"] == "assumed package boundary"
    assert "nominal_tokens_per_j" not in report and "nominal_tokens_per_s" not in report
    assert report["tokens_per_j"] == pytest.approx(6 / report["energy_j_per_request"])
    assert report["tokens_per_s"] == pytest.approx(6 / result["schedule"]["throughput_interval_s"])
    data["options"]["floor_boundary"]["resources"]["memory:misspeled"] = {"write_credit_bytes": 1}
    with pytest.raises(ValueError, match=r"options\.floor_boundary\.resources\.memory:misspeled"):
        evaluate_config(data)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize("overlap", [True, False])
def test_optical_pipeline_prices_matched_wire_and_endpoint_occupancy(model, overlap, synthetic_optical_attachment):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "num_hidden_layers": 1, "vocab_size": 128}))
    stages = [stage(model, "prepare", "west", "prefill"), stage(model, "generate", "east", "decode")]
    for row in stages:
        row["workload"].update(batch=1)
        del row["workload"]["context"]
    data = {
        "pools": {name: {"hardware": {**_sram_hardware(), "clock_domains": {"mode": "shared"}}, "replicas": 128}
                  for name in ("west", "east")},
        "stages": stages,
        "links": {"optics": {"attachment": synthetic_optical_attachment, "lanes": 4, "lane_gbps": 45,
                             "length_mm": 100000}},
        "transfers": [{"from": "prepare", "to": "generate", "tensor": "kv_cache",
                       "link": "optics", "overlap": overlap}],
        "options": {"exclude_terms": ["thermal"]},
        "schedule": {
            "policy": "pipeline", "requests": {"mix": [{"prompt_tokens": 4, "output_tokens": 1}],
                                               "context_policy": "growing"},
            "slo": {"ttft_s": 1, "tpot_s": 1},
            "simulation": {"arrival_rates_rps": [3_000_000], "arrival_process": "regular",
                           "duration_s": 0.00016, "warmup_s": 0.00008, "max_batch_size": 1},
        },
    }
    result = evaluate_config(data)
    transfer, = result["transfers"]
    assert transfer["bytes_per_call"] == 512
    serialization = 512 / 22.5e9
    flight = data["links"]["optics"]["length_mm"] * 1.5 / 299.792458 * 1e-9
    completion = 1500e-9 + flight
    assert transfer["propagation_s"] == pytest.approx(flight, abs=1e-16)
    assert transfer["latency_s"] == pytest.approx(completion, abs=1e-16)
    assert transfer["link_seconds_per_request"] == pytest.approx(serialization, abs=1e-16)
    assert (transfer["seconds_per_call"] - transfer["source_copy_s_per_request"]
            - transfer["target_copy_s_per_request"]) == pytest.approx(serialization + completion, abs=1e-16)
    assert_published_boundary(result)
    candidate, = result["simulation"]["candidates"]
    assert candidate["output_tokens_per_s"] == pytest.approx(3_000_000)
    assert candidate["output_tokens_per_s"] <= result["results"]["tokens_per_s"]
    assert candidate["resource_busy_seconds"]["link:optics"] == pytest.approx(
        candidate["emitted_output_tokens"] * serialization)
    for name in ("west", "east"):
        seconds = result["schedule"]["pool_seconds_per_request"][name]
        assert candidate["resource_busy_seconds"][f"pool:{name}"] == pytest.approx(
            candidate["emitted_output_tokens"] * seconds, rel=0.004)
    assert max(candidate["resource_utilization"].values()) <= 1


def test_layer_pipeline_checks_unique_directions_and_prices_each_boundary(model):
    a, b = stage(model, "mixer", "west", "decode", tp=2), stage(model, "experts", "east", "decode")
    a["partition"], b["partition"] = "attention", "ffn"
    outward = {"from": "mixer", "to": "experts", "tensor": "activation", "link": "pipe"}
    inward = {**outward, "from": "experts", "to": "mixer"}
    data = {
        "pools": {"west": {"hardware": hardware(ranks=2)}, "east": {"hardware": hardware()}},
        "stages": [a, b], "links": {"pipe": link()},
        "transfers": [outward, inward], "schedule": {"policy": "layer_pipeline"},
    }
    result = evaluate_config(data)
    by_direction = {row["from"]: row for row in result["transfers"]}
    for sender, destination_ranks in (("mixer", 1), ("experts", 2)):
        transfer = by_direction[sender]
        assert transfer["messages_per_call"] >= 2
        assert transfer["bytes_per_call"] == 2 * (2 * 64) * destination_ranks
    with pytest.raises(ValueError, match="activation transfer"):
        evaluate_config({**data, "transfers": [outward, inward, outward]})


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_split_speculative_round_sends_logits_at_the_emitted_score_precision(model, capsys, monkeypatch):
    from dataclasses import replace

    from vlsr import serving
    from vlsr.cli import _print_serving_result

    draft, target = stage(model, "proposal", "west", "decode"), stage(model, "verify", "east", "decode")
    draft["workload"]["build"] = {"score_fmt": "fp32"}
    target["placement"] = [{"class": "weight", "level": "local"}]
    draft_hw = _sram_hardware()
    draft_hw["tiers"].append({"name": "local", "_delete": True})
    verifier_hw = _sram_hardware()
    verifier_hw["tiers"].append({"name": "local", "classes": ["weight"]})
    data = {
        "pools": {"west": {"hardware": draft_hw}, "east": {"hardware": verifier_hw}},
        "stages": [draft, target], "links": {"pipe": link()},
        "options": {"floor_boundary": {"resources": {"memory:local": {"read_credit_bytes": 16}}}},
        "transfers": [
            {"from": "proposal", "to": "verify", "tensor": "tokens", "link": "pipe"},
            {"from": "proposal", "to": "verify", "tensor": "logits", "link": "pipe"},
            {"from": "verify", "to": "proposal", "tensor": "tokens", "link": "pipe"},
        ],
        "schedule": {"policy": "speculative", "draft": "proposal", "verifier": "verify",
                     "lookahead": 3, "acceptance": 1.0},
    }
    result = evaluate_config(data)
    logits = next(row for row in result["transfers"] if row["tensor"] == "logits")
    assert logits["bytes_per_call"] == 2 * 3 * 1024 * 4
    assert result["results"]["tokens_per_request"] == 2 * (3 + 1)
    data["schedule"]["acceptance"] = 0.8
    result = evaluate_config(data)
    proposal = result["stages"][0]
    constraints = proposal["constraints"]
    assert len(constraints["branches"]) == 2
    assert_assumed_boundary(result["thermal"], _stage_thermals(result))
    _print_serving_result(result)
    console = capsys.readouterr().out
    assert "Thermal boundary [assumed]" in console
    margin = result["thermal"]["min_stage_margin_c"]
    assert f"Smallest stage junction margin {margin:.4g} C" in console
    for floor in constraints["physical_floor"]["branches"].values():
        assert floor["boundary_credits"]["by_resource"] == {}
    verifier_floor = result["stages"][1]["constraints"]["physical_floor"]
    assert verifier_floor["resources"]["memory:local:read"]["boundary_credit"] == 16
    for field in ("energy_j_per_rank", "critical_path_seconds", "bytes_moved_by_tier"):
        expected = sum(branch["probability"] * sum(branch[field].values())
                       for branch in constraints["branches"].values())
        assert sum(constraints[field].values()) == pytest.approx(expected)
    assert sum(constraints["energy_j_per_rank"].values()) * proposal["active_ranks"] == pytest.approx(
        proposal["energy_j_per_request"])
    assert all(branch["thermal"]["power_map_power_w_per_package"] == pytest.approx(
        branch["thermal"]["ledger_power_w_per_package"]) for branch in constraints["branches"].values())
    round_energy = sum(row["energy_j_per_request"] for row in (*result["stages"], *result["transfers"]))
    round_energy += sum(row["energy_j_per_request"] - row["in_stage_energy_j_per_request"]
                        for row in result.get("placed_adapter_idle", {}).values())
    round_energy += sum(row["local_added_j"] for row in result.get("range_port_costs", {}).values())
    assert result["results"]["energy_j_per_request"] == pytest.approx(round_energy)

    # Control the status of one completed profile to exercise the round's diagnostic and feasibility reduction.
    score = serving.run_point
    tighter_margin = margin / 2

    def unresolved_board_power(hw, workload, options, **kwargs):
        report, environment = score(hw, workload, options, **kwargs)
        if workload.name == "pipeline:proposal" and len(workload.meta["pipeline_stages"]) == 3:
            report = replace(report, feasible=None, thermal_detail={**report.thermal_detail, "margin_c": tighter_margin})
        return report, environment

    monkeypatch.setattr(serving, "run_point", unresolved_board_power)
    data["options"]["estimate_range"] = False
    unresolved = evaluate_config(data)
    assert unresolved["stages"][0]["constraints"]["branches"]["without_catchup"]["feasible"] is None
    assert unresolved["stages"][0]["feasible"] is None and unresolved["results"]["feasible"] is None
    assert unresolved["thermal"]["min_stage_margin_c"] == tighter_margin
    assert unresolved["results"]["tokens_per_s"] is None

    failure = {"component": "memory:sram", "qualified_range_c": [0, 105],
               "temperature_range_c": [104, 106], "reason": "The SRAM tier exceeds its qualified range.",
               "failed_corners": [{"temperature_c": 125, "reason": "Write receiving edge failed."}]}
    hard_reason = "The draft board exceeds its electrical limit."
    hard_failure = False

    def unqualified_sram(hw, workload, options, **kwargs):
        report, environment = score(hw, workload, options, **kwargs)
        if workload.name == "pipeline:proposal":
            if len(workload.meta["pipeline_stages"]) == 3:
                report.thermal_detail.update(margin_c=tighter_margin, sram_temperature_failures=[failure])
                report.with_sram_temperature_status()
            elif hard_failure:
                report = replace(report, feasible=False, infeasibility_reasons=[hard_reason])
        return report, environment

    monkeypatch.setattr(serving, "run_point", unqualified_sram)
    unqualified = evaluate_config(data)
    proposal = unqualified["stages"][0]
    branches = proposal["constraints"]["branches"]
    assert branches["without_catchup"]["feasible"] is None
    assert branches["with_catchup"]["feasible"] is True
    assert proposal["feasible"] is unqualified["results"]["feasible"] is None
    assert unqualified["thermal"]["sram_temperature_failures"] == [failure]
    assert unqualified["thermal"]["min_stage_margin_c"] == tighter_margin
    assert proposal["constraints"]["energy_j_per_rank"] is None
    assert branches["without_catchup"]["energy_j_per_rank"] is None
    assert sum(branches["with_catchup"]["energy_j_per_rank"].values()) > 0
    assert unqualified["results"]["sram_temperature_failures"] == [failure]
    assert unqualified["results"]["tokens_per_s"] is unqualified["results"]["tokens_per_j"] is None
    assert unqualified["schedule"]["throughput_interval_s"] is None
    _print_serving_result(unqualified)
    captured = capsys.readouterr()
    assert failure["reason"] in captured.out + captured.err
    assert f"Smallest stage junction margin {tighter_margin:.4g} C" in captured.out + captured.err

    hard_failure = True
    refused = evaluate_config(data)
    assert refused["results"]["feasible"] is False
    assert refused["results"]["sram_temperature_failures"] == [failure]
    assert refused["results"]["infeasibility_reasons"] == ["proposal: " + hard_reason]
    assert refused["results"]["tokens_per_s"] is refused["results"]["tokens_per_j"] is None

    data["schedule"]["slo"] = {"ttft_s": 1}
    with pytest.raises(ValueError, match=r"schedule.slo is unavailable for speculative rounds"):
        evaluate_config(data)


def test_speculative_mapping_selects_original_and_scheduled_call_names(model):
    from vlsr.mappers.accelforge import accelforge_available

    if not accelforge_available():
        pytest.skip("pinned AccelForge is unavailable")
    if not hotspot.available():                     # each branch's junction margin is solved
        pytest.skip("HotSpot not installed")
    draft, target = stage(model, "propose", "coupled", "decode"), stage(model, "check", "coupled", "decode")
    draft["workload"]["context"] = target["workload"]["context"] = 4
    config = {
        # Tensor parallelism spans the scale-out ports, whose installed standby is unpublished.
        "pools": {"coupled": {"hardware": {"extends": "fabric_speculative",
                                            "tiers": [{"name": "hbm", "_delete": True}],
                                            "asserted": standby_assertion("fabric_between")},
                              "parallelism": {"tp": 2}}},
        "stages": [draft, target],
        "schedule": {"policy": "speculative", "draft": "propose", "verifier": "check", "lookahead": 2,
                     "acceptance": 0.6, "assume_compatible_tokenizers": True},
    }
    rule = {"op": "L0.o_proj", "pool": "coupled", "unit": "mxu"}
    config["options"] = {"mapper_options": {"constraints": [rule]}}
    for selector in ("L0.o_proj", "proposal.2.L0.o_proj"):
        rule["op"] = selector
        result = evaluate_config(config, detail=True)
        assert all(row["feasible"] is True for row in result["stages"])
        # The draft/verify rounds' repeated heat is not solved jointly: the rate publishes under the
        # stated package boundary, resting on each solved branch margin.
        _assumed_boundary(result)
        assert result["results"]["tokens_per_s"] > 0
        assert "nominal_tokens_per_s" not in result["results"]
        proposal = result["stages"][0]["constraints"]["branches"]
        assert all(branch["thermal"]["status"] == "within modeled junction limit" for branch in proposal.values())
        catchup = proposal["with_catchup"]
        assert catchup["probability"] == pytest.approx(1 - (1 - 0.6 ** 2) ** 2, rel=1e-12)
        coverage = catchup["mapping"]["operation_coverage"]
        matched = {"proposal.0.L0.o_proj", "proposal.1.L0.o_proj", "proposal.2.L0.o_proj"}
        assert set(coverage) == (matched if selector == "L0.o_proj" else {selector})
        assert all(tuple(row["units"]) == ("mxu",) for row in coverage.values())
    rule["op"] = "proposal.3.L0.o_proj"
    with pytest.raises(ValueError, match=r"constraints\[0\].*matches no operations in the scheduled calls"):
        evaluate_config(config)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_kv_handoff_rejects_replication_changes(model):
    data = {
        "pools": {"west": {"hardware": _sram_hardware()}, "east": {"hardware": _sram_hardware(ranks=4)}},
        "stages": [stage(model, "prompt", "west", "prefill"), stage(model, "decode", "east", "decode", tp=4)],
        "links": {"pipe": link()},
        "transfers": [{"from": "prompt", "to": "decode", "tensor": "kv_cache", "link": "pipe"}],
        "schedule": {"policy": "pipeline"},
    }
    with pytest.raises(ValueError, match=r"cannot replicate or deduplicate KV heads"):
        evaluate_config(data)
    data["stages"][1]["workload"]["parallelism"]["tp"] = 2
    assert_published_boundary(evaluate_config(data))


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_split_speculative_branches_keep_the_same_kv_home(model):
    draft, target = stage(model, "proposal", "draft", "decode"), stage(model, "verify", "target", "decode")
    for row in (draft, target):
        row["workload"].update(batch=1, context=30)
    draft_hw = _sram_hardware()
    draft_hw["tiers"].append({"name": "near", "technology": "sram", "attachment": "on_die", "host": "logic",
                          "size": "4KiB", "regions": 1, "active_banks_per_region": 1,
                          "classes": ["kv_cache"], "source": "Capacity boundary fixture."})
    pool = {"hardware": draft_hw, "placement": [{"class": "kv_cache", "levels": ["near", "sram"]}]}
    data = {"pools": {"draft": pool, "target": {"hardware": _sram_hardware()}}, "stages": [draft, target],
            "options": {"exclude_terms": ["thermal"]},
            "links": {"wire": link()}, "transfers": [
                {"from": "proposal", "to": "verify", "link": "wire", "tensor": "tokens"},
                {"from": "proposal", "to": "verify", "link": "wire", "tensor": "logits"},
                {"from": "verify", "to": "proposal", "link": "wire", "tensor": "tokens"}],
            "schedule": {"policy": "speculative", "draft": "proposal", "verifier": "verify",
                         "lookahead": 2, "acceptance": 0}}
    assert evaluate_config(data)["stages"][0]["constraints"]["resident_bytes_by_class"]["near"]["kv_cache"] == 4096
    data["schedule"]["acceptance"] = 0.8
    result = evaluate_config(data)
    branches = result["stages"][0]["constraints"]["branches"]
    assert set(branches) == {"without_catchup", "with_catchup"}
    for branch in branches.values():
        assert branch["resident_bytes_by_class"].get("near", {}).get("kv_cache", 0) == 0
    pool["placement"] = [{"class": "kv_cache", "level": "sram"}]
    pinned = evaluate_config(data)
    # The split draft/target heat is not solved jointly: both placements publish under the assumed boundary,
    # and the KV home (not heat) is the only difference, so the published rates agree.
    _assumed_boundary(result)
    _assumed_boundary(pinned)
    for key in ("tokens_per_s", "tokens_per_j"):
        assert "nominal_" + key not in result["results"]
        assert result["results"][key] > 0
        assert result["results"][key] == pytest.approx(pinned["results"][key], rel=1e-12)


def test_assumed_repeated_thermal_keeps_scheduler_metrics():
    from vlsr.serving_simulation import label_assumed_thermal_boundary
    from vlsr.serving_thermal import ASSUMED_STATUS, ISOLATED_ENERGY_BASIS, REQUEST_ENERGY_GAP, unqualified

    no_assembly = unqualified("The serving assembly is not solved jointly.",
                              request_energy_unavailable_reason=REQUEST_ENERGY_GAP)
    row = {"energy_j": 12.0, "output_tokens_per_j": 0.5, "slo_output_tokens_per_j": 0.25}
    stage = {"margin_c": 7.5, "default_assumptions": {"thermal.ambient_c": {
        "value": 35.0, "basis": "Design inlet.", "sensitivity": {"margin_change_c": -1.0, "change_c": 1.0}}}}
    for simulation in ({"best": row, "candidates": [row], "objective": "tokens_per_j"},
                       {"best": row, "candidates": [row], "joint_thermal": no_assembly}):
        public = label_assumed_thermal_boundary(simulation, [stage])
        joint = public["joint_thermal"]
        assert joint["status"] == ASSUMED_STATUS and joint["assumed"] is True
        assert "request_energy_unavailable_reason" not in joint
        assert joint["request_energy_basis"] == ISOLATED_ENERGY_BASIS
        assert any("JESD51-2A" in ref for ref in joint["references"])
        assert joint["min_stage_margin_c"] == 7.5
        assert joint["default_assumptions"]["thermal.ambient_c"]["margin_change_c"] == -1.0
        assert public["best"] == row and public["candidates"] == [row]
        assert "feasibility_status" not in public


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_fixed_decode_shape_and_single_output_slo(tmp_path, compact_package_mesh, capsys):
    from vlsr.cli import _print_serving_result
    from vlsr.serving_thermal import REQUEST_ENERGY_GAP

    path = tmp_path / "projection.json"
    weight = Tensor("w", "weight", 128, "bf16")
    op = Op("projection", "matmul", "decode", 128, "bf16", (Access(weight, read_bytes=128),), m=1, n=8, k=8)
    save_workload(Workload("projection", "decode", 1, 1, 1, [op]), path)
    config = {
        "pools": {"accelerator": {"hardware": _sram_hardware()}},
        "stages": [{"name": "generate", "pool": "accelerator", "workload": {
            "model": str(path), "precision": {"weights": "bf16", "kv_cache": "bf16", "compute": "bf16"}}}],
        "schedule": {
            "policy": "sequential",
            "slo": {"ttft_s": 1, "tpot_s": 1e-9},
            "requests": {"mix": [{"prompt_tokens": 1, "output_tokens": 1}]},
            "simulation": {"duration_s": 0.025, "arrival_rates_rps": [200], "arrival_process": "regular",
                           "objective": "tokens_per_j"},
        },
    }
    point = evaluate_config(config, detail=True)
    serialized = json.loads(json.dumps(point))
    cohort, = serialized["detail"]["cohorts"]
    kernel, = cohort["stages"]["generate"]["ops"]
    detail, = point["detail"]["cohorts"]
    stage_row, = serialized["stages"]
    assert kernel["terms_s"] == detail["stages"]["generate"]["ops"][0]["terms_s"]
    assert any(seconds > 0 for name, seconds in kernel["terms_s"].items() if name.startswith(COMPONENT_PREFIX))
    assert kernel["time_s"] == stage_row["seconds_per_call"]
    assert stage_row["energy_j_per_request"] == serialized["results"]["energy_j_per_request"] > 0
    latency = point["latency"]
    assert latency["decode_step_s"] == latency["ttft_s"] > 1e-9
    assert latency["tpot_s"] is None
    assert latency["slo_attainment"] == point["simulation"]["best"]["slo_attainment"] == 1
    simulation = serialized["simulation"]
    # The repeated arrival and idle heat publishes the scheduler result under the stated JESD51 package boundary,
    # which rests on the one solved stage package. Request energy is the sum of isolated call energies at their
    # steady operating points, which is the boundary's schedule condition, so tokens/J selection is published.
    from thermal_boundary import assert_assumed_boundary
    from vlsr.serving_thermal import ISOLATED_ENERGY_BASIS

    joint = simulation["joint_thermal"]
    assert stage_row["constraints"]["thermal"]["status"] == "within modeled junction limit"
    assert_assumed_boundary(joint, [stage_row["constraints"]["thermal"]])
    assert joint["request_energy_basis"] == ISOLATED_ENERGY_BASIS
    assert "request_energy_unavailable_reason" not in joint and "objective_unavailable_reason" not in simulation
    assert "nominal_candidates" not in simulation and "nominal_best" not in simulation
    assert "Nominal scheduler energy" not in simulation["energy_scope"]
    candidate, = simulation["candidates"]
    assert simulation["best"] == candidate
    assert candidate["completed_requests"] == candidate["arrivals"] == candidate["emitted_output_tokens"] == 5
    assert candidate["output_tokens_per_s"] == candidate["slo_output_tokens_per_s"] == 5 / candidate["measurement_s"]
    assert candidate["energy_j"] == pytest.approx(candidate["service_energy_j"] + candidate["idle_energy_j"])
    assert candidate["output_tokens_per_j"] == candidate["slo_output_tokens_per_j"] == pytest.approx(
        candidate["emitted_output_tokens"] / candidate["energy_j"])
    assert serialized["slo_cost_proxy"]["output_tokens_per_s"] == candidate["slo_output_tokens_per_s"]
    _print_serving_result(serialized)
    console = capsys.readouterr().out
    assert REQUEST_ENERGY_GAP not in console and "Nominal scheduler energy" not in console
    assert "Simulated SLO selection by tokens/J is unavailable." not in console
    assert "Joint serving heat  assumed package boundary" in console
    assert "Best SLO goodput  " in console and "100.0% of arrivals meet latency targets" in console
    config["schedule"]["simulation"]["max_batch_size"] = 2
    with pytest.raises(ValueError, match=r"fixed operation table.*schedule.simulation.max_batch_size"):
        evaluate_config(config)
    config["schedule"]["simulation"]["max_batch_size"] = 1
    workload = config["stages"][0]["workload"]
    workload["precision"]["weights"] = "int4"
    with pytest.raises(ValueError, match=r"workload.precision.weights=.*bf16"):
        evaluate_config(config)
    workload["precision"]["weights"] = "bf16"
    workload["parallelism"] = {"tp": 2}
    with pytest.raises(ValueError, match=r"workload.parallelism.tp=.*operation table"):
        evaluate_config(config)
    del workload["parallelism"]
    config["options"] = {"mapper_options": 3}
    with pytest.raises(ValueError, match=r"options.mapper_options must be a mapping"):
        evaluate_config(config)


def check_queue_latency_and_installed_cost(tmp_path, mapper, *, characterized=True, array_energy="estimated"):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 64,
        "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 64, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5, "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False,
    }))
    common = {"model": str(path)}
    if characterized:
        prompt_hw = {**hardware("fabric_edge"), "tiers": [
            {"name": "lpddr", "_delete": True},
            {"name": "sram", "classes": ["activation", "kv_cache", "recurrent_state", "weight", "embedding_table"]},
        ]}
        token_hw = _sram_hardware()
    else:
        prompt_hw = {**hardware("fabric_edge"), "tiers": [{"name": "lpddr", "instances": 4}]}
        if array_energy == "unknown":
            prompt_hw["asserted"] = {**prompt_hw.get("asserted", {}), **unknown_array_energy("lpddr")}
        token_hw = hardware()
    config = {
        "options": {"mapper": mapper},
        "pools": {
            "prompt_pool": {"hardware": prompt_hw},
            "token_pool": {"hardware": token_hw, "replicas": 2},
        },
        "stages": [
            {"name": "prepare", "pool": "prompt_pool", "workload": {**common, "phase": "prefill"}},
            {"name": "generate", "pool": "token_pool", "workload": common},
        ],
        "links": {"handoff": {"attachment": "test_board_transport", "lanes": 4, "lane_gbps": 45}},
        "transfers": [{"from": "prepare", "to": "generate", "tensor": "kv_cache",
                       "link": "handoff", "overlap": True}],
        "schedule": {
            "policy": "pipeline",
            "requests": {"mix": [
                {"prompt_tokens": 8, "output_tokens": 2}, {"prompt_tokens": 12, "output_tokens": 3},
            ]},
            "slo": {"ttft_s": 0.01, "tpot_s": 0.01, "attainment": 0.8},
            "simulation": {"duration_s": 0.025, "arrival_rates_rps": [200, 1000],
                           "arrival_process": "regular", "max_batch_size": 2},
        },
    }
    if not characterized:
        del config["schedule"]["simulation"]
        result = evaluate_config(config)
        report = result["results"]
        assert report["feasible"] is True
        if array_energy == "unknown":
            assert report["energy_j_per_request"] is report["tokens_per_j"] is None
            assert any(term.startswith("memory.lpddr") or ".memory.lpddr." in term
                       for term in report["metric_coverage"]["request_energy"])
        else:
            # The labeled LPDDR5 current estimate prices the array, so the request energy is published.
            assert report["energy_j_per_request"] > 0
            assert report["tokens_per_j"] == pytest.approx(
                report["tokens_per_request"] / report["energy_j_per_request"], rel=1e-12)
        interval = result["schedule"]["throughput_interval_s"]
        assert report["tokens_per_s"] == pytest.approx(report["tokens_per_request"] / interval)
        cost = result["cost_proxy"]
        counts = {line["name"]: line["count"] for line in cost["lines"]}
        assert counts["prompt_pool assembly"] == 1 and counts["prompt_pool/lpddr"] == 4
        assert counts["token_pool assembly"] == 2 and counts["token_pool/hbm"] == 4
        assert cost["output_tokens_per_s_per_usd"]["central"] == pytest.approx(
            report["tokens_per_s"] / cost["total_usd"]["central"])
        return

    result = evaluate_config(config)
    assert_published_boundary(result)
    # The isolated service screen is decided: every request class meets the TTFT and TPOT targets.
    latency = result["latency"]
    assert latency["slo_attainment"] == 1 and latency["slo_eligible"] is True
    assert all(row["meets_slo"] is True for row in latency["service_classes"])
    assert latency["slo_tokens_per_s"] == pytest.approx(result["results"]["tokens_per_s"], rel=1e-12)
    assert sum(row["fraction"] * (row["ttft_s"] + row["tpot_s"] * (row["output_tokens"] - 1))
               for row in result["latency"]["service_classes"]) == pytest.approx(
                   result["schedule"]["expected_request_latency_s"])
    arrival = result["simulation"]
    assert len(arrival["candidates"]) == 2
    best = arrival["best"]
    assert best["slo_output_tokens_per_s"] > 0
    assert best["slo_attainment"] >= 0.8
    assert best["slo_output_tokens_per_s"] == max(row["slo_output_tokens_per_s"] for row in arrival["candidates"]
                                                  if row["slo_attainment"] >= 0.8)
    assert arrival["profiled_shapes"] >= 4
    cost = result["cost_proxy"]
    assert 0 < cost["total_usd"]["low"] < cost["value"] < cost["total_usd"]["high"]
    counts = {line["name"]: line["count"] for line in cost["lines"]}
    assert counts["prompt_pool assembly"] == 1 and counts["token_pool assembly"] == 2
    for scenario in ("low", "central", "high"):
        assert cost["total_usd"][scenario] == math.fsum(
            line["count"] * line["unit_usd"][scenario] for line in cost["lines"])
    # The analytical rate is published, so the installed cost prices it. The low rate per USD pairs with
    # the high cost scenario.
    for scenario, cost_scenario in (("low", "high"), ("central", "central"), ("high", "low")):
        assert cost["output_tokens_per_s_per_usd"][scenario] == pytest.approx(
            result["results"]["tokens_per_s"] / cost["total_usd"][cost_scenario], rel=1e-12)
    # The SLO goodput of the selected load is published, so it is priced against the same installed cost.
    slo_cost = result["slo_cost_proxy"]
    assert slo_cost["total_usd"] == cost["total_usd"] and slo_cost["lines"] == cost["lines"]
    assert slo_cost["output_tokens_per_s"] == best["slo_output_tokens_per_s"]
    for scenario, cost_scenario in (("low", "high"), ("central", "central"), ("high", "low")):
        assert slo_cost["output_tokens_per_s_per_usd"][scenario] == pytest.approx(
            best["slo_output_tokens_per_s"] / cost["total_usd"][cost_scenario], rel=1e-12)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_queue_latency_and_installed_cost_use_distinct_boundaries(tmp_path):
    check_queue_latency_and_installed_cost(tmp_path, "analytic")


def test_queue_cost_preserves_installed_inventory_when_energy_is_unavailable(tmp_path):
    check_queue_latency_and_installed_cost(tmp_path, "analytic", characterized=False, array_energy="unknown")


def test_queue_cost_prices_estimated_lpddr_array_energy(tmp_path):
    check_queue_latency_and_installed_cost(tmp_path, "analytic", characterized=False, array_energy="estimated")


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_shared_prefill_decode_and_simulated_shapes_use_one_cache_and_checkpoint(model, monkeypatch):
    from vlsr import serving

    prep, decode = stage(model, "start", "pair", "prefill"), stage(model, "step", "pair", "decode")
    for row in (prep, decode):
        row["workload"].update(batch=1)
        del row["workload"]["context"]
    # The pool deletes its HBM tier, so no HBM array rails are asserted.
    pair_hw = {**hardware("fabric_speculative", rails=False), "tiers": [
        {"name": "hbm", "_delete": True},
        {"name": "local", "classes": ["kv_cache"]},
    ]}
    config = {"pools": {"pair": {"hardware": pair_hw}}, "stages": [prep, decode],
              "schedule": {"policy": "sequential",
                           "requests": {"mix": [{"prompt_tokens": 4, "output_tokens": 2}]},
                           "simulation": {"duration_s": 0.02, "arrival_rates_rps": [200], "arrival_process": "regular",
                                          "max_batch_size": 2},
                           "slo": {"ttft_s": 10, "tpot_s": 10}}}
    prep["placement"] = [{"class": "kv_cache", "level": "local"}]
    captured = []
    score = serving._stage_score

    def capture(st, pool, wl, opts):
        report = score(st, pool, wl, opts)
        captured.append((st.name, wl.batch, wl.seq_len, report, opts.get("provenance") is False))
        return report

    monkeypatch.setattr(serving, "_stage_score", capture)
    result = evaluate_config(config, detail=True)
    assert_published_boundary(result)
    assert ("step", 2, 5) in {(name, batch, length) for name, batch, length, _, _ in captured}
    tiers = result["schedule"]["shared_pool_capacity"]["pair"]
    sizes = {False: {}, True: {}}
    residents = {False: [], True: []}
    for _, _, _, report, simulated in captured:
        active = dict(report.options["pool_reserved_bytes"])
        for tensor in report.residency:
            if tensor.cls == "activation" or tensor.is_transient:
                continue
            if tensor.cls == "kv_cache":
                assert tensor.level == "local"
            key = tensor.tensor, tensor.cls, tensor.fmt
            level, size = sizes[simulated].get(key, (tensor.level, 0))
            assert level == tensor.level
            sizes[simulated][key] = level, max(tensor.bytes, size)
            active[level] += tensor.bytes
        residents[simulated].append(active)
    for tier, counts in tiers.items():
        for simulated in (False, True):
            persistent = sum(size for level, size in sizes[simulated].values() if tier == level)
            assert all(active[tier] == persistent for active in residents[simulated])
            if not simulated:
                assert persistent == counts["persistent_bytes"]
        assert result["simulation"]["shared_pool_peak_bytes_per_rank"]["pair"][tier] <= counts["capacity_bytes"]
    assert tiers["local"]["persistent_bytes"] == 5 * 2 * 128
    assert result["simulation"]["shared_pool_peak_bytes_per_rank"]["pair"]["local"] >= 2 * 5 * 2 * 128

    decode["placement"] = [{"class": "kv_cache", "level": "sram"}]
    with pytest.raises(ValueError, match="shared tensor .*no common eligible tier"):
        evaluate_config(config)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_shared_pool_retains_the_decode_rotary_slice(model):
    path = Path(model)
    tiny = json.loads(path.read_text())
    tiny.update(hidden_size=32, intermediate_size=64, vocab_size=32)
    path.write_text(json.dumps(tiny))
    config = {
        "pools": {"shared": {"hardware": {**_sram_hardware(ranks=4), "logic": {"array_count": 10}}}},
        "stages": [{"name": name, "pool": "shared", "workload": {
            "model": model, "context": 4, "phase": phase, "parallelism": {"tp": 4},
        }} for name, phase in (("prepare", "prefill"), ("generate", "decode"))],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2, "prefill_fraction": 1}},
        "options": {"mapper_options": {"coverage": "all"}, "estimate_range": False},
    }
    config["stages"][1]["placement"] = [{
        "tensor": "L0.rope.coefficients[[]4:5]", "level": "sram",
        "slices": [{"start_bytes": 0, "stop_bytes": 16, "stripe_bytes": 16, "regions": [0]}],
    }]
    result = evaluate_config(config, detail=True)
    prepare, generate = result["stages"]
    placement = generate["constraints"]["addressed_sram"]
    slice_row = placement["allocations"]["L0.rope.coefficients[4:5]"]
    assert slice_row["extent_bytes"] == 16
    assert slice_row["bytes_by_region"] == {0: 16}
    assert prepare["constraints"]["addressed_sram"]["occupied_bytes_by_region"]["sram"][0] >= 16
    assert prepare["feasible"] is generate["feasible"] is True
    assert_published_boundary(result)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_shared_address_map_deduplicates_a_checkpoint_and_checks_bank_capacity(tmp_path):
    from vlsr.ir import VectorAccess

    extent = 40 * 1024
    backing = Tensor("coefficients", "weight", extent, "bf16")
    output = Tensor("output", "activation", 32, "bf16")
    copy = Op("copy", "vector", "decode", 0, "bf16", (Access(backing, 32), Access(output, write_bytes=32)),
              m=1, n=16, vector_schedule="copy",
              vector_accesses=(VectorAccess(0, "read", "mn"), VectorAccess(1, "write", "mn")))
    paths = [tmp_path / f"{name}.json" for name in ("left", "right")]
    for path in paths:
        save_workload(Workload(path.stem, "decode", 1, 1, 1, [copy]), path)
    hw = hardware()
    hw["tiers"] = [{"name": "table_bank", "technology": "sram", "attachment": "on_die", "host": "logic",
                    "size": "128KiB", "regions": 2, "active_banks_per_region": 1, "classes": ["weight"],
                    "source": "Shared table capacity fixture."}]

    def pin(region):
        return [{"tensor": "coefficients", "level": "table_bank",
                 "slices": [{"start_bytes": 0, "stop_bytes": extent, "stripe_bytes": 16, "regions": [region]}]}]

    first = {"name": "left", "pool": "shared", "workload": {"model": str(paths[0])}, "placement": pin(0)}
    second = {"name": "right", "pool": "shared", "workload": {"model": str(paths[0])}}
    config = {"pools": {"shared": {"hardware": hw}}, "stages": [first, second],
              "schedule": {"policy": "mixed", "requests": {"left": 1, "right": 1}},
              "options": {"mapper_options": {"coverage": "all"}, "estimate_range": False}}

    def addressed(result):
        return [row["constraints"]["addressed_sram"] for row in result["stages"]]

    result = evaluate_config(config)
    for layout in addressed(result):
        assert layout["allocations"]["coefficients"]["base_bytes_by_region"] == {0: 0}
        assert layout["occupied_bytes_by_region"]["table_bank"] == [extent, 0]
    assert result["schedule"]["shared_pool_capacity"]["shared"]["table_bank"]["persistent_bytes"] == extent
    second["placement"] = pin(1)
    with pytest.raises(ValueError, match=r"placement.*coefficients.*conflicting"):
        evaluate_config(config)

    second["workload"]["model"] = str(paths[1])
    result = evaluate_config(config)
    for layout in addressed(result):
        assert layout["occupied_bytes_by_region"]["table_bank"] == [extent, extent]
    second["placement"] = pin(0)
    with pytest.raises(ValueError, match=r"placement.slices.*table_bank.*region 0 needs 81920 B"):
        evaluate_config(config)

    hw["tiers"][0]["size"] = "256KiB"
    left, right = addressed(evaluate_config(config))
    assert left["allocations"]["coefficients"]["base_bytes_by_region"] == {0: 0}
    assert right["allocations"]["coefficients"]["base_bytes_by_region"] == {0: extent}
    assert right["occupied_bytes_by_region"]["table_bank"] == [2 * extent, 0]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_independent_mixed_stages_share_only_immutable_checkpoint_data(model, tmp_path):
    # The checkpoint directory and the config reached through its directory alias identify the same weights.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    config_file = Path(model).rename(checkpoint / "config.json")
    alias = tmp_path / "checkpoint"
    alias.symlink_to(checkpoint, target_is_directory=True)
    first = stage(str(alias), "fast", "board", "decode")
    second = stage(str(config_file), "long", "board", "decode")
    first["workload"]["context"] = 2
    second["workload"]["context"] = 9
    for row, tier in ((first, "sram"), (second, "hbm")):
        row["placement"] = [{"class": "kv_cache", "level": tier}]
    cfg = {"pools": {"board": {"hardware": hardware("fabric_speculative")}}, "stages": [first, second],
           "schedule": {"policy": "mixed", "requests": {"fast": 1, "long": 1}}}
    result = evaluate_config(cfg, detail=True)
    # The co-resident mix's joint heat publishes under the stated JESD51 package boundary.
    from thermal_boundary import assert_assumed_boundary

    assert result["results"]["feasible"] is True
    assert result["results"]["metrics_scope"] == "assumed package boundary"
    assert_assumed_boundary(result["thermal"], [row["constraints"]["thermal"] for row in result["stages"]])
    immutable, states = {}, {}
    for name, expected in (("fast", "sram"), ("long", "hbm")):
        for t in result["detail"][name]["residency"]:
            if t["is_transient"] or t["cls"] == "activation":
                continue
            if t["cls"] in ("weight", "embedding_table"):
                key = t["tensor"], t["cls"], t["fmt"]
                home, extent = immutable.setdefault(key, (t["level"], t["bytes"]))
                assert home == t["level"]
                if "rope_coefficients." in t["tensor"]:
                    immutable[key] = (home, max(extent, t["bytes"]))
                else:
                    assert extent == t["bytes"]
            else:
                if t["cls"] == "kv_cache":
                    assert t["level"] == expected
                states[name, t["tensor"]] = t["level"], t["bytes"]
    assert states
    for tier, cap in result["schedule"]["shared_pool_capacity"]["board"].items():
        assert cap["persistent_bytes"] == sum(x[1] for x in (*immutable.values(), *states.values()) if x[0] == tier)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_distinct_mixed_models_price_shared_pool_spill_and_refuse_conflicting_capacity(tmp_path):
    stages = []
    for name in ("lookup", "lookup.alt"):
        table = Tensor("vectors", "embedding_table", 20 * 2**20, "bf16")
        token = Tensor("row", "activation", 64, "bf16")
        gather = Op("fetch", "gather", "decode", 0, "bf16", (Access(table, read_bytes=64), Access(token, write_bytes=64)),
                    gather_rows=1, gather_row_bytes=64)
        path = tmp_path / f"{name}.json"
        save_workload(Workload(name, "decode", 1, 1, 1, [gather]), path)
        stages.append({"name": name, "pool": "package", "workload": {"model": str(path)},
                       "placement": [{"class": "embedding_table", "level": "sram"}]})
    cfg = {"pools": {"package": {"hardware": hardware("fabric_speculative")}}, "stages": stages,
           "schedule": {"policy": "mixed", "requests": {"lookup": 2, "lookup.alt": 1}}}
    # Each table fits by itself; the two distinct 20 MiB objects cannot coexist in 32 MiB.
    with pytest.raises(ValueError, match="pinned to 'sram'"):
        evaluate_config(cfg)
    stages[1]["placement"] = [{"class": "embedding_table", "levels": ["sram", "hbm"]}]
    result = evaluate_config(cfg, detail=True)
    # The co-resident mix's joint heat publishes under the stated JESD51 package boundary.
    from thermal_boundary import assert_assumed_boundary

    assert result["results"]["feasible"] is True
    assert result["results"]["metrics_scope"] == "assumed package boundary"
    assert_assumed_boundary(result["thermal"], [row["constraints"]["thermal"] for row in result["stages"]])
    for st, tier in zip(stages, ("sram", "hbm")):
        entries = result["detail"][st["name"]]["residency"]
        assert next(t["level"] for t in entries if t["tensor"] == "vectors") == tier
        assert result["schedule"]["shared_pool_capacity"]["package"][tier]["persistent_bytes"] == 20 * 2**20
    spilled = result["stages"][1]["constraints"]
    assert spilled["bytes_moved_by_tier"]["hbm"] >= 64
    assert spilled["energy_j_per_rank"]["memory:hbm"] > 0


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_arrival_distribution_aggregates_nominal_work_and_withholds_slo(model, tmp_path, capsys, request):
    from random import Random

    from vlsr.cli import main
    from test_evaluate_helpers import TOY

    decode = stage(model, "step", "pool", "decode")
    decode["workload"].pop("context")
    decode["workload"]["batch"] = 1
    short = {"name": "short", "prompt_tokens": 8, "output_tokens": 1}
    long = {"name": "long", "prompt_tokens": 8, "output_tokens": 9}
    config = {"pools": {"pool": {"hardware": _sram_hardware(), "replicas": 2}},
              "options": {"exclude_terms": ["thermal"]},
              "stages": [decode], "schedule": {"policy": "pipeline", "requests": {"mix": [short]}}}
    single = evaluate_config(config)
    scalar = {**config, "schedule": {"policy": "pipeline"},
              "stages": [{**decode, "workload": {**decode["workload"], "context": 8}}]}
    scalar_results = evaluate_config(scalar)["results"]
    assert scalar_results == {key: single["results"][key] for key in scalar_results}

    demand = config["schedule"]["requests"]
    demand["mix"] = [long, short]
    config["schedule"]["slo"] = {"ttft_s": 1, "tpot_s": 1e-12}
    result = evaluate_config(config)
    report = result["schedule"]["request_distribution"]
    batches = report["cohorts"]
    assert [batch["output_tokens"] for batch in batches] == [1, 9]
    assert result["results"]["tokens_per_request"] == 5
    metrics = result["results"]
    # The repeated cohort heat publishes under the stated JESD51 package boundary instead of withholding the
    # rates and SLO. Thermal is excluded here, so no stage package is solved and no junction margin is claimed.
    from thermal_boundary import assert_assumed_boundary

    stage_thermals = [row["constraints"]["thermal"] for row in result["stages"]]
    assert {row["status"] for row in stage_thermals} == {"counterfactual: thermal excluded"}
    assert_assumed_boundary(result["thermal"], stage_thermals)
    assert metrics["feasible"] is True and metrics["metrics_scope"] == "assumed package boundary"
    assert "nominal_tokens_per_s" not in metrics and "nominal_tokens_per_j" not in metrics
    assert metrics["tokens_per_s"] == pytest.approx(
        5 / (sum(row["pool_seconds"]["pool"] for row in batches) / 4))
    assert metrics["tokens_per_j"] == pytest.approx(5 / (sum(row["energy_j"] for row in batches) / 2))
    latency = result["latency"]
    # The decided SLO: the one-token class has no TPOT and meets TTFT; the nine-token class misses 1 ps TPOT.
    assert latency["slo_eligible"] is True
    assert latency["slo_attainment"] == 0.5
    assert latency["slo_output_fraction"] == 0.1
    assert latency["slo_tokens_per_s"] == pytest.approx(metrics["tokens_per_s"] / 10)
    assert latency["slo_tokens_per_j"] == pytest.approx(metrics["tokens_per_j"] / 10)
    short_service, long_service = latency["service_classes"]
    assert short_service["fraction"] == long_service["fraction"] == 0.5
    assert short_service["tpot_s"] is None and long_service["tpot_s"] > 1e-12
    assert short_service["meets_slo"] is True and long_service["meets_slo"] is False
    sampled = Random(42).choices(batches, weights=[row["weight_per_batch"] for row in batches], k=20000)
    tokens = sum(row["output_tokens"] for row in sampled)
    elapsed = sum(row["pool_seconds"]["pool"] for row in sampled) / 2
    joules = sum(row["energy_j"] for row in sampled)
    assert tokens / elapsed == pytest.approx(metrics["tokens_per_s"], rel=0.01)
    assert tokens / joules == pytest.approx(metrics["tokens_per_j"], rel=0.01)

    # The rate fixture explicitly supplies installed standby for the density screen.
    request.getfixturevalue("isolated_thermal")
    # The density screen prices every stationary tile load, so the bf16 run states its register-write energy.
    density_hw = {**TOY, "package": {**TOY["package"], "static_power_w": 1.0, "static_on_die_fraction": 1.0},
                  "compute": [{**unit, "weight_load_pj_per_pe": {"bf16": 0.05}} if unit["name"] == "mxu" else unit
                              for unit in TOY["compute"]]}
    density_config = {
        **config,
        "pools": {"pool": {"hardware": density_hw, "replicas": 2}},
        "stages": [{**decode, "workload": {**decode["workload"], "precision": dict.fromkeys(PRECISION, "bf16")}}],
        "options": {"mapper": "analytic", "estimate_range": False},
    }
    qualified = evaluate_config(density_config)
    assert qualified["results"]["feasible"] is True
    thermal = qualified["stages"][0]["constraints"]["thermal"]
    assert thermal["model"] == "w_per_mm2"
    standby_density = density_hw["package"]["static_power_w"] / density_hw["package"]["area_mm2"]
    assert standby_density < thermal["w_per_mm2"] <= thermal["max_w_per_mm2"]
    raw_throughput = qualified["results"]["tokens_per_s"]
    assert raw_throughput > 0
    qualified_latency = qualified["latency"]
    assert qualified_latency["slo_eligible"] is True
    assert qualified_latency["slo_attainment"] == 0.5
    assert qualified_latency["slo_output_fraction"] == 0.1
    assert qualified_latency["slo_tokens_per_s"] == pytest.approx(raw_throughput / 10)
    assert [row["meets_slo"] for row in qualified_latency["service_classes"]] == [True, False]
    density_hw["thermal"] = {"policy": "reject", "max_w_per_mm2": standby_density / 2}
    refused = evaluate_config(density_config)
    assert refused["results"]["feasible"] is False
    assert any("thermal budget exceeded (reject policy)" in reason
               for reason in refused["results"]["infeasibility_reasons"])
    assert refused["latency"]["ttft_s"] is None and not refused["latency"]["slo_eligible"]

    decode["workload"].pop("batch")
    demand["batches"] = [{"width": 1, "counts": {"short": 1}}, {"width": 3, "counts": {"long": 3}}]
    cohorts = evaluate_config(config)["schedule"]["request_distribution"]
    assert cohorts["mean_requests_per_batch"] == 2
    assert [case["weight"] for case in cohorts["classes"]] == [0.25, 0.75]
    demand["mix"] = [{**short, "weight": 1}, {**long, "weight": 1}]
    with pytest.raises(ValueError, match=r"schedule.requests.mix weights.*size-weighted"):
        evaluate_config(config)
    demand["batches"] = [{"width": 2, "counts": {"short": 1, "long": 1}}]
    mixed = evaluate_config(config)["schedule"]["request_distribution"]["cohorts"][0]
    assert mixed["padded_decode_positions"] == 8
    assert mixed["output_tokens"] == 10

    config_file = tmp_path / "design.json"
    demand["mix"] = "requests.yaml"
    config_file.write_text(json.dumps(config))
    mix_file = tmp_path / "requests.yaml"
    mix_file.write_text("mix:\n  - {name: short, prompt_tokens: 8, prompt_tokens: 9, output_tokens: 1}\n")
    assert main(["design", str(config_file)]) == 2
    error = capsys.readouterr().err
    assert "schedule.requests.mix" in error and "duplicate key" in error and "Traceback" not in error
    mix_file.write_text(json.dumps({"mix": [long, short]}))
    expected = evaluate_config(config_file)["results"]
    mix_file.write_text(json.dumps({"mix": [short, long]}))
    renamed_model = tmp_path / "renamed.json"
    renamed_model.write_text(Path(model).read_text())
    decode["name"] = "advance"
    decode["pool"] = "replica"
    decode["workload"]["model"] = str(renamed_model)
    config["pools"] = {"replica": config["pools"]["pool"]}
    config_file.write_text(json.dumps(config))
    output = tmp_path / "metrics.json"
    assert main(["design", str(config_file), "--json-out", str(output)]) == 0
    assert json.loads(output.read_text())["results"] == expected


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_exogenous_cohorts_reconcile_batch_and_request_units(model, tmp_path, capsys):
    from vlsr.cli import main

    prefill = stage(model, "prepare", "front", "prefill")
    decode = stage(model, "advance", "back", "decode")
    for row in (prefill, decode):
        del row["workload"]["batch"], row["workload"]["context"]
    base = {"pools": {name: {"hardware": _sram_hardware()} for name in ("front", "back")},
            "links": {"route": link()}, "stages": [prefill, decode],
            "options": {"exclude_terms": ["thermal"]},
            "transfers": [{"from": "prepare", "to": "advance", "tensor": "kv_cache", "link": "route"}]}
    classes = [{"name": "short", "prompt_tokens": 4, "output_tokens": 2},
               {"name": "long", "prompt_tokens": 8, "output_tokens": 4}]

    def scalar(batch, prompt, output):
        stages = [{**row, "workload": {**row["workload"], "batch": batch, "context": prompt}}
                  for row in base["stages"]]
        return evaluate_config({**base, "stages": stages, "schedule": {
            "policy": "pipeline", "requests": {"decode_tokens": output}}})

    # Independently priced complete scalar routes at the two padded shapes.
    references = [scalar(1, 4, 2), scalar(3, 8, 4)]
    config = {**base, "schedule": {"policy": "pipeline", "requests": {"mix": classes, "batches": [
        {"width": 1, "counts": {"short": 1}}, {"width": 3, "counts": {"short": 1, "long": 2}},
    ]}}}
    config_file, output_file = tmp_path / "cohorts.json", tmp_path / "result.json"
    config_file.write_text(json.dumps(config))
    assert main(["design", str(config_file), "--detail", "--json-out", str(output_file)]) == 0
    console = capsys.readouterr().out
    result = json.loads(output_file.read_text())
    metrics, schedule = result["results"], result["schedule"]
    mean_joules = sum(point["results"]["energy_j_per_request"] for point in references) / 2
    assert metrics["tokens_per_batch"] == 6
    assert metrics["tokens_per_request"] == 3
    assert metrics["energy_j_per_batch"] == pytest.approx(mean_joules)
    assert metrics["energy_j_per_request"] == pytest.approx(mean_joules / 2)
    # The repeated cohort and transfer heat publishes under the stated JESD51 package boundary instead of
    # withholding the rates. Thermal is excluded here, so no stage package is solved and no margin is claimed.
    from thermal_boundary import assert_assumed_boundary

    stage_thermals = [row["constraints"]["thermal"] for row in result["stages"]]
    assert {row["status"] for row in stage_thermals} == {"counterfactual: thermal excluded"}
    assert_assumed_boundary(result["thermal"], stage_thermals)
    assert metrics["feasible"] is True and metrics["metrics_scope"] == "assumed package boundary"
    assert "nominal_tokens_per_s" not in metrics and "nominal_tokens_per_j" not in metrics
    assert metrics["tokens_per_j"] == pytest.approx(6 / mean_joules)
    for kind in ("pool", "link"):
        per_batch = schedule[f"{kind}_seconds_per_batch"]
        for key, value in per_batch.items():
            assert value == pytest.approx(sum(r["schedule"][f"{kind}_seconds_per_request"][key] for r in references) / 2)
            assert schedule[f"{kind}_seconds_per_request"][key] == pytest.approx(value / 2)
    binding = max(*schedule["pool_seconds_per_batch"].values(), *schedule["link_seconds_per_batch"].values())
    assert metrics["tokens_per_s"] == pytest.approx(6 / binding)
    assert result["cost_proxy"]["output_tokens_per_s"] == metrics["tokens_per_s"]
    expected_latency = (references[0]["latency"]["ttft_s"] + references[0]["latency"]["tpot_s"]
                        + 3 * references[1]["latency"]["ttft_s"] + 7 * references[1]["latency"]["tpot_s"]) / 4
    assert schedule["expected_request_latency_s"] == pytest.approx(expected_latency)
    for stage_row in result["stages"]:
        assert stage_row["calls_per_batch"] == 2 * stage_row["calls_per_request"]
        assert stage_row["service_seconds_per_batch"] == 2 * stage_row["service_seconds_per_request"]
        assert stage_row["energy_j_per_batch"] == 2 * stage_row["energy_j_per_request"]
    transfer, = result["transfers"]
    assert transfer["seconds_per_batch"] == 2 * transfer["seconds_per_request"]
    assert transfer["energy_j_per_batch"] == 2 * transfer["energy_j_per_request"]
    for prefix in ("wire_hold_s", "wire_completion_delay_s"):
        expected = sum(point["transfers"][0][f"{prefix}_per_request"] for point in references) / 2
        assert transfer[f"{prefix}_per_batch"] == pytest.approx(expected)
        assert transfer[f"{prefix}_per_request"] == pytest.approx(expected / 2)
    assert "3 output tokens/request" in console and console.count("ms/batch") == 3 and "ms/request" not in console
    cohorts = schedule["request_distribution"]["cohorts"]
    assert [row["padded_decode_positions"] for row in cohorts] == [0, 2]
    assert [row["active_decode_positions"] for row in cohorts] == [2, 10]
    profiles = result["detail"]["cohorts"]
    assert [row["counts"] for row in profiles] == [row["counts"] for row in cohorts]
    for profile in profiles:
        assert profile["stages"].keys() == {"prepare", "advance"}
        assert all(row["ops"] for row in profile["stages"].values())


@pytest.mark.parametrize("context_policy", ["final", "growing"])
def test_routed_decode_accepts_equivalent_scalar_and_mix(model, context_policy):
    decode = stage(model, "next", "mesh", "decode", tp=2)
    decode["workload"]["parallelism"]["pp"] = 2
    decode["workload"].update(batch=1, context=6)
    config = {"pools": {"mesh": {"hardware": "fabric_sram_mesh"}}, "stages": [decode],
              "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "context_policy": context_policy}}}
    scalar = evaluate_config(config)
    del decode["workload"]["context"]
    requests = config["schedule"]["requests"]
    del requests["decode_tokens"]
    requests["mix"] = [{"prompt_tokens": 6, "output_tokens": 3}]
    mixed = evaluate_config(config)
    for key, expected in scalar["results"].items():
        assert mixed["results"][key] == expected
    for key in ("ttft_s", "tpot_s"):
        assert mixed["latency"][key] == pytest.approx(scalar["latency"][key])
    assert mixed["schedule"]["physical_paths"] == scalar["schedule"]["physical_paths"]
    cohort, = mixed["schedule"]["request_distribution"]["cohorts"]
    assert cohort["physical_paths"] and cohort["physical_paths"] == scalar["schedule"]["physical_paths"]
    if context_policy == "growing":
        assert cohort["decode_trajectory"] == scalar["schedule"]["decode_trajectory"]
        assert cohort["decode_trajectory"]["profile_count"] == 3


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize("batching", ["static", "continuous"])
def test_finished_rows_at_position_limit_use_legal_dummy_slots(model, batching):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "max_position_embeddings": 8}))
    stages = [stage(model, "load", "engine", "prefill"), stage(model, "step", "engine", "decode")]
    for row in stages:
        row["workload"].update(batch=1)
        del row["workload"]["context"]
    cases = [{"name": "edge", "prompt_tokens": 8, "output_tokens": 1},
             {"name": "multi", "prompt_tokens": 2, "output_tokens": 4}]
    # Keep the offered load below single-replica service capacity while giving
    # adjacent arrivals time to form mixed batches.
    interarrival_s = 0.0005
    config = {"pools": {"engine": {"hardware": {**_sram_hardware(), "clock_domains": {"mode": "shared"}}}}, "stages": stages,
              "options": {"exclude_terms": ["thermal"]},
              "schedule": {"policy": "pipeline", "requests": {"mix": cases, "context_policy": "growing"},
                           "slo": {"ttft_s": 1, "tpot_s": 1}, "simulation": {
                               "arrival_rates_rps": [1 / interarrival_s], "arrival_process": "regular",
                               "duration_s": 100 * interarrival_s, "max_batch_size": 2,
                               "batch_wait_s": 2 * interarrival_s, "batching": batching}}}
    result = evaluate_config(config)
    # Repeated arrival and idle heat publishes the scheduler result under the stated JESD51 package boundary.
    # Thermal is excluded here, so no stage package is solved and the record claims no junction margin.
    from thermal_boundary import assert_assumed_boundary
    from vlsr.serving_thermal import ISOLATED_ENERGY_BASIS

    simulation = result["simulation"]
    stage_thermals = [row["constraints"]["thermal"] for row in result["stages"]]
    assert {row["status"] for row in stage_thermals} == {"counterfactual: thermal excluded"}
    assert_assumed_boundary(simulation["joint_thermal"], stage_thermals)
    assert simulation["joint_thermal"]["request_energy_basis"] == ISOLATED_ENERGY_BASIS
    assert "nominal_candidates" not in simulation and "nominal_best" not in simulation
    candidate, = simulation["candidates"]
    assert simulation["best"] == candidate
    assert candidate["completed_requests"] > 0
    assert candidate["output_tokens_per_s"] == candidate["emitted_output_tokens"] / candidate["measurement_s"] > 0
    assert candidate["energy_j"] == pytest.approx(candidate["service_energy_j"] + candidate["idle_energy_j"])
    assert candidate["output_tokens_per_j"] == pytest.approx(candidate["emitted_output_tokens"] / candidate["energy_j"])
    widths = candidate["batch_width_counts_by_stage"]["step"]
    assert widths[2] > 0
    physical = sum(width * count for width, count in widths.items())
    padding = candidate["inactive_positions_by_stage"]["step"]
    assert (padding > 0) == (batching == "static")
    assert candidate["peak_resident_requests_per_replica"] == {"pool:engine": 2}
    # Starts and emissions use different events. At either window edge the
    # single replica can have at most one width-two decode still in flight.
    assert abs(physical - padding - candidate["emitted_output_tokens"]) <= 2
    config["schedule"].pop("simulation")
    for row in stages:
        del row["workload"]["batch"]
    config["schedule"]["requests"]["batches"] = [{"width": 2, "counts": {"edge": 1, "multi": 1}}]
    cohort, = evaluate_config(config)["schedule"]["request_distribution"]["cohorts"]
    assert cohort["peak_decode_context"] == 8
    assert cohort["decode_trajectory"]["context_stop_inclusive"] == 5
    assert cohort["padded_decode_positions"] == 3


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_serving_power_throttle_names_the_profile_and_effective_clock(model, tmp_path, capsys):
    from vlsr.cli import main

    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "num_hidden_layers": 1, "vocab_size": 128}))
    decode = stage(model, "step", "engine", "decode")
    decode["workload"].update(batch=1)
    del decode["workload"]["context"]
    control = {**_sram_hardware(ranks=4), "clock_domains": {"mode": "shared"}}
    config = {"pools": {"engine": {"hardware": control}}, "stages": [decode],
              "options": {"exclude_terms": ["thermal"]},
              "schedule": {"policy": "pipeline", "requests": {
                  "mix": [{"prompt_tokens": 5, "output_tokens": 3}], "context_policy": "growing"}}}
    nominal = evaluate_config(config)
    call = evaluate_config({"hardware": control, "workload": {**decode["workload"], "context": 5},
                            "options": {"estimate_range": False}})["results"]
    static_w = sum(j for name, j in call["energy_by_component"].items() if name.startswith("static"))
    cap = (static_w / call["step_time_s"] + call["power_w"]) / 2
    config["pools"]["engine"]["hardware"] = {**control, "power_limit_w": cap}
    design, output = tmp_path / "cap.json", tmp_path / "result.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    throttled = json.loads(output.read_text())
    assert_published_boundary(nominal)
    assert_published_boundary(throttled)
    assert "Thermal boundary [assumed]" in console
    assert throttled["results"]["tokens_per_s"] < nominal["results"]["tokens_per_s"]
    row, = throttled["stages"]
    assert row["installed_ranks_per_replica"] == 4 and row["active_ranks"] == 1
    assert "power limit" in row["constraints"]["clock_limited_by"]
    profiles = row["clock_profiles_by_cohort"]
    assert {p["context"] for p in profiles} == {5, 6, 7}
    assert all(p["effective_clock_ghz"] for p in profiles)
    assert "power limit" in console and "context 5" in console and "GHz" in console


def test_refused_chunked_service_suppresses_latency_in_json_and_console(model, tmp_path, capsys):
    from vlsr.cli import main

    cfg = _width_one_handoff(model)
    for pool in cfg["pools"].values():
        pool["hardware"] = _sram_hardware(ranks=2)
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 5, "output_tokens": 3}], prompt_chunk_tokens=4)
    config, output = tmp_path / "graph.json", tmp_path / "result.json"
    points = []
    refusal_cap = 1
    for cap, exit_code in ((160, 0), (refusal_cap, 2)):
        for pool in cfg["pools"].values():
            pool["hardware"]["power_limit_w"] = cap
        config.write_text(json.dumps(cfg))
        assert main(["design", str(config), "--json-out", str(output)]) == exit_code
        points.append(json.loads(output.read_text()))
        console = capsys.readouterr()
    normal, refused = points
    for metric in ("ttft_s", "tpot_s"):
        assert normal["latency"][metric] > 0
        assert refused["latency"][metric] is None
        assert refused["latency"]["service_classes"][0][metric] is None
    assert refused["results"]["feasible"] is False and refused["results"]["tokens_per_s"] is None
    assert refused["schedule"]["expected_response_latency_s_per_arrival"] is None
    assert "simulation" not in refused
    assert all(not any(row["latency"].values()) for row in (*refused["stages"], *refused["transfers"]))
    assert "power" in console.err and f"{refusal_cap} W board limit" in console.err
    assert "TTFT" not in console.out and "TPOT" not in console.out


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize("context_policy", ["final", "growing"])
def test_cohorts_share_checkpoint_tiers_and_price_calls_at_those_homes(model, context_policy):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "max_position_embeddings": 256, "vocab_size": 96}))
    rules = [{"class": "kv_cache", "level": "sram"},
             {"class": "weight", "levels": ["sram", "hbm"], "optional": True}]
    pool = {"hardware": hardware(), "placement": rules}
    pool["hardware"]["tiers"] = [{"name": "sram", "size": "48KiB", "regions": 1, "active_banks_per_region": 1,
                                 "classes": ["weight", "embedding_table", "kv_cache"]}]
    cfg = {"pools": {"engine": pool}, "options": {"exclude_terms": ["thermal"]},
           "stages": [{"name": "step", "pool": "engine",
           "workload": {"model": model, "phase": "decode"}}], "schedule": {"policy": "pipeline", "requests": {
               "mix": [{"name": name, "prompt_tokens": prompt, "output_tokens": 2}
                       for name, prompt in (("short", 4), ("long", 160))], "context_policy": context_policy}},
           "options": {"mapper_options": {"coverage": "all"}}}

    def weights(report):
        return {row["tensor"]: row["level"] for row in report["residency"]
                if row["cls"] in ("weight", "embedding_table") and not row["is_transient"]
                and "rotary_position_range" not in row}

    point = evaluate_config(cfg, detail=True)
    short, long = [weights(row["stages"]["step"]) for row in point["detail"]["cohorts"]]
    assert short == long
    assert set(long.values()) == {"hbm", "sram"}
    rotary = [row for cohort in point["detail"]["cohorts"] for row in cohort["stages"]["step"]["residency"]
              if "rotary_position_range" in row]
    assert {row["rotary_position_range"][0] for row in rotary} == {4, 160}
    pool["placement"] = [{"tensor": name, "level": tier} for name, tier in long.items()] + rules
    pinned = evaluate_config(cfg)
    # The repeated cohort heat publishes under the stated JESD51 package boundary, so the published rates compare.
    from thermal_boundary import assert_assumed_boundary

    for row in (point, pinned):
        assert row["results"]["feasible"] is True and row["results"]["metrics_scope"] == "assumed package boundary"
        assert_assumed_boundary(row["thermal"], [stage_row["constraints"]["thermal"] for stage_row in row["stages"]])
        assert "nominal_tokens_per_s" not in row["results"] and "nominal_tokens_per_j" not in row["results"]
    for field in ("tokens_per_s", "tokens_per_j", "energy_j_per_batch"):
        assert point["results"][field] == pytest.approx(pinned["results"][field], rel=1e-12)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_simulation_idle_reference_uses_admitted_width(model):
    cfg = _width_one_handoff(model)
    for row in cfg["stages"]:
        row["workload"]["batch"] = 2
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 8, "output_tokens": 2}], prompt_chunk_tokens=4)
    point = evaluate_config(cfg)
    assert point["schedule"]["request_distribution"]["mean_requests_per_batch"] == 2
    sim = point["simulation"]
    assert sim["cohort_source"] == "endogenous scheduler batches"
    assert sim["admission"]["slots_per_replica"] == {"pool:north": 1, "pool:south": 1}
    _assumed_boundary(point)
    candidate, = sim["candidates"]
    assert candidate["emitted_output_tokens"] > 0
    assert all(set(widths) == {1} for widths in candidate["batch_width_counts_by_stage"].values())


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_repeated_linked_packages_keep_local_heat_and_installed_idle(model):
    cfg = _width_one_handoff(model)
    cfg["options"] = {"estimate_range": False}
    for pool, preset in zip(cfg["pools"].values(), ("fabric_hbm", "fabric_direct_dram"), strict=True):
        pool["hardware"] = hardware(preset, ranks=2)
        if preset == "fabric_direct_dram":
            # The preset leaves the bonded DRAM array and its attachment standby unresolved.
            pool["hardware"]["asserted"].update(bonded_dram_assertion())
    for row in cfg["stages"]:
        row["workload"].pop("parallelism")
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 8, "output_tokens": 2}], prompt_chunk_tokens=4)
    result = evaluate_config(cfg)
    _assumed_boundary(result)
    for row in result["stages"]:
        heat = row["constraints"]["thermal"]
        assert heat["status"] == "within modeled junction limit"
        assert heat["power_map_power_w_per_package"] == pytest.approx(heat["ledger_power_w_per_package"])
        assert row["active_ranks"] == 1 < row["installed_ranks_per_replica"]
    simulation, = result["simulation"]["candidates"]
    calls = simulation["batch_calls_by_stage"]
    assert calls["step"] >= 2 and calls["prime"] >= 2
    assert simulation["resource_busy_seconds"]["link:wire"] > 0
    assert simulation["idle_energy_j"] > 0
    assert simulation["energy_j"] == pytest.approx(simulation["service_energy_j"] + simulation["idle_energy_j"])


@pytest.mark.usefixtures("isolated_thermal")
def test_simulated_wire_uses_each_boards_own_power_budget(model):
    cfg = _width_one_handoff(model)
    for pool in cfg["pools"].values():
        pool["hardware"] = _sram_hardware(ranks=4)
    for row in cfg["stages"]:
        row["workload"].pop("parallelism")
    cfg["links"]["wire"].update(lanes=8, lane_gbps=40)
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 8, "output_tokens": 2}], prompt_chunk_tokens=4)
    baseline = evaluate_config(cfg)
    transfer, = baseline["transfers"]
    wire_w = 8 * 40e9 * transfer["energy_pj_per_bit"] * 1e-12
    assert wire_w == pytest.approx(0.96, rel=1e-12, abs=0)
    all_boards_standby = 0.0
    board_requirements = {}
    for row in baseline["stages"]:
        energy = row["constraints"]["energy_j_per_rank"]
        assert row["installed_ranks_per_replica"] == 4 and row["active_ranks"] == 1
        board_requirements[row["pool"]] = math.fsum(energy.values()) / row["seconds_per_call"] + wire_w
        all_boards_standby += 4 * math.fsum(
            joules for name, joules in energy.items() if name.partition(":")[0] == "static") / row["seconds_per_call"]
    cap = max(board_requirements.values()) + wire_w
    assert all_boards_standby > cap
    for pool in cfg["pools"].values():
        pool["hardware"]["power_limit_w"] = cap
    point = evaluate_config(cfg)
    assert point["results"]["feasible"] is True
    candidate, = point["simulation"]["candidates"]
    assert candidate["output_emissions_by_stage"]["step"] > 0
    busy = candidate["resource_busy_seconds"]
    assert 0 < busy["link:wire"] < min(busy["pool:north"], busy["pool:south"])
    assert candidate["energy_j"] == pytest.approx(candidate["service_energy_j"] + candidate["idle_energy_j"])
    cfg["transfers"][0]["overlap"] = True
    overlapped_point = evaluate_config(cfg)
    overlapped, = overlapped_point["simulation"]["candidates"]
    assert candidate["emitted_output_tokens"] == overlapped["emitted_output_tokens"]
    # Both FIFO adapters stream with the wire, so each board stays engaged for
    # its message's wire hold in either mode, and the held standby is service
    # energy in both. Overlap frees only a board that does not stream.
    assert list(overlapped_point["simulation"]["admission"]["handoff"]["stream_holds"]) == ["pool:north", "pool:south"]
    assert candidate["service_energy_j"] == pytest.approx(overlapped["service_energy_j"], rel=1e-12)
    assert candidate["energy_j"] == pytest.approx(overlapped["energy_j"], rel=1e-12)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize("cached", [False, True])
def test_unreachable_handoff_reserves_standby_only(model, cached, integration_mapper):
    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "num_hidden_layers": 1, "vocab_size": 64}))
    cfg = _width_one_handoff(model)
    cfg["options"] = {"mapper": integration_mapper}
    cfg["schedule"].pop("simulation")
    cfg["links"]["wire"].update(lanes=32, lane_gbps=45)
    for pool in cfg["pools"].values():
        pool["hardware"] = {**_sram_hardware(), "clock_domains": {"mode": "shared"}}
    for row in cfg["stages"]:
        row["workload"].pop("parallelism")
        row["workload"]["context"] = 8
    demand = cfg["schedule"]["requests"]
    demand.update(prefill_fraction=1, decode_tokens=2)
    loose = evaluate_config(cfg, detail=True)
    transfer, = loose["transfers"]
    wire_w = 32 * 45e9 * transfer["energy_pj_per_bit"] * 1e-12
    assert wire_w == pytest.approx(4.32, rel=1e-12, abs=0)
    assert transfer["calls_per_request"] == transfer["messages_per_call"] == 1
    adapter_w = {stage["pool"]: transfer[f"{side}_adapter"]["idle_w"]
                 for side, stage in zip(("source", "target"), cfg["stages"], strict=True)}
    assert all(watts > 0 for watts in adapter_w.values())

    def board_receipts(result, concurrent_wire_w):
        receipts = {}
        for row in result["stages"]:
            pool = row["pool"]
            thermal = row["constraints"]["thermal"]
            actual = thermal["board_power_w_per_rank"]
            required = thermal["board_cap_required_w_per_rank"]
            # These unplaced adapters carry standby in the reserve on both boards.
            assert required == pytest.approx(
                math.fsum((actual, adapter_w[pool], concurrent_wire_w)), rel=1e-12, abs=0)
            cap = result["detail"][row["name"]]["power_limit_w"]
            receipts[pool] = (cap, thermal["board_static_w_per_rank"], actual, required)
        return receipts

    for row in loose["stages"]:
        assert row["constraints"]["thermal"]["status"] == "within modeled junction limit"
    serial_live = board_receipts(loose, 0)
    assert serial_live.keys() == adapter_w.keys()
    caps = {}
    for pool, (loose_cap, standby, _, required) in serial_live.items():
        assert required < loose_cap
        caps[pool] = standby + adapter_w[pool] + wire_w / 2
        cfg["pools"][pool]["hardware"]["power_limit_w"] = caps[pool]
    if cached:
        demand.update(prefill_fraction=0, decode_tokens=2)
    else:
        demand.update(prefill_fraction=1, decode_tokens=1, prompt_chunk_tokens=4)
    control = evaluate_config(cfg, detail=True)
    cfg["transfers"][0]["overlap"] = True
    point = evaluate_config(cfg, detail=True)
    # The two boards' co-resident call, adapter-standby and wire heat is not solved jointly:
    # both orders publish under the assumed boundary, with every stage junction solved.
    _assumed_boundary(control)
    _assumed_boundary(point)
    assert control["results"] == point["results"]
    assert control["cost_proxy"] == point["cost_proxy"]
    assert not any(point["schedule"]["link_seconds_per_batch"].values())
    assert not any(row["calls_per_batch"] for row in point["transfers"])
    serial = board_receipts(control, 0)
    overlapping = board_receipts(point, 0)
    assert serial.keys() == overlapping.keys()
    assert ("south" if cached else "north") in serial
    for pool, (cap, standby, actual, required) in overlapping.items():
        serial_cap, *serial_watts = serial[pool]
        assert cap == serial_cap == caps[pool]
        assert (standby, actual, required) == pytest.approx(serial_watts, rel=1e-12, abs=0)
        assert required <= cap
    # The wire and adapter alone exceed the live cap, even with the core clock stopped.
    demand.update(prefill_fraction=1, decode_tokens=2)
    live_caps = {pool: watts + wire_w / 2 for pool, watts in adapter_w.items()}
    for pool, cap in live_caps.items():
        cfg["pools"][pool]["hardware"]["power_limit_w"] = cap
    point = evaluate_config(cfg, detail=True)
    assert point["results"]["feasible"] is False
    assert any("static power and serving transport reserve" in row
               for row in point["results"]["infeasibility_reasons"])
    live = board_receipts(point, wire_w)
    assert live.keys() == adapter_w.keys()
    for pool, (cap, standby, _, required) in live.items():
        assert cap == live_caps[pool]
        assert standby + adapter_w[pool] + wire_w > cap
        assert required > cap


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_simulation_charges_installed_idle_pool_without_admitting_its_route(model):
    cfg = _width_one_handoff(model, pool_hardware=_sram_hardware)
    cfg["pools"]["south"]["replicas"] = 3
    demand = cfg["schedule"]["requests"]
    demand.update(mix=[{"prompt_tokens": 8, "output_tokens": 1}], prompt_chunk_tokens=4)
    cfg["schedule"]["simulation"].update(seed=43)
    terminal = evaluate_config(cfg)
    demand["mix"].append({"prompt_tokens": 8, "output_tokens": 2, "weight": 1e-12})
    rare = evaluate_config(cfg)
    assert terminal["cost_proxy"]["total_usd"] == rare["cost_proxy"]["total_usd"]
    # The repeated and idle heat is not solved jointly: scheduler results publish under the assumed boundary.
    _assumed_boundary(terminal)
    _assumed_boundary(rare)
    no_route, = terminal["simulation"]["candidates"]
    no_arrivals, = rare["simulation"]["candidates"]
    assert no_route["arrivals"] > 0 and no_route["emitted_output_tokens"] == no_route["arrivals"]
    assert no_route["energy_j"] > 0 and no_route["output_tokens_per_j"] > 0
    for key in ("arrivals", "emitted_output_tokens", "service_energy_j", "idle_energy_j", "energy_j",
                "resource_busy_seconds", "output_tokens_per_j"):
        assert no_route[key] == no_arrivals[key]
    assert no_route["resource_busy_seconds"]["pool:south"] == 0
    assert no_route["resource_busy_seconds"]["link:wire"] == 0
    assert "pool:south" not in terminal["simulation"]["admission"]["slots_per_replica"]
    assert "pool:south" not in no_route["peak_resident_requests_per_replica"]
    assert no_arrivals["peak_resident_requests_per_replica"]["pool:south"] == 0


@pytest.mark.parametrize("policy", [[], {}, False, "other"])
def test_serving_policy_type_reports_its_field(model, tmp_path, capsys, policy):
    from vlsr.cli import main

    cfg = _width_one_handoff(model)
    cfg["schedule"]["policy"] = policy
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(cfg))
    assert main(["design", str(path)]) == 2
    error = capsys.readouterr().err.strip().splitlines()
    assert error == ["vlsr design: error: schedule.policy must be sequential, pipeline, "
                     "layer_pipeline, mixed or speculative"]


def test_exact_sum_reports_physical_cohort_and_width_one_request(model, tmp_path, capsys):
    from vlsr.cli import main

    cfg = _width_one_handoff(model, pool_hardware=_sram_hardware)
    for row in cfg["stages"]:
        row["workload"].pop("batch")
    cfg["schedule"].pop("simulation")
    cfg["schedule"]["requests"].update(
        prompt_chunk_tokens=4, validate_context_sum=True,
        mix=[{"name": "small", "prompt_tokens": 4, "output_tokens": 1},
             {"name": "large", "prompt_tokens": 8, "output_tokens": 3}],
        batches=[{"width": 1, "counts": {"large": 1}},
                 {"width": 2, "counts": {"small": 1, "large": 1}}])
    design, output = tmp_path / "sum.json", tmp_path / "result.json"
    design.write_text(json.dumps(cfg))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    console = capsys.readouterr().out
    assert "Full request sum across 2 decode calls" in console
    assert "Full cohort sum (width 2) across 2 decode calls" in console
    assert "J/cohort exact" in console
    point = json.loads(output.read_text())
    distribution = point["schedule"]["request_distribution"]
    transfer, = point["transfers"]
    for cohort in distribution["cohorts"]:
        width = cohort["width"]
        validation = cohort["decode_trajectory"]["exact_sum_validation"]
        is_batch = width > 1
        summary = validation["cohort" if is_batch else "request"]
        assert ("request" in validation) != is_batch
        assert summary["width"] == width
        assert summary["energy_basis"] == ("full physical cohort" if is_batch else "full request")
        assert summary["exact_energy_j"] == pytest.approx(cohort["energy_j"], rel=1e-12)
        # Non-overlapped endpoints each book the shared wire during occupancy.
        seconds = sum(cohort["pool_seconds"].values()) - sum(cohort["link_seconds"].values())
        assert summary["exact_seconds"] == pytest.approx(seconds + transfer["latency_s"], rel=1e-12)


@pytest.mark.parametrize(("scope", "diagnostic"), [
    ("step", "static power and serving transport reserve"),
    ("step", "memory copy"),
    ("kernel", "no per-kernel power breakdown"),
])
def test_split_pool_power_checks_the_transport_boundary(model, tmp_path, capsys, scope, diagnostic):
    from vlsr.cli import main
    from vlsr.run import load_hw
    from vlsr.serving_transport import installed_idle_board_watts

    path = Path(model)
    path.write_text(json.dumps({**json.loads(path.read_text()), "max_position_embeddings": 256, "vocab_size": 96}))
    cfg = _width_one_handoff(model)
    cfg["schedule"].pop("simulation")
    cfg["schedule"]["requests"].update(mix=[{"prompt_tokens": 192, "output_tokens": 2}], prompt_chunk_tokens=192)
    cfg["links"]["wire"].update(lanes=1, lane_gbps=0.25 if diagnostic == "memory copy" else 1)
    for pool in cfg["pools"].values():
        pool["hardware"] = {**_sram_hardware(), "power_limit_w": 160, "clock_domains": {"mode": "shared"}}
        pool["placement"] = [{"class": "kv_cache", "level": "sram"}]
    for row in cfg["stages"]:
        row["workload"].pop("parallelism")

    cap = 160
    if scope == "step":
        base = load_hw(cfg["pools"]["north"]["hardware"])
        transfer, = evaluate_config(cfg)["transfers"]
        wire_w = transfer["link_energy_j_per_request"] / transfer["wire_hold_s_per_request"]
        if diagnostic.startswith("static power"):
            cfg["transfers"][0]["overlap"] = True
            clock_off_w = installed_idle_board_watts(base, {"exclude_terms": ()},
                                                     clock_factor=0.0, memory_factor=0.0)
            adapter_w = max(transfer[f"{side}_adapter"]["idle_w"] for side in ("source", "target"))
            cap = clock_off_w + adapter_w + wire_w / 2
        else:
            static_w = installed_idle_board_watts(base, {"exclude_terms": ()})
            # The identical endpoints split adapter service evenly. The board
            # check prices resident SRAM activity and adapter standby separately.
            adapter_s = transfer["adapter_s_per_request"] + transfer.get("adapter_stream_overlap_s_per_request", 0)
            resident_s = transfer["source_copy_s_per_request"] - adapter_s / 2
            copy_w = transfer["source_buffer_j_per_request"] / resident_s
            assert wire_w < copy_w
            cap = static_w + transfer["source_adapter"]["idle_w"] + (wire_w + copy_w) / 2
    for pool in cfg["pools"].values():
        pool["hardware"].update(power_limit_w=cap, power_limit_scope=scope)

    design, output = tmp_path / "power.json", tmp_path / "result.json"
    design.write_text(json.dumps(cfg))
    assert main(["design", str(design), "--json-out", str(output)]) == 2
    point = json.loads(output.read_text())
    assert point["results"]["tokens_per_s"] is None and point["latency"]["ttft_s"] is None
    assert point["schedule"]["throughput_interval_s"] is None
    assert any(diagnostic in reason and f"{cap:g} W" in reason for reason in point["results"]["infeasibility_reasons"])
    assert diagnostic in capsys.readouterr().err


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_streamed_scalar_handoff_checks_coincident_board_power(model, tmp_path, capsys):
    from vlsr.cli import main
    from vlsr.fixed_plan import capture_product

    model_path = Path(model)
    model_path.write_text(json.dumps({**json.loads(model_path.read_text()),
                                      "num_hidden_layers": 1, "vocab_size": 64}))
    stages = [stage(model, "prepare", "west", "prefill"), stage(model, "generate", "east", "decode")]
    for row in stages:
        row["workload"].update(batch=1, context=8)

    def pool():
        # The LPDDR attachment's installed standby is unpublished; the fixture states a synthetic value.
        return {"hardware": {**hardware("fabric_edge"), "tiers": [{"name": "lpddr", "instances": 1}],
                             "power_limit_w": 200, "asserted": standby_assertion("lpddr_attachment")}}

    adapter_coefficient = 200  # pJ per transported bit in the endpoint power control
    endpoint = "links.wire.endpoints.west"
    edge = {"from": "prepare", "to": "generate", "tensor": "kv_cache", "link": "wire", "overlap": False}
    config = {
        "pools": {"west": pool(), "east": pool()}, "stages": stages,
        "links": {"wire": {**link(), "lanes": 5, "lane_gbps": 40}}, "transfers": [edge],
        "asserted": {f"{endpoint}.energy_pj_per_bit": {
            "value": f"{adapter_coefficient}pJ/bit", "source": "Endpoint switching power control.",
            "scope": "links.wire"}},
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 1}},
        "options": {"estimate_range": False},
    }
    nominal = evaluate_config(config)
    transfer, = nominal["transfers"]
    assert "power_infeasibility_reasons" not in transfer
    assert all(row["feasible"] is True for row in nominal["stages"])
    west, east = nominal["stages"]
    assert all(row["constraints"]["thermal"]["status"] == "within modeled junction limit" for row in (west, east))

    payload = 2 * 2 * 16 * 8 * 2  # K and V, KV heads, head width, positions, BF16 bytes
    wire_s, wire_j = payload * 8 / (5 * 40e9), payload * 8 * 3e-12
    assert transfer["bytes_per_call"] == payload and transfer["calls_per_request"] == 1
    assert transfer["link_energy_j_per_request"] == pytest.approx(wire_j)

    def adapter_timing(adapter, size, *, sending):
        assert adapter["handoffs"]
        stream = size / adapter["bandwidth_bytes_per_s"]
        fill = adapter["latency_s"]
        for fifo in adapter["handoffs"]:
            assert fifo["style"] == "pipelined_async_fifo"
            groups = math.ceil(math.ceil(size / fifo["word_bytes"]) / fifo["parallel_words"])
            group_rate = min(fifo["source_ghz"], fifo["destination_ghz"]) * 1e9 * fifo["saturation_fraction"]
            stream = max(stream, groups / group_rate)
            receiver_ghz = fifo["destination_ghz"] if sending else fifo["source_ghz"]
            fill += (fifo["sync_stages"] + 1.5) / (receiver_ghz * 1e9)
        return stream, fill

    stream_s, fill_s = {}, {}
    for side in ("source", "target"):
        stream_s[side], fill_s[side] = adapter_timing(transfer[f"{side}_adapter"], payload, sending=side == "source")

    held = max(wire_s, *stream_s.values())
    copies = sum(transfer[f"{side}_copy_s_per_request"] - stream_s[side] - fill_s[side] for side in stream_s)
    occupied = copies + held + sum(fill_s.values())
    assert transfer["link_seconds_per_request"] == pytest.approx(held)
    assert transfer["adapter_stream_overlap_s_per_request"] == pytest.approx(sum(stream_s.values()))
    assert transfer["seconds_per_call"] == pytest.approx(occupied + transfer["latency_s"])
    # Each FIFO handoff charges its routed per-word write energy on top of the endpoint coefficient.
    def fifo_word_j(adapter, size):
        return sum(math.ceil(size / fifo["word_bytes"]) * fifo["send_pj"] * 1e-12 for fifo in adapter["handoffs"])

    def external_adapter_w(row, name, adapter):
        terms = row["constraints"]["energy_j_per_rank"]
        idle = adapter["idle_w"]
        assert idle > 0
        term = f"static:serving_adapter:{name}"
        if term in terms:
            assert terms[term] / row["seconds_per_call"] == pytest.approx(idle)
            return 0.0
        return idle

    def board_standby(row, *adapters):
        constraints = row["constraints"]
        terms = constraints["energy_j_per_rank"]
        watts = {name: joules / row["seconds_per_call"] for name, joules in terms.items()}
        static = math.fsum(w for name, w in watts.items() if name.partition(":")[0] == "static")
        clocks = math.fsum(w for name, w in watts.items() if name.startswith("clock:"))
        assert clocks > 0
        mapped = constraints["thermal"]["max_active_static_w"]
        # Placed adapters already contribute to the electrical and thermal ledgers.
        installed = math.fsum(external_adapter_w(row, name, adapter) for name, adapter in adapters)
        print(f"{row['name']} standby W: static={static:.9g}, clocks={clocks:.9g}, "
              f"mapped={mapped:.9g}, external adapters={installed:.9g}")
        return max(static + clocks, mapped) + installed

    def stage_draw(row):
        return row["constraints"]["thermal"]["board_power_w_per_rank"]

    def check_stage_margin(row, cap, *, reserved_w=0.0):
        assert row["feasible"] is True
        assert cap - stage_draw(row) - reserved_w > 0

    def check_transfer_energy(row):
        terms = [row["link_energy_j_per_request"]]
        for side in ("source", "target"):
            for term in ("buffer", "adapter", "clock", "board_standby"):
                terms.append(row[f"{side}_{term}_j_per_request"])
        assert row["energy_j_per_request"] == pytest.approx(math.fsum(terms), rel=1e-12, abs=0)

    fifo_j = fifo_word_j(transfer["source_adapter"], payload)
    assert fifo_j > 0
    source_switch_j = payload * 8 * adapter_coefficient * 1e-12 + fifo_j
    source_external_w = external_adapter_w(west, "wire", transfer["source_adapter"])
    source_idle_j = source_external_w * occupied
    assert transfer["source_adapter_j_per_request"] == pytest.approx(
        source_switch_j + source_idle_j, rel=1e-12, abs=0)
    check_transfer_energy(transfer)

    standby = board_standby(west, ("wire", transfer["source_adapter"]))
    adapter_w = source_switch_j / stream_s["source"]
    wire_w = wire_j / wire_s
    coincident = standby + adapter_w + wire_w
    tight_cap = (standby + max(adapter_w, wire_w) + coincident) / 2
    check_stage_margin(west, tight_cap, reserved_w=source_external_w)
    cfg_hw = config["pools"]["west"]["hardware"]
    cfg_hw["power_limit_w"] = tight_cap
    design, receipt = tmp_path / "coincident.json", tmp_path / "coincident-result.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design), "--json-out", str(receipt)]) == 2
    console = capsys.readouterr()
    print(console.out, end="")
    tight = json.loads(receipt.read_text())
    refused, = tight["transfers"]
    assert all(row["feasible"] is True for row in tight["stages"])
    tight_west = tight["stages"][0]
    check_stage_margin(tight_west, tight_cap, reserved_w=source_external_w)
    tight_standby = board_standby(tight_west, ("wire", refused["source_adapter"]))
    assert tight_standby == pytest.approx(standby)
    assert standby + max(adapter_w, wire_w) < tight_cap < coincident
    reason, = refused["power_infeasibility_reasons"]
    assert "pool west, link wire adapter and wire stream" in reason
    assert f"requires up to {coincident:.6g} W against the {tight_cap:g} W board limit" in reason
    assert reason in console.err
    assert reason in tight["results"]["infeasibility_reasons"]
    assert tight["results"]["feasible"] is False
    assert tight["results"]["tokens_per_s"] is None
    print(f"coincident W: standby={tight_standby:.9g}, adapter={adapter_w:.9g}, wire={wire_w:.9g}, "
          f"cap={tight_cap:.9g}, combined={coincident:.9g}, stage={stage_draw(tight_west):.9g}")
    for field in ("seconds_per_call", "energy_j_per_request", "adapter_stream_overlap_s_per_request"):
        assert refused[field] == transfer[field]

    # The active wire replaces its own reservation when the schedule can overlap requests.
    edge["overlap"] = True
    reserve_cap = cfg_hw["power_limit_w"] = coincident + wire_w / 2
    with_reserve = evaluate_config(config)
    reserved, = with_reserve["transfers"]
    assert all(row["feasible"] is True for row in with_reserve["stages"])
    reserved_west = with_reserve["stages"][0]
    reserved_load_w = wire_w + external_adapter_w(reserved_west, "wire", reserved["source_adapter"])
    assert reserved_west["constraints"]["thermal"]["board_cap_required_w_per_rank"] == pytest.approx(
        stage_draw(reserved_west) + reserved_load_w)
    check_stage_margin(reserved_west, reserve_cap, reserved_w=reserved_load_w)
    assert board_standby(reserved_west, ("wire", reserved["source_adapter"])) == pytest.approx(standby)
    assert coincident < reserve_cap < coincident + wire_w
    assert "power_infeasibility_reasons" not in reserved
    assert with_reserve["results"]["feasible"] is True
    assert reserved["seconds_per_call"] == transfer["seconds_per_call"]
    assert reserved["energy_j_per_request"] == transfer["energy_j_per_request"]

    edge["overlap"] = False
    config["asserted"] = {"links.wire.message_service_s": {
        "value": f"{wire_s}s", "source": "One payload interval of additional wire hold.", "scope": "links.wire"}}
    sync_pools = {name: pool() for name in config["pools"]}
    for endpoint_pool in sync_pools.values():
        endpoint_pool["hardware"]["clock_domains"] = {"crossing": "four_phase_handshake"}
    sync_config = {**config, "pools": sync_pools}
    sync_loose = evaluate_config(sync_config)
    sync, = sync_loose["transfers"]
    assert "adapter_stream_overlap_s_per_request" not in sync
    assert "power_infeasibility_reasons" not in sync
    assert sync["link_seconds_per_request"] == pytest.approx(2 * wire_s)
    assert sync["link_energy_j_per_request"] == pytest.approx(wire_j)
    sync_west = sync_loose["stages"][0]
    sync_static = board_standby(sync_west, ("wire", sync["source_adapter"]))
    sync_draw = stage_draw(sync_west) + external_adapter_w(sync_west, "wire", sync["source_adapter"])
    # A cap between nominal standby and stage draw requires a lower clock.
    assert sync_static < sync_draw < sync_static + wire_w
    cooling_cap = sync_pools["west"]["hardware"]["power_limit_w"] = (sync_static + sync_draw) / 2
    sync_throttled = evaluate_config(sync_config)
    throttled_west = sync_throttled["stages"][0]
    assert throttled_west["constraints"]["clock_limited_by"] == ["power limit"]
    assert all(row["feasible"] is True for row in sync_throttled["stages"])
    assert "power_infeasibility_reasons" not in sync_throttled["transfers"][0]
    # Under a cap set from the throttled standby, the wire check binds.
    cooled, = sync_throttled["transfers"]
    capped_static = board_standby(throttled_west, ("wire", cooled["source_adapter"]))
    assert capped_static + wire_w < cooling_cap
    check_stage_margin(throttled_west, cooling_cap,
                       reserved_w=external_adapter_w(throttled_west, "wire", cooled["source_adapter"]))
    sync_cap = capped_static + 0.75 * wire_w
    sync_pools["west"]["hardware"]["power_limit_w"] = sync_cap
    sync_control = evaluate_config(sync_config)
    sync_tight, = sync_control["transfers"]
    assert all(row["feasible"] is True for row in sync_control["stages"])
    assert sync_control["stages"][0]["constraints"]["clock_limited_by"] == ["power limit"]
    tight_sync_west = sync_control["stages"][0]
    held_static = board_standby(tight_sync_west, ("wire", sync_tight["source_adapter"]))
    check_stage_margin(tight_sync_west, sync_cap,
                       reserved_w=external_adapter_w(tight_sync_west, "wire", sync_tight["source_adapter"]))
    assert held_static + wire_w / 2 < sync_cap < held_static + wire_w
    reason, = sync_tight["power_infeasibility_reasons"]
    assert "pool west, link wire wire: serving refused" in reason
    assert f"requires up to {held_static + wire_w:.6g} W against the {sync_cap:g} W board limit" in reason
    assert sync_tight["link_seconds_per_request"] == sync["link_seconds_per_request"]
    assert sync_tight["link_energy_j_per_request"] == sync["link_energy_j_per_request"]
    assert sync_throttled["results"]["feasible"] is True
    assert sync_control["results"]["feasible"] is False
    print(f"synchronous W: cooled peak={capped_static + wire_w:.9g}, cooling cap={cooling_cap:.9g}, "
          f"tight peak={held_static + wire_w:.9g}, tight average={held_static + wire_w / 2:.9g}, cap={sync_cap:.9g}")

    # Two physical channels share the endpoints and one carries range-priced events and standby.
    attention, ffn = stage(model, "attention", "west", "decode"), stage(model, "ffn", "east", "decode")
    for row in (attention, ffn):
        row["partition"] = row["name"]
        row["workload"].update(batch=1, context=8)
    forward = {"from": "attention", "to": "ffn", "tensor": "activation", "link": "wire", "overlap": True}
    reverse = {**forward, "from": "ffn", "to": "attention", "link": "return"}
    shared = {**config, "stages": [attention, ffn], "pools": {"west": pool(), "east": pool()},
              "links": {**config["links"], "return": config["links"]["wire"]}, "transfers": [forward, reverse],
              "schedule": {"policy": "layer_pipeline", "requests": {"decode_tokens": 1}},
              "asserted": {"links.wire.endpoints.west.energy_pj_per_bit": {
                  "value": f"{adapter_coefficient}pJ/bit", "source": "Endpoint switching power control.",
                  "scope": "links.wire"}}}
    shared_loose = evaluate_config(shared)
    active, other = shared_loose["transfers"]
    assert active["link"] == "wire" and other["link"] == "return"
    assert active["messages_per_call"] == other["messages_per_call"] == 1
    active_size = active["bytes_per_call"]
    active_stream, _ = adapter_timing(active["source_adapter"], active_size, sending=True)
    active_w = (active_size * 8 * adapter_coefficient * 1e-12
                + fifo_word_j(active["source_adapter"], active_size)) / active_stream + wire_w
    shared_static = board_standby(shared_loose["stages"][0], ("wire", active["source_adapter"]),
                                  ("return", other["target_adapter"]))
    # For the return channel the all-size bound is 1.8 W; its actual message averages 1.2 W.
    extra_hold_s = other["bytes_per_call"] * 8 / (5 * 40e9)
    event_w = 3 * wire_w
    endpoint_w = 1
    priced = {"return": {"range_costs": {
        ("serving_hold", None): ("hold", extra_hold_s / 1e-9),
        ("serving_event", None): ("event", event_w * extra_hold_s / 1e-12),
        ("serving_standby", "west"): ("standby", endpoint_w),
    }}}
    bound = shared_static + active_w + event_w + endpoint_w
    cap = bound - 0.75 * endpoint_w
    shared["pools"]["west"]["hardware"]["power_limit_w"] = cap
    shared_nominal, plan = capture_product(evaluate_config, shared)
    assert all("power_infeasibility_reasons" not in row for row in shared_nominal["transfers"])
    replay = plan.replay(links=priced, view="fixed_clock")
    replay_active, replay_other = replay["transfers"]
    assert all(row["feasible"] is True for row in replay["stages"])
    assert board_standby(replay["stages"][0], ("wire", replay_active["source_adapter"]),
                         ("return", replay_other["target_adapter"])) == pytest.approx(shared_static)
    reason, = replay_active["power_infeasibility_reasons"]
    assert f"requires up to {bound:.6g} W against the {cap:g} W board limit" in reason
    assert "power_infeasibility_reasons" not in replay_other
    assert replay["range_port_costs"]["standby"]["installed_w"] == endpoint_w
    assert replay_other["link_energy_j_per_request"] == pytest.approx(
        (wire_w + event_w) * extra_hold_s, rel=1e-12, abs=0)
    assert replay_other["wire_hold_s_per_request"] == pytest.approx(
        shared_nominal["transfers"][1]["wire_hold_s_per_request"] + extra_hold_s, rel=1e-12, abs=0)
    assert bound - endpoint_w < cap < bound
    check_transfer_energy(replay_active)
    check_transfer_energy(replay_other)
    return_costs = {key: cost for key, cost in priced["return"]["range_costs"].items()
                    if key[0] != "serving_standby"}
    without_standby = plan.replay(links={"return": {"range_costs": return_costs}}, view="fixed_clock")
    _assumed_boundary(without_standby)
    assert all("power_infeasibility_reasons" not in row for row in without_standby["transfers"])
    for collection in ("stages", "transfers"):
        for charged, baseline in zip(replay[collection], without_standby[collection], strict=True):
            assert charged["energy_j_per_request"] == pytest.approx(
                baseline["energy_j_per_request"], rel=1e-12, abs=0)
    for result in (replay, without_standby):
        assert not result.get("placed_adapter_idle")
        assert all(row["replicas"] == 1 for row in result["stages"])
    schedule = without_standby["schedule"]
    interval = max(*schedule["pool_seconds_per_request"].values(), *schedule["link_seconds_per_request"].values())
    assert interval == pytest.approx(schedule["throughput_interval_s"], rel=1e-12, abs=0)
    standby_j = endpoint_w * interval
    assert standby_j > 0
    assert replay["range_port_costs"]["standby"]["local_added_j"] == pytest.approx(standby_j, rel=1e-12, abs=0)
    service_j = math.fsum(row["energy_j_per_request"]
                          for row in (*without_standby["stages"], *without_standby["transfers"]))
    assert without_standby["results"]["energy_j_per_request"] == pytest.approx(service_j, rel=1e-12, abs=0)
    assert replay["results"]["energy_j_per_request"] == pytest.approx(service_j + standby_j, rel=1e-12, abs=0)
    print(f"independent channels J/request: service={service_j:.9g}, return standby={standby_j:.9g}")
    print(f"independent channels W: active and return={bound - endpoint_w:.9g}, "
          f"return standby={endpoint_w:.9g}, cap={cap:.9g}, combined={bound:.9g}")
    for field in ("seconds_per_call", "energy_j_per_request", "adapter_stream_overlap_s_per_request"):
        assert replay_active[field] == shared_nominal["transfers"][0][field]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_scalar_and_one_class_width_two_use_the_same_batch_and_arrival_units(model, tmp_path, capsys):
    from vlsr.cli import main

    cfg = _width_one_handoff(model, pool_hardware=_sram_hardware)
    cfg["schedule"].pop("simulation")
    for stage in cfg["stages"]:
        stage["workload"].update(batch=2, context=8)
    cfg["schedule"]["requests"] = {"decode_tokens": 3}
    path, output = tmp_path / "graph.json", tmp_path / "result.json"

    def render():
        path.write_text(json.dumps(cfg))
        assert main(["design", str(path), "--json-out", str(output)]) == 0
        console = capsys.readouterr().out
        assert console.count("ms/batch") == 3 and "ms/request" not in console
        return json.loads(output.read_text())

    scalar = render()
    for stage in cfg["stages"]:
        stage["workload"].pop("context")
    cfg["schedule"]["requests"] = {"mix": [{"prompt_tokens": 8, "output_tokens": 3}]}
    mix = render()
    assert_published_boundary(scalar)
    assert_published_boundary(mix)
    for key in ("tokens_per_s", "tokens_per_j", "tokens_per_batch", "tokens_per_arrival",
                "energy_j_per_batch", "energy_j_per_arrival"):
        assert scalar["results"][key] == pytest.approx(mix["results"][key], rel=1e-12)
    assert scalar["results"]["tokens_per_request"] == scalar["results"]["tokens_per_batch"] == 6
    assert mix["results"]["tokens_per_request"] == mix["results"]["tokens_per_arrival"] == 3
    assert scalar["schedule"]["legacy_per_request_basis"] == "batch"
    assert mix["schedule"]["legacy_per_request_basis"] == "arrival"
    for key in ("ttft_s", "tpot_s"):
        assert scalar["latency"][key] == pytest.approx(mix["latency"][key])
    for unit in ("batch", "arrival"):
        for key in ("pool_seconds", "link_seconds"):
            assert scalar["schedule"][f"{key}_per_{unit}"] == pytest.approx(mix["schedule"][f"{key}_per_{unit}"])
        for collection in ("stages", "transfers"):
            for left, right in zip(scalar[collection], mix[collection]):
                assert left[f"calls_per_{unit}"] == right[f"calls_per_{unit}"]
                assert left[f"energy_j_per_{unit}"] == pytest.approx(right[f"energy_j_per_{unit}"])
    assert scalar["schedule"]["expected_response_latency_s_per_arrival"] == pytest.approx(
        mix["schedule"]["expected_response_latency_s_per_arrival"])


def test_serving_pool_crossings_keep_their_upper_bound(model, tmp_path, capsys):
    from vlsr.cli import main
    from test_expert_routing import _assert_run_time_upper_bound

    config = {"pools": {"west": {"hardware": hardware()}}, "stages": [stage(model, "generate", "west", "decode")],
              "options": {"exclude_terms": ["thermal"]},
              "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2}}}
    design, output = tmp_path / "serving.json", tmp_path / "result.json"
    design.write_text(json.dumps(config))
    assert main(["design", str(design), "--json-out", str(output)]) == 0
    result = json.loads(output.read_text())
    domains, = [row["constraints"]["clock_domains"] for row in result["stages"]]
    _assert_run_time_upper_bound(domains, "model inference requests", capsys.readouterr().out)
