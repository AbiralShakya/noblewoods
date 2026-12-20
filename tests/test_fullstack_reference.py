from hashlib import sha256
from math import fsum
import os
from pathlib import Path
import json
from shutil import which

import pytest
import yaml

from noblewoods.backends import hotspot
from noblewoods.backends.builtin import resolve_stack_path
from noblewoods.cli import main
from noblewoods.design import _hardware
from noblewoods.fabric import compile_fabric
from noblewoods.floorplan_export import generate_floorplan

pytestmark = pytest.mark.usefixtures("hotspot_default")


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "design"
REFERENCE = EXAMPLES / "fullstack_reference.yaml"


# HBM device energy, standby and the attachment DQ path carry labeled engineering estimates, so none of
# them withholds energy. With the package solved, transport outside each stage call loads the supply grids
# as a labeled upper bound, so step energy publishes. Excluding the package solve withholds it.
HBM_DYNAMIC_GAPS = {"links.hbm_attachment.energy_pj_per_bit"}
HBM_IDLE_GAPS = {"links.hbm_attachment.leakage_w_per_lane"}
HBM_DEVICE_ESTIMATES = {"memory.hbm.energy_pj_per_bit", "memory.hbm.leakage_w"}


def _fullstack_reference(tmp_path, capsys, *, junction, qualified=False):
    reference = REFERENCE
    if not junction:
        raw = yaml.safe_load(REFERENCE.read_text())
        raw["options"].setdefault("exclude_terms", []).append("thermal")
        for stage in raw["stages"]:
            workload = stage["workload"]
            workload["model"] = str(EXAMPLES / workload["model"])
        reference = tmp_path / REFERENCE.name
        reference.write_text(yaml.safe_dump(raw))
    output = tmp_path / "design.json"
    status = main(["design", str(reference), "--offline", "--json-out", str(output)])
    console = capsys.readouterr()
    assert status == 0, console.err
    assert not console.err
    graph = json.loads(output.read_text())
    dispatch_models = [(graph["fixed_operation_time"]["launch_dispatch"], None)]
    flit_links = []
    consumers = set()
    while dispatch_models:
        model, consumer = dispatch_models.pop()
        consumer = model.get("consumer", consumer)
        dispatch_models.extend((call, consumer) for call in model.get("call_models", ()))
        if phy := model.get("sources", {}).get("flit_operating_point"):
            flit_links.append(phy)
            consumers.add((consumer["stage"], consumer["pool"]))
    assert consumers == {("encode", "prompt"), ("emit", "generation")}
    for stage, pool in consumers:
        assert f"Dispatch consumer {stage} | pool {pool}" in console.out
    assert all(link["installed_bytes_per_s_per_direction"] == 128e9
               and link["tlp_region_bytes_per_s_per_direction"] == 118e9
               and link["flit_serialization_s"] == 2e-9 for link in flit_links)
    assert "PCIe Gen6 ×16 | 64 GT/s/lane, 32 GBd/lane PAM4 FLIT" in console.out
    assert "FLIT regions | TLP 236 B, DLP 6 B, CRC 8 B, FEC 6 B" in console.out
    assert "128 GB/s installed, 118 GB/s TLP region per direction | 2 ns/FLIT" in console.out
    assert all("flow-control credits available" in link["service_scope"]
               and link["service_scope"] in console.out for link in flit_links)
    result, schedule = graph["results"], graph["schedule"]
    assert not result["infeasibility_reasons"]
    assert graph["latency"]["timing_status"] == "complete"
    if junction:
        assert result["feasible"] is True and result["feasibility_status"] == "feasible"
        assert graph["latency"]["slo_tokens_per_s"] > 0
        assert result["tokens_per_j"] == pytest.approx(result["tokens_per_request"] / result["energy_j_per_request"])
        assert result["tokens_per_j"] > 0 and not result.get("metric_coverage")
    else:
        assert result["feasible"] is None and result["feasibility_status"] == "unverified"
        assert graph["latency"]["slo_tokens_per_s"] is None
        assert result["tokens_per_s"] is None
        assert result["tokens_per_j"] is None
    assert graph["thermal"]["status"] == "assumed package boundary"
    for pool in graph["hardware"]["pools"].values():
        dram = pool["fabric"]["memory"]["hbm"]["dram_energy"]
        # The device core takes labeled estimates. The routed lane plus the device-side estimate prices DQ once.
        assert dram["status"] == "estimated defaults"
        assert dram["missing"] == []
        device = pool["fabric"]["link_circuits"]["hbm_attachment"]["hbm_device_dq_estimate"]
        assert device["classification"] == "engineering estimate"
        assert dram["dq_attachment_pj_per_bit"] > device["pj_per_bit"] > 0
        quantities = dram["quantities"]
        assert set(quantities) == {"read_pj_per_dq_bit", "write_pj_per_dq_bit", "activation_precharge_pj_per_page",
                                   "refresh_w_per_instance", "standby_w_per_instance"}
        for row in quantities.values():
            assert row["basis"] == "estimate" and row["label"].startswith("engineering estimate") and row["value"] > 0
        placement = pool["fabric"]["floorplan"]
        assert placement["default_assumptions"]["bus.clock_ghz"]["value"] == placement["bus"]["clock_ghz"]

    stages = graph["stages"]
    transfer, = graph["transfers"]
    assert transfer["overlap"]
    assert transfer["length_source"] == "placement"
    assert transfer["length_mm"] == pytest.approx(2)
    shards = transfer["placed_shards"]
    assert [row["chip"] for row in shards] == [0, 1]
    assert [row["bytes_per_call"] for row in shards] == [1024, 1024]
    for shard in shards:
        serdes = shard["transceiver"]
        assert serdes["eye_v"] >= serdes["eye_min_v"] > 0
        assert serdes["clock_lanes"] == 1
        assert shard["installed_bytes_per_s"] == pytest.approx(
            serdes["lanes"] * serdes["lane_rate_gbps"] * 1e9 / 8)
    assert transfer["bandwidth_bytes_per_s"] == fsum(row["installed_bytes_per_s"] for row in shards)
    assert 0 < transfer["propagation_s"] < transfer["latency_s"]
    assert transfer["link_energy_j_per_batch"] == pytest.approx(
        1280 * 8 * transfer["energy_pj_per_bit"] * 1e-12)
    assert transfer["source_copy_s_per_batch"] > 0
    assert transfer["target_copy_s_per_batch"] > 0
    assert transfer["seconds_per_batch"] == pytest.approx(
        transfer["source_copy_s_per_batch"] + transfer["wire_hold_s_per_batch"]
        + transfer["wire_completion_delay_s_per_batch"] + transfer["target_copy_s_per_batch"])
    # With the HBM attachment priced, endpoint board standby closes and the transfer energy is the sum of its parts.
    for side in ("source", "target"):
        assert transfer[f"{side}_board_standby_j_per_batch"] > 0
        assert transfer[f"{side}_copy_j_per_batch"] > 0
        assert transfer[f"{side}_clock_j_per_batch"] > 0
    assert transfer["energy_j_per_batch"] == pytest.approx(transfer["link_energy_j_per_batch"] + fsum(
        transfer[f"{side}_{part}_j_per_batch"] for side in ("source", "target")
        for part in ("copy", "clock", "board_standby")))

    def check_coverage(ledger):
        coverage = ledger.get("metric_coverage") or {}
        if junction:
            assert not any(coverage.values()), coverage
            return
        delivery, = (path for path in coverage["step_energy"] if path.startswith("hardware.power_delivery:"))
        assert delivery == "hardware.power_delivery: excluded by the caller: exclude_terms"
        assert not (HBM_DYNAMIC_GAPS | HBM_IDLE_GAPS | HBM_DEVICE_ESTIMATES) & {
            path for paths in coverage.values() for path in paths}

    for stage, end in zip(stages, ("source", "target")):
        ledger = stage["constraints"]
        assert stage["feasible"] is (True if junction else None)
        assert not stage["infeasibility_reasons"]
        assert fsum(ledger["critical_path_seconds"].values()) == pytest.approx(stage["seconds_per_call"])
        check_coverage(ledger)
        if junction:
            cap = ledger["evaluated_limits"]["package.power_limit_w"]
            assert cap["limit_w_per_rank"] == 160 and cap["evaluated_ranks"] == 2
            # Each stage ledger publishes once every partition's supply grid is solved.
            assert fsum(ledger["energy_j_system"].values()) == pytest.approx(stage["energy_j_per_call"])
            assert all(stage[f"energy_j_per_{unit}"] > 0 for unit in ("call", "request", "batch", "arrival"))
            for rank, row in ledger["rank_power"].items():
                assert row["die_power_upper_w"] < row["board_power_upper_w"] < 160
        else:
            assert "package.power_limit_w" not in ledger.get("evaluated_limits", {})
            for part in ledger["stage_constraints"]:
                assert part["constraints"]["thermal"]["status"] == "counterfactual: thermal excluded"
            # Without the package solve the step energy ledger is withheld at every level.
            assert ledger["energy_j_per_rank"] is None and ledger["energy_j_system"] is None
            assert all(stage[f"energy_j_per_{unit}"] is None for unit in ("call", "request", "batch", "arrival"))
        assert stage["nominal_feasible"] is junction
        partitions = ledger["stage_constraints"]
        assert [part["rank_ids"] for part in partitions] == [[0], [1]]
        assert all((part["energy_j_per_request"] is not None and part["energy_by_component_j"] is not None)
                   is junction for part in partitions)
        assert ledger["path_costs"]
        for part in partitions:
            local = part["constraints"]
            assert (local["energy_j_per_rank"] is not None) is junction
            check_coverage(local)
            clock_tree = local["clock_domains"]["distribution"]["charged_energy"]
            assert clock_tree["energy_j"] == pytest.approx(fsum(row["energy_j"] for row in clock_tree["domains"].values()))
            assert clock_tree["energy_j"] > 0
            assert local["bytes_moved_by_tier"]["carrier"] > 0
            tag = local["hardware_cache"]["tagged"]
            assert tag["next_tier"] == "hbm"
            weight = tag["by_tensor_class"]["weight"]
            if qualified:
                assert tag["affine_windows"]["symbolic"] > 0
                assert not tag["uncovered_reasons"].get("HayStack executable unavailable")
                assert weight["read_requests"] > weight["bounded_read_requests"]
                assert weight["covered_read_bytes"] > 0
            if weight["read_requests"]:
                fills = weight["fill_reads"] + weight["fill_for_store"]
                assert weight["array_read_bytes"] == (weight["read_requests"] + weight["writebacks"]) * 64
                assert weight["array_write_bytes"] == (weight["write_requests"] + fills) * 64
                assert weight["cache_backing_read_bytes"] >= fills * 64 > 0
                assert weight["cache_backing_bytes"] == (
                    weight["cache_backing_read_bytes"] + weight["cache_backing_write_bytes"])
            else:
                assert not qualified
                assert tag["uncovered_reasons"]["HayStack executable unavailable"] > 0
                assert weight["bypass_backing_read_bytes"] > 0
            assert local["dram_timing"]["hbm"]
            if junction:
                thermal = local["thermal"]
                assert thermal["model"] == "hotspot"
                assert not any(path in (thermal.get("allowed_power_scale_reason") or "") for path in HBM_DYNAMIC_GAPS)
                # Each partition's package and carrier supply grid are solved with the transport bound.
                assert thermal["status"] == "within modeled junction limit" and thermal["margin_c"] > 0
                assert "pdn_grid_status" not in thermal
                assert thermal["pdn_grid_loss"]["carrier"]["active_grid_loss_w_per_rank"] > 0
                bound = thermal["grid_transport_bound"]
                assert bound["classification"] == "upper bound" and bound["serving_reserve_w"] > 0
                assert bound["w_per_rank"] == pytest.approx(bound["serving_reserve_w"] + bound["routed_endpoint_w"])
                # The 160 W per-rank board cap is checked with both serving and routed endpoint power.
                assert local.get("board_power_constraint") is None
                assert thermal["board_limit_exceeded"] is False
                assert thermal["board_cap_required_w_per_rank"] == pytest.approx(
                    thermal["board_power_w_per_rank"] + bound["w_per_rank"])
                assert thermal["board_cap_required_w_per_rank"] < 160
        assert stage["fixed_operation_time"]["launch_dispatch"]["exposed_s"] > 0
        assert schedule["pool_seconds_per_batch"][stage["pool"]] == pytest.approx(
            stage["service_seconds_per_batch"] + transfer[f"{end}_copy_s_per_batch"])
        for capacity in schedule["shared_pool_capacity"][stage["pool"]].values():
            assert capacity["persistent_bytes"] + capacity["workspace_bytes"] <= capacity["capacity_bytes"]

    assert schedule["link_seconds_per_batch"][transfer["link"]] == transfer["wire_hold_s_per_batch"]
    interval = max(*schedule["pool_seconds_per_batch"].values(), *schedule["link_seconds_per_batch"].values())
    if junction:
        assert schedule["throughput_interval_s_per_batch"] == pytest.approx(interval)
    else:
        assert schedule["throughput_interval_s_per_batch"] is None
    assert schedule["expected_batch_latency_s"] == pytest.approx(
        fsum(s["service_seconds_per_batch"] for s in stages) + transfer["seconds_per_batch"])
    if junction:
        request_j = result["energy_j_per_request"]
        adapter_delta = fsum(row["energy_j_per_request"] - row["in_stage_energy_j_per_request"]
                             for row in graph["placed_adapter_idle"].values())
        expected_j = fsum(s["energy_j_per_request"] for s in stages) + transfer["energy_j_per_request"] + adapter_delta
        assert request_j == pytest.approx(expected_j, rel=1e-10, abs=1e-15)
        assert all(result[f"energy_j_per_{unit}"] == request_j for unit in ("batch", "arrival"))
    else:
        # Request energy is withheld with the stage ledgers it would sum.
        assert all(result[f"energy_j_per_{unit}"] is None for unit in ("request", "batch", "arrival"))
    if junction:
        idle = graph["placed_adapter_idle"]
        assert set(idle) == {stage["pool"] for stage in stages}
        for row in idle.values():
            assert row["energy_j_per_request"] == pytest.approx(fsum(row["watts_by_chip"]) * interval)
            assert 0 < row["in_stage_energy_j_per_request"] <= row["energy_j_per_request"]
    else:
        assert "placed_adapter_idle" not in graph
    assert result["tokens_per_arrival"] == pytest.approx((3 * 2 + 3) / 4)
    # The rate publishes under the assumed package boundary.
    if junction:
        assert result["tokens_per_s"] == pytest.approx(result["tokens_per_batch"] / interval)
    assert (result["tokens_per_j"] is not None) is junction
    assert result.get("nominal_tokens_per_s") is None and result.get("nominal_tokens_per_j") is None
    assert graph["latency"]["ttft_basis"] == "terminal prefill sampling"
    chunks = stages[0]["prompt_chunks"]
    assert [(row["cached_prefix"], row["query_tokens"], row["emit_logits"]) for row in chunks] == [
        (0, 4, False), (4, 4, True)]
    assert sum(row["seconds"] for row in chunks) > stages[0]["seconds_per_call"]
    assert [row["decode_trajectory"]["contexts"] for row in schedule["request_distribution"]["cohorts"]] == [[5], [9, 10]]
    if junction:
        assert graph["cost_proxy"]["total_usd"]["central"] > 0
    else:
        assert graph["cost_proxy"] is None and graph["slo_cost_proxy"] is None
    serving = graph["simulation"]
    # The assumed package boundary stands in for unsolved joint heat only.
    joint = serving["joint_thermal"]
    assert joint["status"] == "assumed package boundary" and joint["assumed"] is True
    reasons = serving.get("unverified_reasons", [])
    if junction:
        # Each stage's board power and endpoint thermal constraints resolve on the solved packages.
        assert reasons == []
        assert "routed transport needs a joint endpoint load" not in json.dumps(graph)
        assert "unsolved_stage_status" not in joint
        assert joint["min_stage_margin_c"] == pytest.approx(min(
            part["constraints"]["thermal"]["margin_c"] for stage in stages
            for part in stage["constraints"]["stage_constraints"]))
    else:
        # Without the package solve each stage's board power and endpoint thermal constraints stay
        # unresolved, so the simulation stays unverified and names them.
        assert serving["feasibility_status"] == "unverified"
        for name in ("emit", "encode"):
            reason, = (line for line in reasons
                       if line.startswith(f"stage {name} pipeline: board_power_constraint unresolved"))
            assert "hardware.power_delivery: excluded by the caller" in reason
        # The stage records carry no solved junction margin, so the boundary names them unsolved.
        assert joint["unsolved_stage_status"] == ["assumed package boundary"] and "min_stage_margin_c" not in joint
    assert not serving.get("precision_reasons")
    assert "nominal_candidates" not in serving
    simulation, = serving["candidates"]
    if junction:
        assert serving["best"] is not None
        assert simulation["completed_requests"] == simulation["arrivals"] > 0
        assert simulation["slo_output_tokens_per_s"] == pytest.approx(simulation["output_tokens_per_s"])
        assert serving["best"]["slo_output_tokens_per_s"] == simulation["slo_output_tokens_per_s"]
    else:
        assert serving["best"] is None and simulation["slo_output_tokens_per_s"] is None
        assert simulation["nominal_slo_output_tokens_per_s"] > 0
    assert (simulation["energy_j"] is not None) is junction
    assert simulation["ttft"]["mean_s"] > 0
    assert simulation["tpot"]["mean_s"] > 0
    busy = simulation["transfer_service_by_stage"]
    assert len(busy) == 5
    payload, = {row["started_payload_bytes"] for row in busy.values()}
    assert payload > 0
    assert busy["link:kv_serial:wire"]["occupied_seconds"] == pytest.approx(
        payload / transfer["bandwidth_bytes_per_s"])
    assert busy["link:kv_serial:wire"]["service_energy_j"] == pytest.approx(
        payload * 8 * transfer["energy_pj_per_bit"] * 1e-12)
    assert simulation["output_emissions_by_stage"]["encode"] == simulation["completed_requests"]
    assert simulation["batch_calls_by_stage"]["encode"] > simulation["output_emissions_by_stage"]["encode"]
    assert fsum(simulation["output_emissions_by_stage"].values()) == simulation["emitted_output_tokens"]
    # Installed idle closes with the priced HBM attachment.
    assert simulation["idle_energy_j"] > 0
    assert "nominal_energy_j" not in simulation and "nominal_output_tokens_per_j" not in simulation
    if junction:
        # All completed requests meet both latency targets.
        assert simulation["service_energy_j"] > 0
        assert simulation["energy_j"] == pytest.approx(simulation["service_energy_j"] + simulation["idle_energy_j"])
        assert simulation["output_tokens_per_j"] == pytest.approx(
            simulation["emitted_output_tokens"] / simulation["energy_j"])
        assert simulation["slo_output_tokens_per_j"] == pytest.approx(simulation["output_tokens_per_j"])
    else:
        assert simulation["service_energy_j"] is None and simulation["output_tokens_per_j"] is None
    assert simulation["output_tokens_per_s"] == pytest.approx(
        simulation["emitted_output_tokens"] / simulation["measurement_s"])
    from noblewoods.cli import _format_quantity

    assert "Thermal boundary [assumed]" in console.out
    if junction:
        rate = _format_quantity(result["tokens_per_s"])
        efficiency = _format_quantity(result["tokens_per_j"])
        assert f"  {rate} tokens/s (output tokens) | {efficiency} tokens/J" in console.out
        assert "Nominal throughput" not in console.out and "Nominal energy" not in console.out
        assert "Best SLO goodput" in console.out
        assert f"Simulated mean TTFT {_format_quantity(simulation['ttft']['mean_s'])} s" in console.out
    else:
        assert "Throughput unverified | energy efficiency unverified" in console.out
        assert "Simulated SLO goodput unverified" in console.out
    assert "mean TTFT" in console.out and "mean TPOT" in console.out
    assert console.out.count("Bond energy with ESD setting") == len(stages)


def test_fullstack_reference(tmp_path, capsys):
    junction = hotspot.available()
    haystack = which(os.getenv("NOBLEWOODS_HAYSTACK", "haystack"))
    qualified = os.getenv("NW_FULLSTACK_QUALIFY") == "1" or bool(junction and haystack)
    if qualified:
        assert junction, "Qualification requires the manifest-checked HotSpot binary"
        assert haystack, "Qualification requires patched HayStack"
        _, receipt = hotspot.find_binary()
        assert receipt["commit"] == "9f92256f7a45db6057c809e94fcd224ddad9157a"
        assert receipt["make_flags"] == "SUPERLU=1"
        patches = EXAMPLES.parents[1] / "third_party" / "hotspot" / "patches"
        assert {row["name"]: row["sha256"] for row in receipt["patches"]} == {
            path.name: sha256(path.read_bytes()).hexdigest() for path in patches.glob("*.patch")}
    _fullstack_reference(tmp_path, capsys, junction=junction, qualified=qualified)


def test_inherited_thermal_stack_resolution(tmp_path, monkeypatch):
    fixture = EXAMPLES.parents[1] / "physical/hotspot/stacks/tile45_3d_sram_on_top.yaml"
    declaring_dir = tmp_path / "systems"
    declaring_dir.mkdir()
    sibling = declaring_dir / fixture.name
    sibling.write_text(fixture.read_text())
    (declaring_dir / "module.yaml").write_text(yaml.safe_dump({"cooling": {"thermal_stack": sibling.name}}))
    monkeypatch.chdir(tmp_path)
    hardware = _hardware({"extends": "systems/module.yaml"}, tmp_path)
    assert resolve_stack_path(hardware["cooling"]["thermal_stack"]) == sibling


def test_strong_carrier_clamp_reduces_lanes_and_is_charged_on_each_die():
    raw = yaml.safe_load(REFERENCE.read_text())["pools"]["prompt"]["hardware"]
    raw["floorplan"]["dies"]["logic"]["blocks"].pop("serving/kv_serial")
    tier = next(tier for tier in raw["tiers"] if tier["name"] == "hbm")
    tier["rates"].pop("channel_interleave_bytes")
    normal = compile_fabric(raw)
    hbm = next(level for level in normal.memory if level.name == "hbm")
    assert hbm.channel_interleave_bytes == hbm.dram_timing["organization"]["burst_bytes"]
    carrier = raw["carrier_link"]
    # The one-row-per-cycle weight port caps demand at 256 lanes; this clamp leaves fewer lanes in the window.
    carrier["esd"] = {"model": "cdm", "ipeak_ma": {
        "value": 200_000, "source": "Limiting case for a clamp larger than a pad site.", "scope": "link",
    }}
    strong = compile_fabric(raw)
    bond = strong.link("carrier_bond")
    detail = strong.meta["fabric"]["carrier_link"]
    assert bond.lane_area_um2 > detail["pitch_um"] ** 2
    assert detail["active_lanes"] == int(detail["window_mm2"] * detail["data_fraction"] * 1e6 / bond.lane_area_um2)
    assert detail["active_lanes"] < normal.link("carrier_bond").lanes
    assert detail["capacity_bytes_per_s"] == bond.bandwidth_bytes_per_s
    for die in strong.meta["fabric"]["dies"]:
        window, = die["placement_budget"]["bond_windows"]
        assert window["pad_area_mm2"] == pytest.approx(bond.lanes * bond.lane_area_um2 / (1e6 * detail["data_fraction"]))


def test_generated_floorplan_places_tagged_cache():
    raw = _hardware(yaml.safe_load((EXAMPLES / "on_die_tagged_cache.yaml").read_text())["hardware"], EXAMPLES)
    plan, fabric, _ = generate_floorplan(raw, {})
    tagged = plan["dies"]["compute"]["blocks"]["sram/tagged/0/0"]
    assert tagged["width_mm"] * tagged["height_mm"] == pytest.approx(fabric["memory"]["tagged"]["area_mm2"])
    assert any(route["from"] == "sram/tagged/0/0" for route in fabric["floorplan"]["routes"])
