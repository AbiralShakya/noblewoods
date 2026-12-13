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


POWER_DELIVERY_GAP = "hardware.power_delivery: routed transport needs a joint endpoint load and supplied-die map"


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
    result, schedule = graph["results"], graph["schedule"]
    assert result["feasible"] is None
    assert result["feasibility_status"] == "unverified"
    assert not result["infeasibility_reasons"]
    assert result["tokens_per_s"] is None
    assert result["tokens_per_j"] is None
    assert graph["thermal"]["status"] == "unqualified joint schedule"
    for pool in graph["hardware"]["pools"].values():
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
    assert transfer["energy_j_per_batch"] == pytest.approx(
        transfer["source_copy_j_per_batch"] + transfer["link_energy_j_per_batch"]
        + transfer["target_copy_j_per_batch"])
    # Excluding thermal also excludes the delivery heat map that prices step energy.
    gap = POWER_DELIVERY_GAP if junction else "hardware.power_delivery: excluded by the caller: exclude_terms"
    for stage, end in zip(stages, ("source", "target")):
        ledger = stage["constraints"]
        assert stage["feasible"] is None
        assert not stage["infeasibility_reasons"]
        assert fsum(ledger["critical_path_seconds"].values()) == pytest.approx(stage["seconds_per_call"])
        # Routed power delivery needs the joint endpoint load, so the step energy
        # ledger is withheld at every level instead of published from a partial sum.
        assert ledger["metric_coverage"]["step_energy"] == [gap]
        assert ledger["energy_j_per_rank"] is None and ledger["energy_j_system"] is None
        assert all(stage[f"energy_j_per_{unit}"] is None for unit in ("call", "request", "batch", "arrival"))
        assert stage["nominal_feasible"] is True
        partitions = ledger["stage_constraints"]
        assert [part["rank_ids"] for part in partitions] == [[0], [1]]
        assert all(part["energy_j_per_request"] is None and part["energy_by_component_j"] is None
                   for part in partitions)
        assert ledger["path_costs"]
        for part in partitions:
            local = part["constraints"]
            assert local["energy_j_per_rank"] is None
            assert local["metric_coverage"]["step_energy"] == [gap]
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
                if "margin_c" in thermal:
                    assert thermal["margin_c"] >= 0
                    assert thermal["tj_c"]
                else:
                    # The power map waits on the same routed delivery load as the energy ledger.
                    assert POWER_DELIVERY_GAP.endswith(thermal["allowed_power_scale_reason"])
                    assert thermal.get("grid_status", {}).get("status", "unqualified") == "unqualified"
        assert stage["fixed_operation_time"]["launch_dispatch"]["exposed_s"] > 0
        assert schedule["pool_seconds_per_batch"][stage["pool"]] == pytest.approx(
            stage["service_seconds_per_batch"] + transfer[f"{end}_copy_s_per_batch"])
        for capacity in schedule["shared_pool_capacity"][stage["pool"]].values():
            assert capacity["persistent_bytes"] + capacity["workspace_bytes"] <= capacity["capacity_bytes"]

    assert schedule["link_seconds_per_batch"][transfer["link"]] == transfer["wire_hold_s_per_batch"]
    interval = max(*schedule["pool_seconds_per_batch"].values(), *schedule["link_seconds_per_batch"].values())
    assert schedule["throughput_interval_s_per_batch"] == pytest.approx(interval)
    assert schedule["expected_batch_latency_s"] == pytest.approx(
        fsum(s["service_seconds_per_batch"] for s in stages) + transfer["seconds_per_batch"])
    # Request energy is withheld with the stage ledgers it would sum.
    assert all(result[f"energy_j_per_{unit}"] is None for unit in ("request", "batch", "arrival"))
    assert "placed_adapter_idle" not in graph
    assert result["tokens_per_arrival"] == pytest.approx((3 * 2 + 3) / 4)
    assert result["nominal_tokens_per_s"] == pytest.approx(result["tokens_per_batch"] / interval)
    assert result["nominal_tokens_per_j"] is None
    assert graph["latency"]["ttft_basis"] == "terminal prefill sampling"
    chunks = stages[0]["prompt_chunks"]
    assert [(row["cached_prefix"], row["query_tokens"], row["emit_logits"]) for row in chunks] == [
        (0, 4, False), (4, 4, True)]
    assert sum(row["seconds"] for row in chunks) > stages[0]["seconds_per_call"]
    assert [row["decode_trajectory"]["contexts"] for row in schedule["request_distribution"]["cohorts"]] == [[5], [9, 10]]
    assert graph["cost_proxy"]["total_usd"]["central"] > 0
    serving = graph["simulation"]
    assert serving["feasibility_status"] == "unverified"
    assert serving["unverified_reasons"]
    assert serving["joint_thermal"]["status"] == "unqualified joint schedule"
    # Opaque protocol and cross-partition dispatch timing are disclosed and
    # withhold selected goodput while the priced nominal service can reconcile.
    assert serving["best"] is None
    assert serving["precision_reasons"]
    assert serving["candidates"] == []
    simulation, = serving["nominal_candidates"]
    assert simulation["slo_output_tokens_per_s"] is None
    assert simulation["energy_j"] is None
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
    assert simulation["nominal_energy_j"] is None and simulation["service_energy_j"] is None
    assert simulation["nominal_output_tokens_per_j"] is None
    assert simulation["idle_energy_j"] > 0
    assert simulation["output_tokens_per_s"] == pytest.approx(
        simulation["emitted_output_tokens"] / simulation["measurement_s"])
    assert "Nominal throughput" in console.out
    assert "energy efficiency unverified" in console.out and "Nominal energy" not in console.out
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
    carrier["esd"] = {"model": "cdm", "ipeak_ma": {
        "value": 100_000, "source": "Limiting case for a clamp larger than a pad site.", "scope": "link",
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
