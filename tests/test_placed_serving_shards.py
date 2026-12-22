"""Reconcile a placed KV handoff and directed tensor collectives on one interposer."""

import json
from copy import deepcopy
from dataclasses import replace
from math import ceil

import pytest

from vlsr.backends import hotspot
from vlsr.cli import _print_inspection, _print_serving_result
from vlsr.design import evaluate_config, inspect_config
from vlsr.fabric_collectives import placed_collective
from vlsr.floorplan_network import phase_times, port_loads, port_pairs, shared_wire_id, wire_loads
from vlsr.serving import evaluate_serving_config
from vlsr.spec import Interconnect

from test_serving_invariants import model, stage
from thermal_boundary import assert_assumed_boundary

pytestmark = pytest.mark.usefixtures("hotspot_default")


def _pool(positions):
    def block(x, y, width, height, **options):
        return dict(x_mm=x, y_mm=y, width_mm=width, height_mm=height, **options)

    return {
        "package": "assembly",
        "hardware": {
            "format": "vlsr.fabric/1", "name": "placed_sram",
            "source": "Hypothetical assembled SRAM modules for a geometry sensitivity study.",
            "timing_pipeline": "compact",
            "logic": {"profile": "banked_45nm", "array_count": 1},
            "dies": [{"name": "logic", "role": "logic", "node": "freepdk45", "area_mm2": 440}],
            "tiers": [{"name": "local", "technology": "sram", "attachment": "on_die", "host": "logic",
                       "size": "2MiB", "regions": 1, "active_banks_per_region": 8,
                       "classes": ["weight", "embedding_table", "activation", "kv_cache"]}],
            "system": {
                "packages": 1, "chips_per_package": 2,
                "within": {"attachment": "cache_bridge", "host": "logic", "lanes": 8, "lane_gbps": 1,
                           "links_per_chip": 1, "topology": "ring", "interposer_pitch_um": 45},
            },
            "floorplan": {
                "dies": {"logic": {"width_mm": 22, "height_mm": 20, "blocks": {
                    "array/0": block(6, 3, 8, 11),
                    "sram/local/0/0": block(14, 3, 7, 10),
                    "collective/within/0": block(7, 19, 2, 1, side="north", source="Collective port envelope."),
                    "serving/handoff": block(21, 14, 1, 2, side="east", source="Serving transceiver envelope."),
                }}},
                "package": {
                    "frame": "assembly", "width_mm": 48, "height_mm": 41,
                    "chips": [{"dies": {"logic": {"x_mm": x, "y_mm": y, "orientation": orientation}}}
                              for x, y, orientation in positions],
                },
            },
        },
    }


def _graph(model):
    prompt = _pool([(0, 0, "N"), (0, 21, "FS")])
    decode = _pool([(24, 0, "FN"), (24, 21, "S")])
    return {
        "pools": {"prompt": prompt, "decode": decode},
        "stages": [stage(model, "ingest", "prompt", "prefill", tp=2), stage(model, "emit", "decode", "decode", tp=2)],
        "links": {"handoff": {"lanes": 16, "derive": {
            "kind": "serdes", "medium": "interposer", "pitch_um": 45, "clock_ghz": 0.75, "mux_ratio": 9,
            "transceiver": {"clocking": "forwarded", "lanes_per_clock": 16, "ffe_post": "auto"},
            "esd": {"model": "cdm", "target_v": 5},
        }}},
        "transfers": [{"from": "ingest", "to": "emit", "tensor": "kv_cache", "link": "handoff", "overlap": True}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 2}},
        "options": {"estimate_range": False},
    }


def test_placed_shard_handoff_and_collective(model, tmp_path, capsys):
    config = _graph(model)
    moved = deepcopy(config)
    moved["pools"]["decode"]["hardware"]["floorplan"]["package"]["chips"][1]["dies"]["logic"]["x_mm"] = 25

    nominal = evaluate_serving_config(config, tmp_path, detail=True)
    shifted = evaluate_serving_config(moved, tmp_path, detail=True)
    narrower = deepcopy(moved)
    narrower["pools"]["decode"]["hardware"]["system"]["within"]["lanes"] = 1
    narrowed = evaluate_serving_config(narrower, tmp_path, detail=True)
    shared = deepcopy(narrower)
    shared["pools"]["decode"]["hardware"]["system"]["within"]["shared_directions"] = True
    contended = evaluate_serving_config(shared, tmp_path, detail=True)
    old, = nominal["transfers"]
    new, = shifted["transfers"]
    first, second = new["placed_shards"]
    assert [row["length_mm"] for row in old["placed_shards"]] == [2, 2]
    assert [first["length_mm"], second["length_mm"]] == [2, 3]
    assert old["bytes_per_call"] == new["bytes_per_call"] == 8192
    for field in ("wire_hold_s_per_call", "wire_j_per_call", "wire_completion_s_per_call"):
        assert first[field] == old["placed_shards"][0][field]
    assert first["bytes_per_call"] == second["bytes_per_call"] == new["bytes_per_call"] / 2
    assert [first["source_pin_mm"], first["target_pin_mm"]] == [(22, 15), (24, 15)]
    assert new["bandwidth_bytes_per_s"] == 2 * first["installed_bytes_per_s"]
    assert new["aggregate_capacity_bytes_per_s"] == sum(row["effective_bytes_per_s"] for row in (first, second))
    assert new["effective_bandwidth_bytes_per_s"] == pytest.approx(new["bytes_per_call"] / new["seconds_per_call"])
    assert new["effective_bandwidth_bytes_per_s"] < new["aggregate_capacity_bytes_per_s"]
    assert second["wire_hold_s_per_call"] == pytest.approx(second["bytes_per_call"] / second["installed_bytes_per_s"])
    assert new["link_seconds_per_request"] == max(row["wire_hold_s_per_call"] for row in (first, second))
    assert new["wire_completion_delay_s_per_request"] == pytest.approx(second["wire_completion_s_per_call"])
    assert new["link_energy_j_per_request"] == pytest.approx(sum(
        row["bytes_per_call"] * 8e-12 * row["wire_pj_per_bit"] for row in (first, second)))
    assert second["wire_j_per_call"] > first["wire_j_per_call"]
    assert new["seconds_per_call"] > old["seconds_per_call"]
    for side, pool in (("source", "prompt"), ("target", "decode")):
        installed = shifted["placed_adapter_idle"][pool]
        assert installed["watts_by_chip"] == [row[f"{side}_adapter"]["idle_w"] for row in (first, second)]
        assert new[f"{side}_adapter_j_per_request"] == pytest.approx(
            sum(row[f"{side}_adapter"]["energy_j"] for row in (first, second)))
    assert new["energy_j_per_request"] == pytest.approx(sum(new[f"{term}_j_per_request"] for term in (
        "source_copy", "target_copy", "link_energy", "source_clock", "target_clock",
        "source_board_standby", "target_board_standby",
    )), rel=1e-12, abs=0)
    assert new["seconds_per_request"] == pytest.approx(
        new["source_copy_s_per_request"] + new["target_copy_s_per_request"] + new["wire_hold_s_per_request"]
        + new["wire_completion_delay_s_per_request"])

    inspection = inspect_config(moved)
    json.dumps(inspection)
    inventory = inspection["links"]["handoff"]
    assert [hop["length_mm"] for hop in inventory["chip_links"]] == [2, 3]
    for key in ("length_mm", "bandwidth_bytes_per_s", "aggregate_capacity_bytes_per_s"):
        assert inventory[key] == new[key]
    _print_inspection(inspection)
    assert "Chip 1  3 mm" in capsys.readouterr().out
    _print_serving_result(shifted)
    console = capsys.readouterr().out
    assert "over the complete call" in console and "Wire hold" in console and "Source adapter" in console
    networks = [inspection["pools"][pool]["fabric"]["networks"]["within"] for pool in ("prompt", "decode")]
    old_edges, new_edges = [network["directed_edges"] for network in networks]
    assert {(edge["from_rank"], edge["to_rank"]) for edge in new_edges} == {(0, 1), (1, 0)}
    assert {edge["length_mm"] for edge in old_edges} == {1}
    assert {edge["length_mm"] for edge in new_edges} == {2}
    assert all(new_edge["latency_ns"] > old_edge["latency_ns"] for new_edge, old_edge in zip(new_edges, old_edges))
    for network in networks:
        assert network["delivery_bandwidth"]["outgoing_effective_bytes_per_s_by_chip"] == {
            edge["from_rank"]: edge["effective_bytes_per_s"] for edge in network["directed_edges"]}

    def collective_hops(result):
        return [op["collective_by_link"]["within"] for op in result["detail"]["emit"]["ops"]
                if "within" in op["collective_by_link"]]

    before, after, limited, serialized = map(collective_hops, (nominal, shifted, narrowed, contended))
    assert before and len(before) == len(after) == len(limited) == len(serialized)
    for old_hop, new_hop, limited_hop, shared_hop in zip(before, after, limited, serialized, strict=True):
        assert shared_hop["wire_bytes"] == limited_hop["wire_bytes"] == new_hop["wire_bytes"] == old_hop["wire_bytes"] > 0
        assert new_hop["energy_j"] > old_hop["energy_j"]
        assert shared_hop["energy_j"] == pytest.approx(limited_hop["energy_j"])
        assert shared_hop["seconds"] > limited_hop["seconds"]
        # Endpoint service can hide the additional wire flight.
        assert new_hop["seconds"] >= old_hop["seconds"]
        assert limited_hop["seconds"] > new_hop["seconds"]
    narrow_transfer, = narrowed["transfers"]
    assert narrow_transfer["link_seconds_per_request"] == new["link_seconds_per_request"]

    def network(graph):
        return inspect_config(graph)["pools"]["decode"]["fabric"]["networks"]["within"]

    implicit = deepcopy(narrower)
    within = implicit["pools"]["decode"]["hardware"]["system"]["within"]
    within.pop("interposer_pitch_um")
    default_pitch = network(implicit)
    assert default_pitch["interposer_pitch_source"] == "wiring technology"
    assert default_pitch["interposer_pitch_um"] > 0
    within["interposer_pitch_um"] = default_pitch["interposer_pitch_um"]
    explicit_pitch = network(implicit)
    assert explicit_pitch["interposer_pitch_source"] == "declaration"
    assert explicit_pitch["directed_edges"] == default_pitch["directed_edges"]
    within.pop("interposer_pitch_um")
    within["price_energy"] = False
    timing = inspect_config(implicit)
    fabric = timing["pools"]["decode"]["fabric"]
    assert all(edge["external_energy_pj_per_bit"] is None for edge in fabric["networks"]["within"]["directed_edges"])
    assert fabric["floorplan"]["route_families"]["collective package"]["energy_pj_per_bit"] is None
    _print_inspection(timing)
    assert "energy unavailable" in capsys.readouterr().out

    half = network(shared)["directed_edges"]
    full = network(narrower)["directed_edges"]
    sends = [64, 32]
    for edges, wire_bytes in ((half, 96), (full, 64)):
        transfers = list(zip(edges, sends, strict=True))
        loads = wire_loads(transfers)
        assert max(load["bytes"] for load in loads.values()) == wire_bytes
        assert all(load["rate"] == 125e6 for load in loads.values())
        port_service = port_loads(transfers)
        assert {key[0] for key in port_service} == {0, 1}
        assert sum(row["bytes"] for row in port_service.values()) == pytest.approx(2 * sum(sends))
        expected_wire_s = wire_bytes / 125e6 + edges[0]["latency_ns"] * 1e-9
        expected_port_s = max(row["bytes"] / row["rate"] + row["capture_s"]
                              for row in port_service.values())
        assert max(phase_times(transfers)) == pytest.approx(max(expected_wire_s, expected_port_s))
    assert half[0]["shared_wire"] == half[1]["shared_wire"]


def test_concurrent_axes_add_flight_after_shared_wire_drain():
    topology, chips, ports = "mesh2d", 4, 4
    rate = 125e6
    flights_ns = (4, 6)
    edges = []
    for a, ap, b, bp, axis in port_pairs(topology, chips):
        for start, start_port, end, end_port in ((a, ap, b, bp), (b, bp, a, ap)):
            edges.append({
                "axis": axis, "from_rank": start, "from_port": start_port,
                "to_rank": end, "to_port": end_port, "from_branches": (), "to_branches": (),
                "installed_bytes_per_s": rate, "effective_bytes_per_s": rate, "latency_ns": flights_ns[axis],
                "energy_pj_per_bit": 1.0, "endpoint_energy_pj_per_bit": 0.0,
            })
    link = Interconnect(topology=topology, links_per_chip=ports, energy_pj_per_bit=1.0)
    network = {"equivalent_edges": False, "installed_group": chips, "directed_edges": edges}
    payload = 512
    independent = placed_collective("within", "all_reduce", chips, payload, link, network, realistic=True)
    for edge in edges:
        edge["shared_wire"] = shared_wire_id("within", edge["from_rank"], edge["from_port"],
                                           edge["to_rank"], edge["to_port"])
    shared = placed_collective("within", "all_reduce", chips, payload, link, network, realistic=True)
    chunk = payload * (chips - 1) / chips / ports
    flight = 2 * sum(flights_ns) * 1e-9
    assert independent.seconds == pytest.approx(2 * chunk / rate + flight, abs=1e-15)
    assert shared.seconds == pytest.approx(4 * chunk / rate + flight, abs=1e-15)
    assert shared.wire_bytes == independent.wire_bytes == len(edges) * 2 * chunk / chips
    assert shared.energy_j == independent.energy_j == pytest.approx(shared.wire_bytes * 8e-12, abs=0)


def _simulated_graph(model, *, layers):
    graph = _graph(model)
    for row in graph["stages"]:
        row["workload"]["context"] = 8
        if layers:
            row["workload"].update(parallelism={"pp": 2, "microbatches": 2}, pipeline={"stages": [
                {"name": "input", "layers": 1, "ranks": [0]},
                {"name": "output", "layers": 1, "ranks": [1]},
            ]})
    for pool in graph["pools"].values():
        pool["hardware"]["system"]["within"].pop("interposer_pitch_um")
        pool["hardware"].update(power_limit_w=500, power_limit_scope="step")
    graph["schedule"].update(
        requests={"decode_tokens": 1, "mix": [{"prompt_tokens": 8, "output_tokens": 1}]},
        slo={"ttft_s": 0.03, "tpot_s": 0.03},
        # Two arrivals at 0 and 20 ms. Leave 10 ms for the admitted cohort.
        simulation={"duration_s": 0.03, "arrival_rates_rps": [50], "max_batch_size": 2,
                    "arrival_process": "regular", "batch_wait_s": 0.021},
    )
    return graph


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_paired_interposer_layer_simulation_reconciles_live_capacity_and_handoff(model, monkeypatch):
    from vlsr import serving

    graph = _simulated_graph(model, layers=True)
    unnamed = deepcopy(graph["pools"]["decode"]["hardware"])
    unnamed["floorplan"]["package"].pop("frame")
    unnamed["floorplan"]["dies"]["logic"]["blocks"].pop("serving/handoff")
    network = inspect_config({"hardware": unnamed})["fabric"]["networks"]["within"]
    assert network["interposer_pitch_source"] == "wiring technology"
    shifted = deepcopy(graph)
    shifted["pools"]["decode"]["hardware"]["floorplan"]["package"]["chips"][1]["dies"]["logic"]["x_mm"] = 25
    points = [evaluate_config(case, detail=True) for case in (graph, shifted)]
    for point in points:
        handoff, = point["transfers"]
        # The joint heat is published under the assumed package boundary. The handoff wire timing, with its
        # labeled protocol estimate, is complete; the simulated rate stays nominal for the open kernel handoff.
        active = [stage["constraints"].get("thermal") for stage in point["stages"] if stage["calls_per_request"]]
        assert_assumed_boundary(point["thermal"], active)
        assert_assumed_boundary(point["simulation"]["joint_thermal"], active)
        assert point["results"]["feasible"] is True
        reasons = point["simulation"].get("precision_reasons", ())
        assert not any("incomplete wire timing" in reason for reason in reasons), reasons
        sample, = point["simulation"]["candidates"]
        assert any("kernel_handoff" in reason for reason in reasons), reasons
        assert sample["slo_output_tokens_per_s"] is None and sample["nominal_slo_output_tokens_per_s"] > 0
        assert [row["bytes_per_call"] for row in handoff["placed_shards"]] == [2048, 2048]
        capacities = point["simulation"]["pipeline_pool_peak_capacity"]
        assert capacities.keys() == graph["pools"].keys()
        for tiers in capacities.values():
            local = tiers["local"]
            assert local["persistent_bytes"] >= 2048
            assert 0 <= local["workspace_bytes"] <= local["capacity_bytes"] - local["persistent_bytes"]
        assert sample["arrivals"] == 2
        assert sample["completed_requests"] == sample["emitted_output_tokens"] == 2, sample["resource_busy_seconds"]
        ledger = sample["transfer_service_by_stage"]
        assert ledger.keys() == {f"link:handoff:{kind}" for kind in ("read", "send_adapter", "wire", "receive_adapter", "write")}
        assert all(leg["started_payload_bytes"] == 4096 for leg in ledger.values())
        assert ledger["link:handoff:wire"]["occupied_seconds"] == pytest.approx(handoff["wire_hold_s_per_request"])
        service_j = sum(leg["service_energy_j"] for leg in ledger.values())
        copy_and_wire_j = sum(handoff[f"{term}_j_per_request"]
                              for term in ("source_copy", "target_copy", "link_energy"))
        endpoint_standby_j = sum(handoff[f"{side}_{term}_j_per_request"]
                                 for side in ("source", "target") for term in ("clock", "board_standby"))
        assert service_j == pytest.approx(copy_and_wire_j, abs=0)
        assert handoff["energy_j_per_request"] == pytest.approx(service_j + endpoint_standby_j, abs=0)
        assert sample["idle_energy_j"] > endpoint_standby_j > 0
        assert sample["energy_j"] == pytest.approx(sample["service_energy_j"] + sample["idle_energy_j"], abs=0)
    nominal, moved = points
    before, = nominal["transfers"]
    after, = moved["transfers"]
    assert after["wire_completion_delay_s_per_request"] > before["wire_completion_delay_s_per_request"]
    assert after["link_energy_j_per_request"] > before["link_energy_j_per_request"]
    assert moved["simulation"]["candidates"][0]["ttft"]["mean_s"] > nominal["simulation"]["candidates"][0]["ttft"]["mean_s"]

    # Inject the resolved message terms at the same boundary as range replay.
    terms = {("serving_event", None): ("event", 200_000), ("serving_hold", None): ("hold", 10)}
    monkeypatch.setattr(serving, "product_links", lambda links: {
        "handoff": {**links["handoff"], "range_costs": terms},
    })
    charged = evaluate_config(graph)
    transfer, = charged["transfers"]
    sample, = charged["simulation"]["candidates"]
    assert sample["completed_requests"] == 2
    hold = before["wire_hold_s_per_request"] + 10e-9
    energy = before["link_energy_j_per_request"] + 2 * 200_000e-12
    assert transfer["wire_hold_s_per_request"] == pytest.approx(hold, abs=1e-15)
    assert transfer["link_energy_j_per_request"] == pytest.approx(energy, abs=1e-15)
    wire = sample["transfer_service_by_stage"]["link:handoff:wire"]
    assert wire["occupied_seconds"] == pytest.approx(hold, abs=1e-15)
    assert wire["service_energy_j"] == pytest.approx(energy, abs=1e-15)
    for old_stage, charged_stage in zip(nominal["stages"], charged["stages"], strict=True):
        old_rank = old_stage["constraints"]["rank_power"][0]
        charged_rank = charged_stage["constraints"]["rank_power"][0]
        old_wire_w = max(row["wire_j_per_call"] / row["wire_hold_s_per_call"] for row in before["placed_shards"])
        assert charged_rank["board_power_upper_w"] - old_rank["board_power_upper_w"] == pytest.approx(20 - old_wire_w)

    terms.pop(("serving_hold", None))
    conditional = evaluate_config(graph)
    assert conditional["results"]["feasible"] is None
    assert conditional["simulation"]["best"] is None
    assert any("per-message occupancy" in reason for reason in conditional["simulation"]["unverified_reasons"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize("layers", [False, True], ids=["ordinary", "layer_pipeline"])
def test_capped_timing_only_overlap_is_conditional(model, layers, capsys):
    graph = _simulated_graph(model, layers=layers)
    priced = evaluate_config(graph)
    graph["links"]["handoff"]["price_energy"] = False
    timing = evaluate_config(graph)

    assert not priced["transfers"][0].get("power_unverified_reasons")
    # Heat is published under the assumed package boundary, but the overlapping wire power still cannot
    # be checked without payload wire energy, so feasibility and the rate stay withheld for that reason.
    active = [stage["constraints"].get("thermal") for stage in timing["stages"] if stage["calls_per_request"]]
    assert_assumed_boundary(timing["thermal"], active)
    assert_assumed_boundary(timing["simulation"]["joint_thermal"], active)
    assert timing["results"]["feasible"] is None
    assert timing["results"]["tokens_per_s"] is None
    assert not any("thermal" in reason or "jointly" in reason for reason in timing["results"]["unverified_reasons"])
    # Heat publishes under the assumed package boundary, but an unpriced wire cannot be checked
    # against the power cap while it overlaps service: that, not heat, withholds the rate.
    assert priced["results"]["feasible"] is True and priced["thermal"]["status"] == "assumed package boundary"
    assert timing["thermal"]["status"] == "assumed package boundary"
    assert timing["results"]["feasible"] is None
    assert timing["results"]["feasibility_status"] == "unverified"
    assert timing["results"]["tokens_per_s"] is timing["results"]["tokens_per_j"] is None
    transfer, = timing["transfers"]
    assert transfer["link_energy_j_per_request"] is None
    assert transfer["wire_hold_s_per_request"] == priced["transfers"][0]["wire_hold_s_per_request"] > 0
    reason, = transfer["power_unverified_reasons"]
    assert "links.handoff" in reason and "payload wire energy is unavailable" in reason
    assert reason in timing["results"]["unverified_reasons"]
    simulation = timing["simulation"]
    assert reason in simulation["unverified_reasons"]
    assert simulation["best"] is None
    candidate, = simulation["candidates"]
    assert candidate["completed_requests"] == 2
    assert candidate["slo_output_tokens_per_s"] is None
    assert candidate["nominal_slo_output_tokens_per_s"] > 0
    # The emitted rate is published; SLO attainment and energy wait on the unverified wire power.
    assert candidate["output_tokens_per_s"] > 0
    assert candidate["output_tokens_per_s"] == pytest.approx(
        candidate["emitted_output_tokens"] / candidate["measurement_s"], rel=1e-12)
    assert candidate["slo_attainment"] is candidate["slo_output_tokens_per_s"] is None
    assert candidate["energy_j"] is None
    _print_serving_result(timing)
    output = capsys.readouterr().out
    assert reason in output and "mean TPOT unavailable" in output
    if layers:
        assert "service energy unavailable" in output


def test_fixed_admission_retains_regional_kv_for_a_smaller_wave(model):
    from vlsr.evaluate import evaluate, evaluate_wafer_layout
    from vlsr.ir import Scenario
    from vlsr.mappers.base import CapacityError, level_by_name
    from vlsr.pool_residency import plan_pool_residence
    from vlsr.run import ModelSource, load_hw

    hardware = load_hw("fabric_wafer_sram")
    source = ModelSource(model)
    live = source.workload(Scenario("decode", batch=3, seq_len=8))
    admission = source.workload(Scenario("decode", batch=4, seq_len=128))
    floors = {name: tensor.bytes for name, tensor in admission.tensors().items() if tensor.cls == "kv_cache"}
    options = {"_pipeline_resident_copies": dict.fromkeys(floors, 1)}
    runs = {0: (live, ())}
    baseline = plan_pool_residence(hardware, runs, options, extent_floors={0: floors})
    admitting = plan_pool_residence(hardware, runs, options, extent_floors={0: floors},
                                    admission_programs={0: (admission, ())})
    prior = baseline.options(0, live, (), options)
    current = admitting.options(0, live, (), options)
    admitted = evaluate_wafer_layout(hardware, admission, _wafer_admission_tensors=set(floors),
                                     pin={name: admitting.homes[0][name].level for name in floors})
    assert prior["_pool_reserved_bytes"] == current["_pool_reserved_bytes"]
    tier = next(iter({record.level for record in admitted}))
    assert any(new > old for new, old in zip(current["_pool_reserved_regions"][tier],
                                             prior["_pool_reserved_regions"][tier], strict=True))
    for record in admitted:
        home = admitting.homes[0][record.tensor]
        installed = admitting._occupancy[home.tensor]
        physical = record.region_bytes or (record.charged_bytes / len(installed),) * len(installed)
        assert all(reserved >= used for reserved, used in zip(installed, physical, strict=True))

    report = evaluate(hardware, live, **current)
    level = next(row for row in report.levels if row.name == tier)
    earlier = next(row for row in evaluate(hardware, live, **prior).levels if row.name == tier)
    assert level.busiest_reticle_bytes > earlier.busiest_reticle_bytes
    memory = level_by_name(hardware, tier)
    capacity_scale = memory.capacity_bytes / level.reticle_capacity_bytes
    peak = ceil(level.busiest_reticle_bytes)

    def resized(capacity):
        return replace(hardware, memory=[replace(row, capacity_bytes=capacity * capacity_scale) if row.name == tier else row
                                         for row in hardware.memory])

    tight = evaluate(resized(peak), live, **current)
    tight_level = next(row for row in tight.levels if row.name == tier)
    assert tight_level.busiest_reticle_bytes == level.busiest_reticle_bytes
    assert tight_level.reticle_capacity_bytes == pytest.approx(peak)
    with pytest.raises(CapacityError, match="busiest reticle|tier capacities"):
        evaluate(resized(peak - 1), live, **current)


def test_shard_assertions_replay_per_chip_derivations(model):
    from vlsr.estimate_range import _metrics

    graph = _graph(model)
    for pool in graph["pools"].values():
        # Asserted derivations are a transport subject: state the catalog presets' density screening budget
        # so the published elapsed time and energy are available to compare.
        pool["hardware"]["thermal"] = {**pool["hardware"].get("thermal", {}), "model": "w_per_mm2",
                                       "max_w_per_mm2": 0.5,
                                       "source": "Design: average power-density screening budget per compute-die "
                                                 "footprint."}
    graph["pools"]["decode"]["hardware"]["floorplan"]["package"]["chips"][1]["dies"]["logic"]["x_mm"] = 25
    baseline = evaluate_config(graph)
    nominal = _metrics(baseline, None)
    for key, value, metric in (
            ("completion_delay_s", 1e-7, "elapsed_s"),
            ("endpoints.decode.idle_w", 0.25, "energy_j")):
        field = f"links.handoff.{key}"
        asserted = evaluate_config({**graph, "asserted": {
            field: {"value": value, "source": "Transfer sensitivity study input.", "scope": "design"}}})
        receipt = asserted["results"]["asserted"][field]
        assert len(receipt["derived_values_by_chip"]) == 2
        assert receipt["reference"][metric] == pytest.approx(nominal[metric], rel=1e-9)
        assert abs(receipt["fixed_plan_delta"][metric]) > 1e-12


def test_shard_handoff_requires_matching_layer_owners(model, tmp_path):
    graph = _graph(model)
    for row in graph["stages"]:
        row["workload"]["parallelism"] = {"pp": 2}
        row["workload"]["pipeline"] = {"stages": [
            {"name": "input", "layers": 1, "ranks": [0]},
            {"name": "output", "layers": 1, "ranks": [1]},
        ]}
    out = evaluate_serving_config(graph, tmp_path)
    first, second = out["transfers"][0]["placed_shards"]
    assert first["bytes_per_call"] == second["bytes_per_call"] == 4096
    partitions = graph["stages"][1]["workload"]["pipeline"]["stages"]
    partitions[0]["ranks"], partitions[1]["ranks"] = [1], [0]
    with pytest.raises(ValueError, match="KV tensors need the same shard owners"):
        evaluate_serving_config(graph, tmp_path)


def test_placed_shards_require_circuit_operating_point(model, tmp_path):
    graph = _graph(model)
    graph["links"]["handoff"] = {"attachment": "cache_bridge", "lanes": 8, "lane_gbps": 8}
    with pytest.raises(ValueError, match=r"links\.handoff\.derive"):
        evaluate_serving_config(graph, tmp_path)


def test_placed_activation_shards_keep_both_directions(model, tmp_path):
    graph = _graph(model)
    first, second = graph["stages"]
    first["partition"], second["partition"] = "attention", "ffn"
    first["workload"]["phase"] = "decode"
    outward, = graph["transfers"]
    outward["tensor"] = "activation"
    graph["transfers"].append({**outward, "from": outward["to"], "to": outward["from"]})
    graph["schedule"] = {"policy": "layer_pipeline"}
    transfers = evaluate_serving_config(graph, tmp_path)["transfers"]
    assert sorted((row["from"], row["to"]) for row in transfers) == [("emit", "ingest"), ("ingest", "emit")]
    for transfer in transfers:
        left, right = transfer["placed_shards"]
        assert transfer["bytes_per_call"] == left["bytes_per_call"] + right["bytes_per_call"] > 0
        assert left["bytes_per_call"] == right["bytes_per_call"]
        assert all(row["source_adapter"]["seconds"] > 0 and row["target_adapter"]["seconds"] > 0
                   for row in (left, right))


def test_placed_dp_handoff_requires_balanced_live_prefixes(model):
    graph = _graph(model)
    for row in graph["stages"]:
        row["workload"].pop("batch")
        row["workload"].pop("context")
        row["workload"]["parallelism"] = {"dp": 2}
    requests = graph["schedule"]["requests"] = {
        "prompt_chunk_tokens": 4,
        "mix": [{"name": "short", "prompt_tokens": 4, "output_tokens": 2}],
        "batches": [{"width": 2, "counts": {"short": 2}}],
    }
    transfer, = evaluate_config(graph)["transfers"]
    assert [row["bytes_per_call"] for row in transfer["placed_shards"]] == [1024, 1024]
    requests["mix"].append({"name": "long", "prompt_tokens": 8, "output_tokens": 2})
    requests["batches"][0]["counts"] = {"short": 1, "long": 1}
    with pytest.raises(ValueError, match="each continuing class evenly distributed"):
        evaluate_config(graph)
