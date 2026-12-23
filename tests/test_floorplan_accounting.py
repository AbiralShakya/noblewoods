"""Placement feasibility, serialization and shared-resource regressions."""

from copy import deepcopy
from itertools import product
import json
from math import ceil
import os
import subprocess
import sys
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
import yaml

from vlsr.floorplan_routes import allocate_lanes
from vlsr.mappers.accelforge import accelforge_available
from test_floorplan import box, hardware
from test_floorplan_regressions import design, local_hardware, op, tiny

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default", "int8_formats")


def compact_hbm():
    raw = hardware(two=False)
    raw["dies"][0]["area_mm2"] = 400
    # A routed 16-row Gemmini mesh fits the 6 mm x 6 mm array block below.
    raw["logic"]["matrix_rows"] = 16
    raw["tiers"][0].update(classes=[], active_banks_per_region=32)
    plan = raw["floorplan"]
    plan["dies"]["logic"] = {"width_mm": 20, "height_mm": 20, "blocks": {
        "phy/hbm/0": box(0, 5, 1.5, 8, side="west", source="Study depth.",
                         channel_groups=[{"channels": 16, "pin_mm": [1.5, 4]}]),
        "array/0": box(6, 5, 6, 10, pins={"bus": [0, 4]}),
        "sram/local/0/0": box(12, 5, 7, 6, pins={"bus": [0, 4]}),
    }}
    plan["package"].update(width_mm=36, height_mm=20)
    plan["package"]["chips"][0]["devices"]["hbm/0"]["y_mm"] = 4
    return raw


def branch(slot=0, **fields):
    return {"host": "logic", "from": "phy/hbm/0/channel_group/0", "to": f"array/{slot}", **fields}


def test_read_window_covers_all_groups_independent_of_address_order(design):
    raw = compact_hbm()
    plan = raw["floorplan"]
    plan["bus"] = {"clock_ghz": 0.39}
    raw["tiers"][1]["channel_interleave_bytes"] = 32
    blocks = plan["dies"]["logic"]["blocks"]
    blocks["array/0"]["pins"]["bus"] = [0, 4]
    groups = [{"channels": 8, "pin_mm": [1.5, 2]}, {"channels": 8, "pin_mm": [1.5, 6]}]
    windows = []
    for order in ((0, 1), (1, 0)):
        blocks["phy/hbm/0"]["channel_groups"] = [groups[i] for i in order]
        plan["routes"] = [dict(branch(lanes=(1, 1900)[source]), **{
            "from": f"phy/hbm/0/channel_group/{i}"}) for i, source in enumerate(order)]
        inspection, _ = design({"hardware": raw}, args=("--inspect",))
        window = inspection["fabric"]["memory"]["hbm"]["read_window"]
        windows.append(window)
        supply = inspection["fabric"]["memory"]["hbm"]["bandwidth"]["device_peak_bytes_per_s"]
        assert window["reserved_bytes"] >= ceil(supply / 48.75e6) * 32
        raw["tiers"][0]["size"] = "256KiB"
        _, console = design({"hardware": raw}, args=("--inspect",), rc=2)
        assert "controller read windows" in console and "262144 B installed" in console
        raw["tiers"][0]["size"] = "2MiB"
    assert windows[0] == windows[1]


def test_coincident_controller_serializes_and_routes_without_tracks(design, tiny):
    raw = compact_hbm()
    blocks = raw["floorplan"]["dies"]["logic"]["blocks"]
    blocks["array/0"]["x_mm"] = 1.5
    case = {"hardware": raw, "workload": tiny()}
    inspected, _ = design(case, args=("--inspect",))
    result, console = design(case)
    for fabric in (inspected["fabric"], result["hardware"]):
        row = fabric["controller_routes"]["logic"]
        wire, = row["branches"]
        assert row["routing_capacity_bytes_per_s"] is None
        assert row["capacity_bytes_per_s"] == row["requested_bytes_per_s"] > 0
        assert wire["binding"] == "coincident pins"
        assert wire["lane_count"] == wire["track_area_mm2"] == wire["energy_pj_per_bit"] == 0
    assert "controller (balanced)" in console


@pytest.mark.parametrize(("key", "value", "field"), [
    ("system", None, "system"), ("logic", None, "logic"),
    ("dies", [[]], "dies[0]"), ("tiers", [None], "tiers[0]"),
])
def test_malformed_fabric_mappings_name_the_field(design, key, value, field):
    raw = compact_hbm()
    raw[key] = value
    _, console = design({"hardware": raw}, args=("--inspect",), rc=2)
    assert f"hardware.{field}:" in console


def test_package_svg_draws_die_and_device_with_the_same_name(design, tmp_path):
    raw = compact_hbm()
    name = "hbm/0"
    raw["dies"][0]["name"] = name
    for tier in raw["tiers"]:
        tier["host"] = name
        # The DQ measurements stay bound to the renamed host die.
        for key in ("dq_transition_characterization", "clocked_hbm_characterization"):
            if key in tier:
                tier[key]["attachment"]["host"] = name
    plan = raw["floorplan"]
    plan["dies"][name] = plan["dies"].pop("logic")
    dies = plan["package"]["chips"][0]["dies"]
    dies[name] = dies.pop("logic")
    svg = tmp_path / "layout.svg"
    compiled, console = design({"hardware": raw}, args=("--inspect", "--floorplan-svg", str(svg)))
    rank, = compiled["fabric"]["floorplan"]["package"]["chips"]
    assert name in rank["dies"] and name in rank["devices"]
    # The clocked DQ coupon prices the attachment, so its placed route names that charge.
    attachment, = [row for row in compiled["fabric"]["floorplan"]["routes"] if row["family"] == "memory attachment"]
    assert attachment["energy_pj_per_bit"] is None and attachment["energy_scope"] == "memory.hbm.dq_energy"
    assert "energy in memory.hbm.dq_energy" in console
    titles = {title.text for title in ElementTree.parse(svg).iter("{http://www.w3.org/2000/svg}title")}
    assert {f"chip 0/dies/{name}", f"chip 0/devices/{name}"} <= titles


def test_hbm_requests_share_controller_tracks_with_return_payload(design, tiny):
    from priced_inputs import rail_assertion

    raw = compact_hbm()
    # The kernel energy ledger needs HBM array energy, which the preset leaves unresolved.
    raw["asserted"] = rail_assertion()
    workload = tiny(48, 2, 6)
    workload["context"] = 7
    result, console = design({"hardware": raw, "workload": workload}, args=("--detail",))
    wire, = [r for r in result["hardware"]["floorplan"]["routes"] if r["family"] == "controller"]
    kernel = op(result, "L0.input_norm")
    controller = result["hardware"]["memory"]["hbm"]["controller_pipeline"]
    burst = result["hardware"]["memory"]["hbm"]["dram_timing"]["organization"]["burst_bytes"]
    data = kernel["bytes_by_level"]["hbm"]
    # Two INT8 vector reads, one INT8 vector write and the FP32 inverse RMS
    # each start a burst train. This fixture places every operand in HBM.
    expected_bytes = data + (3 * ceil(48 / burst) + ceil(4 / burst)) * controller["request_bytes"]
    link = "link:logic_controller_to_bank"
    assert data == 3 * 48 + 4
    assert kernel["terms_s"][link] == pytest.approx(expected_bytes / wire["bandwidth_bytes_per_s"], abs=1e-18)
    assert kernel["energy_by_component"][link] == pytest.approx(expected_bytes * 8e-12 * wire["energy_pj_per_bit"], abs=1e-18)
    assert "optimistic floor ceiling" in console and "controller (balanced)" in console
    assert "in " + "progress" not in json.dumps(result)
    # The request descriptor rides one measured FIFO word, so halving it halves the command bytes.
    assert controller["request_bytes"] % 2 == 0
    raw["tiers"][1]["controller_pipeline"] = {**controller, "request_bytes": controller["request_bytes"] // 2}
    narrower, _ = design({"hardware": raw, "workload": workload}, args=("--detail",))
    narrower_kernel = op(narrower, "L0.input_norm")
    command_bytes = expected_bytes - data
    assert narrower_kernel["terms_s"][link] == pytest.approx(
        (data + command_bytes / 2) / wire["bandwidth_bytes_per_s"])
    assert kernel["energy_by_component"][link] - narrower_kernel["energy_by_component"][link] == pytest.approx(
        command_bytes / 2 * 8e-12 * wire["energy_pj_per_bit"], abs=1e-18)
    # A descriptor wider than the measured FIFO word has no qualified crossing.
    raw["tiers"][1]["controller_pipeline"] = {**controller, "request_bytes": 2 * controller["request_bytes"]}
    rejected, error = design({"hardware": raw, "workload": workload}, args=("--detail",), rc=2)
    assert rejected is None and "needs a measured FIFO word that holds the whole descriptor" in error
    raw["tiers"][1]["controller_pipeline"] = controller
    raw["tiers"][1]["request_path"] = ["logic_controller_to_bank", "logic_controller_to_bank", "hbm_attachment"]
    rejected, error = design({"hardware": raw, "workload": workload}, args=("--detail",), rc=2)
    assert rejected is None and "connected reverse data route" in error


def test_two_plane_allocator_reassigns_flexible_controller_stripes(design):
    from vlsr.logic import logic_profile

    raw = compact_hbm()
    raw["logic"].update(array_count=2, matrix_rows=16)
    raw["clock_domains"] = {"mode": "shared"}
    raw["tiers"][0]["regions"] = 2
    plan = raw["floorplan"]
    installed = logic_profile("banked_45nm", array_count=2, matrix_rows=16)
    port = max(installed["ingress"]["per_array_bytes_per_s"].values())
    plan["bus"] = {"layers": ["M7", "M8"], "clock_ghz": port * 8 / (5000 * 1e9)}
    blocks = plan["dies"]["logic"]["blocks"]
    blocks.update({
        "array/0": box(10, 1, 5, 8, pins={"bus": [0, 8]}),
        "array/1": box(10, 10, 5, 8, pins={"bus": [0, 2]}),
        "sram/local/0/0": box(15, 1, 5, 8, pins={"bus": [0, 8]}),
        "sram/local/0/1": box(5, 10, 4, 8, pins={"bus": [4, 2]}),
    })
    plan["routes"] = [branch(1, via_mm=[[4, 12]]),
                      {"host": "logic", "from": "sram/local/0/1", "to": "array/1", "lanes": 5000},
                      {"host": "logic", "from": "sram/local/0/0", "to": "array/0", "lanes": 1}]
    for order in (["M7", "M8"], ["M8", "M7"]):
        plan["bus"]["layers"] = order
        result, _ = design({"hardware": raw}, args=("--inspect",))
        controller = result["fabric"]["controller_routes"]["logic"]
        first, second = controller["branches"]
        assert first["lane_count"] == second["lane_count"] == 5000
        assert first["layer"] == "M8" and second["layer"] == "M7"
        assert controller["routing_capacity_bytes_per_s"] == pytest.approx(
            2 * min(first["bandwidth_bytes_per_s"], second["bandwidth_bytes_per_s"]))


def test_two_plane_maximum_minimum_matches_exhaustive_integer_search():
    # Two shared plane budgets and an extra terminal budget. Vary each
    # capacity and the routes' normalized service, including different
    # physical lane rates and a demand that saturates early.
    for left, right, terminal, rate, share in product(range(1, 5), range(1, 5), range(3), (1, 2), (0.5, 1)):
        sized = [SimpleNamespace(bytes_per_s=value) for value in (1, rate, 1, 1)]
        demands = [SimpleNamespace(share=1, requested=4, family="controller", points=((0, 0), (1, 0))),
                   SimpleNamespace(share=share, requested=3, family="controller", points=((0, 1), (1, 1)))]
        routes = [(demands[0], [0, 1], None), (demands[1], [2, 3], None)]
        budgets = [("A", "edge access port", left, {0: 1, 2: 1}),
                   ("B", "edge access port", right, {1: 1, 3: 1}),
                   ("B", "edge access bank", terminal, {3: 1})]

        def score(counts):
            service = [counts[0] + rate * counts[1], counts[2] + counts[3]]
            if not all(service):
                return -1
            return min((value / wire.share if value < wire.requested else 100)
                       for value, wire in zip(service, demands))

        candidates = (counts for counts in product(range(left + 1), range(right + 1),
                                                   range(left + 1), range(terminal + 1))
                      if counts[0] + counts[2] <= left and counts[1] + counts[3] <= right)
        expected = max(map(score, candidates))
        if expected < 0:
            with pytest.raises(ValueError, match="automatic route"):
                allocate_lanes(routes, sized, budgets, "logic")
        else:
            counts, _ = allocate_lanes(routes, sized, budgets, "logic")
            assert counts[0] + counts[2] <= left and counts[1] + counts[3] <= right and counts[3] <= terminal
            assert score(counts) == expected, (left, right, terminal, rate, share, counts)
            for wire, indices, _ in routes:
                installed = sum(counts[i] * sized[i].bytes_per_s for i in indices)
                assert all(installed - sized[i].bytes_per_s < wire.requested for i in indices if counts[i])


def m6_detour():
    raw = compact_hbm()
    raw["logic"]["matrix_rows"] = 16
    raw["dies"][0]["edge_fraction"] = 1.0
    plan = raw["floorplan"]
    plan["bus"] = {"layers": ["M6"], "track_share": 1}
    blocks = plan["dies"]["logic"]["blocks"]
    blocks["array/0"] = box(14, 5, 6, 15, pins={"bus": [0, 14.000614311796712]})
    blocks["phy/hbm/0"].update(y_mm=0, width_mm=1, height_mm=15,
                               channel_groups=[{"channels": 16, "pin_mm": [1, 0]}])
    blocks["sram/local/0/0"] = box(5, 0, 7, 6, pins={"bus": [0, 4]})
    plan["package"]["chips"][0]["devices"]["hbm/0"]["y_mm"] = 2.5
    plan["routes"] = [branch(lanes=44642, via_mm=[[2, 19.000614]])]
    return raw


def test_m6_h_tree_reserves_tracks_before_the_controller(design):
    raw = m6_detour()
    _, console = design({"hardware": raw}, args=("--inspect",), rc=2)
    assert "M6 track area" in console and "declared allocations" in console
    raw["floorplan"]["routes"][0]["lanes"] = 3000
    result, _ = design({"hardware": raw}, args=("--inspect",))
    plan = result["fabric"]["floorplan"]
    tree, = plan["track_reservations"]
    wire, = [r for r in plan["routes"] if r["family"] == "controller"]
    area, = [r for r in plan["track_limits"] if r["layer"] == "M6" and r["limit"] == "track area"]
    assert tree["layer"] == "M6" and tree["lanes"] > 64
    assert tree["track_area_mm2"] == pytest.approx(tree["lanes"] * 0.00028 * tree["length_mm"])
    assert area["used"] == pytest.approx(tree["track_area_mm2"] + wire["track_area_mm2"])


def test_wire_sizing_is_bounded_for_detours(tmp_path):
    script = """import resource, sys
limit = 256 * 1024**2
try:
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
except (ValueError, OSError):
    # macOS refuses an address-space cap below what the interpreter already maps ("current limit exceeds maximum
    # limit"); there the 45 s timeout alone bounds the sizing.
    if sys.platform != "darwin":
        raise
from vlsr.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
    raw = m6_detour()
    lane = raw["floorplan"]["routes"][0]
    lane["lanes"] = 3000
    config = tmp_path / "detour.yaml"
    for path, status in ((lane["via_mm"], 0),
                         ([[0, 11], [20, 11]] * 3 + [[0, 11], [10, 11]], 0),
                         ([[0, 11], [20, 11]] * 12, 2)):
        lane["via_mm"] = path
        config.write_text(yaml.safe_dump({"hardware": raw}))
        result = subprocess.run([sys.executable, "-c", script, "design", str(config), "--inspect"],
                                capture_output=True, text=True, timeout=45,
                                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        assert result.returncode == status, result.stderr
        if status:
            assert "hardware.floorplan.routes[0].via_mm" in result.stderr and "die perimeter" in result.stderr


def test_floorplan_reports_bus_assumption_basis_and_sensitivity(design, tiny):
    raw = compact_hbm()
    case = {"hardware": raw, "workload": tiny()}
    nominal, console = design(case, args=("--inspect",))
    defaults = nominal["fabric"]["floorplan"]["default_assumptions"]
    for field in ("bus.layers", "bus.track_share", "bus.clock_ghz"):
        assert defaults[field]["classification"] == "default assumption"
        assert defaults[field]["basis"] and defaults[field]["sensitivity"]
        assert field in console
    raw["floorplan"]["bus"] = {"clock_ghz": 0.55}
    fast, _ = design(case, args=("--inspect",))
    crossing = next(row["clock_crossing"] for row in fast["fabric"]["floorplan"]["routes"]
                    if row["family"] == "controller")
    raw["floorplan"]["bus"]["handoff_cycles"] = 3
    slower, _ = design(case, args=("--inspect",))
    explicit = next(row["clock_crossing"] for row in slower["fabric"]["floorplan"]["routes"]
                    if row["family"] == "controller")
    assert "bus.handoff_cycles" in fast["fabric"]["floorplan"]["default_assumptions"]
    assert "bus.handoff_cycles" not in slower["fabric"]["floorplan"]["default_assumptions"]
    assert explicit["latency_ns"] == pytest.approx(crossing["latency_ns"] * 1.5)
    assert explicit["fixed_pj_per_bit"] == pytest.approx(crossing["fixed_pj_per_bit"] * 1.5)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_unplaced_capped_serving_preserves_scalar_copy_service(design, tiny):
    hw = local_hardware()
    hw["clock_domains"] = {"mode": "shared"}
    hw.pop("floorplan")
    hw["tiers"][0]["active_banks_per_region"] = 32
    hw["thermal"] = {"model": None}
    hw["power_limit_w"] = 2
    workload = {**tiny(48, 2, 6), "context": 7}
    graph = {
        "pools": {pool: {"hardware": deepcopy(hw), "package": "joint"}
                  for pool in ("prepare_pool", "decode_pool")},
        "stages": [{"name": "p", "pool": "prepare_pool", "workload": {**workload, "phase": "prefill"}},
                   {"name": "d", "pool": "decode_pool", "workload": workload}],
        "links": {"handoff": {"attachment": "test_board_transport", "lanes": 8, "lane_gbps": 45, "length_mm": 100,
                             "endpoint_length_mm": {"prepare_pool": 8, "decode_pool": 8}}},
        "transfers": [{"from": "p", "to": "d", "link": "handoff", "tensor": "kv_cache"}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "prefill_fraction": 1.0}},
        "options": {"exclude_terms": ["thermal"]},
    }
    _, refusal = design(graph, args=("--mapper-option", "coverage=all"), rc=2)
    assert "link handoff wire: serving refused" in refusal
    assert "against the 2 W board limit" in refusal
    # The 45 GB/s wire draws about 1.1 W on top of roughly 4.2 W of
    # installed standby at the rated clock. Allow both in the timing control.
    for pool in graph["pools"].values():
        pool["hardware"]["power_limit_w"] = 6
    point, _ = design(graph, args=("--mapper-option", "coverage=all"))
    transfer, = point["transfers"]
    assert transfer.get("power_pacing", []) == []
    assert transfer["bytes_per_call"] == 2688
    propagation = 100 / (299.792458 / 2) * 1e-9
    wire_seconds = 2688 / 45e9
    assert transfer["propagation_s"] == pytest.approx(propagation, rel=1e-12)
    assert transfer["latency_s"] == pytest.approx(1e-6 + propagation, rel=1e-12)
    assert transfer["link_seconds_per_request"] == pytest.approx(wire_seconds, rel=1e-12)
    without_cap = deepcopy(graph)
    for pool in without_cap["pools"].values():
        pool["hardware"].pop("power_limit_w")
    uncapped, _ = design(without_cap)
    for side in ("source", "target"):
        field = f"{side}_copy_s_per_request"
        assert transfer[field] == pytest.approx(uncapped["transfers"][0][field], abs=1e-18)
        assert transfer[field] > 0
    hold = transfer["calls_per_request"] * transfer["bytes_per_call"] / (8 * 45e9 / 8)
    assert transfer["link_seconds_per_request"] == pytest.approx(hold, abs=1e-18)
    prompt, decode = point["stages"]
    cycle = max(hold, prompt["service_seconds_per_request"] + transfer["source_copy_s_per_request"] + hold,
                decode["service_seconds_per_request"] + transfer["target_copy_s_per_request"] + hold)
    assert point["results"]["tokens_per_s"] is not None
    assert point["results"]["tokens_per_s"] == pytest.approx(point["results"]["tokens_per_request"] / cycle)
    for side in ("source", "target"):
        adapter = transfer[f"{side}_adapter"]
        payload = transfer["bytes_per_call"] / adapter["bandwidth_bytes_per_s"]
        readiness = max(path["last_beat_s"] for event in transfer["endpoint_memory_events"][side]
                        for path in event["paths"])
        assert transfer[f"{side}_copy_s_per_request"] == pytest.approx(payload + adapter["latency_s"] + readiness)
    baseline, _ = design(graph, args=("--mapper-option", "coverage=contractions"))
    assert point["stages"][0]["constraints"]["mapping"]["coverage_by_mode"]["searched"] > 0
    assert transfer["source_copy_s_per_request"] == baseline["transfers"][0]["source_copy_s_per_request"]
    assert transfer["target_copy_s_per_request"] == baseline["transfers"][0]["target_copy_s_per_request"]
    for stage in graph["stages"]:
        stage["workload"].pop("context")
    graph["schedule"].update(requests={"mix": [{"prompt_tokens": 7, "output_tokens": 3}]},
                             simulation={"duration_s": 0.01, "arrival_rates_rps": [100],
                                         "arrival_process": "regular", "max_batch_size": 1},
                             slo={"ttft_s": 1, "tpot_s": 1})
    simulated, _ = design(graph)
    assert simulated["transfers"][0].get("power_pacing", []) == []
    assert simulated["simulation"]["best"]["slo_attainment"] == 1
