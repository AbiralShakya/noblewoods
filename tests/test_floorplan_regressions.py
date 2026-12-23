"""Public-command regressions for placement geometry, transport and accounting."""

import json
from dataclasses import replace
from math import ceil, fsum
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import yaml

from vlsr.backends import hotspot
from vlsr.cli import main
from vlsr.ir import Access, Op, Tensor, Workload
from vlsr.mappers.accelforge import accelforge_available
from vlsr.run import save_workload
from test_floorplan import EXAMPLES, box, hardware


@pytest.fixture
def design(tmp_path, capsys):
    def run(data, *, args=(), rc=0):
        config = tmp_path / "case.yaml"
        result = tmp_path / "result.json"
        result.unlink(missing_ok=True)
        config.write_text(yaml.safe_dump(data))
        code = main(["design", str(config), "--json-out", str(result), *args])
        out, err = capsys.readouterr()
        assert code == rc, out + err
        assert "Traceback" not in out + err
        return json.loads(result.read_text()) if result.exists() else None, out + err

    return run


@pytest.fixture
def tiny(tmp_path):
    def model(width=16, layers=1, kv_heads=None):
        path = tmp_path / "shape.json"
        path.write_text(json.dumps({
            "model_type": "llama", "hidden_size": width, "intermediate_size": 2 * width,
            "num_hidden_layers": layers, "num_attention_heads": 2 if width == 16 else 6,
            "num_key_value_heads": kv_heads or (2 if width == 16 else 3), "vocab_size": width,
            "max_position_embeddings": 128, "tie_word_embeddings": True,
        }))
        return {"model": path.name, "phase": "decode", "batch": 1, "context": 1 if width == 16 else 32}

    return model


SIMULATION_SCOPE = "Repeated arrival, batching and idle heat loads are not solved jointly."


pytestmark = pytest.mark.usefixtures("board_test_transport", "int8_formats")

def check_assumed_boundary(record, scope, stages):
    """The joint heat of the schedule is not solved: the record states the JESD51 package boundary it assumes.

    Each stage's own package is solved by HotSpot, and the record carries the smallest stage junction margin.
    """
    from vlsr.serving_thermal import ASSUMED_BOUNDARY

    assert record["model"] == "hotspot" and record["assumed"] is True
    assert record["status"] == "assumed package boundary"
    assert record["scope"] == f"{scope} Assumed standard package boundary."
    assert record["conditions"] == ASSUMED_BOUNDARY["conditions"]
    assert set(record["conditions"]) == {"package", "board", "environment", "schedule"}
    assert record["conditions"]["board"].startswith("JESD51-7 high effective thermal conductivity test board")
    assert record["conditions"]["environment"].startswith("JESD51-2A style reference ambient: thermal.ambient_c")
    assert [ref.split(",")[0] for ref in record["references"]] == ["JEDEC JESD51-2A", "JEDEC JESD51-7", "JEDEC JESD51"]
    assert record["effect"] == ASSUMED_BOUNDARY["effect"]
    stage_thermals = [stage["constraints"]["thermal"] for stage in stages]
    assert all(thermal["status"] == "within modeled junction limit" for thermal in stage_thermals)
    assert record["min_stage_margin_c"] == min(thermal["margin_c"] for thermal in stage_thermals) > 0
    return record


def check_published_simulation(result, scope=SIMULATION_SCOPE):
    """Repeated heat no longer withholds the scheduler result: it publishes under the assumed boundary."""
    simulation = result["simulation"]
    check_assumed_boundary(simulation["joint_thermal"], scope, result["stages"])
    assert "nominal_best" not in simulation and "nominal_candidates" not in simulation
    assert simulation["best"] in simulation["candidates"]
    return simulation


def local_hardware():
    raw = hardware(two=False)
    raw["dies"][0]["area_mm2"] = 150
    raw["tiers"].pop()
    raw["tiers"][0]["classes"] = ["weight", "embedding_table", "kv_cache", "activation", "recurrent_state"]
    raw["floorplan"] = {"dies": {"logic": {"width_mm": 15, "height_mm": 10, "blocks": {
        "array/0": box(1, 1, 8, 8, pins={"bus": [8, 2], "network": [1.6, 0]}),
        "sram/local/0/0": box(9, 0, 5, 8, pins={"bus": [0, 3]}),
    }}}}
    return raw


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.usefixtures("hotspot_default")
def test_workspace_same_die_sram_gap_in_decode_and_speculation(design, tiny):
    raw = local_hardware()
    one = {"hardware": raw, "workload": tiny(96, 4)}
    baseline, _ = design(one, args=("--detail",))
    graph = {
        "pools": {"core": {"hardware": raw}},
        "stages": [{"name": name, "pool": "core", "workload": one["workload"]} for name in ("draft", "verify")],
        "schedule": {"policy": "speculative", "draft": "draft", "verifier": "verify",
                     "lookahead": 4, "acceptance": 0.6},
    }
    graph["schedule"]["assume_compatible_tokenizers"] = True
    blocks = raw["floorplan"]["dies"]["logic"]["blocks"]
    blocks["sram/local/0/0"]["pins"]["bus"] = [4, 3]
    gapped, _ = design(one, args=("--detail",))
    projection = next(row for row in gapped["report"]["ops"] if row["name"] == "L0.q_proj")
    base_op = next(row for row in baseline["report"]["ops"] if row["name"] == "L0.q_proj")
    gap = "link:local_sram_gap"
    assert gap not in base_op["terms_s"]
    assert projection["terms_s"][gap] > 0
    assert projection["energy_by_component"][gap] > 0
    assert next(iter(projection["tile_plans"].values()))["reserved_bytes"]["local"] > 0
    answer, _ = design(graph, args=("--detail",))
    # Repeated draft and verify rounds on the shared pool are solved jointly on its installed package,
    # every reachable branch included, and the speculative rate publishes on that solved boundary.
    from vlsr.serving_schedule_heat import QUALIFIED

    thermal = answer["thermal"]
    assert thermal["status"] == QUALIFIED, thermal.get("scope")
    assert "assumed" not in thermal
    assert set(thermal["cooling_boundaries"]) == {"core"}
    envelope = thermal["cooling_boundaries"]["core"]["envelope"]
    assert envelope["status"] == QUALIFIED and envelope["margin_c"] > 0
    branches = thermal["branches"].values()
    assert fsum(row["probability"] for row in branches) == pytest.approx(1.0)
    assert fsum(row["duration_s"] * row["probability"] for row in branches) == pytest.approx(
        answer["schedule"]["throughput_interval_s"])
    results = answer["results"]
    assert results["feasible"] is True and "nominal_tokens_per_s" not in results
    assert results["tokens_per_s"] == results["tokens_per_request"] / answer["schedule"]["throughput_interval_s"] > 0
    assert all(row["constraints"]["energy_j_per_rank"][gap] > 0 for row in answer["stages"])


def split_sources(raw, stripe=1024):
    raw["tiers"][0]["classes"] = []
    raw["tiers"][1]["channel_interleave_bytes"] = stripe
    plan = raw["floorplan"]
    blocks = plan["dies"]["logic"]["blocks"]
    blocks["phy/hbm/0"]["channel_groups"] = [{"channels": 8, "pin_mm": [1, y]} for y in (2, 6)]
    return plan, blocks


def op(result, name):
    return next(row for row in result["report"]["ops"] if row["name"] == name)


def controller_allocations(plan, lanes):
    plan["routes"] = [
        {"host": "logic", "from": f"phy/hbm/0/channel_group/{group}", "to": f"array/{slot}", "lanes": count}
        for slot, counts in enumerate(lanes) for group, count in enumerate(counts)
    ]


def test_unused_source_group_leaves_tensor_completion_unchanged(design, tiny, compact_package_mesh):
    raw = hardware(two=False)
    raw["clock_domains"] = {"mode": "shared"}
    plan, _ = split_sources(raw)
    case = {"hardware": raw, "workload": tiny()}
    controller_allocations(plan, [(4096, 800)])
    wide, _ = design(case, args=("--detail",))
    controller_allocations(plan, [(4096, 1)])
    narrow, _ = design(case, args=("--detail",))
    name = "link:logic_controller_to_bank"
    wide_service = op(wide, "L0.input_norm")["terms_s"][name]
    assert wide_service > 0
    assert op(narrow, "L0.input_norm")["terms_s"][name] == pytest.approx(wide_service)
    assert op(narrow, "L0.input_norm")["time_s"] == pytest.approx(op(wide, "L0.input_norm")["time_s"])
    assert op(narrow, "L0.input_norm")["memory_completion"] == op(wide, "L0.input_norm")["memory_completion"]
    assert narrow["constraints"]["physical_floor"]["seconds"] <= narrow["results"]["step_time_s"]


def _lane_split_cases():
    rng = Random(81457)
    for stripe in (32, 1024):
        for _ in range(5):
            x, y = rng.uniform(16, 23), rng.uniform(0.1, 7.9)
            slow, fast = rng.randint(1, 10), rng.randint(80, 2000)
            lanes = [(fast, slow), (rng.randint(10, 450), rng.randint(1, 500))]
            if rng.randrange(2):
                lanes = [tuple(reversed(counts)) for counts in lanes]
            yield stripe, x, y, lanes


@pytest.mark.parametrize("stripe,x,y,lanes", list(_lane_split_cases()))
def test_floor_stays_below_mapped_time_across_lane_splits_and_placements(
    design, tiny, compact_package_mesh, stripe, x, y, lanes
):
    raw = hardware()
    plan, blocks = split_sources(raw, stripe=stripe)
    blocks["array/1"].update(x_mm=x, pins={"bus": [0, y]})
    controller_allocations(plan, lanes)
    result, _ = design({"hardware": raw, "workload": tiny()}, args=("--detail",))
    assert result["constraints"]["physical_floor"]["seconds"] <= result["results"]["step_time_s"]
    for row in result["report"]["ops"]:
        floor = row["physical_floor"] or {}
        for bound in floor.get("members", {"kernel": floor}).values():
            assert bound.get("seconds", 0.0) <= row["time_s"] + 1e-15


def test_declared_bundle_must_fit_its_terminal_edge(design):
    plan = yaml.safe_load((EXAMPLES / "floorplans" / "hbm.yaml").read_text())
    case = {"hardware": {"extends": "fabric_hbm", "floorplan": plan}}
    plan["routes"] = [{"host": "logic", "from": "phy/hbm/0/channel_group/0", "to": "array/0", "lanes": 9000}]
    _, console = design(case, args=("--inspect",), rc=2)
    assert "M8 edge access" in console and "only" in console and "declared allocations" in console
    plan["routes"] = []
    result, console = design(case, args=("--inspect",))
    assert "edge access" in console
    edges = [row for row in result["fabric"]["floorplan"]["track_limits"] if "edge access" in row["limit"]]
    phy = next(row for row in edges if row["limit"] == "edge access phy/hbm/0 east")
    assert phy["capacity"] == pytest.approx(8 / 2)
    assert phy["used"] <= phy["capacity"] + 1e-12


def test_bus_uses_characterized_planes_and_prices_clock_crossings(design, tiny, compact_package_mesh):
    raw = hardware(two=False)
    raw["clock_domains"] = {"mode": "shared"}
    raw["tiers"][0]["classes"] = []
    plan = raw["floorplan"]
    case = {"hardware": raw, "workload": tiny()}
    base, _ = design(case, args=("--detail",))
    clock = base["hardware"]["logic"]["matrix"]["clock_ghz"]
    assert base["hardware"]["floorplan"]["bus"] == {"layers": ["M8"], "track_share": 0.5, "clock_ghz": clock}
    plan["bus"] = {"layers": ["M7", "M8"], "track_share": 0.0005, "clock_ghz": 0.78}
    fast, console = design(case, args=("--detail",))
    assert "Controller bus M7, M8 | 0.05% track share | 0.78 GHz" in console
    floorplan = fast["hardware"]["floorplan"]
    assert floorplan["bus"] == plan["bus"]
    route, = [row for row in floorplan["routes"] if row["family"] == "controller"]
    phy_edges = [limit for limit in floorplan["track_limits"] if limit["limit"] == "edge access phy/hbm/0 east"]
    assert {limit["layer"] for limit in phy_edges} == {"M7", "M8"}
    # The 12 mm PHY edge at 0.05% and 0.8 μm pitch holds seven lanes on each plane.
    # The 8 mm array edge holds five. This request exercises both planes even at
    # a narrow matrix intake.
    for limit in phy_edges:
        assert limit["capacity"] == pytest.approx(12 * 0.0005)
        assert limit["used"] == pytest.approx(8 * 0.0005)
    assert route["lane_count"] == 10
    wire_rate = 10 * 0.78e9 / 8
    assert route["bandwidth_bytes_per_s"] == pytest.approx(wire_rate)
    assert route["binding"] == "edge access array/0 west"
    for lane_group in route["planes"]:
        crossing = lane_group["clock_crossing"]
        assert crossing["latency_ns"] == pytest.approx(2 / clock + 2 / 0.78)
        assert crossing["registers_per_lane"] == 4
        assert crossing["installed_registers_per_lane"] == 8
        assert min(crossing[key] for key in ("idle_w_per_lane", "fixed_pj_per_bit", "area_um2_per_lane")) > 0
        assert lane_group["latency_ns"] > crossing["latency_ns"]
    kernel = op(fast, "L0.input_norm")
    assert kernel["bytes_by_level"]["hbm"] == 52
    assert kernel["terms_s"]["link:logic_controller_to_bank"] == pytest.approx((52 + 4 * 8) / wire_rate)
    assert kernel["time_s"] != op(base, "L0.input_norm")["time_s"]

    plan["bus"]["layers"] = ["M7", "uncharacterized"]
    _, console = design(case, args=("--inspect",), rc=2)
    assert "hardware.floorplan.bus.layers" in console and "characterized" in console
    plan["bus"]["layers"] = ["M7"]
    plan["bus"]["track_share"] = 1.1
    _, console = design(case, args=("--inspect",), rc=2)
    assert "hardware.floorplan.bus.track_share" in console
    plan["bus"].update(track_share=0.2, clock_ghz=10)
    _, console = design(case, args=("--inspect",), rc=2)
    assert "hardware.floorplan.bus.clock_ghz" in console and "characterized lane rate" in console


def test_device_name_cannot_mask_package_overhang(design):
    raw = hardware(two=False)
    plan = raw["floorplan"]
    placed = plan["package"]["chips"][0]
    placed["devices"]["hbm/0"].update(y_mm=0, height_mm=27, pins={"external": [11, 13]})
    case = {"hardware": raw}
    _, before = design(case, args=("--inspect",), rc=2)
    assert ".devices.hbm/0: outside package" in before

    raw["dies"][0]["name"] = "0"
    raw["tiers"][1]["name"] = "die"
    for level in raw["tiers"]:
        level["host"] = "0"
    plan["dies"]["0"] = plan["dies"].pop("logic")
    blocks = plan["dies"]["0"]["blocks"]
    blocks["phy/die/0"] = blocks.pop("phy/hbm/0")
    placed["dies"]["0"] = placed["dies"].pop("logic")
    placed["devices"]["die/0"] = placed["devices"].pop("hbm/0")
    _, renamed = design(case, args=("--inspect",), rc=2)
    assert ".devices.die/0: outside package" in renamed


@pytest.mark.parametrize(("base", "section", "value", "path"), [
    ("fabric_hbm_hybrid_cache", "system", ["malformed"], "system"),
    ("fabric_hbm", "system", ["malformed"], "system"),
    ("fabric_hbm", "system", {"between": ["malformed"]}, "system.between"),
    ("fabric_hbm_hybrid_cache", "tiers", 42, "tiers"),
])
def test_inherited_malformed_hardware_reports_field(design, base, section, value, path):
    _, console = design({"hardware": {"extends": base, section: value}}, args=("--inspect",), rc=2)
    assert f"hardware.{path}: expected a" in console
    assert len(console.strip().splitlines()) == 1


def test_standalone_cannot_supply_serving_inventory_context(design):
    raw = local_hardware()
    hardware_blocks(raw)["serving/phantom"] = port("east")
    for marker, message in ((True, "_serving_floorplan"), (False, "unknown serving port outside a serving graph")):
        if marker:
            raw["_serving_floorplan"] = True
        else:
            del raw["_serving_floorplan"]
        _, console = design({"hardware": raw}, args=("--inspect",), rc=2)
        assert message in console


def hardware_blocks(raw):
    return raw["floorplan"]["dies"]["logic"]["blocks"]


def port(side, **options):
    geometry = {"east": (14, 4, 1, 2), "west": (0, 4, 1, 2),
                "north": (5, 9, 2, 1), "south": (4, 0, 2, 1)}
    return box(*geometry[side], side=side, source="Study port depth.", **options)


def network(topology, links, medium="test_board_transport"):
    return dict(attachment=medium, host="logic", lanes=8, lane_gbps=8,
                links_per_chip=links, topology=topology)


def test_kr4_ring_delivery_replay_keeps_routed_and_unplaced_signaling():
    from vlsr.design import _hardware, _load_design_hardware
    from vlsr.evaluate import resolved_interconnect
    from vlsr.fabric_collectives import ring_round
    from vlsr.marginal_resources import hardware_resources

    raw = local_hardware()
    raw["system"] = {"packages": 4, "chips_per_package": 1,
                     "between": dict(network("ring", 2, "scaleup_board_40g_kr4"), lanes=4, lane_gbps=10)}
    blocks = hardware_blocks(raw)
    blocks["collective/between/0"] = port("west")
    blocks["collective/between/1"] = port("east")
    routed = _load_design_hardware(_hardware(raw, EXAMPLES))
    del raw["floorplan"]
    unplaced = _load_design_hardware(_hardware(raw, EXAMPLES))
    info = {"ring_scope": "direct", "group_size": 4, "package_stripes": 1}
    payload = 128 * 1500

    for hw, placed in ((routed, True), (unplaced, False)):
        installed = hw.links["fabric_between"]
        assert (installed.ethernet, installed.lanes, installed.lane_rate_gbps) == ("40GBASE-KR4", 4, 10.3125)
        baseline = ring_round(hw, resolved_interconnect(hw), payload, info)
        assert bool(baseline.path.clock_carriers) == placed
        delivery = next(resource for resource in hardware_resources(None, hw)
                        if resource.knob == "links.fabric_between.endpoint_bytes_per_s")
        assert delivery.apply(1) is hw
        # Move the endpoint to one quarter of wire payload capacity, whatever its initial intake.
        target = installed.bandwidth_bytes_per_s * 0.25
        changed = delivery.apply(target / (delivery.value * 1e9))
        assert changed.links["fabric_between"].endpoint_bytes_per_s == pytest.approx(target)
        replay = ring_round(changed, resolved_interconnect(changed), payload, info)
        assert replay.serialization_s == pytest.approx(payload / (installed.bandwidth_bytes_per_s * 0.25))
        assert replay.serialization_s > baseline.serialization_s
        assert replay.path.seconds > baseline.path.seconds
        assert changed.links["fabric_between"].lane_rate_gbps == installed.lane_rate_gbps
        assert changed.meta["fabric"]["networks"] == hw.meta["fabric"]["networks"]


def test_placed_dr4_prices_every_port_in_the_peer_bundle(monkeypatch):
    from dataclasses import replace
    from io import StringIO
    from types import SimpleNamespace

    from vlsr.cli import _print_link_circuits
    from vlsr.design import _hardware, _load_design_hardware
    from vlsr.evaluate import _board_static_power, resolved_interconnect
    from vlsr.fabric import catalog
    from vlsr.fabric_collectives import Hierarchy, placed_collective

    attachments = catalog()["attachments"]
    monkeypatch.setitem(attachments, "test_dr4_edge", dict(
        attachments["scaleup_optical"], geometry="edge", edge_signals={
            "signal_pitch_um": 50, "power_return_sites_per_lane": 2,
            "source": "Design: fixture host edge with 50 µm pitch and two supply and return sites per lane.",
        }))
    raw = local_hardware()
    between = dict(network("fully_connected", 1, "test_dr4_edge"), lanes=4, lane_gbps=100)
    raw["system"] = {"packages": 2, "chips_per_package": 1, "between": between}
    scope = "links.fabric_between"
    raw["asserted"] = {
        f"{scope}.{field}": {"value": value, "source": "Test endpoint characterization", "scope": scope}
        for field, value in {"endpoint_bytes_per_s": "1GB/s", "energy_pj_per_bit": 4, "activity": 0.5}.items()
    }
    blocks = hardware_blocks(raw)
    blocks["collective/between/0"] = port("west")

    def evaluate_bundle(ports):
        hw = _load_design_hardware(_hardware(raw, EXAMPLES))
        placed = hw.meta["fabric"]["networks"]["between"]
        link = resolved_interconnect(hw)
        assert link.links_per_chip == ports == placed["active_links_per_chip"]
        assert {(edge["from_rank"], edge["from_port"], edge["to_rank"], edge["to_port"])
                for edge in placed["directed_edges"]} == {
                    (rank, slot, 1 - rank, slot) for rank in range(2) for slot in range(ports)
                }
        assert sum(edge["effective_bytes_per_s"] for edge in placed["directed_edges"]
                   if edge["from_rank"] == 0) == pytest.approx(ports * 1e9)
        hierarchy = {"ranks_per_package": 2, "within": {"topology": "fully_connected", "links_per_chip": 1,
                     "link_bandwidth_bytes_per_s": 25e9, "latency_us": 1, "energy_pj_per_bit": 1}}
        system = replace(hw.system, chips=4, collective_hierarchy=hierarchy)
        routed_system = replace(system, collective_hierarchy={**hierarchy, "placed_networks": {"between": placed}})
        op = SimpleNamespace(collective="all_reduce")
        closed = Hierarchy().link_costs(op, 384000, 4, link, system)[1]
        routed = Hierarchy().link_costs(op, 384000, 4, link, routed_system)[1]
        per_phase = 96000 / (ports * 1e9)
        placed_delay = max(edge["latency_ns"] for edge in placed["directed_edges"]) * 1e-9
        assert closed.seconds == pytest.approx(2 * (per_phase + link.latency_us * 1e-6))
        assert routed.seconds == pytest.approx(2 * (per_phase + placed_delay))
        assert routed.wire_bytes == closed.wire_bytes == 192000
        assert routed.traversals == closed.traversals == 2
        return placed_collective("between", "all_to_all", 2, 192000, link, placed)

    single = evaluate_bundle(1)
    between["links_per_chip"] = 2
    blocks["collective/between/1"] = port("east")
    striped = evaluate_bundle(2)
    assert striped.seconds < single.seconds
    assert striped.wire_bytes == single.wire_bytes == 96000
    for cost in (single, striped):
        assert cost.energy_j - cost.endpoint_energy_j == pytest.approx(cost.wire_bytes * 8 * 4e-12)
    assert striped.clock_carriers[0][:3] == (48000, 1, 2)

    del raw["asserted"]
    between["endpoint_characterization"] = {
        field: {"value": value, "source": "Controlled endpoint fixture", "scope": scope}
        for field, value in {"endpoint_bytes_per_s": 1e9, "energy_pj_per_bit": 4, "activity": 0.5,
                             "leakage_w_per_lane": 0.25, "actual_endpoint_latency_ns": 420,
                             "client_dma_latency_ns": 20, "client_tail_latency_ns": 5,
                             "endpoint_area_mm2": 0.01}.items()
    }
    characterized = evaluate_bundle(2)
    assert characterized.wire_bytes == striped.wire_bytes
    assert characterized.energy_j - characterized.endpoint_energy_j == pytest.approx(
        characterized.wire_bytes * 8 * 4e-12)
    assert characterized.seconds < striped.seconds
    installed = _load_design_hardware(_hardware(raw, EXAMPLES))
    assert installed.links["fabric_between"].activity == 0.5
    _, die, *_ = _board_static_power(installed, None, True, [])
    assert die["static:interconnect"] == pytest.approx(2)
    evidence = installed.meta["fabric"]["link_circuits"]["fabric_between"]["ethernet"]
    assert not evidence["unresolved"]
    assert evidence["channel_status"] == "physical compliance unevaluated"

    del between["endpoint_characterization"]["endpoint_bytes_per_s"]
    raw["asserted"] = {f"{scope}.endpoint_bytes_per_s": {
        "value": "1GB/s", "source": "Controlled legacy intake fixture", "scope": scope,
    }}
    mixed = _load_design_hardware(_hardware(raw, EXAMPLES))
    circuits = mixed.meta["fabric"]["link_circuits"]
    mixed_evidence = circuits["fabric_between"]["ethernet"]
    assert not mixed_evidence["unresolved"]
    assert not mixed_evidence["unresolved_reasons"]
    assert not mixed.links["fabric_between"].timing_unknown
    console = StringIO()
    _print_link_circuits(circuits, file=console)
    assert "Controlled legacy intake fixture" in console.getvalue()
    assert "Unresolved mac_client_dma_and_intake" not in console.getvalue()
    activity = between["endpoint_characterization"].pop("activity")
    with pytest.raises(ValueError, match="characterized activity must be supplied together"):
        _load_design_hardware(_hardware(raw, EXAMPLES))
    between["endpoint_characterization"]["activity"] = {**activity, "value": 1.01}
    with pytest.raises(ValueError, match=r"activity.value: expected a bit-toggle fraction"):
        _load_design_hardware(_hardware(raw, EXAMPLES))


def test_package_collective_prices_actual_ports_and_ignores_spare(design, tiny):
    raw = local_hardware()
    plan = raw["floorplan"]
    blocks = hardware_blocks(raw)
    raw["system"] = {"packages": 1, "chips_per_package": 2, "within": network("ring", 1, "cache_bridge")}
    blocks["collective/within/0"] = port("east")
    plan["package"] = {"width_mm": 31, "height_mm": 10, "chips": [
        {"dies": {"logic": {"x_mm": 0, "y_mm": 0}}},
        {"dies": {"logic": {"x_mm": 16, "y_mm": 0, "orientation": "FN"}}},
    ]}
    case = {"hardware": raw, "workload": {**tiny(96, 4, kv_heads=2), "parallelism": {"tp": 2}}}
    base, _ = design(case, args=("--detail",))
    raw["system"]["within"]["links_per_chip"] = 2
    blocks["collective/within/1"] = port("west", attach_to="array/0")
    plan["routes"] = [{"host": "logic", "from": "collective/within/1", "to": "array/0", "lanes": 1}]
    spare, _ = design(case, args=("--detail",))
    before, after = (point["hardware"]["networks"]["within"] for point in (base, spare))
    assert after["endpoint_idle_w_per_rank"] > before["endpoint_idle_w_per_rank"]
    assert after["directed_edges"] == before["directed_edges"]
    edge, reverse = after["directed_edges"]
    assert (edge["from_rank"], edge["from_port"], edge["to_rank"], edge["to_port"]) == (0, 0, 1, 0)
    assert edge["length_mm"] == 1
    assert edge["effective_bytes_per_s"] == 8e9
    assert reverse["energy_pj_per_bit"] == edge["energy_pj_per_bit"]
    assert spare["constraints"]["collective_path_per_rank"] == base["constraints"]["collective_path_per_rank"]
    placement = spare["hardware"]["floorplan"]
    external, = [row for row in placement["routes"] if row["family"] == "collective package"]
    assert not any(row["family"] == "collective external" for row in placement["routes"])
    assert edge["energy_pj_per_bit"] == pytest.approx(external["energy_pj_per_bit"] + edge["endpoint_energy_pj_per_bit"])
    assert edge["latency_ns"] == pytest.approx(external["latency_ns"] + edge["endpoint_latency_ns"])
    assert external["energy_pj_per_bit"] == edge["external_energy_pj_per_bit"]
    assert placement["route_families"]["collective package"]["energy_pj_per_bit"] == external["energy_pj_per_bit"]

    raw["system"].update(packages=2, between=network("ring", 2))
    blocks["collective/between/0"] = port("south", pins={"bus": [1, 1]})
    blocks["collective/between/1"] = port("north")
    board, _ = design(case, args=("--inspect",))
    wire_rows = board["fabric"]["floorplan"]["routes"]
    legs = [row for row in wire_rows if row["family"] == "collective endpoint" and row["link"] == "fabric_between"]
    assert legs[0]["latency_ns"] != legs[1]["latency_ns"]
    for edge in board["fabric"]["networks"]["between"]["directed_edges"]:
        assert {edge["from_port"], edge["to_port"]} == {0, 1}
        assert edge["latency_ns"] - edge["external_latency_ns"] == pytest.approx(sum(row["latency_ns"] for row in legs))


def test_mesh_axis_uses_its_own_two_ports(design, tiny):
    raw = local_hardware()
    plan = raw["floorplan"]
    blocks = hardware_blocks(raw)
    raw["system"] = {"packages": 16, "chips_per_package": 1, "between": network("torus2d", 4)}
    for slot, side in enumerate(("east", "west", "north", "south")):
        blocks[f"collective/between/{slot}"] = port(side, attach_to="array/0")
    case = {"hardware": raw, "workload": {**tiny(96, 4), "parallelism": {"tp": 3, "pp": 4}}}
    base, _ = design(case)
    plan["routes"] = [{"host": "logic", "from": "collective/between/3", "to": "array/0", "lanes": 1}]
    narrow, _ = design(case)
    before, after = (point["constraints"]["path_costs"] for point in (base, narrow))
    horizontal = "mesh_tensor_collective:mesh_rank_0_0>mesh_rank_1_0"
    vertical = "mesh_pipeline_send:mesh_rank_0_0>mesh_rank_0_1"
    assert before[horizontal] == after[horizontal]
    assert (after[horizontal]["from_port"], after[horizontal]["to_port"]) == (0, 1)
    assert (after[vertical]["from_port"], after[vertical]["to_port"]) == (2, 3)
    assert after[vertical]["seconds"] > before[vertical]["seconds"]
    rows = narrow["hardware"]["networks"]["between"]["directed_edges"]
    edge = next(row for row in rows if (row["from_rank"], row["to_rank"]) == (0, 4))
    endpoints = {row["from"]: row for row in narrow["hardware"]["floorplan"]["routes"]
                 if row["family"] == "collective endpoint"}
    assert after[vertical]["effective_bytes_per_s"] == pytest.approx(
        endpoints["collective/between/3"]["bandwidth_bytes_per_s"])
    assert edge["endpoint_latency_ns"] == pytest.approx(
        sum(endpoints[f"collective/between/{slot}"]["latency_ns"] for slot in (2, 3)))


def test_mesh_shared_conductor_serializes_both_directions_in_schedule_and_floor(design, tiny):
    raw = local_hardware()
    raw["system"] = {"packages": 8, "chips_per_package": 1, "between": network("torus2d", 3)}
    blocks = hardware_blocks(raw)
    for slot, side in enumerate(("east", "north", "south")):
        blocks[f"collective/between/{slot}"] = port(side, attach_to="array/0")
    decl = {"host": "logic", "from": "collective/between/0", "to": "array/0", "lanes": 1}
    raw["floorplan"]["routes"] = [decl]
    # Keep conductors binding even with the separate board endpoint latency budget.
    case = {"hardware": raw, "workload": {**tiny(96, 4, kv_heads=2), "batch": 2,
                                         "parallelism": {"tp": 2, "pp": 4}}}
    shared, _ = design(case)
    decl["separate_directions"] = True
    separate, _ = design(case)
    narrow_port = []
    collective_service = []
    for point in (shared, separate):
        constraints = point["constraints"]
        stage = constraints["stage_constraints"][0]["constraints"]
        hops = [row for name, row in constraints["path_costs"].items()
                if name.startswith("mesh_tensor_collective") and row["stage"] == 0]
        assert len(hops) == 2 and all(row["from_port"] == row["to_port"] == 0 for row in hops)
        port_row, = [row for row in point["hardware"]["floorplan"]["routes"] if row["from"] == decl["from"]]
        narrow_port.append(port_row)
        rate = port_row["bandwidth_bytes_per_s"]
        assert rate == pytest.approx(port_row["link_model"]["lane_rate_gbps"] * 1e9 / 8)
        floor = stage["physical_floor"]["resources"]
        total = sum(row["wire_bytes"] for row in hops)
        charged = stage["collective_path_per_rank"]["mesh_tensor_collective"]["seconds"]
        collective_service.append(charged)
        bus = "collective port:rank/0/port/0/array/0"
        if point is shared:
            assert floor[f"{bus}:shared"]["seconds"] == pytest.approx(total / rate)
            assert charged >= total / rate
            assert all(row["seconds"] >= total / rate for row in hops)
        else:
            assert f"{bus}:shared" not in floor
            assert floor[f"{bus}:send"]["seconds"] == pytest.approx(total / (2 * rate))
            assert floor[f"{bus}:receive"]["seconds"] == pytest.approx(total / (2 * rate))
    assert collective_service[1] < collective_service[0]
    shared_wire, duplex_wire = narrow_port
    assert shared_wire["link_model"]["shared_directions"]
    assert not duplex_wire["link_model"]["shared_directions"]
    for key in ("lane_count", "track_area_mm2", "area_mm2", "idle_w"):
        assert duplex_wire[key] == pytest.approx(2 * shared_wire[key])
    decl["lanes"] = 700
    _, console = design(case, args=("--inspect",), rc=2)
    assert "edge access collective/between/0 west" in console


def serving_graph(tiny):
    pools = {}
    for name, x, orientation in (("a", 0, "N"), ("b", 16, "FN")):
        raw = local_hardware()
        raw["clock_domains"] = {"mode": "shared"}
        raw["floorplan"]["package"] = {"width_mm": 31, "height_mm": 10, "frame": "joint", "chips": [
            {"dies": {"logic": {"x_mm": x, "y_mm": 0, "orientation": orientation}}},
        ]}
        hardware_blocks(raw)["serving/bridge"] = port("east", attach_to="array/0")
        pools[name] = {"hardware": raw, "package": "joint"}
    workload = tiny(96, 4)
    return {
        "pools": pools,
        "stages": [{"name": "prompt", "pool": "a", "workload": {**workload, "phase": "prefill"}},
                   {"name": "decode", "pool": "b", "workload": workload}],
        "links": {"bridge": {"attachment": "cache_bridge", "lanes": 8, "lane_gbps": 8}},
        "transfers": [{"from": "prompt", "to": "decode", "link": "bridge", "tensor": "kv_cache"}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "prefill_fraction": 0.5}},
    }


def simulate_population(graph, *, prompt, duration, rate):
    for stage in graph["stages"]:
        stage["workload"].pop("context")
    graph["schedule"] = {
        "policy": "pipeline", "requests": {"mix": [{"prompt_tokens": prompt, "output_tokens": 2}]},
        "simulation": {"duration_s": duration, "arrival_rates_rps": [rate], "arrival_process": "regular",
                       "max_batch_size": 1}, "slo": {"ttft_s": 1, "tpot_s": 1},
    }


KR4_COMPLETE_LINK = "attachments.scaleup_board_40g_kr4.complete_link"


def kr4_serving(tiny, attachment="scaleup_board_40g_kr4"):
    """Two board-level pools joined by one four-lane 40GBASE-KR4 port with a stated traffic energy."""
    graph = serving_graph(tiny)
    for pool in graph["pools"].values():
        del pool["package"]
        del pool["hardware"]["floorplan"]
    graph["links"]["bridge"] = {"attachment": attachment, "lanes": 4, "lane_gbps": 10}
    graph["asserted"] = {"links.bridge.energy_pj_per_bit": kr4_assertion(4)}
    return graph


def kr4_assertion(value):
    return {"value": value, "scope": "links.bridge", "source": "Test endpoint characterization"}


@pytest.mark.usefixtures("hotspot_default")
def test_kr4_serving_exposes_unknown_client_timing_and_charges_estimated_idle(design, tiny):
    graph = kr4_serving(tiny)
    standby = "links.bridge.phy_idle_power_w"
    estimated, console = design(graph)
    transfer = estimated["transfers"][0]
    client_gaps = ("mac_client_dma_and_intake", "mac_client_framing_and_tail_completion")
    assert transfer["memory_completion"]["status"] == "incomplete"
    assert {f"links.bridge.{name}" for name in client_gaps} <= set(transfer["memory_completion"]["missing"])
    assert all(f"Unresolved {name}" in console for name in client_gaps)
    assert transfer["link_energy_j_per_request"] > 0

    # Installed PHY standby is the disclosed complete-lane engineering estimate, not a measurement.
    default = estimated["default_assumptions"][f"{KR4_COMPLETE_LINK}.idle_w_per_lane"]
    assert default["kind"] == "default assumption" and default["unit"] == "W/lane"
    assert "Engineering estimate" in default["basis"] and "not measured" in default["basis"]
    low, high = default["sensitivity_values"]
    assert low < default["value"] < high
    assert f"Default assumption {KR4_COMPLETE_LINK}.idle_w_per_lane" in console
    endpoint_w = 4 * default["value"]
    assert transfer["phy_idle_power_w"] == pytest.approx(endpoint_w, rel=1e-12)
    # Both installed endpoints draw the estimated standby over the service interval.
    assert sum(row["installed_w"] for name, row in estimated["range_port_costs"].items()
               if name.startswith(standby)) == pytest.approx(2 * endpoint_w, rel=1e-12)
    assert "Installed serving port" in console
    assert sum(row["local_added_j"] for name, row in estimated["range_port_costs"].items()
               if name.startswith(standby)) == pytest.approx(
                   2 * endpoint_w * estimated["schedule"]["throughput_interval_s"], rel=1e-12)
    metrics = estimated["results"]
    assert metrics["energy_j_per_request"] > 0
    assert standby not in metrics.get("metric_coverage", {}).get("request_energy", ())

    # The estimate is charged exactly as a stated equal endpoint standby would be.
    graph["asserted"][standby] = kr4_assertion(f"{endpoint_w!r} W")
    stated, _ = design(graph)
    assert f"{KR4_COMPLETE_LINK}.idle_w_per_lane" not in stated["default_assumptions"]
    assert stated["results"]["energy_j_per_request"] == pytest.approx(metrics["energy_j_per_request"], rel=1e-9)
    graph["asserted"][standby] = kr4_assertion("0 W")
    zero, _ = design(graph)
    assert zero["results"]["energy_j_per_request"] < metrics["energy_j_per_request"]
    graph["asserted"][standby] = kr4_assertion("0.75 W")
    priced, _ = design(graph)
    assert priced["transfers"][0]["link_energy_j_per_request"] == transfer["link_energy_j_per_request"]
    assert sum(row["installed_w"] for name, row in priced["range_port_costs"].items()
               if name.startswith(standby)) == pytest.approx(1.5)
    assert priced["results"]["energy_j_per_request"] > metrics["energy_j_per_request"]

    del graph["asserted"][standby]
    simulate_population(graph, prompt=16, duration=0.015, rate=200)
    simulated, _ = design(graph)
    simulation = simulated["simulation"]
    assert "Missing installed standby inputs" not in simulation["energy_scope"]
    assert simulation["candidates"][0]["energy_j"] > 0


@pytest.mark.usefixtures("hotspot_default")
def test_uncharacterized_kr4_serving_keeps_installed_idle_unknown(design, tiny, monkeypatch):
    from vlsr.fabric import catalog

    # A KR4 board port without the simulated analog idle characterization has no basis for a lane estimate.
    attachments = catalog()["attachments"]
    medium = {key: value for key, value in attachments["scaleup_board_40g_kr4"].items()
              if key != "analog_idle_pilot"}
    monkeypatch.setitem(attachments, "uncharacterized_40g_kr4", medium)
    graph = kr4_serving(tiny, "uncharacterized_40g_kr4")
    standby = "links.bridge.phy_idle_power_w"
    missing, console = design(graph)
    assert not any(key.startswith("attachments.uncharacterized_40g_kr4.complete_link")
                   for key in missing["default_assumptions"])
    transfer = missing["transfers"][0]
    assert transfer["phy_idle_power_w"] is None
    assert transfer["link_energy_j_per_request"] > 0
    metrics = missing["results"]
    assert metrics["energy_j_per_request"] is None
    assert standby in metrics["metric_coverage"]["request_energy"]
    assert standby in console

    graph["asserted"][standby] = kr4_assertion("0.75 W")
    priced, _ = design(graph)
    assert sum(row["installed_w"] for name, row in priced["range_port_costs"].items()
               if name.startswith(standby)) == pytest.approx(1.5)
    assert priced["results"]["energy_j_per_request"] > 0

    del graph["asserted"][standby]
    simulate_population(graph, prompt=16, duration=0.015, rate=200)
    simulated, _ = design(graph)
    simulation = simulated["simulation"]
    assert standby in simulation["energy_scope"]
    assert simulation["candidates"][0]["energy_j"] is None
    assert "nominal_energy_j" not in simulation["candidates"][0]


def test_kr4_serving_consumes_characterized_client_stages(design, tiny):
    graph = serving_graph(tiny)
    for pool in graph["pools"].values():
        del pool["package"]
        del pool["hardware"]["floorplan"]
    inputs = {field: {"value": value, "source": "Controlled endpoint fixture", "scope": "links.bridge"}
              for field, value in {"energy_pj_per_bit": 4, "activity": 0.5, "leakage_w_per_lane": 0.125,
                                   "endpoint_bytes_per_s": 1e9, "actual_endpoint_latency_ns": 300,
                                   "client_dma_latency_ns": 15, "client_tail_latency_ns": 3}.items()}
    inputs["actual_endpoint_latency_ns"]["basis"] = "matched_endpoint_measurement"
    inputs["energy_pj_per_bit"]["basis"] = "incremental_traffic_energy"
    inputs["leakage_w_per_lane"]["basis"] = "complete_phy_idle"
    graph["links"]["bridge"] = {"attachment": "scaleup_board_40g_kr4", "lanes": 4, "lane_gbps": 10,
                                "endpoint_characterization": inputs}
    initial, console = design(graph)
    transfer = initial["transfers"][0]
    assert not transfer.get("unknown_network_stages")
    assert transfer["link_circuits"]["characterized_inputs"] == inputs
    assert "client_dma_latency_ns 15" in console
    assert sum(row["installed_w"] for key, row in initial["range_port_costs"].items()
               if key.startswith("links.bridge.phy_idle_power_w")) == pytest.approx(1)
    inputs["client_tail_latency_ns"]["value"] = 80
    slower, _ = design(graph)
    assert slower["transfers"][0]["wire_completion_delay_s_per_request"] > (
        transfer["wire_completion_delay_s_per_request"])
    assert slower["transfers"][0]["latency_s"] - transfer["latency_s"] == pytest.approx(77e-9)


@pytest.mark.parametrize("preset", ("edge", "hbm", "hbm_in_package", "sram_mesh"))
def test_kr4_installed_client_bridge_limits_readiness(design, tmp_path, preset):
    source = EXAMPLES.parent / "vlsr" / "presets" / "hw" / f"fabric_{preset}.yaml"
    hardware = yaml.safe_load(source.read_text())
    system = hardware["system"]
    bridge = system["between"]
    inputs = bridge["endpoint_characterization"]
    gap = "mac_client_dma_and_intake"
    intake_gap = "on_die_intake_bytes_per_s"
    tail = "mac_client_framing_and_tail_completion"
    tail_input = "client_tail_latency_ns"
    if preset == "sram_mesh":
        # The routed evaluator builds the stage from a model config. Keep the
        # shipped layer widths and use one layer and one row of the 16 × 16 mesh.
        model = tmp_path / "model.json"
        config = json.loads((EXAMPLES / "models" / "Llama-3.2-1B.config.json").read_text())
        config.update(num_hidden_layers=1, vocab_size=256)
        model.write_text(json.dumps(config))
        workload = {"model": model.name, "phase": "decode", "batch": 1, "context": 32,
                    "precision": {"weights": "int8"}, "parallelism": {"tp": 16, "pp": 1}}
    else:
        tp = system["packages"] * system["chips_per_package"]
        table = tmp_path / "exchange.json"
        # A 4 KiB BF16 all-reduce exercises the installed between-package path.
        save_workload(Workload("exchange", "decode", 1, 1, 1, [
            Op("exchange", "collective", "decode", 0, "bf16", collective="all_reduce", collective_bytes=4096)
        ], {"parallelism": {"tp": tp, "pp": 1}}), table)
        workload = {"model": table.name}
    case = {"hardware": hardware, "workload": workload}

    installed, console = design(case, args=("--detail",))
    circuit = installed["hardware"]["link_circuits"]["fabric_between"]
    records = circuit["characterized_inputs"]
    assert records["endpoint_bytes_per_s"]["value"] == 64e9
    assert records["endpoint_bytes_per_s"]["basis"] == "ready_client_bridge"
    assert records["client_dma_latency_ns"]["value"] == 2
    assert records["client_dma_latency_ns"]["basis"] == "ready_client_bridge"
    expected_tail, mac_rate = 3.2, 5e9
    assert records[tail_input]["value"] == pytest.approx(expected_tail)
    assert records[tail_input]["basis"] == "xlgmii_transfer_budget"
    assert circuit["full_frame_payload_bytes_per_s"] == pytest.approx(mac_rate * 1500 / 1538)
    gaps = circuit["unresolved_reasons"]
    for field in (gap, intake_gap, tail):
        assert field in gaps
        assert f"Unresolved {field}" in console
    assert "endpoint_bytes_per_s 6.4e+10" in console
    assert f"{tail_input} {expected_tail:g}" in console

    tail_record = inputs.pop(tail_input)
    missing, console = design(case, args=("--inspect",))
    reasons = missing["fabric"]["link_circuits"]["fabric_between"]["unresolved_reasons"]
    for field in (gap, intake_gap, tail):
        assert field in reasons
        assert f"Unresolved {field}" in console
    inputs[tail_input] = tail_record

    intake = inputs.pop("endpoint_bytes_per_s")
    missing, console = design(case, args=("--inspect",))
    reasons = missing["fabric"]["link_circuits"]["fabric_between"]["unresolved_reasons"]
    assert (tail in reasons) == (tail in circuit["unresolved_reasons"])
    for field in (gap, intake_gap):
        assert field in reasons
        assert f"Unresolved {field}" in console

    inputs["endpoint_bytes_per_s"] = {**intake, "value": 1e9}
    slower, _ = design(case, args=("--detail",))
    if preset == "sram_mesh":
        between = "mesh_tensor_collective"
        baseline_op = next(row for row in installed["reports"][0]["ops"] if between in row["collective_by_link"])
        slower_op = next(row for row in slower["reports"][0]["ops"] if row["name"] == baseline_op["name"])
    else:
        baseline_op = op(installed, "exchange")
        slower_op = op(slower, "exchange")
        between = "between" if "between" in baseline_op["collective_by_link"] else "fabric_between"
    baseline_path = baseline_op["collective_by_link"][between]
    slower_path = slower_op["collective_by_link"][between]
    assert baseline_path["wire_bytes"] > 0
    assert slower_path["wire_bytes"] == baseline_path["wire_bytes"]
    assert slower_path["seconds"] > baseline_path["seconds"]


def test_kr4_installed_client_bridge_serving_readiness(design, tiny):
    source = EXAMPLES.parent / "vlsr" / "presets" / "hw" / "fabric_edge.yaml"
    bridge = yaml.safe_load(source.read_text())["system"]["between"]
    tail_input = "client_tail_latency_ns"
    fields = ("endpoint_bytes_per_s", "client_dma_latency_ns", tail_input)
    inputs = {field: bridge["endpoint_characterization"][field] for field in fields}
    gap = "links.bridge.mac_client_dma_and_intake"
    tail = "links.bridge.mac_client_framing_and_tail_completion"

    graph = serving_graph(tiny)
    for pool in graph["pools"].values():
        del pool["package"]
        del pool["hardware"]["floorplan"]
    link = {"attachment": "scaleup_board_40g_kr4", "lanes": 4, "lane_gbps": 10, "endpoint_characterization": inputs}
    graph["links"]["bridge"] = link

    installed, console = design(graph)
    transfer = installed["transfers"][0]
    assert "endpoint_bytes_per_s 6.4e+10" in console
    assert f"{tail_input} 3.2" in console
    # The ready bridge startup and XLGMII tail are charged, so their stages are estimated rather than open;
    # the physical gaps stay named in the console.
    assert gap not in transfer["unknown_network_stages"]
    assert tail not in transfer["unknown_network_stages"]
    charged = transfer["link_circuits"]["timing_estimates"]
    assert charged["mac_client_dma_and_intake"]["charged_ns"] == inputs["client_dma_latency_ns"]["value"]
    assert charged["mac_client_framing_and_tail_completion"]["charged_ns"] == inputs[tail_input]["value"]
    assert "Unresolved mac_client_dma_and_intake" in console
    assert "Unresolved mac_client_framing_and_tail_completion" in console
    assert "on_die_intake_bytes_per_s" in transfer["link_circuits"]["unresolved_reasons"]
    assert "Unresolved on_die_intake_bytes_per_s" in console

    tail_record = inputs.pop(tail_input)
    missing, _ = design(graph)
    missing_transfer = missing["transfers"][0]
    incomplete = missing_transfer["memory_completion"]["missing"]
    # Without the tail budget only the tail stage is open; the ready bridge startup stays charged.
    assert gap not in incomplete
    assert tail in incomplete
    assert transfer["latency_s"] - missing_transfer["latency_s"] == pytest.approx(3.2e-9, abs=1e-15)
    inputs[tail_input] = tail_record

    inputs["endpoint_bytes_per_s"] = {**inputs["endpoint_bytes_per_s"], "value": 1e9}
    slower, _ = design(graph)
    slow_transfer = slower["transfers"][0]
    assert slow_transfer["mac_bytes_per_s"] == transfer["mac_bytes_per_s"] == 5e9
    assert slow_transfer["latency_s"] == transfer["latency_s"]
    assert slow_transfer["wire_hold_s_per_request"] > transfer["wire_hold_s_per_request"]
    assert slow_transfer["seconds_per_request"] > transfer["seconds_per_request"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("hotspot_default")
def test_serving_detour_matches_inspection_pricing_and_simulation(design, tiny):
    graph = serving_graph(tiny)
    graph["pools"]["a"]["hardware"]["floorplan"]["routes"] = [
        {"host": "logic", "from": "serving/bridge", "to": "array/0", "via_mm": [[14.5, 9]]},
    ]
    inspection, console = design(graph, args=("--inspect",))
    assert "23.9 mm" in console
    path = inspection["links"]["bridge"]
    assert path["endpoints"]["a"]["route_length_mm"] == pytest.approx(23.9)
    geometry = path["endpoint_placements"]["a"]
    assert geometry["length_mm"] == pytest.approx(23.9)
    assert geometry["paths"][0]["length_mm"] == pytest.approx(23.9)
    assert geometry["paths"][0]["via_mm"] == [[14.5, 9]]
    simulate_population(graph, prompt=16, duration=0.015, rate=200)
    actual, _ = design(graph)
    best = check_published_simulation(actual)["best"]
    assert best["arrivals"] == best["completed_requests"] == 3  # 200 rps regular over 15 ms
    assert best["emitted_output_tokens"] == 6
    assert best["output_tokens_per_s"] == pytest.approx(6 / 0.015, rel=1e-12)
    assert best["slo_attainment"] == 1
    assert actual["transfers"][0]["endpoint_placements"]["a"] == geometry


@pytest.mark.usefixtures("isolated_thermal")
def test_placed_adapter_standby_covers_powered_replicas_and_stage_limits(design, tiny):
    graph = serving_graph(tiny)
    # Keep the active wire below both stage caps so the first control can throttle.
    graph["links"]["bridge"]["lane_gbps"] = 7
    result, console = design(graph)
    transfer, = result["transfers"]
    idle = result["placed_adapter_idle"]
    powered = result["schedule"]["throughput_interval_s"]
    reconciled = transfer["energy_j_per_request"]
    for stage, side in zip(result["stages"], ("source", "target")):
        adapter = transfer[f"{side}_adapter"]
        watts = adapter["idle_w"]
        expected_dynamic = transfer["bytes_per_call"] * 8e-12 * adapter["energy_pj_per_bit"] * transfer["calls_per_request"]
        assert transfer[f"{side}_adapter_j_per_request"] == pytest.approx(expected_dynamic, rel=1e-10, abs=0)
        assert idle[stage["pool"]]["energy_j_per_request"] == pytest.approx(watts * powered, rel=1e-10, abs=0)
        terms = stage["constraints"]["energy_j_per_rank"]
        assert terms["static:serving_adapter:bridge"] == pytest.approx(watts * stage["seconds_per_call"])
        reconciled += stage["energy_j_per_request"] + watts * powered - idle[stage["pool"]]["in_stage_energy_j_per_request"]
        graph["pools"][stage["pool"]]["hardware"]["power_limit_w"] = (
            stage["energy_j_per_call"] / stage["seconds_per_call"] - watts / 2)
    assert result["results"]["energy_j_per_request"] == pytest.approx(reconciled, rel=1e-10, abs=0)
    assert "placed adapter idle" in console
    limited, _ = design(graph)
    assert limited["results"]["tokens_per_s"] < result["results"]["tokens_per_s"]
    for stage in limited["stages"]:
        cap = graph["pools"][stage["pool"]]["hardware"]["power_limit_w"]
        assert stage["energy_j_per_call"] / stage["seconds_per_call"] <= cap * (1 + 1e-6)
    # A cap between the standing loads with and without an adapter is infeasible.
    first = result["stages"][0]
    static = sum(j for name, j in first["constraints"]["energy_j_per_rank"].items() if name.startswith("static"))
    graph["pools"]["a"]["hardware"]["power_limit_w"] = (
        static / first["seconds_per_call"] - idle["a"]["watts_per_rank"] / 2)
    rejected, output = design(graph, rc=2)
    assert rejected["results"]["tokens_per_s"] is None and "static power" in output


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("hotspot_default")
def test_simulated_adapter_watts_extend_into_idle_time(design, tiny):
    from vlsr.design import _hardware, _load_design_hardware
    from vlsr.serving_transport import installed_idle_board_watts

    graph = serving_graph(tiny)
    simulate_population(graph, prompt=16, duration=0.006, rate=50)
    short, _ = design(graph)
    graph["schedule"]["simulation"]["duration_s"] = 0.017
    long, _ = design(graph)
    a, b = (check_published_simulation(result)["candidates"][0] for result in (short, long))
    assert a["completed_requests"] == b["completed_requests"] == 1
    total_idle = 0.0
    transfer, = short["transfers"]
    for stage, side in zip(short["stages"], ("source", "target"), strict=True):
        terms = stage["constraints"]["energy_j_per_rank"]
        assert terms["static:serving_adapter:bridge"] > 0
        declared = graph["pools"][stage["pool"]]["hardware"]
        hardware = _load_design_hardware(_hardware(declared, Path.cwd()), serving=True, pool=stage["pool"])
        total_idle += installed_idle_board_watts(hardware, {"exclude_terms": []})
        total_idle += transfer[f"{side}_adapter"]["idle_w"]
    assert b["energy_j"] - a["energy_j"] == pytest.approx(total_idle * (b["measurement_s"] - a["measurement_s"]))


def test_serving_copy_board_cap_uses_the_busiest_rank():
    from vlsr.serving_transport import copy_seconds, idle_board_watts

    hw = SimpleNamespace(meta={"fabric": {"floorplan": True}})
    report = SimpleNamespace(step_time_s=1.0, feasible=True, power_limit_w=12.0, metric_coverage={},
                             energy_by_component={"clock:mxu": 9.0}, thermal_detail={"max_active_static_w": 10.0})
    assert idle_board_watts(report) == 9.0
    assert copy_seconds(hw, report, 1.0, 3.0, "resident copy") == 1.5
    report.energy_by_component["clock:mxu"] = 8.0
    report.thermal_detail.update(max_active_static_w=8.0, max_idle_static_w=11.0)
    assert copy_seconds(hw, report, 1.0, 3.0, "resident copy") == 1.0
    report.thermal_detail["max_idle_static_w"] = 13.0
    with pytest.raises(ValueError, match="spare board standby exceeds"):
        copy_seconds(hw, report, 1.0, 3.0, "resident copy")


def test_serving_copy_clocks_include_all_mapped_rank_groups():
    from vlsr.serving_transport import replica_copy_standby_watts
    from test_evaluate_helpers import toy_hw

    hw = toy_hw()
    hw = replace(hw, system=replace(hw.system, chips=3), meta={"compute_powered_idle_w": {"mxu": 10.0}})
    groups = tuple(SimpleNamespace(chips=1, step_time_s=2.0, throttle_factor=1.0, metric_coverage={},
                                   energy_by_component={"clock:mxu": 2.0 * watts, "static": 4.0,
                                                        "static:serving_adapter:bridge": 1.0}) for watts in (8.0, 6.0))
    options = {"exclude_terms": []}
    assert replica_copy_standby_watts(hw, groups, options) == (24.0, 4.0)
    assert replica_copy_standby_watts(hw, groups, options, include_adapters=True) == (24.0, 5.0)


def test_serving_copy_spare_rank_charges_the_installed_clock_tree():
    from vlsr.clock_domains import clock_side
    from vlsr.default_assumptions import collect_defaults
    from vlsr.derivations.clock_tree import charged_members
    from vlsr.hardware_coverage import network_standby_gaps
    from vlsr.run import load_hw
    from vlsr.serving_transport import installed_idle_board_watts
    from conftest import characterize_for_test

    charged = {"exclude_terms": [], "clock_distribution": "charged"}
    # A port with no standby basis leaves the unoccupied rank unpriced until an input is supplied.
    optical = load_hw({"extends": "fabric_hbm", "system": {"between": {
        "attachment": "scaleup_optical_40g_lr4", "endpoint_characterization": None}}})
    assert "links.fabric_between.leakage_w_per_lane" in network_standby_gaps(optical)
    assert installed_idle_board_watts(optical, charged) is None
    supplied = characterize_for_test(optical)
    assert "links.fabric_between.leakage_w_per_lane" in supplied.meta["synthetic_test_inputs"]
    assert installed_idle_board_watts(supplied, charged) > 0

    # As shipped, the KR4 port standby is the disclosed complete-lane estimate and the HBM standby is derived.
    with collect_defaults() as defaults:
        hw = load_hw("fabric_hbm")
    assert f"{KR4_COMPLETE_LINK}.idle_w_per_lane" in defaults.values
    assert not network_standby_gaps(hw)
    assert not {"memory.hbm.leakage_w", "links.fabric_between.leakage_w_per_lane"} & set(
        characterize_for_test(hw).meta["synthetic_test_inputs"])
    tree = charged_members(hw)
    tree_w = fsum(row["dynamic_w"] + row["leakage_w"] for row in tree)
    assert tree_w > 0
    clock_w = fsum(hw.meta["compute_powered_idle_w"].values())
    rated = installed_idle_board_watts(hw, {"exclude_terms": []})
    assert rated > 0
    assert installed_idle_board_watts(hw, charged) == pytest.approx(rated + tree_w)
    factor = 0.5

    def rate(member):
        return factor if clock_side(hw, member, "memory") == "logic" else 1.0

    slowed_tree_w = fsum(row["dynamic_w"] * rate(row["member"]) + row["leakage_w"] for row in tree)
    bridge_delta = []
    for pair, bridge in hw.meta["_clock_bridges"].items():
        old = bridge.source_ghz + bridge.destination_ghz
        new = bridge.source_ghz * rate(pair[0]) + bridge.destination_ghz * rate(pair[1])
        bridge_delta.append(bridge.idle_clock_w * (new / old - 1.0))
    controller_delta = fsum(watts * (rate(f"link:{name}") - 1.0)
                            for name, watts in hw.meta.get("controller_clock_power_w", {}).items())
    assert installed_idle_board_watts(hw, charged, clock_factor=factor) == pytest.approx(
        rated - (1 - factor) * clock_w + fsum(bridge_delta) + controller_delta + slowed_tree_w)
    assert installed_idle_board_watts(hw, {"exclude_terms": ["static_power"], "clock_distribution": "charged"}) == pytest.approx(
        clock_w)


def test_serving_copy_clock_joules_use_the_population_denominator():
    from vlsr.serving_demand import report_demand_denominators

    row = {"source_clock_j_per_request": 8.0, "target_clock_j_per_request": 6.0, "energy_j_per_request": 20.0}
    point = {"transfers": [row], "stages": [], "results": {}, "schedule": {
        "policy": "pipeline", "request_distribution": {"mean_requests_per_batch": 2.0}, "throughput_interval_s": None,
        "expected_request_latency_s": None,
    }}
    report_demand_denominators(point, {}, None)
    for side, joules in (("source", 8.0), ("target", 6.0)):
        assert row[f"{side}_clock_j_per_batch"] == joules
        assert row[f"{side}_clock_j_per_request"] == row[f"{side}_clock_j_per_arrival"] == joules / 2
    assert row["energy_j_per_request"] == 10.0


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("hotspot_default")
def test_serving_copy_power_paces_adapter_visits_in_both_schedulers(design, tiny):
    def standby_watts(stage):
        terms = stage["constraints"]["energy_j_per_rank"]
        assert terms["clock:mxu"] > 0
        return fsum(j for term, j in terms.items() if term.partition(":")[0] in ("static", "clock")) / (
            stage["seconds_per_call"])

    def check_transfer_energy(point, transfer):
        for stage, side in zip(point["stages"], ("source", "target"), strict=True):
            terms = stage["constraints"]["energy_j_per_rank"]
            clock_w = fsum(j for term, j in terms.items() if term.startswith("clock:")) / stage["seconds_per_call"]
            rank_count = stage["active_ranks"]
            assert rank_count == 1
            wire_hold = transfer.get(f"{side}_wire_block_s_per_request",
                                     0.0 if transfer["overlap"] else transfer["link_seconds_per_request"])
            expected = clock_w * rank_count * (transfer[f"{side}_copy_s_per_request"] + wire_hold)
            assert transfer[f"{side}_clock_j_per_request"] == pytest.approx(expected, rel=1e-10, abs=0)
            board_w = fsum(j for term, j in terms.items() if term.startswith("static")
                           and not term.startswith("static:serving_adapter:")) / stage["seconds_per_call"]
            assert transfer[f"{side}_board_standby_j_per_request"] == pytest.approx(
                board_w * rank_count * (transfer[f"{side}_copy_s_per_request"] + wire_hold), rel=1e-10, abs=0)
        assert transfer["energy_j_per_request"] == pytest.approx(fsum(
            transfer[term] for term in ("link_energy_j_per_request", "source_copy_j_per_request",
                                       "target_copy_j_per_request", "source_clock_j_per_request",
                                       "target_clock_j_per_request", "source_board_standby_j_per_request",
                                       "target_board_standby_j_per_request")), rel=1e-10, abs=0)

    graph = serving_graph(tiny)
    for pool in graph["pools"].values():
        pool["hardware"]["floorplan"]["routes"] = [
            {"host": "logic", "from": "serving/bridge", "to": "array/0", "via_mm": [[x, 8] for x in
                                                                                 (12, 2, 12, 2, 12, 2, 12)]}
        ]
    simulate_population(graph, prompt=32, duration=0.006, rate=50)
    nominal, _ = design(graph)
    transfer, = nominal["transfers"]
    check_transfer_energy(nominal, transfer)
    for stage, side in zip(nominal["stages"], ("source", "target")):
        idle = standby_watts(stage)
        nominal_copy_w = idle + transfer[f"{side}_copy_j_per_request"] / transfer[f"{side}_copy_s_per_request"]
        stage_w = stage["energy_j_per_call"] / stage["seconds_per_call"]
        assert nominal_copy_w > stage_w
        graph["pools"][stage["pool"]]["hardware"]["power_limit_w"] = (nominal_copy_w + stage_w) / 2
    capped, console = design(graph)
    paced, = capped["transfers"]
    check_transfer_energy(capped, paced)
    assert "W/chip limit" in console
    assert any(phase["added_s_per_call"] > 0 for phase in paced["power_pacing"])
    for stage, side in zip(capped["stages"], ("source", "target")):
        idle = standby_watts(stage)
        cap = graph["pools"][stage["pool"]]["hardware"]["power_limit_w"]
        assert paced[f"{side}_copy_s_per_request"] > transfer[f"{side}_copy_s_per_request"]
        assert paced[f"{side}_copy_j_per_request"] == transfer[f"{side}_copy_j_per_request"]
        assert paced[f"{side}_clock_j_per_request"] > transfer[f"{side}_clock_j_per_request"]
        assert idle + paced[f"{side}_copy_j_per_request"] / paced[f"{side}_copy_s_per_request"] <= cap + 1e-12
    assert check_published_simulation(capped)["best"]["ttft"]["p50_s"] > (
        check_published_simulation(nominal)["best"]["ttft"]["p50_s"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("hotspot_default")
def test_static_power_exclusion_reaches_placed_adapters_in_both_schedulers(design, tiny):
    graph = serving_graph(tiny)
    clock_pj_per_cycle = 120
    for pool in graph["pools"].values():
        pool["hardware"]["power_limit_w"] = None
        pool["asserted"] = {"compute.mxu.clock_pj_per_cycle": {
            "value": clock_pj_per_cycle, "source": "Hypothetical clock load per installed matrix bank.",
            "scope": "mxu",
        }}
    graph["options"] = {"exclude_terms": ["static_power"]}
    simulate_population(graph, prompt=16, duration=0.006, rate=50)
    point, console = design(graph)
    assert "placed_adapter_idle" not in point and "placed adapter idle" not in console
    for stage in point["stages"]:
        terms = stage["constraints"]["energy_j_per_rank"]
        assert all(not energy for term, energy in terms.items() if term.startswith("static"))
        assert terms["clock:mxu"] > 0
    best = check_published_simulation(point)["best"]
    assert best["completed_requests"] == 1
    # The clocks still run while a pool is waiting for work.
    idle_clock_j = []
    for name, pool in point["hardware"]["pools"].items():
        fabric = pool["fabric"]
        ranks = fabric["packages"] * fabric["ranks_per_package"]
        logic = fabric["logic"]
        matrix = logic["matrix"]
        mxu_w = clock_pj_per_cycle * 1e-12 * matrix["clock_ghz"] * 1e9 * matrix["banks_per_rank"]
        assert logic["powered_idle_w"]["mxu"] == pytest.approx(mxu_w)
        other_w = fsum(watts for unit, watts in logic["powered_idle_w"].items() if unit != "mxu")
        idle_s = pool["replicas"] * best["measurement_s"] - best["resource_busy_seconds"][f"pool:{name}"]
        idle_clock_j.append(ranks * idle_s * (mxu_w + other_w))
    assert best["idle_energy_j"] == pytest.approx(fsum(idle_clock_j), rel=1e-10, abs=0)
    transfer, = point["transfers"]
    assert transfer["source_adapter_j_per_request"] > 0


def test_floorplan_export_diagnoses_graph_and_points_to_pool_inspection(design, tiny, tmp_path):
    graph = serving_graph(tiny)
    point, _ = design(graph, args=("--inspect",))
    assert set(point["pools"]) == {"a", "b"}
    path = tmp_path / "floorplan.yaml"
    _, console = design(graph, args=("--write-floorplan", str(path)), rc=2)
    assert "require a standalone design CONFIG with hardware" in console
    assert "design GRAPH --inspect" in console
    assert not path.exists()


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
@pytest.mark.parametrize(("lanes", "waves"), [
    ((20, 16), ((56, 41),)),
    ((16, 20), ((8, 8), (8, 8), (8, 8), (1,))),
])
@pytest.mark.usefixtures("characterized_test_fabric")
def test_native_mixed_wave_reconciles_useful_dq_and_boundary_beats(design, tmp_path, monkeypatch, lanes, waves):
    from vlsr.mappers.accelforge import AccelForgeMapper

    raw = hardware()
    raw["logic"]["matrix_rows"] = 16
    raw["clock_domains"] = {"mode": "shared"}
    plan, blocks = split_sources(raw)
    blocks["array/1"].update(x_mm=23, pins={"bus": [0, 2]})
    controller_allocations(plan, [(count, 1) for count in lanes])
    m, n, k = 1, sum(map(sum, waves)), 16
    a = Tensor("input", "activation", m * k * 2, "bf16")
    b = Tensor("weights", "weight", k * n * 2, "bf16")
    z = Tensor("output", "activation", m * n * 4, "fp32")
    source = tmp_path / "op.json"
    save_workload(Workload("panel", "decode", 1, 1, 1, [
        Op("projection", "matmul", "decode", 2 * m * n * k, "bf16",
           (Access(a, read_bytes=a.bytes), Access(b, read_bytes=b.bytes), Access(z, write_bytes=z.bytes)),
           m=m, n=n, k=k),
    ]), source)
    # Select the known panel width so this test can independently count wave
    # bytes and beats even when a different clock favors a different layout.
    native_candidates = AccelForgeMapper.plan_candidates

    def fixed_panel(self, *args, **kwargs):
        candidates, reason = native_candidates(self, *args, **kwargs)
        return [candidate for candidate in candidates if candidate.plan.tile["n"] == waves[0][0]], reason

    monkeypatch.setattr(AccelForgeMapper, "plan_candidates", fixed_panel)
    point, _ = design({"hardware": raw, "workload": {"model": source.name}}, args=("--detail",))
    row = op(point, "projection")
    boundary, = row["memory_completion"]["mapped_wave_boundaries"]
    assert boundary["waves"] == len(waves), row["tile_plans"]
    inputs = {item["bank_slot"]: item for item in boundary["first_wave_reads"] if item["role"] == "B"}
    outputs = {item["bank_slot"]: item for item in boundary["last_wave_writes"] if item["role"] == "Z"}
    assert set(inputs) == set(range(len(waves[0])))
    assert set(outputs) == set(range(len(waves[-1])))
    wires = {wire["bank_slot"]: wire for wire in point["hardware"]["floorplan"]["routes"]
             if wire["family"] == "controller" and wire["pseudochannel_slots"][0] == 0}
    clock = point["hardware"]["floorplan"]["bus"]["clock_ghz"] * 1e9
    rate_per_lane = clock / 8
    dq, useful, dynamic = 0, 0, 0.0
    wave_s = []
    for wave in waves:
        busy = []
        for slot, columns in enumerate(wave):
            counts = (32, 32 * columns, 4 * columns)
            useful += sum(counts)
            bursts = sum(ceil(size / 32) for size in counts)
            dq += 32 * bursts
            wire_bytes = sum(counts) + 8 * bursts
            rate = lanes[slot] * rate_per_lane
            flight = wires[slot]["latency_ns"] * 1e-9
            dynamic += wire_bytes * 8e-12 * wires[slot]["energy_pj_per_bit"]
            busy.append(wire_bytes / rate + flight)
        wave_s.append(max(busy))
    for slot in inputs:
        rate = lanes[slot] * rate_per_lane
        flight = wires[slot]["latency_ns"] * 1e-9
        boundaries = [(inputs[slot], "return", 32 * waves[0][slot])]
        if slot in outputs:
            boundaries.append((outputs[slot], "write", 4 * waves[-1][slot]))
        for item, verb, size in boundaries:
            flight_event, data = [stage for stage in item["stages"] if stage["component"].startswith(
                f"{verb} logic_controller_to_bank")]
            first = min(32, size) / rate
            capture = max(first, ceil(first * clock) / clock - flight)
            assert data["first_beat_s"] == pytest.approx(flight_event["first_beat_s"] + capture)
            assert data["last_beat_s"] == pytest.approx(
                max(flight_event["last_beat_s"] + capture, flight_event["first_beat_s"] + size / rate))
    assert row["bytes_by_level"]["hbm"] == useful
    assert row["energy_by_component"]["link:logic_controller_to_bank"] == pytest.approx(dynamic, rel=1e-10, abs=0)
    assert row["terms_s"]["link:logic_controller_to_bank"] == pytest.approx(sum(wave_s))
    assert point["constraints"]["dram_timing"]["hbm"]["wire_bytes"] == dq


def test_fully_connected_collective_reconciles_heterogeneous_edges(design, tmp_path):
    raw = local_hardware()
    raw["system"] = {"packages": 3, "chips_per_package": 1, "between": network("fully_connected", 2)}
    blocks = hardware_blocks(raw)
    blocks["collective/between/0"] = port("east")
    blocks["collective/between/1"] = port("west")
    raw["floorplan"]["routes"] = [
        {"host": "logic", "from": "collective/between/1", "to": "array/0", "lanes": 10}
    ]
    table = tmp_path / "collective.json"
    chunk = 3200
    save_workload(Workload("exchange", "decode", 1, 1, 1, [
        Op("exchange", "collective", "decode", 0, "bf16", collective="all_reduce", collective_bytes=3 * chunk)
    ], {"parallelism": {"tp": 3}}), table)
    point, _ = design({"hardware": raw, "workload": {"model": table.name}}, args=("--detail",))
    network_ = point["hardware"]["networks"]["between"]
    assert not network_["equivalent_edges"]
    edges = network_["directed_edges"]
    assert len(edges) == 6
    paths = op(point, "exchange")["collective_by_link"]
    exchange = paths["between"]
    slow_port = next(row for row in point["hardware"]["floorplan"]["routes"] if row["from"] == "collective/between/1")
    shared_time = 2 * chunk / slow_port["bandwidth_bytes_per_s"] + slow_port["latency_ns"] * 1e-9
    isolated_time = max(edge["latency_ns"] * 1e-9 + chunk / edge["effective_bytes_per_s"] for edge in edges)
    assert shared_time > isolated_time
    assert exchange["seconds"] == pytest.approx(2 * shared_time)
    assert exchange["wire_bytes"] == 4 * chunk
    assert exchange["energy_j"] == pytest.approx(2 * chunk / 3 * 8e-12 * sum(edge["energy_pj_per_bit"] for edge in edges))


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("hotspot_default")
def test_simulation_bypasses_coincident_adapter(design, tiny):
    graph = serving_graph(tiny)
    blocks = hardware_blocks(graph["pools"]["a"]["hardware"])
    blocks["array/0"].update(x_mm=6, pins={"bus": [0, 2], "network": [8, 4]})
    blocks["sram/local/0/0"].update(x_mm=1, pins={"bus": [5, 3]})
    blocks["serving/bridge"]["pins"] = {"bus": [0, 1]}
    simulate_population(graph, prompt=16, duration=0.015, rate=200)
    point, _ = design(graph)
    transfer, = point["transfers"]
    assert transfer["source_adapter"]["route_length_mm"] == 0
    assert transfer["source_adapter_j_per_request"] == 0
    assert check_published_simulation(point)["best"]["slo_attainment"] == 1


def test_lr4_endpoint_gaps_are_disclosed_in_assessments():
    from vlsr.run import load_hw

    hw = load_hw({"extends": "fabric_hbm", "system": {"between": {
        "attachment": "scaleup_optical_40g_lr4", "endpoint_characterization": None}}})
    gaps = hw.meta["unpublished_inputs"]
    for field in ("energy_pj_per_bit", "leakage_w_per_lane"):
        assert gaps[f"links.fabric_between.{field}"]["classification"] == "not published by the vendor"
    for field in ("actual_endpoint_latency_ns", "mac_client_dma_and_intake", "mac_client_framing_and_tail_completion"):
        assert gaps[f"links.fabric_between.{field}"]["classification"] == "not specified by the standard"
