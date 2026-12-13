"""Public-command regressions for placement geometry, transport and accounting."""

import json
from math import ceil
from pathlib import Path
from random import Random

import pytest
import yaml

from noblewoods.cli import main
from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.run import save_workload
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
    assert answer["results"]["feasible"] is None
    assert answer["results"]["nominal_tokens_per_s"] > 0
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
    for result in (wide, narrow):
        row = op(result, "L0.input_norm")
        assert row["terms_s"][name] == pytest.approx((48 + 3 * 8) / (4096 * 48.75e6))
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
    assert base["hardware"]["floorplan"]["bus"] == {"layers": ["M8"], "track_share": 0.5, "clock_ghz": 0.39}
    plan["bus"] = {"layers": ["M7", "M8"], "track_share": 0.2, "clock_ghz": 0.78}
    fast, console = design(case, args=("--detail",))
    assert "Controller bus M7, M8 | 20% track share | 0.78 GHz" in console
    floorplan = fast["hardware"]["floorplan"]
    assert floorplan["bus"] == plan["bus"]
    route, = [row for row in floorplan["routes"] if row["family"] == "controller"]
    phy_edges = [limit for limit in floorplan["track_limits"] if limit["limit"] == "edge access phy/hbm/0 east"]
    assert {limit["layer"] for limit in phy_edges} == {"M7", "M8"}
    # The 12 mm PHY edge permits 3,000 lanes per plane. The 8 mm array edge permits 2,000.
    for limit in phy_edges:
        assert limit["capacity"] == pytest.approx(12 * 0.2)
        assert limit["used"] == pytest.approx(8 * 0.2)
    assert route["lane_count"] == 4000
    assert route["bandwidth_bytes_per_s"] == pytest.approx(4000 * 0.78e9 / 8)
    assert route["binding"] == "edge access array/0 west"
    for lane_group in route["planes"]:
        crossing = lane_group["clock_crossing"]
        assert crossing["latency_ns"] == pytest.approx(2 / 0.39 + 2 / 0.78)
        assert crossing["registers_per_lane"] == 4
        assert crossing["installed_registers_per_lane"] == 8
        assert min(crossing[key] for key in ("idle_w_per_lane", "fixed_pj_per_bit", "area_um2_per_lane")) > 0
        assert lane_group["latency_ns"] > crossing["latency_ns"]
    kernel = op(fast, "L0.input_norm")
    assert kernel["terms_s"]["link:logic_controller_to_bank"] == pytest.approx((48 + 3 * 8) / (4000 * 0.78e9 / 8))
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


def network(topology, links, medium="scaleup_board"):
    return dict(attachment=medium, host="logic", lanes=8, lane_gbps=8,
                links_per_chip=links, topology=topology)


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
    assert after[vertical]["effective_bytes_per_s"] == 48.75e6
    assert after[vertical]["seconds"] > before[vertical]["seconds"]
    rows = narrow["hardware"]["networks"]["between"]["directed_edges"]
    edge = next(row for row in rows if (row["from_rank"], row["to_rank"]) == (0, 4))
    endpoints = {row["from"]: row for row in narrow["hardware"]["floorplan"]["routes"]
                 if row["family"] == "collective endpoint"}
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
        assert rate == 48.75e6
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
    assert actual["simulation"]["nominal_best"]["nominal_slo_attainment"] == 1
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


@pytest.mark.usefixtures("hotspot_default")
def test_simulated_adapter_watts_extend_into_idle_time(design, tiny):
    from noblewoods.design import _hardware, _load_design_hardware
    from noblewoods.serving_transport import installed_idle_board_watts

    graph = serving_graph(tiny)
    simulate_population(graph, prompt=16, duration=0.006, rate=50)
    short, _ = design(graph)
    graph["schedule"]["simulation"]["duration_s"] = 0.017
    long, _ = design(graph)
    a, b = (result["simulation"]["nominal_candidates"][0] for result in (short, long))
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
    assert b["nominal_energy_j"] - a["nominal_energy_j"] == pytest.approx(total_idle * (b["measurement_s"] - a["measurement_s"]))


@pytest.mark.usefixtures("hotspot_default")
def test_serving_copy_power_paces_adapter_visits_in_both_schedulers(design, tiny):
    graph = serving_graph(tiny)
    for pool in graph["pools"].values():
        pool["hardware"]["floorplan"]["routes"] = [
            {"host": "logic", "from": "serving/bridge", "to": "array/0", "via_mm": [[x, 8] for x in
                                                                                 (12, 2, 12, 2, 12, 2, 12)]}
        ]
    simulate_population(graph, prompt=32, duration=0.006, rate=50)
    nominal, _ = design(graph)
    transfer, = nominal["transfers"]
    for stage, side in zip(nominal["stages"], ("source", "target")):
        idle = sum(j for term, j in stage["constraints"]["energy_j_per_rank"].items()
                   if term.startswith("static")) / stage["seconds_per_call"]
        nominal_copy_w = idle + transfer[f"{side}_copy_j_per_request"] / transfer[f"{side}_copy_s_per_request"]
        stage_w = stage["energy_j_per_call"] / stage["seconds_per_call"]
        assert nominal_copy_w > stage_w
        graph["pools"][stage["pool"]]["hardware"]["power_limit_w"] = (nominal_copy_w + stage_w) / 2
    capped, console = design(graph)
    paced, = capped["transfers"]
    assert "W/chip limit" in console
    assert any(phase["added_s_per_call"] > 0 for phase in paced["power_pacing"])
    for stage, side in zip(capped["stages"], ("source", "target")):
        idle = sum(j for term, j in stage["constraints"]["energy_j_per_rank"].items()
                   if term.startswith("static")) / stage["seconds_per_call"]
        cap = graph["pools"][stage["pool"]]["hardware"]["power_limit_w"]
        assert paced[f"{side}_copy_s_per_request"] > transfer[f"{side}_copy_s_per_request"]
        assert paced[f"{side}_copy_j_per_request"] == transfer[f"{side}_copy_j_per_request"]
        assert idle + paced[f"{side}_copy_j_per_request"] / paced[f"{side}_copy_s_per_request"] <= cap + 1e-12
    assert capped["simulation"]["nominal_best"]["ttft"]["p50_s"] > nominal["simulation"]["nominal_best"]["ttft"]["p50_s"]


@pytest.mark.usefixtures("hotspot_default")
def test_static_power_exclusion_reaches_placed_adapters_in_both_schedulers(design, tiny):
    graph = serving_graph(tiny)
    for pool in graph["pools"].values():
        pool["hardware"]["power_limit_w"] = None
    graph["options"] = {"exclude_terms": ["static_power"]}
    simulate_population(graph, prompt=16, duration=0.006, rate=50)
    point, console = design(graph)
    assert "placed_adapter_idle" not in point and "placed adapter idle" not in console
    for stage in point["stages"]:
        assert all(not energy for term, energy in stage["constraints"]["energy_j_per_rank"].items()
                   if term.startswith("static"))
    assert point["simulation"]["nominal_best"]["completed_requests"] == 1
    assert point["simulation"]["nominal_best"]["idle_energy_j"] == 0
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


@pytest.mark.parametrize(("lanes", "waves"), [
    ((20, 16), ((64, 33),)),
    ((16, 20), ((32, 32), (32, 32), (32, 32), (1,))),
])
def test_native_mixed_wave_reconciles_useful_dq_and_boundary_beats(design, tmp_path, lanes, waves):
    raw = hardware()
    raw["clock_domains"] = {"mode": "shared"}
    plan, blocks = split_sources(raw)
    blocks["array/1"].update(x_mm=23, pins={"bus": [0, 2]})
    controller_allocations(plan, [(count, 1) for count in lanes])
    m, n, k = 1, sum(map(sum, waves)), 15
    a, b, z = (Tensor(name, kind, words * 2, "bf16") for name, kind, words in (
        ("input", "activation", m * k), ("weights", "weight", k * n), ("output", "activation", m * n)))
    source = tmp_path / "op.json"
    save_workload(Workload("panel", "decode", 1, 1, 1, [
        Op("projection", "matmul", "decode", 2 * m * n * k, "bf16",
           (Access(a, read_bytes=a.bytes), Access(b, read_bytes=b.bytes), Access(z, write_bytes=z.bytes)),
           m=m, n=n, k=k),
    ]), source)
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
    dq, useful, dynamic = 0, 0, 0.0
    wave_s = []
    for wave in waves:
        busy = []
        for slot, columns in enumerate(wave):
            counts = (30, 30 * columns, 2 * columns)
            useful += sum(counts)
            bursts = sum(ceil(size / 32) for size in counts)
            dq += 32 * bursts
            wire_bytes = sum(counts) + 8 * bursts
            rate = lanes[slot] * 48.75e6
            flight = wires[slot]["latency_ns"] * 1e-9
            dynamic += wire_bytes * 8e-12 * wires[slot]["energy_pj_per_bit"]
            busy.append(wire_bytes / rate + flight)
        wave_s.append(max(busy))
    for slot in inputs:
        rate = lanes[slot] * 48.75e6
        flight = wires[slot]["latency_ns"] * 1e-9
        boundaries = [(inputs[slot], "return", 30 * waves[0][slot])]
        if slot in outputs:
            boundaries.append((outputs[slot], "write", 2 * waves[-1][slot]))
        for item, verb, size in boundaries:
            flight_event, data = [stage for stage in item["stages"] if stage["component"].startswith(
                f"{verb} logic_controller_to_bank")]
            first = min(32, size) / rate
            clock = 0.39e9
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
    assert point["simulation"]["nominal_best"]["nominal_slo_attainment"] == 1
