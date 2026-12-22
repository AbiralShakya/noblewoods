"""Deterministic routing, congestion and conservation at package-network boundaries."""

import dataclasses
import json
from pathlib import Path

import pytest

from model_fixtures import COMPACT_DECODER, compact_expert_decode, full_workload
from vlsr.clock_domains import bridge_component
from vlsr.backends import hotspot
from vlsr.backends.builtin import HotSpotThermal
from vlsr.cli import main
from vlsr.design import evaluate_config, inspect_config
from vlsr.evaluate import evaluate
from vlsr.ir import Op
from vlsr.network_collectives import NetworkCollectives, Routes, register
from vlsr.network_levels import NetworkLevel, Switch, validate_levels
from vlsr.spec import LinkModel, SystemSpec, hardware_from_dict, load_yaml

from test_evaluate_helpers import toy_hw, wl_of


@pytest.fixture
def design_case(tmp_path):
    source = Path("examples/design/package_network.yaml").resolve()
    config = load_yaml(source)
    config["hardware"] = load_yaml(source.parent / config["hardware"])
    table = json.loads((source.parent / config["workload"]["model"]).read_text())
    table_path = tmp_path / "operation-table.json"
    config["workload"]["model"] = str(table_path)

    def run(*, inspect=False):
        table_path.write_text(json.dumps(table))
        return inspect_config(config) if inspect else evaluate_config(config, detail=True)

    return config, table, run


def network(top, *, policy="hierarchical", order=()):
    levels = (
        NetworkLevel("board", "ring", 2, 1, (2,), 1, "board"),
        NetworkLevel("rack", "ring", 2, 2, (2,), 1, "rack"),
        top,
    )
    links = {
        name: LinkModel(name, "offchip", pj, lanes=8, lane_rate_gbps=rate, wires_per_bit=1,
                        latency_ns=ns, activity=0.5)
        for name, rate, ns, pj in (("board", 64, 20, 1), ("rack", 32, 80, 2), ("pod", 16, 300, 3),
                                  ("cable", 16, 100, 4))
    }
    system = SystemSpec(chips=8, collective_hierarchy={"levels": levels, "rank_order": order,
                                                        "policy": {"all_reduce": policy}})
    register()
    return dataclasses.replace(toy_hw(), system=system, links=links,
                               meta={**toy_hw().meta, "backends": {"collective": "package_network"}})


def ring():
    return NetworkLevel("pod", "ring", 2, 4, (2,), 1, "pod")


def reduce():
    return Op("reduce", "collective", "decode", 0, "bf16", collective="all_reduce", collective_bytes=1024)


def test_three_level_evaluator_reconciles_times_hop_bytes_and_energy():
    hw = network(ring())
    report = evaluate(hw, wl_of([reduce()], parallelism={"tp": 8}), link_die_fraction=0.0)
    costs = report.ops[0].collective_by_link
    # RS messages are 512, 256 and 128 B on the three levels; AG reverses this sequence.
    assert [costs[name]["seconds"] * 1e9 for name in ("board", "rack", "pod")] == pytest.approx([56, 176, 616])
    assert report.step_time_s == pytest.approx(848e-9)
    assert [costs[name]["wire_bytes"] * 8 for name in ("board", "rack", "pod")] == [8192, 4096, 2048]
    assert report.energy_by_component["interconnect"] == pytest.approx((1024 + 512 * 2 + 256 * 3) * 8e-12)


def test_package_network_example_cli_and_json_agree(tmp_path, capsys):
    out = tmp_path / "network.json"
    main(["design", "examples/design/package_network.yaml", "--detail", "--json-out", str(out)])
    data = json.loads(out.read_text())
    console = capsys.readouterr().out
    assert data["results"]["feasible"]
    assert data["results"]["step_time_s"] >= data["constraints"]["physical_floor"]["seconds"]
    assert "conditional channel and endpoint budgets" in console
    assert "ports/chip" in console
    assert data["hardware"]["chips_per_package"] == data["hardware"]["ranks_per_package"]
    for level in data["hardware"]["network_levels"].values():
        assert level["links_per_chip"] == level["ports"]
    schedule = data["constraints"]["collective_schedules"]["reduce"]
    assert schedule["selected_policy"] == "hierarchical"
    assert f"all_reduce {schedule['selected_policy']} ×1" in console
    for name, path in data["constraints"]["collective_path_per_rank"].items():
        assert f"{name} per active rank  {path['wire_bytes']:g} hop B" in console
    assert "Compute packages and memory only" in console


def test_deprecated_chip_inputs_preserve_the_compiled_network(capsys):
    config = load_yaml(Path("examples/systems/package_network_hardware.yaml"))
    expected = hardware_from_dict(config)
    system = config["system"]
    system["ranks_per_package"] = system.pop("chips_per_package")
    first = system["network_levels"][0]
    first["links_per_rank"] = first.pop("links_per_chip")

    actual = hardware_from_dict(config)
    assert actual.system == expected.system
    assert actual.links == expected.links
    assert capsys.readouterr().err.splitlines() == [
        "Deprecation: hardware.system.ranks_per_package; use hardware.system.chips_per_package.",
        "Deprecation: hardware.system.network_levels[0].links_per_rank; "
        "use hardware.system.network_levels[0].links_per_chip.",
    ]
    assert "ranks_per_package" in system and "links_per_rank" in first
    first["links_per_chip"] = first["links_per_rank"]
    with pytest.raises(ValueError, match=r"network_levels\[0\].links_per_chip: specify only links_per_chip"):
        hardware_from_dict(config)


def test_declared_and_characterized_hosts_compile_the_same_network():
    config = load_yaml(Path("examples/systems/package_network_hardware.yaml"))
    fabric_hw = hardware_from_dict(config)
    declared = {"name": "stated", "compute": [dataclasses.asdict(unit) for unit in toy_hw().compute],
                "package": {"area_mm2": 100}, "memory": [dataclasses.asdict(fabric_hw.memory[0])],
                "system": {**config["system"], "network_host": {
                    "name": "compute", "available_edge_mm_per_side": 7, "source": "synthetic reserved edge"}}}
    stated_hw = hardware_from_dict(declared)
    physical = NetworkCollectives().link_costs(reduce(), 1024, 8, fabric_hw, 8)
    supplied = NetworkCollectives().link_costs(reduce(), 1024, 8, stated_hw, 8)
    assert supplied == physical
    assert stated_hw.system.collective_hierarchy == fabric_hw.system.collective_hierarchy


def test_uplink_reach_and_joint_package_edge_are_checked():
    config = load_yaml(Path("examples/systems/package_network_hardware.yaml"))
    system = config["system"]
    system["network_levels"][2]["fat_tree"]["length_mm"] = 101
    with pytest.raises(ValueError, match=r"cabinet.fat_tree.length_mm: 101 mm exceeds"):
        hardware_from_dict(config)
    system["network_levels"][2]["fat_tree"]["length_mm"] = 100
    system["network_attachments"]["copper"]["line_gbps_per_mm"] = 1
    with pytest.raises(ValueError, match="links_per_chip.*contiguous edge"):
        hardware_from_dict(config)


def test_shared_outer_uplinks_pay_for_all_concurrent_stripes():
    switch = Switch(8, 1024, 30, 1, 0.5, 8192, "synthetic switch fixture")
    top = NetworkLevel("pod", "fat_tree", 2, 4, (2,), 1, "pod", switch, 1, 1, "cable")
    op = Op("shuffle", "collective", "decode", 0, "bf16", collective="all_to_all", collective_bytes=1024)
    backend = NetworkCollectives()
    costs = {cost.name: cost for cost in backend.link_costs(op, 1024, 8, network(top), 8)}
    # Each board sends 4 * 4 * 128 B across its cut. There are two hops on the uplinks per transfer.
    assert costs["cable"].wire_bytes * 8 == 2 * 2 * 2048
    assert costs["cable"].peak_wire_bytes >= 4 * 128
    assert costs["cable"].seconds >= 2 * 2048 / 16e9
    assert backend.last_schedule["links"]["cable"]["busiest_resource_seconds_per_collective"] >= 2048 / 16e9
    faster = dataclasses.replace(top, uplinks=2)
    improved = {cost.name: cost for cost in backend.__class__().link_costs(op, 1024, 8, network(faster), 8)}
    assert improved["cable"].seconds < costs["cable"].seconds
    assert improved["cable"].wire_bytes == costs["cable"].wire_bytes


def test_point_to_point_uses_actual_coordinates_and_wrap():
    op = Op("send", "collective", "decode", 0, "bf16", collective="p2p", collective_bytes=128)
    backend = NetworkCollectives()
    hw = network(ring())
    local = backend.link_costs(op, 128, 2, hw, 8, info={"participants": [[0, 1]]})
    remote = backend.link_costs(op, 128, 2, hw, 8, info={"participants": [[0, 7]]})
    assert {cost.name for cost in local} == {"board"}
    assert {cost.name for cost in remote} == {"board", "rack", "pod"}
    assert sum(cost.wire_bytes for cost in remote) * 8 == 3 * 128
    with pytest.raises(ValueError, match="workload.collectives.send.participants"):
        backend.link_costs(op, 128, 2, hw, 8)


def test_auto_uses_hierarchy_for_full_group_and_flat_for_irregular_group():
    backend = NetworkCollectives()
    hw = network(ring(), policy="auto")
    costs = backend.link_costs(reduce(), 1024, 8, hw, 8)
    assert backend.last_policy == "hierarchical"
    assert sum(cost.seconds for cost in costs) == pytest.approx(848e-9)
    assert backend.last_schedule["nominal_candidate_seconds"]["flat"] > 848e-9
    backend.link_costs(reduce(), 1024, 2, hw, 8, info={"participants": [[0, 4]]})
    assert backend.last_policy == "flat"
    assert "hierarchical" in backend.last_schedule["ineligible"]


def test_nonuniform_all_to_all_loads_only_declared_paths():
    backend = NetworkCollectives()
    hw = network(ring())
    op = Op("shuffle", "collective", "decode", 0, "bf16", collective="all_to_all", collective_bytes=9)
    info = {"participants": [[0, 4]], "traffic_bytes": [[3, 6], [0, 9]]}
    cost, = backend.link_costs(op, 9, 2, hw, 8, info=info)
    assert cost.name == "pod"
    assert cost.wire_bytes * 8 == 6
    assert cost.peak_wire_bytes == 6
    with pytest.raises(ValueError, match="traffic_bytes.*each source row"):
        backend.link_costs(op, 9, 2, hw, 8, info={**info, "traffic_bytes": [[0, 6], [0, 9]]})


def test_direct_links_preserve_wrap_connectivity_and_renaming():
    link = network(ring()).links["pod"]
    torus = NetworkLevel("square", "torus2d", 8, 1, (4, 2), 3, "pod")
    mesh = dataclasses.replace(torus, topology="mesh2d")
    routes = Routes([torus], {"pod": link})
    _, source, peer, hops = next(routes.path(0, 7))
    assert (source, peer) == (0, 7)
    assert [edge for _, edge in hops] == [(0, 3), (3, 7)]
    against = Routes([mesh], {"pod": link})
    _, _, _, hops = next(against.path(0, 7))
    assert [edge for _, edge in hops] == [(0, 1), (1, 2), (2, 3), (3, 7)]
    before = NetworkCollectives().link_costs(reduce(), 1024, 8, network(ring()), 8)
    after = NetworkCollectives().link_costs(reduce(), 1024, 8, network(dataclasses.replace(ring(), name="upper")), 8)
    assert before == after


def test_schema_refuses_switch_radix_used_by_rank_stripes():
    first = {"name": "board", "group_size": 4, "topology": "ring", "attachment": "board_trace",
             "host": "compute", "lanes": 1, "lane_gbps": 2, "links_per_chip": 2, "length_mm": 20}
    second = {**first, "name": "rack", "group_size": 2, "topology": "fat_tree", "links_per_chip": 1,
              "switch": {"radix": 4, "forwarding_gbps": 20, "latency_ns": 1, "energy_pj_per_bit": 2,
                         "idle_w": 0, "buffer_bytes": 4096, "source": "synthetic test"},
              "fat_tree": {"leaf_group_size": 1, "uplinks_per_leaf": 1, "length_mm": 30}}
    system = {"packages": 8, "chips_per_package": 1, "network_levels": [first, second]}
    with pytest.raises(ValueError, match=r"network_levels\[1\].switch.radix: requires 5 ports"):
        validate_levels(system)
    second["switch"]["radix"] = 5
    assert validate_levels(system)[1].endpoints == 8


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("hotspot_default")
def test_switch_power_is_outside_package_cap(design_case):
    cfg, _, run = design_case
    hw = cfg["hardware"]
    system = hw["system"]
    switch = system["network_levels"][-1]["switch"]
    switch["idle_w"] = 0

    # Even with silent switches, the package must power its installed SRAM,
    # compute and clock-domain crossings, as well as its own port PHYs.
    installed = hardware_from_dict(hw)
    fifo_w = sum(bridge.leakage_w + bridge.idle_clock_w
                 for bridge in installed.meta["_clock_bridges"].values())
    port_w = _local_network_standby(system)
    local_idle_w = sum(installed.meta["compute_powered_idle_w"].values()) + port_w
    leakage = {f"static:{role}:{part.name}": part.leakage_w
               for role, parts in (("compute", installed.compute), ("memory", installed.memory)) for part in parts}
    # The package budget covers this standby floor (the always-clocked mesh,
    # gated FIFO standby, local idle and leakage) and the package's own load,
    # while one external switch amortized over eight ranks would exceed it.
    package_cap_w = 6
    standby_w = local_idle_w + fifo_w + sum(leakage.values())
    switch_idle_w = 100
    ranks = system["packages"] * system["chips_per_package"]
    assert standby_w < package_cap_w < switch_idle_w / ranks
    hw["power_limit_w"] = package_cap_w
    quiet_report = run()
    switch["idle_w"] = switch_idle_w
    busy_report = run()
    quiet, busy = quiet_report["results"], busy_report["results"]
    assert quiet["feasible"] and busy["feasible"]
    assert busy["step_time_s"] == quiet["step_time_s"]
    assert (busy_report["constraints"]["collective_path_per_rank"]
            == quiet_report["constraints"]["collective_path_per_rank"])
    quiet_thermal, busy_thermal = (report["constraints"]["thermal"] for report in (quiet_report, busy_report))
    for thermal in (quiet_thermal, busy_thermal):
        assert thermal["clock_domain"]["factor"] == 1
        hot_leakage = thermal["leakage_w_per_rank"]
        assert hot_leakage.keys() == leakage.keys()
        # Powered idle is clocked logic: its internal part follows the solved temperature.
        ratios = thermal["logic_energy"]["internal_energy_ratio"]
        internal = installed.meta["compute_powered_idle_internal_fraction"]
        idle = installed.meta["compute_powered_idle_w"]
        hot_idle_w = sum(watts * (1 - internal[name] + internal[name] * ratios[name]) for name, watts in idle.items())
        # So is the internal part of each handoff's gated clock power, at its host die temperature.
        bridges = installed.meta["_clock_bridges"]
        assert all(bridge_component(pair) in ratios for pair in bridges)
        hot_fifo_w = sum(bridge.leakage_w + bridge.idle_clock_w * (
            1 - bridge.internal_fraction_idle + bridge.internal_fraction_idle * ratios[bridge_component(pair)])
            for pair, bridge in bridges.items())
        assert hot_fifo_w < fifo_w
        expected_static_w = local_idle_w - sum(idle.values()) + hot_idle_w + hot_fifo_w + sum(hot_leakage.values())
        assert thermal["board_static_w_per_rank"] == pytest.approx(expected_static_w, rel=1e-12, abs=0)
        assert expected_static_w < thermal["board_power_w_per_rank"] < hw["power_limit_w"]
    assert busy_thermal["board_power_w_per_rank"] == pytest.approx(
        quiet_thermal["board_power_w_per_rank"], rel=1e-12, abs=0)
    # The cabinet has two single-child leaves and one shared spine.
    switch_count = 3
    assert (busy["energy_by_component"]["static:package_network"]
            - quiet["energy_by_component"]["static:package_network"]) / busy["step_time_s"] * ranks == pytest.approx(
                switch_count * switch_idle_w)
    switch["power_limit_w"] = 90
    status = run()
    assert not status["results"]["feasible"]
    reasons = status["constraints"]["infeasibility_reasons"]
    assert len(reasons) == 2
    for tier in ("leaf", "spine"):
        assert any(reason.startswith(f"network level cabinet {tier} draws ")
                   and reason.endswith("against its 90 W switch power limit") for reason in reasons)

    # The package's own ports alone exceed this cap at every logic clock.
    # Quiet external switches isolate the local electrical refusal.
    del switch["power_limit_w"]
    switch["idle_w"] = 0
    hw["power_limit_w"] = port_w / 2
    constrained = run()
    assert constrained["results"]["feasible"] is False
    assert constrained["constraints"]["thermal"]["board_limit_exceeded"]
    assert any("static power" in reason and f"{hw['power_limit_w']:g} W board limit" in reason
               for reason in constrained["constraints"]["infeasibility_reasons"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.usefixtures("hotspot_default")
def test_hot_rank_observes_the_die_limit(design_case):
    cfg, table, run = design_case
    cfg["hardware"]["system"]["network_endpoint"]["io_pj_per_bit"] = 10_000
    op = table["ops"][0]
    op["collective"] = "all_to_all"
    table["meta"]["collectives"]["reduce"]["traffic_bytes"] = [[1024] + [0] * 7 for _ in range(8)]
    nominal = run()
    thermal = nominal["constraints"]["thermal"]
    row = thermal["package_network_power"]["network_dynamic_j_by_rank"][0]
    assert row["endpoint"] >= 573.44e-6 - 1e-12
    envelope = thermal["package_network_heat_envelope"]
    assert nominal["results"]["feasible"]
    assert envelope["peak_w_per_rank"] > envelope["average_w_per_rank"]
    assert envelope["margin_c"] < thermal["margin_c"]
    cap = thermal["tj_max_c"][thermal["limiting"]] - (thermal["margin_c"] + envelope["margin_c"]) / 2
    cfg["hardware"]["thermal"] = {"tj_max_c": {"*": cap}, "policy": "reject"}
    result = run()
    assert not result["results"]["feasible"]
    assert "Busiest package-network rank" in " ".join(result["constraints"]["infeasibility_reasons"])


# The fixture footprint gives 64 long-side cells at the 32-cell short-side resolution.
HOTSPOT_PRODUCTION_GRID = (32, 64)


@pytest.fixture
def hotspot_network_case(design_case, monkeypatch):
    cfg, table, run = design_case
    reference = hardware_from_dict(cfg["hardware"])
    system = cfg["hardware"]["system"]
    host = reference.compute[0].name
    system["network_host"] = {"name": host, "available_edge_mm_per_side": 7,
                              "source": "Reserved shoreline for the package network fixture"}
    for level in system["network_levels"]:
        level["host"] = host
    system["network_trace"] = True
    cfg["hardware"] = {
        "name": reference.name, "tech": reference.tech,
        "compute": [dataclasses.asdict(unit) for unit in reference.compute],
        "memory": [dataclasses.asdict(tier) for tier in reference.memory],
        "fusion": dataclasses.asdict(reference.fusion),
        "package": {**dataclasses.asdict(reference.package), "cooler": "air_hotspot_ref_lid50"},
        "thermal": {"model": "hotspot", "tj_max_c": {host: 90}, "policy": "reject"},
        "system": system,
        # The always-clocked mesh and vector-bank power is installed with the logic profile.
        "meta": {"thermal_attribution": {**reference.meta["thermal_attribution"],
                                         "power_keys": {"interconnect": host}},
                 **{key: reference.meta[key] for key in ("compute_powered_idle_w",
                                                         "compute_powered_idle_internal_fraction")}},
    }
    cfg["options"] = {"estimate_range": False}
    installed = hardware_from_dict(cfg["hardware"])
    stack = hotspot.stack_from_hardware(installed, installed.package.cooler)
    assert any(host in region.keys and region.w_m * region.h_m > 0
               for layer in stack.layers if layer.junction and layer.dissipates for region in layer.regions)
    # The host's always-clocked mesh heats it, and the independent compute
    # domains also install a clock bridge on this die.
    assert installed.meta["compute_powered_idle_w"][host] > 0
    logic_idle_w = installed.compute[0].leakage_w + installed.meta["compute_powered_idle_w"][host] + sum(
        bridge.leakage_w + bridge.idle_clock_w for bridge in installed.meta["_clock_bridges"].values()
        if bridge.on_logic_die)

    # Observe the grid actually passed to the executable. Give each witness a
    # fresh response cache so it exercises the solver even in the full suite.
    monkeypatch.setattr(HotSpotThermal, "_responses", {})
    grids = []
    solve = hotspot.run_hotspot

    def record_solve(files, *args, **kwargs):
        config = dict(line.split() for line in files["stack.config"].splitlines()
                      if line.startswith(("-grid_rows ", "-grid_cols ")))
        grids.append((int(config["-grid_rows"]), int(config["-grid_cols"])))
        return solve(files, *args, **kwargs)

    monkeypatch.setattr(hotspot, "run_hotspot", record_solve)
    table["ops"][0]["collective"] = "all_to_all"
    return cfg, table, run, host, grids, logic_idle_w


def _local_network_standby(system):
    return sum(system["network_attachments"][level["attachment"]]["endpoint_idle_w_per_lane"]
               * level["lanes"] * level["links_per_chip"] for level in system["network_levels"])


def _hotspot_network_result(run):
    report = run()
    result = report["results"]
    assert result["feasible"]
    thermal = result["thermal_detail"]
    assert thermal["model"] == "hotspot"
    assert "stack_from_hardware" in thermal["stack_file"]
    assert not thermal["power_off_stack_w"]
    return result, thermal, thermal["package_network_power"], report["constraints"]["collective_schedules"]["reduce"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_package_network_junction_heat_on_production_mesh(hotspot_network_case):
    cfg, table, run, host, grids, logic_idle_w = hotspot_network_case
    hw = cfg["hardware"]
    system = hw["system"]
    endpoint = system["network_endpoint"]
    switch = system["network_levels"][-1]["switch"]
    traffic = [[1024 if src == dst else 0 for dst in range(8)] for src in range(8)]
    # Route one direct packet and one switched packet into rank 0.
    for src in (1, 4):
        traffic[src][src], traffic[src][0] = 0, 1024
    table["meta"]["collectives"]["reduce"]["traffic_bytes"] = traffic

    nominal, nominal_thermal, nominal_power, route = _hotspot_network_result(run)
    io_delta_pj = endpoint["io_pj_per_bit"]
    endpoint["io_pj_per_bit"] += io_delta_pj
    endpoint_heavy, hot_thermal, hot_power, hot_route = _hotspot_network_result(run)
    switch_delta_pj = switch["energy_pj_per_bit"]
    switch["energy_pj_per_bit"] += switch_delta_pj
    switch_heavy, switch_thermal, switch_power, switch_route = _hotspot_network_result(run)

    assert nominal["step_time_s"] == endpoint_heavy["step_time_s"] == switch_heavy["step_time_s"]
    assert route["selected_policy"] == hot_route["selected_policy"] == switch_route["selected_policy"]
    assert route["trace"] == hot_route["trace"] == switch_route["trace"]
    assert {(packet["source"], packet["destination"], packet["payload_bytes"])
            for wave in route["trace"] for packet in wave["packets_per_round"]} == {(1, 0, 1024), (4, 0, 1024)}
    attachment = system["network_attachments"]["copper"]
    payload_bits = 1024 * 8
    # Each link charges half of one wire hop to each end. The switched
    # packet's leaf-to-spine hops have no package endpoints.
    wire_j = (payload_bits * attachment["line_bits"] / attachment["data_bits"]
              * attachment["endpoint_pj_per_line_bit"] * 1e-12 / 2)
    storage_pj = max(hw["memory"][0][key] for key in ("energy_pj_per_bit", "write_energy_pj_per_bit")
                     if hw["memory"][0][key] is not None)
    static_w = logic_idle_w + _local_network_standby(system)
    for io_pj, thermal, power in ((io_delta_pj, nominal_thermal, nominal_power),
                                  (endpoint["io_pj_per_bit"], hot_thermal, hot_power)):
        one_endpoint_j = payload_bits * (io_pj + storage_pj) * 1e-12
        expected = {rank: (count * wire_j, count * one_endpoint_j) for rank, count in ((0, 2), (1, 1), (4, 1))}
        ledger = power["network_dynamic_j_by_rank"]
        assert set(ledger) == set(expected)
        for rank, (wire, work) in expected.items():
            assert ledger[rank] == pytest.approx({"package_wire": wire, "endpoint": work}, rel=1e-12, abs=0)
        fraction = hw["meta"]["thermal_attribution"]["link_die_fraction"]
        hottest_j = 2 * (one_endpoint_j + fraction * wire_j)
        assert thermal["power_on_stack_w"][host] == pytest.approx(static_w + hottest_j / nominal["step_time_s"])

    assert hot_thermal["tj_c"][host] > nominal_thermal["tj_c"][host] > nominal_thermal["ambient_c"]
    assert switch_power["network_dynamic_j_by_rank"] == hot_power["network_dynamic_j_by_rank"]
    assert switch_power["package_cap_worst_rank_w"] == hot_power["package_cap_worst_rank_w"]
    before_switch_w = {(row["level"], row["tier"]): row["power_w"] for row in hot_power["switch_tiers"]}
    after_switch_w = {(row["level"], row["tier"]): row["power_w"] for row in switch_power["switch_tiers"]}
    assert before_switch_w.keys() == after_switch_w.keys() == {("cabinet", "leaf"), ("cabinet", "spine")}
    switch_delta_w = payload_bits * switch_delta_pj * 1e-12 / nominal["step_time_s"]
    assert after_switch_w == pytest.approx({tier: watts + switch_delta_w for tier, watts in before_switch_w.items()})
    assert switch_thermal["power_on_stack_w"] == hot_thermal["power_on_stack_w"]
    assert switch_thermal["tj_c"] == hot_thermal["tj_c"]
    assert grids == [HOTSPOT_PRODUCTION_GRID] * len(nominal_thermal["power_on_stack_w"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_installed_network_standby_on_production_mesh(hotspot_network_case):
    cfg, table, run, host, grids, logic_idle_w = hotspot_network_case
    system = cfg["hardware"]["system"]
    board = system["network_levels"][0]
    switch = system["network_levels"][-1]["switch"]
    active = 2
    installed = system["packages"] * system["chips_per_package"]
    table["meta"]["parallelism"]["tp"] = active
    table["meta"]["collectives"]["reduce"].update(group_size=active, traffic_bytes=[[1024, 0], [0, 1024]])
    # Separate the board PHY leakage from the switch-facing attachments.
    copper = system["network_attachments"]["copper"]
    system["network_attachments"]["board_trace"] = board_trace = dict(copper)
    board["attachment"] = "board_trace"
    local_idle_w = _local_network_standby(system)

    nominal, nominal_thermal, nominal_power, route = _hotspot_network_result(run)
    lane_delta_w = 3 * copper["endpoint_idle_w_per_lane"]
    board_trace["endpoint_idle_w_per_lane"] += lane_delta_w
    local, local_thermal, local_power, local_route = _hotspot_network_result(run)
    switch_delta_w = switch["idle_w"]
    switch["idle_w"] += switch_delta_w
    remote, remote_thermal, remote_power, remote_route = _hotspot_network_result(run)

    assert nominal["step_time_s"] == local["step_time_s"] == remote["step_time_s"]
    assert route == local_route == remote_route
    assert not any(wave["packets_per_round"] for wave in route["trace"])
    for power in (nominal_power, local_power, remote_power):
        assert not power["network_dynamic_j_by_rank"]
    watts_on_host = logic_idle_w + local_idle_w
    assert nominal_thermal["power_on_stack_w"][host] == pytest.approx(watts_on_host)
    local_delta_w = lane_delta_w * board["lanes"] * board["links_per_chip"]
    assert local_thermal["power_on_stack_w"] == pytest.approx(
        {**nominal_thermal["power_on_stack_w"], host: watts_on_host + local_delta_w})
    assert local_thermal["tj_c"][host] > nominal_thermal["tj_c"][host] > nominal_thermal["ambient_c"]

    # Standby is purchased for all eight packages. Only one package's
    # installed lanes heat the representative active package.
    outside = "external_and_inactive_network_idle_w_per_active_rank"
    assert local_power[outside] - nominal_power[outside] == pytest.approx(local_delta_w * (installed / active - 1))
    # The fat tree has two leaves and a spine, all using the same switch model.
    remote_delta_w = 3 * switch_delta_w / active
    assert remote_power[outside] - local_power[outside] == pytest.approx(remote_delta_w)
    for after, before, delta_w in ((local, nominal, local_delta_w * installed / active),
                                   (remote, local, remote_delta_w)):
        key = "static:package_network"
        delta_j = after["energy_by_component"][key] - before["energy_by_component"][key]
        assert delta_j == pytest.approx(delta_w * nominal["step_time_s"], rel=1e-12, abs=0)
    assert remote_power["package_cap_worst_rank_w"] == pytest.approx(local_power["package_cap_worst_rank_w"], rel=1e-12)
    assert remote_thermal["power_on_stack_w"] == local_thermal["power_on_stack_w"]
    assert remote_thermal["tj_c"] == local_thermal["tj_c"]
    assert grids == [HOTSPOT_PRODUCTION_GRID] * len(nominal_thermal["power_on_stack_w"])


def test_endpoint_occupies_its_tier_and_refuses_overflow(design_case):
    cfg, table, run = design_case
    endpoint = cfg["hardware"]["system"]["network_endpoint"]
    cap = run()["constraints"]["capacity_bytes"]["local"]
    assert cap["reserved_scratch"] == endpoint["buffer_bytes"]
    endpoint["buffer_bytes"] = 100 * 2**20
    with pytest.raises(ValueError, match=r"network_endpoint.buffer_bytes.*exceeds"):
        run()
    endpoint["buffer_bytes"] = 4096
    table["tensors"][0]["bytes"] = 2**21 - 2048
    with pytest.raises(ValueError, match="fits in no memory level"):
        run()


def test_reduction_type_matches_tensor_and_operation(design_case):
    cfg, _, run = design_case
    cfg["hardware"]["system"]["network_endpoint"]["reduction_format"] = "int8"
    with pytest.raises(ValueError, match="reduction_format must match"):
        run()


@pytest.mark.parametrize("metadata,kind,payload,field", [
    ([1], "all_reduce", 1024, "workload.collectives"),
    ({"reduce": {"group_size": 8, "participantz": []}}, "all_reduce", 1024, "participantz"),
    ({"reduce": {"group_size": 1}}, "p2p", 1024, "participants"),
    ({"reduce": {"group_size": 2, "participants": "broken"}}, "p2p", 0, "participants"),
    ({"reduce": {"axis": "bogus"}}, "all_reduce", 1024, "axis"),
])
def test_collective_metadata_validates_before_zero_or_singleton(design_case, metadata, kind, payload, field):
    _, table, run = design_case
    table["meta"]["collectives"] = metadata
    table["ops"][0].update(collective=kind, collective_bytes=payload)
    with pytest.raises(ValueError, match=field):
        run()


def test_one_packet_fits_one_relay_slot():
    from vlsr.network_levels import Endpoint

    level = NetworkLevel("board", "torus2d", 8, 1, (4, 2), 3, "pod")
    endpoint = Endpoint(128, 16, 1, 1, 1, "bf16", "fixture", "sram")
    routes = Routes((level,), network(ring()).links, endpoint)
    costs = routes.empty_costs()
    routes.wave(((0, 7, 128),), 1, 8, costs)
    assert routes.buffer_peaks["", "endpoint", 3] == 128
    assert costs["pod"].wire_bytes * 8 == 256
    assert costs["pod"].rank_work_energy[3] == pytest.approx(2 * 128 * 8e-12)


def test_shards_and_line_bits_follow_the_permuted_logical_ranks(design_case):
    cfg, table, run = design_case
    system = cfg["hardware"]["system"]
    order = [3, 0, 2, 1, 7, 4, 6, 5]
    system.update(network_trace=True, rank_order=order, collective_policy={"all_reduce": "hierarchical",
                   "reduce_scatter": "hierarchical", "all_gather": "hierarchical"})
    op = table["ops"][0]
    meta = table["meta"]["collectives"]["reduce"]
    op["collective_bytes"] = meta["payload_bytes"] = 1022
    schedule = run()["constraints"]["collective_schedules"]["reduce"]
    ledger, = schedule["shards"]
    assert [block["owner_rank"] for block in ledger["blocks"]] == order
    assert ledger["blocks"][-1]["logical_bytes"] == 126
    assert ledger["blocks"][-1]["transport_bytes"] == 128
    assert all(contributors == list(range(8)) for row in ledger["final_contributors_by_rank"].values()
               for contributors in row.values())
    assert schedule["links"]["fabric_cabinet:uplink"]["encoded_line_bits"] == 40960
    op["collective_bytes"] = meta["payload_bytes"] = 1024
    op["collective"] = "reduce_scatter"
    ledger, = run()["constraints"]["collective_schedules"]["reduce"]["shards"]
    assert ledger["final_contributors_by_rank"] == {rank: {i: list(range(8))} for i, rank in enumerate(order)}
    op["collective"] = "all_gather"
    ledger, = run()["constraints"]["collective_schedules"]["reduce"]["shards"]
    assert all(row == {i: [rank] for i, rank in enumerate(order)}
               for row in ledger["final_contributors_by_rank"].values())
    op["collective_bytes"] = meta["payload_bytes"] = 1032
    with pytest.raises(ValueError, match="integral shards"):
        run()
    op["collective"] = "all_reduce"
    system["collective_policy"]["all_reduce"] = "flat_exchange"
    ledger, = run()["constraints"]["collective_schedules"]["reduce"]["shards"]
    addends = [row["reduction_inputs_in_order"][0] for row in ledger["rounds"][0]["messages"]
               if row["receiver_rank"] == order[0]]
    assert addends[0] == ([order[0]], [order[1]])
    assert addends[-1] == (order[:-1], [order[-1]])


def test_package_scope_and_interposer_assembly_are_independent(design_case):
    cfg, _, run = design_case
    hw = cfg["hardware"]
    hw["dies"][0]["area_mm2"] = 710
    system = hw["system"]
    row = system["network_levels"][0]
    row.update(scope="package", group_size=4, links_per_chip=2, length_mm=1)
    system.update(packages=1, chips_per_package=4, network_levels=[row])
    assert run(inspect=True)["fabric"]["interposer_outline_mm2"] is None
    system["network_attachments"]["copper"]["kind"] = "interposer_25d"
    assert run(inspect=True)["fabric"]["interposer_outline_mm2"] == pytest.approx(2840)


def test_uplinks_and_spines_have_independent_capacity(design_case):
    cfg, _, run = design_case
    system = cfg["hardware"]["system"]
    top = system["network_levels"][-1]
    # The copper timing basis is scoped to 100 mm, so the longer uplink class states none.
    copper = {key: value for key, value in system["network_attachments"]["copper"].items() if key != "timing_evidence"}
    system["network_attachments"]["uplink"] = {**copper, "reach_mm": 200}
    tree = top["fat_tree"]
    tree.update(attachment="uplink", lanes=8, length_mm=150,
                spine={**top["switch"], "radix": 2, "forwarding_gbps": 8})
    row = run(inspect=True)["fabric"]["network_levels"]["cabinet"]
    assert row["link_payload_bytes_per_s"] == 0.4e9
    assert row["uplink_payload_bytes_per_s"] == 0.8e9
    assert row["spine"]["forwarding_gbps"] == 8
    tree["spine"]["radix"] = 1
    with pytest.raises(ValueError, match=r"spine.radix: requires 2"):
        run(inspect=True)


def _omit_energy_inputs(hardware):
    # Timing-only designs use the common rate compiler and omit energy inputs.
    for unit in hardware["compute"]:
        unit["energy_pj_per_mac"] = {}
        unit.pop("leakage_w", None)
        unit["internal_energy_fraction"] = {key: value for key, value in unit.get("internal_energy_fraction", {}).items()
                                            if not key.startswith("energy_pj_per_mac:")}


def test_public_declared_and_timing_hosts_expose_identical_network(design_case):
    cfg, _, run = design_case
    fabric = cfg["hardware"]
    endpoint = fabric["system"]["network_endpoint"]
    # Workspace and application traffic use independently priced SRAM tiers.
    fabric["tiers"].append({**fabric["tiers"][0], "name": "workspace", "size": "4KiB",
                            "regions": 1, "active_banks_per_region": 1})
    endpoint["buffer_tier"] = "workspace"
    characterized = run()
    physical = hardware_from_dict(fabric)
    system = {**fabric["system"], "network_host": {
        "name": "compute", "available_edge_mm_per_side": 7, "source": "shared edge fixture"}}
    memory = {tier.name: dataclasses.asdict(tier) for tier in physical.memory}
    cfg["hardware"] = {"name": "declared", "system": system,
                       "compute": [dataclasses.asdict(unit) for unit in toy_hw().compute],
                       "package": {"area_mm2": 100}, "memory": list(memory.values())}
    stated = run()
    paths = stated["constraints"]["collective_path_per_rank"]
    assert paths == characterized["constraints"]["collective_path_per_rank"]
    capacity = stated["constraints"]["capacity_bytes"]["workspace"]
    assert capacity["reserved_scratch"] == capacity["required"] == capacity["total"] == endpoint["buffer_bytes"]
    assert stated["constraints"]["bytes_moved_by_tier"]["local"] == 2048
    assert run(inspect=True)["fabric"]["network_levels"] == stated["hardware"]["network_levels"]

    reference = stated["constraints"]["collective_schedules"]
    schedule = reference["reduce"]
    workspace = memory["workspace"]
    storage_pj = max(workspace["energy_pj_per_bit"], workspace["write_energy_pj_per_bit"])
    assert storage_pj > 0
    io_pj = endpoint["io_pj_per_bit"] + storage_pj
    assert schedule["endpoint"]["io_pj_per_bit_including_storage"] == io_pj
    assert schedule["selected_policy"] == "hierarchical"
    # The board pair exchanges 512 B in reduce-scatter and again in all-gather.
    # Each message uses both endpoints, and only reduce-scatter performs BF16 adds.
    board = paths["fabric_board"]
    assert board["wire_bytes"] == 1024
    expected_work_j = (2 * 1024 * 8 * io_pj + 512 // 2 * endpoint["add_pj"]) * 1e-12
    assert board["endpoint_work_j"] == pytest.approx(expected_work_j, rel=1e-12, abs=0)
    assert stated["results"]["tokens_per_j"] > 0

    _omit_energy_inputs(cfg["hardware"])
    memory["local"]["energy_pj_per_bit"] = memory["local"]["write_energy_pj_per_bit"] = None
    assert run(inspect=True)["fabric"]["network_levels"] == stated["hardware"]["network_levels"]
    timing = run()
    assert timing["hardware"]["network_levels"] == stated["hardware"]["network_levels"]
    assert timing["constraints"]["collective_path_per_rank"] == paths
    observed = timing["constraints"]["collective_schedules"]
    assert observed.keys() == reference.keys()
    for name, schedule in reference.items():
        for field in ("selected_policy", "nominal_candidate_seconds", "links", "endpoint"):
            assert observed[name][field] == schedule[field]
    assert timing["results"]["step_time_s"] == stated["results"]["step_time_s"]
    assert timing["results"]["tokens_per_j"] is None
    coverage = timing["constraints"]["metric_coverage"]
    assert coverage["dynamic_energy"] == ["memory.local.energy_pj_per_bit"]
    assert "memory.local.energy_pj_per_bit" in coverage["step_energy"]


def test_reachable_buffer_limit_excludes_faster_candidate(design_case):
    cfg, _, run = design_case
    system = cfg["hardware"]["system"]
    system["network_endpoint"]["buffer_bytes"] = 400
    schedule = run()["constraints"]["collective_schedules"]["reduce"]
    assert schedule["selected_policy"] == "flat"
    assert "buffer_bytes" in schedule["ineligible"]["hierarchical"]


def test_selector_crosses_over_between_eligible_plans(design_case):
    cfg, table, run = design_case
    system = cfg["hardware"]["system"]
    system["network_endpoint"].update(buffer_bytes=2**20, io_gbps=8000, add_gops=1000)
    system["network_levels"] = system["network_levels"][:2]
    lower, upper = system["network_levels"]
    profile = system["network_attachments"]["copper"]
    profile.update(line_gbps_per_mm=256, data_bits=1, line_bits=1)
    system["network_attachments"]["slow_start"] = {**profile, "endpoint_latency_ns": 1000}
    lower.update(topology="fully_connected", group_size=4, links_per_chip=3, lanes=512, attachment="slow_start")
    upper.update(lanes=128)
    for payload, selected in ((16, "flat_exchange"), (2**18, "hierarchical")):
        op = table["ops"][0]
        op["collective_bytes"] = table["meta"]["collectives"]["reduce"]["payload_bytes"] = payload
        table["tensors"][0]["bytes"] = payload
        op["accesses"][0].update(read_bytes=payload, write_bytes=payload)
        schedule = run()["constraints"]["collective_schedules"]["reduce"]
        assert schedule["selected_policy"] == selected
        assert {"hierarchical", "flat_exchange"} <= schedule["nominal_candidate_seconds"].keys()


def test_migration_pair_preserves_transport_and_exposes_endpoint_work():
    old = evaluate_config(Path("examples/design/network_pair_legacy.yaml"))
    new = evaluate_config(Path("examples/design/network_pair_named.yaml"))
    legacy, = old["constraints"]["collective_path_per_rank"].values()
    named, = new["constraints"]["collective_path_per_rank"].values()
    assert legacy["wire_bytes"] == named["wire_bytes"] == 1024
    assert named["energy_j"] - named["endpoint_work_j"] == pytest.approx(legacy["energy_j"])
    assert named["seconds"] - legacy["seconds"] == pytest.approx((4 * 256 + 256) * 1e-9)


def test_sourced_leaf_spine_example_installs_separate_spines():
    result = inspect_config(Path("examples/design/leaf_spine_network.yaml"))
    levels = result["fabric"]["network_levels"]
    assert len(levels) == 1
    row, = levels.values()
    assert row["topology"] == "fat_tree"
    assert row["switches_per_group"] == 4
    assert row["uplink_payload_bytes_per_s"] == 2 * row["link_payload_bytes_per_s"]


def test_serving_scopes_installed_idle_and_prints_refused_schedule(design_case, tmp_path, capsys):
    cfg, table, _ = design_case
    table_path = Path(cfg["workload"]["model"])
    table_path.write_text(json.dumps(table))
    hardware = cfg["hardware"]
    graph = {"pools": {"ranks": {"hardware": hardware}},
             "stages": [{"name": "call", "pool": "ranks", "workload": cfg["workload"]}],
             "schedule": {"policy": "sequential"}}
    result = evaluate_config(graph)
    assert result["results"]["metrics_scope"] == "conditional package-network estimate"
    assert any("charges installed package-network idle" in text for text in result["assumptions"])
    assert result["stages"][0]["constraints"]["energy_j_per_rank"]["static:package_network"] > 0
    hardware["power_limit_w"] = 0.1
    path = tmp_path / "serving.json"
    path.write_text(json.dumps(graph))
    main(["design", str(path)])
    assert "all_reduce hierarchical" in capsys.readouterr().err


def test_network_channel_mode_and_completion_scope(design_case):
    cfg, _, run = design_case
    default = run()
    cfg.setdefault("options", {})["include_latency"] = False
    result = run()
    assert default["constraints"]["collective_path_per_rank"] == result["constraints"]["collective_path_per_rank"]
    assert any("Collective startup and flight remain charged" in row for row in result["report"]["excludes"])
    assert result["hardware"]["network_levels"]["board"]["operating_mode"]


def test_speculative_console_distinguishes_branch_counts_from_expected_path(capsys):
    from vlsr.cli import _print_collective_schedules

    constraints = {"collective_schedules": {"reduce": {"kind": "all_reduce", "selected_policy": "hierarchical"}},
                   "collective_path_per_rank": {"board": {"wire_bytes": 32, "seconds": 1e-6, "energy_j": 1e-9}},
                   "branches": {"with_catchup": {}},
                   "accounting_scope": {"costs": "Expected additive quantities per speculative round."}}
    _print_collective_schedules(constraints)
    assert "(catch-up branch when executed)  all_reduce hierarchical ×1" in (out := capsys.readouterr().out)
    assert "Expected additive quantities per speculative round.\n    board per active rank" in out


@pytest.mark.parametrize("kind", ["characterized", "declared", "timing"])
def test_pipeline_builder_routes_staged_activations_across_levels(design_case, kind, tmp_path, compact_package_mesh):
    cfg, _, _ = design_case
    network = cfg["hardware"]["system"]
    network["network_endpoint"].update(buffer_tier="sram", buffer_bytes=32 * 2**10)
    network["network_trace"] = True
    for level in network["network_levels"]:
        level["host"] = "logic"
    cfg["hardware"] = {"extends": "fabric_hbm", "system": {**network, "between": None, "within": None},
                       "tiers": [{"name": "hbm", "staged_through": ["sram"],
                                  "staging_buffer_bytes": {"sram": "1MiB"}}]}
    network["rank_order"] = [1, 0, 3, 2, 5, 4, 7, 6]
    cfg["hardware"]["system"]["rank_order"] = network["rank_order"]
    if kind != "characterized":
        from vlsr.design import _hardware

        cfg["hardware"]["clock_domains"] = {"mode": "shared"}
        physical = hardware_from_dict(_hardware(cfg["hardware"], Path.cwd()))
        cfg["hardware"] = {"name": "declared pipeline", "tech": physical.tech,
                           "clock_domains": {"mode": "shared"},
                           "package": dataclasses.asdict(physical.package),
                           "fusion": dataclasses.asdict(physical.fusion),
                           "memory": [dataclasses.asdict(tier) for tier in physical.memory],
                           "compute": [dataclasses.asdict(unit) for unit in physical.compute],
                           "links": {name: dataclasses.asdict(link) for name, link in physical.links.items()
                                     if not name.startswith("fabric_")},
                           "system": {**network, "network_host": {"name": "logic", "source": "stated fixture",
                                                                  "available_edge_mm_per_side": 8}}}
        if kind == "declared":
            # The synthetic declared arm assumes zero idle draw on this link.
            cfg["hardware"]["links"]["hbm_attachment"]["leakage_w_per_lane"] = 0.0
        if kind == "timing":
            _omit_energy_inputs(cfg["hardware"])
    else:
        from test_dram_energy_paths import _reference_dram_circuit

        # The preset leaves the HBM array rails unresolved. A synthetic circuit prices them so the
        # energy ledger can close; the preset's clocked coupon already prices DQ.
        circuit = {key: value for key, value in _reference_dram_circuit().items() if key != "dq"}
        cfg["hardware"]["asserted"] = {"memory.hbm.dram_circuit": {
            "scope": "memory.hbm", "value": circuit,
            "source": "Synthetic circuit fixture for the staged pipeline energy ledger."}}
    # One block per stage is sufficient to build all three activation
    # handoffs. The hardware, stage count and rank placement stay fixed.
    model = json.loads(COMPACT_DECODER.read_text())
    model["num_hidden_layers"] = 4
    model_path = tmp_path / "pipeline-model.json"
    model_path.write_text(json.dumps(model))
    cfg["workload"] = {"model": str(model_path),
                       "context": 8, "phase": "decode", "parallelism": {"tp": 2, "pp": 4},
                       "precision": {"activations": "bf16", "compute": "bf16"}}
    result = evaluate_config(cfg, detail=True)
    stages = result["constraints"]["stage_constraints"]
    assert len(stages) == 4
    assert [rank for stage in stages for rank in stage["ranks"]] == network["rank_order"]
    payload = model["hidden_size"] * 2  # One decoded token, full BF16 activation per TP rank.
    for stage_index, stage in enumerate(stages[:-1]):
        send = stage["constraints"]["collective_schedules"]["pp.send"]
        assert send["kind"] == "p2p"
        assert send["logical_bytes_per_participant"] == payload
        assert {(packet["source"], packet["destination"], packet["payload_bytes"])
                for wave in send["trace"] for packet in wave["packets_per_round"]} == {
                    (source, target, payload) for source, target in zip(stage["ranks"], stages[stage_index + 1]["ranks"])
                }
        # The middle handoff changes both chassis and cabinet coordinates.
        # The two switched packets each use two access legs and two uplink legs.
        hops = {"fabric_chassis": 2}
        if stage_index == 1:
            hops.update({"fabric_cabinet": 4, "fabric_cabinet:uplink": 4})
        assert {name: row["system_payload_hop_bytes"] for name, row in send["links"].items()} == {
            name: count * payload for name, count in hops.items()
        }
    assert "fabric_chassis" in stages[0]["constraints"]["collective_path_per_rank"]
    capacity = stages[0]["constraints"]["capacity_bytes"]["sram"]
    assert capacity["reserved_staging"] > 0 and capacity["reserved_scratch"] >= 32 * 2**10
    if kind == "timing":
        assert result["results"]["system_energy_j"] is None
        assert result["cost_proxy"] is None
    else:
        assert result["results"]["system_energy_j"] == pytest.approx(sum(
            result["results"]["energy_by_component_j"].values()))


def test_joint_expert_model_routes_dispatch_and_return(design_case, tmp_path, full_workload):
    import yaml

    example = Path("examples/serving/mixtral_experts.yaml").resolve()
    cfg = yaml.safe_load(example.read_text()) if full_workload else compact_expert_decode(example, tmp_path)
    sample, _, _ = design_case
    network = sample["hardware"]["system"]
    network.update(packages=2, network_levels=network["network_levels"][:1], between=None, within=None)
    network["network_levels"][0]["host"] = "logic"
    cfg["hardware"]["system"] = network
    cfg["workload"]["model"] = str((example.parent / cfg["workload"]["model"]).resolve())
    routing = cfg["workload"]["build"]["expert_routing"]
    routing["file"] = str(example.parent / routing["file"])
    cfg["options"]["assumption_sensitivity"] = False
    result = evaluate_config(cfg, detail=True)
    expert = result["report"]["expert_routing"]
    assert expert["layers"]
    for phase in ("dispatch", "return"):
        assert any(layer["network"][phase]["expected_wire_bytes_by_fabric"]["fabric_board"] > 0
                   for layer in expert["layers"].values())


def _closure_missing(result):
    return sorted(item for item in result["results"]["memory_completion"]["missing"]
                  if item.startswith("links.fabric_"))


def test_channel_timing_evidence_resolves_access_and_uplink_timing_only(design_case, capsys):
    cfg, _, run = design_case
    copper = cfg["hardware"]["system"]["network_attachments"]["copper"]
    evidence = copper["timing_evidence"]
    cabinet = run(inspect=True)["fabric"]["network_levels"]["cabinet"]
    for channel in (cabinet, cabinet["uplink_channel"]):
        basis = channel["timing_basis"]
        assert channel["timing_unknown"] == basis["unresolved"] == []
        assert basis["basis"] == evidence["basis"] and basis["scope"] == evidence["scope"]
        assert basis["charged_terms"]["endpoint_latency_ns"] == copper["endpoint_latency_ns"]
        assert basis["charged_terms"]["flight_ns"] == pytest.approx(channel["length_mm"] / copper["flight_mm_per_ns"])
        assert basis["physical_qualification"].startswith("not claimed")
    assert _closure_missing(run()) == []
    assert main(["design", "examples/design/package_network.yaml"]) == 0
    out = capsys.readouterr().out
    assert "      Channel timing default assumption (design budget) covers endpoint_latency_ns, flight_mm_per_ns" in out
    assert "      Uplink channel timing default assumption" in out
    assert f"        Basis: {evidence['basis']}" in out
    assert "Physical channel qualification not claimed" in out

    # A basis for one term leaves the other charged term open on access and uplink channels alike.
    evidence["covers"] = ["endpoint_latency_ns"]
    cabinet = run(inspect=True)["fabric"]["network_levels"]["cabinet"]
    assert cabinet["timing_unknown"] == cabinet["uplink_channel"]["timing_unknown"] == ["channel_flight_timing"]
    missing = _closure_missing(run())
    assert "links.fabric_cabinet.channel_flight_timing" in missing
    assert "links.fabric_cabinet:uplink.channel_flight_timing" in missing

    # Without a stated basis the channel timing stays unresolved.
    del copper["timing_evidence"]
    cabinet = run(inspect=True)["fabric"]["network_levels"]["cabinet"]
    assert "timing_basis" not in cabinet and cabinet["timing_unknown"] == ["physical_channel_closure"]
    assert "links.fabric_cabinet:uplink.physical_channel_closure" in _closure_missing(run())


@pytest.mark.parametrize("edit,message", [
    ({"max_line_gbps_per_lane": 0.5}, r"lane_gbps: 1 Gb/s exceeds the .*copper.timing_evidence scope \(0.5 Gb/s\)"),
    ({"max_reach_mm": 90}, r"fat_tree.length_mm: .* mm exceeds the .*copper.timing_evidence scope \(90 mm\)"),
    ({"max_reach_mm": 150}, r"timing_evidence.max_reach_mm: exceeds the attachment envelope reach_mm"),
    ({"max_line_gbps_per_lane": 2}, r"timing_evidence.max_line_gbps_per_lane: exceeds the attachment envelope"),
    ({"kind": "asserted"}, r"timing_evidence.kind: choose"),
    ({"covers": ["latency_ns"]}, r"timing_evidence.covers: list one or both"),
    ({"source_class": "guess"}, r"timing_evidence.source_class: choose"),
])
def test_channel_timing_evidence_rejects_out_of_scope_routes(design_case, edit, message):
    cfg, _, run = design_case
    cfg["hardware"]["system"]["network_attachments"]["copper"]["timing_evidence"].update(edit)
    with pytest.raises(ValueError, match=message):
        run(inspect=True)
