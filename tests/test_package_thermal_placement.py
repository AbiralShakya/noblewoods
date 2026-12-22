"""Physical placement of installed package-network standby."""

import copy
import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from vlsr.backends import hotspot
from vlsr.backends.builtin import check_power_keys, place_power
from vlsr.backends.hotspot import stack_dict_from_hardware, stack_from_dict, stack_from_hardware
from vlsr.design import evaluate_config
from vlsr.mappers.base import EvaluationError
from vlsr.spec import hardware_from_dict, load_yaml


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_declared_host_rename_preserves_installed_standby_heat(tmp_path):
    design = Path("examples/design/package_network.yaml")
    config = load_yaml(design)
    reference = load_yaml(design.parent / config["hardware"])
    compiled = hardware_from_dict(reference)
    primary, secondary = (unit.name for unit in compiled.compute)
    system = reference["system"]
    board = system["network_levels"][0]
    board_trace = system["network_attachments"]["board_trace"] = dict(system["network_attachments"][board["attachment"]])
    board["attachment"] = "board_trace"
    system["network_host"] = {"name": primary, "available_edge_mm_per_side": 7,
                              "source": "Reserved shoreline for the declared package"}
    system["network_trace"] = True
    rules = {"interconnect": primary}
    config["hardware"] = {
        "name": compiled.name, "tech": compiled.tech,
        "compute": [dataclasses.asdict(unit) for unit in compiled.compute],
        "memory": [dataclasses.asdict(tier) for tier in compiled.memory],
        "fusion": dataclasses.asdict(compiled.fusion),
        "package": {**dataclasses.asdict(compiled.package), "cooler": "air_hotspot_ref_lid50"},
        "thermal": {"model": "hotspot", "tj_max_c": {primary: 90}, "policy": "reject"},
        "system": system,
        "meta": {"thermal_attribution": {**compiled.meta["thermal_attribution"], "power_keys": rules}},
    }
    config["options"] = {"estimate_range": False}
    table = json.loads((design.parent / config["workload"]["model"]).read_text())
    table["ops"][0]["collective"] = "all_to_all"
    active = 2
    table["meta"]["parallelism"]["tp"] = active
    table["meta"]["collectives"]["reduce"].update(group_size=active, traffic_bytes=[[1024, 0], [0, 1024]])
    table_path = tmp_path / "operation-table.json"
    table_path.write_text(json.dumps(table))
    config["workload"]["model"] = str(table_path)

    def run(host):
        system["network_host"]["name"] = host
        for level in system["network_levels"]:
            level["host"] = host
        result = evaluate_config(config, detail=True)["results"]
        assert result["feasible"]
        thermal = result["thermal_detail"]
        assert thermal["model"] == "hotspot"
        assert bool(config["hardware"]["package"].get("thermal_stack")) == (
            "stack_from_hardware" not in thermal["stack_file"])
        assert not thermal["power_off_stack_w"]
        assert not thermal["package_network_power"]["network_dynamic_j_by_rank"]
        return result, thermal

    original, original_thermal = run(primary)
    renamed, renamed_thermal = run("package_logic")
    assert renamed["energy_by_component"] == original["energy_by_component"]
    assert renamed_thermal == original_thermal
    # A physical die can share a spelling with a different unit on that die.
    _, collision_thermal = run(secondary)
    assert collision_thermal == original_thermal
    rules["interconnect"] = "local"
    rules[secondary] = {secondary: 0.5, "local": 0.5}
    _, still_renamed = run("package_logic")
    for host in ("interconnect", secondary):
        _, collision_thermal = run(host)
        assert collision_thermal == still_renamed
    del rules[secondary]
    rules["interconnect"] = primary

    lane_delta_w = 3 * board_trace["endpoint_idle_w_per_lane"]
    board_trace["endpoint_idle_w_per_lane"] += lane_delta_w
    hotter, hotter_thermal = run("package_logic")
    local_delta_w = lane_delta_w * board["lanes"] * board["links_per_chip"]
    watts = renamed_thermal["power_on_stack_w"]
    assert hotter_thermal["power_on_stack_w"] == pytest.approx({**watts, primary: watts[primary] + local_delta_w})
    assert hotter_thermal["tj_c"][primary] > renamed_thermal["tj_c"][primary]
    assert hotter["step_time_s"] == renamed["step_time_s"] == original["step_time_s"]
    installed = system["packages"] * system["chips_per_package"]
    outside = "external_and_inactive_network_idle_w_per_active_rank"
    outside_delta_w = (hotter_thermal["package_network_power"][outside]
                       - renamed_thermal["package_network_power"][outside])
    assert outside_delta_w == pytest.approx(local_delta_w * (installed / active - 1))
    standby = "static:package_network"
    total_delta_j = hotter["energy_by_component"][standby] - renamed["energy_by_component"][standby]
    assert total_delta_j == pytest.approx((local_delta_w + outside_delta_w) * hotter["step_time_s"], rel=1e-12, abs=0)

    # Only heat charged to the physical die follows its explicit rule.
    rules["package_logic"] = {primary: 0.5, secondary: 0.5}
    split, split_thermal = run("package_logic")
    installed_local_w = sum(system["network_attachments"][level["attachment"]]["endpoint_idle_w_per_lane"]
                            * level["lanes"] * level["links_per_chip"] for level in system["network_levels"])
    hotter_watts = hotter_thermal["power_on_stack_w"]
    assert split_thermal["power_on_stack_w"] == pytest.approx({
        **hotter_watts, primary: hotter_watts[primary] - installed_local_w / 2,
        secondary: hotter_watts[secondary] + installed_local_w / 2,
    })
    assert split["energy_by_component"] == hotter["energy_by_component"]

    rules["package_logic"] = "off_stack"
    with pytest.raises(EvaluationError, match=r"power_keys\.package_logic.*logic die"):
        run("package_logic")
    del rules["package_logic"]

    hardware = config["hardware"]
    compiled = hardware_from_dict(hardware)
    memory = dataclasses.replace(compiled.memory[0], name="stacked_memory", location="stacked_3d")
    stacked = dataclasses.replace(compiled, memory=(*compiled.memory, memory),
                                  package=dataclasses.replace(compiled.package, kind="3d"))
    stacked_rules = stacked.meta["thermal_attribution"]["power_keys"]
    stacked_rules["package_logic"] = {primary: 0.5, memory.name: 0.5}
    with pytest.raises(EvaluationError, match="logic die"):
        check_power_keys(stacked, stack_from_hardware(stacked, stacked.package.cooler))
    del stacked_rules["package_logic"]
    check_power_keys(stacked, stack_from_hardware(stacked, stacked.package.cooler))

    stack_doc = stack_dict_from_hardware(compiled, compiled.package.cooler)
    powered = {region["name"]: region for layer in stack_doc["stack"] for region in layer["layer"].get("regions", ())
               if "power" in region}
    for region in powered.values():
        region.pop("die", None)
    stack_path = tmp_path / "stack.yaml"
    hardware["package"]["thermal_stack"] = str(stack_path)

    def write_stack():
        stack_path.write_text(yaml.safe_dump(stack_doc))

    stack_doc["power_aliases"] = {"package_logic": {primary: 1.0}}
    write_stack()
    aliased, alias_thermal = run("package_logic")
    assert alias_thermal["power_on_stack_w"] == hotter_watts
    assert alias_thermal["tj_c"] == hotter_thermal["tj_c"]
    assert aliased["energy_by_component"] == hotter["energy_by_component"]
    powered["local"]["die"] = "other_die"
    stack_doc["power_aliases"]["package_logic"] = {primary: 0.5, "local": 0.5}
    write_stack()
    with pytest.raises(EvaluationError, match="logic die"):
        run("package_logic")
    del powered["local"]["die"]

    del stack_doc["power_aliases"]["package_logic"]
    write_stack()
    with pytest.raises(EvaluationError, match=r"die_power_keys\..*shares a component name"):
        run(secondary)
    hardware["meta"]["thermal_attribution"]["die_power_keys"] = {secondary: {primary: 0.5, "phy": 0.5}}
    # The component's own key is distinct from the host source in evaluator rules.
    rules[secondary] = "phy"
    powered[secondary]["power"] = "phy"
    powered[secondary]["die"] = secondary
    write_stack()
    _, qualified = run(secondary)
    assert qualified["power_on_stack_w"] == pytest.approx({
        primary: split_thermal["power_on_stack_w"][primary],
        "phy": split_thermal["power_on_stack_w"][secondary],
        "local": split_thermal["power_on_stack_w"]["local"],
    })
    del hardware["meta"]["thermal_attribution"]["die_power_keys"]
    del rules[secondary]

    stack_doc["power_aliases"] = {}
    powered[secondary]["power"] = secondary
    powered[secondary].pop("die")
    powered[primary]["die"] = "package_logic"
    powered[primary]["power"] = [primary, "package_logic"]
    write_stack()
    direct, direct_thermal = run("package_logic")
    assert direct_thermal["power_on_stack_w"] == pytest.approx({
        **hotter_watts, primary: hotter_watts[primary] - installed_local_w, "package_logic": installed_local_w,
    })
    assert direct["energy_by_component"] == hotter["energy_by_component"]

    powered[primary]["power"] = [primary, "off_stack"]
    stack_doc["power_aliases"] = {"package_logic": {"off_stack": 1.0}, "phy_region": {"off_stack": 1.0}}
    write_stack()
    alias_collision, collision_thermal = run("package_logic")
    assert collision_thermal["power_on_stack_w"] == {
        key if key != "package_logic" else "off_stack": watts
        for key, watts in direct_thermal["power_on_stack_w"].items()
    }
    assert collision_thermal["tj_c"][primary] == direct_thermal["tj_c"][primary]
    assert alias_collision["energy_by_component"] == direct["energy_by_component"]

    # In a single rule, the alias deposits on the physical key and the literal sends watts outside.
    rules["interconnect"] = {"phy_region": 0.25, "off_stack": 0.75}
    on, off = place_power(hardware_from_dict(hardware), stack_from_dict(stack_doc), {"interconnect": 4.0})
    assert on == dict.fromkeys(collision_thermal["power_on_stack_w"], 0.0) | {"off_stack": 1.0}
    assert off == {"interconnect": 3.0}
    rules["interconnect"] = primary
    hardware["meta"]["thermal_attribution"]["die_power_keys"] = {"package_logic": "off_stack"}
    with pytest.raises(EvaluationError, match=r"die_power_keys\.package_logic.*logic die"):
        run("package_logic")
    del hardware["meta"]["thermal_attribution"]["die_power_keys"]
    del stack_doc["power_aliases"]
    powered[primary]["power"] = [primary, "package_logic"]

    powered["local"]["power"] = ["local", "package_logic"]
    powered["local"]["die"] = "other_die"
    write_stack()
    with pytest.raises(EvaluationError, match="logic die"):
        run("package_logic")
    powered["local"]["power"] = ["local", "carrier"]
    powered["local"]["die"] = "carrier"
    write_stack()
    carrier_hw = hardware_from_dict(hardware)
    carrier_hw.meta["fabric"] = {"dies": [{"name": "carrier", "role": "io"}]}
    with pytest.raises(EvaluationError, match=r"\['carrier'\] receive no unit"):
        check_power_keys(carrier_hw, stack_from_dict(stack_doc))
    carrier_hw.meta["thermal_attribution"]["power_keys"]["local"] = "carrier"
    powered["local"]["power"] = "carrier"
    check_power_keys(carrier_hw, stack_from_dict(stack_doc))
    del carrier_hw.meta["thermal_attribution"]["power_keys"]["local"]

    empty = copy.deepcopy(hardware)
    for attachment in empty["system"]["network_attachments"].values():
        attachment["endpoint_idle_w_per_lane"] = 0.0
    powered["local"]["power"] = "local"
    write_stack()
    inactive = hardware_from_dict(empty)
    with pytest.raises(EvaluationError, match=r"\['package_logic'\] receive no unit"):
        check_power_keys(inactive, stack_from_dict(stack_doc))
    powered[primary]["power"] = primary
    check_power_keys(inactive, stack_from_dict(stack_doc))
