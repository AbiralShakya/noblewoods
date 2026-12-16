"""Transport outside a call's placed map in the peak grid drop, grid loss and board cap."""

from copy import deepcopy
import json
import math
from pathlib import Path

import pytest
import yaml

from noblewoods.backends import hotspot
from noblewoods.design import evaluate_config
from noblewoods.power_delivery import PlacedGrid, ScheduledGrid, grid_loss_w, peak_grid_drop_v
from noblewoods.thermal import PackageThermal

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "design" / "power_delivery.yaml"
SERVING_RESERVE_W = 1.5


@pytest.fixture
def uniform_solve(monkeypatch):
    """Constant block temperatures keep the leakage, and so the pre-grid load, independent of the bound."""
    monkeypatch.setattr(hotspot, "available", lambda: True)

    def solve(model, watts, *, stack_override=None):
        stack, blocks, _ = model.geometry
        model.grid_evaluations += 1
        return {"grid": [stack.grid_rows, stack.grid_cols], "margin_c": 20,
                "tj_c": {name: 55 for name in {row["die"] for row in blocks.values()}},
                "limiting": next(iter(blocks.values()))["die"], "ambient_c": 25,
                "block_temperature_c": dict.fromkeys(blocks, 55),
                "block_assignments": blocks, "power_on_stack_w": watts}

    monkeypatch.setattr(PackageThermal, "solve", solve)


def _exchange_config(tmp_path, scope, participants):
    hardware = yaml.safe_load((EXAMPLE.parents[1] / "systems" / "package_network_hardware.yaml").read_text())
    declaration = yaml.safe_load(EXAMPLE.read_text())["hardware"]["power_delivery"]
    hardware["power_delivery"] = {**declaration, "die": "compute"}
    hardware["system"]["packages"] = 4
    hardware["system"]["network_levels"] = hardware["system"]["network_levels"][:2]
    hardware["power_limit_scope"] = scope
    table = json.loads(EXAMPLE.with_name("package_network_reduce.json").read_text())
    table["meta"]["parallelism"]["tp"] = 4
    exchange, = table["ops"]
    payload = exchange["collective_bytes"]
    names = [f"exchange_{index}" for index in range(len(participants))]
    table["ops"] = [{**exchange, "name": name, "collective": "all_to_all", "accesses": []} for name in names]
    table["meta"]["collectives"] = {
        name: {"group_size": 2, "participants": [ranks], "payload_bytes": payload,
               "traffic_bytes": [[0, payload], [payload, 0]]}
        for name, ranks in zip(names, participants)
    }
    model = tmp_path / f"exchanges_{scope}_{len(participants)}.json"
    model.write_text(json.dumps(table))
    return {"hardware": hardware, "workload": {"model": str(model)}}


def _with_transport(config, routed_w, reserve_w=0.0):
    bounded = deepcopy(config)
    bounded["options"] = {**bounded.get("options", {}), "_grid_transport_bound_w": routed_w,
                          **({"_board_power_reserve_w": reserve_w} if reserve_w else {})}
    return bounded


def _nominal(thermal):
    trial = thermal["clock_search"]["trials"][0]
    assert trial["factor"] == 1.0
    return trial


def test_kernel_peak_drop_loss_and_cap_carry_outside_transport(uniform_solve, tmp_path):
    config = _exchange_config(tmp_path, "kernel", ([0, 1], [2, 3]))
    plain = evaluate_config(config, detail=True)
    thermal = plain["constraints"]["thermal"]
    delivery = thermal["power_delivery"]
    ranks = thermal["package_network_power"]["network_dynamic_j_by_rank"]
    first = plain["report"]["ops"][0]
    # Each rank pays its whole network demand in one kernel (test_power_delivery derives the same peak).
    peak_w = thermal["max_active_pre_grid_static_w"] + sum(ranks[0].values()) / first["time_s"]
    assert thermal["board_power_w_per_rank"] == pytest.approx(peak_w + grid_loss_w(delivery, peak_w))

    routed_w = 0.25 * peak_w
    outside_w = routed_w + SERVING_RESERVE_W
    bounded = evaluate_config(_with_transport(config, routed_w, SERVING_RESERVE_W), detail=True)
    result = bounded["constraints"]["thermal"]
    grid = result["power_delivery"]
    assert result["max_active_pre_grid_static_w"] == pytest.approx(thermal["max_active_pre_grid_static_w"])
    assert result["grid_transport_bound"]["w_per_rank"] == pytest.approx(outside_w)
    supplied_w = peak_w + outside_w
    assert grid["dc_drop_check_v"] == pytest.approx(peak_grid_drop_v(grid, supplied_w))
    board_w = peak_w + grid_loss_w(grid, supplied_w)
    assert result["board_power_w_per_rank"] == pytest.approx(board_w)
    # The reserve and the routed bound are drawn once, on top of their grid loss.
    required_w = board_w + outside_w
    assert result["board_cap_required_w_per_rank"] == pytest.approx(required_w)

    # The stage-average placed drop already carries the bound; the kernel peak omitted it.
    omitted_drop = max(grid["worst_grid_peak_drop_v"], peak_grid_drop_v(grid, peak_w))
    assert omitted_drop < grid["dc_drop_check_v"]
    tight = deepcopy(config)
    tight["hardware"]["power_delivery"]["max_dc_drop_fraction"] = (
        (omitted_drop + grid["dc_drop_check_v"]) / 2 / grid["vdd_v"])
    rejected = evaluate_config(_with_transport(tight, routed_w, SERVING_RESERVE_W))
    assert rejected["constraints"]["thermal"]["power_delivery"]["dc_drop_status"] == "over budget"
    assert "kernel drop bound" in rejected["constraints"]["thermal"]["grid_limit_failure"]
    assert rejected["results"]["feasible"] is False
    # Without the bound the same budget holds, so the regression is the bound alone.
    assert evaluate_config(tight)["constraints"]["thermal"]["power_delivery"]["dc_drop_status"] == "within budget"

    omitted_required_w = peak_w + grid_loss_w(grid, peak_w) + SERVING_RESERVE_W
    assert omitted_required_w < required_w
    capped = _with_transport(config, routed_w, SERVING_RESERVE_W)
    capped["hardware"]["power_limit_w"] = (omitted_required_w + required_w) / 2
    capped_thermal = evaluate_config(capped, detail=True)["constraints"]["thermal"]
    assert _nominal(capped_thermal)["board_limit_exceeded"] is True
    if capped_thermal["board_limit_exceeded"] is False:
        assert capped_thermal["board_cap_required_w_per_rank"] <= capped["hardware"]["power_limit_w"]


def test_uneven_network_peak_drop_and_cap_carry_routed_endpoints(uniform_solve, tmp_path):
    config = _exchange_config(tmp_path, "step", ([0, 1],))
    # Without a routed bound the uneven ranks stay an explicit gap, not a qualified grid.
    unknown = evaluate_config(config)
    assert "uneven package-network traffic needs rank-local loads" in str(unknown)
    assert unknown["results"]["feasible"] is None

    rows = {}
    for routed_w in (0.5, 2.0):
        thermal = evaluate_config(_with_transport(config, routed_w))["constraints"]["thermal"]
        assert thermal["package_network_heat_envelope"]["peak_w_per_rank"] > (
            thermal["package_network_heat_envelope"]["average_w_per_rank"])
        rows[routed_w] = thermal
    delivery = rows[0.5]["power_delivery"]
    vdd, drop_ohm = delivery["vdd_v"], delivery["peak_drop_ohm"]
    # The busiest rank's pre-grid load is the same for both bounds; each drop adds only its own bound.
    peak_w = {routed_w: row["power_delivery"]["dc_drop_check_v"] * vdd / drop_ohm - routed_w
              for routed_w, row in rows.items()}
    assert peak_w[0.5] == pytest.approx(peak_w[2.0])
    for routed_w, row in rows.items():
        load_w = peak_w[0.5]
        assert row["power_delivery"]["dc_drop_check_v"] > row["power_delivery"]["worst_grid_peak_drop_v"]
        board_w = load_w + grid_loss_w(delivery, load_w + routed_w)
        assert row["board_power_w_per_rank"] == pytest.approx(board_w)
        assert row["board_cap_required_w_per_rank"] == pytest.approx(board_w + routed_w)

    routed_w, load_w = 2.0, peak_w[0.5]
    bounded = rows[routed_w]["power_delivery"]
    omitted_drop = max(bounded["worst_grid_peak_drop_v"], peak_grid_drop_v(bounded, load_w))
    assert omitted_drop < bounded["dc_drop_check_v"]
    tight = deepcopy(config)
    tight["hardware"]["power_delivery"]["max_dc_drop_fraction"] = (omitted_drop + bounded["dc_drop_check_v"]) / 2 / vdd
    rejected = evaluate_config(_with_transport(tight, routed_w))
    assert rejected["constraints"]["thermal"]["power_delivery"]["dc_drop_status"] == "over budget"
    assert rejected["results"]["feasible"] is False

    omitted_required_w = load_w + grid_loss_w(bounded, load_w)
    required_w = rows[routed_w]["board_cap_required_w_per_rank"]
    assert omitted_required_w < required_w
    capped = _with_transport(config, routed_w)
    capped["hardware"]["power_limit_w"] = (omitted_required_w + required_w) / 2
    capped_thermal = evaluate_config(capped, detail=True)["constraints"]["thermal"]
    assert _nominal(capped_thermal)["board_limit_exceeded"] is True


def test_derived_pad_grid_peak_loss_and_cap_carry_routed_endpoints(uniform_solve):
    config = yaml.safe_load((EXAMPLE.parent / "packaging" / "hybrid_bond_3d.yaml").read_text())
    config["workload"] = {"model": str(EXAMPLE.with_name("causal_attention.json"))}
    config.pop("options")
    config["hardware"].pop("power_limit_w")
    config["hardware"]["power_limit_scope"] = "kernel"
    config["hardware"]["thermal"]["model"] = "hotspot"
    config["hardware"]["asserted"] = {
        "links.hbm_attachment.leakage_w_per_lane": {
            "value": 1e-4, "source": "Test input: HBM endpoint standby for the pad-field fixture.",
            "scope": "links.hbm_attachment"},
        "memory.hbm.leakage_w": {
            "value": 1, "source": "Test input: HBM device standby for the pad-field fixture.", "scope": "memory.hbm"},
    }
    plain = evaluate_config(config)["constraints"]["thermal"]
    grids = plain["pdn_grid_loss"]
    assert set(grids) == {"logic", "sram_die"}

    def board_at(load_w, routed_w):
        return load_w + math.fsum(grid_loss_w(row, load_w + routed_w) for row in grids.values())

    # Invert the unbounded kernel bound for its pre-grid load.
    low, high = 0.0, plain["board_power_w_per_rank"]
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if board_at(middle, 0.0) < plain["board_power_w_per_rank"] else (low, middle)
    load_w = (low + high) / 2
    assert board_at(load_w, 0.0) == pytest.approx(plain["board_power_w_per_rank"])

    routed_w = 0.25 * load_w
    bounded = evaluate_config(_with_transport(config, routed_w), detail=True)["constraints"]["thermal"]
    assert bounded["max_active_pre_grid_static_w"] == pytest.approx(plain["max_active_pre_grid_static_w"])
    assert bounded["board_power_w_per_rank"] == pytest.approx(board_at(load_w, routed_w))
    required_w = board_at(load_w, routed_w) + routed_w
    assert bounded["board_cap_required_w_per_rank"] == pytest.approx(required_w)

    omitted_required_w = board_at(load_w, 0.0)
    assert omitted_required_w < required_w
    capped = _with_transport(config, routed_w)
    capped["hardware"]["power_limit_w"] = (omitted_required_w + required_w) / 2
    capped_thermal = evaluate_config(capped, detail=True)["constraints"]["thermal"]
    assert _nominal(capped_thermal)["board_limit_exceeded"] is True


def test_idle_rank_cap_counts_the_reserve_once(uniform_solve):
    config = yaml.safe_load(EXAMPLE.read_text())
    config["workload"]["model"] = str(EXAMPLE.with_name("causal_attention.json"))
    config["hardware"]["system"].update(packages=4, between={
        "attachment": "test_board_transport", "host": "logic", "lanes": 8,
        "lane_gbps": 45, "links_per_chip": 2, "topology": "ring",
        "source": "Test fixture for installed but idle packages.",
    })
    config["hardware"]["asserted"] = {"links.fabric_between.leakage_w_per_lane": {
        "value": 0.01, "source": "Test input: standby for the idle-package fixture.", "scope": "links.fabric_between",
    }}
    config["hardware"].pop("power_limit_w", None)
    routed_w = 0.75
    thermal = evaluate_config(_with_transport(config, routed_w, SERVING_RESERVE_W))["constraints"]["thermal"]
    assert thermal["max_idle_static_w"] > 0
    assert thermal["board_power_w_per_rank"] >= thermal["max_idle_static_w"]
    assert thermal["grid_transport_bound"]["w_per_rank"] == pytest.approx(routed_w + SERVING_RESERVE_W)
    assert thermal["board_cap_required_w_per_rank"] == pytest.approx(
        thermal["board_power_w_per_rank"] + routed_w + SERVING_RESERVE_W)



def test_scheduled_grid_peak_counts_the_bound_once():
    delivery = {"vdd_v": 1.0, "loop_resistance_ohm": 0.01, "peak_drop_ohm": 0.02, "die": "logic"}
    targets = {"host:logic": {0: {"logic0": 1, "adapter0": 1}, 1: {"logic1": 2}}}
    bounded = PlacedGrid(delivery, targets, transport_w=2.0)
    standby = {"logic0": 1.0, "logic1": 1.0}
    pulse = {"logic0": 4.0}
    # One 0.5 s pulse of 8 W on rank 0 over a 1 s stage: mean 4 W, peak 8 W of placed dynamic load.
    schedule = ScheduledGrid(bounded, 1.0, [(0.0, 0.5, pulse)], 2)
    load = {block: standby.get(block, 0.0) + pulse.get(block, 0.0) for block in ("logic0", "adapter0", "logic1")}
    heat = bounded(load)
    total = {block: load[block] + heat[block] for block in load}
    rows = bounded.summarize(total, heat, pulse)
    schedule.summarize(rows)
    # Rank 0: 1 W standby + 2 W outside bound + 8 W peak pulse. The bound appears once.
    assert rows[0]["pre_grid_load_w"] == pytest.approx(1 + 2 + 4)
    assert rows[0]["scheduled_peak_grid_loss_w"] == pytest.approx(grid_loss_w(delivery, 1 + 2 + 8))
    assert rows[0]["grid_peak_drop_v"] == pytest.approx(peak_grid_drop_v(delivery, 1 + 2 + 8))
    assert rows[1]["scheduled_peak_grid_loss_w"] == pytest.approx(grid_loss_w(delivery, 1 + 2))
