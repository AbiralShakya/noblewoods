"""Thermal package geometry, ledger, and operating-point checks."""
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest

from noblewoods.backends import hotspot
from noblewoods.cli import main
from noblewoods.design import _hardware, _load_design_hardware, evaluate_config
from noblewoods.spec import load_yaml
from noblewoods.thermal import _MESH_SCREEN_C, PackageThermal
from noblewoods.thermal_leakage import at_temperature, balance, normalized_upper_curve, sram_curve

pytestmark = pytest.mark.usefixtures("hotspot_default")


ROOT = Path(__file__).resolve().parents[1]
CAUSAL_ATTENTION = ROOT / "examples/design/causal_attention.yaml"


@pytest.fixture
def single_hbm_package_attention():
    config = load_yaml(CAUSAL_ATTENTION)
    config["workload"]["model"] = str(CAUSAL_ATTENTION.with_suffix(".json"))
    # The stock logic die, its two HBM stacks and the power-producing workload
    # fit on one package. Idle packages have separate occupancy witnesses.
    config["hardware"] = {"extends": "fabric_hbm", "system": {"packages": 1, "between": None}}
    return config


def _package(ref):
    hw = _load_design_hardware(_hardware(ref, ROOT))
    return PackageThermal(hw, link_die_fraction=hw.meta["thermal_attribution"]["link_die_fraction"])


def test_separate_carrier_and_hbm_instances_conserve_power():
    thermal = _package("fabric_hbm_hybrid_cache")
    stack, blocks, ranks = thermal.geometry
    assert ranks == 1
    levels = thermal.hw.meta["fabric"]["memory"]
    hbm = next(row for row in levels if thermal.hw.meta["fabric"]["memory"][row]["instances"] == 2)
    # 2d16019c: an HBM stack uses its device count, 12 dice for hbm3_12high (JESD238A), not the 8-slice default.
    assert sum(f"memory:{hbm}" in row["inputs"] for row in blocks.values()) == 2 * 12
    carrier = next(die for die in thermal.hw.meta["fabric"]["dies"] if die["role"] == "io")
    assert sum(row["area_mm2"] for row in blocks.values() if row["die"] == carrier["name"]) == pytest.approx(carrier["area_mm2"])
    power = {f"memory:{hbm}": 8.0, "link:carrier_bond": 6.0, f"compute:{thermal.hw.compute[0].name}": 5.0}
    on, off = thermal.place(power)
    assert sum(on.values()) + sum(off.values()) == pytest.approx(sum(power.values()))
    rendered = hotspot.render_inputs(stack, on)["power.ptrace"].splitlines()[1]
    assert sum(map(float, rendered.split())) == pytest.approx(sum(on.values()), rel=1e-8)
    with pytest.raises(hotspot.StackError, match="no physical destination"):
        thermal.place({"unowned": 1.0})


def test_installed_idle_rank_still_heats_the_package():
    compiled = _package("fabric_hbm_in_package")
    thermal = PackageThermal(compiled.hw, active_ranks=1)
    unit = f"compute:{thermal.hw.compute[0].name}"
    on, off = thermal.place({unit: 5.0, f"static:{unit}": 2.0})
    _, blocks, _ = thermal.geometry
    watts = {rank: sum(on[key] for key, block in blocks.items() if block["rank"] == rank) for rank in (0, 1)}
    assert watts == pytest.approx({0: 7.0, 1: 2.0})
    assert not off


def test_floorplan_outline_and_device_positions_change_map():
    def plan(file):
        return _package({"extends": "fabric_hbm", "floorplan": f"examples/floorplans/{file}.yaml"})

    first, second = plan("hbm"), plan("hbm_poor")
    stack, _, _ = first.geometry
    assert stack.width_m * 1000 == pytest.approx(810 / 13)
    assert stack.height_m * 1000 == pytest.approx(26)
    assert hotspot.render_inputs(stack, dict.fromkeys(stack.power_keys(), 0.0)) != hotspot.render_inputs(
        second.geometry[0], dict.fromkeys(second.geometry[0].power_keys(), 0.0))


def test_fixed_point_uses_reference_once_and_distinguishes_domain_limits():
    curve, _ = sram_curve()
    reference = 50.0
    assert (curve[0][0], curve[-1][0]) == (25.0, 85.0)
    assert at_temperature(sram_curve(65.0)[0], 65.0) == 1.0
    point = next(watts for temperature, watts in curve if temperature == reference)

    calls = []

    def solve(power):
        calls.append(power)
        return {"power_on_stack_w": power, "block_temperature_c": {"memory": 30 + power["memory"]}}

    terms = [("static:memory:a", "memory", 2.0, reference, curve)]
    result, leakage, details = balance(solve, {"memory": 10.0}, terms)
    assert details["status"] == "converged"
    assert details["solve_evaluations"] == len(calls)
    assert details["solve_evaluations"] + details["bracket_reuses"] == 2 * details["iterations"]
    t = result["block_temperature_c"]["memory"]
    assert leakage["static:memory:a"] == pytest.approx(2 * at_temperature(curve, t) / point, rel=1e-4)
    assert at_temperature(curve, reference) == pytest.approx(point)
    _, _, outside = balance(solve, {"memory": curve[-1][0]}, terms)
    assert outside["status"] == "outside leakage characterization"


def test_normalized_sram_envelope_bounds_each_corner_at_and_between_samples():
    typical = ((25.0, 1.0), (50.0, 2.0), (85.0, 8.0))
    higher_static = ((25.0, 6.0), (50.0, 8.0), (85.0, 16.0))
    bound = normalized_upper_curve([typical, higher_static], 50.0)
    assert bound == ((25.0, 0.75), (50.0, 1.0), (85.0, 4.0))
    for temperature in (25.0, 44.0, 50.0, 67.0, 85.0):
        for corner in (typical, higher_static):
            assert at_temperature(bound, temperature) + 1e-12 >= at_temperature(corner, temperature) / at_temperature(corner, 50.0)
    with pytest.raises(ValueError, match="outside the characterized leakage range"):
        at_temperature(bound, 85.1)


def test_leakage_bracket_handles_an_interior_minimum():
    curve = ((25.0, 2.0), (50.0, 1.0), (85.0, 4.0))
    terms = [("sram", "junction", 2.0, 50.0, curve)]
    inputs = []

    def solve(power):
        inputs.append(power["junction"])
        return {"power_on_stack_w": power, "block_temperature_c": {"junction": 47 + power["junction"]}}

    result, watts, feedback = balance(solve, {"junction": 1.0}, terms)
    assert inputs[:2] == [3.0, 9.0]
    assert feedback["status"] == "converged"
    assert result["block_temperature_c"]["junction"] == pytest.approx(50.0, abs=0.001)
    assert watts["sram"] == pytest.approx(2.0, abs=0.001)


def test_feedback_distinguishes_stable_equilibrium_from_a_no_root_control():
    inlet, resistance, alpha = 25.0, 2.0, 0.07
    curve = ((inlet, 1.0), (60.0, math.exp(alpha * (60.0 - inlet))))
    terms = [("static", "junction", 1.0, inlet, curve)]

    def solve(power):
        return {"power_on_stack_w": power,
                "block_temperature_c": {"junction": inlet + resistance * power["junction"]}}

    def residual(t, fixed):
        return inlet + resistance * (fixed + math.exp(alpha * (t - inlet))) - t

    minimum_at = inlet + math.log(1 / (resistance * alpha)) / alpha
    state, _, stable = balance(solve, {"junction": 2.0}, terms)
    equilibrium = state["block_temperature_c"]["junction"]
    assert stable["status"] == "converged"
    assert abs(residual(equilibrium, 2.0)) < 0.001
    assert equilibrium < minimum_at  # The local feedback gain is below unity.

    assert residual(minimum_at, 10.0) > 0  # The global convex minimum has no root.
    _, _, unqualified = balance(solve, {"junction": 10.0}, terms)
    assert unqualified["status"] == "outside leakage characterization"


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_hotspot_default_reconciles_final_energy(single_hbm_package_attention):
    result = evaluate_config(single_hbm_package_attention)
    detail = result["constraints"]["thermal"]
    assert detail["model"] == "hotspot"
    assert detail["grid"] == [32, 32]
    assert detail["power_map_power_w_per_package"] == pytest.approx(detail["ledger_power_w_per_package"])
    ledger = detail["energy_balance"]
    assert ledger["report_j_per_rank"] == pytest.approx(sum(result["constraints"]["energy_j_per_rank"].values()))
    assert detail["leakage_feedback"]["status"] == "converged"
    assert ledger["report_j_installed"] == pytest.approx(ledger["report_j_per_rank"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_hotspot_default_leaves_low_junction_budget_unqualified(single_hbm_package_attention, tmp_path, capsys):
    # 34 C lies within the mesh screen of the 32x32 junction estimate, so the package is solved again on 64x64.
    single_hbm_package_attention["hardware"]["thermal"] = {"tj_max_c": {"*": 34}}
    design = tmp_path / "design.json"
    design.write_text(json.dumps(single_hbm_package_attention))
    output = tmp_path / "result.json"
    assert main(["design", str(design), "--json-out", str(output)]) == 2
    console = capsys.readouterr()
    assert "Traceback" not in console.out + console.err
    limited = json.loads(output.read_text())
    assert not limited["results"]["feasible"]
    thermal = limited["constraints"]["thermal"]
    # The 64x64 package solve takes about 133 s of the 180 s assessment budget, so the leakage balance on the
    # refined mesh cannot finish; the design is left unqualified with the reason instead of a solver crash.
    assert thermal["status"] == "qualification budget exhausted", thermal.get("reason")
    # The time budget, not the solver's address-space limit, ends the assessment.
    # The budget is charged in projected solver seconds (deterministic), so the reason names the next solve
    # and the projected time left, never an elapsed-time deadline.
    assert re.fullmatch(r"HotSpot: qualification budget exhausted: the next [\d,]+-cell solve( of \d+ steps)? "
                        r"is projected at \S+ s and \S+ s of projected solver time remain", thermal["reason"]), thermal["reason"]
    assert "address space" not in thermal["reason"]
    first, = thermal["mesh_history"]
    assert first["grid"] == [32, 32] and abs(first["margin_c"]) <= _MESH_SCREEN_C
    assert f"HotSpot thermal   {thermal['status']}" in console.err and thermal["reason"] in console.err


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_hotspot_rejects_inlet_above_junction_budget_at_zero_load():
    thermal = _package("fabric_hbm")
    count = thermal.geometry[2]
    hw = thermal.hw
    cooler = PackageThermal(replace(hw, thermal=replace(hw.thermal, ambient_c=90.0)))
    state = cooler.assess({})
    assert state["status"] == "over junction limit"
    assert state["grid"] == [32, 32]
    assert state["margin_c"] == pytest.approx(-5.0, abs=0.02)
    assert state["package_ranks"] == count


def test_inline_null_legacy_density_and_physical_spec_share_the_default():
    from noblewoods.backends import chosen_backend
    from noblewoods.spec import ThermalSpec

    hw = _package("fabric_hbm").hw
    raw = load_yaml(ROOT / "noblewoods/presets/hw/fabric_hbm.yaml")
    raw["thermal"]["model"] = None
    for candidate in (_package(raw).hw, _package({"extends": "fabric_hbm", "thermal": {"model": None}}).hw,
                      replace(hw, meta={}, thermal=ThermalSpec())):
        assert chosen_backend(candidate, "thermal", {"thermal": "w_per_mm2"}) == "hotspot"
    # A declared power-density model is the user's choice and selects that backend.
    declared = replace(hw, meta={}, thermal=ThermalSpec(model="w_per_mm2"))
    assert chosen_backend(declared, "thermal") == "w_per_mm2"

    from noblewoods.evaluate import evaluate
    from noblewoods.run import ModelSource

    workload = ModelSource(str(ROOT / "examples/design/causal_attention.json")).workload(None)
    direct = replace(hw, meta={}, thermal=ThermalSpec())
    result = evaluate(direct, workload, mapper="analytic", exclude_terms=("thermal",))
    assert result.thermal_detail["status"] == "counterfactual: thermal excluded"


def test_lateral_hbm_is_bonded_to_interposer_in_carrier_stack():
    package = _package("fabric_hbm_hybrid_cache")
    stack, _, _ = package.geometry
    x, y = 0.022, 0.004
    attach = stack.layers[1]
    assert attach.name == "interposer_attach"
    assert any(r.material == "oxide" and r.x_m <= x < r.x_m + r.w_m and r.y_m <= y < r.y_m + r.h_m
               for r in attach.regions)
    under_base_um = 0.0
    for layer in stack.layers:
        region = next((r for r in layer.regions if r.x_m <= x < r.x_m + r.w_m and r.y_m <= y < r.y_m + r.h_m), None)
        if region is not None and region.keys:
            assert under_base_um == pytest.approx(package.values["interposer_um"] + package.values["bond_um"]
                                                  + package.values["beol_um"])
            break
        under_base_um += layer.thickness_m * 1e6
    else:
        pytest.fail("HBM has no device plane above its interposer attach")


def test_hybrid_carrier_sits_on_logic_independent_of_lateral_hbm_height():
    package = _package("fabric_hbm_hybrid_cache")
    stack, blocks, _ = package.geometry
    values = package.values
    carrier_plane = (values["interposer_um"] + 2 * values["bond_um"]
                     + values["thinned_die_um"] + values["beol_um"])
    height = 0.0
    for layer in stack.layers:
        keys = {key for region in layer.regions for key in region.keys}
        if any(blocks[key]["die"] == "carrier" for key in keys):
            assert height == pytest.approx(carrier_plane)
            break
        height += layer.thickness_m * 1e6
    else:
        pytest.fail("The carrier has no junction plane")


def test_channel_group_heat_retains_asymmetric_instance_and_xy_placement():
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.thermal import memory_instance_shares

    package = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm.yaml"})
    level = next(m for m in package.hw.memory if m.name == "hbm")
    assert memory_instance_shares(level, LevelTraffic(read_bytes=level.channel_interleave_bytes)) == [1.0, 0.0]
    rated = replace(level, channel_interleave_bytes=None)
    org = rated.dram_timing["organization"]
    bytes_per_instance = org["burst_bytes"] * org["pseudochannels_per_instance"]
    access = LevelTraffic(read_bytes=bytes_per_instance, write_bytes=2 * bytes_per_instance)
    assert memory_instance_shares(rated, access) == [1.0, 0.0]
    assert memory_instance_shares(rated, access, read=False) == [0.5, 0.5]
    endpoint = package.endpoint("logic", "phy/hbm/0/channel_group/1")
    on, off = package.place({endpoint: 20.0, "memory:hbm/0": 8.0})
    assert not off
    stack, blocks, _ = package.geometry
    port, = package.targets[endpoint][0]
    assert on[port] == pytest.approx(20.0)
    assert all(on[k] == 0 for k, row in blocks.items() if row["die"].startswith("hbm/1/"))
    assert sum(on[k] for k, row in blocks.items() if row["die"].startswith("hbm/0/")) == pytest.approx(8.0)
    region = next(r for layer in stack.layers for r in layer.regions if port in r.keys)
    # The PHY region keeps the declared 1.35 mm floorplan depth (examples/floorplans/hbm.yaml), not 1.0 mm.
    assert (1000 * region.x_m, 1000 * region.w_m) == pytest.approx((15.0, 1.35))
    shifted = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm_poor.yaml"})
    shifted_port, = shifted.targets[shifted.endpoint("logic", "phy/hbm/0/channel_group/1")][0]
    shifted_region = next(r for layer in shifted.geometry[0].layers for r in layer.regions if shifted_port in r.keys)
    assert (shifted_region.x_m, shifted_region.y_m) != (region.x_m, region.y_m)


def test_hbm_rail_rows_keep_receiver_on_host_and_charge_base_standby():
    package = _package({"extends": "fabric_hbm", "tiers": [{"name": "hbm", "stack_dice": 4}]})
    _, blocks, _ = package.geometry
    standby, _ = package.place({"static:memory:hbm": 16.0})
    base = [key for key, row in blocks.items() if row["die"].endswith("/base")]
    reads, _ = package.place({"receiver:hbm_attachment/0": 4.0})
    writes, _ = package.place({"attachment:hbm_attachment/0": 4.0})
    assert sum(standby[key] for key in base) == pytest.approx(8.0)
    assert sum(reads[key] for key in base) == 0
    assert sum(writes[key] for key in base) == pytest.approx(2.0)
    assert all(sum(power.values()) == pytest.approx(total)
               for power, total in ((standby, 16.0), (reads, 4.0), (writes, 4.0)))
    assert sum(row["die"].startswith("hbm/0/die/") for row in blocks.values()) == 4


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_named_cooler_changes_boundary_and_keeps_all_junctions_at_zero_watts(compact_package_mesh):
    package = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm.yaml",
                        "cooling": {"cooler": "air_hotspot_ref_lid80"},
                        "thermal": {"ambient_c": 46.0, "tj_max_c": {"logic": 100, "*": 45}}})
    stack, _, _ = package.geometry
    result = package.assess({})
    assert stack.cooling.name == "air_hotspot_ref_lid80"
    assert result["status"] == "over junction limit"
    assert result["margin_c"] == pytest.approx(-1.0, abs=0.01)
    assert set(result["tj_c"]) == set(result["tj_max_c"])


def test_unqualified_graph_cannot_publish_stage_rate():
    from types import SimpleNamespace
    from noblewoods.serving import _finish

    hw = _package("fabric_hbm").hw
    pool = SimpleNamespace(hardware=hw, replicas=1)
    stage = {"name": "shared", "pool": "shared", "phase": "decode", "calls_per_request": 2,
             "service_seconds_per_request": 2.0, "energy_j_per_request": 3.0, "active_ranks": 1,
             "feasible": True, "infeasibility_reasons": [],
             "constraints": {"thermal": {"status": "counterfactual: thermal policy ignore"}}}
    result = _finish("sequential", [stage], [], 2, {"shared": pool}, {}, ())
    assert result["results"]["feasible"] is None
    assert result["results"]["tokens_per_s"] is None
    assert result["results"]["nominal_tokens_per_s"] == 1
    assert result["thermal"]["status"] == "unqualified joint schedule"


def test_installed_heat_includes_partial_and_fully_idle_packages(monkeypatch):
    package = _package("fabric_hbm_in_package")
    package = PackageThermal(replace(package.hw, system=replace(package.hw.system, chips=6)), active_ranks=3)

    def assess(power, active):
        idle = (2 - active) * 2.0
        return {"status": "within modeled junction limit", "margin_c": 50.0 - active,
                "leakage_w_per_rank": {}, "max_active_static_w": 2.0,
                "power_map_power_w_per_package": 7.0 * active + idle,
                "installed_idle_peer_power_w": idle}

    monkeypatch.setattr(package, "_assess_package", assess)
    out = package.assess({})
    assert out["installed_idle_power_w"] == 6.0
    assert out["installed_mapped_power_w"] == 27.0
    assert [row["active_ranks_per_package"] for row in out["package_occupancy"]] == [2, 1, 0]


def test_shared_clock_search_handles_cold_and_outside_curve_as_distinct_points():
    from noblewoods.thermal import select_operating_point

    def assess(_, factor):
        return {"status": "outside leakage characterization" if factor > 0.0625 else "within modeled junction limit",
                "board_limit_exceeded": False}

    f, schedule, result = select_operating_point(lambda x: ("schedule", x), assess, ("schedule", 1.0),
                                                floor=None, policy="throttle")
    assert f == 0.0625
    assert schedule == ("schedule", 0.0625)
    assert result["clock_domain"] == {"name": "shared", "factor": f, "binding": ["thermal limit"]}
    f, _, result = select_operating_point(lambda x: (x,), assess, (1.0,), floor=0.25, policy="throttle")
    assert f == 1
    assert result["clock_search_stop"] == "no qualified clock found within search budget"


def test_shared_clock_search_preserves_native_timeout_reason():
    from noblewoods.thermal import select_operating_point

    def assess(_, factor):
        if factor == 1.0:
            return {"status": "within modeled junction limit", "board_limit_exceeded": True}
        return {"status": "qualification budget exhausted", "board_limit_exceeded": False,
                "reason": "HotSpot did not finish within the remaining assessment time"}

    factor, _, result = select_operating_point(lambda x: x, assess, 1.0, floor=None, policy="ignore")
    assert factor == 1.0
    assert result["clock_search_stop"] == "qualification budget exhausted"
    assert result["clock_search"]["tested_factors"] == [1.0, 0.5]
    lower = result["clock_search"]["trials"][-1]
    assert lower["reason"] == "HotSpot did not finish within the remaining assessment time"
    assert "board_power_w_per_rank" not in lower


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_bonded_package_clock_search_scales_enabled_watts_and_idle_inventory(tmp_path, compact_package_mesh):
    from noblewoods.fixed_plan import capture_product
    from noblewoods.ir import Access, Op, Tensor, Workload
    from noblewoods.run import save_workload

    # A compute-bound bf16 score matmul streams its key from the bonded DRAM.
    # Its switched power is comparable to the package standby, so the clock sets the draw.
    n = 1024
    query, key, scores = (Tensor(name, cls, n * n * 2, "bf16")
                          for name, cls in (("query", "activation"), ("key", "kv_cache"), ("scores", "activation")))
    op = Op("qk", "matmul", "prefill", 2 * n ** 3, "bf16",
            (Access(query, read_bytes=query.bytes), Access(key, read_bytes=key.bytes),
             Access(scores, write_bytes=scores.bytes)), m=n, n=n, k=n)
    model = tmp_path / "scores.json"
    save_workload(Workload("scores", "prefill", 1, n, n, [op]), model)
    config = {"hardware": {"extends": "fabric_direct_dram"},
              "workload": {"model": str(model), "precision": dict.fromkeys(
                  ("weights", "activations", "kv_cache", "compute"), "bf16")},
              "placement": [{"class": "kv_cache", "level": "dram"}],
              "options": {"clock_distribution": "charged"}}

    reference = evaluate_config(config)
    reference_thermal = reference["constraints"]["thermal"]
    unconstrained, = reference_thermal["clock_search"]["trials"]
    assert unconstrained["factor"] == 1.0 and unconstrained["board_limit_exceeded"] is False
    standby_w = reference_thermal["board_static_w_per_rank"]
    nominal_w = reference_thermal["board_power_w_per_rank"]
    assert nominal_w - standby_w > standby_w / 2
    # The board limit lies halfway between the nominal standby and the nominal draw.
    limit_w = config["hardware"]["power_limit_w"] = (standby_w + nominal_w) / 2

    result, plan = capture_product(evaluate_config, config)
    constraints = result["constraints"]
    thermal = constraints["thermal"]
    nominal, selected = thermal["clock_search"]["trials"]
    assert nominal["factor"] == 1.0
    assert nominal["board_power_w_per_rank"] == pytest.approx(nominal_w)
    assert nominal["board_limit_exceeded"] is True
    assert selected["factor"] == 0.5
    assert selected["board_limit_exceeded"] is False
    assert selected["board_power_w_per_rank"] <= limit_w
    assert selected["board_static_w_per_rank"] < standby_w
    assert result["results"]["feasible"] is True
    assert constraints["bytes_moved_by_tier"]["dram"] > 0

    step = result["results"]["step_time_s"]
    assert step == pytest.approx(reference["results"]["step_time_s"] / selected["factor"])
    crossings = constraints["clock_domains"]["crossings"]
    fifo = [row for row in crossings if "enabled_dynamic_w" in row]
    assert fifo
    reference_fifo = [row for row in reference["constraints"]["clock_domains"]["crossings"] if "enabled_dynamic_w" in row]
    assert len(reference_fifo) == len(fifo)
    for row, at_nominal in zip(fifo, reference_fifo, strict=True):
        assert row["endpoints"] == at_nominal["endpoints"]
        assert at_nominal["enabled_dynamic_w"] > 0
        assert row["enabled_dynamic_w"] == pytest.approx(at_nominal["enabled_dynamic_w"] * selected["factor"])
        assert row["enabled_energy_j_per_rank"] == pytest.approx((row["enabled_dynamic_w"] + row["leakage_w"]) * step)
    occupancy = {row["active_ranks_per_package"]: row for row in thermal["package_occupancy"]}
    assert occupancy[1]["packages"] == 1
    assert occupancy[0]["packages"] == 3
    assert 0 < occupancy[0]["idle_w_per_package"] <= thermal["board_static_w_per_rank"]
    balance = thermal["energy_balance"]
    assert balance["installed_idle_j"] == pytest.approx(3 * occupancy[0]["idle_w_per_package"] * step)
    assert balance["report_j_installed"] == pytest.approx(balance["mapped_stage_j_installed"])

    replay = plan.replay(view="fixed_clock")
    replay_constraints = replay["constraints"]
    replay_thermal = replay_constraints["thermal"]
    assert replay_thermal["clock_search"]["tested_factors"] == [selected["factor"]]
    assert replay_thermal["board_limit_exceeded"] is False
    assert replay["results"]["feasible"] is True
    assert replay["results"]["step_time_s"] == pytest.approx(step)
    assert replay_thermal["board_power_w_per_rank"] == pytest.approx(selected["board_power_w_per_rank"])
    assert replay_thermal["board_static_w_per_rank"] == pytest.approx(selected["board_static_w_per_rank"])
    assert replay_thermal["package_occupancy"] == thermal["package_occupancy"]
    assert replay_thermal["energy_balance"] == pytest.approx(balance)
    replay_clocks = replay_constraints["clock_domains"]
    assert replay_clocks["crossings"] == crossings
    assert (replay_clocks["distribution"]["charged_energy"]
            == constraints["clock_domains"]["distribution"]["charged_energy"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_cold_board_power_checks_actual_leakage_before_refusing(tmp_path, monkeypatch, capsys, compact_package_mesh):
    import json
    from noblewoods.cli import main
    from noblewoods.spec import load_yaml

    path = ROOT / "examples/design/causal_attention.yaml"
    config = load_yaml(path)
    config["workload"]["model"] = str(path.with_suffix(".json"))
    config["hardware"] = {"extends": "fabric_hbm", "thermal": {"ambient_c": 26.0}}
    control = evaluate_config(config)["constraints"]["thermal"]["board_power_w_per_rank"]
    config["hardware"]["power_limit_w"] = control + 0.02
    result = evaluate_config(config)
    thermal = result["constraints"]["thermal"]
    assert result["results"]["feasible"] is True
    assert thermal["operating_clock_factor"] == 1.0
    assert thermal["board_power_w_per_rank"] == pytest.approx(control)

    monkeypatch.setattr("noblewoods.thermal._MAX_CLOCK_TRIALS", 1)
    config["hardware"]["power_limit_w"] = thermal["board_static_w_per_rank"] - 0.02
    cfg, receipt = tmp_path / "design.json", tmp_path / "result.json"
    cfg.write_text(json.dumps(config))
    assert main(["design", str(cfg), "--offline", "--json-out", str(receipt)]) == 2
    err = capsys.readouterr().err
    assert "operating point unverified after clock search" in err
    assert "no qualified clock found within search budget | shared domain tested x1" in err
    # The cap sits below the temperature-adjusted static power, so static power alone refuses it.
    assert "temperature-adjusted static power is" in err
    assert "board limit at the tested shared clock x1" in err
    trial = json.loads(receipt.read_text())["constraints"]["thermal"]
    assert trial["operating_point_qualification"] == "unverified search"
    assert trial["board_static_w_per_rank"] >= config["hardware"]["power_limit_w"]


def test_zoned_wafer_conserves_edge_gateway_and_remote_heat():
    import io

    from noblewoods.cli import _print_thermal_constraints
    from noblewoods.thermal_wafer import WaferThermal, compile_zones

    hw = _package("fabric_wafer_sram").hw
    wafer = WaferThermal(hw, active_ranks=hw.system.chips, link_die_fraction=0.75)
    nodes = list(wafer.zones)
    left, right = nodes[:2]
    row = f"stitch:{left}:{right}"
    powers = {row: 6.0, "collective:between": 8.0}
    reticles, remote = wafer.place(powers)
    assert reticles[left][row] == reticles[right][row] == 3.0
    assert reticles[wafer.stitch["gateway"]]["collective:between"] == 6.0
    assert remote == {"collective:between": 2.0}
    wafer.zones = {node: {key: value for key, value in zone.items() if key != "source_tiles_per_reticle"}
                   for node, zone in wafer.zones.items()}
    result = wafer.assess(powers)
    assert result["reticle_temperature_upper_c"] == max(result["reticle_decoupled_temperature_c"].values())
    assert "junction_temperature_upper_c" not in result
    assert "margin_c" not in result
    assert "tj_c" not in result
    assert result["power_map_power_w_per_package"] == 14
    assert "wafer" in result["status"]
    console = io.StringIO()
    _print_thermal_constraints({"thermal": result}, file=console)
    assert "Reticle node upper envelope" in console.getvalue()
    assert "Margin" not in console.getvalue()
    with pytest.raises(ValueError, match="every installed reticle"):
        compile_zones([wafer.zones[left]], wafer.stitch)


def test_mesh_disagreement_cannot_approve_a_near_threshold():
    package = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm.yaml"})
    on, _ = package.place({package.endpoint("logic", "phy/hbm/0/channel_group/1"): 20.0})
    stack, _, _ = package.geometry

    def solve(power, *, stack_override=None):
        grid = (stack_override or stack).grid_rows
        peak = {stack.grid_rows: 48.0, 2 * stack.grid_rows: 51.0, 4 * stack.grid_rows: 54.0}[grid]
        result = {"grid": [grid, grid], "tj_c": {"logic": peak}, "tj_max_c": {"logic": 52.0},
                  "limiting": "logic", "margin_c": 52.0 - peak, "block_temperature_c": {}}
        return {**result, "power_on_stack_w": dict(power)}

    package.solve = solve
    detail = package.assess({package.endpoint("logic", "phy/hbm/0/channel_group/1"): 20.0})
    assert sum(on.values()) == 20.0
    assert detail["status"] == "mesh-sensitive junction limit"
    assert len(detail["mesh"]["history"]) == 3
    assert detail["margin_c"] == -2.0


def test_generated_solver_resolves_physical_plates_and_preserves_source_coordinates():
    from noblewoods.thermal_stack import explicit_package_plates

    package = _package({"extends": "fabric_hbm", "floorplan": "examples/floorplans/hbm.yaml"})
    original, blocks, _ = package.geometry
    stack, (x_offset, y_offset) = explicit_package_plates(original)
    assert stack.width_m == stack.height_m == original.cooling.sink_side_m
    assert stack.layers[-2].thickness_m == original.cooling.spreader_thickness_m
    assert stack.layers[-1].thickness_m == original.cooling.sink_thickness_m
    assert stack.cooling.r_convec_k_per_w == original.cooling.r_convec_k_per_w
    assert stack.cooling.sink_thickness_m < stack.layers[-1].thickness_m
    for before, after in zip(original.layers, stack.layers):
        shifted = {key: r for r in after.regions for key in r.keys}
        for region in before.regions:
            for key in region.keys:
                assert shifted[key].x_m - x_offset == pytest.approx(region.x_m)
                assert shifted[key].y_m - y_offset == pytest.approx(region.y_m)
                assert shifted[key].area_m2 == region.area_m2
    assert set(stack.power_keys()) == set(blocks)


def test_hbm_rail_envelope_refines_even_when_nominal_margin_is_large():
    package = _package("fabric_hbm")
    stack, _, _ = package.geometry

    def solve(power, *, stack_override=None):
        grid = (stack_override or stack).grid_rows
        peak = 40.0 if sum(power.values()) < 20.0 else {1: 84.0, 2: 86.0, 4: 87.0}[grid / stack.grid_rows]
        result = {"grid": [grid, grid], "tj_c": {"logic": peak}, "tj_max_c": {"logic": 85.0},
                  "limiting": "logic", "margin_c": 85.0 - peak, "block_temperature_c": {}}
        return {**result, "power_on_stack_w": dict(power)}

    package.solve = solve
    detail = package.assess({"static:memory:hbm": 16.0})
    assert detail["power_map_power_w_per_package"] == pytest.approx(16.0)
    assert detail["margin_c"] == 45.0
    assert detail["hbm_rail_envelope"]["margin_c"] == -2.0
    assert detail["hbm_rail_envelope"]["grid"] == [4 * stack.grid_rows] * 2
    assert detail["status"] == "unqualified DRAM rail allocation"


def test_coupled_sensitivity_reports_each_declared_perturbation_and_budget():
    import io

    from noblewoods.cli import _print_thermal_constraints

    package = _package("fabric_hbm")
    result = {"status": "within modeled junction limit", "margin_c": 40.0, "limiting": "logic", "ambient_c": 35.0,
              "operating_clock_factor": 1.0, "leakage_feedback": {"status": "converged"},
              "power_on_stack_w": {"logic": 4.0}, "power_off_stack_w": {}}

    def replay(model):
        return {"status": "within modeled junction limit", "margin_change_c": 35.0 - model.values["ambient_c"],
                "rate_change_fraction": -0.1, "installed_stage_energy_j": 2e-9}

    assumptions = package.assumptions(result, replay=replay)
    assert all(len(row["sensitivity_cases"]) == len(row["perturbation_values"]) for row in assumptions.values())
    console = io.StringIO()
    _print_thermal_constraints({"thermal": {**result, "default_assumptions": assumptions}}, file=console)
    assert "Replay 36 | within modeled junction limit | margin -1 C | throughput -10.00% | installed stage energy 2e-09 J" in console.getvalue()

    package.budget = hotspot.SolverBudget(0)
    exhausted = package.assumptions(result, replay=lambda model: pytest.fail("replay exceeded the budget"))
    assert all(case["status"] == "qualification budget exhausted"
               for row in exhausted.values() for case in row["sensitivity_cases"])
    assert package.assumptions(result, replay=replay, extended_budget=True) == assumptions


def test_generic_sensitivity_reuses_the_thermal_budget_and_withholds_unqualified_slopes(monkeypatch):
    from types import SimpleNamespace

    from noblewoods.evaluate import sensitivity

    hw = _package("fabric_hbm").hw
    base = SimpleNamespace(feasible=True, tokens_per_s=10.0, tokens_per_j=2.0,
                           summary=lambda: {"tokens_per_j": 2.0})
    budget = hotspot.SolverBudget(60)
    calls = []

    def replay(_, __, **options):
        calls.append(options["_thermal_budget"])
        return replace_status

    replace_status = SimpleNamespace(feasible=False, tokens_per_s=12.0, tokens_per_j=3.0)
    monkeypatch.setattr("noblewoods.evaluate.evaluate", replay)
    parameter = "package.power_limit_w"
    result = sensitivity(hw, None, [parameter], _base_report=base, _budget=budget)
    assert calls == [budget, budget]
    assert result[parameter]["note"] == "a perturbed operating point is unqualified"
    assert "tokens_per_s" not in result[parameter]

    calls.clear()
    result = sensitivity(hw, None, [parameter], _base_report=base, _budget=hotspot.SolverBudget(0))
    assert result[parameter]["note"] == "thermal qualification budget exhausted"
    assert not calls


def test_invalid_hotspot_install_is_rejected_and_relative_path_is_resolved(tmp_path, monkeypatch):
    import hashlib
    import json

    executable = tmp_path / "bin/hotspot"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\necho intentional failure >&2\nexit 67\n")
    executable.chmod(0o755)
    manifest = tmp_path / "hotspot.json"
    data = {"tool": "reviewer-dummy", "version": "7.0", "tag": "v7.0", "make_flags": "SUPERLU=0",
            "commit": "9f92256f7a45db6057c809e94fcd224ddad9157a",
            "packages": {}, "patches": [{"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                        for path in (ROOT / "third_party/hotspot/patches").glob("*.patch")],
            "binaries": {"hotspot": {"sha256": hashlib.sha256(executable.read_bytes()).hexdigest(), "patched": True}}}
    manifest.write_text(json.dumps(data))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NOBLEWOODS_HOTSPOT", "bin/hotspot")
    with pytest.raises(hotspot.HotSpotNotInstalled, match="supported build"):
        hotspot.find_binary()
    manifest.write_text(json.dumps({**data, "tool": "HotSpot", "make_flags": "SUPERLU=1"}))
    assert hotspot.find_binary()[0] == executable
    with pytest.raises(hotspot.HotSpotRunError, match="exit 67.*intentional failure"):
        hotspot.run_hotspot({})


def test_guide_references_live_thermal_artifacts():
    guide = (ROOT / "docs/backends/HOTSPOT.md").read_text()
    assert "tier_convergence.json" not in guide
    assert "proposed spec additions" not in guide
    assert "options.exclude_terms" in guide
    assert (ROOT / "data/hotspot/convergence.json").is_file()


def test_unknown_limit_is_reported_before_any_solver_call(monkeypatch):
    package = _package({"extends": "fabric_hbm", "thermal": {"tj_max_c": {"unowned": 85}}})
    monkeypatch.setattr(hotspot, "steady_state", lambda *_args, **_kw: pytest.fail("solver must not run"))
    with pytest.raises(hotspot.StackError, match="thermal.tj_max_c: unknown.*unowned"):
        package.assess({})


def test_budget_exhaustion_has_its_own_unqualified_status(monkeypatch):
    package = _package("fabric_hbm")
    monkeypatch.setattr("noblewoods.thermal._MAX_SOLVER_CELLS", 1)
    result = package.assess({})
    assert result["status"] == "qualification budget exhausted"
    assert result["grid_evaluations"] == 0


def test_serving_adapter_heat_already_charged_to_idle_ranks_is_counted_once():
    from types import SimpleNamespace
    from noblewoods.serving import _finish

    hw = _package("fabric_hbm_in_package").hw
    hw = replace(hw, system=replace(hw.system, chips=2), meta={**hw.meta, "serving_adapter_idle_w": {"edge": 2.0}})
    pool = SimpleNamespace(hardware=hw, replicas=1)
    stage = {"name": "call", "pool": "shared", "phase": "decode", "calls_per_request": 1.0,
             "service_seconds_per_request": 1.0, "energy_j_per_request": 4.0, "active_ranks": 1,
             "feasible": True, "infeasibility_reasons": [],
             "constraints": {"energy_j_per_rank": {"static:serving_adapter:edge": 2.0},
                             "thermal": {"status": "within modeled junction limit",
                                         "energy_balance": {"installed_idle_adapter_j": 2.0}}}}
    out = _finish("sequential", [stage], [], 1, {"shared": pool}, {}, ())
    assert out["results"]["energy_j_per_request"] == 4.0
    assert out["placed_adapter_idle"]["shared"]["in_stage_energy_j_per_request"] == 4.0
    combined = _finish("sequential", [stage], [], 1, {"shared": pool}, {}, (),
                       adapter_idle_in_stages={"shared": 2.5})
    assert combined["results"]["energy_j_per_request"] == 5.5
    assert combined["placed_adapter_idle"]["shared"]["in_stage_energy_j_per_request"] == 2.5


def test_reticle_envelope_bounds_a_conductively_coupled_two_node_case():
    from noblewoods.thermal_wafer import WaferThermal

    hw = _package("fabric_wafer_sram").hw
    wafer = WaferThermal(hw, active_ranks=hw.system.chips, link_die_fraction=1.0)
    wafer.stitch = {**wafer.stitch, "reticles": wafer.stitch["reticles"][:2]}
    a, b = list(wafer.zones)[:2]
    area = wafer.stitch["area_mm2_per_region"]
    wafer.zones = {a: {"inlet_c": 30.0, "area_resistance_k_mm2_per_w": area, "name": "inlet",
                       "local_rise_bound_k_per_w": 0.5},
                   b: {"inlet_c": 32.0, "area_resistance_k_mm2_per_w": area, "name": "outlet",
                       "local_rise_bound_k_per_w": 0.5}}
    result = wafer.assess({"collective:between": 12.0})
    # With vertical conductances 1 W/K and lateral conductance 1 W/K,
    # the coupled matrix has diagonal 2 and off-diagonal -1.
    temperatures = ((2 * 42 + 32) / 3, (42 + 2 * 32) / 3)
    assert result["reticle_temperature_upper_c"] == 42.0
    assert result["reticle_temperature_upper_c"] >= max(temperatures)
    assert result["junction_temperature_upper_c"] == 48.0
    assert result["status"] == "within modeled junction limit"


def test_stock_wafer_bank_tile_bound_contains_two_coupled_columns():
    from noblewoods.thermal_wafer import WaferThermal

    hw = _package("fabric_wafer_sram").hw
    wafer = WaferThermal(hw, active_ranks=1, link_die_fraction=1.0)
    gateway = wafer.stitch["gateway"]
    wafer.stitch = {**wafer.stitch, "compute_banks_per_region": 2,
                    "reticles": [row for row in wafer.stitch["reticles"]
                                 if f"wafer_region_{row['row']}_{row['column']}" == gateway]}
    area = wafer.stitch["area_mm2_per_region"]
    wafer.zones = {gateway: {**wafer.zones[gateway], "inlet_c": 30.0, "area_resistance_k_mm2_per_w": area}}
    result = wafer.assess({"collective:between": 12.0})
    # Temperature rises from inverting [[1.5, -1], [-1, 1.5]] against [12, 0] W.
    measured = (30.0 + 18 / 1.25, 30.0 + 12 / 1.25)
    assert result["reticle_temperature_upper_c"] == 42.0
    assert result["junction_temperature_upper_c"] == 54.0
    assert max(measured) < result["junction_temperature_upper_c"]
    assert result["junction_bound"]["tile_area_mm2"] == area / 2
    assert result["status"] == "within modeled junction limit"


def test_archived_fixture_budget_covers_unlisted_junction_at_zero_power():
    stack = hotspot.load_stack(ROOT / "physical/hotspot/stacks/tile45_3d_sram_on_top.yaml",
                               hotspot.with_cooler("air_hotspot_ref"))
    junctions = [layer.name for layer in stack.layers if layer.junction]
    override = junctions[0]
    stack = replace(stack, cooling=replace(stack.cooling, ambient_c=90.0))
    response = object.__new__(hotspot.LinearResponse)
    response.stack = stack
    response.fields = {}
    power = dict.fromkeys(stack.power_keys(), 0.0)
    assert response.max_power_scale(power, {override: 100.0, "*": 85.0}) == 0.0


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_partial_package_default_charges_installed_idle_to_delivered_efficiency():
    config = load_yaml(CAUSAL_ATTENTION)
    config["workload"]["model"] = str(CAUSAL_ATTENTION.with_suffix(".json"))
    # One interposer still has both active and idle rank placements. A second
    # interposer would exercise a separate, fully idle package boundary.
    config["hardware"] = {"extends": "fabric_hbm_in_package", "system": {"packages": 1, "between": None}}
    result = evaluate_config(config, detail=True)
    thermal = result["constraints"]["thermal"]
    ledger = thermal["energy_balance"]
    report = result["report"]
    assert thermal["grid"] == [32, 32]
    assert thermal["active_package_ranks"] == 1 and thermal["package_ranks"] == 2
    occupancy, = thermal["package_occupancy"]
    assert occupancy["packages"] == occupancy["active_ranks_per_package"] == 1
    assert 0 < occupancy["idle_w_per_package"] < occupancy["mapped_w_per_package"]
    assert ledger["installed_idle_j"] > 0
    assert ledger["report_j_installed"] == pytest.approx(ledger["report_j_per_rank"] + ledger["installed_idle_j"])
    assert report["system_energy_j"] == pytest.approx(ledger["report_j_installed"])
    assert "powered installed ranks" in result["comparison_scope"]["energy_boundary"]
    assert "scheduled shared clock" in report["model_status"]["power_limit"]["model"]
    assert report["tokens_per_j"] == pytest.approx(report["tokens_per_step"] / ledger["report_j_installed"])


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_growing_decode_heat_bound_on_production_mesh():
    from types import SimpleNamespace

    from noblewoods.serving_thermal import qualify_growing_decode

    hw = _package("fabric_hbm").hw
    logic = f"compute:{hw.compute[0].name}"
    hbm = f"memory:{next(level.name for level in hw.memory if level.dram_timing)}"
    idle = {f"static:{logic}": 1.0, f"static:{hbm}": 8.0}
    # Separate from the mapper integration test, price two known call traces:
    # 2 W throughout the first call and a 3 W HBM burst during the second.
    traces = (
        (1e-6, [(0, 1e-6, {logic: 2e-6})], idle),
        (2e-6, [(0, 0.5e-6, {hbm: 1.5e-6})], idle),
    )
    reports = [
        SimpleNamespace(seq_len=context, step_time_s=trace[0], chips=1, feasible=True,
                        thermal_policy="enforce", metric_coverage={}, options={}, thermal_detail={},
                        power_limit_w=hw.package.power_limit_w, _scheduled_heat=lambda trace=trace: trace)
        for context, trace in enumerate(traces, start=6)
    ]
    pool = SimpleNamespace(hardware=hw)
    result = qualify_growing_decode(pool, reports, 3e-6)
    assert result["status"] == "within modeled junction limit", result
    first, second = result["calls"]
    assert first["end_s"] == second["start_s"] == 1e-6
    assert second["end_s"] == pytest.approx(3e-6)
    assert result["dynamic_j_per_request"] == pytest.approx(3.5e-6)
    assert result["max_call_average_dynamic_w_per_active_rank"] == pytest.approx(2.0)
    assert result["peak_dynamic_w_per_active_rank"] == pytest.approx(3.0)
    assert "leakage over the repeated thermal cycle" in result["request_energy_unavailable_reason"]
    envelope = result["envelope"]
    rail = envelope["hbm_rail_envelope"]
    assert envelope["grid"] == rail["grid"] == [32, 32]
    assert 0 < rail["margin_c"] < envelope["margin_c"]
    assert rail["extra_bounding_w"] > 0
    assert envelope["leakage_temperature_domain_c"][f"static:{logic}"]
    active, standby = envelope["package_occupancy"]
    assert active["active_ranks_per_package"] == 1
    assert standby["active_ranks_per_package"] == 0 and standby["packages"] == 3
    assert standby["idle_w_per_package"] > sum(idle.values())
    assert envelope["installed_idle_power_w"] == pytest.approx(standby["packages"] * standby["idle_w_per_package"])

    step_board = result["board_power_upper_w_per_rank"]
    kernel_board = envelope["max_active_static_w"] + 3.0
    assert step_board < kernel_board
    limit = (step_board + kernel_board) / 2
    pool.hardware = replace(hw, package=replace(hw.package, power_limit_w=limit, power_limit_scope="kernel"))
    for report in reports:
        report.power_limit_w = limit
    refused = qualify_growing_decode(pool, reports, 3e-6)
    assert "board limit" in refused["scope"]
    assert refused["status"] == "unqualified joint schedule"
    assert refused["board_power_upper_w_per_rank"] == pytest.approx(kernel_board)

    del reports[0]._scheduled_heat
    missing = qualify_growing_decode(pool, reports, 3e-6)
    assert missing["status"] == "unqualified joint schedule" and "heat trace" in missing["scope"]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot executable is required")
def test_affine_repricing_refuses_before_starting_hotspot(monkeypatch):
    from noblewoods.evaluate import evaluate
    from noblewoods.fixed_plan import EvaluationPlan, PlanUse, ReplayUnavailable
    from noblewoods.run import ModelSource

    hw = _package("fabric_hbm").hw
    workload = ModelSource(str(ROOT / "examples/design/causal_attention.json")).workload(None)
    options = {"mapper": "analytic"}
    use = PlanUse(EvaluationPlan(hw, workload, options), "policy_resolved", True, pricing_only=True)
    monkeypatch.setattr(hotspot, "steady_state", lambda *_args, **_kw: pytest.fail("solver must not run"))
    with pytest.raises(ReplayUnavailable, match="affine rate replay cannot certify"):
        evaluate(hw, workload, **options, _fixed_plan=use)
