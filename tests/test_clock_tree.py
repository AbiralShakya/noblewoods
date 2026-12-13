"""In-domain clock H-tree: hand derivation, path sensitivity, reporting and the recorded checks."""

import json
import math
import shutil
from pathlib import Path

import pytest

from noblewoods.derivations import clock_tree as ct

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/design/clock_domains.yaml"


def test_geometry_matches_the_closed_form_h_tree():
    tech = ct.tree_tech()
    side = 2400.0
    for pairs in (1, 2, 3):
        tree = ct.htree(side, side, 4 ** pairs, tech.c_in_ff, tech)
        assert tree["levels"] == 2 * pairs
        # Root to leaf S (1 - 2^-L); total wire (3/2) S (2^L - 1) for L full H levels.
        assert tree["root_to_leaf_um"] == pytest.approx(side * (1 - 2 ** -pairs))
        assert tree["wire_um"] == pytest.approx(1.5 * side * (2 ** pairs - 1))


def test_short_two_level_tree_matches_the_hand_derivation():
    tech = ct.tree_tech()
    side, leaf = 400.0, tech.c_in_ff
    tree = ct.htree(side, side, 4, leaf, tech)
    r0, c0, g, rho, r, c, ln2 = (tech.r_unit_ohm, tech.c_in_ff, tech.gamma, tech.stage_effort, tech.r_ohm_per_um,
                                 tech.c_ff_per_um, math.log(2))
    arm = side / 4
    assert arm < tech.repeater_spacing_um
    # Level 2 (leaf level) buffer drives two arms into the leaves; level 1 drives two arms into level-2 buffers.
    k2 = max(1.0, 2 * (c * arm + leaf) / (rho * c0))
    k1 = max(1.0, 2 * (c * arm + k2 * c0) / (rho * c0))

    def stage(k, load):
        return ln2 * ((r0 / k) * (g * k * c0 + 2 * (c * arm + load)) + r * arm * (c * arm / 2 + load)) * 1e-3

    assert [row["branch_size"] for row in tree["stages"]] == pytest.approx([k1, k2])
    assert tree["insertion_delay_ps"] == pytest.approx(stage(k1, k2 * c0) + stage(k2, leaf))
    switched = c * 6 * arm + (1 + g) * c0 * (k1 + 2 * k2) + 4 * leaf
    assert tree["switched_ff"]["total"] == pytest.approx(switched)
    assert tree["energy_pj_per_cycle"] == pytest.approx(switched * tech.vdd ** 2 * (1 + tech.short_circuit_frac) * 1e-3)
    assert ct.power_w(tree, 0.5) == pytest.approx(tree["energy_pj_per_cycle"] * 1e-12 * 0.5e9)


def test_long_arms_carry_delay_optimal_repeaters():
    tech = ct.tree_tech()
    tree = ct.htree(4000.0, 4000.0, 4, tech.c_in_ff, tech)
    first = tree["stages"][0]
    assert first["segments_per_arm"] == math.ceil(1000.0 / tech.repeater_spacing_um) > 1
    assert first["repeater_size"] == pytest.approx(math.sqrt(tech.r_unit_ohm * tech.c_ff_per_um
                                                             / (tech.r_ohm_per_um * tech.c_in_ff)))


def test_tree_responds_to_area_leaves_load_and_clock():
    tech = ct.tree_tech()
    base = ct.htree(1000.0, 1000.0, 16, tech.c_in_ff, tech)
    for changed in (ct.htree(2000.0, 2000.0, 16, tech.c_in_ff, tech), ct.htree(1000.0, 1000.0, 64, tech.c_in_ff, tech),
                    ct.htree(1000.0, 1000.0, 16, 4 * tech.c_in_ff, tech)):
        assert changed["energy_pj_per_cycle"] > base["energy_pj_per_cycle"]
        assert changed["insertion_delay_ps"] > base["insertion_delay_ps"]
    assert ct.power_w(base, 1.0) == pytest.approx(2 * ct.power_w(base, 0.5))
    upper = ct.tree_tech(layer="M7")
    assert ct.htree(1000.0, 1000.0, 16, tech.c_in_ff, upper)["wire_um"] == base["wire_um"]


def test_partial_tree_drops_absent_leaves_only():
    tech = ct.tree_tech()
    full = ct.htree(1000.0, 1000.0, 8, tech.c_in_ff, tech)
    partial = ct.htree(1000.0, 1000.0, 5, tech.c_in_ff, tech)
    assert partial["levels"] == full["levels"]
    assert partial["insertion_delay_ps"] == pytest.approx(full["insertion_delay_ps"])
    assert [row["arms"] for row in partial["stages"]] == [2, 3, 5]
    assert partial["energy_pj_per_cycle"] < full["energy_pj_per_cycle"]


def test_flop_pin_is_derived_from_the_cell_netlist():
    tech = ct.tree_tech()
    # DFF_X1 CK drives one NMOS 0.21 um and one PMOS 0.315 um gate; INV_X1 is 0.415 + 0.63 um.
    assert ct.flop_clock_pin_ff() == pytest.approx(0.525 / 1.045 * tech.c_in_ff)


def test_example_reports_trees_and_crossing_split_in_console_and_json(capsys):
    from noblewoods.cli import main
    from noblewoods.clock_domains import bridge_component
    from noblewoods.design import evaluate_config

    result = evaluate_config(EXAMPLE, detail=True)
    domains = result["constraints"]["clock_domains"]
    tree = domains["distribution"]
    # The example charges its trees (options.clock_distribution: charged).
    assert tree["charged"] is True
    assert result["constraints"]["energy_j_per_rank"][ct.CHARGE_COMPONENT] == pytest.approx(
        tree["charged_energy"]["energy_j"])
    assert tree["domains"]["array"]["members"]["compute:mxu"]["tiles"] == 1
    assert tree["domains"]["storage"]["outside"] == {"controller:local": "controller logic has no separate area record"}
    split = domains["crossing_energy_by_domain"]["domains"]
    charged = sum(result["constraints"]["energy_j_per_rank"][bridge_component(tuple(c["endpoints"]))]
                  for c in domains["crossings"])
    assert sum(row["dynamic_j"] for row in split.values()) == pytest.approx(charged)
    idle = sum(c["idle_clock_w"] + c["leakage_w"] for c in domains["crossings"])
    assert sum(row["idle_w"] for row in split.values()) == pytest.approx(idle)
    assert main(["design", str(EXAMPLE)]) == 0
    console = capsys.readouterr().out
    for name, row in tree["domains"].items():
        if row["members"]:
            assert (f"    {name} · {row['tiles']} tile(s) · {row['wire_mm']:.4g} mm wire · {row['buffers']} buffers · "
                    f"insertion {row['insertion_delay_ps']:.4g} ps") in console
            assert f"{row['power_w']:.4g} W at {row['clock_ghz']:g} GHz" in console
    for name, row in split.items():
        assert f"    {name} · words {row['dynamic_j']:.4g} J" in console


def test_inspection_reports_trees_without_an_energy_split():
    from noblewoods.design import inspect_config

    clocks = inspect_config(EXAMPLE)["clock_domains"]
    assert clocks["distribution"]["domains"]["array"]["members"]["compute:mxu"]["levels"] > 0
    assert "crossing_energy_by_domain" not in clocks


def test_recorded_spice_check_is_held_out_and_bench_insensitive():
    record = json.loads(ct.JSON_PATH.read_text())["spice"]
    sizes = {(tile["side_um"], tile["leaves"]) for tile in ct.SPICE_TILES}
    assert {(row["side_um"], row["leaves"]) for row in record["tiles"].values()} == sizes
    for row in record["tiles"].values():
        assert abs(row["error"]["insertion_delay_ps"]) < 0.15
        assert abs(row["error"]["energy_pj_per_cycle"]) < 0.15
        for change in row["bench_sensitivity"].values():
            assert all(abs(value) < 0.02 for value in change.values())
    skew = record["domain_skew"]
    assert skew["model_ps"] == pytest.approx(skew["spice_ps"], rel=0.15)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_spice_rerun_reproduces_the_recorded_small_tile():
    record = json.loads(ct.JSON_PATH.read_text())["spice"]["tiles"]["tile_b"]
    run = ct.run_spice(record["side_um"], record["leaves"])
    assert run["model"]["insertion_delay_ps"] == pytest.approx(record["model"]["insertion_delay_ps"])
    assert run["spice"]["insertion_delay_ps"] == pytest.approx(record["spice"]["insertion_delay_ps"], rel=0.01)
    assert run["spice"]["energy_pj_per_cycle"] == pytest.approx(record["spice"]["energy_pj_per_cycle"], rel=0.01)


def test_routed_comparison_is_recorded_unfitted():
    record = json.loads(ct.JSON_PATH.read_text())["routed_comparison"]
    assert record == json.loads(json.dumps(ct.routed_comparison()))
    for row in record:
        # A tree to every flop has more wire than a clustered routed tree; the gap is reported, not removed.
        assert 1.0 < row["ratio"]["local"] < 1.6


# --------------------------------------------------------------------------------------
# options.clock_distribution: charged
# --------------------------------------------------------------------------------------

class _RecordingThermal:
    """Test thermal backend that never limits and keeps every power map it is given."""
    name = "clock_tree_recording_test"
    validation = "test"
    model = "records power maps"
    power_scope = "stack"
    maps = []

    def __init__(self, **_):
        pass

    def unchecked_reason(self, hw):
        return None

    def limit(self, hw, power_by_unit):
        type(self).maps.append(dict(power_by_unit))
        return float("inf")

    def details(self, hw, power_by_unit):
        type(self).maps.append(dict(power_by_unit))
        return {"model": self.name}


def _case(tmp_path, **options):
    import yaml

    data = yaml.safe_load(EXAMPLE.read_text())
    data["workload"]["model"] = str(EXAMPLE.parent / data["workload"]["model"])
    if options:
        data["options"] = {**data.get("options", {}), **options}
    path = tmp_path / f"case_{len(list(tmp_path.iterdir()))}.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def _run(path):
    from noblewoods.design import evaluate_config

    return evaluate_config(path)["results"]


def test_charged_tree_adds_exactly_its_power_for_the_step(tmp_path):
    from noblewoods.clock_domains import COMPONENT_PREFIX

    base = _run(_case(tmp_path, clock_distribution="reported"))
    charged = _run(_case(tmp_path, clock_distribution="charged"))
    assert ct.CHARGE_COMPONENT not in base["energy_by_component"]
    assert base["clock_domains"]["distribution"]["charged"] is False
    tree = charged["clock_domains"]["distribution"]
    assert tree["charged"] is True
    summary = tree["charged_energy"]
    rows = {name: row for name, row in tree["domains"].items() if row["members"]}
    for name, row in rows.items():
        assert summary["domains"][name]["dynamic_w"] == pytest.approx(row["power_w"])
        assert summary["domains"][name]["leakage_w"] == pytest.approx(row["leakage_w"])
    step = charged["step_time_s"]
    assert step == base["step_time_s"]
    added = charged["energy_by_component"][ct.CHARGE_COMPONENT]
    assert added == pytest.approx(sum(r["power_w"] + r["leakage_w"] for r in rows.values()) * step)
    assert added == pytest.approx(summary["energy_j"])
    # Every other component, the crossings included, is unchanged: the tree is the only new charge.
    others = {k: v for k, v in charged["energy_by_component"].items() if k != ct.CHARGE_COMPONENT}
    assert others == base["energy_by_component"]
    assert any(k.startswith(COMPONENT_PREFIX) for k in others)
    assert charged["power_w"] == pytest.approx(base["power_w"] + summary["power_w"])
    assert charged["tokens_per_j"] < base["tokens_per_j"]


def test_charged_tree_heats_the_members_it_clocks(tmp_path):
    from noblewoods.backends import register_backend

    register_backend("thermal", _RecordingThermal.name, _RecordingThermal)
    maps = {}
    for mode in ("reported", "charged"):
        _RecordingThermal.maps.clear()
        _run(_case(tmp_path, clock_distribution=mode, backends={"thermal": _RecordingThermal.name}))
        maps[mode] = _RecordingThermal.maps[-1]
    from noblewoods.design import evaluate_config

    tree = evaluate_config(_case(tmp_path, clock_distribution="charged"))["results"]["clock_domains"]["distribution"]
    expected = {}
    for row in tree["domains"].values():
        for member in row["members"]:
            share = row["members"][member]
            watts = share["tiles"] * (share["energy_pj_per_cycle_per_tile"] * 1e-12 * row["clock_ghz"] * 1e9
                                      + share["leakage_w_per_tile"])
            expected[member.partition(":")[2]] = expected.get(member.partition(":")[2], 0.0) + watts
    for node, watts in expected.items():
        assert maps["charged"][node] - maps["reported"].get(node, 0.0) == pytest.approx(watts)
    assert {k for k in maps["charged"] if maps["charged"][k] != maps["reported"].get(k)} == set(expected)


def test_charged_tree_respects_static_exclusion_and_rejects_unknown_modes(tmp_path):
    from noblewoods.evaluate import EvaluationError

    excluded = _run(_case(tmp_path, clock_distribution="charged", exclude_terms=["static_power"]))
    assert ct.CHARGE_COMPONENT not in excluded["energy_by_component"]
    with pytest.raises((EvaluationError, ValueError), match="options.clock_distribution"):
        _run(_case(tmp_path, clock_distribution="always"))


def test_charged_console_names_the_boundary(tmp_path, capsys):
    from noblewoods.cli import main

    assert main(["design", str(_case(tmp_path, clock_distribution="charged"))]) == 0
    console = capsys.readouterr().out
    assert "charged as static:clock_tree" in console
    assert "clock tree (" in console
    assert "The tree ends at the clock input of each routed block or SRAM macro." in console
