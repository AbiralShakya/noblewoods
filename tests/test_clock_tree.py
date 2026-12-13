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


def test_shared_tree_sums_branch_loads_and_keeps_library_limits():
    from dataclasses import replace

    from noblewoods.clock_htree import build, clock_cell

    cell = clock_cell()

    def tree(pitch, pin_ff, card=cell):
        sinks = [(x * pitch, y * pitch, pin_ff) for x, y in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
        return build(sinks, (0.0, 0.0), cell=card)[0]

    near = tree(1.0, 1.0)
    assert near["buffers"] == 1 and near["leaf_fanout"] == {4: 1}
    # One leaf group at the root: median partition, 1 µm to each half centre and 1 µm on to each pin.
    assert near["wire_um"] == pytest.approx(6.0)
    assert near["switched_ff"] == pytest.approx({
        "wire": 6 * cell.c_ff_per_um, "leaves": 4.0, "buffers": cell.input_ff,
        "total": 6 * cell.c_ff_per_um + 4 + cell.input_ff,
    })
    assert near["energy_pj_per_cycle"] == pytest.approx(
        near["switched_ff"]["total"] * cell.vdd**2 * 1e-3 + near["internal_pj_per_cycle"])
    # One stage: the root buffer sees every branch's wire and pin load at once.
    load = near["switched_ff"]["wire"] + near["switched_ff"]["leaves"]
    assert near["stages"][0]["max_load_ff"] == pytest.approx(load)
    assert near["rise_insertion_delay_ps"] > cell.lookup("cell_rise", cell.slew_ps[0], load)
    assert tree(1.0, 5.0)["rise_insertion_delay_ps"] > near["rise_insertion_delay_ps"]

    resistive = tree(1.0, 1.0, replace(cell, r_ohm_per_um=1e5))
    assert resistive["buffers"] > near["buffers"]
    assert resistive["max_transition_ps"] <= cell.max_transition_ps
    assert all(stage["max_load_ff"] <= cell.max_load_ff for stage in resistive["stages"])
    far = tree(5000.0, 1.0)
    assert far["buffers"] > 4 and far["max_transition_ps"] <= cell.max_transition_ps


def test_example_reports_trees_and_crossing_split_in_console_and_json(capsys):
    from noblewoods import clock_domains as cd
    from noblewoods.backends import openram
    from noblewoods.cli import main
    from noblewoods.design import evaluate_config
    from noblewoods.presets import tile_derivations as td
    from noblewoods.spec import hardware_from_dict, load_yaml

    result = evaluate_config(EXAMPLE, detail=True)
    domains = result["constraints"]["clock_domains"]
    energy = result["constraints"]["energy_j_per_rank"]
    step = result["results"]["step_time_s"]
    tree = domains["distribution"]
    # The example charges its trees (options.clock_distribution: charged).
    assert tree["charged"] is True
    assert energy[ct.CHARGE_COMPONENT] == pytest.approx(tree["charged_energy"]["energy_j"])
    assert tree["domains"]["array"]["members"]["compute:mxu"]["tiles"] == 1
    assert tree["domains"]["storage"]["outside"] == {"controller:local": "controller logic has no separate area record"}

    storage = domains["domains"]["storage"]
    macro_words = td.SRAM_MACRO_KB * 1024 * 8 // td.SRAM_WORD_BITS
    macro = openram.macro(td.OPENRAM_TECH, macro_words, td.SRAM_WORD_BITS, 1, "1rw")
    storage_clock = 1 / macro["min_period_ns"]
    assert storage["clock_ghz"] == tree["domains"]["storage"]["clock_ghz"] == storage_clock
    assert storage["members"].keys() == {"memory:local", "controller:local"}
    tier, = hardware_from_dict(load_yaml(EXAMPLE)["hardware"]).memory
    assert tier.controller_pipeline["clock_ghz"] == storage_clock
    for member in storage["members"].values():
        assert member["ceiling_ghz"] == member["effective_ghz"] == member["minimum_ghz"] == storage_clock

    # The fused attention kernel visits scratch through the array and vector ports.
    # Each read granule issues a control word, while the FIFO charges enabled power.
    kernel, = result["report"]["ops"]
    traffic = kernel["mapped_traffic"]["local"]
    reads = {
        "array": ("mxu", ("query", "key", "value", "probabilities")),
        "@compute:vpu": ("vpu", ("scores", *(name for name in traffic if name.startswith("softmax.")))),
    }
    crossings = {(tuple(row["endpoints"]), row.get("traffic")): row for row in domains["crossings"]}
    assert crossings.keys() == {((f"compute:{unit}", "controller:local"), kind)
                                for unit, _ in reads.values() for kind in (None, "control")}
    split = domains["crossing_energy_by_domain"]["domains"]
    assert split.keys() == {*reads, "storage"}
    expected = {"storage": dict.fromkeys(("dynamic_j", "idle_w", "enabled_w", "enabled_j"), 0.0)}
    for domain, (unit, tensors) in reads.items():
        pair = (f"compute:{unit}", "controller:local")
        fifo, control = crossings[pair, None], crossings[pair, "control"]
        payload_component = f"clock crossing {' ↔ '.join(pair)}"
        control_component = f"{payload_component} (control)"
        assert fifo["style"] == "pipelined_async_fifo"
        assert control["style"] == "four_phase_handshake"
        assert control["component"] == control_component
        assert control["destination"] == "controller:local"
        # Gated lanes clock only while they hold a word, so each carried payload word
        # costs the FIFO's per-word energy. Every read granule returns at least one word.
        assert fifo["energy_pj_per_word"] > 0
        payload_j = energy[payload_component]
        payload_words = payload_j / (fifo["energy_pj_per_word"] * 1e-12)
        assert payload_words == pytest.approx(round(payload_words), rel=1e-12, abs=0)
        assert round(payload_words) >= sum(math.ceil(traffic[name]["read_bytes"] / fifo["word_bytes"])
                                           for name in tensors)
        assert control["word_bytes"] == td.SRAM_WORD_BITS // 8
        words = sum(math.ceil(traffic[name]["read_bytes"] / control["word_bytes"]) for name in tensors)
        dynamic_j = words * control["energy_pj_per_word"] * 1e-12
        assert dynamic_j > 0
        assert energy[control_component] == pytest.approx(dynamic_j, rel=1e-12, abs=0)
        idle_w = control["idle_clock_w"] + control["leakage_w"]
        directions = fifo["directional_power_estimates"]
        assert {(row["source"], row["destination"]) for row in directions} == {pair, pair[::-1]}
        # Standby of the gated lanes: lane and gating-cell leakage, plus the gating cells' clock pins.
        # Each direction installs the lanes of its own stream (reads and write-backs
        # differ), and the reported word count is the wider direction.
        gate = cd.clock_gate()
        lanes = {(row["source"], row["destination"]): fifo["lanes_by_direction"][f"{row['source']} -> {row['destination']}"]
                 for row in directions}
        assert fifo["parallel_words"] == max(lanes.values())
        lane_leakage_w = sum(lanes[row["source"], row["destination"]] * (
            row["leakage_w_per_lane"] + 2 * gate["leakage_w"]) for row in directions)
        assert fifo["leakage_w"] == pytest.approx(lane_leakage_w, rel=1e-12, abs=0)
        assert fifo["enabled_dynamic_w"] == fifo["idle_clock_w"]
        assert 0 < fifo["enabled_dynamic_w"] < 0.01 * sum(
            lanes[row["source"], row["destination"]] * row["dynamic_w_per_lane"] for row in directions)
        enabled_w = fifo["leakage_w"] + fifo["enabled_dynamic_w"]
        assert idle_w > 0 and enabled_w > 0
        assert fifo["enabled_energy_j_per_rank"] == pytest.approx(enabled_w * step, rel=1e-12, abs=0)
        quantities = {"dynamic_j": dynamic_j + payload_j, "idle_w": idle_w, "enabled_w": enabled_w,
                      "enabled_j": enabled_w * step}
        expected[domain] = {key: value / 2 for key, value in quantities.items()}
        for key, value in expected[domain].items():
            expected["storage"][key] += value
        for side, peer in ((domain, "storage"), ("storage", domain)):
            details = {"attributed_enabled_j" in row: row for row in split[side]["crossings"]
                       if tuple(row["endpoints"]) == pair}
            payload_split, control_split = details[True], details[False]
            assert payload_split["peer_domain"] == control_split["peer_domain"] == peer
            assert payload_split["attributed_idle_w"] == 0
            assert payload_split["attributed_j"] == pytest.approx(payload_j / 2, rel=1e-12, abs=0)
            assert payload_split["attributed_enabled_j"] == pytest.approx(enabled_w * step / 2, rel=1e-12, abs=0)
            assert control_split["attributed_j"] == pytest.approx(dynamic_j / 2, rel=1e-12, abs=0)
            assert control_split["attributed_idle_w"] == pytest.approx(idle_w / 2, rel=1e-12, abs=0)
    for domain, quantities in expected.items():
        for key, value in quantities.items():
            assert split[domain][key] == pytest.approx(value, rel=1e-12, abs=0)
        assert split[domain]["idle_j"] == pytest.approx(quantities["idle_w"] * step, rel=1e-12, abs=0)

    assert main(["design", str(EXAMPLE)]) == 0
    console = capsys.readouterr().out
    assert f"Clock domain storage at {storage_clock:g} GHz" in console
    assert (f"controller:local · ceiling {storage_clock:g} GHz · effective {storage_clock:g} GHz · "
            f"minimum {storage_clock:g} GHz") in console
    for name, row in tree["domains"].items():
        if row["members"]:
            assert (f"    {name} · {row['tiles']} tile(s) · {row['wire_mm']:.4g} mm wire · {row['buffers']} buffers · "
                    f"insertion {row['insertion_delay_ps']:.4g} ps") in console
            assert f"{row['power_w']:.4g} W at {row['clock_ghz']:g} GHz" in console
    for name, row in split.items():
        line, = [line for line in console.splitlines() if line.startswith(f"    {name} · words ")]
        assert f"words {row['dynamic_j']:.4g} J" in line
        assert f"installed idle {row['idle_w']:.4g} W, {row['idle_j']:.4g} J" in line
        assert f"estimated installed FIFO enabled power {row['enabled_w']:.4g} W, {row['enabled_j']:.4g} J" in line


def test_inspection_reports_trees_without_an_energy_split():
    from noblewoods.design import inspect_config

    clocks = inspect_config(EXAMPLE)["clock_domains"]
    assert clocks["distribution"]["domains"]["array"]["members"]["compute:mxu"]["levels"] > 0
    assert "crossing_energy_by_domain" not in clocks


def test_recorded_spice_energy_and_bench_sensitivity():
    record = json.loads(ct.JSON_PATH.read_text())["spice"]
    sizes = {(tile["side_um"], tile["leaves"]) for tile in ct.SPICE_TILES}
    assert {(row["side_um"], row["leaves"]) for row in record["tiles"].values()} == sizes
    for row in record["tiles"].values():
        # The record is of the tree the code builds today.
        _, tree, _ = ct.spice_bench(row["side_um"], row["leaves"])
        assert row["model"]["insertion_delay_ps"] == pytest.approx(tree["insertion_delay_ps"])
        assert row["model"]["energy_pj_per_cycle"] == pytest.approx(tree["energy_pj_per_cycle"])
        assert abs(row["error"]["insertion_delay_ps"]) < 0.15
        assert abs(row["error"]["energy_pj_per_cycle"]) < 0.15
        assert abs(row["error"]["leakage_input_low_w"]) < 0.15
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


def test_charged_tree_adds_exactly_its_power_for_the_step(tmp_path, hotspot_default):
    # The subject is the tree heat in the placed HotSpot solve and its leakage feedback.
    from noblewoods.clock_domains import COMPONENT_PREFIX
    from noblewoods.spec import hardware_from_dict, load_yaml
    from noblewoods.thermal_leakage import POWER_REL_TOL, logic_curve, sram_curve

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

    cold, hot = (result["thermal_detail"] for result in (base, charged))
    for thermal in (cold, hot):
        assert thermal["status"] == "within modeled junction limit"
        assert thermal["source"]["tool"] == "HotSpot"
        assert thermal["grid"] == [16, 16]
        assert thermal["leakage_feedback"]["status"] == "converged"
        assert thermal["leakage_feedback"]["iterations"] > 1
    assert cold["block_assignments"] == hot["block_assignments"]
    blocks = {member: block for block, row in hot["block_assignments"].items() for member in row["inputs"]}
    tree_w = dict.fromkeys(hot["power_on_stack_w"], 0.0)
    for row in rows.values():
        for member, tile in row["members"].items():
            tree_w[blocks[member]] += tile["tiles"] * (
                tile["energy_pj_per_cycle_per_tile"] * row["clock_ghz"] * 1e-3 + tile["leakage_w_per_tile"])
    expected_tree_w = math.fsum(tree_w.values())
    assert summary["power_w"] == pytest.approx(expected_tree_w, rel=1e-12, abs=0)

    # The only other heat that can change is local leakage. Use the two native
    # power maps and remove the tree heat at each physical block.
    assert cold["power_on_stack_w"].keys() == tree_w.keys()
    leakage_delta_w = {block: hot["power_on_stack_w"][block] - cold_w - tree_w[block]
                       for block, cold_w in cold["power_on_stack_w"].items()}
    static_delta_w = math.fsum(leakage_delta_w.values())
    assert static_delta_w > 0
    assert max(hot["block_temperature_c"][block] - temp for block, temp in cold["block_temperature_c"].items()) > 0

    # Re-evaluate the reference leakage at each arm's solved block temperature.
    # The independent log-linear prediction allows the solver's existing
    # fixed-point residual. The energy and spatial power balances below are tighter.
    hw = hardware_from_dict(load_yaml(EXAMPLE)["hardware"])
    logic, reference_c, _ = logic_curve()
    sram_reference_c = hw.meta["thermal_sram_reference_c"]["local"]
    sram, _ = sram_curve(sram_reference_c)
    tier, = hw.memory
    curves = {f"compute:{unit.name}": (unit.leakage_w, reference_c, logic) for unit in hw.compute if unit.leakage_w}
    curves[f"memory:{tier.name}"] = (tier.leakage_w, sram_reference_c, sram)

    def log_leakage(points, temperature):
        for (lo, low_w), (hi, high_w) in zip(points, points[1:]):
            if lo <= temperature <= hi:
                fraction = (temperature - lo) / (hi - lo)
                return math.log(low_w) * (1 - fraction) + math.log(high_w) * fraction
        pytest.fail(f"{temperature:g} C is outside the measured leakage curve")

    for thermal in (cold, hot):
        assert thermal["leakage_w_per_rank"].keys() == {f"static:{member}" for member in curves}
        for member, (nominal_w, reference_c, points) in curves.items():
            temperature = thermal["block_temperature_c"][blocks[member]]
            expected_w = nominal_w * math.exp(log_leakage(points, temperature) - log_leakage(points, reference_c))
            assert thermal["leakage_w_per_rank"][f"static:{member}"] == pytest.approx(
                expected_w, rel=POWER_REL_TOL, abs=0)
    for member in curves:
        key = f"static:{member}"
        reported_delta_w = hot["leakage_w_per_rank"][key] - cold["leakage_w_per_rank"][key]
        assert leakage_delta_w.pop(blocks[member]) == pytest.approx(reported_delta_w, abs=1e-12, rel=0)
    assert all(watts == pytest.approx(0, abs=1e-12) for watts in leakage_delta_w.values())

    base_energy = base["energy_by_component"]
    charged_energy = charged["energy_by_component"]
    assert any(k.startswith(COMPONENT_PREFIX) for k in base_energy)
    assert charged_energy == {**base_energy, ct.CHARGE_COMPONENT: added,
                              "static": pytest.approx(base_energy["static"] + static_delta_w * step, abs=1e-15)}
    assert charged["power_w"] - base["power_w"] == pytest.approx(expected_tree_w + static_delta_w,
                                                                rel=1e-12, abs=0)
    assert charged["tokens_per_j"] < base["tokens_per_j"]


def test_charged_tree_heats_the_members_it_clocks(tmp_path, monkeypatch):
    from noblewoods.backends import register_backend

    # Exercise the stack attribution interface with the recording backend.
    monkeypatch.setattr("noblewoods.backends.fixture_thermal", lambda _: True)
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
