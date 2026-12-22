"""In-domain clock H-tree: hand derivation, path sensitivity, reporting and the recorded checks."""

import json
import math
import shutil
from pathlib import Path

import pytest

from vlsr.backends import hotspot
from vlsr.derivations import clock_tree as ct
from vlsr.mappers.accelforge import accelforge_available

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

    from vlsr.clock_htree import build, clock_cell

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


@pytest.mark.skipif(not accelforge_available(), reason="AccelForge not installed")
def test_example_reports_trees_and_crossing_split_in_console_and_json(capsys):
    from vlsr import clock_domains as cd
    from vlsr.backends import openram
    from vlsr.cli import main
    from vlsr.design import evaluate_config
    from vlsr.presets import tile_derivations as td
    from vlsr.spec import hardware_from_dict, load_yaml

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
    # The matrix array also hands its outputs to the vector bank across their domain boundary.
    assert crossings.keys() == {((f"compute:{unit}", "controller:local"), kind)
                                for unit, _ in reads.values() for kind in (None, "control")} | {
        (("compute:mxu", "compute:vpu"), None)}
    split = domains["crossing_energy_by_domain"]["domains"]
    assert split.keys() == {*reads, "storage"}
    expected = {"storage": dict.fromkeys(("dynamic_j", "idle_w", "enabled_w", "enabled_j"), 0.0)}
    for domain, (unit, tensors) in reads.items():
        pair = (f"compute:{unit}", "controller:local")
        fifo, control = crossings[pair, None], crossings[pair, "control"]
        payload_component = f"clock crossing {' ↔ '.join(pair)}"
        control_component = f"{payload_component} (control)"
        assert fifo["style"] == "pipelined_async_fifo"
        assert control["style"] == "pipelined_async_fifo"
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
        # The request FIFO, like the payload FIFO, gates its lanes: enabled power, no installed idle.
        idle_w = 0.0
        control_enabled_w = control["leakage_w"] + control["enabled_dynamic_w"]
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
        assert control_enabled_w > 0 and enabled_w > 0
        assert fifo["enabled_energy_j_per_rank"] == pytest.approx(enabled_w * step, rel=1e-12, abs=0)
        assert control["enabled_energy_j_per_rank"] == pytest.approx(control_enabled_w * step, rel=1e-12, abs=0)
        quantities = {"dynamic_j": dynamic_j + payload_j, "idle_w": idle_w,
                      "enabled_w": enabled_w + control_enabled_w, "enabled_j": (enabled_w + control_enabled_w) * step}
        expected[domain] = {key: value / 2 for key, value in quantities.items()}
        for key, value in expected[domain].items():
            expected["storage"][key] += value
        for side, peer in ((domain, "storage"), ("storage", domain)):
            details = {row["charged_j"]: row for row in split[side]["crossings"] if tuple(row["endpoints"]) == pair}
            payload_split, control_split = details[payload_j], details[energy[control_component]]
            assert payload_split["peer_domain"] == control_split["peer_domain"] == peer
            assert payload_split["attributed_idle_w"] == 0
            assert payload_split["attributed_j"] == pytest.approx(payload_j / 2, rel=1e-12, abs=0)
            assert payload_split["attributed_enabled_j"] == pytest.approx(enabled_w * step / 2, rel=1e-12, abs=0)
            assert control_split["attributed_j"] == pytest.approx(dynamic_j / 2, rel=1e-12, abs=0)
            assert control_split["attributed_idle_w"] == 0
            assert control_split["attributed_enabled_j"] == pytest.approx(control_enabled_w * step / 2, rel=1e-12, abs=0)
    # The array-to-vector FIFO splits its words and enabled power between the two compute domains.
    handoff = crossings[("compute:mxu", "compute:vpu"), None]
    handoff_j = energy.get(cd.bridge_component(("compute:mxu", "compute:vpu")), 0.0)
    handoff_w = handoff["leakage_w"] + handoff["enabled_dynamic_w"]
    for domain in reads:
        for key, value in (("dynamic_j", handoff_j), ("enabled_w", handoff_w), ("enabled_j", handoff_w * step)):
            expected[domain][key] += value / 2
    for domain, quantities in expected.items():
        for key, value in quantities.items():
            assert split[domain][key] == pytest.approx(value, rel=1e-12, abs=0)
        assert split[domain]["idle_j"] == pytest.approx(quantities["idle_w"] * step, rel=1e-12, abs=0)
    ledger = result["constraints"]["energy_j_per_rank"]
    # Both units reach the clocked scratch, so the attention scores and probabilities pass
    # between them through the controller crossings. The array-to-vector FIFO is installed for
    # the array's partial-sum merges on the vector bank; this kernel issues none, so it carries
    # no words and only its enabled power is split above.
    assert not any("partial-sum adds" in note for note in kernel["notes"])
    charged_paths = {
        cd.bridge_component(("compute:mxu", "controller:local")),
        cd.bridge_component(("compute:vpu", "controller:local")),
    }
    installed_paths = {cd.bridge_component(tuple(c["endpoints"])) for c in domains["crossings"]}
    assert charged_paths | {cd.bridge_component(("compute:mxu", "compute:vpu"))} <= installed_paths
    assert {key for key in installed_paths if ledger.get(key, 0) > 0} == charged_paths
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
        if row["idle_w"]:
            assert f"installed idle {row['idle_w']:.4g} W, {row['idle_j']:.4g} J" in line
        else:
            assert "installed idle" not in line
        assert f"estimated installed FIFO enabled power {row['enabled_w']:.4g} W, {row['enabled_j']:.4g} J" in line


def test_inspection_reports_trees_without_an_energy_split():
    from vlsr.design import inspect_config

    clocks = inspect_config(EXAMPLE)["clock_domains"]
    matrix = clocks["distribution"]["domains"]["array"]["members"]["compute:mxu"]
    # One root buffer drives the tile's single routed Gemmini block clock pin.
    assert matrix["leaves_per_tile"] == 1
    assert matrix["levels"] == matrix["buffers_per_tile"] == 1
    assert matrix["leaf"] == "Gemmini bf16 16×8"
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
    from vlsr.design import evaluate_config

    return evaluate_config(path)["results"]


def check_thermal_ratios(thermal, internal_curve, logic_split, idle_fraction):
    from vlsr.thermal_characterization import internal_ratio

    arm = thermal["logic_energy"]["internal_energy_ratio"]
    clock_ratios = thermal["logic_energy"]["compute_clock_internal_energy_ratio"]
    slope = max(abs(right - left) / (hi - lo) for (lo, left), (hi, right) in zip(internal_curve, internal_curve[1:]))
    feedback = thermal["component_service_feedback"]
    used_c = feedback["used_temperature_c"]
    samples = thermal.get("logic_activity_temperature_samples", {})
    assert clock_ratios.keys() == idle_fraction.keys()
    for name, actual in clock_ratios.items():
        prefix = f"idle:{name}:site:"
        ranked_sites = {}
        for key, temperature in used_c.items():
            if key.startswith(prefix):
                active, rank, copies, _ = key.removeprefix(prefix).split("/", 3)
                ranked_sites.setdefault((active, rank, int(copies)), []).append(
                    internal_ratio(internal_curve, temperature))
        if ranked_sites:
            weighted = math.fsum(copies * math.fsum(ratios) / len(ratios)
                                 for (_, _, copies), ratios in ranked_sites.items())
            assert actual == weighted / sum(copies for _, _, copies in ranked_sites)
        else:
            temperature = used_c[f"idle:{name}"] if f"idle:{name}" in used_c else used_c[f"logic:{name}"]
            assert actual == internal_ratio(internal_curve, temperature)
    for name, actual in arm.items():
        component = f"compute:{name}" if name in logic_split else name
        if name in idle_fraction and name not in logic_split:
            assert actual == clock_ratios[name]
        elif component in samples:
            # Activity-weighted ratios use the prior solve's samples.
            # Bound their change to the final samples by the converged residual.
            solved_ratio = max(math.fsum(weight * internal_ratio(internal_curve, temperature)
                                         for weight, temperature in group) for group in samples[component])
            width = feedback["residual_c"] * slope
            assert math.nextafter(solved_ratio - width, -math.inf) <= actual <= math.nextafter(
                solved_ratio + width, math.inf)
        else:
            assert actual == internal_ratio(internal_curve, used_c[f"logic:{name}"])
    return arm, clock_ratios


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_charged_tree_adds_exactly_its_power_for_the_step(tmp_path, hotspot_default):
    # The subject is the tree heat in the placed HotSpot solve and its leakage feedback.
    from io import StringIO
    from types import SimpleNamespace

    from vlsr.backends.openroad import matrix_catalog, matrix_mesh
    from vlsr.cli import _print_thermal_constraints
    from vlsr.clock_domains import COMPONENT_PREFIX, bridge_component
    from vlsr.design import evaluate_config
    from vlsr.spec import hardware_from_dict, load_yaml
    from vlsr.thermal_characterization import _report_clock_tree_energy, internal_energy_sweep, internal_ratio
    from vlsr.thermal_leakage import POWER_REL_TOL, logic_curve, sram_curve

    base = _run(_case(tmp_path, clock_distribution="reported"))
    design = evaluate_config(_case(tmp_path, clock_distribution="charged"))
    charged = design["results"]
    assert ct.CHARGE_COMPONENT not in base["energy_by_component"]
    assert base["clock_domains"]["distribution"]["charged"] is False
    tree = charged["clock_domains"]["distribution"]
    assert tree["charged"] is True
    summary = tree["charged_energy"]
    rows = {name: row for name, row in tree["domains"].items() if row["members"]}
    cold, hot = (result["thermal_detail"] for result in (base, charged))
    # Only the Liberty buffer internal energy of a charged tree follows the swept cell law, at the
    # member's solved temperature; wire, buffer-input and leaf-pin C x VDD^2 is held at its routed value.
    sweep, internal_curve = internal_energy_sweep()
    hot_used_c = hot["component_service_feedback"]["used_temperature_c"]
    tree_ratio = {member: internal_ratio(internal_curve, hot_used_c[f"logic:clock_tree:{member}"])
                  for row in rows.values() for member in row["members"]}
    assert all(ratio < 1 for ratio in tree_ratio.values())
    assert "clock_tree_energy" not in cold
    receipt = json.loads(json.dumps(charged))["thermal_detail"]["clock_tree_energy"]
    assert receipt["internal_energy_ratio"] == tree_ratio
    assert receipt["nominal_members"] == {}
    nominal_internal_w, nominal_dynamic_w = (
        math.fsum(tile[field] * tile["tiles"] * row["clock_ghz"] * 1e-3
                  for row in rows.values() for tile in row["members"].values())
        for field in ("buffer_internal_pj_per_cycle_per_tile", "energy_pj_per_cycle_per_tile")
    )
    assert receipt["nominal_internal_fraction"] == pytest.approx(nominal_internal_w / nominal_dynamic_w)
    assert "CLKBUF_X3" in receipt["buffer_cell_basis"]
    assert "Liberty" in receipt["derivation"] and "C VDD²" in receipt["long_wire_energy"]
    console = StringIO()
    _print_thermal_constraints(design["constraints"], file=console)
    rendered = console.getvalue()
    for field in ("status", "nominal_internal_fraction", "derivation", "buffer_cell_basis", "long_wire_energy", "sweep"):
        assert str(receipt[field]) in rendered
    for member, ratio in receipt["internal_energy_ratio"].items():
        assert f"Clock-tree buffer internal ratio for {member}   {ratio}" in rendered

    nominal = SimpleNamespace(clock_domains=charged["clock_domains"], thermal_detail={})
    nominal_hardware = SimpleNamespace(meta={})
    _report_clock_tree_energy(nominal, nominal_hardware, sweep, internal_curve, "converged")
    fallback = nominal.thermal_detail["clock_tree_energy"]
    assert fallback["status"] == "nominal buffer internal energy"
    assert set(fallback["nominal_members"].values()) == {"member temperature unavailable"}
    member = next(iter(tree_ratio))
    outside = math.nextafter(internal_curve[-1][0], math.inf)
    key = f"clock_tree:{member}"
    nominal.thermal_detail["logic_temperature_c"] = {key: sweep["reference_c"]}
    _report_clock_tree_energy(nominal, nominal_hardware, sweep, internal_curve, "unqualified: outside energy sweep",
                              rejected_samples={key: [[(0.9, sweep["reference_c"]), (0.1, outside)]]})
    fallback = nominal.thermal_detail["clock_tree_energy"]
    assert "unqualified" in fallback["status"]
    assert fallback["internal_energy_ratio"] == {}
    assert "outside characterized range" in fallback["nominal_members"][member]
    assert fallback["out_of_range_sample_temperature_c"] == {member: [outside]}
    assert str(outside) in fallback["nominal_members"][member]

    def tree_pj(tile, member):
        internal = tile["buffer_internal_pj_per_cycle_per_tile"]
        assert 0 < internal < tile["energy_pj_per_cycle_per_tile"]
        return tile["energy_pj_per_cycle_per_tile"] - internal * (1 - tree_ratio[member])

    for name, row in rows.items():
        dynamic_w = math.fsum(tile["tiles"] * tree_pj(tile, member) * row["clock_ghz"] * 1e-3
                              for member, tile in row["members"].items())
        assert dynamic_w < row["power_w"]
        assert summary["domains"][name]["dynamic_w"] == pytest.approx(dynamic_w, rel=1e-12, abs=0)
        assert summary["domains"][name]["leakage_w"] == pytest.approx(row["leakage_w"])
    step = charged["step_time_s"]
    assert step == base["step_time_s"]
    added = charged["energy_by_component"][ct.CHARGE_COMPONENT]
    assert added == pytest.approx(math.fsum(summary["domains"][name]["dynamic_w"] + row["leakage_w"]
                                            for name, row in rows.items()) * step)
    assert added == pytest.approx(summary["energy_j"])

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
                tree_pj(tile, member) * row["clock_ghz"] * 1e-3 + tile["leakage_w_per_tile"])
    expected_tree_w = math.fsum(tree_w.values())
    assert summary["power_w"] == pytest.approx(expected_tree_w, rel=1e-12, abs=0)

    # Two other heats change with temperature: local leakage, and the internal part of split logic
    # and clock-domain handoff energy, which follows the solved block or host temperature.
    # Use the two native power maps and remove the tree heat at each physical block.
    assert cold["power_on_stack_w"].keys() == tree_w.keys()
    leakage_delta_w = {block: hot["power_on_stack_w"][block] - cold_w - tree_w[block]
                       for block, cold_w in cold["power_on_stack_w"].items()}
    assert max(hot["block_temperature_c"][block] - temp for block, temp in cold["block_temperature_c"].items()) > 0

    # Re-evaluate the reference leakage at each arm's solved block temperature.
    # The independent log-linear prediction allows the solver's existing
    # fixed-point residual. The energy and spatial power balances below are tighter.
    hw = hardware_from_dict(load_yaml(EXAMPLE)["hardware"])

    # One member's buffer internal energy is the CLKBUF_X3 Liberty internal energy summed over its buffer
    # stages, each at its own input slew and load: rebuild the tile tree and propagate every stage here.
    from vlsr.clock_htree import build, clock_cell

    member, tile = min(((m, t) for row in rows.values() for m, t in row["members"].items()), key=lambda mt: mt[0])
    cell = clock_cell()
    side, leaves = tile["side_um"], tile["leaves_per_tile"]
    leaf_ff = ct.LEAF_INPUT_UNITS * ct.tree_tech(hw.tech).c_in_ff
    rebuilt, root, sites = build(ct._region_sinks(side, side, leaves, leaf_ff), (side / 2, side / 2))
    assert rebuilt["energy_pj_per_cycle"] == tile["energy_pj_per_cycle_per_tile"]
    assert rebuilt["buffer_cells"] == {cell.name: tile["buffers_per_tile"]} == {cell.name: len(sites)}

    def below_ff(edge):
        if edge.sink is not None:
            return edge.pin_ff
        return math.fsum(cell.input_ff if child in sites else cell.c_ff_per_um * child.length_um
                         + below_ff(child) for child in edge.children)

    stage_fj, pending = [], [(root, cell.slew_ps[0], cell.slew_ps[0])]
    while pending:
        driver, slew_rise, slew_fall = pending.pop()
        load = cell.c_ff_per_um * driver.length_um + below_ff(driver)
        stage_fj.append(cell.lookup("internal", (slew_rise + slew_fall) / 2, load))
        out = (cell.lookup("rise_transition", slew_rise, load), cell.lookup("fall_transition", slew_fall, load))
        walk = [(driver, 0.0)]
        while walk:
            edge, tau = walk.pop()
            tau += cell.r_ohm_per_um * edge.length_um * (cell.c_ff_per_um * edge.length_um / 2 + below_ff(edge)) * 1e-3
            for child in edge.children:
                if child in sites:
                    pending.append((child, *(math.hypot(o, cell.slew_rc * tau) for o in out)))
                else:
                    walk.append((child, tau))
    assert len(stage_fj) == tile["buffers_per_tile"]
    assert tile["buffer_internal_pj_per_cycle_per_tile"] == math.fsum(stage_fj) * 1e-3
    assert tree_pj(tile, member) == (tile["energy_pj_per_cycle_per_tile"]
                                     - math.fsum(stage_fj) * 1e-3 * (1 - tree_ratio[member]))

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

    curve_w = {}
    for arm, thermal in (("cold", cold), ("hot", hot)):
        assert thermal["leakage_w_per_rank"].keys() == {f"static:{member}" for member in curves}
        for member, (nominal_w, reference_c, points) in curves.items():
            temperature = thermal["block_temperature_c"][blocks[member]]
            expected_w = nominal_w * math.exp(log_leakage(points, temperature) - log_leakage(points, reference_c))
            curve_w[arm, member] = expected_w
            assert thermal["leakage_w_per_rank"][f"static:{member}"] == pytest.approx(
                expected_w, rel=POWER_REL_TOL, abs=0)
    # Resolve the perturbation beyond the two converged power brackets.
    # The configured stopping tolerance can be wider than the solved brackets.
    assert all(hot["block_temperature_c"][blocks[m]] > cold["block_temperature_c"][blocks[m]] for m in curves)
    curve_deltas = {m: curve_w["hot", m] - curve_w["cold", m] for m in curves}
    bracket_w = math.fsum(thermal["leakage_feedback"]["block_power_bracket_w"] for thermal in (cold, hot))
    assert any(abs(delta) > bracket_w for delta in curve_deltas.values())
    assert all(curve_deltas[f"compute:{unit.name}"] > 0 for unit in hw.compute if unit.leakage_w)
    assert curve_deltas[f"memory:{tier.name}"] < 0
    reported_deltas = {}
    for member, expected_delta_w in curve_deltas.items():
        key = f"static:{member}"
        reported_delta_w = hot["leakage_w_per_rank"][key] - cold["leakage_w_per_rank"][key]
        assert reported_delta_w * expected_delta_w > 0
        assert reported_delta_w == pytest.approx(expected_delta_w, rel=0, abs=bracket_w)
        reported_deltas[member] = reported_delta_w
        leakage_delta_w[blocks[member]] -= reported_delta_w
    static_delta_w = math.fsum(reported_deltas.values())
    base_energy = base["energy_by_component"]
    charged_energy = charged["energy_by_component"]
    active_handoffs = {key for key in base_energy if key.startswith(COMPONENT_PREFIX)}
    handoffs = {bridge_component(pair) for pair in hw.meta["_clock_bridges"]}
    # The array-to-vector merge FIFO is installed but carries no words in
    # this workload. Its gate clock still contributes temperature-dependent heat.
    assert active_handoffs and handoffs - active_handoffs == {bridge_component(("compute:mxu", "compute:vpu"))}

    # Split logic reprices only the internal part of its energy, E(r) = E_declared + I (r - 1), with r
    # the swept internal-energy ratio at the solved block temperature. Each arm's ratio must be the
    # sweep at that arm's used temperature. The declared energy comes from the same design with the
    # thermal term excluded, so I = (E_declared - E_cold) / (1 - r_cold) predicts the hot arm.
    idle_w = hw.meta.get("compute_powered_idle_w", {})
    idle_fraction = hw.meta.get("compute_powered_idle_internal_fraction", {})
    logic_split = {unit.name for unit in hw.compute if unit.internal_energy_fraction}
    assert logic_split
    (cold_ratio, cold_clock_ratio), (hot_ratio, hot_clock_ratio) = (
        check_thermal_ratios(thermal, internal_curve, logic_split, idle_fraction) for thermal in (cold, hot))
    assert cold_ratio.keys() == idle_fraction.keys() | logic_split | handoffs
    assert hot_ratio == {**{name: hot_ratio[name] for name in cold_ratio},
                         **{f"clock_tree:{member}": ratio for member, ratio in tree_ratio.items()}}
    split = {**{f"compute:{name}": name for name in logic_split},
             **{key: key for key in active_handoffs}}
    declared = _run(_case(tmp_path, clock_distribution="reported", exclude_terms=["thermal"]))
    declared_energy = declared["energy_by_component"]
    clock_w = {unit.name: unit.count * unit.freq_ghz * (unit.clock_pj_per_cycle or 0) * 1e-3
               + idle_w.get(unit.name, 0.0) for unit in hw.compute}
    clock_keys = {f"clock:{name}" for name in clock_w}
    dynamic = base_energy.keys() - {"static"} - clock_keys
    assert split.keys() <= dynamic and charged_energy.keys() == base_energy.keys() | {ct.CHARGE_COMPONENT}
    for key in dynamic - split.keys():
        assert charged_energy[key] == base_energy[key]
    internal_w = {}
    for key, name in split.items():
        internal_j = (declared_energy[key] - base_energy[key]) / (1 - cold_ratio[name])
        assert internal_j > 0
        internal_w[key] = (charged_energy[key] - base_energy[key]) / step
        assert internal_w[key] == pytest.approx(internal_j * (hot_ratio[name] - cold_ratio[name]) / step,
                                                abs=1e-12, rel=0)
    # Installed bank clock power follows the declared domain clock. The matrix
    # uses one routed BF16 mesh per bank and the measured idle pJ per cycle.
    mxu = hw.unit("mxu")
    stages = matrix_catalog()["defaults"]["mac_pipeline_stages_by_rows"][str(mxu.shape[0])]
    mesh = matrix_mesh("bf16", mxu.shape[0], mxu.physical_columns("bf16"), mac_pipeline_stages=stages)
    assert mxu.freq_ghz < mesh["fmax_ghz"]
    assert clock_w[mxu.name] == pytest.approx(mxu.count * mxu.freq_ghz * mesh["idle_pj_per_cycle"] * 1e-3)
    for name, watts in clock_w.items():
        key = f"clock:{name}"
        assert declared_energy[key] == pytest.approx(watts * declared["step_time_s"], rel=1e-12, abs=0)
        for energy, ratio in ((base_energy, cold_clock_ratio), (charged_energy, hot_clock_ratio)):
            expected_w = watts + idle_w.get(name, 0.0) * idle_fraction.get(name, 0.0) * (ratio.get(name, 1.0) - 1)
            assert energy[key] == pytest.approx(expected_w * step, rel=1e-12, abs=0)
    idle_internal_w = {f"compute:{name}": idle_w[name] * fraction * (hot_clock_ratio[name] - cold_clock_ratio[name])
                       for name, fraction in idle_fraction.items()}

    # A handoff's idle clock power D (1 - s + s r) keeps the clock-gate pin C x VDD^2; the declared
    # design gives D, the cold arm gives the internal share D s, which predicts the hot arm.
    def idle_clock(result):
        return {row.get("component") or bridge_component(tuple(row["endpoints"])): row["idle_clock_w"]
                for row in result["clock_domains"]["crossings"]}

    declared_idle, cold_idle, hot_idle = (idle_clock(result) for result in (declared, base, charged))
    assert declared_idle.keys() == cold_idle.keys() == hot_idle.keys() == handoffs
    for key in handoffs:
        internal_idle_w = (declared_idle[key] - cold_idle[key]) / (1 - cold_ratio[key])
        assert 0 < internal_idle_w < declared_idle[key]
        idle_internal_w[key] = hot_idle[key] - cold_idle[key]
        assert idle_internal_w[key] == pytest.approx(internal_idle_w * (hot_ratio[key] - cold_ratio[key]),
                                                     abs=1e-15, rel=0)
    # Handoffs heat the die that hosts their registers, apportioned by installed block area.
    hosts = {row.get("component") or bridge_component(tuple(row["endpoints"])): f"host:{row['host']}"
             for row in charged["clock_domains"]["crossings"]}
    expected_residual_w = dict.fromkeys(leakage_delta_w, 0.0)
    for key in internal_w.keys() | idle_internal_w.keys():
        watts = internal_w.get(key, 0.0) + idle_internal_w.get(key, 0.0)
        if key in handoffs:
            host_area = {block: row["area_mm2"] for block, row in hot["block_assignments"].items()
                         if hosts[key] in row["inputs"]}
            assert host_area
            for block, area in host_area.items():
                expected_residual_w[block] += watts * area / math.fsum(host_area.values())
        else:
            expected_residual_w[blocks[key]] += watts
    assert leakage_delta_w.keys() == expected_residual_w.keys()
    for block, watts in leakage_delta_w.items():
        assert watts == pytest.approx(expected_residual_w[block], abs=1e-12, rel=0), block
    internal_delta_w = math.fsum([*internal_w.values(), *idle_internal_w.values()])
    assert charged_energy == {**base_energy, **{key: base_energy[key] + watts * step for key, watts in internal_w.items()},
                              **{f"clock:{name}": pytest.approx(base_energy[f"clock:{name}"] +
                                                             idle_internal_w[f"compute:{name}"] * step, abs=1e-15)
                                 for name in idle_fraction},
                              ct.CHARGE_COMPONENT: added,
                              "static": pytest.approx(base_energy["static"] + (
                                  static_delta_w + math.fsum(idle_internal_w[key] for key in handoffs)) * step,
                                                      abs=1e-15)}
    assert charged["power_w"] - base["power_w"] == pytest.approx(expected_tree_w + static_delta_w + internal_delta_w,
                                                                rel=1e-12, abs=0)
    assert charged["tokens_per_j"] < base["tokens_per_j"]


def test_charged_tree_heats_the_members_it_clocks(tmp_path, monkeypatch):
    from vlsr.backends import register_backend

    # Exercise the stack attribution interface with the recording backend.
    monkeypatch.setattr("vlsr.backends.fixture_thermal", lambda _: True)
    register_backend("thermal", _RecordingThermal.name, _RecordingThermal)
    maps = {}
    for mode in ("reported", "charged"):
        _RecordingThermal.maps.clear()
        _run(_case(tmp_path, clock_distribution=mode, backends={"thermal": _RecordingThermal.name}))
        maps[mode] = _RecordingThermal.maps[-1]
    from vlsr.design import evaluate_config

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
    from vlsr.evaluate import EvaluationError

    excluded = _run(_case(tmp_path, clock_distribution="charged", exclude_terms=["static_power"]))
    assert ct.CHARGE_COMPONENT not in excluded["energy_by_component"]
    with pytest.raises((EvaluationError, ValueError), match="options.clock_distribution"):
        _run(_case(tmp_path, clock_distribution="always"))


def test_charged_console_names_the_boundary(tmp_path, capsys):
    from vlsr.cli import main

    assert main(["design", str(_case(tmp_path, clock_distribution="charged"))]) == 0
    console = capsys.readouterr().out
    assert "charged as static:clock_tree" in console
    assert "clock tree (" in console
    assert "The tree ends at the clock input of each routed block or SRAM macro." in console
