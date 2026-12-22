"""Custom floorplans, chip specs, thermal geometry and the clock, power and PPA engines under hostile input.

Every case here either used to crash, hang or answer wrongly, or guards a neighbour of one that did. A bad input must
come back as a ``ValueError`` that names the field; a good one must give finite numbers."""
import copy
import json
import math
import signal
import threading
import xml.dom.minidom
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from vlsr import chip_model, ppa_optimizer, ui_engine
from vlsr.backends import hotspot
from vlsr.chip_assembly import chip_overheads, clock_distribution, mmm_tree
from vlsr.chipspec import ChipSpecError, compile_chip, load_spec, runner
from vlsr.fabric import compile_fabric
from vlsr.presets import HW_DIR
from vlsr.thermal import PackageThermal

from test_floorplan import box, hardware

pytestmark = pytest.mark.usefixtures("board_test_transport")

ROOT = Path(__file__).resolve().parents[1]
CHIPS = ROOT / "examples" / "chips"
SPECS = sorted(CHIPS.glob("*.yaml"))
NAN, INF = math.nan, math.inf
HUGE = 10 ** 400        # an integer no float can hold


@contextmanager
def within(seconds):
    """Fail instead of hanging: several of these inputs used to run without end."""
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def late(*_):
        raise AssertionError(f"still running after {seconds} s")
    before = signal.signal(signal.SIGALRM, late)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def put(data, path, value):
    """``data`` with ``value`` at a dotted path (list positions as digits)."""
    out = copy.deepcopy(data)
    row, keys = out, [int(k) if k.isdigit() else k for k in path.split(".")]
    for key in keys[:-1]:
        row = row[key] if isinstance(row, list) else row.setdefault(key, {})
    row[keys[-1]] = value
    return out


def refused(call, *words, seconds=30):
    with within(seconds), pytest.raises(ValueError) as caught:
        call()
    text = str(caught.value)
    assert text.strip()
    for word in words:
        assert word.lower() in text.lower(), text
    return text


def finite(node):
    if isinstance(node, dict):
        return all(map(finite, node.values()))
    if isinstance(node, (list, tuple)):
        return all(map(finite, node))
    return not isinstance(node, float) or math.isfinite(node)


# ---------------------------------------------------------------------------------------------- floorplans
BLOCKS = "floorplan.dies.logic.blocks"


def blocks_of(data):
    return data["floorplan"]["dies"]["logic"]["blocks"]


def test_a_custom_floorplan_compiles_to_finite_geometry():
    hw = compile_fabric(hardware())
    die = hw.meta["fabric"]["floorplan"]["dies"]["logic"]
    assert set(die["blocks"]) == {"array/0", "array/1", "phy/hbm/0", "sram/local/0/0"}
    assert finite(die)
    drawn = ui_engine._extract_floorplan_geometry({"floorplan": hw.meta["fabric"]["floorplan"]})["dies"][0]
    assert {b["id"] for b in drawn["blocks"]} == set(die["blocks"])      # nothing invented, nothing lost
    assert "issues" not in drawn and "blocks_omitted" not in drawn


@pytest.mark.parametrize("field", ["x_mm", "y_mm", "width_mm", "height_mm"])
@pytest.mark.parametrize("value", [NAN, INF, -INF, None, "abc", [], {}, True, HUGE, -1e9])
def test_a_block_with_a_bad_coordinate_is_refused(field, value):
    data = hardware()
    blocks_of(data)["array/0"][field] = value
    refused(lambda: compile_fabric(data))


@pytest.mark.parametrize("size", [0, -1])
def test_a_block_without_area_is_refused(size):
    data = hardware()
    blocks_of(data)["array/0"]["width_mm"] = size
    refused(lambda: compile_fabric(data), "width_mm")


def test_overlapping_and_out_of_bounds_blocks_are_refused():
    data = hardware()
    blocks_of(data)["array/1"].update({k: blocks_of(data)["array/0"][k] for k in ("x_mm", "y_mm")})
    refused(lambda: compile_fabric(data), "array/0", "array/1")
    data = hardware()
    blocks_of(data)["array/1"]["x_mm"] = 1000
    refused(lambda: compile_fabric(data), "array/1")


@pytest.mark.parametrize("change", ["none", "missing", "extra", "unicode", "number"])
def test_the_placed_inventory_must_match_the_chip(change):
    data = hardware()
    blocks = blocks_of(data)
    if change == "none":
        blocks.clear()
    elif change == "missing":
        del blocks["array/1"]
    else:
        blocks[{"extra": "array/7", "unicode": "ブロック/🔥", "number": 7}[change]] = box(0, 0, 1, 1)
    refused(lambda: compile_fabric(data))


def test_a_long_thin_die_is_refused_or_finite():
    data = hardware()
    data["floorplan"]["dies"]["logic"].update(width_mm=290, height_mm=2.9)
    refused(lambda: compile_fabric(data))


@pytest.mark.parametrize("path, value", [
    ("logic.array_count", 10 ** 9), ("logic.array_count", HUGE), ("tiers.1.instances", 10 ** 9),
    ("tiers.1.instances", HUGE), ("tiers.0.instances", 10 ** 7), ("tiers.0.regions", 10 ** 9), ("tiers.0.size", "1TiB"),
])
def test_an_inventory_too_large_to_place_is_refused_at_once(path, value):
    """These used to expand every block, or size a clock-like tree over metres of SRAM, before looking at the die."""
    refused(lambda: compile_fabric(put(hardware(), path, value)), seconds=20)


def preset(name):
    return yaml.safe_load((HW_DIR / f"{name}.yaml").read_text())


@pytest.mark.parametrize("name, path, value, word", [
    ("fabric_hbm", "tiers.2.instances", HUGE, "instances"),
    ("fabric_hbm", "tiers.2.instances", 10 ** 8, "ports"),
    ("fabric_edge", "tiers.2.instances", 10 ** 9, "ports"),
    ("fabric_hbm_in_package", "system.between.links_per_chip", HUGE, "links_per_chip"),
    ("fabric_hbm_in_package", "system.between.links_per_chip", 10 ** 8, "ports"),
    ("fabric_hbm_hybrid_cache", "dies.1.controller_length_mm", HUGE, "controller_length_mm"),
    ("fabric_hbm", "dies.0.controller_length_mm", "abc", "controller_length_mm"),
    ("fabric_wafer_sram", "system.wafer_stitch.lanes_per_direction", HUGE, "lanes_per_direction"),
    ("fabric_wafer_sram", "system.wafer_stitch.assumptions", 3, "assumptions"),
    ("fabric_edge", "tiers.2.assumptions", -1, "assumptions"),
    ("fabric_hbm", "logic.assumptions", 3, "assumptions"),
    ("fabric_hbm", "logic.matrix_rows", HUGE, "matrix_rows"),
    ("fabric_hbm", "tiers.0.size", None, "size"),
    ("fabric_hbm", "tiers.0.size", True, "size"),
    ("fabric_hbm", "tiers.0.classes", ["nope"], "nope"),
])
def test_multi_die_and_wafer_presets_name_the_bad_field(name, path, value, word):
    refused(lambda: compile_fabric(put(preset(name), path, value)), word, seconds=20)


def test_empty_assumptions_are_no_assumptions():
    for name, path in (("fabric_wafer_sram", "system.wafer_stitch.assumptions"), ("fabric_hbm", "logic.assumptions")):
        compile_fabric(put(preset(name), path, None))


# ---------------------------------------------------------------------------------------------- opt-in logic switches
GATING = dict(granularity="pe", gateable_fraction=.93, enabled_fj_per_cycle=1124.7, gated_fj_per_cycle=132.5,
              gates=49152, area_um2_per_gate=4.0, leakage_w_per_gate=5.9e-8, source="Test input.")
STATES = dict(level="hbm", refresh_w_share=.1, source="Test input.",
              states=[dict(name="sr", power_ratio=.1, entry_s=1e-7, exit_s=1e-7, refresh="internal")])
MODES = dict(mode="dvfs", t_breakeven_s=1e-7, wake_s=1e-7, off_ratio=6e-4, header_area_um2_per_array=80, v_nom=1.1,
             vt=.35, alpha=1.3, v_min=.7, dibl_sigma=.1, n_vt=.039, source="Test input.")
CONVERTERS = dict(count=128, latency_cycles=3, energy_pj=1.5, area_um2=4200, leakage_w=3e-5, idle_pj_per_cycle=.4,
                  source="Test input.")
SWITCHES = {"array_clock_gating": GATING, "vector_clock_gating": GATING, "memory_power_states": STATES,
            "kernel_concurrency": dict(units=["mxu", "vpu"]), "array_power_modes": MODES,
            "vector_circuits": dict(port_converters=CONVERTERS)}


def with_switches(**changes):
    data = preset("fabric_hbm")
    data["logic"].update(copy.deepcopy({**SWITCHES, **changes}))
    return data


def test_the_opt_in_switches_compile_together():
    assert finite(compile_fabric(with_switches()).meta["fabric"]["logic"]["array_power_modes"])


@pytest.mark.parametrize("name, value, word", [
    ("array_clock_gating", 3, "mapping"), ("array_clock_gating", {**GATING, "gates": None}, "gates"),
    ("array_clock_gating", {**GATING, "gates": INF}, "gates"), ("array_clock_gating", {**GATING, "gates": HUGE}, "gates"),
    ("array_clock_gating", {**GATING, "area_um2_per_gate": NAN}, "area_um2_per_gate"),
    ("array_clock_gating", {**GATING, "leakage_w_per_gate": -1}, "leakage_w_per_gate"),
    ("array_clock_gating", {**GATING, "granularity": "arry"}, "granularity"),      # used to gate per PE in silence
    ("array_clock_gating", {**GATING, 3: 1, "x": 1}, "unknown"),
    ("memory_power_states", {**STATES, "states": 3}, "state"), ("memory_power_states", {**STATES, "states": [3]}, "states"),
    ("memory_power_states", {**STATES, "level": "hbn"}, "hbn"),                    # used to count it as always idle
    ("memory_power_states", {**STATES, "refresh_w_share": 5}, "refresh_w_share"),
    ("kernel_concurrency", dict(units=3), "units"), ("kernel_concurrency", dict(units=["mxu", "vpuu"]), "vpuu"),
    ("array_power_modes", {**MODES, "n_vt": 0}, "n_vt"), ("array_power_modes", {**MODES, "vt": None}, "vt"),
    ("array_power_modes", {**MODES, "wake_s": -1}, "wake_s"),
    ("vector_circuits", [1], "mapping"), ("vector_circuits", dict(port_converters={**CONVERTERS, "count": []}), "count"),
    ("vector_circuits", dict(port_converters={**CONVERTERS, "opcodes": 3}), "opcodes"),
])
def test_a_bad_opt_in_switch_names_its_field(name, value, word):
    refused(lambda: compile_fabric(with_switches(**{name: value})), word)


# ---------------------------------------------------------------------------------------------- chip specs
@pytest.fixture(scope="module")
def nw45():
    return load_spec(CHIPS / "nw45_final.yaml")


@pytest.fixture(scope="module")
def a100():
    return load_spec(CHIPS / "a100_class.yaml")


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_every_bundled_spec_compiles(path):
    assert compile_chip(load_spec(path)).name


@pytest.mark.parametrize("node", ["1nm", "-5nm", "0", 0, -5, NAN, INF, "", [], {}, True, 7.5, "abc", HUGE])
def test_an_unknown_node_is_refused(nw45, node):
    refused(lambda: compile_chip(put(nw45, "process.node", node)), "node")


@pytest.mark.parametrize("node", [3, "3nm", 5, "5 nm", 7, "7nm", "7", 45, "45nm"])
def test_a_known_node_may_carry_its_unit(nw45, node):
    compile_chip(put(nw45, "process.node", node))


@pytest.mark.parametrize("path", ["compute.arrays.count", "memory.hbm.stacks", "compute.vector.lanes"])
@pytest.mark.parametrize("value", [0, -1, 1.5, NAN, INF, HUGE, "abc", "", True, [], {}])
def test_a_count_must_be_a_positive_whole_number(nw45, path, value):
    refused(lambda: compile_chip(put(nw45, path, value)), path.rsplit(".", 1)[-1])


@pytest.mark.parametrize("count", [1, 7, 64, 1024])
def test_array_counts_from_one_to_a_thousand_compile(nw45, count):
    assert compile_chip(put(nw45, "compute.arrays.count", count)).hash


@pytest.mark.parametrize("path, value", [
    ("die.clock_ghz", 0), ("die.clock_ghz", -1), ("die.clock_ghz", NAN), ("die.clock_ghz", "fast"),
    ("memory.hbm.bandwidth", 0), ("memory.hbm.bandwidth", "-5TB/s"), ("memory.hbm.bandwidth", NAN),
    ("memory.hbm.bandwidth", True), ("memory.hbm.capacity", 0), ("memory.hbm.capacity", "abc"),
    ("memory.hbm.capacity", []), ("memory.hbm.stream_efficiency", 0), ("memory.hbm.stream_efficiency", 2),
    ("overrides", {"system": 0}), ("overrides", {"compute": None}), ("overrides", {"links": []}),
    ("overrides", {3: 4}), ("overrides", [1]), ("overrides", {"memory.hbm.latency_ns": NAN}),
])
def test_a_preset_spec_names_the_bad_field(a100, path, value):
    refused(lambda: compile_chip(put(a100, path, value)))


@pytest.mark.parametrize("limit", [0, -5, "abc", True, []])
def test_an_impossible_board_limit_is_refused(a100, limit):
    """Text here crashed the evaluator part-way through a run; zero and negative limits were simulated."""
    model = ROOT / "data/models/qwen3_0p6b"
    refused(lambda: runner.inspect(compile_chip(put(a100, "overrides", {"package.power_limit_w": limit})), model),
            "power_limit_w")


@pytest.mark.parametrize("value", [NAN, INF, -300, "hot", [], True])
def test_an_impossible_junction_temperature_is_refused(nw45, value):
    refused(lambda: compile_chip(put(nw45, "thermal", {"mode": "fixed", "junction_c": value})), "junction_c")


@pytest.mark.parametrize("edit, word", [
    (lambda s: s.pop("base"), "base"), (lambda s: s.update(base=3), "base"), (lambda s: s.update(base="nope"), "nope"),
    (lambda s: s.update(memroy={}), "memroy"), (lambda s: s.update({3: 1, "zz": 2}), "unknown"),
    (lambda s: s.update(schema=9), "schema"), (lambda s: s.update(chip="../../etc/x"), "chip"),
    (lambda s: s.update(chip="a\nb"), "chip"), (lambda s: s.update(chip="x" * 5000), "chip"),
    (lambda s: s.update(compute=3), "compute"), (lambda s: s.update(memory=[1]), "memory"),
    (lambda s: s.update(package={"kind": "origami"}), "origami"), (lambda s: s.update(package={"kind": []}), "kind"),
])
def test_a_malformed_spec_names_the_key(nw45, edit, word):
    spec = copy.deepcopy(nw45)
    edit(spec)
    refused(lambda: compile_chip(spec), word)


def test_a_spec_name_may_be_unicode(nw45):
    assert compile_chip({**nw45, "chip": "チップ-β"}).name == "チップ-β"


@pytest.mark.parametrize("text", ["", "[]", "3", "a: [", "chip: x\nchip: y\n", "\x00", "a: !!python/object:os.system {}"])
def test_an_unreadable_spec_file_is_a_spec_error(tmp_path, text):
    path = tmp_path / "chip.yaml"
    path.write_text(text)
    with pytest.raises(ChipSpecError):
        compile_chip(load_spec(path))


def test_a_missing_spec_file_or_a_folder_is_a_spec_error(tmp_path):
    for path in (tmp_path, tmp_path / "none.yaml"):
        with pytest.raises((ChipSpecError, FileNotFoundError)):
            load_spec(path)


@pytest.mark.parametrize("edits, word", [
    ({"hardware.tiers.hbm.instances": 0}, "instances"), ({"hardware.tiers.local.size": 0}, "size"),
    ({"hardware.tiers.local.size": "1TiB"}, ""), ({"hardware.tiers.hbm.instances": 10 ** 6}, "ports"),
])
def test_bad_overrides_fail_inspection_cleanly(nw45, edits, word):
    refused(lambda: runner.inspect(compile_chip({**nw45, "overrides": edits}), ROOT / "data/models/qwen3_0p6b"),
            word, seconds=60)


def test_an_infeasible_preset_point_says_why(a100, monkeypatch):
    """An over-limit GPU board came back infeasible with its reason dropped: the CLI printed ``infeasible: None``."""
    import vlsr.design as design

    reasons = ["static power is 78.57 W against a 1 W board limit"]
    monkeypatch.setattr(design, "evaluate_config", lambda *a, **k: {
        "results": {"feasible": False, "infeasibility_reasons": reasons, "tokens_per_s": 9.4}})
    row = runner.evaluate(compile_chip(a100), ROOT / "data/models/qwen3_0p6b", 1, 256)
    assert row["feasible"] is False and row["error"] == reasons[0]


# ---------------------------------------------------------------------------------------------- thermal geometry
@pytest.mark.parametrize("kind", ["interposer_25d", "hybrid_bond_3d"])
@pytest.mark.parametrize("stacks", [1, 4])
def test_the_thermal_stack_of_a_custom_package_exports_to_hotspot(nw45, kind, stacks):
    spec = {**copy.deepcopy(nw45), "package": {"kind": kind}, "thermal": {"mode": "fixed", "junction_c": 25}}
    spec["memory"] = {"hbm": {"stacks": stacks}}
    hw = runner.hardware_spec(compile_chip(spec), ROOT / "data/models/qwen3_0p6b", 1, 1024)
    stack, blocks, _ = PackageThermal(hw).geometry
    assert blocks and all(0 < row["area_mm2"] < 1e5 for row in blocks.values())
    files = hotspot.render_inputs(stack, dict.fromkeys(stack.power_keys(), 1.0))
    names, watts = files["power.ptrace"].splitlines()
    assert len(names.split("\t")) == len(watts.split("\t")) and finite([float(w) for w in watts.split("\t")])
    for name, text in files.items():
        assert "/" not in name
        if name.endswith(".flp"):
            rows = [line.split("\t") for line in text.splitlines() if not line.startswith("#")]
            assert rows and all(len(row) == 7 and finite([float(v) for v in row[1:]]) for row in rows)


@pytest.fixture(scope="module")
def stack_doc():
    return hotspot.load_stack_dict(ROOT / "physical/hotspot/stacks/example_25d_hbm.yaml",
                                   hotspot.with_cooler("air_hotspot_ref"))


@pytest.mark.parametrize("name", ["../../escape", "a/b", "a\\b", "two words", "tab\t", "line\nbreak", "", "#comment", "x" * 500])
def test_a_layer_name_cannot_leave_the_work_folder_or_split_a_row(stack_doc, name):
    """The name is part of a file name: ``../`` wrote outside the run's folder."""
    layer = next(i for i, row in enumerate(stack_doc["stack"]) if "layer" in row)
    refused(lambda: hotspot.stack_from_dict(put(stack_doc, f"stack.{layer}.layer.name", name)), "name")


def test_a_unicode_layer_name_is_exported(stack_doc):
    layer = next(i for i, row in enumerate(stack_doc["stack"]) if "layer" in row)
    stack = hotspot.stack_from_dict(put(stack_doc, f"stack.{layer}.layer.name", "層β"))
    assert any("層β" in name for name in hotspot.render_inputs(stack, dict.fromkeys(stack.power_keys(), 0.0)))


@pytest.mark.parametrize("path, value", [
    ("cooling.ambient_c", NAN), ("cooling.ambient_c", INF), ("cooling.ambient_c", -300),
    ("cooling.r_convec_k_per_w", INF), ("cooling.r_convec_k_per_w", 0), ("cooling.sink.side_mm", HUGE),
    ("cooling", 3), ("cooling.spreader", []), ("footprint_mm", [10]), ("footprint_mm", 5), ("footprint_mm", [NAN, 1]),
    ("materials", [1]), ("materials.silicon", None), ("materials.silicon.k_w_per_mk", 0),
    ("materials.silicon.k_w_per_mk", NAN), ("materials.silicon.vhc_j_per_m3k", INF), ("stack", 3), ("stack", [3]),
    ("stack.0", {}), ("grid", {"rows": 0, "cols": 4}), ("name", "a\nb"),
])
def test_a_malformed_thermal_stack_is_a_stack_error(stack_doc, path, value):
    with within(20), pytest.raises(hotspot.StackError):
        hotspot.stack_from_dict(put(stack_doc, path, value))


@pytest.mark.parametrize("field, value", [
    ("bulk_sublayers", 10 ** 12), ("bulk_sublayers", 1.5), ("height_um", INF), ("beol_um", None), ("dies", 3), ("dies", [3])])
def test_a_malformed_thermal_tier_is_a_stack_error(stack_doc, field, value):
    tier = next(i for i, row in enumerate(stack_doc["stack"]) if "tier" in row)
    with within(20), pytest.raises(hotspot.StackError):
        hotspot.stack_from_dict(put(stack_doc, f"stack.{tier}.tier.{field}", value))


def test_block_temperatures_keep_only_physical_values():
    temps = ui_engine._extract_block_temps(
        {"block_temperature_c": {"块": 50, "nan": NAN, "none": None, "frozen": -500, "text": "x", 3: 61}}, None)
    assert temps == {"3": 61.0, "块": 50.0}
    assert ui_engine._extract_block_temps({"block_temperature_c": [1]}, {}) == {}


def test_solved_blocks_are_reported_under_their_floorplan_names():
    """A bonded stack numbers its solver blocks in its own order, so the drawing needs the floorplan's names."""
    thermal = {"block_temperature_c": {"block0": 40.0, "block1": 71.0, "block2": 66.0, "block3": 90.0},
               "block_assignments": {"block1": {"inputs": ["endpoint:logic:array/0"]},
                                     "block2": {"inputs": ["endpoint:logic:array/0"]},
                                     "block3": {"inputs": ["endpoint:other:array/0"]}, "gone": 3}}
    temps = ui_engine._extract_block_temps(thermal, die="logic")
    assert temps["array/0"] == 71.0 and temps["block3"] == 90.0


def test_zero_degrees_is_a_temperature():
    assert ui_engine._peak_temperature({"peak_c": 0.0, "inner": {"peak_c": -5.0}}) == 0.0
    summary = ui_engine.summarize({"results": {"thermal_detail": {"ambient_c": 0}}})
    assert summary["thermal"]["ambient_c"] == 0


# ---------------------------------------------------------------------------------------------- the drawings
def drawn(blocks, width=10, height=10):
    return ui_engine._extract_floorplan_geometry(
        {"floorplan": {"dies": {"d": {"width_mm": width, "height_mm": height, "blocks": blocks}}}})


def test_the_drawing_flags_overlaps_and_blocks_past_the_edge():
    die = drawn({"a": box(0, 0, 6, 6), "b": box(3, 3, 6, 6), "c": box(9, 0, 3, 1)})["dies"][0]
    assert any("a and b overlap" in issue for issue in die["issues"])
    assert any("c extends past" in issue for issue in die["issues"])
    assert "issues" not in drawn({"a": box(0, 0, 5, 5), "b": box(5, 0, 5, 5)})["dies"][0]      # abutting is fine


@pytest.mark.parametrize("bad", [box(NAN, 0, 1, 1), box(0, INF, 1, 1), box(0, 0, 0, 1), box(0, 0, -3, 1), {}, None, 3])
def test_a_block_without_a_box_is_named_not_drawn(bad):
    die = drawn({"bad": bad, "good": box(0, 0, 1, 1)})["dies"][0]
    assert [b["id"] for b in die["blocks"]] == ["good"] and "bad" in die["issues"][0]
    json.dumps(die, allow_nan=False)


@pytest.mark.parametrize("side", [NAN, INF, 0, -5, "x", None])
def test_a_die_without_an_outline_is_not_drawn(side):
    assert drawn({"a": box(0, 0, 1, 1)}, width=side) is None


@pytest.mark.parametrize("array", [{"columns": "x"}, {"columns": NAN}, {"columns": INF}, {"columns": -1}, {"rows": 0},
                                   {"columns": 2, "pitch_mm": 3}])
def test_a_bad_repeat_never_invents_or_crashes(array):
    assert 1 <= len(drawn({"a/0": box(0, 0, 1, 1, array=array)})["dies"][0]["blocks"]) <= 2


def test_blocks_past_the_drawing_cap_are_counted():
    for blocks, total in (({f"b{i}": box(i % 20 * .5, i // 20 * .5, .5, .5) for i in range(300)}, 300),
                          ({"a/0": box(0, 0, .1, .1, array={"rows": 20, "columns": 20, "pitch_mm": [.2, .2]})}, 400)):
        die = drawn(blocks)["dies"][0]
        assert len(die["blocks"]) == ui_engine.MAX_DRAWN_BLOCKS
        assert die["blocks_omitted"] == total - ui_engine.MAX_DRAWN_BLOCKS


def test_a_block_is_drawn_as_its_kind_whatever_its_tier_is_called():
    roles = {"sram/speculative/0/0": "sram", "sram/array_cache/0/0": "sram", "phy/hbm/0": "wire", "array/0": "mxu",
             "collective/within/0": "wire", "ratio": "logic", "vpu_0": "vpu"}
    rows = drawn({name: box(i, 0, 1, 1) for i, name in enumerate(roles)})["dies"][0]["blocks"]
    assert {row["id"]: row["role"] for row in rows} == roles


def test_a_micron_block_keeps_its_size():
    row = drawn({"a": box(0, 0, 1e-4, 1e-4)})["dies"][0]["blocks"][0]
    assert row["width_mm"] == row["height_mm"] == 1e-4


@pytest.mark.parametrize("render", [ui_engine.schematic_svg, ui_engine.thermal_svg])
@pytest.mark.parametrize("summary", [
    {"dies": [{"name": "R&D <x>\x01", "area_mm2": 100}]}, {"dies": [{"name": "芯片🔥", "area_mm2": 1e-6}]},
    {"dies": [{"name": "a", "area_mm2": -4}]}, {"dies": [{"name": "a", "area_mm2": NAN}]},
    {"memory": {"<img src=x onerror=alert(1)>": {"technology": "sram"}}}, {"memory": {"hbm": None}},
    *({"memory": {"hbm": {"technology": "hbm3", "instances": n}}} for n in (2, 16, 64, 10 ** 6, NAN, "x", -2)),
])
def test_the_package_drawings_are_valid_svg(render, summary):
    heat = {"thermal": {"peak_temp_c": 70.0, "block_temperature_c": {"block0": 70, "b": NAN}}}
    with within(10):
        svg = render({**summary, **heat})
    if svg is not None:
        xml.dom.minidom.parseString(svg)
        assert "<img" not in svg.lower() and '="-' not in svg.replace('="-apple', "") and "nan" not in svg.lower()
        assert len(svg) < 100_000


# ---------------------------------------------------------------------------------------------- clock tree and power grid
SINKS = [(1, 1), (20, 20), (5, 18)]


@pytest.mark.parametrize("sinks, entry", [([(5, 5)], (5, 5)), ([(5, 5)] * 8, (5, 5)), ([(1e-6, 1e-6), (2e-6, 1e-6)], (0, 0)),
                                          (SINKS, (9, 9)), ([(x * 20, y * 20) for x in range(4) for y in range(4)], (30, 30))])
def test_a_clock_tree_is_finite_from_microns_to_a_wafer_quadrant(sinks, entry):
    row = clock_distribution(sinks, entry, 1.0)
    assert finite(row) and row["insertion_delay_ns"] >= 0 and row["skew_ns"] >= 0


@pytest.mark.parametrize("clock", [0, -1, NAN, INF, None, "1", True])
def test_a_clock_tree_needs_a_real_clock(clock):
    refused(lambda: clock_distribution(SINKS, (9, 9), clock), "clock")


@pytest.mark.parametrize("sinks, entry", [([], (0, 0)), ([(NAN, 1), (2, 2)], (1, 1)), ([(INF, 1)], (1, 1)), (SINKS, (NAN, 1)),
                                          ([(0, 0), (1000, 1000)], (500, 500))])
def test_impossible_clock_sinks_are_refused(sinks, entry):
    refused(lambda: clock_distribution(sinks, entry, 1.0))
    refused(lambda: mmm_tree([]))


@pytest.mark.parametrize("args", [(NAN, 5, 4, 1), (INF, 1, 4, 1), (0, 0, 64, 1), (100, 100, 0, 1), (100, 100, 2.5, 1),
                                  (100, 100, 64, -1)])
def test_a_bad_tile_clock_tree_is_refused(args):
    from vlsr.derivations.clock_tree import htree, tree_tech

    refused(lambda: htree(*args, tree_tech()), "clock tree")


def plan(width, height, blocks):
    return {"dies": {"d": {"width_mm": width, "height_mm": height, "blocks": blocks}}, "routes": []}


@pytest.mark.parametrize("width, height", [(0, 0), (-1, 5), (NAN, 5), (INF, 5)])
def test_a_die_without_area_has_no_model(width, height):
    bad = plan(width, height, {})
    refused(lambda: chip_model.floorplan_summary(bad["dies"]["d"]), "outline")
    refused(lambda: chip_model.global_wiring(bad, "d", chip_model.load_stack()), "outline")


@pytest.mark.parametrize("layout", [
    plan(.01, .01, {"array/0": box(0, 0, .01, .01)}), plan(100, 1, {"array/0": box(0, 0, 100, 1)}),
    plan(20, 20, {f"array/{i}": box(i % 10 * 2, i // 10 * 2, 2, 2) for i in range(100)}),
])
def test_chip_overheads_are_finite_for_tiny_thin_and_crowded_dies(layout):
    assert finite(chip_model.floorplan_summary(layout["dies"]["d"]))
    assert finite(chip_overheads(layout, "d", 1.0)["clock_tree"])


def test_the_power_grid_checks_its_loads():
    from silicon.tech import load_tech

    die, tech = plan(10, 10, {"array/0": box(0, 0, 6, 6)})["dies"]["d"], load_tech("45nm")
    grid = lambda load: chip_model.power_grid(die, load, tech, chip_model.load_stack())
    assert finite(grid({"array/0": 10})) and grid({"array/0": 0})["worst_block"] is None
    for load, word in (({"nope": 1}, "nope"), ({"array/0": -5}, "array/0"), ({"array/0": NAN}, "array/0"),
                       ({"array/0": INF}, "array/0")):
        refused(lambda: grid(load), word)


def test_a_bad_power_delivery_section_is_refused():
    from vlsr.design import inspect_config

    folder = ROOT / "examples" / "design"
    design = yaml.safe_load((folder / "power_delivery.yaml").read_text())
    key = next(iter(design["hardware"]["power_delivery"]))
    for path, value in ((f"hardware.power_delivery.{key}", {}), ("hardware.power_delivery", 3),
                        ("hardware.power_delivery.zzz", 1)):
        refused(lambda: inspect_config(put(design, path, value), config_dir=folder))


# ---------------------------------------------------------------------------------------------- PPA optimizer
@pytest.fixture
def ledgers(tmp_path, monkeypatch):
    """A small synthetic pair of stored runs: alternate array and vector kernels."""
    ops, classes = [], {}
    for i in range(20):
        array = i % 2
        terms = {"compute:mxu": 2e-4} if array else {"compute:vpu": 3e-4, "logic_ingress:vpu": 5e-5}
        ops.append(dict(name=f"k{i}", time_s=max(terms.values()) + 1e-6, bound_by="",
                        terms_s={**terms, "memory:hbm": 1e-4, "link:logic_controller_to_bank": 4e-5,
                                 "memory_completion": 1e-6},
                        energy_by_component={"link:logic_controller_to_bank": 1e-4, "memory:hbm": 2e-3}))
        if not array:
            classes[f"k{i}"] = dict(total_cycles=100, class_cycles={"div": 30, "bf16_to_float": 20, "add": 50})
    for b in (1, 16):
        for name, rows in ((ppa_optimizer.BASES["redesign"], ops), (ppa_optimizer.CLASSES, classes)):
            path = tmp_path / name.format(b=b)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows))
    monkeypatch.setattr(ppa_optimizer, "R", tmp_path)
    monkeypatch.setattr(ppa_optimizer, "P", dict(ppa_optimizer.P))
    ppa_optimizer.ledger.cache_clear()
    yield tmp_path
    ppa_optimizer.ledger.cache_clear()


@pytest.fixture
def no_ledgers(tmp_path, monkeypatch):
    monkeypatch.setattr(ppa_optimizer, "R", tmp_path / "none")
    ppa_optimizer.ledger.cache_clear()
    yield
    ppa_optimizer.ledger.cache_clear()


def test_missing_ledgers_say_how_to_supply_them(no_ledgers):
    from vlsr.design_card import optimum
    from vlsr.firstanswer import _flips

    with pytest.raises(ppa_optimizer.LedgersUnavailable) as caught:
        ppa_optimizer.balance(40, 1)
    assert "VLSR_PPA_LEDGERS" in str(caught.value) and str(Path.home()) not in str(caught.value)
    assert optimum(40, 1)["status"].startswith("not computed")
    assert _flips(compile_chip(load_spec(CHIPS / "nw45_final.yaml")), [(1, 256)])["note"].startswith("not computed")


def test_the_optimizer_names_no_private_folder():
    for module in ("ppa_optimizer.py", "levers_report.py"):
        assert "vlsr-report" not in (ROOT / "vlsr" / module).read_text()


def test_the_ledger_folder_comes_from_the_environment(tmp_path):
    import os
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", "from vlsr import ppa_optimizer as o; print(o.R)"], cwd=ROOT, text=True,
                         capture_output=True, check=True, env={**os.environ, "VLSR_PPA_LEDGERS": str(tmp_path)})
    assert out.stdout.strip() == str(tmp_path)


@pytest.mark.parametrize("search", [ppa_optimizer.balance, ppa_optimizer.exhaustive])
def test_a_feasible_budget_gives_a_design_inside_it(ledgers, search):
    for budget in (0, 10, 40):
        row = search(budget, 1)
        best = row.get("result") or row
        assert row["feasible"] and best["area_mm2"] <= budget + 1e-9 and best["tok_s"] > 0
        assert best["power_w"] <= ppa_optimizer.P["power_limit_w"]


@pytest.mark.parametrize("search", [ppa_optimizer.balance, ppa_optimizer.exhaustive])
def test_an_impossible_budget_is_structured_infeasibility(ledgers, search):
    row = search(-1, 1)
    assert row["feasible"] is False and row["infeasible_category"] == "area" and row["design"] is None
    assert "-1 mm^2" in row["infeasible_reason"] and finite(row)
    ppa_optimizer.P["power_limit_w"] = 1.0
    row = search(40, 1)
    assert row["feasible"] is False and row["infeasible_category"] == "power" and "1 W" in row["infeasible_reason"]


def test_a_search_with_no_candidates_is_structured_infeasibility(ledgers):
    from vlsr.design_card import optimum

    assert ppa_optimizer.balance(40, 1, min_arrays=99)["infeasible_category"] == "search"
    assert optimum(-1, 1)["status"].startswith("infeasible")


@pytest.mark.parametrize("budget", [NAN, INF, None, "10", True])
def test_a_budget_must_be_a_finite_number(ledgers, budget):
    refused(lambda: ppa_optimizer.balance(budget, 1), "budget")
    refused(lambda: ppa_optimizer.exhaustive(budget, 1), "budget")


@pytest.mark.parametrize("design, word", [
    ({"vl": 0}, "vl"), ({"vl": 1.5}, "vl"), ({"vl": HUGE}, "vl"), ({"arrays": 0}, "arrays"), ({"div": NAN}, "div"),
    ({"cvt": -1}, "cvt"), ({"vL": 2}, "vL"), ({"link": "zz"}, "link"), ({"gating": None}, "gating"), ({"pg": 2}, "pg"),
])
def test_a_misstated_design_is_refused_not_priced_as_the_default(ledgers, design, word):
    refused(lambda: ppa_optimizer.evaluate(design, 1), word)


def test_a_search_puts_the_model_constants_back(ledgers, monkeypatch):
    before = dict(ppa_optimizer.P)
    assert len(ppa_optimizer.flip_points(1)) == 3
    assert ppa_optimizer.P == before
    calls = []
    real = ppa_optimizer.evaluate

    def failing(*args):
        calls.append(args)
        if len(calls) > 5:
            raise RuntimeError("stop")
        return real(*args)
    monkeypatch.setattr(ppa_optimizer, "evaluate", failing)
    with pytest.raises(RuntimeError):
        ppa_optimizer.flip_points(1)
    assert ppa_optimizer.P == before


def test_an_empty_ledger_is_refused(ledgers):
    (ledgers / ppa_optimizer.BASES["redesign"].format(b=1)).write_text("[]")
    ppa_optimizer.ledger.cache_clear()
    refused(lambda: ppa_optimizer.evaluate({}, 1), "no timed operations")


# ---------------------------------------------------------------------------------------------- reports
@pytest.mark.parametrize("value", [None, NAN, INF, "x"])
def test_unpriced_energy_prints_not_available(value):
    from vlsr.firstanswer import _energy_text

    assert _energy_text({"energy_j_per_token": value}).startswith("N/A") and "nan" not in _energy_text({})


def test_priced_energy_prints_its_number():
    from vlsr.firstanswer import _energy_text

    assert _energy_text({"energy_j_per_token": 0.25}) == "0.2500 J/token"
